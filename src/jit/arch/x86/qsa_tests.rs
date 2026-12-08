//! Qwen4's QSA indexer kernels (`execution/qsa.rs`) against an f64 reference of transformers'
//! `Qwen4MoeTextQSAIndexer` and `select_compression_indices` (x86-64), position by position on
//! random values with a small budget (4 groups of 4): the query heads, the compressed keys, the
//! scores, the selection (the kernel's own scores ranked on the host, the lowest groups first at
//! the threshold, the incomplete group after), the attention call it sets and the gathered
//! rows. A stretch of zero query rows makes every score `+0`: every group at the threshold.
use super::execution::qsa;
use crate::jit::execution::abi::{AttentionCall, QsaCall, QsaKernel, QsaSpec};

fn rng(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

fn bf16(x: f32) -> u16 {
    crate::core::tensor::f32_to_bf16(x)
}

fn f(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn exec(bytes: &[u8]) -> memmap2::Mmap {
    crate::jit::arch::map_exec(bytes.len(), |m| m.copy_from_slice(bytes)).unwrap()
}

/// `(1 + w)·rms(x)` then the RoPE of `half` pairs, in f64.
fn norm_rope(x: &[f64], w: &[u16], c: &[f32], s: &[f32], eps: f64) -> Vec<f64> {
    let d = x.len();
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / d as f64 + eps).sqrt();
    let mut y: Vec<f64> = (0..d).map(|i| x[i] * r * (1.0 + f(w[i]) as f64)).collect();
    let half = c.len();
    for i in 0..half {
        let (a, b) = (y[i], y[i + half]);
        y[i] = a * c[i] as f64 - b * s[i] as f64;
        y[i + half] = b * c[i] as f64 + a * s[i] as f64;
    }
    y
}

#[test]
fn qsa_indexer_matches_reference() {
    let (heads, dim, half, compress, groups, kv, hd, tasks) = (
        4usize, 128usize, 32usize, 4usize, 4usize, 2usize, 16usize, 3usize,
    );
    let eps = 1e-6f32;
    let positions = 64usize;
    let selected_max = groups * compress + compress - 1;
    let spec = QsaSpec {
        heads,
        dim,
        half,
        compress,
        groups,
        eps,
        kv_heads: kv,
        head_dim: hd,
        tasks,
    };
    let kernels: Vec<memmap2::Mmap> = [
        QsaKernel::Query,
        QsaKernel::Key,
        QsaKernel::Score,
        QsaKernel::Select,
        QsaKernel::Gather,
    ]
    .iter()
    .map(|&k| exec(&qsa::qsa(k, spec).unwrap().bytes))
    .collect();
    let run: Vec<unsafe extern "sysv64" fn(*const QsaCall, usize)> = kernels
        .iter()
        .map(|p| unsafe { std::mem::transmute(p.as_ptr()) })
        .collect();
    let mut seed = 5u64;
    let cos: Vec<f32> = (0..positions * half)
        .map(|i| ((i / half) as f32 * 0.01 * (1 + i % half) as f32).cos())
        .collect();
    let sin: Vec<f32> = (0..positions * half)
        .map(|i| ((i / half) as f32 * 0.01 * (1 + i % half) as f32).sin())
        .collect();
    let wq: Vec<u16> = (0..dim).map(|_| bf16(rng(&mut seed) * 0.5)).collect();
    let wk: Vec<u16> = (0..dim).map(|_| bf16(rng(&mut seed) * 0.5)).collect();
    // The cache: head-major, `positions` rows of `hd` each, every value distinct.
    let stride = positions * hd;
    let cache_k: Vec<u16> = (0..kv * stride).map(|i| i as u16).collect();
    let cache_v: Vec<u16> = (0..kv * stride).map(|i| (i as u16) ^ 0x8000).collect();
    let mut scratch_k = vec![0u16; kv * selected_max * hd];
    let mut scratch_v = vec![0u16; kv * selected_max * hd];
    let mut qk = vec![0f32; (heads + 1) * dim];
    let mut q = vec![0f32; heads * dim];
    let mut tail = vec![0f32; compress * dim];
    let mut keys = vec![0f32; positions / compress * dim];
    let mut scores = vec![0f32; positions / compress + 1];
    let mut index = vec![0u32; selected_max];
    let mut count = [0usize; 2];
    let mut stats = [0u64; 2];
    let mut position = 0usize;
    let mut attention = AttentionCall {
        q: std::ptr::null(),
        keys: std::ptr::null(),
        values: std::ptr::null(),
        output: std::ptr::null_mut(),
        rows: std::ptr::null(),
        past: std::ptr::null(),
        kv_stride: 0,
        scale: 1.0,
        sink: 0.0,
        keys_r16: std::ptr::null(),
        values_r16: std::ptr::null(),
        segments: std::ptr::null(),
    };
    let call = QsaCall {
        position: &raw const position,
        qk: qk.as_ptr(),
        q: q.as_mut_ptr(),
        wq: wq.as_ptr(),
        wk: wk.as_ptr(),
        cos: cos.as_ptr(),
        sin: sin.as_ptr(),
        tail: tail.as_mut_ptr(),
        keys: keys.as_mut_ptr(),
        scores: scores.as_mut_ptr(),
        index: index.as_mut_ptr(),
        count: count.as_mut_ptr(),
        past: unsafe { count.as_mut_ptr().add(1) },
        attention: &raw mut attention,
        cache_keys: cache_k.as_ptr(),
        cache_values: cache_v.as_ptr(),
        cache_stride: stride,
        scratch_keys: scratch_k.as_mut_ptr(),
        scratch_values: scratch_v.as_mut_ptr(),
        scratch_stride: selected_max * hd,
        stats: stats.as_mut_ptr(),
    };
    let mut raw: Vec<Vec<f64>> = Vec::new();
    let mut ref_keys: Vec<Vec<f64>> = Vec::new();
    let (mut worst_q, mut worst_k, mut worst_s, mut sparse, mut ties) =
        (0f64, 0f64, 0f64, 0usize, 0usize);
    for p in 0..positions {
        // Positions 40..48: zero query rows, every score +0.
        let zero_q = (40..48).contains(&p);
        for (i, v) in qk.iter_mut().enumerate() {
            let r = rng(&mut seed) * 2.0;
            *v = if zero_q && i < heads * dim { 0.0 } else { r };
        }
        unsafe {
            std::ptr::write_volatile(&raw mut position, p);
            for h in 0..heads {
                run[0](&call, h);
            }
            run[1](&call, 0);
            for t in 0..tasks {
                run[2](&call, t);
            }
            run[3](&call, 0);
            for t in 0..tasks {
                run[4](&call, t);
            }
        }
        // The reference.
        let row = |pos: usize| {
            (
                &cos[pos * half..(pos + 1) * half],
                &sin[pos * half..(pos + 1) * half],
            )
        };
        let (c, s) = row(p);
        let qr: Vec<Vec<f64>> = (0..heads)
            .map(|h| {
                norm_rope(
                    &qk[h * dim..(h + 1) * dim]
                        .iter()
                        .map(|&v| v as f64)
                        .collect::<Vec<_>>(),
                    &wq,
                    c,
                    s,
                    eps as f64,
                )
            })
            .collect();
        for h in 0..heads {
            for i in 0..dim {
                worst_q =
                    worst_q.max((q[h * dim + i] as f64 - qr[h][i]).abs() / (1.0 + qr[h][i].abs()));
            }
        }
        raw.push(qk[heads * dim..].iter().map(|&v| v as f64).collect());
        if p % compress == compress - 1 {
            let g = p / compress;
            let mean: Vec<f64> = (0..dim)
                .map(|i| {
                    (0..compress).map(|k| raw[g * compress + k][i]).sum::<f64>() / compress as f64
                })
                .collect();
            let (c, s) = row(g * compress);
            ref_keys.push(norm_rope(&mean, &wk, c, s, eps as f64));
            for i in 0..dim {
                worst_k = worst_k.max(
                    (keys[g * dim + i] as f64 - ref_keys[g][i]).abs()
                        / (1.0 + ref_keys[g][i].abs()),
                );
            }
        }
        let complete = (p + 1) / compress;
        let mut want: Vec<u32> = Vec::new();
        if complete <= groups {
            assert_eq!(count[0], 0, "position {p}: dense, no rows gathered");
            assert_eq!(attention.keys, cache_k.as_ptr(), "position {p}");
            assert_eq!(attention.past, &raw const position, "position {p}");
            assert_eq!(attention.kv_stride, stride);
            continue;
        }
        sparse += 1;
        for g in 0..complete {
            let want_s: f64 = (0..heads)
                .map(|h| {
                    (0..dim)
                        .map(|i| qr[h][i] * ref_keys[g][i])
                        .sum::<f64>()
                        .max(0.0)
                })
                .sum::<f64>()
                / (dim as f64).sqrt();
            worst_s = worst_s.max((scores[g] as f64 - want_s).abs() / (1.0 + want_s.abs()));
            assert!(
                scores[g].to_bits() >> 31 == 0,
                "position {p} group {g}: a negative score {}",
                scores[g]
            );
        }
        // The top `groups` of the kernel's scores, the lowest first at equal scores.
        let mut order: Vec<usize> = (0..complete).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        if scores[order[groups - 1]] == scores[order[groups]] {
            ties += 1;
        }
        let mut kept: Vec<usize> = order[..groups].to_vec();
        kept.sort();
        for g in kept {
            want.extend((0..compress).map(|k| (g * compress + k) as u32));
        }
        want.extend((complete * compress..=p).map(|t| t as u32));
        assert_eq!(&index[..count[0]], &want[..], "position {p}");
        assert_eq!(count[1], count[0] - 1);
        assert_eq!(attention.keys, scratch_k.as_ptr());
        assert_eq!(attention.values, scratch_v.as_ptr());
        assert_eq!(attention.past, unsafe { count.as_ptr().add(1) });
        assert_eq!(attention.kv_stride, selected_max * hd);
        for h in 0..kv {
            for (j, &t) in want.iter().enumerate() {
                let t = t as usize;
                assert_eq!(
                    &scratch_k[h * selected_max * hd + j * hd..][..hd],
                    &cache_k[h * stride + t * hd..][..hd],
                    "position {p} row {j}"
                );
                assert_eq!(
                    &scratch_v[h * selected_max * hd + j * hd..][..hd],
                    &cache_v[h * stride + t * hd..][..hd],
                    "position {p} row {j}"
                );
            }
        }
    }
    eprintln!("[qsa] q {worst_q:.2e}, keys {worst_k:.2e}, scores {worst_s:.2e}, {sparse} sparse rows, {ties} ties at the threshold, stats {stats:?}");
    assert!(
        worst_q < 1e-5 && worst_k < 1e-5 && worst_s < 1e-5,
        "q {worst_q}, keys {worst_k}, scores {worst_s}"
    );
    assert_eq!(stats[0] as usize, sparse);
    assert_eq!(stats[1] as usize, ties);
    assert!(ties >= 8, "the zero query rows tie every group");
}
