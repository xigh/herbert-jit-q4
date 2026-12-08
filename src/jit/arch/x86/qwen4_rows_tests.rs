//! Qwen4's row kernels of the block prefill (`execution/qwen4.rs` `rows`, `execution/qsa.rs`
//! `qsa_rows`, `qsa_rows_attention`) against the one-row kernels of the decode run row after row
//! (x86-64): the same bits, for blocks of 1, 2, 3, 5, 9, 10 and more rows, across block boundaries
//! (the PLE's conv history, the QSA groups and tail).
use super::execution::{qsa, qwen4};
use crate::jit::execution::abi::{
    AttentionCall, QsaCall, QsaKernel, QsaRows, QsaRowsAttention, QsaRowsAttentionSpec, QsaSpec,
    Qwen4PleCall, Qwen4PleRowsCall, Qwen4Rows,
};

fn rng(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

fn bf16(x: f32) -> u16 {
    crate::core::tensor::f32_to_bf16(x)
}

fn exec(bytes: &[u8]) -> memmap2::Mmap {
    crate::jit::arch::map_exec(bytes.len(), |m| m.copy_from_slice(bytes)).unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const TABLES: crate::jit::execution::math_data::Tables = crate::jit::execution::math_data::TABLES;

/// The block sizes the tests cut a prompt into, then blocks of 4.
fn blocks(total: usize) -> Vec<usize> {
    let mut v = Vec::new();
    let mut left = total;
    for b in [1usize, 2, 3, 5, 9, 10, 1]
        .into_iter()
        .chain(std::iter::repeat(4))
    {
        if left == 0 {
            break;
        }
        let b = b.min(left);
        v.push(b);
        left -= b;
    }
    v
}

#[test]
fn mixer_rows_match_one_row_kernels() {
    let (hc, h, rows) = (4usize, 256usize, 5usize);
    let hh = hc * h;
    let mut seed = 3u64;
    let tables = TABLES;
    let t = &tables as *const _ as u64;
    let inv = 1.0 / hc as f32;
    // Norm.
    let streams: Vec<f32> = (0..rows * hh).map(|_| rng(&mut seed) * 3.0).collect();
    let w: Vec<u16> = (0..hh).map(|_| bf16(rng(&mut seed) * 0.5)).collect();
    let (mut one, mut many) = (vec![0u16; rows * hh], vec![0u16; rows * hh]);
    let k1 = exec(&qwen4::hc_norm(h).unwrap().bytes);
    let kr = exec(&qwen4::rows(Qwen4Rows::Norm { hc, h }, true).unwrap().bytes);
    let f1: unsafe extern "sysv64" fn(*const f32, *const u16, *mut u16, f32) =
        unsafe { std::mem::transmute(k1.as_ptr()) };
    let fr: unsafe extern "sysv64" fn(*const f32, *const u16, *mut u16, usize, f32) =
        unsafe { std::mem::transmute(kr.as_ptr()) };
    unsafe {
        for r in 0..rows {
            for s in 0..hc {
                f1(
                    streams.as_ptr().add(r * hh + s * h),
                    w.as_ptr().add(s * h),
                    one.as_mut_ptr().add(r * hh + s * h),
                    1e-6,
                );
            }
        }
        for task in 0..rows * hc {
            fr(streams.as_ptr(), w.as_ptr(), many.as_mut_ptr(), task, 1e-6);
        }
    }
    assert_eq!(one, many, "norm rows");
    // Mix.
    let up: Vec<f32> = (0..rows * hh).map(|_| rng(&mut seed) * 8.0).collect();
    let hn: Vec<u16> = (0..rows * hh).map(|_| bf16(rng(&mut seed) * 2.0)).collect();
    let (mut one, mut many) = (vec![0u16; rows * h], vec![0u16; rows * h]);
    let count = 128;
    let k1 = exec(&qwen4::hc_mix(hc, h, count, true).unwrap().bytes);
    let kr = exec(
        &qwen4::rows(Qwen4Rows::Mix { hc, h, count }, true)
            .unwrap()
            .bytes,
    );
    let f1: unsafe extern "sysv64" fn(u64, *const f32, *const u16, *mut u16, f32) =
        unsafe { std::mem::transmute(k1.as_ptr()) };
    let fr: unsafe extern "sysv64" fn(u64, *const f32, *const u16, *mut u16, usize, f32) =
        unsafe { std::mem::transmute(kr.as_ptr()) };
    unsafe {
        for r in 0..rows {
            for c in 0..h / count {
                f1(
                    t,
                    up.as_ptr().add(r * hh + c * count),
                    hn.as_ptr().add(r * hh + c * count),
                    one.as_mut_ptr().add(r * h + c * count),
                    inv,
                );
            }
        }
        for task in 0..rows * (h / count) {
            fr(t, up.as_ptr(), hn.as_ptr(), many.as_mut_ptr(), task, inv);
        }
    }
    assert_eq!(one, many, "mix rows");
    // Init.
    let x: Vec<u16> = (0..rows * h).map(|_| bf16(rng(&mut seed))).collect();
    let (mut one, mut many) = (vec![0f32; rows * hh], vec![0f32; rows * hh]);
    let k1 = exec(&qwen4::hc_init(h).unwrap().bytes);
    let kr = exec(&qwen4::rows(Qwen4Rows::Init { hc, h }, true).unwrap().bytes);
    let f1: unsafe extern "sysv64" fn(*mut f32, *const u16) =
        unsafe { std::mem::transmute(k1.as_ptr()) };
    let fr: unsafe extern "sysv64" fn(*mut f32, *const u16, usize) =
        unsafe { std::mem::transmute(kr.as_ptr()) };
    unsafe {
        for r in 0..rows {
            for s in 0..hc {
                f1(one.as_mut_ptr().add(r * hh + s * h), x.as_ptr().add(r * h));
            }
        }
        for task in 0..rows * hc {
            fr(many.as_mut_ptr(), x.as_ptr(), task);
        }
    }
    assert_eq!(bits(&one), bits(&many), "init rows");
    // Inject, with and without the clear.
    for clear in [false, true] {
        let y: Vec<u16> = (0..rows * h).map(|_| bf16(rng(&mut seed))).collect();
        let gate: Vec<f32> = (0..rows * 16).map(|_| rng(&mut seed) * 6.0).collect();
        let base: Vec<f32> = (0..rows * hh).map(|_| rng(&mut seed)).collect();
        let (mut one, mut many) = (base.clone(), base.clone());
        let (mut z1, mut zr) = (vec![7u16; rows * h], vec![7u16; rows * h]);
        let part = h / hc;
        let zl = if clear { part } else { 0 };
        let k1 = exec(&qwen4::hc_inject(h, zl, true).unwrap().bytes);
        let kr = exec(
            &qwen4::rows(
                Qwen4Rows::Inject {
                    hc,
                    h,
                    zero_len: zl,
                },
                true,
            )
            .unwrap()
            .bytes,
        );
        let f1: unsafe extern "sysv64" fn(u64, *mut f32, *const u16, *const f32, *mut u16, f32) =
            unsafe { std::mem::transmute(k1.as_ptr()) };
        let fr: unsafe extern "sysv64" fn(
            u64,
            *mut f32,
            *const u16,
            *const f32,
            *mut u16,
            usize,
            f32,
        ) = unsafe { std::mem::transmute(kr.as_ptr()) };
        unsafe {
            for r in 0..rows {
                for s in 0..hc {
                    let z = if clear {
                        z1.as_mut_ptr().add(r * h + s * part)
                    } else {
                        std::ptr::null_mut()
                    };
                    f1(
                        t,
                        one.as_mut_ptr().add(r * hh + s * h),
                        y.as_ptr().add(r * h),
                        gate.as_ptr().add(r * 16 + s),
                        z,
                        inv,
                    );
                }
            }
            let z = if clear {
                zr.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            for task in 0..rows * hc {
                fr(
                    t,
                    many.as_mut_ptr(),
                    y.as_ptr(),
                    gate.as_ptr(),
                    z,
                    task,
                    inv,
                );
            }
        }
        assert_eq!(bits(&one), bits(&many), "inject rows (clear {clear})");
        assert_eq!(z1, zr, "inject rows' clear (clear {clear})");
    }
    // Copy.
    let src: Vec<u16> = (0..300).map(|i| i as u16).collect();
    let mut dst = vec![0u16; 300];
    let kc = exec(
        &qwen4::rows(Qwen4Rows::Copy { bytes: 600 }, true)
            .unwrap()
            .bytes,
    );
    let fc: unsafe extern "sysv64" fn(*mut u16, *const u16) =
        unsafe { std::mem::transmute(kc.as_ptr()) };
    unsafe { fc(dst.as_mut_ptr(), src.as_ptr()) };
    assert_eq!(src, dst);
}

#[test]
fn ple_rows_match_one_row_kernel_across_blocks() {
    let (hc, h, taps, dil) = (4usize, 256usize, 4usize, 3usize);
    let hh = hc * h;
    let hist = (taps - 1) * dil;
    let eps = 1e-6f32;
    let total = 50usize;
    let mut seed = 9u64;
    let tables = TABLES;
    let wk: Vec<u16> = (0..hh).map(|_| bf16(rng(&mut seed) * 0.3)).collect();
    let wq: Vec<u16> = (0..hh).map(|_| bf16(rng(&mut seed) * 0.3)).collect();
    let wc: Vec<u16> = (0..hh).map(|_| bf16(rng(&mut seed) * 0.3)).collect();
    let conv: Vec<f32> = (0..hh * taps).map(|_| rng(&mut seed) * 0.5).collect();
    // Per token: its streams and its `[key; value]`.
    let streams0: Vec<Vec<f32>> = (0..total)
        .map(|_| (0..hh).map(|_| rng(&mut seed) * 2.0).collect())
        .collect();
    let kvs: Vec<Vec<f32>> = (0..total)
        .map(|t| {
            (0..hh + h)
                .map(|_| rng(&mut seed) * if t == 7 { 0.0 } else { 1.5 })
                .collect()
        })
        .collect();
    // The decode: one token at a time.
    let k1 = exec(&qwen4::ple(hc, h, taps, dil, eps, true).unwrap().bytes);
    let f1: unsafe extern "sysv64" fn(*const Qwen4PleCall, usize) =
        unsafe { std::mem::transmute(k1.as_ptr()) };
    let mut state1 = vec![0f32; hh * hist];
    let mut out1: Vec<Vec<f32>> = Vec::new();
    for t in 0..total {
        let mut s = streams0[t].clone();
        let call = Qwen4PleCall {
            streams: s.as_mut_ptr(),
            kv: kvs[t].as_ptr(),
            wk: wk.as_ptr(),
            wq: wq.as_ptr(),
            wc: wc.as_ptr(),
            conv: conv.as_ptr(),
            state: state1.as_mut_ptr(),
            tables: &tables as *const _ as *const u8,
        };
        for st in 0..hc {
            unsafe { f1(&call, st) };
        }
        out1.push(s);
    }
    // The blocks.
    let chunk = 64;
    let kg = exec(
        &qwen4::rows(Qwen4Rows::PleGate { hc, h, eps }, true)
            .unwrap()
            .bytes,
    );
    let kc = exec(
        &qwen4::rows(
            Qwen4Rows::PleConv {
                hc,
                h,
                taps,
                dilation: dil,
                chunk,
            },
            true,
        )
        .unwrap()
        .bytes,
    );
    let fg: unsafe extern "sysv64" fn(*const Qwen4PleRowsCall, usize) =
        unsafe { std::mem::transmute(kg.as_ptr()) };
    let fc: unsafe extern "sysv64" fn(*const Qwen4PleRowsCall, usize) =
        unsafe { std::mem::transmute(kc.as_ptr()) };
    let mut state = vec![0f32; hh * hist];
    let mut start = 0;
    for b in blocks(total) {
        let mut s: Vec<f32> = (start..start + b)
            .flat_map(|t| streams0[t].clone())
            .collect();
        let keys: Vec<f32> = (start..start + b)
            .flat_map(|t| kvs[t][..hh].to_vec())
            .collect();
        let values: Vec<f32> = (start..start + b)
            .flat_map(|t| kvs[t][hh..].to_vec())
            .collect();
        let mut gates = vec![0f32; b * hc * 2];
        let rows = b;
        let call = Qwen4PleRowsCall {
            streams: s.as_mut_ptr(),
            keys: keys.as_ptr(),
            values: values.as_ptr(),
            wk: wk.as_ptr(),
            wq: wq.as_ptr(),
            wc: wc.as_ptr(),
            conv: conv.as_ptr(),
            state: state.as_mut_ptr(),
            tables: &tables as *const _ as *const u8,
            gates: gates.as_mut_ptr(),
            rows: &raw const rows,
        };
        unsafe {
            for task in 0..b * hc {
                fg(&call, task);
            }
            for task in 0..hh / chunk {
                fc(&call, task);
            }
        }
        for r in 0..b {
            assert_eq!(
                bits(&s[r * hh..(r + 1) * hh]),
                bits(&out1[start + r]),
                "PLE token {} (block of {b})",
                start + r
            );
        }
        start += b;
    }
    assert_eq!(bits(&state), bits(&state1), "PLE conv history");
}

/// A stand-in for the decode's row kernel (`(q, k, v, scores, out, n, scale, sink)`): `out[0] = n`,
/// `out[1] = k[0]`, `out[2]` = the first value of the last key row, `out[3]` = that of the last
/// value row, `out[4] = q[0]`.
fn probe_head(hd: usize) -> Vec<u8> {
    use iced_x86::code_asm::*;
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(word_ptr(r8), r9w).unwrap();
    a.mov(ax, word_ptr(rsi)).unwrap();
    a.mov(word_ptr(r8 + 2), ax).unwrap();
    a.lea(rax, ptr(r9 - 1)).unwrap();
    a.imul_3(rax, rax, (hd * 2) as i32).unwrap();
    a.mov(r10w, word_ptr(rsi + rax)).unwrap();
    a.mov(word_ptr(r8 + 4), r10w).unwrap();
    a.mov(r10w, word_ptr(rdx + rax)).unwrap();
    a.mov(word_ptr(r8 + 6), r10w).unwrap();
    a.mov(ax, word_ptr(rdi)).unwrap();
    a.mov(word_ptr(r8 + 8), ax).unwrap();
    a.ret().unwrap();
    a.assemble(0).unwrap()
}

#[test]
fn qsa_rows_match_one_row_kernels_across_blocks() {
    let (heads, dim, half, compress, groups, kv, hd, tasks) = (
        4usize, 128usize, 32usize, 4usize, 4usize, 2usize, 16usize, 3usize,
    );
    let eps = 1e-6f32;
    let total = 64usize;
    let selected = groups * compress + compress - 1;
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
    let one: Vec<memmap2::Mmap> = [
        QsaKernel::Query,
        QsaKernel::Key,
        QsaKernel::Score,
        QsaKernel::Select,
    ]
    .iter()
    .map(|&k| exec(&qsa::qsa(k, spec).unwrap().bytes))
    .collect();
    let run1: Vec<unsafe extern "sysv64" fn(*const QsaCall, usize)> = one
        .iter()
        .map(|p| unsafe { std::mem::transmute(p.as_ptr()) })
        .collect();
    let max_rows = 10usize;
    let kpos = exec(
        &qsa::qsa_rows(QsaRows::Positions { rows: max_rows }, spec)
            .unwrap()
            .bytes,
    );
    let rows_k: Vec<memmap2::Mmap> = [
        QsaRows::Query,
        QsaRows::Key,
        QsaRows::Score,
        QsaRows::Select,
        QsaRows::Mode,
    ]
    .iter()
    .map(|&k| exec(&qsa::qsa_rows(k, spec).unwrap().bytes))
    .collect();
    let fpos: unsafe extern "sysv64" fn(*const usize, *mut usize) =
        unsafe { std::mem::transmute(kpos.as_ptr()) };
    let frow: Vec<unsafe extern "sysv64" fn(*const QsaCall, usize)> = rows_k[..4]
        .iter()
        .map(|p| unsafe { std::mem::transmute(p.as_ptr()) })
        .collect();
    let fmode: unsafe extern "sysv64" fn(*const usize, *const usize, *mut usize, *mut usize) =
        unsafe { std::mem::transmute(rows_k[4].as_ptr()) };
    let attn = exec(
        &qsa::qsa_rows_attention(
            &probe_head(hd),
            None,
            None,
            QsaRowsAttentionSpec {
                heads: 8,
                kv_heads: kv,
                head_dim: hd,
                q_row: 8 * hd,
                q_head: hd,
                out_row: 8 * hd,
                selected,
            },
        )
        .unwrap()
        .bytes,
    );
    let fattn: unsafe extern "sysv64" fn(*const QsaRowsAttention, usize, *mut f32, *mut u16) =
        unsafe { std::mem::transmute(attn.as_ptr()) };
    let mut seed = 5u64;
    let cos: Vec<f32> = (0..total * half)
        .map(|i| ((i / half) as f32 * 0.01 * (1 + i % half) as f32).cos())
        .collect();
    let sin: Vec<f32> = (0..total * half)
        .map(|i| ((i / half) as f32 * 0.01 * (1 + i % half) as f32).sin())
        .collect();
    let wq: Vec<u16> = (0..dim).map(|_| bf16(rng(&mut seed) * 0.5)).collect();
    let wk: Vec<u16> = (0..dim).map(|_| bf16(rng(&mut seed) * 0.5)).collect();
    let width = (heads + 1) * dim;
    let qks: Vec<Vec<f32>> = (0..total)
        .map(|p| {
            (0..width)
                .map(|i| {
                    if (40..44).contains(&p) && i < heads * dim {
                        0.0
                    } else {
                        rng(&mut seed) * 2.0
                    }
                })
                .collect()
        })
        .collect();
    let stride = total * hd;
    let cache_k: Vec<u16> = (0..kv * stride).map(|i| i as u16).collect();
    let cache_v: Vec<u16> = (0..kv * stride).map(|i| (i as u16) ^ 0x8000).collect();
    let null_attention = AttentionCall {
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
    // The decode, token after token: per token its q, index and count.
    let (mut tail1, mut keys1) = (
        vec![0f32; compress * dim],
        vec![0f32; total / compress * dim],
    );
    let mut want: Vec<(Vec<f32>, Vec<u32>, usize)> = Vec::new();
    {
        let mut qk = vec![0f32; width];
        let mut q = vec![0f32; heads * dim];
        let mut scores = vec![0f32; total / compress + 1];
        let mut index = vec![0u32; selected];
        let mut count = [0usize; 2];
        let mut stats = [0u64; 2];
        let mut position = 0usize;
        let mut attention = null_attention;
        let mut sk = vec![0u16; kv * selected * hd];
        let mut sv = vec![0u16; kv * selected * hd];
        let call = QsaCall {
            position: &raw const position,
            qk: qk.as_ptr(),
            q: q.as_mut_ptr(),
            wq: wq.as_ptr(),
            wk: wk.as_ptr(),
            cos: cos.as_ptr(),
            sin: sin.as_ptr(),
            tail: tail1.as_mut_ptr(),
            keys: keys1.as_mut_ptr(),
            scores: scores.as_mut_ptr(),
            index: index.as_mut_ptr(),
            count: count.as_mut_ptr(),
            past: unsafe { count.as_mut_ptr().add(1) },
            attention: &raw mut attention,
            cache_keys: cache_k.as_ptr(),
            cache_values: cache_v.as_ptr(),
            cache_stride: stride,
            scratch_keys: sk.as_mut_ptr(),
            scratch_values: sv.as_mut_ptr(),
            scratch_stride: selected * hd,
            stats: stats.as_mut_ptr(),
        };
        for p in 0..total {
            qk.copy_from_slice(&qks[p]);
            unsafe {
                std::ptr::write_volatile(&raw mut position, p);
                for hh in 0..heads {
                    run1[0](&call, hh);
                }
                run1[1](&call, 0);
                for t in 0..tasks {
                    run1[2](&call, t);
                }
                run1[3](&call, 0);
            }
            want.push((q.clone(), index[..count[0]].to_vec(), count[0]));
        }
    }
    // The blocks.
    let (mut tail, mut keys) = (
        vec![0f32; compress * dim],
        vec![0f32; total / compress * dim],
    );
    let mut qk = vec![0f32; max_rows * width];
    let mut q = vec![0f32; max_rows * heads * dim];
    let gs = total / compress + 1;
    let mut scores = vec![0f32; max_rows * gs];
    let mut index = vec![0u32; max_rows * selected];
    let mut count = vec![0usize; max_rows * 2];
    let mut stats = vec![0u64; max_rows * 2];
    let mut positions = vec![0usize; max_rows];
    let mut dummies = vec![null_attention; max_rows];
    let qa: Vec<u16> = (0..max_rows * 8 * hd).map(|i| i as u16).collect();
    let mut out = vec![0u16; max_rows * 8 * hd];
    let mut scratch = vec![0u16; 2 * selected * hd];
    let mut fscores = vec![0f32; 64];
    let mut start = 0;
    let (mut sparse_blocks, mut dense_blocks) = (0, 0);
    for b in blocks(total) {
        for r in 0..b {
            qk[r * width..(r + 1) * width].copy_from_slice(&qks[start + r]);
        }
        let calls: Vec<QsaCall> = (0..max_rows)
            .map(|r| unsafe {
                QsaCall {
                    position: positions.as_ptr().add(r),
                    qk: qk.as_ptr().add(r * width),
                    q: q.as_mut_ptr().add(r * heads * dim),
                    wq: wq.as_ptr(),
                    wk: wk.as_ptr(),
                    cos: cos.as_ptr(),
                    sin: sin.as_ptr(),
                    tail: tail.as_mut_ptr(),
                    keys: keys.as_mut_ptr(),
                    scores: scores.as_mut_ptr().add(r * gs),
                    index: index.as_mut_ptr().add(r * selected),
                    count: count.as_mut_ptr().add(2 * r),
                    past: count.as_mut_ptr().add(2 * r + 1),
                    attention: dummies.as_mut_ptr().add(r),
                    cache_keys: cache_k.as_ptr(),
                    cache_values: cache_v.as_ptr(),
                    cache_stride: stride,
                    scratch_keys: std::ptr::null_mut(),
                    scratch_values: std::ptr::null_mut(),
                    scratch_stride: 0,
                    stats: stats.as_mut_ptr().add(2 * r),
                }
            })
            .collect();
        let (position, rows) = (start, b);
        let (mut dense, mut sparse) = (0usize, 0usize);
        unsafe {
            fpos(&position, positions.as_mut_ptr());
            for t in 0..b * heads {
                frow[0](calls.as_ptr(), t);
            }
            let fkey: unsafe extern "sysv64" fn(*const QsaCall, *const usize) =
                std::mem::transmute(rows_k[1].as_ptr());
            fkey(calls.as_ptr(), &rows);
            for t in 0..b * tasks {
                frow[2](calls.as_ptr(), t);
            }
            for t in 0..b {
                frow[3](calls.as_ptr(), t);
            }
            fmode(&position, &rows, &mut dense, &mut sparse);
        }
        let last_groups = (start + b) / compress;
        if last_groups <= groups {
            assert_eq!((dense, sparse), (b, 0), "block at {start}");
            dense_blocks += 1;
        } else {
            assert_eq!((dense, sparse), (0, b), "block at {start}");
            sparse_blocks += 1;
        }
        for r in 0..b {
            let p = start + r;
            assert_eq!(
                bits(&q[r * heads * dim..(r + 1) * heads * dim]),
                bits(&want[p].0),
                "query of {p}"
            );
            assert_eq!(count[2 * r], want[p].2, "count of {p}");
            assert_eq!(
                &index[r * selected..r * selected + count[2 * r]],
                &want[p].1[..],
                "selection of {p}"
            );
            if count[2 * r] > 0 {
                assert_eq!(count[2 * r + 1], count[2 * r] - 1);
            }
        }
        // The rows' attention: every row on the stand-in head, whatever the mode.
        let all = b;
        let rc = QsaRowsAttention {
            q: qa.as_ptr(),
            keys: cache_k.as_ptr(),
            values: cache_v.as_ptr(),
            kv_stride: stride,
            output: out.as_mut_ptr(),
            rows: &raw const all,
            position: &raw const position,
            index: index.as_ptr(),
            count: count.as_ptr(),
            scale: 1.0,
            sink: 0.0,
        };
        unsafe {
            for t in 0..b * kv {
                fattn(&rc, t, fscores.as_mut_ptr(), scratch.as_mut_ptr());
            }
        }
        for r in 0..b {
            let p = start + r;
            let seen: Vec<u32> = if want[p].2 == 0 {
                (0..=p as u32).collect()
            } else {
                want[p].1.clone()
            };
            for qh in 0..8 {
                let g = qh / 4;
                let o = &out[r * 8 * hd + qh * hd..][..5];
                let last = *seen.last().unwrap() as usize;
                assert_eq!(o[0] as usize, seen.len(), "row {p} head {qh}: keys seen");
                assert_eq!(
                    o[1],
                    cache_k[g * stride + seen[0] as usize * hd],
                    "row {p} head {qh}: first key"
                );
                assert_eq!(
                    o[2],
                    cache_k[g * stride + last * hd],
                    "row {p} head {qh}: last key"
                );
                assert_eq!(
                    o[3],
                    cache_v[g * stride + last * hd],
                    "row {p} head {qh}: last value"
                );
                assert_eq!(o[4], qa[r * 8 * hd + qh * hd], "row {p} head {qh}: query");
            }
        }
        start += b;
    }
    assert_eq!(bits(&tail), bits(&tail1), "tail");
    assert_eq!(bits(&keys), bits(&keys1), "compressed keys");
    assert!(
        sparse_blocks > 3 && dense_blocks > 3,
        "{dense_blocks} dense, {sparse_blocks} sparse blocks"
    );
}
