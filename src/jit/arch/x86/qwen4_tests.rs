//! Qwen4's kernels (`execution/qwen4.rs`) against an f64 reference of transformers'
//! `Qwen4MoeTextGatedResidual` and `Qwen4MoeTextPLELayer` (x86-64), on random values: the mixer's
//! norm, activation, mix and injection, and the PLE over several steps (its conv history).
use super::execution::qwen4;
use crate::jit::execution::abi::Qwen4PleCall;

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

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Largest gap relative to `1 + |reference|`.
fn worst(got: &[f32], want: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .map(|(&g, &w)| (g as f64 - w).abs() / (1.0 + w.abs()))
        .fold(0.0, f64::max)
}

const TABLES: crate::jit::execution::math_data::Tables = crate::jit::execution::math_data::TABLES;

#[test]
fn stream_norm_matches_reference() {
    let h = 2048;
    let mut seed = 7u64;
    let x: Vec<f32> = (0..h).map(|_| rng(&mut seed) * 3.0).collect();
    let w: Vec<u16> = (0..h).map(|_| bf16(rng(&mut seed) * 0.5)).collect();
    let mut hn = vec![0u16; h];
    let k = qwen4::hc_norm(h).unwrap();
    let page = exec(&k.bytes);
    let run: unsafe extern "sysv64" fn(*const f32, *const u16, *mut u16, f32) =
        unsafe { std::mem::transmute(page.as_ptr()) };
    unsafe { run(x.as_ptr(), w.as_ptr(), hn.as_mut_ptr(), 1e-6) };
    let ms: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / h as f64;
    let r = 1.0 / (ms + 1e-6).sqrt();
    let want: Vec<f64> = (0..h)
        .map(|i| x[i] as f64 * r * (1.0 + f(w[i]) as f64))
        .collect();
    let got: Vec<f32> = hn.iter().map(|&b| f(b)).collect();
    let e = worst(&got, &want);
    assert!(e < 4e-3, "stream norm: {e}");
}

#[test]
fn activation_mix_and_injection_match_reference() {
    let (hc, h, lr) = (4usize, 2048usize, 256usize);
    let mut seed = 11u64;
    let tables = TABLES;
    let t = &tables as *const _ as u64;
    // u = bf16(silu(dn / hc)).
    let dn: Vec<f32> = (0..lr + 16).map(|_| rng(&mut seed) * 12.0).collect();
    let mut u = vec![0u16; lr];
    let k = qwen4::hc_act(lr, true).unwrap();
    let page = exec(&k.bytes);
    let run: unsafe extern "sysv64" fn(u64, *const f32, *mut u16, f32) =
        unsafe { std::mem::transmute(page.as_ptr()) };
    unsafe { run(t, dn.as_ptr(), u.as_mut_ptr(), 1.0 / hc as f32) };
    let want: Vec<f64> = (0..lr)
        .map(|i| {
            let d = dn[i] as f64 / hc as f64;
            d * sig(d)
        })
        .collect();
    let e = worst(&u.iter().map(|&b| f(b)).collect::<Vec<_>>(), &want);
    assert!(e < 4e-3, "activation: {e}");
    // xn = bf16(Σ_s σ(up_s)·hn_s / hc), 128 columns from column 256.
    let up: Vec<f32> = (0..hc * h).map(|_| rng(&mut seed) * 8.0).collect();
    let hn: Vec<u16> = (0..hc * h).map(|_| bf16(rng(&mut seed) * 2.0)).collect();
    let mut xn = vec![0u16; h];
    let k = qwen4::hc_mix(hc, h, 128, true).unwrap();
    let page = exec(&k.bytes);
    let run: unsafe extern "sysv64" fn(u64, *const f32, *const u16, *mut u16, f32) =
        unsafe { std::mem::transmute(page.as_ptr()) };
    unsafe {
        run(
            t,
            up.as_ptr().add(256),
            hn.as_ptr().add(256),
            xn.as_mut_ptr().add(256),
            1.0 / hc as f32,
        )
    };
    let want: Vec<f64> = (256..384)
        .map(|i| {
            (0..hc)
                .map(|s| sig(up[s * h + i] as f64) * f(hn[s * h + i]) as f64)
                .sum::<f64>()
                / hc as f64
        })
        .collect();
    let e = worst(
        &xn[256..384].iter().map(|&b| f(b)).collect::<Vec<_>>(),
        &want,
    );
    assert!(e < 4e-3, "mix: {e}");
    assert!(
        xn[..256].iter().chain(&xn[384..]).all(|&b| b == 0),
        "mix wrote outside its columns"
    );
    // x_s += 2σ(dn[lr + s] / hc)·y, then a quarter of `zero` cleared.
    let x0: Vec<f32> = (0..h).map(|_| rng(&mut seed) * 4.0).collect();
    let y: Vec<u16> = (0..h).map(|_| bf16(rng(&mut seed))).collect();
    let mut x = x0.clone();
    let mut zero = vec![0x3f80u16; h];
    let k = qwen4::hc_inject(h, h / hc, true).unwrap();
    let page = exec(&k.bytes);
    let run: unsafe extern "sysv64" fn(u64, *mut f32, *const u16, *const f32, *mut u16, f32) =
        unsafe { std::mem::transmute(page.as_ptr()) };
    let s = 2;
    unsafe {
        run(
            t,
            x.as_mut_ptr(),
            y.as_ptr(),
            dn.as_ptr().add(lr + s),
            zero.as_mut_ptr().add(s * h / hc),
            1.0 / hc as f32,
        )
    };
    let g = 2.0 * sig(dn[lr + s] as f64 / hc as f64);
    let want: Vec<f64> = (0..h).map(|i| x0[i] as f64 + g * f(y[i]) as f64).collect();
    let e = worst(&x, &want);
    assert!(e < 1e-5, "inject: {e}");
    assert!(
        (0..h).all(|i| (zero[i] == 0) == (i / (h / hc) == s)),
        "inject cleared the wrong quarter"
    );
    // The first block: every stream the embedding.
    let mut x = vec![0f32; h];
    let k = qwen4::hc_init(h).unwrap();
    let page = exec(&k.bytes);
    let run: unsafe extern "sysv64" fn(*mut f32, *const u16) =
        unsafe { std::mem::transmute(page.as_ptr()) };
    unsafe { run(x.as_mut_ptr(), y.as_ptr()) };
    assert!((0..h).all(|i| x[i] == f(y[i])));
}

#[test]
fn ple_matches_reference_over_steps() {
    let (hc, h, taps, dil) = (4usize, 256usize, 4usize, 3usize);
    let hist = (taps - 1) * dil;
    let eps = 1e-6f32;
    let mut seed = 5u64;
    let tables = TABLES;
    let wk: Vec<u16> = (0..hc * h).map(|_| bf16(rng(&mut seed) * 0.3)).collect();
    let wq: Vec<u16> = (0..hc * h).map(|_| bf16(rng(&mut seed) * 0.3)).collect();
    let wc: Vec<u16> = (0..hc * h).map(|_| bf16(rng(&mut seed) * 0.3)).collect();
    let conv: Vec<f32> = (0..hc * h * taps).map(|_| rng(&mut seed) * 0.5).collect();
    let mut streams: Vec<f32> = (0..hc * h).map(|_| rng(&mut seed) * 2.0).collect();
    let mut want: Vec<f64> = streams.iter().map(|&v| v as f64).collect();
    let mut state = vec![0f32; hc * h * hist];
    // The reference's inputs of the conv, per channel, every step (oldest first).
    let mut inputs: Vec<Vec<f64>> = vec![Vec::new(); hc * h];
    let k = qwen4::ple(hc, h, taps, dil, eps, true).unwrap();
    let page = exec(&k.bytes);
    let run: unsafe extern "sysv64" fn(*const Qwen4PleCall, usize) =
        unsafe { std::mem::transmute(page.as_ptr()) };
    for step in 0..7 {
        let kv: Vec<f32> = (0..(hc + 1) * h)
            .map(|_| rng(&mut seed) * if step == 3 { 0.0 } else { 1.5 })
            .collect();
        let call = Qwen4PleCall {
            streams: streams.as_mut_ptr(),
            kv: kv.as_ptr(),
            wk: wk.as_ptr(),
            wq: wq.as_ptr(),
            wc: wc.as_ptr(),
            conv: conv.as_ptr(),
            state: state.as_mut_ptr(),
            tables: &tables as *const _ as *const u8,
        };
        // The reference, from the streams before this step (the kernel reads them as they are).
        let q: Vec<f64> = streams.iter().map(|&v| v as f64).collect();
        let rms =
            |v: &[f64]| 1.0 / (v.iter().map(|x| x * x).sum::<f64>() / h as f64 + eps as f64).sqrt();
        let mut next = want.clone();
        for s in 0..hc {
            let kk: Vec<f64> = (0..h).map(|i| kv[s * h + i] as f64).collect();
            let qq = &q[s * h..(s + 1) * h];
            let (rk, rq) = (rms(&kk), rms(qq));
            let dot: f64 = (0..h)
                .map(|i| {
                    kk[i]
                        * rk
                        * (1.0 + f(wk[s * h + i]) as f64)
                        * qq[i]
                        * rq
                        * (1.0 + f(wq[s * h + i]) as f64)
                })
                .sum();
            let g = dot / (h as f64).sqrt();
            let g = g.abs().max(1e-6).sqrt()
                * if g > 0.0 {
                    1.0
                } else if g < 0.0 {
                    -1.0
                } else {
                    0.0
                };
            let gate = sig(g);
            let gv: Vec<f64> = (0..h).map(|i| gate * kv[hc * h + i] as f64).collect();
            let rg = rms(&gv);
            for i in 0..h {
                let c = s * h + i;
                let gvn = gv[i] * rg * (1.0 + f(wc[c]) as f64);
                inputs[c].push(gvn);
                let n = inputs[c].len();
                let mut acc = 0.0;
                for j in 0..taps {
                    let back = (taps - 1 - j) * dil;
                    let x = if n > back {
                        inputs[c][n - 1 - back]
                    } else {
                        0.0
                    };
                    acc += conv[c * taps + j] as f64 * x;
                }
                next[c] = want[c] + gv[i] + acc * sig(acc);
            }
        }
        unsafe {
            for s in 0..hc {
                run(&call, s);
            }
        }
        want = next;
        let e = worst(&streams, &want);
        assert!(e < 2e-4, "PLE step {step}: {e}");
        // The kernel's streams go on from its own values (the reference from its own: the gap does
        // not compound here).
        want = streams.iter().map(|&v| v as f64).collect();
    }
}
