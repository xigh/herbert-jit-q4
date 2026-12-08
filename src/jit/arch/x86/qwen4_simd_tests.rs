//! Qwen4's 8-lane bodies (`execution/qwen4.rs`, `Knobs::qwen4_simd`) against the scalar ones
//! (x86-64, AVX2 + FMA): the same bits, on random values and on the exponential's special inputs
//! (±88, beyond its range, ±0, ±inf, NaN, subnormals), one-row kernels and row kernels.
use super::execution::qwen4;
use crate::jit::execution::abi::Qwen4Rows;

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

fn ok() -> bool {
    crate::core::isa::feature("avx2") && crate::core::isa::feature("fma")
}

const TABLES: crate::jit::execution::math_data::Tables = crate::jit::execution::math_data::TABLES;

/// Values for σ and the exponential: random at several scales, then the special inputs scattered.
fn values(n: usize, seed: &mut u64) -> Vec<f32> {
    let special = [
        0.0f32,
        -0.0,
        88.0,
        -88.0,
        88.72284,
        88.72285,
        88.7228,
        -103.97208,
        -103.97209,
        -103.972,
        89.0,
        -89.0,
        -100.0,
        -104.0,
        200.0,
        -200.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MIN_POSITIVE,
        1e-30,
        -1e-30,
        87.99999,
        -87.99999,
        1e38,
        -1e38,
    ];
    (0..n)
        .map(|i| match i % 7 {
            0 => special[(i / 7) % special.len()],
            1 => rng(seed) * 120.0,
            2 => rng(seed) * 30.0,
            _ => rng(seed) * 8.0,
        })
        .collect()
}

#[test]
fn activation_simd_matches_scalar() {
    if !ok() {
        return;
    }
    let mut seed = 5u64;
    let t = &TABLES as *const _ as u64;
    for count in [8usize, 64, 256] {
        // Each value times 4 (the 1/hc) back: the special inputs land again after the scaling.
        let dn: Vec<f32> = values(count, &mut seed).iter().map(|v| v * 4.0).collect();
        let (mut a, mut b) = (vec![0u16; count], vec![0u16; count]);
        let ks = exec(&qwen4::hc_act(count, true).unwrap().bytes);
        let kv = exec(&qwen4::hc_act_with(count, true, true).unwrap().bytes);
        let fs: unsafe extern "sysv64" fn(u64, *const f32, *mut u16, f32) =
            unsafe { std::mem::transmute(ks.as_ptr()) };
        let fv: unsafe extern "sysv64" fn(u64, *const f32, *mut u16, f32) =
            unsafe { std::mem::transmute(kv.as_ptr()) };
        unsafe {
            fs(t, dn.as_ptr(), a.as_mut_ptr(), 0.25);
            fv(t, dn.as_ptr(), b.as_mut_ptr(), 0.25);
        }
        assert_eq!(a, b, "activation of {count}");
    }
}

#[test]
fn mix_simd_matches_scalar() {
    if !ok() {
        return;
    }
    let (hc, h, count) = (4usize, 512usize, 128usize);
    let mut seed = 9u64;
    let t = &TABLES as *const _ as u64;
    let up = values(hc * h, &mut seed);
    let hn: Vec<u16> = (0..hc * h).map(|_| bf16(rng(&mut seed) * 2.0)).collect();
    let (mut a, mut b) = (vec![0u16; h], vec![0u16; h]);
    let ks = exec(&qwen4::hc_mix(hc, h, count, true).unwrap().bytes);
    let kv = exec(&qwen4::hc_mix_with(hc, h, count, true, true).unwrap().bytes);
    let fs: unsafe extern "sysv64" fn(u64, *const f32, *const u16, *mut u16, f32) =
        unsafe { std::mem::transmute(ks.as_ptr()) };
    let fv: unsafe extern "sysv64" fn(u64, *const f32, *const u16, *mut u16, f32) =
        unsafe { std::mem::transmute(kv.as_ptr()) };
    unsafe {
        for c in 0..h / count {
            fs(
                t,
                up.as_ptr().add(c * count),
                hn.as_ptr().add(c * count),
                a.as_mut_ptr().add(c * count),
                0.25,
            );
            fv(
                t,
                up.as_ptr().add(c * count),
                hn.as_ptr().add(c * count),
                b.as_mut_ptr().add(c * count),
                0.25,
            );
        }
    }
    assert_eq!(a, b, "mix");
    // Rows: the 8-lane row kernel against the scalar one-row kernel.
    let rows = 3;
    let up = values(rows * hc * h, &mut seed);
    let hn: Vec<u16> = (0..rows * hc * h)
        .map(|_| bf16(rng(&mut seed) * 2.0))
        .collect();
    let (mut a, mut b) = (vec![0u16; rows * h], vec![0u16; rows * h]);
    let kr = exec(
        &qwen4::rows_with(Qwen4Rows::Mix { hc, h, count }, true, true)
            .unwrap()
            .bytes,
    );
    let fr: unsafe extern "sysv64" fn(u64, *const f32, *const u16, *mut u16, usize, f32) =
        unsafe { std::mem::transmute(kr.as_ptr()) };
    unsafe {
        for r in 0..rows {
            for c in 0..h / count {
                let o = r * hc * h + c * count;
                fs(
                    t,
                    up.as_ptr().add(o),
                    hn.as_ptr().add(o),
                    a.as_mut_ptr().add(r * h + c * count),
                    0.25,
                );
            }
        }
        for task in 0..rows * (h / count) {
            fr(t, up.as_ptr(), hn.as_ptr(), b.as_mut_ptr(), task, 0.25);
        }
    }
    assert_eq!(a, b, "mix rows");
}

#[test]
fn injection_simd_matches_scalar() {
    if !ok() {
        return;
    }
    let (hc, h) = (4usize, 512usize);
    let part = h / hc;
    let mut seed = 13u64;
    let t = &TABLES as *const _ as u64;
    let gates = values(64, &mut seed);
    for clear in [false, true] {
        let zl = if clear { part } else { 0 };
        let ks = exec(&qwen4::hc_inject(h, zl, true).unwrap().bytes);
        let kv = exec(&qwen4::hc_inject_with(h, zl, true, true).unwrap().bytes);
        let fs: unsafe extern "sysv64" fn(u64, *mut f32, *const u16, *const f32, *mut u16, f32) =
            unsafe { std::mem::transmute(ks.as_ptr()) };
        let fv: unsafe extern "sysv64" fn(u64, *mut f32, *const u16, *const f32, *mut u16, f32) =
            unsafe { std::mem::transmute(kv.as_ptr()) };
        for g in &gates {
            let y: Vec<u16> = (0..h).map(|_| bf16(rng(&mut seed) * 4.0)).collect();
            let x: Vec<f32> = (0..h).map(|_| rng(&mut seed) * 3.0).collect();
            let (mut xa, mut xb) = (x.clone(), x.clone());
            let (mut za, mut zb) = (vec![7u16; part], vec![7u16; part]);
            let (pa, pb) = if clear {
                (za.as_mut_ptr(), zb.as_mut_ptr())
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut())
            };
            unsafe {
                fs(t, xa.as_mut_ptr(), y.as_ptr(), g, pa, 0.25);
                fv(t, xb.as_mut_ptr(), y.as_ptr(), g, pb, 0.25);
            }
            assert_eq!(bits(&xa), bits(&xb), "injection, gate {g}");
            assert_eq!(za, zb, "injection's clear");
        }
        // Rows.
        let rows = 3;
        let y: Vec<u16> = (0..rows * h).map(|_| bf16(rng(&mut seed) * 4.0)).collect();
        let gate: Vec<f32> = (0..rows * 16).map(|i| gates[i % gates.len()]).collect();
        let x: Vec<f32> = (0..rows * hc * h).map(|_| rng(&mut seed) * 3.0).collect();
        let (mut xa, mut xb) = (x.clone(), x.clone());
        let (mut za, mut zb) = (vec![7u16; rows * h], vec![7u16; rows * h]);
        let kr = exec(
            &qwen4::rows_with(
                Qwen4Rows::Inject {
                    hc,
                    h,
                    zero_len: zl,
                },
                true,
                true,
            )
            .unwrap()
            .bytes,
        );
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
                        za.as_mut_ptr().add(r * h + s * part)
                    } else {
                        std::ptr::null_mut()
                    };
                    fs(
                        t,
                        xa.as_mut_ptr().add(r * hc * h + s * h),
                        y.as_ptr().add(r * h),
                        gate.as_ptr().add(r * 16 + s),
                        z,
                        0.25,
                    );
                }
            }
            let z = if clear {
                zb.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            for task in 0..rows * hc {
                fr(t, xb.as_mut_ptr(), y.as_ptr(), gate.as_ptr(), z, task, 0.25);
            }
        }
        assert_eq!(bits(&xa), bits(&xb), "injection rows (clear {clear})");
        assert_eq!(za, zb, "injection rows' clear (clear {clear})");
    }
}

#[test]
fn norm_simd_matches_scalar() {
    if !ok() {
        return;
    }
    let (hc, h, rows) = (4usize, 512usize, 3usize);
    let hh = hc * h;
    let mut seed = 17u64;
    let mut x: Vec<f32> = (0..rows * hh).map(|_| rng(&mut seed) * 3.0).collect();
    // Large, tiny and subnormal values in the sums.
    for (i, v) in [1e30f32, -1e-30, f32::from_bits(3), 65504.0, -7e-39]
        .iter()
        .enumerate()
    {
        x[i * 97 + 5] = *v;
    }
    let w: Vec<u16> = (0..hh).map(|_| bf16(rng(&mut seed) * 0.5)).collect();
    let ks = exec(&qwen4::hc_norm(h).unwrap().bytes);
    let kv = exec(&qwen4::hc_norm_with(h, true).unwrap().bytes);
    let fs: unsafe extern "sysv64" fn(*const f32, *const u16, *mut u16, f32) =
        unsafe { std::mem::transmute(ks.as_ptr()) };
    let fv: unsafe extern "sysv64" fn(*const f32, *const u16, *mut u16, f32) =
        unsafe { std::mem::transmute(kv.as_ptr()) };
    let (mut a, mut b) = (vec![0u16; rows * hh], vec![0u16; rows * hh]);
    unsafe {
        for r in 0..rows {
            for s in 0..hc {
                let o = r * hh + s * h;
                fs(
                    x.as_ptr().add(o),
                    w.as_ptr().add(s * h),
                    a.as_mut_ptr().add(o),
                    1e-6,
                );
                fv(
                    x.as_ptr().add(o),
                    w.as_ptr().add(s * h),
                    b.as_mut_ptr().add(o),
                    1e-6,
                );
            }
        }
    }
    assert_eq!(a, b, "norm");
    // Rows, one task per (row, stream) and one task per row.
    for kind in [Qwen4Rows::Norm { hc, h }, Qwen4Rows::NormStreams { hc, h }] {
        let per_row = if matches!(kind, Qwen4Rows::Norm { .. }) {
            hc
        } else {
            1
        };
        let kr = exec(&qwen4::rows_with(kind, true, true).unwrap().bytes);
        let fr: unsafe extern "sysv64" fn(*const f32, *const u16, *mut u16, usize, f32) =
            unsafe { std::mem::transmute(kr.as_ptr()) };
        let mut c = vec![0u16; rows * hh];
        unsafe {
            for task in 0..rows * per_row {
                fr(x.as_ptr(), w.as_ptr(), c.as_mut_ptr(), task, 1e-6);
            }
        }
        assert_eq!(a, c, "norm rows {kind:?}");
    }
}

#[test]
fn gated_norm_sigmoid_simd_matches_scalar() {
    if !ok() {
        return;
    }
    let dim = 128;
    let mut seed = 23u64;
    let t = &TABLES as *const _ as u64;
    let ks = exec(
        &super::execution::delta_scalar::gated_norm_with(dim, true, true)
            .unwrap()
            .bytes,
    );
    let kv = exec(&qwen4::gated_norm_sigmoid_simd(dim).unwrap().bytes);
    type F = unsafe extern "sysv64" fn(*mut f32, *const f32, *const u16, *mut u16, usize, u64, f32);
    let fs: F = unsafe { std::mem::transmute(ks.as_ptr()) };
    let fv: F = unsafe { std::mem::transmute(kv.as_ptr()) };
    for _ in 0..8 {
        let x: Vec<f32> = (0..dim).map(|_| rng(&mut seed) * 3.0).collect();
        let z = values(dim, &mut seed);
        let w: Vec<u16> = (0..dim).map(|_| bf16(1.0 + rng(&mut seed) * 0.5)).collect();
        let (mut xa, mut xb) = (x.clone(), x.clone());
        let (mut oa, mut ob) = (vec![0u16; dim], vec![0u16; dim]);
        unsafe {
            fs(
                xa.as_mut_ptr(),
                z.as_ptr(),
                w.as_ptr(),
                oa.as_mut_ptr(),
                1,
                t,
                1e-6,
            );
            fv(
                xb.as_mut_ptr(),
                z.as_ptr(),
                w.as_ptr(),
                ob.as_mut_ptr(),
                1,
                t,
                1e-6,
            );
        }
        assert_eq!(bits(&xa), bits(&xb), "gated norm σ: f32");
        assert_eq!(oa, ob, "gated norm σ: bf16");
    }
}

/// `InjectNorm` against the two row kernels it replaces (`Inject` then `NormStreams`), with and
/// without the clear.
#[test]
fn inject_norm_matches_inject_then_norm() {
    if !ok() {
        return;
    }
    use crate::jit::execution::abi::Qwen4InjectNormCall;
    let (hc, h, rows) = (4usize, 512usize, 3usize);
    let hh = hc * h;
    let mut seed = 29u64;
    let t = &TABLES as *const _ as u64;
    let ki = exec(
        &qwen4::rows_with(
            Qwen4Rows::Inject {
                hc,
                h,
                zero_len: h / hc,
            },
            true,
            true,
        )
        .unwrap()
        .bytes,
    );
    let ki0 = exec(
        &qwen4::rows_with(Qwen4Rows::Inject { hc, h, zero_len: 0 }, true, true)
            .unwrap()
            .bytes,
    );
    let kn = exec(
        &qwen4::rows_with(Qwen4Rows::NormStreams { hc, h }, true, true)
            .unwrap()
            .bytes,
    );
    let kf = exec(
        &qwen4::rows_with(Qwen4Rows::InjectNorm { hc, h }, true, true)
            .unwrap()
            .bytes,
    );
    let fi: unsafe extern "sysv64" fn(u64, *mut f32, *const u16, *const f32, *mut u16, usize, f32) =
        unsafe { std::mem::transmute(ki.as_ptr()) };
    let fi0: unsafe extern "sysv64" fn(
        u64,
        *mut f32,
        *const u16,
        *const f32,
        *mut u16,
        usize,
        f32,
    ) = unsafe { std::mem::transmute(ki0.as_ptr()) };
    let fn_: unsafe extern "sysv64" fn(*const f32, *const u16, *mut u16, usize, f32) =
        unsafe { std::mem::transmute(kn.as_ptr()) };
    let ff: unsafe extern "sysv64" fn(*const Qwen4InjectNormCall, usize) =
        unsafe { std::mem::transmute(kf.as_ptr()) };
    for clear in [false, true] {
        let y: Vec<u16> = (0..rows * h).map(|_| bf16(rng(&mut seed) * 4.0)).collect();
        let gate = values(rows * 16, &mut seed);
        let x: Vec<f32> = (0..rows * hh).map(|_| rng(&mut seed) * 3.0).collect();
        let w: Vec<u16> = (0..hh).map(|_| bf16(rng(&mut seed) * 0.5)).collect();
        let (mut xa, mut xb) = (x.clone(), x.clone());
        let (mut za, mut zb) = (vec![7u16; rows * h], vec![7u16; rows * h]);
        let (mut ha, mut hb) = (vec![0u16; rows * hh], vec![0u16; rows * hh]);
        unsafe {
            let z = if clear {
                za.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            for task in 0..rows * hc {
                if clear {
                    fi(t, xa.as_mut_ptr(), y.as_ptr(), gate.as_ptr(), z, task, 0.25)
                } else {
                    fi0(t, xa.as_mut_ptr(), y.as_ptr(), gate.as_ptr(), z, task, 0.25)
                }
            }
            for r in 0..rows {
                fn_(xa.as_ptr(), w.as_ptr(), ha.as_mut_ptr(), r, 1e-6);
            }
            let call = Qwen4InjectNormCall {
                tables: t as *const u8,
                streams: xb.as_mut_ptr(),
                y: y.as_ptr(),
                gate: gate.as_ptr(),
                zero: if clear {
                    zb.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                w: w.as_ptr(),
                hn: hb.as_mut_ptr(),
                eps: 1e-6,
                inv: 0.25,
                quant: std::ptr::null_mut(),
            };
            for r in (0..rows).rev() {
                ff(&call, r);
            }
        }
        assert_eq!(bits(&xa), bits(&xb), "inject-norm streams (clear {clear})");
        assert_eq!(za, zb, "inject-norm clear (clear {clear})");
        assert_eq!(ha, hb, "inject-norm hn (clear {clear})");
    }
}

/// `InjectNormStream` (the decode's fused node, one task per stream) against the decode's two
/// one-row kernels it replaces (`hc_inject_with` then `hc_norm_with`, each one task per stream),
/// with and without the clear.
#[test]
fn inject_norm_stream_matches_inject_then_norm() {
    if !ok() {
        return;
    }
    use crate::jit::execution::abi::Qwen4InjectNormCall;
    let (hc, h) = (4usize, 512usize);
    let (hh, part) = (hc * h, h / hc);
    let mut seed = 31u64;
    let t = &TABLES as *const _ as u64;
    let ki = exec(&qwen4::hc_inject_with(h, part, true, true).unwrap().bytes);
    let ki0 = exec(&qwen4::hc_inject_with(h, 0, true, true).unwrap().bytes);
    let kn = exec(&qwen4::hc_norm_with(h, true).unwrap().bytes);
    let kf = exec(
        &qwen4::rows_with(Qwen4Rows::InjectNormStream { hc, h }, true, true)
            .unwrap()
            .bytes,
    );
    let fi: unsafe extern "sysv64" fn(u64, *mut f32, *const u16, *const f32, *mut u16, f32) =
        unsafe { std::mem::transmute(ki.as_ptr()) };
    let fi0: unsafe extern "sysv64" fn(u64, *mut f32, *const u16, *const f32, *mut u16, f32) =
        unsafe { std::mem::transmute(ki0.as_ptr()) };
    let fn_: unsafe extern "sysv64" fn(*const f32, *const u16, *mut u16, f32) =
        unsafe { std::mem::transmute(kn.as_ptr()) };
    let ff: unsafe extern "sysv64" fn(*const Qwen4InjectNormCall, usize) =
        unsafe { std::mem::transmute(kf.as_ptr()) };
    for round in 0..4 {
        let clear = round % 2 == 1;
        let y: Vec<u16> = (0..h).map(|_| bf16(rng(&mut seed) * 4.0)).collect();
        let gate = values(16, &mut seed);
        let x: Vec<f32> = (0..hh).map(|_| rng(&mut seed) * 3.0).collect();
        let w: Vec<u16> = (0..hh).map(|_| bf16(rng(&mut seed) * 0.5)).collect();
        let (mut xa, mut xb) = (x.clone(), x.clone());
        let (mut za, mut zb) = (vec![7u16; h], vec![7u16; h]);
        let (mut ha, mut hb) = (vec![0u16; hh], vec![0u16; hh]);
        unsafe {
            for s in 0..hc {
                let z = if clear {
                    za.as_mut_ptr().add(s * part)
                } else {
                    std::ptr::null_mut()
                };
                if clear {
                    fi(
                        t,
                        xa.as_mut_ptr().add(s * h),
                        y.as_ptr(),
                        gate.as_ptr().add(s),
                        z,
                        0.25,
                    )
                } else {
                    fi0(
                        t,
                        xa.as_mut_ptr().add(s * h),
                        y.as_ptr(),
                        gate.as_ptr().add(s),
                        z,
                        0.25,
                    )
                }
            }
            for s in 0..hc {
                fn_(
                    xa.as_ptr().add(s * h),
                    w.as_ptr().add(s * h),
                    ha.as_mut_ptr().add(s * h),
                    1e-6,
                );
            }
            let call = Qwen4InjectNormCall {
                tables: t as *const u8,
                streams: xb.as_mut_ptr(),
                y: y.as_ptr(),
                gate: gate.as_ptr(),
                zero: if clear {
                    zb.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                w: w.as_ptr(),
                hn: hb.as_mut_ptr(),
                eps: 1e-6,
                inv: 0.25,
                quant: std::ptr::null_mut(),
            };
            for s in (0..hc).rev() {
                ff(&call, s);
            }
        }
        assert_eq!(
            bits(&xa),
            bits(&xb),
            "inject-norm stream: streams (clear {clear})"
        );
        assert_eq!(za, zb, "inject-norm stream: clear (clear {clear})");
        assert_eq!(ha, hb, "inject-norm stream: hn (clear {clear})");
    }
}

/// `int8::quantize_chunks` (a row by chunks of groups, one task each) against `int8::quantize` (one
/// task a row): the same bytes, for every chunk count that divides the groups.
#[test]
fn quantize_chunks_match_one_task() {
    if !ok() {
        return;
    }
    use super::execution::int8;
    use crate::jit::execution::abi::PackCall;
    let mut seed = 37u64;
    for k in [256usize, 2048, 8192] {
        let rows = 2usize;
        let row_bytes = crate::jit::int8::a_row_bytes(k);
        let mut x: Vec<u16> = (0..rows * k).map(|_| bf16(rng(&mut seed) * 3.0)).collect();
        // A group of zeros and one of tiny values.
        x[..32].fill(0);
        x[32..64].iter_mut().for_each(|v| *v = bf16(1e-22));
        let one = exec(&int8::quantize(k).unwrap().bytes);
        let f1: unsafe extern "sysv64" fn(*const PackCall, usize) =
            unsafe { std::mem::transmute(one.as_ptr()) };
        let mut want = vec![0u8; rows * row_bytes];
        let n = rows;
        let call = PackCall {
            source: x.as_ptr(),
            dest: want.as_mut_ptr().cast(),
            rows: &n,
        };
        for r in 0..rows {
            unsafe { f1(&call, r) };
        }
        let groups = k / crate::jit::int8::GROUP;
        for chunks in (2..=groups).filter(|c| groups.is_multiple_of(*c)) {
            let kc = exec(&int8::quantize_chunks(k, chunks).unwrap().bytes);
            let fc: unsafe extern "sysv64" fn(*const PackCall, usize) =
                unsafe { std::mem::transmute(kc.as_ptr()) };
            let mut got = vec![0u8; rows * row_bytes];
            let call = PackCall {
                source: x.as_ptr(),
                dest: got.as_mut_ptr().cast(),
                rows: &n,
            };
            for t in (0..rows * chunks).rev() {
                unsafe { fc(&call, t) };
            }
            assert_eq!(want, got, "k {k}, {chunks} chunks");
        }
    }
}

/// `InjectNorm` and `InjectNormStream` with `quant` (`Knobs::qwen4_norm_quant`): the int8
/// activations they write are `int8::quantize`'s of the normed rows they write.
#[test]
fn inject_norm_quant_matches_quantize() {
    if !ok() {
        return;
    }
    use super::execution::int8;
    use crate::jit::execution::abi::{PackCall, Qwen4InjectNormCall};
    let (hc, h, rows) = (4usize, 512usize, 3usize);
    let hh = hc * h;
    let rb = crate::jit::int8::a_row_bytes(hh);
    let mut seed = 41u64;
    let t = &TABLES as *const _ as u64;
    let kq = exec(&int8::quantize(hh).unwrap().bytes);
    let fq: unsafe extern "sysv64" fn(*const PackCall, usize) =
        unsafe { std::mem::transmute(kq.as_ptr()) };
    for stream in [false, true] {
        let rows = if stream { 1 } else { rows };
        let kind = if stream {
            Qwen4Rows::InjectNormStream { hc, h }
        } else {
            Qwen4Rows::InjectNorm { hc, h }
        };
        let kf = exec(&qwen4::rows_with(kind, true, true).unwrap().bytes);
        let ff: unsafe extern "sysv64" fn(*const Qwen4InjectNormCall, usize) =
            unsafe { std::mem::transmute(kf.as_ptr()) };
        let y: Vec<u16> = (0..rows * h).map(|_| bf16(rng(&mut seed) * 4.0)).collect();
        let gate = values(rows * 16, &mut seed);
        let mut x: Vec<f32> = (0..rows * hh).map(|_| rng(&mut seed) * 3.0).collect();
        let w: Vec<u16> = (0..hh).map(|_| bf16(rng(&mut seed) * 0.5)).collect();
        let mut hn = vec![0u16; rows * hh];
        let mut got = vec![0u8; rows * rb];
        let call = Qwen4InjectNormCall {
            tables: t as *const u8,
            streams: x.as_mut_ptr(),
            y: y.as_ptr(),
            gate: gate.as_ptr(),
            zero: std::ptr::null_mut(),
            w: w.as_ptr(),
            hn: hn.as_mut_ptr(),
            eps: 1e-6,
            inv: 0.25,
            quant: got.as_mut_ptr(),
        };
        let tasks = if stream { hc } else { rows };
        for task in (0..tasks).rev() {
            unsafe { ff(&call, task) };
        }
        let mut want = vec![0u8; rows * rb];
        let n = rows;
        let pc = PackCall {
            source: hn.as_ptr(),
            dest: want.as_mut_ptr().cast(),
            rows: &n,
        };
        for r in 0..rows {
            unsafe { fq(&pc, r) };
        }
        assert_eq!(want, got, "fused quantization (stream {stream})");
    }
}

/// `hc_act_quant` (`Knobs::qwen4_act_quant`, four tasks of a row) against `hc_act_with` then
/// `int8::quantize`.
#[test]
fn act_quant_matches_act_then_quantize() {
    if !ok() {
        return;
    }
    use super::execution::int8;
    use crate::jit::execution::abi::PackCall;
    let (lr, parts) = (256usize, 4usize);
    let chunk = lr / parts;
    let mut seed = 43u64;
    let t = &TABLES as *const _ as u64;
    let dn: Vec<f32> = values(lr, &mut seed).iter().map(|v| v * 4.0).collect();
    let ka = exec(&qwen4::hc_act_with(chunk, true, true).unwrap().bytes);
    let kq = exec(&int8::quantize(lr).unwrap().bytes);
    let kf = exec(&qwen4::hc_act_quant(chunk).unwrap().bytes);
    let fa: unsafe extern "sysv64" fn(u64, *const f32, *mut u16, f32) =
        unsafe { std::mem::transmute(ka.as_ptr()) };
    let fq: unsafe extern "sysv64" fn(*const PackCall, usize) =
        unsafe { std::mem::transmute(kq.as_ptr()) };
    let ff: unsafe extern "sysv64" fn(u64, *const f32, *mut u16, *mut u8, *mut u8, f32) =
        unsafe { std::mem::transmute(kf.as_ptr()) };
    let rb = crate::jit::int8::a_row_bytes(lr);
    let (mut ua, mut ub) = (vec![0u16; lr], vec![0u16; lr]);
    let (mut qa, mut qb) = (vec![0u8; rb], vec![0u8; rb]);
    unsafe {
        for p in 0..parts {
            fa(
                t,
                dn.as_ptr().add(p * chunk),
                ua.as_mut_ptr().add(p * chunk),
                0.25,
            );
        }
        let n = 1usize;
        let pc = PackCall {
            source: ua.as_ptr(),
            dest: qa.as_mut_ptr().cast(),
            rows: &n,
        };
        fq(&pc, 0);
        for p in (0..parts).rev() {
            ff(
                t,
                dn.as_ptr().add(p * chunk),
                ub.as_mut_ptr().add(p * chunk),
                qb.as_mut_ptr().add(p * chunk),
                qb.as_mut_ptr().add(lr + p * chunk / 32 * 8),
                0.25,
            );
        }
    }
    assert_eq!(ua, ub, "activation");
    assert_eq!(qa, qb, "quantized activation");
}
