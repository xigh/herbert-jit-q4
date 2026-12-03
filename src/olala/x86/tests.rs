//! Olala's emitted kernels (x86-64; a copy of `olala/tests.rs` with the x86 Q4 layout: codes `q +
//! 8`, scale not divided by 16, activation groups of scale + code sum) against scalar references:
//! sin/cos against f64, the two matrix products, the row kernels, the Mamba-3 block form (one head,
//! blocks of 64 and token by token) against the per-token recurrence of OLALA.md §2.4, the router.
use super::super::calls::*;
use super::super::*;

fn rng(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}
fn bf(x: f32) -> u16 {
    // nearest even
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn fb(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}
fn r16(x: f32) -> f32 {
    fb(bf(x))
}
fn kern(bytes: std::result::Result<Vec<u8>, String>) -> Kern {
    Kern::new(bytes.map_err(|e| HerbertError::Config(e))).unwrap()
}
fn tiny() -> (MGeom, VGeom, Kernels) {
    let mg = MGeom::new(2, 64, 16, 4, 4, M_BLOCK);
    let vg = VGeom {
        qh: 8,
        kv: 2,
        hd: 16,
        rank: 4,
    };
    let k = Kernels::new(mg, vg, 8, 2).unwrap();
    (mg, vg, k)
}

#[test]
fn sincos_matches_f64() {
    let k = kern(super::sincos_test());
    let mut xs = Vec::new();
    let n = 20001;
    for i in 0..n {
        xs.push(
            -4.0 * std::f32::consts::PI + 8.0 * std::f32::consts::PI * i as f32 / (n - 1) as f32,
        );
    }
    // the wrap range edges and a few special points
    xs.extend_from_slice(&[
        0.0,
        -0.0,
        std::f32::consts::PI,
        -std::f32::consts::PI,
        std::f32::consts::FRAC_PI_4,
        1e-30,
        100.0,
        -1000.0,
    ]);
    let (mut sn, mut cs) = (vec![0f32; xs.len()], vec![0f32; xs.len()]);
    let call = SinCosCall {
        x: xs.as_ptr(),
        sin: sn.as_mut_ptr(),
        cos: cs.as_mut_ptr(),
    };
    let mut worst = 0f64;
    for i in 0..xs.len() {
        unsafe { k.call(&call, i) };
        let x = f64::from(xs[i]);
        let (es, ec) = (
            (f64::from(sn[i]) - x.sin()).abs(),
            (f64::from(cs[i]) - x.cos()).abs(),
        );
        worst = worst.max(es).max(ec);
    }
    // one f32 rounding of a value ≤ 1: half an ulp of 1 is 6e-8
    assert!(worst <= 6.0e-8, "sin/cos worst error {worst:e}");
}

fn ref_linear(a: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut o = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut s = 0f64;
            for i in 0..k {
                s += f64::from(a[r * k + i]) * f64::from(w[c * k + i]);
            }
            o[r * n + c] = s as f32;
        }
    }
    o
}

#[test]
fn linear_matches_reference() {
    let (_, _, ks) = tiny();
    let mut seed = 7u64;
    let f = crate::core::isa::feature;
    let widths: &[bool] = if f("avx512f") && f("avx512bw") {
        &[false, true]
    } else {
        &[false]
    };
    let mut owned = Vec::new();
    for &z in widths {
        for spec in [LIN_BF16, LIN_RELU2, LIN_ROUTER] {
            owned.push((spec, kern(super::linear_w(spec, z))));
        }
    }
    // The vdpbf16ps kernel (OLALA_LIN_DP=1): same tolerances (k = 40, 24, 8, 16, 1544 take the
    // masked step).
    if f("avx512f") && f("avx512bw") && f("avx512bf16") {
        for spec in [LIN_BF16, LIN_RELU2] {
            owned.push((spec, kern(super::linear_dp(spec, true, true))));
        }
    }
    let _ = &ks;
    for (spec, kk) in owned.iter().map(|(s, k)| (*s, k)) {
        for m in 1..=5 {
            for (k, n) in [
                (64usize, 36usize),
                (24, 16),
                (40, 4),
                (384, 52),
                (8, 4),
                (16, 8),
                (1544, 20),
            ] {
                let a: Vec<u16> = (0..m * k).map(|_| bf(rng(&mut seed))).collect();
                let af: Vec<f32> = a.iter().map(|&x| fb(x)).collect();
                let wf: Vec<f32> = (0..n * k)
                    .map(|_| {
                        if spec.w_f32 {
                            rng(&mut seed)
                        } else {
                            r16(rng(&mut seed))
                        }
                    })
                    .collect();
                let wb: Vec<u16> = wf.iter().map(|&x| bf(x)).collect();
                let wp: *const u8 = if spec.w_f32 {
                    wf.as_ptr() as _
                } else {
                    wb.as_ptr() as _
                };
                let ldo = n + 3;
                let mut out = vec![0u8; m * ldo * 4];
                let call = LinCall {
                    a: a.as_ptr() as _,
                    w: wp,
                    out: out.as_mut_ptr(),
                    m,
                    k,
                    n,
                    lda: k,
                    ldo,
                };
                for t in 0..n.div_ceil(16) {
                    unsafe { kk.call(&call, t) };
                }
                let rf = ref_linear(&af, &wf, m, k, n);
                for r in 0..m {
                    for c in 0..n {
                        let want = rf[r * n + c];
                        let (got, want) = match spec.out {
                            LinOut::F32 => (
                                f32::from_ne_bytes(
                                    out[4 * (r * ldo + c)..][..4].try_into().unwrap(),
                                ),
                                want,
                            ),
                            LinOut::Bf16 => (
                                fb(u16::from_ne_bytes(
                                    out[2 * (r * ldo + c)..][..2].try_into().unwrap(),
                                )),
                                r16(want),
                            ),
                            LinOut::Bf16Relu2 => {
                                let x = r16(want).max(0.0);
                                (
                                    fb(u16::from_ne_bytes(
                                        out[2 * (r * ldo + c)..][..2].try_into().unwrap(),
                                    )),
                                    r16(x * x),
                                )
                            }
                        };
                        let tol = if spec.out == LinOut::F32 { 1e-5 } else { 8e-3 };
                        assert!(
                            (got - want).abs() <= tol * (1.0 + want.abs()),
                            "{spec:?} m {m} k {k} n {n} [{r}][{c}]: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn nn_matches_reference() {
    let (_, _, ks) = tiny();
    let mut seed = 11u64;
    for (spec, kk) in [
        (NN_PLAIN, &ks.nn_plain),
        (NN_STATE_OUT, &ks.nn_state_out),
        (NN_STATE_UPD, &ks.nn_state_upd),
        (NN_ATTN, &ks.nn_attn),
    ] {
        for (m, k, n, ars, aks) in [
            (8usize, 37usize, 32usize, 40usize, 1usize),
            (4, 1, 16, 1, 1),
            (12, 20, 48, 1, 12),
            (16, 64, 16, 64, 1),
        ] {
            let a: Vec<f32> = (0..m.max(1) * ars.max(1) + k * aks + 64)
                .map(|_| rng(&mut seed))
                .collect();
            let ldb = n + 16;
            let bfv: Vec<f32> = (0..k * ldb).map(|_| r16(rng(&mut seed))).collect();
            let bb: Vec<u16> = bfv.iter().map(|&x| bf(x)).collect();
            let rs: Vec<f32> = (0..m).map(|_| rng(&mut seed)).collect();
            let sk: Vec<f32> = (0..k).map(|_| rng(&mut seed)).collect();
            let ldc = n + 4;
            let c0: Vec<f32> = (0..m * ldc).map(|_| rng(&mut seed)).collect();
            let mut c = c0.clone();
            let beta = 0.75f32;
            let call = NnCall {
                a: a.as_ptr(),
                b: if spec.b_bf16 {
                    bb.as_ptr() as _
                } else {
                    bfv.as_ptr() as _
                },
                c: c.as_mut_ptr(),
                m,
                k,
                n,
                ars,
                aks,
                ldb,
                ldc,
                rs: rs.as_ptr(),
                sk: sk.as_ptr(),
                beta,
            };
            unsafe { kk.call(&call, 0) };
            for i in 0..m {
                for j in 0..n {
                    let mut s = 0f64;
                    for q in 0..k {
                        let av = f64::from(a[i * ars + q * aks])
                            * if spec.sk { f64::from(sk[q]) } else { 1.0 };
                        s += av * f64::from(bfv[q * ldb + j]);
                    }
                    if spec.rs {
                        s *= f64::from(rs[i]);
                    }
                    if spec.beta {
                        s += f64::from(beta) * f64::from(c0[i * ldc + j]);
                    }
                    let got = c[i * ldc + j];
                    assert!(
                        (f64::from(got) - s).abs() <= 1e-5 * (1.0 + s.abs()),
                        "{spec:?} m {m} k {k} n {n} [{i}][{j}]: {got} vs {s}"
                    );
                }
                for j in n..ldc {
                    assert_eq!(c[i * ldc + j], c0[i * ldc + j], "{spec:?}: wrote past n");
                }
            }
        }
    }
}

#[test]
fn embed_and_rms_match_reference() {
    let (mg, _, ks) = tiny();
    let mut seed = 3u64;
    let d = 64;
    let mut x: Vec<u16> = (0..2 * d).map(|_| bf(rng(&mut seed) * 0.05)).collect();
    let x0 = x.clone();
    let call = EmbedCall {
        x: x.as_mut_ptr(),
        d,
    };
    for t in 0..2 {
        unsafe { ks.embed.call(&call, t) };
    }
    for t in 0..2 {
        let e = &x0[t * d..(t + 1) * d];
        let nrm = r16(e.iter().map(|&v| fb(v) * fb(v)).sum::<f32>().sqrt());
        for i in 0..d {
            assert_eq!(x[t * d + i], bf(fb(e[i]) / nrm), "embed [{t}][{i}]");
        }
    }
    // RMSNorm of B, C: 2 tokens × (2R) sub-rows of N
    let n = mg.n;
    let per = 2 * mg.r;
    let xs = per * n + 8;
    let src: Vec<u16> = (0..2 * xs).map(|_| bf(rng(&mut seed) * 3.0)).collect();
    let w0: Vec<u16> = (0..n).map(|_| bf(rng(&mut seed) * 0.2)).collect();
    let w1: Vec<u16> = (0..n).map(|_| bf(rng(&mut seed) * 0.2)).collect();
    let mut out = vec![0u16; 2 * per * n];
    let call = RmsCall {
        x: src.as_ptr(),
        w0: w0.as_ptr(),
        w1: w1.as_ptr(),
        out: out.as_mut_ptr(),
        per_token: per,
        half: mg.r,
        x_stride: xs,
        out_stride: per * n,
        eps: 1e-6,
    };
    for task in 0..2 * per {
        unsafe { ks.rms_n.call(&call, task) };
    }
    for t in 0..2 {
        for i in 0..per {
            let row = &src[t * xs + i * n..][..n];
            let ms = row.iter().map(|&v| fb(v) * fb(v)).sum::<f32>() / n as f32;
            let rr = 1.0 / (ms + 1e-6).sqrt();
            let w = if i < mg.r { &w0 } else { &w1 };
            for c in 0..n {
                let want = r16(r16(fb(row[c]) * rr) * r16(1.0 + fb(w[c])));
                let got = fb(out[t * per * n + i * n + c]);
                assert!(
                    (got - want).abs() <= 8e-3 * want.abs().max(1e-3),
                    "rms [{t}][{i}][{c}]: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn geodesic_matches_f64() {
    let (_, _, ks) = tiny();
    let mut seed = 5u64;
    let d = 64;
    for two in [false, true] {
        for (scale, bias, layer1) in [(1.0f32, 0.0f32, 1.0f32), (2.5, 0.1, 3.0), (40.0, 0.5, 2.0)] {
            let rows = 3;
            let xs: Vec<u16> = (0..rows * d).map(|_| bf(rng(&mut seed) * 0.15)).collect();
            let g: Vec<u16> = (0..rows * d).map(|_| bf(rng(&mut seed) * 7.0)).collect();
            let g2: Vec<u16> = (0..rows * d).map(|_| bf(rng(&mut seed) * 3.0)).collect();
            let mut x = xs.clone();
            let call = GeoCall {
                x: x.as_mut_ptr(),
                g: g.as_ptr(),
                g2: if two { g2.as_ptr() } else { std::ptr::null() },
                d,
                scale,
                bias,
                layer1,
                clamp: std::f32::consts::FRAC_PI_4,
            };
            for r in 0..rows {
                unsafe { (if two { &ks.geo2 } else { &ks.geo1 }).call(&call, r) };
            }
            for r in 0..rows {
                let xv: Vec<f64> = (0..d).map(|i| f64::from(fb(xs[r * d + i]))).collect();
                let gv: Vec<f64> = (0..d)
                    .map(|i| {
                        f64::from(if two {
                            r16(fb(g[r * d + i]) + fb(g2[r * d + i]))
                        } else {
                            fb(g[r * d + i])
                        })
                    })
                    .collect();
                let nx2 = xv.iter().map(|v| v * v).sum::<f64>().max(1e-12);
                let c = xv.iter().zip(&gv).map(|(a, b)| a * b).sum::<f64>() / nx2;
                let t: Vec<f64> = (0..d).map(|i| gv[i] - c * xv[i]).collect();
                let tau = t.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-8);
                let rr = nx2.sqrt().max(1e-6);
                let th = (tau / rr).min(std::f64::consts::FRAC_PI_4);
                let th = ((th * f64::from(scale) + f64::from(bias)) / f64::from(layer1))
                    .min(std::f64::consts::FRAC_PI_4);
                let mut worst = 0f64;
                for i in 0..d {
                    let want = xv[i] * th.cos() + t[i] / tau * rr * th.sin();
                    let got = f64::from(fb(x[r * d + i]));
                    worst = worst.max((got - want).abs());
                }
                eprintln!("geodesic two {two} scale {scale}: worst {worst:e} ‖x‖ {rr} θ {th}");
                assert!(
                    worst <= 0.02 * rr,
                    "geodesic two {two} scale {scale}: worst {worst} for ‖x‖ {rr}"
                );
            }
        }
    }
}

#[test]
fn geodesic_vec_same_bits_as_scalar() {
    let z = crate::core::isa::feature("avx512f") && crate::core::isa::feature("avx512bw");
    let mut seed = 11u64;
    for (two, y) in [(false, false), (true, false), (false, true), (true, true)] {
        if !y && !z {
            continue;
        }
        let ks = kern(super::geodesic_s(two));
        let kv = kern(if y {
            super::geodesic_y(two)
        } else {
            super::geodesic_v(two)
        });
        for d in [16usize, 48, 256, 272, 1536, 40, 8, 264, 36] {
            for (scale, bias, layer1, xa, ga) in [
                (1.0f32, 0.0f32, 1.0f32, 0.15f32, 7.0f32),
                (2.5, 0.1, 3.0, 3.0, 0.01),
                (40.0, 0.5, 2.0, 1e-3, 1e3),
                (0.3, -0.2, 36.0, 60.0, 60.0),
            ] {
                let rows = 5;
                let xs: Vec<u16> = (0..rows * d).map(|_| bf(rng(&mut seed) * xa)).collect();
                let g: Vec<u16> = (0..rows * d).map(|_| bf(rng(&mut seed) * ga)).collect();
                let g2: Vec<u16> = (0..rows * d)
                    .map(|_| bf(rng(&mut seed) * ga * 0.5))
                    .collect();
                let mut x1 = xs.clone();
                let mut x2 = xs.clone();
                let g2p = if two { g2.as_ptr() } else { std::ptr::null() };
                let c1 = GeoCall {
                    x: x1.as_mut_ptr(),
                    g: g.as_ptr(),
                    g2: g2p,
                    d,
                    scale,
                    bias,
                    layer1,
                    clamp: std::f32::consts::FRAC_PI_4,
                };
                let c2 = GeoCall {
                    x: x2.as_mut_ptr(),
                    g: g.as_ptr(),
                    g2: g2p,
                    d,
                    scale,
                    bias,
                    layer1,
                    clamp: std::f32::consts::FRAC_PI_4,
                };
                for r in 0..rows {
                    unsafe { ks.call(&c1, r) };
                    unsafe { kv.call(&c2, r) };
                }
                assert_eq!(
                    x1, x2,
                    "geodesic vec (ymm {y}) two {two} d {d} scale {scale}"
                );
                assert_ne!(x1, xs);
            }
        }
    }
}

#[test]
fn route_and_combine_match_reference() {
    let (_, _, ks) = tiny();
    let (e, kk) = (8usize, 2usize);
    let mut seed = 9u64;
    let t = 5;
    let logits: Vec<f32> = (0..t * e).map(|_| rng(&mut seed) * 4.0).collect();
    let bias: Vec<f32> = (0..e).map(|_| rng(&mut seed) * 0.5).collect();
    let mut scr = vec![0f32; t * e];
    let (mut ids, mut probs) = (vec![0u32; t * kk], vec![0f32; t * kk]);
    let call = RouteCall {
        logits: logits.as_ptr(),
        ldl: e,
        bias: bias.as_ptr(),
        scratch: scr.as_mut_ptr(),
        ids: ids.as_mut_ptr(),
        probs: probs.as_mut_ptr(),
        scaling: 2.45,
        tables: tables(),
    };
    for r in 0..t {
        unsafe { ks.route.call(&call, r) };
    }
    let sig = |x: f32| 1.0 / (1.0 + (-f64::from(x)).exp());
    for r in 0..t {
        let mut order: Vec<usize> = (0..e).collect();
        let key = |i: usize| sig(logits[r * e + i]) + f64::from(bias[i]);
        order.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap().then(a.cmp(&b)));
        let mut top: Vec<usize> = order[..kk].to_vec();
        let sum: f64 = top.iter().map(|&i| sig(logits[r * e + i])).sum();
        top.sort();
        for (s, &i) in top.iter().enumerate() {
            assert_eq!(ids[r * kk + s] as usize, i, "route row {r}");
            let want = r16((sig(logits[r * e + i]) / (sum + 1e-20) * 2.45) as f32);
            assert!(
                (probs[r * kk + s] - want).abs() <= 8e-3 * want,
                "route p row {r}: {} vs {want}",
                probs[r * kk + s]
            );
        }
    }
    // combine
    let lat = 32;
    let eo: Vec<u16> = (0..t * kk * lat).map(|_| bf(rng(&mut seed))).collect();
    let ptrs: Vec<*const u16> = (0..t * kk)
        .map(|i| unsafe { eo.as_ptr().add(i * lat) })
        .collect();
    let mut out = vec![0u16; t * lat];
    let call = CombineCall {
        ptrs: ptrs.as_ptr(),
        probs: probs.as_ptr(),
        out: out.as_mut_ptr(),
        lat,
    };
    for r in 0..t {
        unsafe { ks.combine.call(&call, r) };
    }
    for r in 0..t {
        for i in 0..lat {
            let mut s = 0f32;
            for q in 0..kk {
                s += fb(eo[(r * kk + q) * lat + i]) * probs[r * kk + q];
            }
            assert_eq!(out[r * lat + i], bf(s), "combine [{r}][{i}]");
        }
    }
    // argmax
    let xs: Vec<u16> = (0..1000).map(|_| bf(rng(&mut seed))).collect();
    let mut id = 0u32;
    unsafe {
        ks.argmax.call(
            &ArgmaxCall {
                x: xs.as_ptr(),
                n: xs.len(),
                out: &mut id,
            },
            0,
        )
    };
    let want = (0..xs.len()).fold(0, |b, i| if fb(xs[i]) > fb(xs[b]) { i } else { b });
    assert_eq!(id as usize, want);
}

/// Inputs of one Mamba-3 layer of the tiny geometry for `t` tokens.
struct MIn {
    u: Vec<u16>,
    dynn: Vec<u16>,
    ang: Vec<u16>,
    dt_bias: Vec<f32>,
    b_bias: Vec<f32>,
    c_bias: Vec<f32>,
    mimo_x: Vec<f32>,
    mimo_z: Vec<f32>,
    mimo_o: Vec<f32>,
    d: Vec<f32>,
}
fn m_inputs(mg: MGeom, t: usize, seed: &mut u64) -> MIn {
    let (h, p, n, r, a) = (mg.h, mg.p, mg.n, mg.r, mg.angles);
    let ph = 2 * p + 3;
    let mut u = vec![0u16; t * h * ph];
    for tt in 0..t {
        for j in 0..h {
            for c in 0..ph {
                let s = if c < 2 * p { 1.0 } else { 2.5 };
                u[tt * h * ph + j * ph + c] = bf(rng(seed) * s);
            }
        }
    }
    let rnd = |len: usize, s: f32, seed: &mut u64| -> Vec<f32> {
        (0..len).map(|_| rng(seed) * s).collect()
    };
    MIn {
        u,
        dynn: (0..t * 2 * r * n).map(|_| bf(rng(seed))).collect(),
        ang: (0..t * a).map(|_| bf(rng(seed) * 2.0)).collect(),
        dt_bias: rnd(h, 1.0, seed),
        b_bias: rnd(h * r * n, 0.3, seed),
        c_bias: rnd(h * r * n, 0.3, seed),
        mimo_x: rnd(h * r * p, 1.0, seed),
        mimo_z: rnd(h * r * p, 1.0, seed),
        mimo_o: rnd(h * r * p, 0.5, seed),
        d: rnd(h, 1.0, seed),
    }
}

/// OLALA.md §2.4, one token after another, f64.
fn m_reference(mg: MGeom, inp: &MIn, t: usize) -> Vec<f64> {
    let (h, p, n, r, na) = (mg.h, mg.p, mg.n, mg.r, mg.angles);
    let ph = 2 * p + 3;
    let sp = |x: f64| if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
    let mut y = vec![0f64; t * h * p];
    for j in 0..h {
        let mut s = vec![0f64; p * n];
        let mut th = vec![0f64; na];
        let mut kp = vec![0f64; r * n];
        let mut vp = vec![0f64; r * p];
        for tt in 0..t {
            let uu = |c: usize| f64::from(fb(inp.u[tt * h * ph + j * ph + c]));
            let dt = sp(uu(2 * p) + f64::from(inp.dt_bias[j]));
            let aa = (-sp(uu(2 * p + 1))).min(-1e-4);
            let al = (aa * dt).exp();
            let tr = 1.0 / (1.0 + (-uu(2 * p + 2)).exp());
            let (gam, beta) = (tr * dt, (1.0 - tr) * dt * al);
            for i in 0..na {
                th[i] += std::f64::consts::PI * f64::from(fb(inp.ang[tt * na + i])).tanh() * dt;
            }
            let rot = |v: &mut [f64], th: &[f64]| {
                for i in 0..na {
                    let (a0, a1) = (v[i], v[i + n / 2]);
                    v[i] = a0 * th[i].cos() - a1 * th[i].sin();
                    v[i + n / 2] = a0 * th[i].sin() + a1 * th[i].cos();
                }
            };
            let mut k = vec![0f64; r * n];
            let mut q = vec![0f64; r * n];
            let mut v = vec![0f64; r * p];
            for rr in 0..r {
                for c in 0..n {
                    k[rr * n + c] = f64::from(fb(inp.dynn[tt * 2 * r * n + rr * n + c]))
                        + f64::from(inp.b_bias[(j * r + rr) * n + c]);
                    q[rr * n + c] = f64::from(fb(inp.dynn[tt * 2 * r * n + (r + rr) * n + c]))
                        + f64::from(inp.c_bias[(j * r + rr) * n + c]);
                }
                rot(&mut k[rr * n..(rr + 1) * n], &th);
                rot(&mut q[rr * n..(rr + 1) * n], &th);
                for c in 0..p {
                    v[rr * p + c] = uu(p + c) * f64::from(inp.mimo_x[(j * r + rr) * p + c]);
                }
            }
            for pp in 0..p {
                for c in 0..n {
                    let mut acc = al * s[pp * n + c];
                    for rr in 0..r {
                        acc += beta * kp[rr * n + c] * vp[rr * p + pp]
                            + gam * k[rr * n + c] * v[rr * p + pp];
                    }
                    s[pp * n + c] = acc;
                }
            }
            for pp in 0..p {
                let z = uu(pp);
                let mut acc = 0f64;
                for rr in 0..r {
                    let mut o = f64::from(inp.d[j]) * v[rr * p + pp];
                    for c in 0..n {
                        o += s[pp * n + c] * q[rr * n + c];
                    }
                    let zz = z * f64::from(inp.mimo_z[(j * r + rr) * p + pp]);
                    o *= zz / (1.0 + (-zz).exp());
                    acc += f64::from(inp.mimo_o[(j * r + rr) * p + pp]) * o;
                }
                y[tt * h * p + j * p + pp] = acc;
            }
            kp = k;
            vp = v;
        }
    }
    y
}

/// The block form over `t` tokens fed `chunk` at a time; returns y (bf16 widened).
fn m_engine(mg: MGeom, ks: &Kernels, inp: &MIn, t: usize, chunk: usize) -> Vec<f32> {
    let (h, p, n, r, na) = (mg.h, mg.p, mg.n, mg.r, mg.angles);
    let ph = 2 * p + 3;
    let lay = mg.layout();
    let mut st = vec![0f32; h * n * p];
    let mut theta = vec![0f32; h * na];
    let mut kcar = vec![0f32; h * r * n];
    let mut vcar = vec![0f32; h * r * p];
    let mut ws = vec![f32::NAN; h * lay.len];
    let mut y = vec![0u16; t * h * p];
    let mut t0 = 0;
    while t0 < t {
        let tc = (t - t0).min(chunk);
        let a = MHeadArgs {
            u: inp.u[t0 * h * ph..].as_ptr(),
            ldu: h * ph,
            dynn: inp.dynn[t0 * 2 * r * n..].as_ptr(),
            ldd: 2 * r * n,
            ang: inp.ang[t0 * na..].as_ptr(),
            lda: na,
            dt_bias: inp.dt_bias.as_ptr(),
            b_bias: inp.b_bias.as_ptr(),
            c_bias: inp.c_bias.as_ptr(),
            mimo_x: inp.mimo_x.as_ptr(),
            d: inp.d.as_ptr(),
            mimo_z: inp.mimo_z.as_ptr(),
            mimo_o: inp.mimo_o.as_ptr(),
            theta: theta.as_mut_ptr(),
            kcar: kcar.as_mut_ptr(),
            vcar: vcar.as_mut_ptr(),
            st: st.as_mut_ptr(),
            ws: ws.as_mut_ptr(),
            y: y[t0 * h * p..].as_mut_ptr(),
            ldy: h * p,
        };
        for j in 0..h {
            unsafe { mamba_head(ks, mg, &a, j, tc) };
        }
        t0 += tc;
    }
    y.iter().map(|&b| fb(b)).collect()
}

#[test]
fn mamba_block_form_matches_recurrence() {
    let (mg, _, ks) = tiny();
    let mut seed = 21u64;
    let t = 150;
    let inp = m_inputs(mg, t, &mut seed);
    let want = m_reference(mg, &inp, t);
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    for chunk in [256usize, 64, 1, 7] {
        let got = m_engine(mg, &ks, &inp, t, chunk.min(MAX_BATCH));
        let mut worst = (0f64, 0usize);
        for i in 0..got.len() {
            let e = (f64::from(got[i]) - want[i]).abs() / (want[i].abs() + 0.01 * scale);
            if !(e <= worst.0) {
                worst = (e, i);
            }
        }
        let i = worst.1;
        eprintln!(
            "chunk {chunk}: worst relative error {:e} at token {}",
            worst.0,
            i / (mg.h * mg.p)
        );
        assert!(
            worst.0 <= 1e-2,
            "chunk {chunk}: worst relative error {:e} at token {} (got {} want {}), scale {scale}",
            worst.0,
            i / (mg.h * mg.p),
            got[i],
            want[i]
        );
    }
}

/// The scalar int8 quantization of the engine's node (`execution/int8.rs`): per group of 32, `max =
/// max(|x|, 1e-20)`, scale `max · (1/127)`, codes `rne(x · (127/max))`.
fn ref_quant(row: &[u16]) -> (Vec<i8>, Vec<f32>) {
    let k = row.len();
    let (mut q, mut sc) = (vec![0i8; k], Vec::new());
    for g in 0..k / 32 {
        let w = &row[g * 32..(g + 1) * 32];
        let max = w
            .iter()
            .map(|&b| fb(b & 0x7fff))
            .fold(0f32, f32::max)
            .max(1e-20);
        sc.push(max * (1.0f32 / 127.0));
        let inv = 127.0f32 / max;
        for i in 0..32 {
            q[g * 32 + i] = (fb(w[i]) * inv).round_ties_even() as i8;
        }
    }
    (q, sc)
}

/// The Olala Q4 linear call (`mlin` over `MRef::Q4`: the engine's quantizing node, its Q4
/// micro-kernels of 1..4 rows driven by `qlin`, the relu² epilogue) against a scalar reference of
/// the same arithmetic, bit for bit: the int8 activations and scales, `Σ_g fma(int32 → f32,
/// scale_w·scale_a)` in group order, one bf16 rounding (then `bf16(relu(·)²)`). Covers m = 1..5 and
/// 9, k = 384..3072, an output row wider than `n`, a second "expert" (rows from `n` on), a 1e14
/// outlier in one group; row by row equals the batch (decode = prefill). Also prints the
/// relative error against the exact bf16 product (information). Then the same with `--q4-sse42`
/// (1-row SSE4.2 micro-kernel): its reference rounds `dot·(scale_w·scale_a)` then adds (`mulps` +
/// `addps`, no FMA).
#[test]
fn q4_linear_matches_reference() {
    for sse in [false, true] {
        super::set_q4_sse42(sse);
        q4_linear_case(sse);
    }
    super::set_q4_sse42(false);
}

fn q4_linear_case(sse: bool) {
    use crate::jit::int8::{a_row_bytes, block_bytes, pack_q4, Q4_GROUP_BYTES};
    let (_, _, ks) = tiny();
    let mut seed = 11u64;
    for (k, n) in [
        (384usize, 32usize),
        (768, 48),
        (1536, 16),
        (3072, 32),
        (4608, 16),
    ] {
        let ldo = n + 8;
        let q = Q4Set::new(&[(k, ldo)]).unwrap();
        // Two experts of n rows; the second is the one used.
        let wb: Vec<u16> = (0..2 * n * k)
            .map(|i| bf(rng(&mut seed) * if i % 89 == 0 { 6.0 } else { 0.05 }))
            .collect();
        let packed = pack_q4(&wb, 2 * n, k);
        let wexp = unsafe { packed.as_ptr().add(n / 16 * block_bytes(k, true)) };
        for m in [1usize, 2, 3, 4, 5, 9] {
            let mut a: Vec<u16> = (0..m * k).map(|_| bf(rng(&mut seed) * 2.0)).collect();
            if m > 2 {
                a[k + 37] = bf(1.0e14);
            }
            let ar = a_row_bytes(k);
            for relu2 in [false, true] {
                let run = |rows: std::ops::Range<usize>| -> Vec<u16> {
                    let mr = rows.len();
                    let mut qa = vec![0u8; mr * ar];
                    let mut out = vec![0u16; mr * ldo];
                    let src = unsafe { a.as_ptr().add(rows.start * k) };
                    let mut ph = Phase::default();
                    ph.add_quant(&q, src, qa.as_mut_ptr(), mr, k);
                    ph.run(1);
                    let mut ph = Phase::default();
                    mlin(
                        &mut ph,
                        &ks,
                        &q,
                        MRef::Q4(wexp),
                        src as _,
                        qa.as_ptr(),
                        out.as_mut_ptr() as _,
                        ldo,
                        mr,
                        k,
                        n,
                        relu2,
                    );
                    ph.run(1);
                    // The quantized rows are the reference's.
                    for r in 0..mr {
                        let (rq, rs) = ref_quant(&a[(rows.start + r) * k..][..k]);
                        let row = &qa[r * ar..(r + 1) * ar];
                        assert!(
                            row[..k].iter().zip(&rq).all(|(&x, &y)| x as i8 == y),
                            "int8 codes k {k} row {r}"
                        );
                        for g in 0..k / 32 {
                            let got = f32::from_le_bytes(
                                row[k + 8 * g..k + 8 * g + 4].try_into().unwrap(),
                            );
                            assert_eq!(
                                got.to_bits(),
                                rs[g].to_bits(),
                                "int8 scale k {k} row {r} group {g}"
                            );
                        }
                    }
                    out
                };
                let batch = run(0..m);
                let mut worst = 0f64;
                let (mut e2, mut r2) = (0f64, 0f64);
                for r in 0..m {
                    let alone = run(r..r + 1);
                    let (qa, sa) = ref_quant(&a[r * k..][..k]);
                    for c in 0..n {
                        let row = n + c;
                        let (b, lane) = (row / 16, row % 16);
                        let mut acc = 0f32;
                        for g in 0..k / 32 {
                            let base = b * block_bytes(k, true) + g * Q4_GROUP_BYTES;
                            let sw = f32::from_le_bytes(
                                packed[base + 256 + 4 * lane..][..4].try_into().unwrap(),
                            );
                            let mut dot = 0i32;
                            for kk in 0..32 {
                                let byte = packed[base
                                    + (kk / 8) * 64
                                    + (lane / 4) * 16
                                    + (lane % 4) * 4
                                    + kk % 4];
                                let nib = if kk % 8 >= 4 { byte >> 4 } else { byte & 0xf };
                                dot += (i32::from(nib) - 8) * i32::from(qa[g * 32 + kk]);
                            }
                            acc = if sse {
                                acc + dot as f32 * (sw * sa[g])
                            } else {
                                (dot as f32).mul_add(sw * sa[g], acc)
                            };
                        }
                        let mut want = bf(acc);
                        if relu2 {
                            let x = fb(want).max(0.0);
                            want = bf(x * x);
                        }
                        let got = batch[r * ldo + c];
                        assert_eq!(
                            got,
                            want,
                            "sse42 {sse} k {k} n {n} m {m} relu2 {relu2} [{r}][{c}]: {} vs {}",
                            fb(got),
                            fb(want)
                        );
                        assert_eq!(alone[c], got, "row alone vs batch, k {k} m {m} [{r}][{c}]");
                        if !relu2 && (m <= 2 || r != 1) {
                            let exact: f64 = (0..k)
                                .map(|i| {
                                    f64::from(fb(a[r * k + i])) * f64::from(fb(wb[row * k + i]))
                                })
                                .sum();
                            e2 += (f64::from(fb(got)) - exact).powi(2);
                            r2 += exact * exact;
                            worst = worst.max((f64::from(fb(got)) - exact).abs());
                        }
                    }
                    // The columns past n are not written.
                    assert!(batch[r * ldo + n..(r + 1) * ldo].iter().all(|&x| x == 0));
                }
                if !relu2 {
                    eprintln!("q4 linear (sse42 {sse}) k {k} n {n} m {m}: rel. L2 vs exact bf16 product {:.4}", (e2 / r2.max(1e-30)).sqrt());
                }
            }
        }
    }
}

/// The `zmm` `nn` (tiles of 4 × 32, masked half tile) writes the same bits as the `ymm` one, and
/// nothing past `n`.
#[test]
fn nn_zmm_same_bits_as_ymm() {
    if !crate::core::isa::feature("avx512f") {
        return;
    }
    let mut seed = 5u64;
    for spec in [NN_PLAIN, NN_STATE_OUT, NN_STATE_UPD, NN_ATTN] {
        let (ky, kz) = (kern(super::nn_y(spec)), kern(super::nn_z(spec)));
        for (m, k, n, ars, aks) in [
            (8usize, 37usize, 32usize, 40usize, 1usize),
            (4, 1, 16, 1, 1),
            (12, 20, 48, 1, 12),
            (16, 64, 16, 64, 1),
            (8, 128, 272, 128, 1),
            (4, 272, 80, 1, 4),
        ] {
            let a: Vec<f32> = (0..m * ars + k * aks + 64)
                .map(|_| rng(&mut seed))
                .collect();
            let ldb = n + 16;
            let bfv: Vec<f32> = (0..k * ldb).map(|_| r16(rng(&mut seed))).collect();
            let bb: Vec<u16> = bfv.iter().map(|&x| bf(x)).collect();
            let rs: Vec<f32> = (0..m).map(|_| rng(&mut seed)).collect();
            let sk: Vec<f32> = (0..k).map(|_| rng(&mut seed)).collect();
            let ldc = n + 4;
            let c0: Vec<f32> = (0..m * ldc).map(|_| rng(&mut seed)).collect();
            let run = |kk: &Kern| {
                let mut c = c0.clone();
                let call = NnCall {
                    a: a.as_ptr(),
                    b: if spec.b_bf16 {
                        bb.as_ptr() as _
                    } else {
                        bfv.as_ptr() as _
                    },
                    c: c.as_mut_ptr(),
                    m,
                    k,
                    n,
                    ars,
                    aks,
                    ldb,
                    ldc,
                    rs: rs.as_ptr(),
                    sk: sk.as_ptr(),
                    beta: 0.75,
                };
                unsafe { kk.call(&call, 0) };
                c
            };
            let (cy, cz) = (run(&ky), run(&kz));
            for i in 0..m * ldc {
                assert_eq!(cy[i].to_bits(), cz[i].to_bits(), "m {m} k {k} n {n} at {i}");
                if i % ldc >= n {
                    assert_eq!(cz[i].to_bits(), c0[i].to_bits(), "written past n");
                }
            }
        }
    }
}

/// x86: the AVX-512 `m_prep` / `m_out` (`x86::mvec`, levels 1–3) give the bits of the scalar
/// kernels (level 0) on Olala's geometry (P 64, N 128, rank 4, 32 angles), blocks of 64 and token
/// by token, with inputs at exp's edges (±0, ±88.5, ±104, 1e14) in z, the angles and the gates (the
/// scalar fallback of a group). Without AVX-512 the levels run on the `ymm` (AVX2) lanes; levels
/// 1–3 are also run forced on the `ymm` lanes.
#[test]
fn mvec_same_bits_as_scalar() {
    use super::mvec_override;
    let mg = MGeom::new(3, 64, 128, 4, 32, M_BLOCK);
    let vg = VGeom {
        qh: 8,
        kv: 2,
        hd: 16,
        rank: 4,
    };
    // Levels 0–3 on the lanes of this CPU, then 1–3 on the `ymm` (AVX2) lanes.
    let mut ks: Vec<Kernels> = (0..4u8)
        .map(|l| {
            mvec_override(Some(l));
            Kernels::new(mg, vg, 8, 2).unwrap()
        })
        .collect();
    super::mvec_y_override(Some(true));
    ks.extend((1..4u8).map(|l| {
        mvec_override(Some(l));
        Kernels::new(mg, vg, 8, 2).unwrap()
    }));
    super::mvec_y_override(None);
    mvec_override(None);
    let mut seed = 5u64;
    let t = 130;
    let mut inp = m_inputs(mg, t, &mut seed);
    let ph = 2 * mg.p + 3;
    let edges = [
        0.0f32, -0.0, 88.5, -88.5, 104.0, -104.0, 1e14, -1e14, 87.9, -87.9,
    ];
    for (i, &e) in edges.iter().enumerate() {
        let tt = 7 + 11 * i;
        inp.u[tt * mg.h * ph + (i % mg.h) * ph + 3 + i] = bf(e); // z
        inp.u[(tt + 1) * mg.h * ph + (i % mg.h) * ph + 2 * mg.p + 2] = bf(e); // trap gate
        inp.ang[tt * mg.angles + 5 + i] = bf(e);
    }
    for chunk in [64usize, 1, 37] {
        let want = m_engine(mg, &ks[0], &inp, t, chunk);
        for l in 1..7 {
            let got = m_engine(mg, &ks[l], &inp, t, chunk);
            let bad = got
                .iter()
                .zip(&want)
                .position(|(g, w)| g.to_bits() != w.to_bits() && !(g.is_nan() && w.is_nan()));
            let lanes = if l < 4 { "native" } else { "ymm" };
            assert!(
                bad.is_none(),
                "level {} ({lanes}) chunk {chunk}: first difference at {:?}: {} vs {}",
                1 + (l - 1) % 3,
                bad,
                got[bad.unwrap()],
                want[bad.unwrap()]
            );
        }
        eprintln!(
            "chunk {chunk}: levels 1-3 (native and ymm lanes) = scalar ({} values, {} non-finite)",
            want.len(),
            want.iter().filter(|v| !v.is_finite()).count()
        );
    }
}

/// The `zmm` `linear` with tiles of 1 to 6 rows (`OLALA_LIN_MR`), with or without the weight quads
/// widened to the stack (`OLALA_LIN_PW`), gives the bits of the 3-row tiles.
#[test]
fn linear_mr_same_bits_as_three_rows() {
    let f = crate::core::isa::feature;
    if !(f("avx512f") && f("avx512bw")) {
        return;
    }
    let mut seed = 19u64;
    for spec in [LIN_BF16, LIN_RELU2, LIN_ROUTER] {
        let k3 = kern(super::linear_rb(spec, true, false, 3, 0, 0));
        for (mr, pw, rb) in [
            (1usize, 0usize, 0usize),
            (2, 0, 0),
            (4, 0, 0),
            (5, 0, 0),
            (6, 0, 0),
            (3, 1, 0),
            (6, 1, 0),
            (6, 5, 0),
            (5, 16, 0),
            (1, 1, 0),
            (6, 0, 4),
            (6, 1, 6),
            (3, 0, 5),
            (4, 16, 7),
        ] {
            let kk = kern(super::linear_rb(spec, true, false, mr, pw, rb));
            for m in [1usize, 2, 3, 4, 5, 6, 7, 11, 13, 17] {
                for (k, n) in [
                    (64usize, 36usize),
                    (24, 16),
                    (40, 4),
                    (384, 52),
                    (8, 4),
                    (1544, 20),
                ] {
                    let a: Vec<u16> = (0..m * k).map(|_| bf(rng(&mut seed))).collect();
                    let wf: Vec<f32> = (0..n * k)
                        .map(|_| {
                            if spec.w_f32 {
                                rng(&mut seed)
                            } else {
                                r16(rng(&mut seed))
                            }
                        })
                        .collect();
                    let wb: Vec<u16> = wf.iter().map(|&x| bf(x)).collect();
                    let wp: *const u8 = if spec.w_f32 {
                        wf.as_ptr() as _
                    } else {
                        wb.as_ptr() as _
                    };
                    let ldo = n + 3;
                    let run = |kk: &Kern| {
                        let mut out = vec![0u8; m * ldo * 4];
                        let call = LinCall {
                            a: a.as_ptr() as _,
                            w: wp,
                            out: out.as_mut_ptr(),
                            m,
                            k,
                            n,
                            lda: k,
                            ldo,
                        };
                        for t in 0..n.div_ceil(16) {
                            unsafe { kk.call(&call, t) };
                        }
                        out
                    };
                    assert!(
                        run(&kk) == run(&k3),
                        "{spec:?} mr {mr} pw {pw} rb {rb} m {m} k {k} n {n}"
                    );
                }
            }
        }
    }
}

#[test]
fn softmax_vec_same_bits_as_scalar() {
    let z = crate::core::isa::feature("avx512f") && crate::core::isa::feature("avx512bw");
    let mut seed = 5u64;
    for y in [false, true] {
        if !y && !z {
            continue;
        }
        super::mvec::Y_OVERRIDE.with(|c| c.set(Some(y)));
        let ks = kern(super::attn::softmax_s(4));
        let kv = kern(super::attn::softmax_v(4));
        super::mvec::Y_OVERRIDE.with(|c| c.set(None));
        for cols in [1usize, 7, 8, 9, 16, 33, 100, 1029] {
            for pos_first in [0usize, 3, cols / 2, cols] {
                for amp in [1.0f32, 60.0, 5000.0, 1e5] {
                    let rows = 8;
                    let ldg = cols + 3;
                    let g: Vec<f32> = (0..rows * ldg).map(|_| rng(&mut seed) * amp).collect();
                    let (mut g1, mut g2) = (g.clone(), g.clone());
                    let c1 = SoftmaxCall {
                        g: g1.as_mut_ptr(),
                        rows,
                        cols,
                        ldg,
                        pos_first,
                        scale: 0.0884,
                        cap: 150.0,
                        tables: tables(),
                    };
                    let c2 = SoftmaxCall {
                        g: g2.as_mut_ptr(),
                        rows,
                        cols,
                        ldg,
                        pos_first,
                        scale: 0.0884,
                        cap: 150.0,
                        tables: tables(),
                    };
                    unsafe { ks.call(&c1, 0) };
                    unsafe { kv.call(&c2, 0) };
                    let (b1, b2): (Vec<u32>, Vec<u32>) = (
                        g1.iter().map(|x| x.to_bits()).collect(),
                        g2.iter().map(|x| x.to_bits()).collect(),
                    );
                    assert_eq!(
                        b1, b2,
                        "softmax vec (ymm {y}) cols {cols} pos_first {pos_first} amp {amp}"
                    );
                    assert_ne!(g1, g);
                }
            }
        }
    }
}

#[test]
fn nn_acc_split_k_same_bits_as_one_call() {
    let z = crate::core::isa::feature("avx512f") && crate::core::isa::feature("avx512bw");
    let one = NnSpec {
        b_bf16: true,
        rs: false,
        sk: false,
        beta: false,
        acc: false,
        b_i8: false,
        cs: false,
    };
    let acc = NnSpec { acc: true, ..one };
    let mut seed = 21u64;
    let mut kernels = vec![("ymm", kern(super::nn_y(one)), kern(super::nn_y(acc)))];
    if z {
        kernels.push((
            "zmm4",
            kern(super::nn_z_mr(one, false)),
            kern(super::nn_z_mr(acc, false)),
        ));
        kernels.push((
            "zmm8",
            kern(super::nn_z_mr(one, true)),
            kern(super::nn_z_mr(acc, true)),
        ));
    }
    for (name, k1, k2) in &kernels {
        for (m, n, kk, cut) in [
            (64usize, 128usize, 1040usize, 512usize),
            (4, 128, 100, 48),
            (12, 48, 777, 256),
            (64, 128, 2048, 1024),
        ] {
            let a: Vec<f32> = (0..m * kk).map(|_| rng(&mut seed)).collect();
            let b: Vec<u16> = (0..kk * n).map(|_| bf(rng(&mut seed))).collect();
            let mut c1 = vec![0f32; m * n];
            let mut c2 = vec![0f32; m * n];
            let call = |c: &mut Vec<f32>, k0: usize, len: usize| NnCall {
                a: a[k0..].as_ptr(),
                b: b[k0 * n..].as_ptr() as _,
                c: c.as_mut_ptr(),
                m,
                k: len,
                n,
                ars: kk,
                aks: 1,
                ldb: n,
                ldc: n,
                rs: std::ptr::null(),
                sk: std::ptr::null(),
                beta: 0.0,
            };
            unsafe { k1.call(&call(&mut c1, 0, kk), 0) };
            let mut k0 = 0;
            while k0 < kk {
                let len = cut.min(kk - k0);
                let cl = call(&mut c2, k0, len);
                unsafe {
                    if k0 == 0 {
                        k1.call(&cl, 0)
                    } else {
                        k2.call(&cl, 0)
                    }
                };
                k0 += len;
            }
            let (b1, b2): (Vec<u32>, Vec<u32>) = (
                c1.iter().map(|x| x.to_bits()).collect(),
                c2.iter().map(|x| x.to_bits()).collect(),
            );
            assert_eq!(b1, b2, "nn acc {name} m {m} n {n} k {kk} cut {cut}");
        }
    }
}

/// `q8lin` (8-bit weights, bf16 activations) against a scalar emulation of its exact order (lanes,
/// the two sets of accumulators, the fold and the horizontal sums), zmm and ymm, several rows in
/// one call against one row a call, and the quantizer against the Metal rule; `n` 16·3 + 4 (a
/// partial task), `k` 3 groups.
#[test]
fn q8lin_same_bits_as_emulation() {
    let mut seed = 0x9e37_79b9u64;
    let (m, k, n, g) = (3usize, 192usize, 52usize, 64usize);
    let a: Vec<u16> = (0..m * k).map(|_| bf(rng(&mut seed) * 3.0)).collect();
    // Weights with one large value per group (absmax) and some zeros groups.
    let mut w: Vec<u16> = (0..n * k).map(|_| bf(rng(&mut seed) * 0.05)).collect();
    w[5] = bf(1.7);
    for i in 0..g {
        w[k + g + i] = 0;
    }
    let qb = quantize_q8(w.as_ptr(), n, k, g, 3);
    let ws = q8_stride(k, g);
    // The quantizer: the Metal rule.
    for c in 0..n {
        for grp in 0..k / g {
            let mx = (0..g)
                .map(|i| fb(w[c * k + grp * g + i]).abs())
                .fold(0f32, f32::max);
            let sc = mx / 127.0;
            assert_eq!(
                f32::from_le_bytes(
                    qb[c * ws + k + 4 * grp..c * ws + k + 4 * grp + 4]
                        .try_into()
                        .unwrap()
                )
                .to_bits(),
                sc.to_bits()
            );
            for i in 0..g {
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                assert_eq!(
                    qb[c * ws + grp * g + i] as i8,
                    (fb(w[c * k + grp * g + i]) * inv)
                        .round()
                        .clamp(-127.0, 127.0) as i8
                );
            }
        }
    }
    let emul = |z: bool| -> Vec<u16> {
        let l = if z { 16 } else { 8 };
        let mut out = vec![0u16; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = [[0f32; 16]; 2];
                for grp in 0..k / g {
                    let s = f32::from_le_bytes(
                        qb[c * ws + k + 4 * grp..c * ws + k + 4 * grp + 4]
                            .try_into()
                            .unwrap(),
                    );
                    for st in 0..g / l {
                        for lane in 0..l {
                            let kk = grp * g + st * l + lane;
                            let wv = (qb[c * ws + kk] as i8) as f32 * s;
                            acc[st % 2][lane] = fb(a[r * k + kk]).mul_add(wv, acc[st % 2][lane]);
                        }
                    }
                }
                let s: Vec<f32> = (0..16).map(|i| acc[0][i] + acc[1][i]).collect();
                let y: Vec<f32> = (0..8)
                    .map(|i| if z { s[i] + s[i + 8] } else { s[i] })
                    .collect();
                let v = ((y[0] + y[1]) + (y[2] + y[3])) + ((y[4] + y[5]) + (y[6] + y[7]));
                out[r * n + c] = bf(v);
            }
        }
        out
    };
    let f = crate::core::isa::feature;
    for z in [false, true] {
        if z && !(f("avx512f") && f("avx512bw")) {
            continue;
        }
        let kq = kern(super::q8lin(g, z));
        let want = emul(z);
        let mut out = vec![0u16; m * n];
        let call = Q8LinCall {
            a: a.as_ptr() as _,
            w: qb.as_ptr(),
            out: out.as_mut_ptr() as _,
            m,
            k,
            n,
            lda: k,
            ldo: n,
            ws,
        };
        for t in 0..n.div_ceil(16) {
            unsafe { kq.call(&call, t) };
        }
        assert_eq!(out, want, "q8lin z={z}: all rows in one call");
        let mut out1 = vec![0u16; m * n];
        for r in 0..m {
            let call = Q8LinCall {
                a: a[r * k..].as_ptr() as _,
                w: qb.as_ptr(),
                out: out1[r * n..].as_mut_ptr() as _,
                m: 1,
                k,
                n,
                lda: k,
                ldo: n,
                ws,
            };
            for t in 0..n.div_ceil(16) {
                unsafe { kq.call(&call, t) };
            }
        }
        assert_eq!(out1, want, "q8lin z={z}: one row a call");
    }
}

/// The int8 `nn` of the 8-bit K/V cache (`OLALA_KV8`): Q·Kᵀ (`b_i8` + column scale) and P·V (`b_i8`
/// + `sk`, and carried over pieces of `k` = one call) against a scalar emulation (the fused chain
/// in `k` order, `a·sk` first, the column scale once at the end), `ymm` and `zmm` (tiles of 4 and 8
/// rows), `n % 32 = 16` included.
#[test]
fn nn_i8_same_bits_as_emulation() {
    let z = crate::core::isa::feature("avx512f") && crate::core::isa::feature("avx512bw");
    let qk = NnSpec {
        b_bf16: false,
        rs: false,
        sk: false,
        beta: false,
        acc: false,
        b_i8: true,
        cs: true,
    };
    let pv = NnSpec {
        b_bf16: false,
        rs: false,
        sk: true,
        beta: false,
        acc: false,
        b_i8: true,
        cs: false,
    };
    let pva = NnSpec { acc: true, ..pv };
    let mut ks = vec![(
        "ymm",
        kern(super::nn_y(qk)),
        kern(super::nn_y(pv)),
        kern(super::nn_y(pva)),
    )];
    if z {
        ks.push((
            "zmm4",
            kern(super::nn_z_mr(qk, false)),
            kern(super::nn_z_mr(pv, false)),
            kern(super::nn_z_mr(pva, false)),
        ));
        ks.push((
            "zmm8",
            kern(super::nn_z_mr(qk, true)),
            kern(super::nn_z_mr(pv, true)),
            kern(super::nn_z_mr(pva, true)),
        ));
    }
    let mut seed = 77u64;
    for (name, kqk, kpv, kpva) in &ks {
        for (m, n, kk) in [
            (4usize, 48usize, 128usize),
            (16, 128, 128),
            (12, 16, 300),
            (8, 96, 1040),
        ] {
            let a: Vec<f32> = (0..m * kk).map(|_| rng(&mut seed)).collect();
            let b: Vec<i8> = (0..kk * n)
                .map(|_| (rng(&mut seed) * 127.0).round() as i8)
                .collect();
            let sc: Vec<f32> = (0..kk.max(n) + 32)
                .map(|_| rng(&mut seed).abs() * 0.01 + 1e-4)
                .collect();
            for (which, k, spec) in [("qk", kqk, qk), ("pv", kpv, pv)] {
                let mut c = vec![0f32; m * n];
                let call = NnCall {
                    a: a.as_ptr(),
                    b: b.as_ptr() as _,
                    c: c.as_mut_ptr(),
                    m,
                    k: kk,
                    n,
                    ars: kk,
                    aks: 1,
                    ldb: n,
                    ldc: n,
                    rs: if spec.cs {
                        sc.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    sk: if spec.sk {
                        sc.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    beta: 0.0,
                };
                unsafe { k.call(&call, 0) };
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0f32;
                        for l in 0..kk {
                            let x = if spec.sk {
                                a[i * kk + l] * sc[l]
                            } else {
                                a[i * kk + l]
                            };
                            acc = (b[l * n + j] as f32).mul_add(x, acc);
                        }
                        if spec.cs {
                            acc *= sc[j];
                        }
                        assert_eq!(
                            c[i * n + j].to_bits(),
                            acc.to_bits(),
                            "nn i8 {name} {which} m {m} n {n} k {kk} ({i},{j})"
                        );
                    }
                }
                if which == "pv" {
                    let mut c2 = vec![0f32; m * n];
                    let mut k0 = 0;
                    while k0 < kk {
                        let len = 64.min(kk - k0);
                        let cl = NnCall {
                            a: a[k0..].as_ptr(),
                            b: b[k0 * n..].as_ptr() as _,
                            c: c2.as_mut_ptr(),
                            k: len,
                            sk: sc[k0..].as_ptr(),
                            rs: std::ptr::null(),
                            ..call
                        };
                        unsafe {
                            if k0 == 0 {
                                kpv.call(&cl, 0)
                            } else {
                                kpva.call(&cl, 0)
                            }
                        };
                        k0 += len;
                    }
                    let (b1, b2): (Vec<u32>, Vec<u32>) = (
                        c.iter().map(|x| x.to_bits()).collect(),
                        c2.iter().map(|x| x.to_bits()).collect(),
                    );
                    assert_eq!(b1, b2, "nn i8 pv carried {name} m {m} n {n} k {kk}");
                }
            }
        }
    }
}

/// `kv8_quant` + `kt8_store` against the rule: per (group, position) `s = absmax / 127`, `q =
/// round_even(x·(127 / absmax))` (0 for a zero row), keys transposed into `kt8[g][d][pos]`, values
/// in `v8[g][pos][·]`.
#[test]
fn kv8_quant_same_bits_as_emulation() {
    let vg = VGeom {
        qh: 12,
        kv: 3,
        hd: 128,
        rank: 4,
    };
    let (kv, hd, cap, pos0, t) = (3usize, 128usize, 96usize, 7usize, 5usize);
    let mut seed = 5u64;
    let mut ksrc: Vec<u16> = (0..t * kv * hd).map(|_| bf(rng(&mut seed) * 4.0)).collect();
    for d in 0..hd {
        ksrc[(2 * kv + 1) * hd + d] = 0; // token 2, group 1: zeros
    }
    ksrc[3] = bf(-37.5);
    let vld = 9usize;
    let mut v: Vec<u16> = (0..kv * vld * hd)
        .map(|_| bf(rng(&mut seed) * 0.3))
        .collect();
    for d in 0..hd {
        v[(vld + 3) * hd + d] = 0;
    }
    let mut kdst = vec![0u8; t * kv * hd];
    let mut kt8 = vec![0u8; kv * hd * cap];
    let mut v8 = vec![0u8; kv * cap * hd];
    let (mut kss, mut vss) = (vec![0f32; kv * cap], vec![0f32; kv * cap]);
    let kq = kern(super::kv8_quant(vg, true, true));
    let kst = kern(super::kt8_store(vg));
    let call = Kv8Call {
        ksrc: ksrc.as_ptr(),
        kdst: kdst.as_mut_ptr(),
        ks: kss.as_mut_ptr(),
        v: v.as_ptr(),
        v8: v8.as_mut_ptr(),
        vs: vss.as_mut_ptr(),
        cap,
        pos0,
        vld,
    };
    for task in 0..t * kv {
        unsafe { kq.call(&call, task) };
    }
    let st = KtStoreCall {
        src: kdst.as_ptr() as _,
        kt: kt8.as_mut_ptr() as _,
        cap,
        pos0,
        t,
    };
    for task in 0..kv * hd / 16 {
        unsafe { kst.call(&st, task) };
    }
    let quant = |row: &[u16]| -> (Vec<i8>, f32) {
        let mx = row.iter().map(|&x| fb(x).abs()).fold(0f32, f32::max);
        let r = if mx != 0.0 { 127.0 / mx } else { 0.0 };
        (
            row.iter()
                .map(|&x| (fb(x) * r).round_ties_even() as i8)
                .collect(),
            mx / 127.0,
        )
    };
    for i in 0..t {
        for g in 0..kv {
            let p = pos0 + i;
            let (qk, sk) = quant(&ksrc[(i * kv + g) * hd..][..hd]);
            assert_eq!(
                kss[g * cap + p].to_bits(),
                sk.to_bits(),
                "k scale i {i} g {g}"
            );
            for d in 0..hd {
                assert_eq!(
                    kt8[(g * hd + d) * cap + p] as i8,
                    qk[d],
                    "k code i {i} g {g} d {d}"
                );
            }
            let (qv, sv) = quant(&v[(g * vld + i) * hd..][..hd]);
            assert_eq!(
                vss[g * cap + p].to_bits(),
                sv.to_bits(),
                "v scale i {i} g {g}"
            );
            assert_eq!(
                v8[(g * cap + p) * hd..][..hd]
                    .iter()
                    .map(|&x| x as i8)
                    .collect::<Vec<_>>(),
                qv,
                "v codes i {i} g {g}"
            );
        }
    }
    assert_eq!(kt8[pos0 - 1], 0);
    assert_eq!(kt8[pos0 + t], 0);
}
