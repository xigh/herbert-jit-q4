//! The x86-64 int8 / Q4 quantizer and GEMM kernel against a scalar reference (`jit/int8.rs`).
use crate::jit::emit::{AFormat, KernelOptions, MicroKernelSpec, NeonOptions};
use crate::jit::execution::abi::PackCall;
use crate::jit::int8::{self, a_row_bytes, GROUP};

fn rng(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

fn bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

fn f(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn quant_ref(x: &[f32]) -> (f32, Vec<i8>) {
    let max = x.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0e-20);
    let inv = 127.0 / max;
    (
        max * (1.0 / 127.0),
        x.iter()
            .map(|v| (v * inv).round_ties_even() as i8)
            .collect(),
    )
}

fn exec(bytes: &[u8]) -> memmap2::Mmap {
    crate::jit::arch::map_exec(bytes.len(), |m| m.copy_from_slice(bytes)).unwrap()
}

fn quantize(src: &[u16], rows: usize, k: usize) -> Vec<u8> {
    let mut dest = vec![0u8; rows * a_row_bytes(k)];
    let kernel = super::execution::int8::quantize(k).unwrap();
    let page = exec(&kernel.bytes);
    let run: unsafe extern "sysv64" fn(*const PackCall, usize) =
        unsafe { std::mem::transmute(page.as_ptr()) };
    let n = rows;
    let call = PackCall {
        source: src.as_ptr(),
        dest: dest.as_mut_ptr().cast(),
        rows: &n,
    };
    for r in 0..rows {
        unsafe { run(&call, r) };
    }
    dest
}

#[test]
fn quantizer_matches_reference() {
    if !super::gemm_int8::available() {
        return;
    }
    let (rows, k) = (3usize, 6144usize);
    let mut seed = 7u64;
    let mut src: Vec<u16> = (0..rows * k)
        .map(|i| bf16(rng(&mut seed) * if i / 32 % 3 == 0 { 100.0 } else { 0.01 }))
        .collect();
    for v in &mut src[32..64] {
        *v = 0;
    }
    let dest = quantize(&src, rows, k);
    for r in 0..rows {
        let row = &dest[r * a_row_bytes(k)..(r + 1) * a_row_bytes(k)];
        for g in 0..k / GROUP {
            let x: Vec<f32> = src[r * k + g * 32..r * k + g * 32 + 32]
                .iter()
                .map(|&b| f(b))
                .collect();
            let (scale, codes) = quant_ref(&x);
            let got = f32::from_le_bytes(row[k + 8 * g..k + 8 * g + 4].try_into().unwrap());
            let sum = i32::from_le_bytes(row[k + 8 * g + 4..k + 8 * g + 8].try_into().unwrap());
            assert!(
                (got - scale).abs() <= scale * 1e-6,
                "row {r} group {g}: scale {got} vs {scale}"
            );
            assert_eq!(
                sum,
                codes.iter().map(|&c| i32::from(c)).sum::<i32>(),
                "row {r} group {g}: sum"
            );
            for i in 0..32 {
                assert_eq!(
                    row[g * 32 + i] as i8,
                    codes[i],
                    "row {r} group {g} value {i}"
                );
            }
        }
    }
}

fn gemm_check(q4: bool) {
    // Every form this machine selects, int8 without VNNI included (`YmmDot::Avx2Sign`, exact), on
    // the packing this machine selects (`int8_offset`).
    if !super::gemm_int8::available() {
        return;
    }
    let (n, k) = (48usize, 96usize);
    let mut seed = if q4 { 5 } else { 11 };
    let w: Vec<u16> = (0..n * k).map(|_| bf16(rng(&mut seed))).collect();
    let packed = if q4 {
        int8::pack_q4(&w, n, k)
    } else {
        int8::pack_int8(&w, n, k)
    };
    let offset = if int8::int8_offset() { 0x80 } else { 0x00 };
    let block = k / GROUP * int8::group_bytes(q4);
    for mr in 1..=super::gemm_int8::max_rows() {
        for out_bf16 in [false, true] {
            let a_src: Vec<u16> = (0..mr * k).map(|_| bf16(rng(&mut seed) * 3.0)).collect();
            let a_q = quantize(&a_src, mr, k);
            let mut c32 = vec![0f32; mr * n];
            let mut c16 = vec![0u16; mr * n];
            for b in 0..n / 16 {
                let spec = MicroKernelSpec {
                    mr,
                    nr: 16,
                    k_pairs: k / 2,
                    k_odd: false,
                    lda_bytes: a_row_bytes(k),
                    a_fmt: AFormat::Bf16,
                    ldc_bytes: n * if out_bf16 { 2 } else { 4 },
                    n_tail: 16,
                    out_bf16,
                    opts: KernelOptions {
                        neon: NeonOptions {
                            w_int8: true,
                            w_q4: q4,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    k_dynamic: false,
                };
                let bytes = super::gemm_int8::emit(&spec).unwrap();
                let page = exec(&bytes);
                let run: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8) =
                    unsafe { std::mem::transmute(page.as_ptr()) };
                let c = if out_bf16 {
                    unsafe { c16.as_mut_ptr().add(b * 16).cast::<u8>() }
                } else {
                    unsafe { c32.as_mut_ptr().add(b * 16).cast::<u8>() }
                };
                unsafe { run(a_q.as_ptr(), packed.as_ptr().add(b * block), c) };
            }
            for i in 0..mr {
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for g in 0..k / GROUP {
                        let arow = &a_q[i * a_row_bytes(k)..];
                        let sa =
                            f32::from_le_bytes(arow[k + 8 * g..k + 8 * g + 4].try_into().unwrap());
                        let (b, lane) = (j / 16, j % 16);
                        let base = b * block + g * int8::group_bytes(q4);
                        let sw_at = base + if q4 { 256 } else { 512 } + 4 * lane;
                        let sw = f32::from_le_bytes(packed[sw_at..sw_at + 4].try_into().unwrap());
                        let mut dot = 0i32;
                        for kk in 0..32 {
                            let qw = if q4 {
                                let byte = packed[base + (kk / 8) * 64 + lane * 4 + kk % 4];
                                i32::from(if kk % 8 >= 4 { byte >> 4 } else { byte & 0xf }) - 8
                            } else {
                                i32::from(
                                    (packed[base + (kk / 4) * 64 + lane * 4 + kk % 4] ^ offset)
                                        as i8,
                                )
                            };
                            dot += qw * i32::from(arow[g * 32 + kk] as i8);
                        }
                        acc += f64::from(sa) * f64::from(sw) * f64::from(dot);
                    }
                    let got = if out_bf16 {
                        f64::from(f(c16[i * n + j]))
                    } else {
                        f64::from(c32[i * n + j])
                    };
                    let tol = if out_bf16 { 8e-3 } else { 1e-4 };
                    assert!(
                        (got - acc).abs() <= tol * acc.abs().max(1.0),
                        "q4 {q4} mr {mr} bf16 {out_bf16} C[{i}][{j}] = {got}, reference {acc}"
                    );
                }
            }
        }
    }
}

#[test]
fn int8_gemm_matches_reference() {
    gemm_check(false);
}

#[test]
fn d2_affine_x86_matches_packed_reference() {
    check_affine_x86(AffineTestLayout::Fp16, 96, 2);
}

#[test]
fn d2_affine_bf16_avx512_matches_packed_reference() {
    check_affine_x86(AffineTestLayout::Bf16, 96, 2);
}

#[test]
fn d3_super8_avx512_matches_packed_reference() {
    for k in [32, 256, 288, 544] {
        for mr in [1, 2, 4, 8] {
            check_affine_x86(AffineTestLayout::Super8, k, mr);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AffineTestLayout {
    Fp16,
    Bf16,
    Super8,
}

fn check_affine_x86(layout: AffineTestLayout, k: usize, mr: usize) {
    use super::gemm_int8::{self, YmmDot};
    use crate::jit::q4_layout::{
        D2_GROUP_BYTES, D3_GROUP_BYTES, D3_SUPER_BYTES, pack_affine, pack_affine_bf16,
        pack_super8, super8_block_bytes,
    };

    let feature = crate::core::isa::feature;
    let super8 = layout == AffineTestLayout::Super8;
    let bf16_parameters = layout == AffineTestLayout::Bf16;
    if (layout != AffineTestLayout::Fp16 && (!gemm_int8::zmm() || mr > gemm_int8::max_rows()))
        || (layout != AffineTestLayout::Bf16 && !feature("f16c"))
        || !feature("avx2") || !feature("fma")
    {
        return;
    }
    let n = 32usize;
    let mut seed = 41;
    let weights: Vec<_> = (0..n * k).map(|_| bf16(rng(&mut seed) - 0.3)).collect();
    let mut packed = match layout {
        AffineTestLayout::Fp16 => pack_affine(&weights, k, 3, None),
        AffineTestLayout::Bf16 => pack_affine_bf16(&weights, k, 3, None),
        AffineTestLayout::Super8 => pack_super8(&weights, k, 3, None),
    };
    let pitch = if super8 { super8_block_bytes(k) } else { k / GROUP * D2_GROUP_BYTES };
    if !super8 {
        let minimum = if bf16_parameters {
            half::bf16::from_f32(-0.75).to_bits()
        } else {
            half::f16::from_f32(-0.75).to_bits()
        };
        packed[256..258].copy_from_slice(&0u16.to_le_bytes());
        packed[288..290].copy_from_slice(&minimum.to_le_bytes());
    }
    let activation: Vec<_> = (0..mr * k).map(|_| bf16(rng(&mut seed))).collect();
    let quantized = quantize(&activation, mr, k);
    let spec = MicroKernelSpec {
        mr, nr: 16, k_pairs: k / 2, k_odd: false, lda_bytes: a_row_bytes(k),
        a_fmt: AFormat::Bf16, ldc_bytes: n * 4, n_tail: 16, out_bf16: false,
        opts: KernelOptions {
            neon: NeonOptions { w_int8: true, w_q4: true, q4_affine: !super8, q4_affine_bf16: bf16_parameters, q4_super8: super8, ..Default::default() },
            ..Default::default()
        },
        k_dynamic: false,
    };
    let mut kernels = Vec::new();
    if layout == AffineTestLayout::Fp16 {
        kernels.push(("AVX2", gemm_int8::emit_ymm(&spec, YmmDot::Avx2Words).unwrap()));
        if feature("avxvnni") {
            kernels.push(("AVX-VNNI", gemm_int8::emit_ymm(&spec, YmmDot::Vnni).unwrap()));
        }
    }
    if gemm_int8::zmm() {
        kernels.push(("AVX-512", gemm_int8::emit(&spec).unwrap()));
        let mut scale_last = spec.clone();
        scale_last.opts.neon.q4_affine_scale_last = true;
        kernels.push(("AVX-512 late scale", gemm_int8::emit(&scale_last).unwrap()));
    }
    for (name, bytes) in kernels {
        let page = exec(&bytes);
        let run: unsafe extern "sysv64" fn(*const u8, *const u8, *mut f32) =
            unsafe { std::mem::transmute(page.as_ptr()) };
        let mut output = vec![0f32; mr * n];
        for block in 0..n / 16 {
            unsafe {
                run(quantized.as_ptr(), packed.as_ptr().add(block * pitch),
                    output.as_mut_ptr().add(block * 16));
            }
        }
        for i in 0..mr {
            let row = &quantized[i * a_row_bytes(k)..][..a_row_bytes(k)];
            for j in 0..n {
                let lane = j % 16;
                let mut expected = 0.0f64;
                for g in 0..k / GROUP {
                    let block = j / 16 * pitch;
                    let parameter = |at| {
                        let bits = u16::from_le_bytes([packed[at], packed[at + 1]]);
                        f64::from(if bf16_parameters {
                            half::bf16::from_bits(bits).to_f32()
                        } else {
                            half::f16::from_bits(bits).to_f32()
                        })
                    };
                    let (base, d, m) = if super8 && g < k / 256 * 8 {
                        let group = block + g / 8 * D3_SUPER_BYTES;
                        let base = group + g % 8 * D3_GROUP_BYTES;
                        (
                            base,
                            parameter(group + 2304 + lane * 2) * f64::from(packed[base + 256 + lane]),
                            -parameter(group + 2336 + lane * 2) * f64::from(packed[base + 272 + lane]),
                        )
                    } else {
                        let base = if super8 {
                            block + k / 256 * D3_SUPER_BYTES + g % 8 * D2_GROUP_BYTES
                        } else {
                            block + g * D2_GROUP_BYTES
                        };
                        (base, parameter(base + 256 + lane * 2), parameter(base + 288 + lane * 2))
                    };
                    let sa = f64::from(f32::from_le_bytes(row[k + 8 * g..][..4].try_into().unwrap()));
                    for t in 0..GROUP {
                        let byte = packed[base + (t / 8) * 64 + lane * 4 + t % 4];
                        let u = (byte >> (4 * (t / 4 % 2))) & 15;
                        let a = row[g * GROUP + t] as i8;
                        expected += sa * f64::from(a) * (d * f64::from(u) + m);
                    }
                }
                let actual = f64::from(output[i * n + j]);
                assert!((actual - expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                        "{name}, row {i}, column {j}: {actual} vs {expected}");
            }
        }
    }
}

#[test]
fn q4_gemm_matches_reference() {
    gemm_check(true);
}

fn gemm_check_sse42(q4: bool) {
    if !crate::core::isa::feature("sse4.2") {
        return;
    }
    let (n, k) = (48usize, 96usize);
    let mut seed = if q4 { 5 } else { 11 };
    let w: Vec<u16> = (0..n * k).map(|_| bf16(rng(&mut seed))).collect();
    // The SSE4.2 kernel reads offset codes (`int8_offset` under `--int8-sse42`).
    let packed = if q4 {
        int8::pack_q4(&w, n, k)
    } else {
        int8::pack_int8_as(&w, n, k, true)
    };
    let block = k / GROUP * int8::group_bytes(q4);
    // SSE4.2 kernel is one row only (sixteen xmm would be needed for two).
    let mr = 1usize;
    for out_bf16 in [false, true] {
        let a_src: Vec<u16> = (0..mr * k).map(|_| bf16(rng(&mut seed) * 3.0)).collect();
        let a_q = quantize(&a_src, mr, k);
        let mut c32 = vec![0f32; mr * n];
        let mut c16 = vec![0u16; mr * n];
        for b in 0..n / 16 {
            let spec = MicroKernelSpec {
                mr,
                nr: 16,
                k_pairs: k / 2,
                k_odd: false,
                lda_bytes: a_row_bytes(k),
                a_fmt: AFormat::Bf16,
                ldc_bytes: n * if out_bf16 { 2 } else { 4 },
                n_tail: 16,
                out_bf16,
                opts: KernelOptions {
                    neon: NeonOptions {
                        w_int8: true,
                        w_q4: q4,
                        w_sse42: true,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                k_dynamic: false,
            };
            let bytes = super::gemm_int8_sse42::emit(&spec).unwrap();
            let page = exec(&bytes);
            let run: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(page.as_ptr()) };
            let c = if out_bf16 {
                unsafe { c16.as_mut_ptr().add(b * 16).cast::<u8>() }
            } else {
                unsafe { c32.as_mut_ptr().add(b * 16).cast::<u8>() }
            };
            unsafe { run(a_q.as_ptr(), packed.as_ptr().add(b * block), c) };
        }
        for i in 0..mr {
            for j in 0..n {
                let mut acc = 0.0f64;
                for g in 0..k / GROUP {
                    let arow = &a_q[i * a_row_bytes(k)..];
                    let sa = f32::from_le_bytes(arow[k + 8 * g..k + 8 * g + 4].try_into().unwrap());
                    let (b, lane) = (j / 16, j % 16);
                    let base = b * block + g * int8::group_bytes(q4);
                    let sw_at = base + if q4 { 256 } else { 512 } + 4 * lane;
                    let sw = f32::from_le_bytes(packed[sw_at..sw_at + 4].try_into().unwrap());
                    let mut dot = 0i32;
                    for kk in 0..32 {
                        let qw = if q4 {
                            let byte = packed[base + (kk / 8) * 64 + lane * 4 + kk % 4];
                            i32::from(if kk % 8 >= 4 { byte >> 4 } else { byte & 0xf }) - 8
                        } else {
                            i32::from(
                                (packed[base + (kk / 4) * 64 + lane * 4 + kk % 4] ^ 0x80) as i8,
                            )
                        };
                        dot += qw * i32::from(arow[g * 32 + kk] as i8);
                    }
                    acc += f64::from(sa) * f64::from(sw) * f64::from(dot);
                }
                let got = if out_bf16 {
                    f64::from(f(c16[i * n + j]))
                } else {
                    f64::from(c32[i * n + j])
                };
                let tol = if out_bf16 { 8e-3 } else { 1e-4 };
                assert!(
                    (got - acc).abs() <= tol * acc.abs().max(1.0),
                    "sse42 q4 {q4} bf16 {out_bf16} C[{i}][{j}] = {got}, reference {acc}"
                );
            }
        }
    }
}

/// The SSE4.2 Q4 kernel (`pmaddubsw`/`pmaddwd` emulation of `vpdpbusd`) matches the scalar
/// reference. Only Q4: with int8 weights `pmaddubsw` saturates its 16-bit intermediate, so that
/// path is approximate.
#[test]
fn q4_gemm_sse42_matches_reference() {
    gemm_check_sse42(true);
}

#[cfg(test)]
type EmitFn = fn(&MicroKernelSpec) -> crate::core::error::Result<Vec<u8>>;

/// Time `reps` full (1×n) Q4 decode projections of the kernel emitted by `emit`, min of 5 trials.
#[cfg(test)]
fn time_q4(emit: EmitFn, n: usize, k: usize, reps: usize) -> std::time::Duration {
    let mut seed = 1u64;
    let w: Vec<u16> = (0..n * k).map(|_| bf16(rng(&mut seed))).collect();
    let packed = int8::pack_q4(&w, n, k);
    let block = k / GROUP * int8::group_bytes(true);
    let a_src: Vec<u16> = (0..k).map(|_| bf16(rng(&mut seed) * 3.0)).collect();
    let a_q = quantize(&a_src, 1, k);
    let mut c = vec![0f32; n];
    let spec = MicroKernelSpec {
        mr: 1,
        nr: 16,
        k_pairs: k / 2,
        k_odd: false,
        lda_bytes: a_row_bytes(k),
        a_fmt: AFormat::Bf16,
        ldc_bytes: n * 4,
        n_tail: 16,
        out_bf16: false,
        opts: KernelOptions {
            neon: NeonOptions {
                w_int8: true,
                w_q4: true,
                ..Default::default()
            },
            ..Default::default()
        },
        k_dynamic: false,
    };
    let bytes = emit(&spec).unwrap();
    let page = exec(&bytes);
    let run: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8) =
        unsafe { std::mem::transmute(page.as_ptr()) };
    let blocks = n / 16;
    let project = |c: &mut [f32]| {
        for b in 0..blocks {
            unsafe {
                run(
                    a_q.as_ptr(),
                    packed.as_ptr().add(b * block),
                    c.as_mut_ptr().add(b * 16).cast::<u8>(),
                )
            };
        }
    };
    for _ in 0..200 {
        project(&mut c);
    }
    let mut best = std::time::Duration::from_secs(3600);
    for _ in 0..5 {
        let t = std::time::Instant::now();
        for _ in 0..reps {
            project(&mut c);
        }
        best = best.min(t.elapsed());
    }
    std::hint::black_box(&c);
    best
}

/// `cargo test --release --lib bench_sse42_vs_vnni_q4 -- --ignored --nocapture`: the cost of
/// emulating `vpdpbusd` in SSE4.2. Runs the SSE4.2 Q4 kernel always, the AVX-VNNI one only where
/// the ISA has it (same machine → clean ratio).
#[test]
#[ignore = "a speed measurement, run by hand"]
fn bench_sse42_vs_vnni_q4() {
    let vnni = crate::core::isa::feature("avxvnni");
    println!("\n== Q4 GEMM micro-kernel: SSE4.2 (emulated) vs AVX-VNNI (vpdpbusd) ==");
    println!("AVX-VNNI available on this machine: {vnni}");
    for (label, n, k, reps) in [
        (
            "hot (weights L1-resident)",
            16usize,
            2048usize,
            200_000usize,
        ),
        ("streaming (10 MB weights)", 4096, 4096, 300),
    ] {
        let macs = (n as f64) * (k as f64) * (reps as f64);
        let sse = time_q4(super::gemm_int8_sse42::emit, n, k, reps);
        let sse_g = macs / sse.as_secs_f64() / 1e9;
        print!("[{label}] n={n} k={k}: SSE4.2 {sse_g:7.2} GMAC/s");
        if vnni {
            let v = time_q4(super::gemm_int8::emit, n, k, reps);
            let v_g = macs / v.as_secs_f64() / 1e9;
            println!(
                " | VNNI {v_g:7.2} GMAC/s | VNNI is {:.2}× faster",
                v_g / sse_g
            );
        } else {
            println!(" | (no VNNI here)");
        }
    }
    println!();
}

/// The `zmm` kernel against the `ymm` one, bit for bit: each row of a `zmm` tile of 1 to 8 rows
/// against the `ymm` kernel run on that row alone, Q4 and int8, f32 and bf16 out.
fn zmm_vs_ymm(q4: bool) {
    let f = crate::core::isa::feature;
    if !(f("avxvnni") && f("avx512f") && f("avx512bw") && f("avx512vnni")) {
        return;
    }
    let (n, k) = (64usize, 1024usize);
    let mut seed = if q4 { 17 } else { 23 };
    let w: Vec<u16> = (0..n * k)
        .map(|i| bf16(rng(&mut seed) * if i % 97 == 0 { 40.0 } else { 1.0 }))
        .collect();
    let packed = if q4 {
        int8::pack_q4(&w, n, k)
    } else {
        int8::pack_int8(&w, n, k)
    };
    let block = k / GROUP * int8::group_bytes(q4);
    for mr in 1..=super::gemm_int8::ZMM_ROWS {
        for out_bf16 in [false, true] {
            let a_src: Vec<u16> = (0..mr * k)
                .map(|i| bf16(rng(&mut seed) * if i % 53 == 0 { 30.0 } else { 2.0 }))
                .collect();
            let a_q = quantize(&a_src, mr, k);
            let es = if out_bf16 { 2 } else { 4 };
            let spec = |rows: usize| MicroKernelSpec {
                mr: rows,
                nr: 16,
                k_pairs: k / 2,
                k_odd: false,
                lda_bytes: a_row_bytes(k),
                a_fmt: AFormat::Bf16,
                ldc_bytes: n * es,
                n_tail: 16,
                out_bf16,
                opts: KernelOptions {
                    neon: NeonOptions {
                        w_int8: true,
                        w_q4: q4,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                k_dynamic: false,
            };
            let run = |bytes: &[u8], a: *const u8, c: &mut [u8]| {
                let page = exec(bytes);
                let call: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8) =
                    unsafe { std::mem::transmute(page.as_ptr()) };
                for b in 0..n / 16 {
                    unsafe {
                        call(
                            a,
                            packed.as_ptr().add(b * block),
                            c.as_mut_ptr().add(b * 16 * es),
                        )
                    };
                }
            };
            let mut zc = vec![0u8; mr * n * es];
            run(
                &super::gemm_int8::emit_with(&spec(mr), true).unwrap(),
                a_q.as_ptr(),
                &mut zc,
            );
            let one = super::gemm_int8::emit_with(&spec(1), false).unwrap();
            for i in 0..mr {
                let mut yc = vec![0u8; n * es];
                run(
                    &one,
                    unsafe { a_q.as_ptr().add(i * a_row_bytes(k)) },
                    &mut yc,
                );
                assert_eq!(
                    &zc[i * n * es..(i + 1) * n * es],
                    &yc[..],
                    "q4 {q4} mr {mr} bf16 {out_bf16} row {i}"
                );
            }
        }
    }
}

#[test]
fn q4_zmm_matches_ymm() {
    zmm_vs_ymm(true);
}

#[test]
fn int8_zmm_matches_ymm() {
    zmm_vs_ymm(false);
}

/// `cargo test --release --lib q4_zmm_speed -- --ignored --nocapture`: the `zmm` kernel against the
/// `ymm` one, eight rows (four tiles of two on `ymm`), weights L1-resident.
#[test]
#[ignore = "a speed measurement, run by hand"]
fn q4_zmm_speed() {
    if !crate::core::isa::feature("avx512vnni") {
        return;
    }
    let (n, k, reps) = (16usize, 1024usize, 8_000usize);
    let mut seed = 3u64;
    let w: Vec<u16> = (0..n * k).map(|_| bf16(rng(&mut seed))).collect();
    let packed = int8::pack_q4(&w, n, k);
    let a_src: Vec<u16> = (0..120 * k).map(|_| bf16(rng(&mut seed))).collect();
    let a_q = quantize(&a_src, 120, k);
    let mut c = vec![0u16; 120 * n];
    for (label, zmm, mr) in [
        ("ymm 2", false, 2usize),
        ("zmm 4", true, 4),
        ("zmm 6", true, 6),
        ("zmm 8", true, 8),
        ("zmm 10", true, 10),
    ] {
        let spec = MicroKernelSpec {
            mr,
            nr: 16,
            k_pairs: k / 2,
            k_odd: false,
            lda_bytes: a_row_bytes(k),
            a_fmt: AFormat::Bf16,
            ldc_bytes: n * 2,
            n_tail: 16,
            out_bf16: true,
            opts: KernelOptions {
                neon: NeonOptions {
                    w_int8: true,
                    w_q4: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            k_dynamic: false,
        };
        let bytes = super::gemm_int8::emit_with(&spec, zmm).unwrap();
        let page = exec(&bytes);
        let call: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8) =
            unsafe { std::mem::transmute(page.as_ptr()) };
        let mut best = std::time::Duration::from_secs(3600);
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for _ in 0..reps {
                for r in (0..120).step_by(mr) {
                    unsafe {
                        call(
                            a_q.as_ptr().add(r * a_row_bytes(k)),
                            packed.as_ptr(),
                            c.as_mut_ptr().add(r * n).cast(),
                        )
                    };
                }
            }
            best = best.min(t.elapsed());
        }
        let macs = (120 * n * k * reps) as f64;
        println!(
            "{label} rows: {:.1} GMAC/s",
            macs / best.as_secs_f64() / 1e9
        );
    }
}

/// One weight block after another through the kernel `bytes`: the `mr` rows of `a_q` against the
/// `n` columns.
fn run_blocks(
    bytes: &[u8],
    a_q: &[u8],
    packed: &[u8],
    n: usize,
    block: usize,
    mr: usize,
    es: usize,
) -> Vec<u8> {
    let page = exec(bytes);
    let call: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8) =
        unsafe { std::mem::transmute(page.as_ptr()) };
    let mut c = vec![0u8; mr * n * es];
    for b in 0..n / 16 {
        unsafe {
            call(
                a_q.as_ptr(),
                packed.as_ptr().add(b * block),
                c.as_mut_ptr().add(b * 16 * es),
            )
        };
    }
    c
}

/// The bits the `ymm` kernel must give, in scalars: per group the exact integer dot product, `cvt`
/// to f32, then `acc = fma(dot, scale_w · scale_a, acc)` from the first group on; bf16 rounded to
/// nearest even.
fn ymm_reference(
    a_q: &[u8],
    packed: &[u8],
    n: usize,
    k: usize,
    mr: usize,
    q4: bool,
    out_bf16: bool,
) -> Vec<u8> {
    ymm_reference_with(a_q, packed, n, k, mr, q4, out_bf16, false)
}

/// [`ymm_reference`], or with `saturate` (int8) the former AVX2 step in scalars: per four bytes the
/// offset codes `u = q + 128` against the activations, each adjacent pair `u0·a0 + u1·a1`
/// saturated to `i16` as `vpmaddubsw` does, then `− 128 · Σ a` per group.
#[allow(clippy::too_many_arguments)]
fn ymm_reference_with(
    a_q: &[u8],
    packed: &[u8],
    n: usize,
    k: usize,
    mr: usize,
    q4: bool,
    out_bf16: bool,
    saturate: bool,
) -> Vec<u8> {
    let block = k / GROUP * int8::group_bytes(q4);
    let mut out = Vec::new();
    for i in 0..mr {
        let arow = &a_q[i * a_row_bytes(k)..];
        for j in 0..n {
            let mut acc = 0.0f32;
            for g in 0..k / GROUP {
                let sa = f32::from_le_bytes(arow[k + 8 * g..k + 8 * g + 4].try_into().unwrap());
                let (b, lane) = (j / 16, j % 16);
                let base = b * block + g * int8::group_bytes(q4);
                let sw_at = base + if q4 { 256 } else { 512 } + 4 * lane;
                let sw = f32::from_le_bytes(packed[sw_at..sw_at + 4].try_into().unwrap());
                let mut dot = 0i32;
                if saturate {
                    assert!(!q4);
                    for kk in (0..32).step_by(2) {
                        let u =
                            |kk: usize| i32::from(packed[base + (kk / 4) * 64 + lane * 4 + kk % 4]);
                        let a = |kk: usize| i32::from(arow[g * 32 + kk] as i8);
                        let pair = u(kk) * a(kk) + u(kk + 1) * a(kk + 1);
                        dot += pair.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
                        dot -= 128 * (a(kk) + a(kk + 1));
                    }
                } else {
                    for kk in 0..32 {
                        let qw = if q4 {
                            let byte = packed[base + (kk / 8) * 64 + lane * 4 + kk % 4];
                            i32::from(if kk % 8 >= 4 { byte >> 4 } else { byte & 0xf }) - 8
                        } else {
                            i32::from(
                                (packed[base + (kk / 4) * 64 + lane * 4 + kk % 4] ^ 0x80) as i8,
                            )
                        };
                        dot += qw * i32::from(arow[g * 32 + kk] as i8);
                    }
                }
                acc = (dot as f32).mul_add(sw * sa, acc);
            }
            if out_bf16 {
                let x = acc.to_bits();
                let r = (x.wrapping_add((x >> 16) & 1).wrapping_add(0x7fff) >> 16) as u16;
                out.extend_from_slice(&r.to_le_bytes());
            } else {
                out.extend_from_slice(&acc.to_le_bytes());
            }
        }
    }
    out
}

/// The `ymm` kernel's dot products this machine can run: `vpdpbusd` with AVX-VNNI, the AVX2 forms
/// always (the engine's floor). int8: the AVX2 form this machine selects without VNNI
/// (`ymm_dot`), `Avx2Sign` on a VNNI machine, and `Avx2SignXor` (the same step on offset codes);
/// the former saturating `Avx2` has its own test (`int8_ymm_avx2_sat_control`).
fn ymm_dots(q4: bool) -> Vec<super::gemm_int8::YmmDot> {
    use super::gemm_int8::YmmDot;
    let mut dots = Vec::new();
    if crate::core::isa::feature("avxvnni") {
        dots.push(YmmDot::Vnni);
    }
    if crate::core::isa::feature("avx2") {
        if q4 {
            dots.extend([YmmDot::Avx2Words, YmmDot::Avx2]);
        } else {
            match super::gemm_int8::ymm_dot(false) {
                YmmDot::Vnni => dots.push(YmmDot::Avx2Sign),
                d => dots.push(d),
            }
            dots.push(YmmDot::Avx2SignXor);
        }
    }
    dots
}

/// The int8 weights `packed` (offset codes `q + 128`, `n_blocks` R16 blocks of `k`) as the signed
/// packing stores them: each code byte `^ 0x80`, the scales as they are. Padding rows become `q =
/// −128` here where `pack_int8_as(.., false)` leaves `0`: both have a zero scale.
fn int8_to_signed(packed: &[u8], n_blocks: usize, k: usize) -> Vec<u8> {
    let mut out = packed.to_vec();
    let block = k / GROUP * int8::GROUP_BYTES;
    for b in 0..n_blocks {
        for g in 0..k / GROUP {
            let base = b * block + g * int8::GROUP_BYTES;
            for byte in &mut out[base..base + 512] {
                *byte ^= 0x80;
            }
        }
    }
    out
}

/// int8 weights at the bounds, as packed bytes `u = q + 128`: `0xff` (`q = 127`), `0x00` (`q =
/// −128`, the padding rows of `pack_int8`), `0x01` (`q = −127`), `0x80` (`q = 0`), `0x81`, `0x85`
/// (weights near zero: `u` near 128, already enough to saturate a pair of activations at 127),
/// `0x7f`, `0xc0`.
fn int8_extreme_byte(idx: usize, b: usize, g: usize) -> u8 {
    [0xff, 0x00, 0x01, 0x85, 0x80, 0x7f, 0x81, 0xc0][(idx * 7 + b + 3 * g) % 8]
}

/// Every `ymm` form of the kernel, bit for bit against [`ymm_reference`] (so the AVX2 forms give
/// `vpdpbusd`'s bits): `K` from one group to 4 096, one and two rows, f32 and bf16 out; then the
/// extremes (activations ±127; Q4: every code 15 or 0, a 16-bit lane of `Avx2Words` at
/// `±16·15·127`; int8: the codes of [`int8_extreme_byte`], where the former `Avx2` step saturates).
fn ymm_bits(q4: bool) {
    let dots = ymm_dots(q4);
    if dots.is_empty() {
        return;
    }
    let n = 48usize;
    let mut seed = if q4 { 31 } else { 37 };
    let mut cases = 0;
    for k in [32usize, 64, 96, 160, 1024, 4096] {
        let w: Vec<u16> = (0..n * k)
            .map(|i| bf16(rng(&mut seed) * if i % 89 == 0 { 25.0 } else { 1.0 }))
            .collect();
        // Offset codes, as the reference reads them; `int8_to_signed` for a form that reads signed.
        let mut packed = if q4 {
            int8::pack_q4(&w, n, k)
        } else {
            int8::pack_int8_as(&w, n, k, true)
        };
        let block = k / GROUP * int8::group_bytes(q4);
        for extreme in [false, true] {
            if extreme && !q4 {
                for b in 0..n / 16 {
                    for g in 0..k / GROUP {
                        let base = b * block + g * int8::group_bytes(q4);
                        for (idx, byte) in packed[base..base + 512].iter_mut().enumerate() {
                            *byte = int8_extreme_byte(idx, b, g);
                        }
                    }
                }
            } else if extreme {
                for b in 0..n / 16 {
                    for g in 0..k / GROUP {
                        let base = b * block + g * int8::group_bytes(q4);
                        let fill = if (b + g) % 3 == 2 { 0x00 } else { 0xff };
                        packed[base..base + 256].fill(fill);
                    }
                }
            }
            for mr in 1..=super::gemm_int8::MAX_ROWS {
                for out_bf16 in [false, true] {
                    let a_src: Vec<u16> = if extreme {
                        (0..mr * k)
                            .map(|i| bf16(if (i / k + i / 64) % 2 == 0 { -1.0 } else { 1.0 }))
                            .collect()
                    } else {
                        (0..mr * k)
                            .map(|i| bf16(rng(&mut seed) * if i % 53 == 0 { 30.0 } else { 2.0 }))
                            .collect()
                    };
                    let a_q = quantize(&a_src, mr, k);
                    let es = if out_bf16 { 2 } else { 4 };
                    let spec = MicroKernelSpec {
                        mr,
                        nr: 16,
                        k_pairs: k / 2,
                        k_odd: false,
                        lda_bytes: a_row_bytes(k),
                        a_fmt: AFormat::Bf16,
                        ldc_bytes: n * es,
                        n_tail: 16,
                        out_bf16,
                        opts: KernelOptions {
                            neon: NeonOptions {
                                w_int8: true,
                                w_q4: q4,
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                        k_dynamic: false,
                    };
                    let want = ymm_reference(&a_q, &packed, n, k, mr, q4, out_bf16);
                    let signed = if q4 {
                        Vec::new()
                    } else {
                        int8_to_signed(&packed, n / 16, k)
                    };
                    for &dot in &dots {
                        let input = if !q4 && super::gemm_int8::reads_signed(dot) {
                            &signed
                        } else {
                            &packed
                        };
                        let got = run_blocks(
                            &super::gemm_int8::emit_ymm(&spec, dot).unwrap(),
                            &a_q,
                            input,
                            n,
                            block,
                            mr,
                            es,
                        );
                        for (e, (g, r)) in got.chunks(es).zip(want.chunks(es)).enumerate() {
                            assert_eq!(g, r, "{dot:?} q4 {q4} k {k} extreme {extreme} mr {mr} bf16 {out_bf16} C[{}][{}]", e / n, e % n);
                        }
                        cases += 1;
                    }
                }
            }
        }
    }
    println!("ymm_bits q4 {q4}: {cases} kernels bit for bit ({dots:?})");
}

#[test]
fn q4_ymm_avx2_bits() {
    ymm_bits(true);
}

#[test]
fn int8_ymm_bits() {
    ymm_bits(false);
}

/// The same weights packed both ways (`pack_int8_as`, offset `q + 128` and signed `q`; 40 rows, so
/// eight padding rows): the codes of the real rows differ by `0x80` only and the scales are equal;
/// then the kernel on each packing, bit for bit: `Avx2Sign` on the signed one against
/// `Avx2SignXor` (and `vpdpbusd` where the machine has it) on the offset one, and both against the
/// exact reference, one and two rows, f32 and bf16 out, `K` from one group to 4 096.
#[test]
fn int8_signed_pack_same_bits() {
    use super::gemm_int8::YmmDot;
    if !crate::core::isa::feature("avx2") {
        return;
    }
    let (rows, n) = (40usize, 48usize);
    let mut seed = 43u64;
    let mut cases = 0;
    for k in [32usize, 96, 1024, 4096] {
        let w: Vec<u16> = (0..rows * k)
            .map(|i| bf16(rng(&mut seed) * if i % 89 == 0 { 25.0 } else { 1.0 }))
            .collect();
        let offset = int8::pack_int8_as(&w, rows, k, true);
        let signed = int8::pack_int8_as(&w, rows, k, false);
        assert_eq!(offset.len(), signed.len());
        let block = k / GROUP * int8::GROUP_BYTES;
        for b in 0..n / 16 {
            for g in 0..k / GROUP {
                let base = b * block + g * int8::GROUP_BYTES;
                for lane in 0..16 {
                    let real = b * 16 + lane < rows;
                    for s in 0..8 {
                        for kk in 0..4 {
                            let at = base + s * 64 + (lane / 4) * 16 + (lane % 4) * 4 + kk;
                            let want = if real { offset[at] ^ 0x80 } else { 0 };
                            assert_eq!(signed[at], want, "k {k} block {b} group {g} lane {lane}");
                        }
                    }
                    let sw = base + 512 + 4 * lane;
                    assert_eq!(
                        offset[sw..sw + 4],
                        signed[sw..sw + 4],
                        "scale k {k} lane {lane}"
                    );
                }
            }
        }
        let mut others = vec![YmmDot::Avx2SignXor];
        if crate::core::isa::feature("avxvnni") {
            others.push(YmmDot::Vnni);
        }
        for mr in 1..=super::gemm_int8::MAX_ROWS {
            for out_bf16 in [false, true] {
                let a_src: Vec<u16> = (0..mr * k)
                    .map(|i| bf16(rng(&mut seed) * if i % 53 == 0 { 30.0 } else { 2.0 }))
                    .collect();
                let a_q = quantize(&a_src, mr, k);
                let es = if out_bf16 { 2 } else { 4 };
                let spec = MicroKernelSpec {
                    mr,
                    nr: 16,
                    k_pairs: k / 2,
                    k_odd: false,
                    lda_bytes: a_row_bytes(k),
                    a_fmt: AFormat::Bf16,
                    ldc_bytes: n * es,
                    n_tail: 16,
                    out_bf16,
                    opts: KernelOptions {
                        neon: NeonOptions {
                            w_int8: true,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    k_dynamic: false,
                };
                let run = |dot: YmmDot, packed: &[u8]| {
                    let bytes = super::gemm_int8::emit_ymm(&spec, dot).unwrap();
                    run_blocks(&bytes, &a_q, packed, n, block, mr, es)
                };
                let got = run(YmmDot::Avx2Sign, &signed);
                let want = ymm_reference(&a_q, &offset, n, k, mr, false, out_bf16);
                assert_eq!(
                    got, want,
                    "Avx2Sign k {k} mr {mr} bf16 {out_bf16}: reference"
                );
                for &dot in &others {
                    assert_eq!(
                        got,
                        run(dot, &offset),
                        "Avx2Sign on signed codes, {dot:?} on offset codes, k {k} mr {mr} bf16 {out_bf16}"
                    );
                    cases += 1;
                }
            }
        }
    }
    println!("int8_signed_pack_same_bits: {cases} comparisons bit for bit");
}

/// The former int8 AVX2 step (`YmmDot::Avx2`, `HERBERT_INT8_AVX2_SAT=1`), on the extremes of
/// `int8_ymm_bits`: bit for bit the scalar model that saturates each pair to `i16`
/// (`ymm_reference_with(.., saturate)`), and how many outputs differ from the exact reference.
/// The saturation is then the whole difference.
#[test]
fn int8_ymm_avx2_sat_control() {
    use super::gemm_int8::YmmDot;
    if !crate::core::isa::feature("avx2") {
        return;
    }
    let (n, mut seed) = (48usize, 41u64);
    for k in [32usize, 1024] {
        let w: Vec<u16> = (0..n * k).map(|_| bf16(rng(&mut seed))).collect();
        let packed_rand = int8::pack_int8_as(&w, n, k, true);
        let block = k / GROUP * int8::group_bytes(false);
        let mut packed_ext = packed_rand.clone();
        for b in 0..n / 16 {
            for g in 0..k / GROUP {
                let base = b * block + g * int8::group_bytes(false);
                for (idx, byte) in packed_ext[base..base + 512].iter_mut().enumerate() {
                    *byte = int8_extreme_byte(idx, b, g);
                }
            }
        }
        for (label, packed) in [("random", &packed_rand), ("extreme", &packed_ext)] {
            for mr in 1..=super::gemm_int8::MAX_ROWS {
                let a_src: Vec<u16> = if label == "extreme" {
                    (0..mr * k)
                        .map(|i| bf16(if (i / k + i / 64) % 2 == 0 { -1.0 } else { 1.0 }))
                        .collect()
                } else {
                    (0..mr * k)
                        .map(|i| bf16(rng(&mut seed) * if i % 53 == 0 { 30.0 } else { 2.0 }))
                        .collect()
                };
                let a_q = quantize(&a_src, mr, k);
                let spec = MicroKernelSpec {
                    mr,
                    nr: 16,
                    k_pairs: k / 2,
                    k_odd: false,
                    lda_bytes: a_row_bytes(k),
                    a_fmt: AFormat::Bf16,
                    ldc_bytes: n * 4,
                    n_tail: 16,
                    out_bf16: false,
                    opts: KernelOptions {
                        neon: NeonOptions {
                            w_int8: true,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    k_dynamic: false,
                };
                let got = run_blocks(
                    &super::gemm_int8::emit_ymm(&spec, YmmDot::Avx2).unwrap(),
                    &a_q,
                    packed,
                    n,
                    block,
                    mr,
                    4,
                );
                let sat = ymm_reference_with(&a_q, packed, n, k, mr, false, false, true);
                let exact = ymm_reference(&a_q, packed, n, k, mr, false, false);
                assert_eq!(
                    got, sat,
                    "Avx2 k {k} {label} mr {mr}: not the saturating model"
                );
                let differ = got
                    .chunks(4)
                    .zip(exact.chunks(4))
                    .filter(|(g, e)| g != e)
                    .count();
                println!(
                    "int8 Avx2 (former step) k {k} {label} mr {mr}: = saturating model, {differ} / {} outputs differ from the exact sums",
                    mr * n
                );
                if label == "extreme" {
                    assert!(differ > 0, "the extremes must saturate the former step");
                }
            }
        }
    }
}

/// A digest (FNV-1a) of the bytes `emit_ymm` gives for every form, row count and output, int8 and
/// Q4, `K` 1 024: run on two trees, the lines of the forms that must not change are compared.
#[test]
fn ymm_emit_digest() {
    use super::gemm_int8::YmmDot;
    let k = 1024usize;
    for q4 in [false, true] {
        for dot in [
            YmmDot::Vnni,
            YmmDot::Avx2,
            YmmDot::Avx2Words,
            YmmDot::Avx2Sign,
            YmmDot::Avx2SignXor,
        ] {
            for mr in 1..=super::gemm_int8::MAX_ROWS {
                for out_bf16 in [false, true] {
                    let spec = MicroKernelSpec {
                        mr,
                        nr: 16,
                        k_pairs: k / 2,
                        k_odd: false,
                        lda_bytes: a_row_bytes(k),
                        a_fmt: AFormat::Bf16,
                        ldc_bytes: 48 * if out_bf16 { 2 } else { 4 },
                        n_tail: 16,
                        out_bf16,
                        opts: KernelOptions {
                            neon: NeonOptions {
                                w_int8: true,
                                w_q4: q4,
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                        k_dynamic: false,
                    };
                    let bytes = super::gemm_int8::emit_ymm(&spec, dot).unwrap();
                    let h = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
                    });
                    println!(
                        "digest q4 {q4} {dot:?} mr {mr} bf16 {out_bf16}: {} bytes {h:016x}",
                        bytes.len()
                    );
                }
            }
        }
    }
}

/// `cargo test --release --lib q4_ymm_dot_speed -- --ignored --nocapture`: the `ymm` kernel's dot
/// products this machine runs, one and two rows, weights L1-resident (sixteen columns, `K` 1 024,
/// 120 rows) and streaming (4 096 × 4 096, one row: a decode projection).
#[test]
#[ignore = "a speed measurement, run by hand"]
fn q4_ymm_dot_speed() {
    let (n, k, reps) = (16usize, 1024usize, 4_000usize);
    let mut seed = 3u64;
    let w: Vec<u16> = (0..n * k).map(|_| bf16(rng(&mut seed))).collect();
    let packed = int8::pack_q4(&w, n, k);
    let a_src: Vec<u16> = (0..120 * k).map(|_| bf16(rng(&mut seed))).collect();
    let a_q = quantize(&a_src, 120, k);
    let mut c = vec![0u16; 120 * n];
    for dot in ymm_dots(true) {
        for mr in [1usize, 2] {
            let spec = MicroKernelSpec {
                mr,
                nr: 16,
                k_pairs: k / 2,
                k_odd: false,
                lda_bytes: a_row_bytes(k),
                a_fmt: AFormat::Bf16,
                ldc_bytes: n * 2,
                n_tail: 16,
                out_bf16: true,
                opts: KernelOptions {
                    neon: NeonOptions {
                        w_int8: true,
                        w_q4: true,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                k_dynamic: false,
            };
            let bytes = super::gemm_int8::emit_ymm(&spec, dot).unwrap();
            let page = exec(&bytes);
            let call: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(page.as_ptr()) };
            let mut best = std::time::Duration::from_secs(3600);
            for _ in 0..5 {
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    for r in (0..120).step_by(mr) {
                        unsafe {
                            call(
                                a_q.as_ptr().add(r * a_row_bytes(k)),
                                packed.as_ptr(),
                                c.as_mut_ptr().add(r * n).cast(),
                            )
                        };
                    }
                }
                best = best.min(t.elapsed());
            }
            let macs = (120 * n * k * reps) as f64;
            println!(
                "{dot:?} {mr} rows, hot: {:.1} GMAC/s",
                macs / best.as_secs_f64() / 1e9
            );
        }
    }
    let sse = time_q4(super::gemm_int8_sse42::emit, 4096, 4096, 300);
    println!(
        "SSE4.2 1 row, streaming 4096x4096: {:.2} GMAC/s",
        4096.0 * 4096.0 * 300.0 / sse.as_secs_f64() / 1e9
    );
    let ymm = time_q4(super::gemm_int8::emit, 4096, 4096, 300);
    println!(
        "gemm_int8 ({}) 1 row, streaming 4096x4096: {:.2} GMAC/s",
        super::gemm_int8::name(true),
        4096.0 * 4096.0 * 300.0 / ymm.as_secs_f64() / 1e9
    );
}

/// `cargo test --release --lib int8_ymm_dot_speed -- --ignored --nocapture`: the int8 `ymm` kernel,
/// one and two rows, weights L1-resident (sixteen columns, `K` 1 024, 120 rows), with the former
/// saturating step (`Avx2`), the exact one on offset codes with a `vpxor` per load
/// (`Avx2SignXor`), the exact one on weights packed as signed codes (`Avx2Sign`, the default
/// without VNNI) and `vpdpbusd` where the machine has it. Five runs of 4 000 passes each, the best
/// kept, then the same order again.
#[test]
#[ignore = "a speed measurement, run by hand"]
fn int8_ymm_dot_speed() {
    use super::gemm_int8::YmmDot;
    let (n, k, reps) = (16usize, 1024usize, 4_000usize);
    let mut seed = 3u64;
    let w: Vec<u16> = (0..n * k).map(|_| bf16(rng(&mut seed))).collect();
    let offset = int8::pack_int8_as(&w, n, k, true);
    let signed = int8::pack_int8_as(&w, n, k, false);
    let a_src: Vec<u16> = (0..120 * k).map(|_| bf16(rng(&mut seed))).collect();
    let a_q = quantize(&a_src, 120, k);
    let mut c = vec![0u16; 120 * n];
    let mut dots = vec![YmmDot::Avx2, YmmDot::Avx2SignXor, YmmDot::Avx2Sign];
    if crate::core::isa::feature("avxvnni") {
        dots.push(YmmDot::Vnni);
    }
    for pass in 0..2 {
        for &dot in &dots {
            for mr in [1usize, 2] {
                let spec = MicroKernelSpec {
                    mr,
                    nr: 16,
                    k_pairs: k / 2,
                    k_odd: false,
                    lda_bytes: a_row_bytes(k),
                    a_fmt: AFormat::Bf16,
                    ldc_bytes: n * 2,
                    n_tail: 16,
                    out_bf16: true,
                    opts: KernelOptions {
                        neon: NeonOptions {
                            w_int8: true,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    k_dynamic: false,
                };
                let bytes = super::gemm_int8::emit_ymm(&spec, dot).unwrap();
                let packed = if super::gemm_int8::reads_signed(dot) {
                    &signed
                } else {
                    &offset
                };
                let page = exec(&bytes);
                let call: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8) =
                    unsafe { std::mem::transmute(page.as_ptr()) };
                let mut best = std::time::Duration::from_secs(3600);
                for _ in 0..5 {
                    let t = std::time::Instant::now();
                    for _ in 0..reps {
                        for r in (0..120).step_by(mr) {
                            unsafe {
                                call(
                                    a_q.as_ptr().add(r * a_row_bytes(k)),
                                    packed.as_ptr(),
                                    c.as_mut_ptr().add(r * n).cast(),
                                )
                            };
                        }
                    }
                    best = best.min(t.elapsed());
                }
                let macs = (120 * n * k * reps) as f64;
                println!(
                    "pass {pass} int8 {dot:?} {mr} rows, hot: {:.2} GMAC/s ({} bytes)",
                    macs / best.as_secs_f64() / 1e9,
                    bytes.len()
                );
            }
        }
    }
}

/// Compare emitted AVX-512 Q4 kernels with shared g32 activation metadata.
#[test]
#[ignore = "a speed measurement, run by hand"]
fn q4_weight_group_speed_zmm() {
    for feature in ["avx512f", "avx512bw", "avx512vnni"] {
        assert!(crate::core::isa::feature(feature), "missing {feature}");
    }
    crate::jit::q4_group_bench::run(&[1, 2, 8], &[32, 16, 64], true, |spec, group| match group {
        16 => super::gemm_int8::emit_zmm_g16(spec),
        64 => super::gemm_int8::emit_zmm_g64(spec),
        _ => super::gemm_int8::emit_with(spec, true),
    });
}

/// Compare emitted AVX2 Q4 kernels with shared g32 activation metadata.
#[test]
#[ignore = "a speed measurement, run by hand"]
fn q4_weight_group_speed_ymm() {
    for feature in ["avx2", "fma"] {
        assert!(crate::core::isa::feature(feature), "missing {feature}");
    }
    q4_weight_group_speed_ymm_with(super::gemm_int8::YmmDot::Avx2Words);
}

/// Compare emitted AVX-VNNI Q4 kernels with shared g32 activation metadata.
#[test]
#[ignore = "a speed measurement, run by hand"]
fn q4_weight_group_speed_vnni() {
    assert!(crate::core::isa::feature("avxvnni"), "missing AVX-VNNI");
    q4_weight_group_speed_ymm_with(super::gemm_int8::YmmDot::Vnni);
}

fn q4_weight_group_speed_ymm_with(dot: super::gemm_int8::YmmDot) {
    crate::jit::q4_group_bench::run(&[1, 2], &[32, 16, 64], true, |spec, group| match group {
        16 => super::gemm_int8::emit_ymm_g16(spec, dot),
        64 => super::gemm_int8::emit_ymm_g64(spec, dot),
        _ => super::gemm_int8::emit_ymm(spec, dot),
    });
}

#[test]
fn d4_table_avx512_gemm_matches_packed_reference() {
    if !super::gemm_int8::zmm() || !crate::core::isa::feature("f16c") {
        return;
    }
    for mr in [1, 2, 4, 8] {
        if mr <= super::gemm_int8::max_rows() {
            crate::jit::q4_layout::table_gemm_oracle(mr, 32, super::gemm_int8::emit);
        }
    }
}

#[test]
#[ignore = "pinned microbenchmark; run outside a model campaign"]
fn q4_layout_speed_avx512() {
    use crate::jit::q4_layout::{pack_affine, pack_affine_bf16, pack_super8, pack_table};
    use std::{hint::black_box, time::Instant};

    assert!(super::gemm_int8::zmm() && crate::core::isa::feature("f16c"));
    let out = std::path::PathBuf::from(std::env::var_os("HERBERT_Q4_LAYOUT_OUTPUT").unwrap());
    assert!(out.is_dir());
    let llc_bytes: usize = std::env::var("HERBERT_Q4_LAYOUT_LLC_BYTES")
        .unwrap()
        .parse()
        .unwrap();
    let (n, k) = (16, 1024);
    let stride = a_row_bytes(k);
    let mut seed = 41;
    let activations: Vec<_> = (0..8 * k).map(|_| bf16(rng(&mut seed))).collect();
    let qa = quantize(&activations, 8, k);

    const NAMES: [&str; 8] = [
        "g32", "table", "affine-bf16", "affine-fp16", "super8",
        "affine-bf16-last", "affine-fp16-last", "super8-last",
    ];
    let weights: Vec<_> = (0..n * k).map(|_| bf16(rng(&mut seed))).collect();
    let importance: Vec<_> = (0..k).map(|i| (1 + i % 11) as f32 / 6.0).collect();
    let importance = Some(importance.as_slice());
    let base_blocks = [
        crate::jit::int8::pack_q4_grouped_with_importance(
            &weights, n, k, GROUP, true, 3, 1, true, importance,
        ),
        pack_table(&weights, k, 3, importance),
        pack_affine_bf16(&weights, k, 3, importance),
        pack_affine(&weights, k, 3, importance),
        pack_super8(&weights, k, 3, importance),
    ];
    let index = |layout: usize| {
        if layout < base_blocks.len() { layout } else { layout - 3 }
    };
    let banks = base_blocks
        .each_ref()
        .map(|one| one.repeat((4 * llc_bytes).div_ceil(one.len())));

    println!("\nlayout,regime,mr,round,gmac_s,code_bytes,tile_weight_bytes,working_weight_bytes");
    for mr in [1, 2, 4, 8] {
        let kernel = |name: &str| {
            let spec = MicroKernelSpec {
                mr,
                nr: n,
                k_pairs: k / 2,
                k_odd: false,
                lda_bytes: stride,
                a_fmt: AFormat::Bf16,
                ldc_bytes: n * 4,
                n_tail: n,
                out_bf16: false,
                opts: KernelOptions {
                    neon: NeonOptions {
                        w_int8: true,
                        w_q4: true,
                        q4_table: name == "table",
                        q4_packed_bf16_scale: name == "g32",
                        q4_affine: name.starts_with("affine-"),
                        q4_affine_bf16: name.starts_with("affine-bf16"),
                        q4_super8: name.starts_with("super8"),
                        q4_affine_scale_last: name.ends_with("-last"),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                k_dynamic: false,
            };
            let bytes = super::gemm_int8::emit(&spec).unwrap();
            std::fs::write(
                out.join(format!("{name}-mr{mr}.asm")),
                crate::jit::listing::disassemble(&bytes, 0),
            )
            .unwrap();
            (exec(&bytes), bytes.len())
        };
        let kernels = NAMES.map(kernel);
        let mut output = vec![0.0f32; mr * n];
        for (regime, repeats) in [("warm", 200_000), ("stream", 8)] {
            let mut measure = |layout: usize, timed: bool| {
                let (page, _) = &kernels[layout];
                let run: unsafe extern "sysv64" fn(*const u8, *const u8, *mut f32) =
                    unsafe { std::mem::transmute(page.as_ptr()) };
                let weights = if regime == "warm" {
                    &base_blocks[index(layout)]
                } else {
                    &banks[index(layout)]
                };
                let start = Instant::now();
                let block_bytes = base_blocks[index(layout)].len();
                for _ in 0..if timed { repeats } else { 1 } {
                    for block in weights.chunks_exact(block_bytes) {
                        unsafe { run(qa.as_ptr(), block.as_ptr(), output.as_mut_ptr()) };
                    }
                }
                black_box(&output);
                start.elapsed().as_secs_f64()
            };
            for layout in 0..NAMES.len() {
                measure(layout, false);
            }
            for round in 0..7 {
                for step in 0..NAMES.len() {
                    let layout = (round + step) % NAMES.len();
                    let name = NAMES[layout];
                    let seconds = measure(layout, true);
                    let block_bytes = base_blocks[index(layout)].len();
                    let working_bytes = if regime == "warm" {
                        block_bytes
                    } else {
                        banks[index(layout)].len()
                    };
                    let count = working_bytes / block_bytes;
                    let macs = (count * repeats * mr * n * k) as f64;
                    println!(
                        "{name},{regime},{mr},{round},{:.8},{},{block_bytes},{working_bytes}",
                        macs / seconds / 1e9,
                        kernels[layout].1
                    );
                }
            }
        }
    }
}

/// `q4.scale16` (`int8::Q4_S16_GROUP_BYTES`): the kernels reading the 16-bit scales, in both forms,
/// give the bits of the kernel reading the f32 ones, on the zmm kernel (every height) and on the
/// ymm one (each dot product this machine runs), K from 256 to 8 192, f32 and bf16 outputs. Weights
/// over several decades, a group of zeros.
#[test]
fn q4_scale16_bits() {
    if !super::gemm_int8::available() {
        return;
    }
    let mut seed = 23u64;
    for k in [256usize, 512, 2048, 8192] {
        let n = 32usize;
        let mut w: Vec<u16> = (0..n * k)
            .map(|i| bf16(rng(&mut seed) * [1.0, 1e-3, 30.0, 1e-6][i / 32 % 4]))
            .collect();
        for v in &mut w[k + 64..k + 96] {
            *v = 0;
        }
        // Groups whose `signed_max / -8` is sub-normal (the case a scale's high half cannot hold):
        // largest value (1 + 2⁻⁷)·2⁻¹²⁵, and one of a negative largest value, below 2⁻¹³⁰.
        for (i, v) in w[3 * k + 32..3 * k + 64].iter_mut().enumerate() {
            *v =
                bf16(f32::from_bits(0x0101_0000) * if i == 5 { 1.0 } else { 0.3 * rng(&mut seed) });
        }
        for (i, v) in w[5 * k..5 * k + 32].iter_mut().enumerate() {
            *v = bf16(
                -f32::from_bits(0x0078_0000) * if i == 7 { 1.0 } else { 0.5 * rng(&mut seed) },
            );
        }
        let packed = int8::pack_q4(&w, n, k);
        let block32 = k / GROUP * int8::Q4_GROUP_BYTES;
        let mut arms: Vec<(bool, Option<super::gemm_int8::YmmDot>, usize)> = Vec::new();
        if super::gemm_int8::zmm() {
            arms.extend((1..=super::gemm_int8::ZMM_ROWS).map(|mr| (true, None, mr)));
        }
        let mut dots = vec![
            super::gemm_int8::YmmDot::Avx2,
            super::gemm_int8::YmmDot::Avx2Words,
        ];
        if crate::core::isa::feature("avxvnni") {
            dots.push(super::gemm_int8::YmmDot::Vnni);
        }
        for d in dots {
            arms.extend((1..=super::gemm_int8::MAX_ROWS).map(|mr| (false, Some(d), mr)));
        }
        for (zmm, dot, mr) in arms {
            let a_src: Vec<u16> = (0..mr * k).map(|_| bf16(rng(&mut seed) * 3.0)).collect();
            let a_q = quantize(&a_src, mr, k);
            for out_bf16 in [false, true] {
                let mut outs: Vec<Vec<u8>> = Vec::new();
                for form in 0..=2u8 {
                    let w_form = if form == 0 {
                        packed.clone()
                    } else {
                        int8::q4_narrow(&packed, &w, n, k, form).expect("scales on the grid")
                    };
                    let block = if form == 0 {
                        block32
                    } else {
                        k / GROUP * int8::Q4_S16_GROUP_BYTES
                    };
                    assert_eq!(w_form.len(), n / 16 * block);
                    let spec = MicroKernelSpec {
                        mr,
                        nr: 16,
                        k_pairs: k / 2,
                        k_odd: false,
                        lda_bytes: a_row_bytes(k),
                        a_fmt: AFormat::Bf16,
                        ldc_bytes: n * if out_bf16 { 2 } else { 4 },
                        n_tail: 16,
                        out_bf16,
                        opts: KernelOptions {
                            neon: NeonOptions {
                                w_int8: true,
                                w_q4: true,
                                q4_s16: form,
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                        k_dynamic: false,
                    };
                    let bytes = match dot {
                        None => super::gemm_int8::emit_with(&spec, zmm).unwrap(),
                        Some(d) => super::gemm_int8::emit_ymm(&spec, d).unwrap(),
                    };
                    let page = exec(&bytes);
                    let run: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8) =
                        unsafe { std::mem::transmute(page.as_ptr()) };
                    let mut c = vec![0u8; mr * n * if out_bf16 { 2 } else { 4 }];
                    let col = if out_bf16 { 32 } else { 64 };
                    for b in 0..n / 16 {
                        unsafe {
                            run(
                                a_q.as_ptr(),
                                w_form.as_ptr().add(b * block),
                                c.as_mut_ptr().add(b * col),
                            )
                        };
                    }
                    outs.push(c);
                }
                assert!(
                    outs[0] == outs[1] && outs[0] == outs[2],
                    "k {k} zmm {zmm} {dot:?} mr {mr} bf16 {out_bf16}: 16-bit scales differ"
                );
            }
        }
    }
}

/// `int8::q4_narrow`: the narrowed bytes hold the codes and each group's `signed_max` (−0 for
/// zeros) where each form puts them, and that value times −1/8 is the stored f32 scale bit for bit,
/// sub-normal quotients included; a scale off the grid (`--q4-grid7`'s `absmax / 7`, or a searched
/// one) refuses the matrix.
#[test]
fn q4_scale16_narrow() {
    let (n, k) = (32usize, 128usize);
    let mut seed = 3u64;
    let mut w: Vec<u16> = (0..n * k).map(|_| bf16(rng(&mut seed))).collect();
    for (i, v) in w[5 * k..5 * k + 32].iter_mut().enumerate() {
        *v = bf16(f32::from_bits(0x0101_0000) * if i == 3 { 1.0 } else { 0.25 });
    }
    for v in &mut w[9 * k + 32..9 * k + 64] {
        *v = 0;
    }
    let packed = int8::pack_q4(&w, n, k);
    for form in 1..=2u8 {
        let s = int8::q4_narrow(&packed, &w, n, k, form).unwrap();
        let groups = k / GROUP;
        for b in 0..n / 16 {
            for g in 0..groups {
                let src = (b * groups + g) * int8::Q4_GROUP_BYTES;
                let bb = b * groups * int8::Q4_S16_GROUP_BYTES;
                let (codes, scales) = if form == 1 {
                    (bb + g * 288, bb + g * 288 + 256)
                } else {
                    (bb + g * 256, bb + groups * 256 + g * 32)
                };
                assert_eq!(&s[codes..codes + 256], &packed[src..src + 256]);
                for lane in 0..16 {
                    let row = b * 16 + lane;
                    let v = u32::from_le_bytes(
                        packed[src + 256 + 4 * lane..src + 260 + 4 * lane]
                            .try_into()
                            .unwrap(),
                    );
                    let half = u16::from_le_bytes([s[scales + 2 * lane], s[scales + 2 * lane + 1]]);
                    assert_eq!(
                        half,
                        int8::q4_s16_scale(&w[row * k + g * GROUP..row * k + (g + 1) * GROUP])
                    );
                    assert_eq!((f(half) * -0.125).to_bits(), v, "row {row} group {g}");
                }
            }
        }
    }
    // The sub-normal quotient of row 5's first group: its f32 scale has a low half, the 16-bit form
    // still holds it.
    let at = 256 + 4 * 5;
    assert_ne!(
        u32::from_le_bytes(packed[at..at + 4].try_into().unwrap()) & 0xffff,
        0
    );
    // A scale off the grid.
    let mut off = packed.clone();
    off[256 + 4 * 7] ^= 1;
    assert!(int8::q4_narrow(&off, &w, n, k, 2).is_none());
}
