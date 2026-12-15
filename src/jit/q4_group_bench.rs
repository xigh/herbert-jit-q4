//! Shared fixture and scalar oracle for the emitted Q4 weight-group microbenchmarks.
use crate::core::error::Result;
use crate::jit::emit::{AFormat, KernelOptions, MicroKernelSpec, NeonOptions};
use crate::jit::int8::{a_row_bytes, GROUP};

pub(crate) fn run(
    tile_rows: &[usize],
    groups: &[usize],
    offset_binary: bool,
    emit: impl Fn(&MicroKernelSpec, usize) -> Result<Vec<u8>>,
) {
    run_or_check(tile_rows, groups, offset_binary, 4000, emit);
}

fn run_or_check(
    tile_rows: &[usize],
    groups: &[usize],
    offset_binary: bool,
    reps: usize,
    emit: impl Fn(&MicroKernelSpec, usize) -> Result<Vec<u8>>,
) {
    let (n, k, rows) = (16, 1024, 120);
    let stride = a_row_bytes(k);
    let mut activations = vec![0u8; rows * stride];
    for (r, row) in activations.chunks_exact_mut(stride).enumerate() {
        for (i, code) in row[..k].iter_mut().enumerate() {
            *code = (((i * 13 + r * 71) % 253) as i32 - 126) as u8;
        }
        if r == 0 {
            // The first g32 sum is zero but the two g16 sums are large and opposite.
            row[..16].fill(127);
            row[16..32].fill((-127i8) as u8);
        }
        for g in 0..k / GROUP {
            let at = k + g * if offset_binary { 8 } else { 4 };
            let scale = (1 + (g + r) % 7) as f32 / 256.0;
            row[at..at + 4].copy_from_slice(&scale.to_le_bytes());
            if offset_binary {
                let sum: i32 = row[g * GROUP..(g + 1) * GROUP]
                    .iter()
                    .map(|&code| i32::from(code as i8))
                    .sum();
                row[at + 4..at + 8].copy_from_slice(&sum.to_le_bytes());
            }
        }
    }

    for &weight_group in groups {
        let codes_bytes = n * weight_group / 2;
        let packed_group_bytes = codes_bytes + n * 2;
        let mut packed = vec![0u8; k / weight_group * packed_group_bytes];
        let weight_code = |j, i| ((j * 7 + i * 5 + i / 17) as i32 % 16) - 8;
        let weight_scale = |j, g| (1 + (j + g * 3) % 13) as f32 / 4096.0;
        for (g, block) in packed.chunks_exact_mut(packed_group_bytes).enumerate() {
            for j in 0..n {
                for i in 0..weight_group {
                    let signed = weight_code(j, g * weight_group + i);
                    let code = (signed + if offset_binary { 8 } else { 0 }) as u8 & 15;
                    let at = (i / 8) * 64 + j * 4 + i % 4;
                    block[at] |= code << (i / 4 % 2 * 4);
                }
                let at = codes_bytes + j * 2;
                let scale = (weight_scale(j, g).to_bits() >> 16) as u16;
                block[at..at + 2].copy_from_slice(&scale.to_le_bytes());
            }
        }

        let code_factor = if offset_binary { 1 } else { 16 };
        for &mr in tile_rows {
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
                        q4_packed_bf16_scale: true,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                k_dynamic: false,
            };
            let bytes = emit(&spec, weight_group).unwrap();
            let page =
                crate::jit::arch::map_exec(bytes.len(), |m| m.copy_from_slice(&bytes)).unwrap();
            #[cfg(target_arch = "aarch64")]
            type Tile = unsafe extern "C" fn(*const u8, *const u8, *mut f32);
            #[cfg(target_arch = "x86_64")]
            type Tile = unsafe extern "sysv64" fn(*const u8, *const u8, *mut f32);
            let invoke: Tile = unsafe { std::mem::transmute(page.as_ptr()) };
            let mut output = vec![0f32; rows * n];
            let mut run = || {
                for r in (0..rows).step_by(mr) {
                    unsafe {
                        invoke(
                            activations.as_ptr().add(r * stride),
                            packed.as_ptr(),
                            output.as_mut_ptr().add(r * n),
                        );
                    }
                }
            };
            run();
            let best = (0..if reps == 0 { 0 } else { 5 })
                .map(|_| {
                    let start = std::time::Instant::now();
                    for _ in 0..reps {
                        run();
                    }
                    start.elapsed()
                })
                .min();
            for r in 0..rows {
                let row = &activations[r * stride..(r + 1) * stride];
                for j in 0..n {
                    let mut expected = 0.0f32;
                    let dot_group = weight_group.min(GROUP);
                    for block in 0..k / dot_group {
                        let start = block * dot_group;
                        let dot: i32 = (start..start + dot_group)
                            .map(|i| i32::from(row[i] as i8) * code_factor * weight_code(j, i))
                            .sum();
                        let offset = k + (start / GROUP) * if offset_binary { 8 } else { 4 };
                        let scale = f32::from_le_bytes(row[offset..offset + 4].try_into().unwrap());
                        expected = (dot as f32)
                            .mul_add(weight_scale(j, start / weight_group) * scale, expected);
                    }
                    assert_eq!(
                        output[r * n + j].to_bits(),
                        expected.to_bits(),
                        "g{weight_group}, mr {mr}, row {r}, column {j}"
                    );
                }
            }
            if let Some(best) = best {
                println!(
                    "g{weight_group} mr={mr}: {:.2} GMAC/s, {} emitted bytes",
                    (rows * n * k * reps) as f64 / best.as_secs_f64() / 1e9,
                    bytes.len()
                );
            }
        }
    }
}

#[test]
fn native_grouped_q4_dispatch_matches_integer_oracle() {
    #[cfg(target_arch = "aarch64")]
    {
        if !crate::core::isa::feature("dotprod") {
            return;
        }
        run_or_check(&[1, 2], &[16, 64], false, 0, |spec, group| {
            let mut spec = spec.clone();
            spec.opts.neon.q4_packed_group = group as u8;
            crate::jit::arch::aarch64::gemm_q4::emit(&spec)
        });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !crate::jit::arch::x86::gemm_int8::available() {
            return;
        }
        run_or_check(&[1, 2], &[16, 64], true, 0, |spec, group| {
            let mut spec = spec.clone();
            spec.opts.neon.q4_packed_group = group as u8;
            crate::jit::arch::x86::gemm_int8::emit(&spec)
        });
    }
}
