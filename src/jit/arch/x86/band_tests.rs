//! `Knobs::gemm_band` with a grid wider than the call (the MTP's `mtp-fc-hidden` on a block of
//! fewer rows than its grid): the spare tasks of `bf16::tile_selector_band` and
//! `qwen4::up_mix_band` find no tile and write nothing past the call's rows (a canary after the
//! output), the rows of the call written as without bands.
use super::execution::{bf16, qwen4};
use crate::jit::execution::abi::{Bf16Call, Qwen4UpMixCall};
use crate::jit::ir::GemmShape;

fn exec(bytes: &[u8]) -> memmap2::Mmap {
    crate::jit::arch::map_exec(bytes.len(), |m| m.copy_from_slice(bytes)).unwrap()
}

const CANARY: u8 = 0xA5;

/// bf16 projection, f32 output: rows 1..=5 of a call, every task of a grid of 64 rows run, bands of
/// 1, 2 and 3 tiles.
#[test]
fn tile_selector_band_spare_tasks_write_nothing() {
    let shape = GemmShape { k: 64, n: 96 };
    let plan = crate::jit::arch::gemm_plan_bf16(shape, 64);
    let gemm = crate::jit::compile::compile(
        shape,
        plan.tile,
        plan.opts,
        false,
        crate::jit::emit::AFormat::Bf16,
    )
    .unwrap();
    let (mr, ce) = (gemm.tile().mr, gemm.c_elem_bytes());
    let n_tiles = gemm.lowering_parts().1.len();
    let max_rows = 64usize;
    // Activations of every row the grid could name (a spare task must not read past them either).
    let act = vec![0x3f80u16; (max_rows + 2 * mr) * shape.k];
    let weights = vec![
        0x3c00u16;
        shape.n.div_ceil(16) * crate::jit::emit::b_block_bytes(shape.k_pairs()) / 2
    ];
    for band in [mr, 2 * mr, 3 * mr] {
        let k = exec(&bf16::tile_selector_band(&gemm, band).unwrap().bytes);
        let run: unsafe extern "sysv64" fn(*const Bf16Call, usize) =
            unsafe { std::mem::transmute(k.as_ptr()) };
        let mut want: Option<Vec<u8>> = None;
        for rows in 1..=5usize {
            let row_bytes = shape.n * ce;
            let mut out = vec![CANARY; (max_rows + 2 * mr) * row_bytes];
            let call = Bf16Call {
                activations: act.as_ptr().cast(),
                weights: weights.as_ptr(),
                output: out.as_mut_ptr(),
                rows,
                row_count: std::ptr::null(),
            };
            let tasks = max_rows.div_ceil(mr) * n_tiles;
            for t in 0..tasks {
                unsafe { run(&call, t) };
            }
            assert!(
                out[rows * row_bytes..].iter().all(|&b| b == CANARY),
                "band {band} rows {rows}: written past the call's rows"
            );
            assert!(
                out[..rows * row_bytes].iter().any(|&b| b != CANARY),
                "band {band} rows {rows}: rows not written"
            );
            // Every row of the call holds the same values (equal activations): the same as row 0 of
            // the first call.
            let first = want
                .get_or_insert_with(|| out[..row_bytes].to_vec())
                .clone();
            for r in 0..rows {
                assert_eq!(
                    &out[r * row_bytes..(r + 1) * row_bytes],
                    &first[..],
                    "band {band} rows {rows} row {r}"
                );
            }
        }
    }
}

/// Qwen4's `up` with the mix (int8/Q4 weights): rows 1..=5 of a call, every task of a grid of 64
/// rows run, bands of 1 and 2 tiles: nothing written in `xn` past the call's rows.
#[test]
fn up_mix_band_spare_tasks_write_nothing() {
    if !crate::core::isa::feature("avx2") || !crate::core::isa::feature("fma") {
        eprintln!("skipped: no AVX2/FMA");
        return;
    }
    let (hc, h, lr) = (4usize, 64usize, 64usize);
    let shape = GemmShape { k: lr, n: hc * h };
    // As `X86::gemm_plan` under `--q4`: tiles of `gemm_int8::max_rows()` rows and 16 columns, Q4
    // weights, f32 scales.
    let mut plan = crate::jit::arch::gemm_plan(shape, 64);
    plan.opts.neon.w_int8 = true;
    plan.opts.neon.w_q4 = true;
    plan.opts.neon.q4_s16 = 0;
    plan.tile = crate::jit::ir::TileShape {
        mr: super::gemm_int8::max_rows(),
        nr: 16,
    };
    let gemm = match crate::jit::compile::compile(
        shape,
        plan.tile,
        plan.opts,
        false,
        crate::jit::emit::AFormat::Bf16,
    ) {
        Ok(g) => g,
        Err(e) => {
            eprintln!(
                "skipped: no int8 kernel for {shape:?} ({e}, tile {:?})",
                plan.tile
            );
            return;
        }
    };
    let mr = gemm.tile().mr;
    let max_rows = 64usize;
    let a_row = crate::jit::int8::a_row_bytes(lr);
    let act = vec![0u8; (max_rows + 2 * mr) * a_row];
    let weights =
        vec![0u8; shape.n.div_ceil(16) * crate::jit::int8::block_bytes_s16(lr, true, 0) + 4096];
    let hn = vec![0x3f80u16; (max_rows + 2 * mr) * hc * h];
    let tables = crate::jit::execution::math_data::TABLES;
    let ldc = shape.n * 4;
    let mut scratch = vec![0u8; mr * ldc + 4096];
    for band in [mr, 2 * mr] {
        let Ok(kernel) = qwen4::up_mix_band(&gemm, hc, h, band) else {
            eprintln!("skipped: no fused up and mix for {shape:?}");
            return;
        };
        let k = exec(&kernel.bytes);
        let run: unsafe extern "sysv64" fn(*const Qwen4UpMixCall, usize, *mut u8) =
            unsafe { std::mem::transmute(k.as_ptr()) };
        for rows in 1..=5usize {
            let mut xn = vec![0xA5A5u16; (max_rows + 2 * mr) * h];
            let call = Qwen4UpMixCall {
                activations: act.as_ptr(),
                weights: weights.as_ptr(),
                rows: &rows,
                hn: hn.as_ptr(),
                xn: xn.as_mut_ptr(),
                tables: &tables as *const _ as *const u8,
                inv: 1.0 / hc as f32,
            };
            let tasks = max_rows.div_ceil(mr) * (h / 16);
            for t in 0..tasks {
                unsafe { run(&call, t, scratch.as_mut_ptr()) };
            }
            assert!(
                xn[rows * h..].iter().all(|&v| v == 0xA5A5),
                "band {band} rows {rows}: written past the call's rows"
            );
            assert!(
                xn[..rows * h].iter().all(|&v| v != 0xA5A5),
                "band {band} rows {rows}: rows not written"
            );
        }
    }
}
