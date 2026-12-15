//! The GEMM micro-kernel for **4-bit weights and int8 activations**, NEON with FEAT_DotProd
//! (`sdot`).
//!
//! As `gemm_int8.rs` with the weight layout of the Q4 form of `jit/int8.rs`: per group of 32 values
//! of `k` and per block of sixteen rows, four steps of eight `k`. A step is four quads of sixteen
//! bytes; in a byte the low nibble is the code of `k = 8t+j`, the high nibble that of `k = 8t+4+j`.
//! `shl 4` of a quad leaves `16·low` as signed bytes, `and 0xf0` leaves `16·high`: two `sdot` by
//! element per quad against the four bytes of `A` of those `k` (the stored scale already holds the
//! `1/16`). Everything else is the int8 kernel.
//!
//! ## Registers
//!
//! int32 accumulators `v0..v3`, `v4..v7`; f32 accumulators `v8..v11`, `v12..v15`; `A` of the group
//! `v16`/`v17`, `v18`/`v19`; `W` `v20..v23`; the shifted and masked copies `v24..v27`; the `0xf0`
//! mask `v28`.
//!
//! ## Up to four rows ([`ROWS4`], the default)
//!
//! The tile of `mr ≤ 4` rows and sixteen columns in two passes of eight columns over the whole of
//! `K` (the rows of `A` read twice, from the caches): the unpacked weights of a step serve four
//! rows instead of two. Per pass, int32 accumulators `v0..v7` (row `i`: `v2i`, `v2i+1`), f32
//! accumulators `v8..v15`, `A` of the group `v16..v23`, the two quads of `W` `v24`/`v25`, their
//! shifted or masked copies `v26`/`v27`, the mask `v28`. The same integer sums and the same f32
//! operations as the kernel of two rows, in the same order: the same bits. `HERBERT_Q4_ROWS=2`
//! keeps the kernel of two rows (the control).

use crate::core::error::{HerbertError, Result};
use crate::jit::arch::aarch64::gemm_f16::{row, store_tile};
use crate::jit::arch::aarch64::util::{Frame, add_imm, backend_err};
use crate::jit::emit::MicroKernelSpec;
use crate::jit::int8::GROUP;
use crate::jit::ir::Decline;
use a64::*;

pub use super::gemm_int8::{MAX_ROWS, check};

/// Rows of a tile of the four-row kernel.
pub const ROWS4: usize = 4;

/// Rows of a Q4 tile: four, or two under `HERBERT_Q4_ROWS=2`.
pub fn max_rows() -> usize {
    match std::env::var("HERBERT_Q4_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(2) => MAX_ROWS,
        _ => ROWS4,
    }
}

/// Generates the kernel of `spec`.
pub fn emit(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    check(spec).map_err(|d: Decline| HerbertError::Backend(format!("backend_jit q4: {d}")))?;
    if spec.opts.neon.q4_table {
        return emit_table(spec);
    }
    if spec.opts.neon.q4_super8 {
        return emit_super8(spec);
    }
    if spec.opts.neon.q4_affine {
        return emit_affine(spec);
    }
    let group = usize::from(spec.opts.neon.q4_packed_group);
    if group != GROUP {
        return emit2_grouped(spec, group, WeightLayout::Uniform);
    }
    if max_rows() == ROWS4 {
        return emit4(spec);
    }
    emit2(spec)
}

/// The kernel of two rows (module documentation).
pub(crate) fn emit2(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    emit2_grouped(spec, GROUP, WeightLayout::Uniform)
}

/// Compare g16 weight groups on the same g32 activation buffer as the g32 kernel.
#[cfg(test)]
pub(crate) fn emit2_g16(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    check(spec).map_err(|d: Decline| HerbertError::Backend(format!("backend_jit q4 g16: {d}")))?;
    assert!(spec.mr <= MAX_ROWS);
    emit2_grouped(spec, 16, WeightLayout::Uniform)
}

/// Compare g64 weight groups using two independent g32 activation products.
#[cfg(test)]
pub(crate) fn emit2_g64(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    check(spec).map_err(|d: Decline| HerbertError::Backend(format!("backend_jit q4 g64: {d}")))?;
    assert!(spec.mr <= MAX_ROWS && (2 * spec.k_pairs).is_multiple_of(64));
    emit2_grouped(spec, 64, WeightLayout::Uniform)
}

/// D2 affine with local activation sums and the existing activation buffer.
pub(crate) fn emit_affine(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    check(spec)
        .map_err(|d: Decline| HerbertError::Backend(format!("backend_jit q4 affine: {d}")))?;
    if spec.mr > MAX_ROWS || spec.opts.neon.q4_packed_group as usize != GROUP {
        return Err(HerbertError::Backend(
            "D2 requires a g32 tile of at most two rows".into(),
        ));
    }
    emit2_grouped(spec, GROUP, WeightLayout::Affine)
}

/// D3 super8 with local activation sums and an affine tail.
pub(crate) fn emit_super8(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    check(spec)
        .map_err(|d: Decline| HerbertError::Backend(format!("backend_jit q4 super8: {d}")))?;
    if spec.mr > MAX_ROWS || spec.opts.neon.q4_packed_group as usize != GROUP {
        return Err(HerbertError::Backend(
            "D3 requires a g32 tile of at most two rows".into(),
        ));
    }
    emit2_grouped(spec, GROUP, WeightLayout::Super8)
}

/// D4 applies the fixed table before the signed byte dot product.
pub(crate) fn emit_table(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    check(spec)
        .map_err(|d: Decline| HerbertError::Backend(format!("backend_jit q4 table: {d}")))?;
    if spec.mr > MAX_ROWS || spec.opts.neon.q4_packed_group as usize != GROUP {
        return Err(HerbertError::Backend(
            "D4 requires a g32 tile of at most two rows".into(),
        ));
    }
    emit2_grouped(spec, GROUP, WeightLayout::Table)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WeightLayout {
    Uniform,
    Affine,
    Super8,
    Table,
}

fn emit2_grouped(
    spec: &MicroKernelSpec,
    weight_group: usize,
    layout: WeightLayout,
) -> Result<Vec<u8>> {
    let mr = spec.mr;
    let k = 2 * spec.k_pairs;
    let dot_group = weight_group.min(GROUP);
    let loop_group = weight_group.max(GROUP);
    let groups = k / loop_group;
    let parts = loop_group / dot_group;
    let compact_scale = spec.opts.neon.q4_packed_bf16_scale;
    let acc = |i: usize, c: usize| (4 * i + c) as u8;
    let facc = |i: usize, c: usize| (8 + 4 * i + c) as u8;
    let areg = |i: usize, h: usize| (16 + 2 * i + h) as u8;
    let mut a = Asm::new();
    let frame = Frame::enter(&mut a, false, &[], true, 0);
    for i in 1..mr {
        add_imm(&mut a, row(i), row(i - 1), spec.lda_bytes as i64, X16);
    }
    for i in 0..mr {
        add_imm(&mut a, x((6 + i) as u8), row(i), k as i64, X16);
    }
    for i in 0..mr {
        for c in 0..4 {
            a.movi(v(facc(i, c)).d2(), 0);
        }
    }
    let top = a.label();
    a.mov_imm(X15, groups as u64);
    if layout == WeightLayout::Super8 {
        a.mov_imm(X12, 0); // groups left in the current super-block
        a.mov_imm(X14, (groups / 8 * 8) as u64); // groups encoded as super8
    }
    if layout == WeightLayout::Table {
        let table = crate::jit::q4_layout::TABLE_LEVELS.map(|value| value as u8);
        a.mov_imm(X12, u64::from_le_bytes(table[..8].try_into().unwrap()));
        a.mov_imm(X13, u64::from_le_bytes(table[8..].try_into().unwrap()));
    }
    a.bind(top);
    for part in 0..parts {
        // The epilogue of a group uses v28.. for the second row: the mask is set again every group.
        if layout == WeightLayout::Table {
            a.movi(v(28).b16(), 15);
            a.ins_gp(v(29).d(0), X12);
            a.ins_gp(v(29).d(1), X13);
        } else {
            a.movi(v(28).b16(), 0xf0);
        }
        for i in 0..mr {
            if dot_group == GROUP {
                a.ldp(q(areg(i, 0)), q(areg(i, 1)), post(row(i), 32));
            } else {
                a.ldr(q(areg(i, 0)), post(row(i), 16));
            }
            for c in 0..4 {
                a.movi(v(acc(i, c)).d2(), 0);
            }
        }
        for t in 0..dot_group / 8 {
            a.ldp(q(20), q(21), post(X1, 32));
            a.ldp(q(22), q(23), post(X1, 32));
            // Low nibbles: the step `2t` of `A`; high nibbles: the step `2t+1`.
            for (half, step) in [(0usize, 2 * t), (1, 2 * t + 1)] {
                for c in 0..4u8 {
                    if layout == WeightLayout::Table {
                        if half == 0 {
                            a.and_v(v(24 + c).b16(), v(20 + c).b16(), v(28).b16());
                        } else {
                            a.ushr(v(24 + c).b16(), v(20 + c).b16(), 4);
                        }
                        a.tbl(v(24 + c).b16(), v(29).b16(), 1, v(24 + c).b16());
                    } else if half == 0 {
                        a.shl(v(24 + c).b16(), v(20 + c).b16(), 4);
                    } else {
                        a.and_v(v(24 + c).b16(), v(20 + c).b16(), v(28).b16());
                    }
                }
                for i in 0..mr {
                    for c in 0..4u8 {
                        a.sdot(
                            v(acc(i, c as usize)).s4(),
                            v(24 + c).b16(),
                            v(areg(i, step / 4)).s((step % 4) as u8),
                        );
                    }
                }
            }
        }
        if matches!(layout, WeightLayout::Affine | WeightLayout::Super8) {
            if layout == WeightLayout::Super8 {
                let affine_tail = a.label();
                let shared_bases = a.label();
                let parameters_ready = a.label();
                a.cbz(X14, affine_tail);
                a.cbnz(X12, shared_bases);
                // X1 is just after the first quartets. The two FP16 bases are
                // stored after all eight groups of quartets and byte fields.
                add_imm(&mut a, X13, X1, 2048, X16);
                a.mov_imm(X12, 8);
                a.bind(shared_bases);
                load_affine_parameters(&mut a, X13, false);
                a.ldp(q(28), q(29), post(X1, 32));
                multiply_fields(&mut a, 28, 20, false);
                multiply_fields(&mut a, 29, 24, true);
                a.sub(X14, X14, 1);
                a.subs(X12, X12, 1);
                a.bne(parameters_ready);
                add_imm(&mut a, X1, X1, 64, X16);
                a.b(parameters_ready);
                a.bind(affine_tail);
                load_affine_parameters(&mut a, X1, true);
                a.bind(parameters_ready);
            } else {
                load_affine_parameters(&mut a, X1, true);
            }
            // Recover unsigned dot products exactly in i32 before conversion.
            a.movi(v(28).b16(), 1);
            for i in 0..mr {
                a.movi(v(29).d2(), 0);
                for half in 0..2 {
                    a.sdot(v(29).s4(), v(areg(i, half)).b16(), v(28).b16());
                }
                a.addv(s(29), v(29).s4());
                a.dup(v(29).s4(), v(29).s(0));
                a.shl(v(30).s4(), v(29).s4(), 3);
                a.ldr(s(areg(i, 0)), post(x((6 + i) as u8), 4));
                let sa = v(areg(i, 0)).s(0);
                a.scvtf(v(29).s4(), v(29).s4());
                a.fmul(v(29).s4(), v(29).s4(), sa);
                for c in 0..4 {
                    let sum = v(acc(i, c)).s4();
                    let accum = v(facc(i, c)).s4();
                    a.sshr(sum, sum, 4);
                    a.add_v(sum, sum, v(30).s4());
                    a.scvtf(sum, sum);
                    a.fmul(v(31).s4(), v(20 + c as u8).s4(), sa);
                    a.fmla(accum, sum, v(31).s4());
                    a.fmla(accum, v(24 + c as u8).s4(), v(29).s4());
                }
            }
            continue;
        }
        let shared_then = weight_group > GROUP && part == 0;
        if layout == WeightLayout::Table {
            a.ldp(q(24), q(25), post(X1, 32));
            for (source, low) in [(24, 20), (25, 22)] {
                a.fcvtl(v(low).s4(), v(source).h4());
                a.fcvtl(v(low + 1).s4(), v(source).h8());
            }
        } else if compact_scale {
            if shared_then {
                a.ldp(q(24), q(25), mem(X1, 256));
            } else {
                a.ldp(q(24), q(25), post(X1, 32));
            }
            for (source, low) in [(24, 20), (25, 22)] {
                crate::jit::arch::aarch64::elem::widen(&mut a, low, source, false);
                crate::jit::arch::aarch64::elem::widen(&mut a, low + 1, source, true);
            }
        } else if shared_then {
            a.ldp(q(20), q(21), mem(X1, 256));
            a.ldp(q(22), q(23), mem(X1, 288));
        } else {
            a.ldp(q(20), q(21), post(X1, 32));
            a.ldp(q(22), q(23), post(X1, 32));
        }
        for i in 0..mr {
            let sa = areg(i, 0);
            let scale = x((6 + i) as u8);
            if dot_group == GROUP || part + 1 == parts {
                a.ldr(s(sa), post(scale, 4));
            } else {
                a.ldr(s(sa), mem(scale, 0));
            }
            let t = 24 + 4 * i as u8;
            for c in 0..4u8 {
                a.fmul(v(t + c).s4(), v(20 + c).s4(), v(sa).s(0));
            }
            for c in 0..4 {
                a.scvtf(v(acc(i, c)).s4(), v(acc(i, c)).s4());
            }
            for c in 0..4u8 {
                a.fmla(
                    v(facc(i, c as usize)).s4(),
                    v(acc(i, c as usize)).s4(),
                    v(t + c).s4(),
                );
            }
        }
    }
    a.subs(X15, X15, 1);
    a.bne(top);
    store_tile(
        &mut a,
        spec,
        &|i| [facc(i, 0), facc(i, 1), facc(i, 2), facc(i, 3)],
        20,
    );
    frame.leave(&mut a);
    a.ret();
    a.finish()
        .map(|c| c.bytes)
        .map_err(backend_err(format_args!("gemm q4 {}x16 (k={k})", mr)))
}

fn load_affine_parameters(a: &mut Asm, base: R, advance: bool) {
    for (offset, register) in [(0, 20), (32, 24)] {
        if advance {
            a.ldp(q(28), q(29), post(base, 32));
        } else {
            a.ldp(q(28), q(29), mem(base, offset));
        }
        a.fcvtl(v(register).s4(), v(28).h4());
        a.fcvtl(v(register + 1).s4(), v(28).h8());
        a.fcvtl(v(register + 2).s4(), v(29).h4());
        a.fcvtl(v(register + 3).s4(), v(29).h8());
    }
}

fn multiply_fields(a: &mut Asm, bytes: u8, target: u8, negate: bool) {
    a.ushll(v(30).h8(), v(bytes).b8(), 0);
    a.ushll(v(31).h8(), v(bytes).b16(), 0);
    for (i, source) in [v(30).h4(), v(30).h8(), v(31).h4(), v(31).h8()]
        .into_iter()
        .enumerate()
    {
        let scale = v(target + i as u8).s4();
        a.ushll(v(28).s4(), source, 0);
        a.ucvtf(v(28).s4(), v(28).s4());
        a.fmul(scale, scale, v(28).s4());
        if negate {
            a.fneg(scale, scale);
        }
    }
}

/// The kernel of up to four rows, in two passes of eight columns (module documentation).
pub(crate) fn emit4(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    let mr = spec.mr;
    if mr == 0 || mr > ROWS4 {
        return Err(HerbertError::Backend(format!("backend_jit q4: {mr} rows")));
    }
    let k = 2 * spec.k_pairs;
    let groups = k / GROUP;
    let acc = |i: usize, c: usize| (2 * i + c) as u8;
    let facc = |i: usize, c: usize| (8 + 2 * i + c) as u8;
    let areg = |i: usize, h: usize| (16 + 2 * i + h) as u8;
    let (w0, c0, mask) = (24u8, 26u8, 28u8);
    let masked = spec.n_tail < crate::jit::ir::ROWS_INTERLEAVED;
    let elem = if spec.out_bf16 { 2 } else { 4 };
    let mut a = Asm::new();
    let frame = Frame::enter(&mut a, false, &[], true, 0);
    for i in 1..mr {
        add_imm(&mut a, row(i), row(i - 1), spec.lda_bytes as i64, X16);
    }
    for i in 0..mr {
        a.mov(x((10 + i) as u8), row(i));
    }
    a.mov(X14, X1);
    for h in 0..2usize {
        if h == 1 {
            for i in 0..mr {
                a.mov(row(i), x((10 + i) as u8));
            }
            a.mov(X1, X14);
        }
        for i in 0..mr {
            add_imm(&mut a, x((6 + i) as u8), row(i), k as i64, X16);
            for c in 0..2 {
                a.movi(v(facc(i, c)).d2(), 0);
            }
        }
        let top = a.label();
        a.mov_imm(X15, groups as u64);
        a.bind(top);
        a.movi(v(mask).b16(), 0xf0);
        for i in 0..mr {
            a.ldp(q(areg(i, 0)), q(areg(i, 1)), post(row(i), 32));
            for c in 0..2 {
                a.movi(v(acc(i, c)).d2(), 0);
            }
        }
        for t in 0..4usize {
            a.ldp(q(w0), q(w0 + 1), mem(X1, (t * 64 + 32 * h) as i64));
            for (half, step) in [(0usize, 2 * t), (1, 2 * t + 1)] {
                for c in 0..2u8 {
                    if half == 0 {
                        a.shl(v(c0 + c).b16(), v(w0 + c).b16(), 4);
                    } else {
                        a.and_v(v(c0 + c).b16(), v(w0 + c).b16(), v(mask).b16());
                    }
                }
                for i in 0..mr {
                    for c in 0..2u8 {
                        a.sdot(
                            v(acc(i, c as usize)).s4(),
                            v(c0 + c).b16(),
                            v(areg(i, step / 4)).s((step % 4) as u8),
                        );
                    }
                }
            }
        }
        // The eight f32 scales of these columns, then per row: · scale of `A`, int32 to f32,
        // accumulate.
        let compact_scale = spec.opts.neon.q4_packed_bf16_scale;
        if compact_scale {
            a.ldr(q(w0), mem(X1, (256 + 16 * h) as i64));
            crate::jit::arch::aarch64::elem::widen(&mut a, w0 + 1, w0, true);
            crate::jit::arch::aarch64::elem::widen(&mut a, w0, w0, false);
        } else {
            a.ldp(q(w0), q(w0 + 1), mem(X1, (256 + 32 * h) as i64));
        }
        add_imm(
            &mut a,
            X1,
            X1,
            crate::jit::int8::q4_group_bytes(compact_scale) as i64,
            X16,
        );
        for i in 0..mr {
            let sa = areg(i, 0);
            a.ldr(s(sa), post(x((6 + i) as u8), 4));
            for c in 0..2u8 {
                a.fmul(v(c0 + c).s4(), v(w0 + c).s4(), v(sa).s(0));
            }
            for c in 0..2 {
                a.scvtf(v(acc(i, c)).s4(), v(acc(i, c)).s4());
            }
            for c in 0..2u8 {
                a.fmla(
                    v(facc(i, c as usize)).s4(),
                    v(acc(i, c as usize)).s4(),
                    v(c0 + c).s4(),
                );
            }
        }
        a.subs(X15, X15, 1);
        a.bne(top);
        // The eight columns of this pass.
        let n = if masked {
            spec.n_tail.saturating_sub(8 * h).min(8)
        } else {
            8
        };
        if n == 0 {
            continue;
        }
        for i in 0..mr {
            if i == 0 {
                a.mov(X16, X2);
            } else {
                add_imm(&mut a, X16, X2, (i * spec.ldc_bytes) as i64, X17);
            }
            let quads = [facc(i, 0), facc(i, 1)];
            let offset = (8 * h * elem) as i64;
            if spec.out_bf16 {
                if n == 8 {
                    crate::jit::arch::aarch64::elem::narrow(&mut a, c0, quads[0], quads[1]);
                    a.str(q(c0), mem(X16, offset));
                } else {
                    crate::jit::arch::aarch64::gemm::store_partial_bf16(
                        &mut a, &quads, c0, X16, offset, n,
                    );
                }
            } else if n == 8 {
                a.stp(q(quads[0]), q(quads[1]), mem(X16, offset));
            } else {
                crate::jit::arch::aarch64::gemm::store_partial_f32(&mut a, &quads, X16, offset, n);
            }
        }
    }
    frame.leave(&mut a);
    a.ret();
    a.finish()
        .map(|c| c.bytes)
        .map_err(backend_err(format_args!(
            "gemm q4 {}x16 (k={k}, four rows)",
            mr
        )))
}
