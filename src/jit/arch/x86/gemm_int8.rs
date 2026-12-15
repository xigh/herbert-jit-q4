//! The GEMM micro-kernel for **int8 or 4-bit weights and int8 activations**, x86-64 with AVX-VNNI
//! (`vpdpbusd` on `ymm`, VEX-encoded: no AVX-512 in it), or AVX2 alone (`vpdpbusd` emulated,
//! below), or AVX-512 VNNI (`zmm`, below). The layouts are those of `jit/int8.rs`.
//!
//! `vpdpbusd acc, u, s` multiplies groups of four unsigned bytes of `u` with four signed bytes of
//! `s` and adds them into 32-bit lanes. The weights are the unsigned operand, offset to unsigned at
//! packing (int8: `q + 128`, except for the AVX2 step without VNNI below; Q4: `q + 8`, two codes
//! per byte), the activations the signed one,
//! broadcast four bytes at a time. What the offset adds, `offset · Σ x` over the group, is removed
//! with the int32 sum of the codes of the group that the quantizing node stored after the f32 scale
//! (`offset = 128` or `8`: a shift by 7 or 3).
//!
//! Per group of 32 values of `k` and per row of the tile (sixteen columns = two `ymm` of int32
//! lanes): eight steps of four `k` (Q4: four steps of eight, the low nibbles then the high ones,
//! `vpand 0x0f` and `vpsrlw 4` + `vpand`), then `acc − offset·Σx`, `vcvtdq2ps`, `· scale_w ·
//! scale_a` and `vfmadd231ps` into the f32 accumulators.
//!
//! ## Registers
//!
//! f32 accumulators `ymm0..ymm3`, int32 accumulators `ymm4..ymm7`; `W` `ymm8`/`ymm9`; the broadcast
//! of `A` `ymm10`; Q4: the nibble mask `ymm11`, the high nibbles `ymm12`/`ymm13`. In the epilogue
//! of a group: the scales of `W` in `ymm8`/`ymm9`, temporaries `ymm10`, `ymm12`, `ymm13`.
//! GPRs: `rdi` row 0 of `A`, `r8` row 1, `r10`/`r11` their metadata, `rsi` the block of `W`, `rdx`
//! `C`, `rcx` the groups.
//!
//! ## AVX2 without VNNI (Zen 2, Zen 3, Intel Haswell to Comet Lake): the same kernel, `vpdpbusd` emulated
//!
//! The same rows, columns, registers and epilogue, each `vpdpbusd acc, u, a` replaced by AVX2
//! (selected when the machine has no AVX-VNNI: [`YmmDot`]). `vpmaddubsw p, u, a` multiplies the
//! unsigned bytes of `u` by the signed bytes of `a` and adds adjacent pairs into 16-bit lanes,
//! **saturating** to `i16`; `vpmaddwd p, p, ones` adds the two halves of a column into its 32-bit
//! lane.
//!
//! * **Q4** ([`YmmDot::Avx2Words`], the default): the codes are `≤ 15` and the activations `|a| ≤
//!   127` (`execution/int8.rs`), so a pair is at most `2·15·127 = 3 810` and the eight steps of a
//!   group at most `16·15·127 = 30 480 < 32 767`: each step is `vpmaddubsw` + `vpaddw` into
//!   **16-bit** accumulators, and one `vpmaddwd(ones)` per group and accumulator widens them before
//!   the epilogue. Nothing saturates, nothing wraps: a group's int32 sums are `vpdpbusd`'s, the
//!   epilogue the same instructions, the output the same bits (test `q4_ymm_avx2_bits`).
//!   `HERBERT_Q4_AVX2_I32=1` takes the three-instruction step below instead (the control: the same
//!   bits).
//! * **int8** ([`YmmDot::Avx2Sign`], the default): the offset code `u = q + 128` cannot go to
//!   `vpmaddubsw` as is: with `u` near 128 (a weight near zero) and two adjacent activations near
//!   127 the pair is already `2·128·127 = 32 512`, and any `u > 129` against two activations of 127
//!   exceeds 32 767 and saturates. So the step works on the signed code instead, which the packer
//!   stores as is on such a machine (`q`, not `q + 128`: [`int8_signed_codes`],
//!   `jit/int8.rs::int8_offset`): `|q|` (`vpabsb`) once per load, then per row `vpsignb p, a, q`
//!   (the activation times the sign of `q`, zero where `q` is zero) and `vpmaddubsw p, |q|, p`: a
//!   pair is `|q0|·a0' + |q1|·a1'` with `|q| ≤ 128` (the packer clamps to ±127, its padding rows
//!   are `0`; `−128` would still give `|q| = 128` as an unsigned byte) and `|a| ≤ 127` (the
//!   quantizer, `execution/int8.rs`), at most `2·128·127 = 32 512 < 32 767`: nothing saturates.
//!   `vpmaddwd(ones)` + `vpaddd` as before. The sums are `Σ q·a` directly, so the epilogue skips
//!   the `offset · Σ a` correction; the int32 sums are those of `vpdpbusd` minus the offset term,
//!   the f32 epilogue the same instructions, the output the same bits (test `int8_ymm_bits`). The
//!   same step on offset codes, with `q = u ^ 0x80` (`vpxor`) per load, is the test form
//!   `Avx2SignXor`: the same bits from the other packing (test `int8_signed_pack_same_bits`).
//! * int8, `HERBERT_INT8_AVX2_SAT=1` ([`YmmDot::Avx2`]): the former step, `vpmaddubsw` on `u = q +
//!   128` + `vpmaddwd(ones)` + `vpaddd`: the pair saturates (above), as in the SSE4.2 kernel. Kept
//!   as the control of the measurement, not the bits of `vpdpbusd`.
//!
//! Registers: those of the VNNI kernel, plus `ones` (sixteen-bit 1) in `ymm14` and the product in
//! `ymm15`; `Avx2Sign`: `|q|` in `ymm12`/`ymm13` (the Q4 registers, free in int8), and for
//! `Avx2SignXor` the `0x80` bytes in `ymm11`.
//!
//! ## AVX-512 (`avx512vnni` and `avx512bw`): up to [`ZMM_ROWS`] rows
//!
//! The same computation on `zmm`: the sixteen columns of a step are one 64-byte load (lane `c` =
//! column `c`), the weights of a group unpacked once (eight `zmm`) for every row of the tile, `A`
//! broadcast from memory by `vpdpbusd`'s `{1to16}`. Per group and row: eight `vpdpbusd`, then the
//! offset removed, `vcvtdq2ps`, `scale_w · scale_a` (`vmulps` with the broadcast scale) and
//! `vfmadd231ps`: the integer sums and the f32 operations of the `ymm` kernel in the same order,
//! the same bits. Registers: f32 accumulators `zmm0..zmm9`, int32 accumulators `zmm10..zmm19`, the
//! weights `zmm20..zmm27`, the nibble mask `zmm28`, the activation offset `zmm29`, the weight
//! scales `zmm30`, the combined scale `zmm31` (the bf16 epilogue reuses `zmm29..zmm31`). GPRs:
//! `rdi` row 0 of `A` (row `i` at `i · lda`), `r10` its metadata, `rsi` `W`, `rdx` `C`, `rcx` the
//! groups.

use crate::core::error::{HerbertError, Result};
use crate::jit::emit::MicroKernelSpec;
use crate::jit::int8::{a_row_bytes, GROUP};
use crate::jit::ir::{Decline, ROWS_INTERLEAVED};
use iced_x86::code_asm::*;
use iced_x86::IcedError;

/// Rows of a tile of the `ymm` kernel.
pub const MAX_ROWS: usize = 2;
/// Super8 keeps the two expanded bases in registers across the eight groups.
pub(crate) const ZMM_SUPER8_ROWS: usize = 8;

/// Rows of a tile of the `zmm` kernel at most (`2·rows + 12` registers).
pub const ZMM_ROWS: usize = 10;

/// Rows of a tile of the `zmm` kernel: 8 (`HERBERT_Q4_ROWS=N`, 1 to [`ZMM_ROWS`]: measurement).
pub fn zmm_rows() -> usize {
    std::env::var("HERBERT_Q4_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|r| (1..=ZMM_ROWS).contains(r))
        .unwrap_or(8)
}

/// Does this machine run the `zmm` kernel (`HERBERT_Q4_YMM=1`: the `ymm` one, the control)?
pub fn zmm() -> bool {
    let f = crate::core::isa::feature;
    f("avx512f") && f("avx512bw") && f("avx512vnni") && std::env::var_os("HERBERT_Q4_YMM").is_none()
}

/// How the `ymm` kernel forms its four-byte dot products (module documentation).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum YmmDot {
    /// `vpdpbusd` (AVX-VNNI).
    Vnni,
    /// AVX2: `vpmaddubsw`, `vpmaddwd(ones)`, `vpaddd` per step (int8: saturates; Q4: exact).
    Avx2,
    /// AVX2, int8 only, on weights packed as signed codes `q` ([`int8_signed_codes`]): `|q|` per
    /// load, `vpsignb`, `vpmaddubsw(|q|)`, `vpmaddwd(ones)`, `vpaddd` per step, no offset in the
    /// epilogue (exact).
    Avx2Sign,
    /// Tests only: the step of `Avx2Sign` on the offset codes `u = q + 128`, `q = u ^ 0x80`
    /// (`vpxor`) per load, the first form of the fix: the same bits as `Avx2Sign` on the signed
    /// packing of the same weights.
    #[cfg(test)]
    Avx2SignXor,
    /// AVX2, Q4 only: `vpmaddubsw`, `vpaddw` per step into 16-bit lanes, one `vpmaddwd(ones)` per
    /// group (exact).
    Avx2Words,
}

/// The `ymm` kernel's dot product on this machine: `vpdpbusd` with AVX-VNNI, else AVX2
/// (`HERBERT_Q4_AVX2_I32=1`: Q4 with the three-instruction step, the control;
/// `HERBERT_INT8_AVX2_SAT=1`: int8 with the former saturating step, the control).
pub fn ymm_dot(q4: bool) -> YmmDot {
    if crate::core::isa::feature("avxvnni") {
        YmmDot::Vnni
    } else if q4 {
        if std::env::var_os("HERBERT_Q4_AVX2_I32").is_none() {
            YmmDot::Avx2Words
        } else {
            YmmDot::Avx2
        }
    } else if std::env::var_os("HERBERT_INT8_AVX2_SAT").is_none() {
        YmmDot::Avx2Sign
    } else {
        YmmDot::Avx2
    }
}

/// Does the int8 kernel this module emits on this machine read the weights as signed codes `q`
/// (`Avx2Sign`: AVX2 without AVX-VNNI, not the `zmm` kernel, not `HERBERT_INT8_AVX2_SAT=1`) rather
/// than offset ones `q + 128`? The packer (`jit/int8.rs::int8_offset`) asks the same question, so
/// the two agree; `--int8-sse42` (another module, offset codes) is decided there.
pub fn int8_signed_codes() -> bool {
    !zmm() && reads_signed(ymm_dot(false))
}

/// Does `dot` read weights packed as signed codes?
pub(crate) fn reads_signed(dot: YmmDot) -> bool {
    dot == YmmDot::Avx2Sign
}

/// Can this machine run this module's kernels: AVX-512 VNNI, AVX-VNNI, or AVX2 + FMA (the engine's
/// floor)?
pub fn available() -> bool {
    let f = crate::core::isa::feature;
    zmm() || f("avxvnni") || (f("avx2") && f("fma"))
}

/// The kernel this machine runs, for the startup log.
pub fn name(q4: bool) -> &'static str {
    if zmm() {
        "zmm AVX-512 VNNI"
    } else {
        match ymm_dot(q4) {
            YmmDot::Vnni => "ymm AVX-VNNI",
            YmmDot::Avx2 => "ymm AVX2 (vpmaddubsw + vpmaddwd per step)",
            YmmDot::Avx2Sign => {
                "ymm AVX2 (vpsignb + vpmaddubsw + vpmaddwd per step, weights packed as signed codes)"
            }
            #[cfg(test)]
            YmmDot::Avx2SignXor => "ymm AVX2 (vpsignb step on offset codes, vpxor per load)",
            YmmDot::Avx2Words => "ymm AVX2 (vpmaddubsw, 16-bit sums per group)",
        }
    }
}

/// Rows of a tile on this machine.
pub fn max_rows() -> usize {
    if zmm() {
        zmm_rows()
    } else {
        MAX_ROWS
    }
}

const YMM: [AsmRegisterYmm; 16] = [
    ymm0, ymm1, ymm2, ymm3, ymm4, ymm5, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11, ymm12, ymm13, ymm14,
    ymm15,
];
const XMM: [AsmRegisterXmm; 16] = [
    xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14,
    xmm15,
];

/// What this kernel emits: quantized `A`, sixteen full columns, one or two rows, `K` a multiple of
/// 32.
pub fn check(spec: &MicroKernelSpec) -> std::result::Result<(), Decline> {
    if spec.nr != ROWS_INTERLEAVED || spec.mr == 0 || spec.mr > max_rows() {
        return Err(Decline::TileTooWide);
    }
    if spec.n_tail != ROWS_INTERLEAVED {
        return Err(Decline::PartialRowBlock);
    }
    let k = 2 * spec.k_pairs;
    if spec.k_odd
        || spec.k_dynamic
        || spec.opts.matrix
        || spec.a_fmt != crate::jit::emit::AFormat::Bf16
    {
        return Err(Decline::OutOfRegisters);
    }
    if spec.opts.neon.q4_affine_scale_last && spec.opts.neon.q4_affine && !zmm() {
        return Err(Decline::OutOfRegisters);
    }
    if spec.opts.neon.q4_super8
        && (!zmm() || spec.mr > ZMM_SUPER8_ROWS || !spec.opts.neon.w_q4
            || spec.opts.neon.q4_affine || spec.opts.neon.q4_table
            || spec.opts.neon.q4_packed_group as usize != GROUP
            || !crate::core::isa::feature("f16c"))
    {
        return Err(Decline::OutOfRegisters);
    }
    let weight_group = spec.opts.neon.q4_packed_group;
    if spec.opts.neon.q4_affine_bf16 && (!spec.opts.neon.q4_affine || !zmm()) {
        return Err(Decline::OutOfRegisters);
    }
    if spec.opts.neon.q4_affine
        && (!spec.opts.neon.w_q4 || weight_group as usize != GROUP
            || (!spec.opts.neon.q4_affine_bf16 && !crate::core::isa::feature("f16c")))
    {
        return Err(Decline::OutOfRegisters);
    }
    if !matches!(weight_group, 16 | 32 | 64)
        || (weight_group != 32 && !spec.opts.neon.w_q4)
        || k == 0 || !k.is_multiple_of(GROUP.max(weight_group.into())) || spec.lda_bytes != a_row_bytes(k)
    {
        return Err(Decline::OddK);
    }
    Ok(())
}

/// D4 uses unsigned offset levels with VNNI, signed levels with AVX2.
pub(crate) fn table_available() -> bool {
    crate::core::isa::feature("f16c") && available()
}

/// Generates the kernel of `spec`.
pub fn emit(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    check(spec).map_err(|d| HerbertError::Backend(format!("backend_jit int8 x86: {d}")))?;
    if spec.opts.neon.q4_table {
        if !table_available() || spec.opts.neon.q4_affine || !spec.opts.neon.w_q4
            || spec.opts.neon.q4_packed_group as usize != GROUP
        {
            return Err(HerbertError::Backend("D4 needs AVX2 or VNNI with F16C and g32 Q4".into()));
        }
        if zmm() {
            return emit_zmm_table(spec);
        }
    }
    assemble(spec).map_err(|e| {
        HerbertError::Backend(format!(
            "backend_jit: int8 x86 emission {}x16 (K={}): {e}",
            spec.mr,
            2 * spec.k_pairs
        ))
    })
}

/// The kernel of `spec` on `zmm` or on `ymm` (`mr` within that kernel's rows), whatever this
/// machine selects.
#[cfg(test)]
pub(crate) fn emit_with(spec: &MicroKernelSpec, zmm: bool) -> Result<Vec<u8>> {
    let r = if zmm {
        assemble_zmm(spec)
    } else {
        assemble_ymm(spec, ymm_dot(spec.opts.neon.w_q4))
    };
    r.map_err(|e| {
        HerbertError::Backend(format!(
            "backend_jit: int8 x86 emission {}x16 (K={}): {e}",
            spec.mr,
            2 * spec.k_pairs
        ))
    })
}

/// The `ymm` kernel of `spec` with the dot product `dot`, whatever this machine selects.
#[cfg(test)]
pub(crate) fn emit_ymm(spec: &MicroKernelSpec, dot: YmmDot) -> Result<Vec<u8>> {
    assemble_ymm(spec, dot).map_err(|e| {
        HerbertError::Backend(format!(
            "backend_jit: int8 x86 emission {}x16 (K={}): {e}",
            spec.mr,
            2 * spec.k_pairs
        ))
    })
}

fn assemble(spec: &MicroKernelSpec) -> std::result::Result<Vec<u8>, IcedError> {
    if zmm() {
        assemble_zmm(spec)
    } else {
        assemble_ymm(spec, ymm_dot(spec.opts.neon.w_q4))
    }
}

/// Does `dot` sum the signed codes (`Avx2Sign`, `Avx2SignXor`: no offset in the epilogue)?
fn signed_step(dot: YmmDot) -> bool {
    match dot {
        YmmDot::Avx2Sign => true,
        #[cfg(test)]
        YmmDot::Avx2SignXor => true,
        _ => false,
    }
}

/// Does `dot` turn offset codes into signed ones on each load (`Avx2SignXor`, a `vpxor`)?
fn xor_on_load(dot: YmmDot) -> bool {
    match dot {
        #[cfg(test)]
        YmmDot::Avx2SignXor => true,
        _ => false,
    }
}

fn assemble_ymm(spec: &MicroKernelSpec, dot: YmmDot) -> std::result::Result<Vec<u8>, IcedError> {
    if spec.opts.neon.w_q4 && spec.opts.neon.q4_s16 != 0 {
        return assemble_ymm_scale16(spec, dot);
    }
    assemble_ymm_grouped(spec, dot, spec.opts.neon.q4_packed_group.into())
}

#[cfg(test)]
pub(crate) fn emit_ymm_g16(spec: &MicroKernelSpec, dot: YmmDot) -> Result<Vec<u8>> {
    check(spec).map_err(|d| HerbertError::Backend(format!("backend_jit x86 q4 g16: {d}")))?;
    assert!(spec.opts.neon.w_q4 && spec.mr <= MAX_ROWS);
    assemble_ymm_grouped(spec, dot, 16)
        .map_err(|e| HerbertError::Backend(format!("backend_jit x86 q4 g16: {e}")))
}

#[cfg(test)]
pub(crate) fn emit_ymm_g64(spec: &MicroKernelSpec, dot: YmmDot) -> Result<Vec<u8>> {
    check(spec).map_err(|d| HerbertError::Backend(format!("backend_jit x86 q4 g64: {d}")))?;
    assert!(spec.opts.neon.w_q4 && spec.mr <= MAX_ROWS && (2 * spec.k_pairs).is_multiple_of(64));
    assemble_ymm_grouped(spec, dot, 64)
        .map_err(|e| HerbertError::Backend(format!("backend_jit x86 q4 g64: {e}")))
}

fn assemble_ymm_grouped(
    spec: &MicroKernelSpec,
    dot: YmmDot,
    weight_group: usize,
) -> std::result::Result<Vec<u8>, IcedError> {
    let mr = spec.mr;
    let k = 2 * spec.k_pairs;
    let dot_group = weight_group.min(GROUP);
    let loop_group = weight_group.max(GROUP);
    let groups = k / loop_group;
    let parts = loop_group / dot_group;
    let q4 = spec.opts.neon.w_q4;
    let table = spec.opts.neon.q4_table;
    // 16-bit sums only where they cannot saturate (module documentation): Q4. The signed codes
    // only for int8 (Q4 codes are `≤ 15`: exact as they are).
    let dot = match dot {
        YmmDot::Avx2Words if !q4 => YmmDot::Avx2,
        d if q4 && signed_step(d) => YmmDot::Avx2,
        d => d,
    };
    let table_avx2 = table && dot != YmmDot::Vnni;
    let signed = signed_step(dot) || table_avx2;
    let (ones, p) = (YMM[14], YMM[15]);
    let ldc = spec.ldc_bytes;
    let facc = |i: usize, j: usize| YMM[2 * i + j];
    let iacc = |i: usize, j: usize| YMM[4 + 2 * i + j];
    let (w0, w1, t) = (YMM[8], YMM[9], YMM[10]);
    let (mask, h0, h1) = (YMM[11], YMM[12], YMM[13]);
    let rows = [rdi, r8];
    let metas = [r10, r11];
    let mut asm = CodeAssembler::new(64)?;
    asm.set_prefer_vex(true);
    if mr > 1 {
        asm.lea(r8, qword_ptr(rdi + spec.lda_bytes as i32))?;
    }
    for i in 0..mr {
        asm.lea(metas[i], qword_ptr(rows[i] + k as i32))?;
        for j in 0..2 {
            asm.vxorps(facc(i, j), facc(i, j), facc(i, j))?;
        }
    }
    if q4 {
        asm.mov(eax, 0x0f0f_0f0fu32)?;
        asm.vmovd(XMM[11], eax)?;
        asm.vpbroadcastd(mask, XMM[11])?;
    }
    if table {
        let offset = if table_avx2 { 0 } else { 128 };
        let levels = crate::jit::q4_layout::TABLE_LEVELS.map(|q| (i16::from(q) + offset) as u8);
        if table_avx2 {
            // Reserve a vector of word ones for widening the pair sums.
            // YMM14 retains the table instead of the usual word ones.
            asm.sub(rsp, 32)?;
            asm.mov(eax, 0x0001_0001u32)?;
            asm.vmovd(XMM[10], eax)?;
            asm.vpbroadcastd(t, XMM[10])?;
            asm.vmovdqu(ymmword_ptr(rsp), t)?;
        }
        asm.mov(rax, u64::from_le_bytes(levels[..8].try_into().unwrap()))?;
        asm.vmovq(XMM[14], rax)?;
        asm.mov(rax, u64::from_le_bytes(levels[8..].try_into().unwrap()))?;
        asm.vpinsrq(XMM[14], XMM[14], rax, 1)?;
        asm.vperm2i128(ones, ones, ones, 0)?;
    } else if dot != YmmDot::Vnni || weight_group < GROUP {
        asm.mov(eax, 0x0001_0001u32)?;
        asm.vmovd(XMM[14], eax)?;
        asm.vpbroadcastd(ones, XMM[14])?;
    }
    if xor_on_load(dot) {
        asm.mov(eax, 0x8080_8080u32)?;
        asm.vmovd(XMM[11], eax)?;
        asm.vpbroadcastd(mask, XMM[11])?;
    }
    if weight_group < GROUP {
        asm.mov(eax, 0x0808_0808u32)?;
    }
    let mut top = asm.create_label();
    asm.mov(ecx, groups as u32)?;
    asm.set_label(&mut top)?;
    for part in 0..parts {
        let activation_offset = if weight_group < GROUP {
            part * dot_group
        } else {
            0
        };
        for i in 0..mr {
            for j in 0..2 {
                asm.vpxor(iacc(i, j), iacc(i, j), iacc(i, j))?;
            }
        }
        // One step: `u0`/`u1` the weights of rows 0..7 and 8..15, `step` the index of the four bytes of
        // `A`. `Avx2Sign`, `Avx2SignXor`: `u0`/`u1` hold the signed codes `q`, `h0`/`h1` their absolute
        // values.
        let step = |asm: &mut CodeAssembler,
                    u0: AsmRegisterYmm,
                    u1: AsmRegisterYmm,
                    step: usize|
         -> std::result::Result<(), IcedError> {
            for i in 0..mr {
                let input = dword_ptr(rows[i] + (activation_offset + 4 * step) as i32);
                if table_avx2 {
                    // Transfer the sign of q to a. With |q| and |a| <= 127,
                    // two products sum to at most 32,258 in absolute value.
                    for (j, q) in [(0, u0), (1, u1)] {
                        asm.vpbroadcastd(t, input)?;
                        asm.vpsignb(t, t, q)?;
                        asm.vpabsb(p, q)?;
                        asm.vpmaddubsw(p, p, t)?;
                        asm.vpmaddwd(p, p, ymmword_ptr(rsp))?;
                        asm.vpaddd(iacc(i, j), iacc(i, j), p)?;
                    }
                    continue;
                }
                asm.vpbroadcastd(t, input)?;
                for (j, u) in [(0, u0), (1, u1)] {
                    match dot {
                        YmmDot::Vnni => asm.vpdpbusd(iacc(i, j), u, t)?,
                        YmmDot::Avx2 => {
                            asm.vpmaddubsw(p, u, t)?;
                            asm.vpmaddwd(p, p, ones)?;
                            asm.vpaddd(iacc(i, j), iacc(i, j), p)?;
                        }
                        YmmDot::Avx2Words => {
                            asm.vpmaddubsw(p, u, t)?;
                            asm.vpaddw(iacc(i, j), iacc(i, j), p)?;
                        }
                        _ => {
                            asm.vpsignb(p, t, u)?;
                            asm.vpmaddubsw(p, [h0, h1][j], p)?;
                            asm.vpmaddwd(p, p, ones)?;
                            asm.vpaddd(iacc(i, j), iacc(i, j), p)?;
                        }
                    }
                }
            }
            Ok(())
        };
        if q4 {
            for tt in 0..dot_group / 8 {
                asm.vmovdqu(w0, ymmword_ptr(rsi + (tt * 64) as i32))?;
                asm.vmovdqu(w1, ymmword_ptr(rsi + (tt * 64 + 32) as i32))?;
                asm.vpsrlw(h0, w0, 4u32)?;
                asm.vpsrlw(h1, w1, 4u32)?;
                asm.vpand(h0, h0, mask)?;
                asm.vpand(h1, h1, mask)?;
                asm.vpand(w0, w0, mask)?;
                asm.vpand(w1, w1, mask)?;
                if table {
                    for packed in [w0, w1, h0, h1] {
                        asm.vpshufb(packed, ones, packed)?;
                    }
                }
                step(&mut asm, w0, w1, 2 * tt)?;
                step(&mut asm, h0, h1, 2 * tt + 1)?;
            }
            asm.add(rsi, (dot_group * 8) as i32)?;
        } else {
            for s in 0..dot_group / 4 {
                asm.vmovdqu(w0, ymmword_ptr(rsi + (s * 64) as i32))?;
                asm.vmovdqu(w1, ymmword_ptr(rsi + (s * 64 + 32) as i32))?;
                if signed {
                    if xor_on_load(dot) {
                        asm.vpxor(w0, w0, mask)?;
                        asm.vpxor(w1, w1, mask)?;
                    }
                    asm.vpabsb(h0, w0)?;
                    asm.vpabsb(h1, w1)?;
                }
                step(&mut asm, w0, w1, s)?;
            }
            asm.add(rsi, (dot_group * 16) as i32)?;
        }
        if spec.opts.neon.q4_affine {
            // The dot products already use the unsigned affine codes.
            asm.vcvtph2ps(w0, xmmword_ptr(rsi))?;
            asm.vcvtph2ps(w1, xmmword_ptr(rsi + 16))?;
            asm.vcvtph2ps(h0, xmmword_ptr(rsi + 32))?;
            asm.vcvtph2ps(h1, xmmword_ptr(rsi + 48))?;
            asm.add(rsi, 64)?;
            for i in 0..mr {
                asm.vbroadcastss(p, dword_ptr(metas[i]))?;
                asm.vpbroadcastd(t, dword_ptr(metas[i] + 4))?;
                asm.vcvtdq2ps(t, t)?;
                asm.vmulps(t, t, p)?;
                for (j, scale, minimum) in [(0, w0, h0), (1, w1, h1)] {
                    let sum = iacc(i, j);
                    let acc = facc(i, j);
                    if dot == YmmDot::Avx2Words {
                        asm.vpmaddwd(sum, sum, ones)?;
                    }
                    asm.vcvtdq2ps(sum, sum)?;
                    asm.vmulps(sum, sum, scale)?;
                    asm.vfmadd231ps(acc, sum, p)?;
                    asm.vfmadd231ps(acc, minimum, t)?;
                }
                asm.add(metas[i], 8)?;
                asm.add(rows[i], 32)?;
            }
            continue;
        }
        // The scales of `W`, then per row: remove the offset, int32 to f32, · scale of `A`, accumulate.
        let shared_then = weight_group > GROUP && part == 0;
        let scale_offset = if shared_then { 256 } else { 0 };
        if table {
            asm.vcvtph2ps(w0, xmmword_ptr(rsi))?;
            asm.vcvtph2ps(w1, xmmword_ptr(rsi + 16))?;
            asm.add(rsi, 32)?;
        } else if spec.opts.neon.packed_scale_bf16() {
            asm.vpmovzxwd(w0, xmmword_ptr(rsi + scale_offset))?;
            asm.vpmovzxwd(w1, xmmword_ptr(rsi + scale_offset + 16))?;
            asm.vpslld(w0, w0, 16u32)?;
            asm.vpslld(w1, w1, 16u32)?;
            if !shared_then {
                asm.add(rsi, 32)?;
            }
        } else {
            asm.vmovups(w0, ymmword_ptr(rsi + scale_offset))?;
            asm.vmovups(w1, ymmword_ptr(rsi + scale_offset + 32))?;
            if !shared_then {
                asm.add(rsi, 64)?;
            }
        }
        let (u, v) = (YMM[12], YMM[13]);
        for i in 0..mr {
            if dot == YmmDot::Avx2Words && !table_avx2 {
                for j in 0..2 {
                    asm.vpmaddwd(iacc(i, j), iacc(i, j), ones)?;
                }
            }
            // `Avx2Sign` summed the signed codes: no offset to remove.
            if !signed {
                if dot_group == GROUP {
                    asm.vpbroadcastd(t, dword_ptr(metas[i] + 4))?;
                    asm.vpslld(t, t, if q4 && !table { 3u32 } else { 7u32 })?;
                } else {
                    // A g16 half shares its g32 activation scale, but needs its own 8*sum(a).
                    asm.vmovd(XMM[10], eax)?;
                    asm.vpbroadcastd(XMM[10], XMM[10])?;
                    asm.vmovdqu(XMM[15], xmmword_ptr(rows[i] + activation_offset as i32))?;
                    asm.vpmaddubsw(XMM[15], XMM[10], XMM[15])?;
                    asm.vpmaddwd(XMM[15], XMM[15], XMM[14])?;
                    asm.vphaddd(XMM[15], XMM[15], XMM[15])?;
                    asm.vphaddd(XMM[15], XMM[15], XMM[15])?;
                    asm.vpbroadcastd(t, XMM[15])?;
                }
            }
            for j in 0..2 {
                if !signed {
                    asm.vpsubd(iacc(i, j), iacc(i, j), t)?;
                }
                asm.vcvtdq2ps(iacc(i, j), iacc(i, j))?;
            }
            asm.vbroadcastss(u, dword_ptr(metas[i]))?;
            asm.vmulps(v, w0, u)?;
            asm.vfmadd231ps(facc(i, 0), iacc(i, 0), v)?;
            asm.vmulps(v, w1, u)?;
            asm.vfmadd231ps(facc(i, 1), iacc(i, 1), v)?;
            if dot_group == GROUP || part + 1 == parts {
                asm.add(metas[i], 8)?;
                asm.add(rows[i], 32)?;
            }
        }
    }
    asm.dec(ecx)?;
    asm.jne(top)?;
    // Store: f32, or bf16 rounded to nearest even as `emit_gemm_avx2`.
    if spec.out_bf16 {
        let (ta, tb, tc) = (YMM[8], YMM[9], YMM[10]);
        asm.mov(eax, 1u32)?;
        asm.vmovd(XMM[9], eax)?;
        asm.vpbroadcastd(tb, XMM[9])?;
        asm.mov(eax, 0x7fffu32)?;
        asm.vmovd(XMM[10], eax)?;
        asm.vpbroadcastd(tc, XMM[10])?;
        for i in 0..mr {
            for j in 0..2 {
                let a = facc(i, j);
                asm.vpsrld(ta, a, 16u32)?;
                asm.vpand(ta, ta, tb)?;
                asm.vpaddd(ta, ta, a)?;
                asm.vpaddd(ta, ta, tc)?;
                asm.vpsrld(ta, ta, 16u32)?;
                asm.vextracti128(XMM[12], ta, 1)?;
                asm.vpackusdw(XMM[12], XMM[8], XMM[12])?;
                asm.vmovdqu(xmmword_ptr(rdx + (i * ldc + j * 16) as i32), XMM[12])?;
            }
        }
    } else {
        for i in 0..mr {
            for j in 0..2 {
                asm.vmovups(ymmword_ptr(rdx + (i * ldc + j * 32) as i32), facc(i, j))?;
            }
        }
    }
    if table_avx2 {
        asm.add(rsp, 32)?;
    }
    asm.vzeroupper()?;
    asm.ret()?;
    asm.assemble(0)
}

const ZMM: [AsmRegisterZmm; 32] = [
    zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11, zmm12, zmm13, zmm14,
    zmm15, zmm16, zmm17, zmm18, zmm19, zmm20, zmm21, zmm22, zmm23, zmm24, zmm25, zmm26, zmm27,
    zmm28, zmm29, zmm30, zmm31,
];

/// The `zmm` kernel (module documentation): `mr` rows up to [`ZMM_ROWS`], sixteen columns.
fn assemble_zmm(spec: &MicroKernelSpec) -> std::result::Result<Vec<u8>, IcedError> {
    if spec.opts.neon.w_q4 && spec.opts.neon.q4_s16 != 0 {
        return assemble_zmm_scale16(spec);
    }
    assemble_zmm_grouped(spec, spec.opts.neon.q4_packed_group.into())
}

#[cfg(test)]
pub(crate) fn emit_zmm_g16(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    check(spec).map_err(|d| HerbertError::Backend(format!("backend_jit x86 q4 g16: {d}")))?;
    assert!(spec.opts.neon.w_q4);
    assemble_zmm_grouped(spec, 16)
        .map_err(|e| HerbertError::Backend(format!("backend_jit x86 q4 g16: {e}")))
}

#[cfg(test)]
pub(crate) fn emit_zmm_g64(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    check(spec).map_err(|d| HerbertError::Backend(format!("backend_jit x86 q4 g64: {d}")))?;
    assert!(spec.opts.neon.w_q4 && (2 * spec.k_pairs).is_multiple_of(64));
    assemble_zmm_grouped(spec, 64)
        .map_err(|e| HerbertError::Backend(format!("backend_jit x86 q4 g64: {e}")))
}

/// AVX-512 VNNI Q4 table kernel with one FP16 weight scale per g32.
pub(crate) fn emit_zmm_table(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    check(spec).map_err(|d| HerbertError::Backend(format!("backend_jit x86 q4 table: {d}")))?;
    if !zmm()
        || !spec.opts.neon.w_q4
        || spec.opts.neon.q4_affine
        || spec.opts.neon.q4_packed_group as usize != GROUP
    {
        return Err(HerbertError::Backend(
            "D4 needs AVX-512 VNNI and g32 Q4".into(),
        ));
    }
    assemble_zmm_layout(spec, GROUP, true)
        .map_err(|e| HerbertError::Backend(format!("backend_jit x86 q4 table: {e}")))
}

fn assemble_zmm_grouped(
    spec: &MicroKernelSpec,
    weight_group: usize,
) -> std::result::Result<Vec<u8>, IcedError> {
    assemble_zmm_layout(spec, weight_group, false)
}

fn assemble_zmm_layout(
    spec: &MicroKernelSpec,
    weight_group: usize,
    table: bool,
) -> std::result::Result<Vec<u8>, IcedError> {
    let mr = spec.mr;
    let k = 2 * spec.k_pairs;
    let dot_group = weight_group.min(GROUP);
    let loop_group = weight_group.max(GROUP);
    let groups = k / loop_group;
    let parts = loop_group / dot_group;
    let q4 = spec.opts.neon.w_q4;
    let (ldc, lda) = (spec.ldc_bytes, spec.lda_bytes);
    let facc = |i: usize| ZMM[i];
    let iacc = |i: usize| ZMM[10 + i];
    let w = |s: usize| ZMM[20 + s];
    let (mask, t, ws, v) = (ZMM[28], ZMM[29], ZMM[30], ZMM[31]);
    let row = |i: usize, off: usize| (i * lda + off) as i32;
    let mut asm = CodeAssembler::new(64)?;
    asm.lea(r10, qword_ptr(rdi + k as i32))?;
    for i in 0..mr {
        asm.vpxord(facc(i), facc(i), facc(i))?;
    }
    if q4 {
        asm.mov(eax, 0x0f0f_0f0fu32)?;
        asm.vpbroadcastd(mask, eax)?;
    }
    let scale_product = if table { t } else { v };
    if table {
        let levels = crate::jit::q4_layout::TABLE_LEVELS.map(|q| (i16::from(q) + 128) as u8);
        asm.mov(rax, u64::from_le_bytes(levels[..8].try_into().unwrap()))?;
        asm.vmovq(xmm15, rax)?;
        asm.mov(rax, u64::from_le_bytes(levels[8..].try_into().unwrap()))?;
        asm.vpinsrq(xmm15, xmm15, rax, 1)?;
        asm.vshufi32x4(v, zmm15, zmm15, 0)?;
    }
    let super8 = spec.opts.neon.q4_super8;
    let super_tail = groups % 8;
    let (base_scale, base_minimum) = (ZMM[18], ZMM[19]);
    if super8 {
        asm.xor(r8d, r8d)?;
    }
    let offset_codes = w(7); // Only used in g16, where w(0)..w(3) hold weights.
    if weight_group < GROUP {
        asm.mov(eax, 0x0808_0808u32)?;
        asm.vpbroadcastd(offset_codes, eax)?;
    }
    let mut top = asm.create_label();
    asm.mov(ecx, groups as u32)?;
    asm.set_label(&mut top)?;
    for part in 0..parts {
        for i in 0..mr {
            asm.vpxord(iacc(i), iacc(i), iacc(i))?;
        }
        if q4 {
            for tt in 0..dot_group / 8 {
                asm.vmovdqu64(w(2 * tt), zmmword_ptr(rsi + (tt * 64) as i32))?;
                asm.vpsrlw(w(2 * tt + 1), w(2 * tt), 4u32)?;
                asm.vpandd(w(2 * tt), w(2 * tt), mask)?;
                asm.vpandd(w(2 * tt + 1), w(2 * tt + 1), mask)?;
                if table {
                    asm.vpshufb(w(2 * tt), v, w(2 * tt))?;
                    asm.vpshufb(w(2 * tt + 1), v, w(2 * tt + 1))?;
                }
            }
        } else {
            for st in 0..dot_group / 4 {
                asm.vmovdqu64(w(st), zmmword_ptr(rsi + (st * 64) as i32))?;
            }
        }
        for st in 0..dot_group / 4 {
            for i in 0..mr {
                asm.vpdpbusd(
                    iacc(i),
                    w(st),
                    dword_bcst(rdi + row(i, part * dot_group + 4 * st)),
                )?;
            }
        }
        let wbytes = dot_group as i32 * if q4 { 8 } else { 16 };
        if spec.opts.neon.q4_affine || super8 {
            let minimum = w(0);
            let mut end_parameters = asm.create_label();
            if super8 {
                let mut tail = asm.create_label();
                let mut have_bases = asm.create_label();
                asm.cmp(ecx, super_tail as i32)?;
                asm.jbe(tail)?;
                asm.test(r8d, r8d)?;
                asm.jne(have_bases)?;
                let base_offset = (8 * crate::jit::q4_layout::D3_GROUP_BYTES) as i32;
                asm.vcvtph2ps(base_scale, ymmword_ptr(rsi + base_offset))?;
                asm.vcvtph2ps(base_minimum, ymmword_ptr(rsi + base_offset + 32))?;
                asm.mov(eax, 0x8000_0000u32)?;
                asm.vpbroadcastd(ws, eax)?;
                asm.vpxord(base_minimum, base_minimum, ws)?;
                asm.mov(r8d, 8)?;
                asm.set_label(&mut have_bases)?;
                asm.vpmovzxbd(ws, xmmword_ptr(rsi + wbytes))?;
                asm.vpmovzxbd(minimum, xmmword_ptr(rsi + wbytes + 16))?;
                asm.vcvtdq2ps(ws, ws)?;
                asm.vcvtdq2ps(minimum, minimum)?;
                asm.vmulps(ws, ws, base_scale)?;
                asm.vmulps(minimum, minimum, base_minimum)?;
                asm.add(rsi, crate::jit::q4_layout::D3_GROUP_BYTES as i32)?;
                asm.dec(r8d)?;
                asm.jne(end_parameters)?;
                asm.add(rsi, 64)?;
                asm.jmp(end_parameters)?;
                asm.set_label(&mut tail)?;
            }
            if spec.opts.neon.q4_affine_bf16 {
                for (register, offset) in [(ws, 0), (minimum, 32)] {
                    asm.vpmovzxwd(register, ymmword_ptr(rsi + wbytes + offset))?;
                    asm.vpslld(register, register, 16u32)?;
                }
            } else {
                asm.vcvtph2ps(ws, ymmword_ptr(rsi + wbytes))?;
                asm.vcvtph2ps(minimum, ymmword_ptr(rsi + wbytes + 32))?;
            }
            asm.add(rsi, wbytes + 64)?;
            if super8 {
                asm.set_label(&mut end_parameters)?;
            }
            for i in 0..mr {
                asm.vcvtdq2ps(iacc(i), iacc(i))?;
                if spec.opts.neon.q4_affine_scale_last {
                    asm.vpbroadcastd(t, dword_ptr(r10 + row(i, 4)))?;
                    asm.vcvtdq2ps(t, t)?;
                    asm.vmulps(t, t, minimum)?;
                    asm.vfmadd231ps(t, iacc(i), ws)?;
                    asm.vfmadd231ps(facc(i), t, dword_bcst(r10 + row(i, 0)))?;
                } else {
                    asm.vmulps(v, ws, dword_bcst(r10 + row(i, 0)))?;
                    asm.vfmadd231ps(facc(i), iacc(i), v)?;
                    asm.vpbroadcastd(t, dword_ptr(r10 + row(i, 4)))?;
                    asm.vcvtdq2ps(t, t)?;
                    asm.vmulps(t, t, dword_bcst(r10 + row(i, 0)))?;
                    asm.vfmadd231ps(facc(i), minimum, t)?;
                }
            }
            continue;
        }
        let compact = table || spec.opts.neon.packed_scale_bf16();
        if weight_group <= GROUP || part == 0 {
            let scale_offset = if weight_group > GROUP {
                2 * wbytes
            } else {
                wbytes
            };
            if table {
                asm.vcvtph2ps(ws, ymmword_ptr(rsi + scale_offset))?;
            } else if compact {
                asm.vpmovzxwd(ws, ymmword_ptr(rsi + scale_offset))?;
                asm.vpslld(ws, ws, 16u32)?;
            } else {
                asm.vmovups(ws, zmmword_ptr(rsi + scale_offset))?;
            }
        }
        let scale_bytes = if weight_group <= GROUP || part + 1 == parts {
            if compact { 32 } else { 64 }
        } else {
            0
        };
        asm.add(rsi, wbytes + scale_bytes)?;
        let meta = if weight_group > GROUP { part * 8 } else { 0 };
        for i in 0..mr {
            if dot_group == GROUP {
                asm.vpbroadcastd(t, dword_ptr(r10 + row(i, meta + 4)))?;
                asm.vpslld(t, t, if q4 && !table { 3u32 } else { 7u32 })?;
            } else {
                // INT8 activations retain their g32 scale and metadata. The packed weight
                // codes are unsigned q + 8, so subtract 8*sum(a) over this half only.
                asm.vpxord(t, t, t)?;
                for st in 0..dot_group / 4 {
                    asm.vpdpbusd(
                        t,
                        offset_codes,
                        dword_bcst(rdi + row(i, part * dot_group + 4 * st)),
                    )?;
                }
            }
            asm.vpsubd(iacc(i), iacc(i), t)?;
            asm.vcvtdq2ps(iacc(i), iacc(i))?;
            asm.vmulps(scale_product, ws, dword_bcst(r10 + row(i, meta)))?;
            asm.vfmadd231ps(facc(i), iacc(i), scale_product)?;
        }
    }
    asm.add(r10, (loop_group / GROUP * 8) as i32)?;
    asm.add(rdi, loop_group as i32)?;
    asm.dec(ecx)?;
    asm.jne(top)?;
    if spec.out_bf16 {
        let (ta, one, round) = (ZMM[29], ZMM[30], ZMM[31]);
        asm.mov(eax, 1u32)?;
        asm.vpbroadcastd(one, eax)?;
        asm.mov(eax, 0x7fffu32)?;
        asm.vpbroadcastd(round, eax)?;
        for i in 0..mr {
            let a = facc(i);
            asm.vpsrld(ta, a, 16u32)?;
            asm.vpandd(ta, ta, one)?;
            asm.vpaddd(ta, ta, a)?;
            asm.vpaddd(ta, ta, round)?;
            asm.vpsrld(ta, ta, 16u32)?;
            asm.vpmovdw(ymmword_ptr(rdx + (i * ldc) as i32), ta)?;
        }
    } else {
        for i in 0..mr {
            asm.vmovups(zmmword_ptr(rdx + (i * ldc) as i32), facc(i))?;
        }
    }
    asm.vzeroupper()?;
    asm.ret()?;
    asm.assemble(0)
}

#[cfg(test)]
#[test]
fn d4_table_avxvnni_matches_packed_reference() {
    if ymm_dot(true) != YmmDot::Vnni || !crate::core::isa::feature("f16c") {
        return;
    }
    for mr in [1, 2] {
        crate::jit::q4_layout::table_gemm_oracle(mr, 32, |spec| emit_ymm(spec, YmmDot::Vnni));
    }
}

#[cfg(test)]
#[test]
fn d4_table_avx2_signed_matches_packed_reference() {
    let feature = crate::core::isa::feature;
    if !(feature("avx2") && feature("fma") && feature("f16c")) {
        return;
    }
    for mr in [1, 2] {
        for dot in [YmmDot::Avx2, YmmDot::Avx2Words] {
            crate::jit::q4_layout::table_gemm_oracle(mr, 32, |spec| emit_ymm(spec, dot));
        }
    }
}


fn assemble_ymm_scale16(spec: &MicroKernelSpec, dot: YmmDot) -> std::result::Result<Vec<u8>, IcedError> {
    let mr = spec.mr;
    let k = 2 * spec.k_pairs;
    let groups = k / GROUP;
    let q4 = spec.opts.neon.w_q4;
    // 16-bit sums only where they cannot saturate (module documentation): Q4. The signed codes
    // only for int8 (Q4 codes are `≤ 15`: exact as they are).
    let dot = match dot {
        YmmDot::Avx2Words if !q4 => YmmDot::Avx2,
        d if q4 && signed_step(d) => YmmDot::Avx2,
        d => d,
    };
    let signed = signed_step(dot);
    let (ones, p) = (YMM[14], YMM[15]);
    let ldc = spec.ldc_bytes;
    let facc = |i: usize, j: usize| YMM[2 * i + j];
    let iacc = |i: usize, j: usize| YMM[4 + 2 * i + j];
    let (w0, w1, t) = (YMM[8], YMM[9], YMM[10]);
    let (mask, h0, h1) = (YMM[11], YMM[12], YMM[13]);
    let rows = [rdi, r8];
    let metas = [r10, r11];
    let mut asm = CodeAssembler::new(64)?;
    asm.set_prefer_vex(true);
    if mr > 1 {
        asm.lea(r8, qword_ptr(rdi + spec.lda_bytes as i32))?;
    }
    for i in 0..mr {
        asm.lea(metas[i], qword_ptr(rows[i] + k as i32))?;
        for j in 0..2 {
            asm.vxorps(facc(i, j), facc(i, j), facc(i, j))?;
        }
    }
    if q4 {
        asm.mov(eax, 0x0f0f_0f0fu32)?;
        asm.vmovd(XMM[11], eax)?;
        asm.vpbroadcastd(mask, XMM[11])?;
    }
    if dot != YmmDot::Vnni {
        asm.mov(eax, 0x0001_0001u32)?;
        asm.vmovd(XMM[14], eax)?;
        asm.vpbroadcastd(ones, XMM[14])?;
    }
    if xor_on_load(dot) {
        asm.mov(eax, 0x8080_8080u32)?;
        asm.vmovd(XMM[11], eax)?;
        asm.vpbroadcastd(mask, XMM[11])?;
    }
    // `q4.scale16=2`: the scales after the codes of the block's groups, in `rax` (free once the
    // constants are made).
    let s16 = if q4 { spec.opts.neon.q4_s16 } else { 0 };
    if s16 == 2 {
        asm.lea(rax, qword_ptr(rsi + (groups * 256) as i32))?;
    }
    let mut top = asm.create_label();
    asm.mov(ecx, groups as u32)?;
    asm.set_label(&mut top)?;
    for i in 0..mr {
        for j in 0..2 {
            asm.vpxor(iacc(i, j), iacc(i, j), iacc(i, j))?;
        }
    }
    // One step: `u0`/`u1` the weights of rows 0..7 and 8..15, `step` the index of the four bytes of
    // `A`. `Avx2Sign`, `Avx2SignXor`: `u0`/`u1` hold the signed codes `q`, `h0`/`h1` their absolute
    // values.
    let step = |asm: &mut CodeAssembler,
                u0: AsmRegisterYmm,
                u1: AsmRegisterYmm,
                step: usize|
     -> std::result::Result<(), IcedError> {
        for i in 0..mr {
            asm.vpbroadcastd(t, dword_ptr(rows[i] + (4 * step) as i32))?;
            for (j, u) in [(0, u0), (1, u1)] {
                match dot {
                    YmmDot::Vnni => asm.vpdpbusd(iacc(i, j), u, t)?,
                    YmmDot::Avx2 => {
                        asm.vpmaddubsw(p, u, t)?;
                        asm.vpmaddwd(p, p, ones)?;
                        asm.vpaddd(iacc(i, j), iacc(i, j), p)?;
                    }
                    YmmDot::Avx2Words => {
                        asm.vpmaddubsw(p, u, t)?;
                        asm.vpaddw(iacc(i, j), iacc(i, j), p)?;
                    }
                    _ => {
                        asm.vpsignb(p, t, u)?;
                        asm.vpmaddubsw(p, [h0, h1][j], p)?;
                        asm.vpmaddwd(p, p, ones)?;
                        asm.vpaddd(iacc(i, j), iacc(i, j), p)?;
                    }
                }
            }
        }
        Ok(())
    };
    if q4 {
        for tt in 0..4usize {
            asm.vmovdqu(w0, ymmword_ptr(rsi + (tt * 64) as i32))?;
            asm.vmovdqu(w1, ymmword_ptr(rsi + (tt * 64 + 32) as i32))?;
            asm.vpsrlw(h0, w0, 4u32)?;
            asm.vpsrlw(h1, w1, 4u32)?;
            asm.vpand(h0, h0, mask)?;
            asm.vpand(h1, h1, mask)?;
            asm.vpand(w0, w0, mask)?;
            asm.vpand(w1, w1, mask)?;
            step(&mut asm, w0, w1, 2 * tt)?;
            step(&mut asm, h0, h1, 2 * tt + 1)?;
        }
        asm.add(rsi, 256)?;
    } else {
        for s in 0..8usize {
            asm.vmovdqu(w0, ymmword_ptr(rsi + (s * 64) as i32))?;
            asm.vmovdqu(w1, ymmword_ptr(rsi + (s * 64 + 32) as i32))?;
            if signed {
                if xor_on_load(dot) {
                    asm.vpxor(w0, w0, mask)?;
                    asm.vpxor(w1, w1, mask)?;
                }
                asm.vpabsb(h0, w0)?;
                asm.vpabsb(h1, w1)?;
            }
            step(&mut asm, w0, w1, s)?;
        }
        asm.add(rsi, 512)?;
    }
    // The scales of `W`, then per row: remove the offset, int32 to f32, · scale of `A`, accumulate.
    // `q4.scale16`: their high 16 bits, widened (`vpmovzxwd` then `vpslld 16`): the same f32.
    match s16 {
        0 => {
            asm.vmovups(w0, ymmword_ptr(rsi))?;
            asm.vmovups(w1, ymmword_ptr(rsi + 32))?;
            asm.add(rsi, 64)?;
        }
        1 => {
            asm.vpmovzxwd(w0, xmmword_ptr(rsi))?;
            asm.vpmovzxwd(w1, xmmword_ptr(rsi + 16))?;
            asm.add(rsi, 32)?;
        }
        _ => {
            asm.vpmovzxwd(w0, xmmword_ptr(rax))?;
            asm.vpmovzxwd(w1, xmmword_ptr(rax + 16))?;
            asm.add(rax, 32)?;
        }
    }
    if s16 != 0 {
        // `signed_max`, then its eighth negated: the packer's `signed_max / -8`
        // (`int8::Q4_S16_GROUP_BYTES`).
        asm.vpslld(w0, w0, 16u32)?;
        asm.vpslld(w1, w1, 16u32)?;
        asm.mov(r9d, (-0.125f32).to_bits())?;
        asm.vmovd(XMM[10], r9d)?;
        asm.vpbroadcastd(t, XMM[10])?;
        asm.vmulps(w0, w0, t)?;
        asm.vmulps(w1, w1, t)?;
    }
    let (u, v) = (YMM[12], YMM[13]);
    for i in 0..mr {
        if dot == YmmDot::Avx2Words {
            for j in 0..2 {
                asm.vpmaddwd(iacc(i, j), iacc(i, j), ones)?;
            }
        }
        // `Avx2Sign` summed the signed codes: no offset to remove.
        if !signed {
            asm.vpbroadcastd(t, dword_ptr(metas[i] + 4))?;
            asm.vpslld(t, t, if q4 { 3u32 } else { 7u32 })?;
        }
        for j in 0..2 {
            if !signed {
                asm.vpsubd(iacc(i, j), iacc(i, j), t)?;
            }
            asm.vcvtdq2ps(iacc(i, j), iacc(i, j))?;
        }
        asm.vbroadcastss(u, dword_ptr(metas[i]))?;
        asm.vmulps(v, w0, u)?;
        asm.vfmadd231ps(facc(i, 0), iacc(i, 0), v)?;
        asm.vmulps(v, w1, u)?;
        asm.vfmadd231ps(facc(i, 1), iacc(i, 1), v)?;
        asm.add(metas[i], 8)?;
        asm.add(rows[i], 32)?;
    }
    asm.dec(ecx)?;
    asm.jne(top)?;
    // Store: f32, or bf16 rounded to nearest even as `emit_gemm_avx2`.
    if spec.out_bf16 {
        let (ta, tb, tc) = (YMM[8], YMM[9], YMM[10]);
        asm.mov(eax, 1u32)?;
        asm.vmovd(XMM[9], eax)?;
        asm.vpbroadcastd(tb, XMM[9])?;
        asm.mov(eax, 0x7fffu32)?;
        asm.vmovd(XMM[10], eax)?;
        asm.vpbroadcastd(tc, XMM[10])?;
        for i in 0..mr {
            for j in 0..2 {
                let a = facc(i, j);
                asm.vpsrld(ta, a, 16u32)?;
                asm.vpand(ta, ta, tb)?;
                asm.vpaddd(ta, ta, a)?;
                asm.vpaddd(ta, ta, tc)?;
                asm.vpsrld(ta, ta, 16u32)?;
                asm.vextracti128(XMM[12], ta, 1)?;
                asm.vpackusdw(XMM[12], XMM[8], XMM[12])?;
                asm.vmovdqu(xmmword_ptr(rdx + (i * ldc + j * 16) as i32), XMM[12])?;
            }
        }
    } else {
        for i in 0..mr {
            for j in 0..2 {
                asm.vmovups(ymmword_ptr(rdx + (i * ldc + j * 32) as i32), facc(i, j))?;
            }
        }
    }
    asm.vzeroupper()?;
    asm.ret()?;
    asm.assemble(0)
}


fn assemble_zmm_scale16(spec: &MicroKernelSpec) -> std::result::Result<Vec<u8>, IcedError> {
    let mr = spec.mr;
    let k = 2 * spec.k_pairs;
    let groups = k / GROUP;
    let q4 = spec.opts.neon.w_q4;
    let (ldc, lda) = (spec.ldc_bytes, spec.lda_bytes);
    let facc = |i: usize| ZMM[i];
    let iacc = |i: usize| ZMM[10 + i];
    let w = |s: usize| ZMM[20 + s];
    let (mask, t, ws, v) = (ZMM[28], ZMM[29], ZMM[30], ZMM[31]);
    let row = |i: usize, off: usize| (i * lda + off) as i32;
    let mut asm = CodeAssembler::new(64)?;
    asm.lea(r10, qword_ptr(rdi + k as i32))?;
    for i in 0..mr {
        asm.vpxord(facc(i), facc(i), facc(i))?;
    }
    if q4 {
        asm.mov(eax, 0x0f0f_0f0fu32)?;
        asm.vpbroadcastd(mask, eax)?;
    }
    // `q4.scale16=2`: the scales after the codes of the block's groups, in `rax` (free once the
    // mask is made).
    let s16 = if q4 { spec.opts.neon.q4_s16 } else { 0 };
    if s16 == 2 {
        asm.lea(rax, qword_ptr(rsi + (groups * 256) as i32))?;
    }
    // `q4.scale16`: −1/8, in the int32 accumulator of a row the tile does not have (below
    // `ZMM_ROWS` rows), else made again in each group's first weight register, free once the
    // group's products are done.
    let eighth = if mr < ZMM_ROWS {
        iacc(ZMM_ROWS - 1)
    } else {
        w(0)
    };
    if s16 != 0 && mr < ZMM_ROWS {
        asm.mov(r11d, (-0.125f32).to_bits())?;
        asm.vpbroadcastd(eighth, r11d)?;
    }
    let mut top = asm.create_label();
    asm.mov(ecx, groups as u32)?;
    asm.set_label(&mut top)?;
    for i in 0..mr {
        asm.vpxord(iacc(i), iacc(i), iacc(i))?;
    }
    if q4 {
        for tt in 0..4usize {
            asm.vmovdqu64(w(2 * tt), zmmword_ptr(rsi + (tt * 64) as i32))?;
            asm.vpsrlw(w(2 * tt + 1), w(2 * tt), 4u32)?;
            asm.vpandd(w(2 * tt), w(2 * tt), mask)?;
            asm.vpandd(w(2 * tt + 1), w(2 * tt + 1), mask)?;
        }
    } else {
        for st in 0..8usize {
            asm.vmovdqu64(w(st), zmmword_ptr(rsi + (st * 64) as i32))?;
        }
    }
    for st in 0..8usize {
        for i in 0..mr {
            asm.vpdpbusd(iacc(i), w(st), dword_bcst(rdi + row(i, 4 * st)))?;
        }
    }
    let wbytes = if q4 { 256 } else { 512 };
    // `q4.scale16`: the high 16 bits of the scales, widened (`vpmovzxwd` then `vpslld 16`): the
    // same f32.
    match s16 {
        0 => {
            asm.vmovups(ws, zmmword_ptr(rsi + wbytes))?;
            asm.add(rsi, (wbytes + 64) as i32)?;
        }
        1 => {
            asm.vpmovzxwd(ws, ymmword_ptr(rsi + wbytes))?;
            asm.add(rsi, (wbytes + 32) as i32)?;
        }
        _ => {
            asm.vpmovzxwd(ws, ymmword_ptr(rax))?;
            asm.add(rsi, wbytes as i32)?;
            asm.add(rax, 32)?;
        }
    }
    if s16 != 0 {
        // `signed_max`, then its eighth negated: the packer's `signed_max / -8`
        // (`int8::Q4_S16_GROUP_BYTES`).
        asm.vpslld(ws, ws, 16u32)?;
        if mr == ZMM_ROWS {
            asm.mov(r11d, (-0.125f32).to_bits())?;
            asm.vpbroadcastd(eighth, r11d)?;
        }
        asm.vmulps(ws, ws, eighth)?;
    }
    for i in 0..mr {
        asm.vpbroadcastd(t, dword_ptr(r10 + row(i, 4)))?;
        asm.vpslld(t, t, if q4 { 3u32 } else { 7u32 })?;
        asm.vpsubd(iacc(i), iacc(i), t)?;
        asm.vcvtdq2ps(iacc(i), iacc(i))?;
        asm.vmulps(v, ws, dword_bcst(r10 + row(i, 0)))?;
        asm.vfmadd231ps(facc(i), iacc(i), v)?;
    }
    asm.add(r10, 8)?;
    asm.add(rdi, 32)?;
    asm.dec(ecx)?;
    asm.jne(top)?;
    if spec.out_bf16 {
        let (ta, one, round) = (ZMM[29], ZMM[30], ZMM[31]);
        asm.mov(eax, 1u32)?;
        asm.vpbroadcastd(one, eax)?;
        asm.mov(eax, 0x7fffu32)?;
        asm.vpbroadcastd(round, eax)?;
        for i in 0..mr {
            let a = facc(i);
            asm.vpsrld(ta, a, 16u32)?;
            asm.vpandd(ta, ta, one)?;
            asm.vpaddd(ta, ta, a)?;
            asm.vpaddd(ta, ta, round)?;
            asm.vpsrld(ta, ta, 16u32)?;
            asm.vpmovdw(ymmword_ptr(rdx + (i * ldc) as i32), ta)?;
        }
    } else {
        for i in 0..mr {
            asm.vmovups(zmmword_ptr(rdx + (i * ldc) as i32), facc(i))?;
        }
    }
    asm.vzeroupper()?;
    asm.ret()?;
    asm.assemble(0)
}
