//! Olala's kernels emitted for x86-64 (iced-x86), the counterpart of `a64.rs`: the same call
//! records (`calls.rs`), the same tasks, the same order of the operations and the same bf16
//! rounding points. Floor AVX2 + FMA. The two matrix products (`linear`, `nn`) are vectorised on
//! `ymm`; the row kernels are scalar VEX code, instruction for instruction the AArch64 ones (a
//! fused `fmadd` there is a `vfmadd` here, a `fmul` + `fadd` stays two roundings). exp and log are
//! the engine's (`execution/math.rs`, f64 inside, the same algorithm and tables as on AArch64); sin
//! and cos are emitted here (range reduction by π/2 in f64, Taylor polynomials of degree 13 and 14
//! in f64, one rounding to f32), as on AArch64. The Mamba-3 kernels are in `mamba.rs`, the
//! attention's in `attn.rs`.
//!
//! Conventions of the scalar kernels: `rbx` the call, `rbp` the task, `rdi` the exp/log tables (the
//! subroutines read them there); `exp` clobbers `rax`, `rcx`, `rdx`, `r11`, `xmm0`–`xmm6`; `log`
//! also `rsi`; `sincos` `rax`, `rcx`, `r11`, `xmm0`–`xmm6`. So floats live across a subroutine in
//! `xmm7`–`xmm15` (`silu` and `tanh` keep their input in `xmm7`), integers in `rbx`, `rbp`, `rdi`,
//! `r8`–`r10`, `r12`–`r15` (and `rsi` without `log`). The helpers [`ldbf`], [`stbf`], [`rbf`],
//! [`fconst`], [`fneg`] clobber `eax` and `r11d` only.

#![allow(clippy::too_many_lines)]

mod attn;
mod kv8;
mod mamba;
mod mvec;
mod q8;
#[cfg(test)]
mod tests;

pub use attn::{kt_store, kt_store_on, softmax, v_out, v_raw, v_shift};
pub use kv8::{kt8_store, kv8_quant};
pub use mamba::{m_out, m_prep, m_weights};
pub use q8::q8lin;
/// Tests: the `mvec` level of the Mamba-3 kernels emitted on this thread (`None`: `OLALA_MVEC`).
#[cfg(test)]
pub fn mvec_override(l: Option<u8>) {
    mvec::LEVEL_OVERRIDE.with(|c| c.set(l));
}

/// Tests: the `ymm` lanes of `mvec` for the kernels emitted on this thread (`None`: the CPU,
/// `OLALA_MVEC_Y`).
#[cfg(test)]
pub fn mvec_y_override(y: Option<bool>) {
    mvec::Y_OVERRIDE.with(|c| c.set(y));
}

use super::calls::*;
use iced_x86::code_asm::*;
use iced_x86::IcedError;
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) type Res<T> = std::result::Result<T, String>;
pub(super) type R = std::result::Result<(), IcedError>;

/// Assemble the code `f` writes (VEX preferred).
pub(super) fn build(f: impl FnOnce(&mut CodeAssembler) -> R) -> Res<Vec<u8>> {
    let mut a = CodeAssembler::new(64).map_err(|e| e.to_string())?;
    a.set_prefer_vex(true);
    f(&mut a).map_err(|e| e.to_string())?;
    a.assemble(0).map_err(|e| e.to_string())
}

/// `--q4-sse42`: the Q4 micro-kernels in SSE4.2 only (`gemm_int8_sse42.rs`, one row per call).
static Q4_SSE42: AtomicBool = AtomicBool::new(false);
/// Select the SSE4.2 Q4 micro-kernel (`--q4-sse42`) for the Olala kernels emitted from now on.
pub fn set_q4_sse42(on: bool) {
    Q4_SSE42.store(on, Ordering::Relaxed);
}

pub(super) const ZMM: [AsmRegisterZmm; 16] = [
    zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11, zmm12, zmm13, zmm14,
    zmm15,
];
pub(super) const YMM: [AsmRegisterYmm; 16] = [
    ymm0, ymm1, ymm2, ymm3, ymm4, ymm5, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11, ymm12, ymm13, ymm14,
    ymm15,
];

// ---------------------------------------------------------------------------------------------------------------
// Frames and small helpers.

/// The frame of a kernel: `rbx`, `rbp`, `r12`–`r15` saved, `locals` bytes at `[rsp]` (16-aligned,
/// and `rsp` 16-aligned at every `call`).
pub(super) struct Frame {
    sub: i32,
}
pub(super) fn enter(a: &mut CodeAssembler, locals: usize) -> std::result::Result<Frame, IcedError> {
    for r in [rbx, rbp, r12, r13, r14, r15] {
        a.push(r)?;
    }
    // entry rsp ≡ 8 (mod 16), six pushes keep it ≡ 8: 8 more bytes align it.
    let sub = (locals.next_multiple_of(16) + 8) as i32;
    a.sub(rsp, sub)?;
    Ok(Frame { sub })
}
impl Frame {
    pub(super) fn leave(&self, a: &mut CodeAssembler) -> R {
        a.add(rsp, self.sub)?;
        for r in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        Ok(())
    }
}
/// [`enter`], then `rbx` = the call, `rbp` = the task.
pub(super) fn scalar_enter(
    a: &mut CodeAssembler,
    locals: usize,
) -> std::result::Result<Frame, IcedError> {
    let f = enter(a, locals)?;
    a.mov(rbx, rdi)?;
    a.mov(rbp, rsi)?;
    Ok(f)
}
/// `x = bf16 at m`, widened to f32.
pub(super) fn ldbf(a: &mut CodeAssembler, x: AsmRegisterXmm, m: AsmMemoryOperand) -> R {
    a.movzx(eax, word_ptr(m))?;
    a.shl(eax, 16)?;
    a.vmovd(x, eax)
}
/// `eax` = the f32 bits of `x` rounded to bf16 (nearest even), low half zero. Clobbers `r11d`.
fn round_eax(a: &mut CodeAssembler, x: AsmRegisterXmm) -> R {
    a.vmovd(eax, x)?;
    a.mov(r11d, eax)?;
    a.shr(r11d, 16)?;
    a.and(r11d, 1)?;
    a.lea(eax, dword_ptr(rax + r11 + 0x7fff))?;
    a.and(eax, 0xffff_0000u32 as i32)
}
/// Round `x` to bf16 in place.
pub(super) fn rbf(a: &mut CodeAssembler, x: AsmRegisterXmm) -> R {
    round_eax(a, x)?;
    a.vmovd(x, eax)
}
/// Store `x` rounded to bf16 at `m`.
pub(super) fn stbf(a: &mut CodeAssembler, x: AsmRegisterXmm, m: AsmMemoryOperand) -> R {
    round_eax(a, x)?;
    a.shr(eax, 16)?;
    a.mov(word_ptr(m), ax)
}
pub(super) fn fconst(a: &mut CodeAssembler, x: AsmRegisterXmm, v: f32) -> R {
    a.mov(eax, v.to_bits())?;
    a.vmovd(x, eax)
}
/// `x = −x` (the sign flipped, as `fneg`), through `t`.
pub(super) fn fneg(a: &mut CodeAssembler, x: AsmRegisterXmm, t: AsmRegisterXmm) -> R {
    a.mov(eax, 0x8000_0000u32)?;
    a.vmovd(t, eax)?;
    a.vxorps(x, x, t)
}
/// A field of the call (`rbx`).
pub(super) fn fld(off: usize) -> AsmMemoryOperand {
    qword_ptr(rbx + off as i32)
}
pub(super) fn fls(off: usize) -> AsmMemoryOperand {
    dword_ptr(rbx + off as i32)
}
/// `y = u32 v` in every lane (through `edx`).
pub(super) fn bcast(a: &mut CodeAssembler, y: AsmRegisterYmm, x: AsmRegisterXmm, v: u32) -> R {
    a.mov(edx, v)?;
    a.vmovd(x, edx)?;
    a.vpbroadcastd(y, x)
}
/// Round the f32 lanes of `v` to bf16 (nearest even), the result in the low 16 bits of each lane;
/// `ones` holds 1, `bias` 0x7fff in every lane, `t` a temporary.
pub(super) fn round_lanes_y(
    a: &mut CodeAssembler,
    v: AsmRegisterYmm,
    t: AsmRegisterYmm,
    ones: AsmRegisterYmm,
    bias: AsmRegisterYmm,
) -> R {
    a.vpsrld(t, v, 16u32)?;
    a.vpand(t, t, ones)?;
    a.vpaddd(v, v, bias)?;
    a.vpaddd(v, v, t)?;
    a.vpsrld(v, v, 16u32)
}
pub(super) fn round_lanes_x(
    a: &mut CodeAssembler,
    v: AsmRegisterXmm,
    t: AsmRegisterXmm,
    ones: AsmRegisterXmm,
    bias: AsmRegisterXmm,
) -> R {
    a.vpsrld(t, v, 16u32)?;
    a.vpand(t, t, ones)?;
    a.vpaddd(v, v, bias)?;
    a.vpaddd(v, v, t)?;
    a.vpsrld(v, v, 16u32)
}

// ---------------------------------------------------------------------------------------------------------------
// Subroutines: exp, log (the engine's), sincos (here), and what is built on them.

pub(super) struct Subs {
    exp: CodeLabel,
    log: CodeLabel,
    sincos: CodeLabel,
    used: [bool; 3],
}
impl Subs {
    pub(super) fn new(a: &mut CodeAssembler) -> Self {
        Subs {
            exp: a.create_label(),
            log: a.create_label(),
            sincos: a.create_label(),
            used: [false; 3],
        }
    }
    /// `xmm0 = exp(xmm0)` (tables in `rdi`).
    pub(super) fn exp(&mut self, a: &mut CodeAssembler) -> R {
        self.used[0] = true;
        a.call(self.exp)
    }
    pub(super) fn log(&mut self, a: &mut CodeAssembler) -> R {
        self.used[1] = true;
        a.call(self.log)
    }
    /// `xmm0, xmm1 = sin(xmm0), cos(xmm0)`.
    pub(super) fn sincos(&mut self, a: &mut CodeAssembler) -> R {
        self.used[2] = true;
        a.call(self.sincos)
    }
    /// `xmm0 = 1 / (1 + exp(−xmm0))`.
    pub(super) fn sigmoid(&mut self, a: &mut CodeAssembler) -> R {
        fneg(a, xmm0, xmm1)?;
        self.exp(a)?;
        fconst(a, xmm1, 1.0)?;
        a.vaddss(xmm0, xmm0, xmm1)?;
        a.vdivss(xmm0, xmm1, xmm0)
    }
    /// `xmm0 = xmm0 / (1 + exp(−xmm0))`; the input kept in `xmm7`.
    pub(super) fn silu(&mut self, a: &mut CodeAssembler) -> R {
        a.vmovaps(xmm7, xmm0)?;
        fneg(a, xmm0, xmm1)?;
        self.exp(a)?;
        fconst(a, xmm1, 1.0)?;
        a.vaddss(xmm0, xmm0, xmm1)?;
        a.vdivss(xmm0, xmm7, xmm0)
    }
    /// `xmm0 = softplus(xmm0)`: itself above 20, `exp` below −15, `log(1 + exp)` between.
    pub(super) fn softplus(&mut self, a: &mut CodeAssembler) -> R {
        let mut done = a.create_label();
        let mut low = a.create_label();
        fconst(a, xmm5, 20.0)?;
        a.vucomiss(xmm0, xmm5)?;
        a.ja(done)?;
        fconst(a, xmm5, -15.0)?;
        a.vucomiss(xmm0, xmm5)?;
        a.jb(low)?;
        self.exp(a)?;
        fconst(a, xmm1, 1.0)?;
        a.vaddss(xmm0, xmm0, xmm1)?;
        self.log(a)?;
        a.jmp(done)?;
        a.set_label(&mut low)?;
        self.exp(a)?;
        a.set_label(&mut done)?;
        a.nop()
    }
    /// `xmm0 = tanh(xmm0) = sign·(1 − e)/(1 + e)`, `e = exp(−2|x|)`; the input kept in `xmm7`.
    pub(super) fn tanh(&mut self, a: &mut CodeAssembler) -> R {
        let mut pos = a.create_label();
        a.vmovaps(xmm7, xmm0)?;
        a.mov(eax, 0x7fff_ffffu32)?;
        a.vmovd(xmm1, eax)?;
        a.vandps(xmm0, xmm0, xmm1)?;
        a.vaddss(xmm0, xmm0, xmm0)?;
        fneg(a, xmm0, xmm1)?;
        self.exp(a)?;
        fconst(a, xmm1, 1.0)?;
        a.vsubss(xmm5, xmm1, xmm0)?;
        a.vaddss(xmm0, xmm1, xmm0)?;
        a.vdivss(xmm0, xmm5, xmm0)?;
        // negative input (the sign bit, as `fcmp #0; mi`: −0 is not negative there)
        a.vxorps(xmm5, xmm5, xmm5)?;
        a.vucomiss(xmm7, xmm5)?;
        a.jae(pos)?;
        fneg(a, xmm0, xmm1)?;
        a.set_label(&mut pos)?;
        a.nop()
    }
    pub(super) fn bind(mut self, a: &mut CodeAssembler) -> R {
        use crate::jit::arch::x86::execution::math;
        if self.used[0] {
            a.set_label(&mut self.exp)?;
            math::exp_body(a, true)?;
        }
        if self.used[1] {
            a.set_label(&mut self.log)?;
            math::log_body(a, true)?;
        }
        if self.used[2] {
            a.set_label(&mut self.sincos)?;
            sincos_body(a)?;
        }
        Ok(())
    }
}

fn dconst(a: &mut CodeAssembler, x: AsmRegisterXmm, v: f64) -> R {
    a.mov(r11, v.to_bits())?;
    a.vmovq(x, r11)
}

/// `(xmm0) -> (xmm0 = sin, xmm1 = cos)`: `k = round(x·2/π)` (nearest even), `r = x − k·π/2`
/// (two-part π/2, f64, fused), the Taylor polynomials of sin (to r¹³) and cos (to r¹⁴) in f64
/// (fused), the quadrant `k mod 4`, one rounding to f32 each: the operations of `a64::sincos_body`.
/// Clobbers `rax`, `rcx`, `r11`, `xmm0`–`xmm6`. Ends with `ret`.
pub(super) fn sincos_body(a: &mut CodeAssembler) -> R {
    a.vcvtss2sd(xmm0, xmm0, xmm0)?;
    dconst(a, xmm1, std::f64::consts::FRAC_2_PI)?;
    a.vmulsd(xmm1, xmm0, xmm1)?;
    a.vroundsd(xmm1, xmm1, xmm1, 0)?;
    a.vcvttsd2si(rax, xmm1)?;
    let hi = f64::from_bits(std::f64::consts::FRAC_PI_2.to_bits() & !((1u64 << 20) - 1));
    let lo = std::f64::consts::FRAC_PI_2 - hi;
    dconst(a, xmm2, hi)?;
    a.vfnmadd231sd(xmm0, xmm1, xmm2)?;
    dconst(a, xmm2, lo)?;
    a.vfnmadd231sd(xmm0, xmm1, xmm2)?;
    a.vmulsd(xmm2, xmm0, xmm0)?;
    let sc = [
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5040.0,
        1.0 / 362880.0,
        -1.0 / 39916800.0,
        1.0 / 6227020800.0,
    ];
    dconst(a, xmm3, sc[5])?;
    for &c in sc[..5].iter().rev() {
        dconst(a, xmm4, c)?;
        a.vfmadd213sd(xmm3, xmm2, xmm4)?;
    }
    a.vmulsd(xmm3, xmm3, xmm2)?;
    a.vmulsd(xmm3, xmm3, xmm0)?;
    a.vaddsd(xmm3, xmm3, xmm0)?;
    let cc = [
        -0.5,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40320.0,
        -1.0 / 3628800.0,
        1.0 / 479001600.0,
        -1.0 / 87178291200.0,
    ];
    dconst(a, xmm5, cc[6])?;
    for &c in cc[..6].iter().rev() {
        dconst(a, xmm4, c)?;
        a.vfmadd213sd(xmm5, xmm2, xmm4)?;
    }
    dconst(a, xmm4, 1.0)?;
    a.vfmadd213sd(xmm5, xmm2, xmm4)?;
    let mut even = a.create_label();
    a.test(al, 1)?;
    a.je(even)?;
    a.vmovapd(xmm6, xmm3)?;
    a.vmovapd(xmm3, xmm5)?;
    a.vmovapd(xmm5, xmm6)?;
    a.set_label(&mut even)?;
    dconst(a, xmm4, -0.0)?;
    let mut sin_pos = a.create_label();
    a.test(al, 2)?;
    a.je(sin_pos)?;
    a.vxorpd(xmm3, xmm3, xmm4)?;
    a.set_label(&mut sin_pos)?;
    let mut cos_pos = a.create_label();
    a.mov(rcx, rax)?;
    a.shr(rcx, 1)?;
    a.xor(rcx, rax)?;
    a.test(cl, 1)?;
    a.je(cos_pos)?;
    a.vxorpd(xmm5, xmm5, xmm4)?;
    a.set_label(&mut cos_pos)?;
    a.vcvtsd2ss(xmm0, xmm0, xmm3)?;
    a.vcvtsd2ss(xmm1, xmm1, xmm5)?;
    a.ret()
}

// ---------------------------------------------------------------------------------------------------------------
// Linear layer: out[r][c] = Σ_k a[r][k]·w[c][k], f32 accumulation.

/// `(call: *const LinCall, task)`: the columns `16·task … 16·task + 15` (whole quads; `n` a
/// multiple of 4, `k` of 8), every row, by tiles of up to three rows × four columns (twelve `ymm`
/// accumulators of eight `k`), the four weight rows of a quad kept in L1 while the row tiles stream
/// past them. A row's bits do not depend on its tile. On AVX-512 (`avx512f` + `avx512bw`) the
/// accumulators are `zmm` (sixteen `k`, a masked step of eight for `k % 16 = 8`, folded to `ymm`
/// before the reduction); `OLALA_LIN_YMM=1` keeps the `ymm` kernel (witness).
pub fn linear(spec: LinSpec) -> Res<Vec<u8>> {
    let f = crate::core::isa::feature;
    let z = f("avx512f") && f("avx512bw") && std::env::var_os("OLALA_LIN_YMM").is_none();
    // `vdpbf16ps` on by default where `avx512bf16` exists (chosen 2026-11-20: 9900X `--q4` pp512
    // +4,4 %, bf16 +10,2 %, other bits); `OLALA_LIN_DP=0` = the widen + fma kernel.
    linear_dp(
        spec,
        z,
        z && f("avx512bf16") && std::env::var_os("OLALA_LIN_DP").map_or(true, |v| v != "0"),
    )
}

/// [`linear`] with the width chosen: `z` the `zmm` accumulators.
#[cfg_attr(not(test), allow(dead_code))]
pub fn linear_w(spec: LinSpec, z: bool) -> Res<Vec<u8>> {
    linear_dp(spec, z, false)
}

/// [`linear_w`]; `dp` (with `z`, bf16 activations and weights, `avx512bf16`): `vdpbf16ps` on 32 `k`
/// a step (pairs summed in the instruction: other bits than the widen + fma kernel), a masked step
/// for `k % 32`. On by default with `avx512bf16`; `OLALA_LIN_DP=0` turns it off.
pub fn linear_dp(spec: LinSpec, z: bool, dp: bool) -> Res<Vec<u8>> {
    linear_rb(spec, z, dp, lin_mr(), lin_pw(), lin_rb())
}

/// [`linear_dp`] with at most `mr` rows per tile on the `zmm` widen + fma kernel (1 to 6), the
/// weight quads widened to the stack for calls of at least `pw_min` rows (0: never).
/// The rows go by blocks of `rb` (0: one block): every quad of the task over a block before the
/// next block, so that the block's A stays in L2 across the task's quads instead of coming again
/// from L3 for each quad.
pub fn linear_rb(
    spec: LinSpec,
    z: bool,
    dp: bool,
    mr: usize,
    pw_min: usize,
    rb: usize,
) -> Res<Vec<u8>> {
    let rb = if rb == 0 {
        i32::MAX as usize
    } else {
        rb.min(i32::MAX as usize)
    };
    let dp = dp && z && !spec.a_f32 && !spec.w_f32;
    // Rows per tile: up to 6 on the `zmm` widen + fma kernel (`OLALA_LIN_MR`, 1 to 6; 3 the old
    // tiles), 3 otherwise. Rows 3..5 hold their accumulators in zmm16..27 and their A in
    // zmm28..30; their A pointers are rdx, rdi, rbp (rdi saved on the stack, the bound of the
    // whole groups of k read from the stack). Same bits: a row's sums and their reduction do
    // not depend on its tile.
    let mrmax = if z && !dp { mr.clamp(1, 6) } else { 3 };
    // Calls of at least `OLALA_LIN_PW` rows (default 0: never) on the zmm bf16 kernel widen the
    // quad's four weight rows once into f32 on the stack (16 k of the four columns per 256
    // bytes), and the row tiles read them from there: no widening of W per tile. Same products,
    // same order: same bits.
    let pw = z && !dp && !spec.a_f32 && !spec.w_f32 && pw_min > 0;
    if spec.a_f32 && !spec.w_f32 {
        return Err("olala x86 linear: f32 activations need f32 weights".into());
    }
    let (asz, wsz) = (
        if spec.a_f32 { 4u32 } else { 2 },
        if spec.w_f32 { 4u32 } else { 2 },
    );
    let osz: u32 = if spec.out == LinOut::F32 { 4 } else { 2 };
    let wscale = wsz / asz;
    build(|a| {
        let mut exit = a.create_label();
        let mut quad = a.create_label();
        let mut row_loop = a.create_label();
        let mut row_next = a.create_label();
        for r in [rbx, rbp, r12, r13, r14, r15, rdi] {
            a.push(r)?;
        }
        // Frame: [rsp] the end of the whole groups of sixteen k (bytes of A), for the zmm kernel;
        // [rsp + 8] rdi; [rsp + 16] the rsp to restore; [rsp + 24] 1 when the quads are
        // widened to the stack; [rsp + 32] the end of the block of rows; [rsp + 40] its
        // first row; [rsp + 48] the task's first column; [rsp + 64 …] the widened
        // quad (with `pw`).
        a.mov(rdx, rsp)?;
        if pw {
            a.mov(rcx, qword_ptr(rdi + LinCall::K as i32))?;
            a.add(rcx, 15)?;
            a.shr(rcx, 4)?;
            a.shl(rcx, 8)?;
            a.sub(rsp, rcx)?;
            a.and(rsp, -64)?;
        }
        a.sub(rsp, 64)?;
        a.mov(qword_ptr(rsp + 16), rdx)?;
        a.mov(qword_ptr(rsp + 8), rdi)?;
        a.mov(qword_ptr(rsp + 24), 0)?;
        a.mov(rbx, rsi)?;
        a.shl(rbx, 4)?;
        a.mov(r15, qword_ptr(rdi + LinCall::N as i32))?;
        a.cmp(r15, rbx)?;
        a.jbe(exit)?;
        a.lea(rdx, qword_ptr(rbx + 16))?;
        a.cmp(r15, rdx)?;
        a.cmova(r15, rdx)?;
        a.mov(qword_ptr(rsp + 48), rbx)?;
        a.mov(qword_ptr(rsp + 40), 0)?;
        a.mov(rdx, qword_ptr(rdi + LinCall::M as i32))?;
        a.mov(rcx, rb as u64)?;
        a.cmp(rdx, rcx)?;
        a.cmova(rdx, rcx)?;
        a.mov(qword_ptr(rsp + 32), rdx)?;
        a.cmp(qword_ptr(rdi + LinCall::M as i32), 0)?;
        a.je(exit)?;
        if pw {
            let mut few = a.create_label();
            a.cmp(qword_ptr(rdi + LinCall::M as i32), pw_min as i32)?;
            a.jb(few)?;
            a.mov(qword_ptr(rsp + 24), 1)?;
            a.set_label(&mut few)?;
        }
        a.mov(rax, qword_ptr(rdi + LinCall::K as i32))?;
        a.shr(rax, 3)?;
        a.je(exit)?;
        a.shl(rax, 3 + asz.trailing_zeros())?;
        a.mov(rdx, rax)?;
        a.and(rdx, -(16 * asz as i32))?;
        a.mov(qword_ptr(rsp), rdx)?;
        if z {
            a.mov(edx, 0xff)?;
            a.kmovw(k1, edx)?;
        }
        if dp {
            // k2: the k % 32 values of the last step (bf16 elements).
            a.mov(rdx, qword_ptr(rdi + LinCall::K as i32))?;
            a.and(edx, 31)?;
            a.mov(ecx, -1i32)?;
            a.bzhi(ecx, ecx, edx)?;
            a.kmovd(k2, ecx)?;
        }
        let aregs = [r11, r12, r13, rdx, rdi, rbp];
        let wregs = [rsi, r8, r9, r10];
        a.set_label(&mut quad)?;
        a.mov(rdx, qword_ptr(rdi + LinCall::K as i32))?;
        a.shl(rdx, wsz.trailing_zeros())?;
        a.mov(rsi, rbx)?;
        a.imul_2(rsi, rdx)?;
        a.add(rsi, qword_ptr(rdi + LinCall::W as i32))?;
        a.lea(r8, qword_ptr(rsi + rdx))?;
        a.lea(r9, qword_ptr(r8 + rdx))?;
        a.lea(r10, qword_ptr(r9 + rdx))?;
        if pw {
            // Widen the quad: f32 of k = 16·s + l, column j at [rsp + 64 + 256·s + 64·j + 4·l]; the
            // last step of eight k (k % 16 = 8) with zeros above, as the masked loads
            // give them.
            let (mut nopw, mut body, mut test, mut done) = (
                a.create_label(),
                a.create_label(),
                a.create_label(),
                a.create_label(),
            );
            a.cmp(qword_ptr(rsp + 24), 0)?;
            a.je(nopw)?;
            a.xor(ecx, ecx)?;
            let widen = |a: &mut CodeAssembler, masked: bool| -> R {
                for j in 0..4 {
                    let d = if masked { zmm15.k1().z() } else { zmm15 };
                    a.vpmovzxwd(d, ymmword_ptr(wregs[j] + rcx))?;
                    a.vpslld(zmm15, zmm15, 16u32)?;
                    a.vmovaps(zmmword_ptr(rsp + rcx * 8 + 64 + 64 * j as i32), zmm15)?;
                }
                Ok(())
            };
            a.jmp(test)?;
            a.set_label(&mut body)?;
            widen(a, false)?;
            a.add(rcx, 32)?;
            a.set_label(&mut test)?;
            a.cmp(rcx, qword_ptr(rsp))?;
            a.jb(body)?;
            a.cmp(rcx, rax)?;
            a.jae(done)?;
            widen(a, true)?;
            a.set_label(&mut done)?;
            a.lea(rsi, qword_ptr(rsp + 64))?;
            a.set_label(&mut nopw)?;
        }
        a.mov(r14, qword_ptr(rsp + 40))?;
        a.set_label(&mut row_loop)?;
        let mut tiles: Vec<CodeLabel> = (0..mrmax).map(|_| a.create_label()).collect();
        a.mov(rdx, qword_ptr(rsp + 32))?;
        a.sub(rdx, r14)?;
        for mr in (2..=mrmax).rev() {
            a.cmp(rdx, mr as i32)?;
            a.jae(tiles[mr - 1])?;
        }
        a.jmp(tiles[0])?;
        // Rows 0..2: ymm/zmm 0..11; rows 3..5 (zmm kernel only): zmm16..27, moved to ymm0..3 for
        // their reduction.
        let acc = |i: usize, j: usize| YMM[4 * i + j];
        let racc = |i: usize, j: usize| if i < 3 { YMM[4 * i + j] } else { YMM[j] };
        for mr in 1..=mrmax {
            a.set_label(&mut tiles[mr - 1])?;
            a.mov(rbp, qword_ptr(rdi + LinCall::LDA as i32))?;
            a.shl(rbp, asz.trailing_zeros())?;
            a.mov(r11, r14)?;
            a.imul_2(r11, rbp)?;
            a.add(r11, qword_ptr(rdi + LinCall::A as i32))?;
            for i in 1..mr.min(5) {
                a.lea(aregs[i], qword_ptr(aregs[i - 1] + rbp))?;
            }
            if mr == 6 {
                a.lea(rbp, qword_ptr(rdi + rbp))?;
            }
            for i in 0..mr {
                for j in 0..4 {
                    if i < 3 {
                        a.vxorps(acc(i, j), acc(i, j), acc(i, j))?;
                    } else {
                        a.vpxord(
                            ZH[4 * (i - 3) + j],
                            ZH[4 * (i - 3) + j],
                            ZH[4 * (i - 3) + j],
                        )?;
                    }
                }
            }
            a.xor(ecx, ecx)?;
            if dp {
                let zacc = |i: usize, j: usize| ZMM[4 * i + j];
                // rdx: the end of the whole groups of 32 k (bytes of A).
                a.mov(rdx, rax)?;
                a.and(rdx, -64i32)?;
                let (mut body, mut test, mut done) =
                    (a.create_label(), a.create_label(), a.create_label());
                let step = |a: &mut CodeAssembler, masked: bool| -> R {
                    for i in 0..mr {
                        let y = ZMM[12 + i];
                        if masked {
                            a.vmovdqu16(y.k2().z(), zmmword_ptr(aregs[i] + rcx))?;
                        } else {
                            a.vmovdqu16(y, zmmword_ptr(aregs[i] + rcx))?;
                        }
                    }
                    for j in 0..4 {
                        if masked {
                            a.vmovdqu16(zmm15.k2().z(), zmmword_ptr(wregs[j] + rcx))?;
                        } else {
                            a.vmovdqu16(zmm15, zmmword_ptr(wregs[j] + rcx))?;
                        }
                        for i in 0..mr {
                            a.vdpbf16ps(zacc(i, j), ZMM[12 + i], zmm15)?;
                        }
                    }
                    Ok(())
                };
                a.jmp(test)?;
                a.set_label(&mut body)?;
                step(a, false)?;
                a.add(rcx, 64)?;
                a.set_label(&mut test)?;
                a.cmp(rcx, rdx)?;
                a.jb(body)?;
                a.cmp(rcx, rax)?;
                a.jae(done)?;
                step(a, true)?;
                a.set_label(&mut done)?;
                for i in 0..mr {
                    for j in 0..4 {
                        a.vextractf64x4(ymm12, zacc(i, j), 1)?;
                        a.vaddps(acc(i, j), acc(i, j), ymm12)?;
                    }
                }
            } else if z {
                let zacc = |i: usize, j: usize| {
                    if i < 3 {
                        ZMM[4 * i + j]
                    } else {
                        ZH[4 * (i - 3) + j]
                    }
                };
                let zar = |i: usize| if i < 3 { ZMM[12 + i] } else { ZH[12 + i - 3] };
                let step = |a: &mut CodeAssembler, masked: bool, pwl: bool| -> R {
                    for i in 0..mr {
                        let y = zar(i);
                        let d = if masked { y.k1().z() } else { y };
                        if spec.a_f32 {
                            a.vmovups(d, zmmword_ptr(aregs[i] + rcx))?;
                        } else {
                            a.vpmovzxwd(d, ymmword_ptr(aregs[i] + rcx))?;
                            a.vpslld(y, y, 16u32)?;
                        }
                    }
                    for j in 0..4 {
                        let d = if masked { zmm15.k1().z() } else { zmm15 };
                        if pwl {
                            a.vmovaps(zmm15, zmmword_ptr(rsi + rcx * 8 + 64 * j as i32))?;
                        } else if spec.w_f32 {
                            a.vmovups(d, zmmword_ptr(wregs[j] + rcx * wscale))?;
                        } else {
                            a.vpmovzxwd(d, ymmword_ptr(wregs[j] + rcx))?;
                            a.vpslld(zmm15, zmm15, 16u32)?;
                        }
                        for i in 0..mr {
                            a.vfmadd231ps(zacc(i, j), zar(i), zmm15)?;
                        }
                    }
                    Ok(())
                };
                // (The VEX vxorps above cleared the whole zmm accumulators.)
                let kloop = |a: &mut CodeAssembler, pwl: bool, end: CodeLabel| -> R {
                    let (mut body, mut test) = (a.create_label(), a.create_label());
                    a.jmp(test)?;
                    a.set_label(&mut body)?;
                    step(a, false, pwl)?;
                    a.add(rcx, (16 * asz) as i32)?;
                    a.set_label(&mut test)?;
                    a.cmp(rcx, qword_ptr(rsp))?;
                    a.jb(body)?;
                    a.cmp(rcx, rax)?;
                    a.jae(end)?;
                    step(a, true, pwl)
                };
                let mut done = a.create_label();
                if pw {
                    let mut plain = a.create_label();
                    a.cmp(qword_ptr(rsp + 24), 0)?;
                    a.je(plain)?;
                    kloop(a, true, done)?;
                    a.jmp(done)?;
                    a.set_label(&mut plain)?;
                }
                kloop(a, false, done)?;
                a.set_label(&mut done)?;
                if mr >= 5 {
                    a.mov(rdi, qword_ptr(rsp + 8))?;
                }
                for i in 0..mr {
                    for j in 0..4 {
                        a.vextractf64x4(ymm12, zacc(i, j), 1)?;
                        if i < 3 {
                            a.vaddps(acc(i, j), acc(i, j), ymm12)?;
                        } else {
                            // EVEX (ymm16+): the assembler prefers VEX.
                            a.set_prefer_vex(false);
                            a.vaddps(YH[4 * (i - 3) + j], YH[4 * (i - 3) + j], ymm12)?;
                            a.set_prefer_vex(true);
                        }
                    }
                }
            } else {
                let mut kloop = a.create_label();
                a.set_label(&mut kloop)?;
                for i in 0..mr {
                    let y = YMM[12 + i];
                    if spec.a_f32 {
                        a.vmovups(y, ymmword_ptr(aregs[i] + rcx))?;
                    } else {
                        a.vpmovzxwd(y, xmmword_ptr(aregs[i] + rcx))?;
                        a.vpslld(y, y, 16u32)?;
                    }
                }
                for j in 0..4 {
                    if spec.w_f32 {
                        a.vmovups(ymm15, ymmword_ptr(wregs[j] + rcx * wscale))?;
                    } else {
                        a.vpmovzxwd(ymm15, xmmword_ptr(wregs[j] + rcx))?;
                        a.vpslld(ymm15, ymm15, 16u32)?;
                    }
                    for i in 0..mr {
                        a.vfmadd231ps(acc(i, j), YMM[12 + i], ymm15)?;
                    }
                }
                a.add(rcx, (8 * asz) as i32)?;
                a.cmp(rcx, rax)?;
                a.jb(kloop)?;
            }
            if spec.out != LinOut::F32 {
                bcast(a, ymm14, xmm14, 1)?;
                bcast(a, ymm15, xmm15, 0x7fff)?;
            }
            for i in 0..mr {
                if i >= 3 {
                    a.set_prefer_vex(false);
                    for j in 0..4 {
                        a.vmovaps(YMM[j], YH[4 * (i - 3) + j])?;
                    }
                    a.set_prefer_vex(true);
                }
                a.vhaddps(ymm12, racc(i, 0), racc(i, 1))?;
                a.vhaddps(ymm13, racc(i, 2), racc(i, 3))?;
                a.vhaddps(ymm12, ymm12, ymm13)?;
                a.vextractf128(xmm13, ymm12, 1)?;
                a.vaddps(xmm12, xmm12, xmm13)?;
                a.mov(rdx, qword_ptr(rdi + LinCall::LDO as i32))?;
                a.shl(rdx, osz.trailing_zeros())?;
                a.lea(rbp, qword_ptr(r14 + i as i32))?;
                a.imul_2(rdx, rbp)?;
                a.add(rdx, qword_ptr(rdi + LinCall::OUT as i32))?;
                match spec.out {
                    LinOut::F32 => a.vmovups(xmmword_ptr(rdx + rbx * 4), xmm12)?,
                    LinOut::Bf16 | LinOut::Bf16Relu2 => {
                        round_lanes_x(a, xmm12, xmm13, xmm14, xmm15)?;
                        if spec.out == LinOut::Bf16Relu2 {
                            a.vpslld(xmm12, xmm12, 16u32)?;
                            a.vxorps(xmm13, xmm13, xmm13)?;
                            a.vmaxps(xmm12, xmm12, xmm13)?;
                            a.vmulps(xmm12, xmm12, xmm12)?;
                            round_lanes_x(a, xmm12, xmm13, xmm14, xmm15)?;
                        }
                        a.vpackusdw(xmm12, xmm12, xmm12)?;
                        a.vmovq(qword_ptr(rdx + rbx * 2), xmm12)?;
                    }
                }
            }
            a.add(r14, mr as i32)?;
            a.jmp(row_next)?;
        }
        a.set_label(&mut row_next)?;
        a.cmp(r14, qword_ptr(rsp + 32))?;
        a.jb(row_loop)?;
        a.add(rbx, 4)?;
        a.cmp(rbx, r15)?;
        a.jb(quad)?;
        // The next block of rows, from the task's first quad.
        a.mov(rdx, qword_ptr(rsp + 32))?;
        a.cmp(rdx, qword_ptr(rdi + LinCall::M as i32))?;
        a.jae(exit)?;
        a.mov(qword_ptr(rsp + 40), rdx)?;
        a.mov(rcx, rb as u64)?;
        a.add(rdx, rcx)?;
        a.cmp(rdx, qword_ptr(rdi + LinCall::M as i32))?;
        a.cmova(rdx, qword_ptr(rdi + LinCall::M as i32))?;
        a.mov(qword_ptr(rsp + 32), rdx)?;
        a.mov(rbx, qword_ptr(rsp + 48))?;
        a.jmp(quad)?;
        a.set_label(&mut exit)?;
        a.mov(rsp, qword_ptr(rsp + 16))?;
        for r in [rdi, r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        a.vzeroupper()?;
        a.ret()
    })
}

/// Fewest rows of a call whose weight quads [`linear`] widens once to the stack (`OLALA_LIN_PW`,
/// default 0: never). Ryzen 9 9900X, 12 threads, `--q4`: 16 rows was 1.4 % slower in prefill than
/// never (767.1 against 756.3 with blocks of 48).
fn lin_pw() -> usize {
    std::env::var("OLALA_LIN_PW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// Rows per block of [`linear`] (`OLALA_LIN_RB`, default 48; 0: all rows in one block).
fn lin_rb() -> usize {
    std::env::var("OLALA_LIN_RB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(48)
}

/// Rows per tile of the `zmm` [`linear`] (`OLALA_LIN_MR`, 1 to 6, default 6).
fn lin_mr() -> usize {
    std::env::var("OLALA_LIN_MR")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6)
        .clamp(1, 6)
}

const ZH: [AsmRegisterZmm; 16] = [
    zmm16, zmm17, zmm18, zmm19, zmm20, zmm21, zmm22, zmm23, zmm24, zmm25, zmm26, zmm27, zmm28,
    zmm29, zmm30, zmm31,
];
const YH: [AsmRegisterYmm; 16] = [
    ymm16, ymm17, ymm18, ymm19, ymm20, ymm21, ymm22, ymm23, ymm24, ymm25, ymm26, ymm27, ymm28,
    ymm29, ymm30, ymm31,
];

// ---------------------------------------------------------------------------------------------------------------
// 4-bit weights (`--q4`): the engine's quantizing node and Q4 micro-kernels, driven here.

/// The engine's int8 quantizing node for rows of `k` bf16 (`execution/int8.rs`, AVX2): `(call:
/// *const PackCall, row)`. x86 layout: per group of 32 the f32 scale then the int32 sum of the
/// codes.
pub fn quantize(k: usize) -> Res<Vec<u8>> {
    crate::jit::arch::x86::execution::int8::quantize(k)
        .map(|g| g.bytes)
        .map_err(|e| e.0)
}

/// The engine's Q4 micro-kernel for `mr` rows (1..4), `k` values, bf16 out `ldo_bytes` apart: `(a:
/// *const u8, w_block: *const u8, c: *mut u8)`. The machine's kernel (`gemm_int8.rs`: `zmm` AVX-512
/// VNNI up to 8 rows, `ymm` AVX-VNNI or AVX2 up to 2; `gemm_int8_sse42.rs` with `--q4-sse42`, 1
/// row); more rows than it takes are one call per sub-tile from a small wrapper (the sub-kernels'
/// bytes copied in after it).
pub fn q4_micro(mr: usize, k: usize, ldo_bytes: usize) -> Res<Vec<u8>> {
    use crate::jit::arch::x86::{gemm_int8, gemm_int8_sse42};
    use crate::jit::emit::{AFormat, KernelOptions, MicroKernelSpec, NeonOptions};
    let sse = Q4_SSE42.load(Ordering::Relaxed);
    let max = if sse {
        gemm_int8_sse42::MAX_ROWS
    } else {
        gemm_int8::max_rows()
    };
    let one = |rows: usize| -> Res<Vec<u8>> {
        let spec = MicroKernelSpec {
            mr: rows,
            nr: crate::jit::ir::ROWS_INTERLEAVED,
            k_pairs: k / 2,
            k_odd: false,
            lda_bytes: crate::jit::int8::a_row_bytes(k),
            a_fmt: AFormat::Bf16,
            ldc_bytes: ldo_bytes,
            n_tail: 16,
            out_bf16: true,
            opts: KernelOptions {
                neon: NeonOptions {
                    w_int8: true,
                    w_q4: true,
                    w_sse42: sse,
                    ..Default::default()
                },
                ..Default::default()
            },
            k_dynamic: false,
        };
        if sse {
            gemm_int8_sse42::check(&spec)
                .map_err(|d| format!("q4 micro-kernel {rows} rows, k {k}: {d}"))?;
            gemm_int8_sse42::emit(&spec).map_err(|e| e.to_string())
        } else {
            gemm_int8::check(&spec)
                .map_err(|d| format!("q4 micro-kernel {rows} rows, k {k}: {d}"))?;
            gemm_int8::emit(&spec).map_err(|e| e.to_string())
        }
    };
    if mr <= max {
        return one(mr);
    }
    let lda = crate::jit::int8::a_row_bytes(k);
    let full = one(max)?;
    let tail = if mr % max != 0 {
        Some(one(mr % max)?)
    } else {
        None
    };
    build(|a| {
        let mut lfull = a.create_label();
        let mut ltail = a.create_label();
        for r in [rbx, r12, r13] {
            a.push(r)?;
        }
        a.mov(rbx, rdi)?;
        a.mov(r12, rsi)?;
        a.mov(r13, rdx)?;
        let mut s = 0;
        while s < mr {
            let q = max.min(mr - s);
            a.lea(rdi, qword_ptr(rbx + (s * lda) as i32))?;
            a.mov(rsi, r12)?;
            a.lea(rdx, qword_ptr(r13 + (s * ldo_bytes) as i32))?;
            a.call(if q == max { lfull } else { ltail })?;
            s += q;
        }
        for r in [r13, r12, rbx] {
            a.pop(r)?;
        }
        a.ret()?;
        a.set_label(&mut lfull)?;
        a.db(&full)?;
        if let Some(t) = &tail {
            a.set_label(&mut ltail)?;
            a.db(t)?;
        }
        Ok(())
    })
}

/// Rows per tile of [`qlin`] and the fewest rows `m` of a call that takes it (fewer: tiles of at
/// most 4): `OLALA_Q4_TILE` (1 to 8; default 8 with the engine's `zmm` Q4 kernel, else 4),
/// `OLALA_Q4_TILE_MIN` (default 64: the dense projections, not the experts' slices).
pub fn q4_tile() -> (usize, usize) {
    let def = if crate::jit::arch::x86::gemm_int8::zmm() && !Q4_SSE42.load(Ordering::Relaxed) {
        8
    } else {
        4
    };
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    (
        env("OLALA_Q4_TILE")
            .filter(|r| (1..=8).contains(r))
            .unwrap_or(def),
        env("OLALA_Q4_TILE_MIN").unwrap_or(64).min(1 << 30),
    )
}

/// `(call: *const QLinCall, task)`: the R16 block `task` of the weights (columns `16·task … 16·task
/// + 15`) against every row, by tiles of up to [`q4_tile`] rows, each one call of `kern[mr − 1]`.
/// With `relu2`, every tile written is then turned in place into `bf16(relu(x)²)` (`x` the bf16 the
/// micro-kernel stored).
pub fn qlin(relu2: bool) -> Res<Vec<u8>> {
    build(|a| {
        let f = scalar_enter(a, 16)?;
        let mut exit = a.create_label();
        let mut top = a.create_label();
        // r12 rows left, r13 a, r14 the weight block, r15 out, rbp the tile's rows; [rsp] the tile.
        a.mov(r12, fld(QLinCall::M))?;
        a.test(r12, r12)?;
        a.je(exit)?;
        let (tile, min) = q4_tile();
        a.mov(eax, 4.min(tile) as u32)?;
        a.mov(ecx, tile as u32)?;
        a.cmp(r12, min as i32)?;
        a.cmovae(eax, ecx)?;
        a.mov(qword_ptr(rsp), rax)?;
        a.mov(r14, fld(QLinCall::WBLOCK))?;
        a.imul_2(r14, rbp)?;
        a.add(r14, fld(QLinCall::W))?;
        a.mov(r15, rbp)?;
        a.shl(r15, 5)?;
        a.add(r15, fld(QLinCall::OUT))?;
        a.mov(r13, fld(QLinCall::A))?;
        a.set_label(&mut top)?;
        a.mov(rbp, r12)?;
        a.mov(rax, qword_ptr(rsp))?;
        a.cmp(rbp, rax)?;
        a.cmova(rbp, rax)?;
        a.mov(rax, qword_ptr(rbx + rbp * 8 + (QLinCall::KERN as i32 - 8)))?;
        a.mov(rdi, r13)?;
        a.mov(rsi, r14)?;
        a.mov(rdx, r15)?;
        a.call(rax)?;
        if relu2 {
            let mut rows = a.create_label();
            bcast(a, ymm14, xmm14, 1)?;
            bcast(a, ymm15, xmm15, 0x7fff)?;
            a.vxorps(ymm7, ymm7, ymm7)?;
            a.mov(r8, r15)?;
            a.mov(r9, rbp)?;
            a.set_label(&mut rows)?;
            for (y, off) in [(ymm0, 0), (ymm1, 16)] {
                a.vpmovzxwd(y, xmmword_ptr(r8 + off))?;
                a.vpslld(y, y, 16u32)?;
                a.vmaxps(y, y, ymm7)?;
                a.vmulps(y, y, y)?;
                round_lanes_y(a, y, ymm2, ymm14, ymm15)?;
            }
            a.vpackusdw(ymm0, ymm0, ymm1)?;
            a.vpermq(ymm0, ymm0, 0xd8)?;
            a.vmovdqu(ymmword_ptr(r8), ymm0)?;
            a.add(r8, fld(QLinCall::LDO))?;
            a.dec(r9)?;
            a.jne(rows)?;
            a.vzeroupper()?;
        }
        a.mov(rax, fld(QLinCall::LDA))?;
        a.imul_2(rax, rbp)?;
        a.add(r13, rax)?;
        a.mov(rax, fld(QLinCall::LDO))?;
        a.imul_2(rax, rbp)?;
        a.add(r15, rax)?;
        a.sub(r12, rbp)?;
        a.jne(top)?;
        a.set_label(&mut exit)?;
        f.leave(a)?;
        a.ret()
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Small f32 product: C[i][j] = β·C[i][j] + rs[i]·Σ_k A[i·ars + k·aks]·sk[k]·B[k·ldb + j]; m % 4 ==
// 0, n % 16 == 0.

/// The Q·Kᵀ of the decode: [`nn`] (the AArch64 one adds a prefetch).
pub fn nn_dec(spec: NnSpec) -> Res<Vec<u8>> {
    nn(spec)
}

/// `(call: *const NnCall, _)`: the whole product, `k` in order, each term `acc + B·(a·sk)` fused as
/// on AArch64. On AVX-512 (`avx512f`) tiles of 4 rows × 32 columns on `zmm` ([`nn_z`], same bits);
/// `OLALA_NN_YMM=1` keeps the `ymm` kernel (tiles of 4 × 16, [`nn_y`], what an AVX2-only host
/// runs).
pub fn nn(spec: NnSpec) -> Res<Vec<u8>> {
    if crate::core::isa::feature("avx512f") && std::env::var_os("OLALA_NN_YMM").is_none() {
        nn_z(spec)
    } else {
        nn_y(spec)
    }
}

/// [`nn`] on `ymm`: the whole product, tiles of 4 rows × 16 columns (eight `ymm` accumulators), `k`
/// in order, each term `acc + B·(a·sk)` fused as on AArch64.
fn nn_y(spec: NnSpec) -> Res<Vec<u8>> {
    let bsz: u32 = if spec.b_i8 {
        1
    } else if spec.b_bf16 {
        2
    } else {
        4
    };
    build(|a| {
        let mut exit = a.create_label();
        let mut ib_loop = a.create_label();
        let mut jb_loop = a.create_label();
        let mut kloop = a.create_label();
        for r in [rbx, rbp, r12, r13, r14, r15] {
            a.push(r)?;
        }
        a.mov(r8, qword_ptr(rdi + NnCall::M as i32))?;
        a.mov(r9, qword_ptr(rdi + NnCall::N as i32))?;
        a.mov(r10, qword_ptr(rdi + NnCall::K as i32))?;
        for r in [r8, r9, r10] {
            a.test(r, r)?;
            a.je(exit)?;
        }
        a.mov(r11, qword_ptr(rdi + NnCall::ARS as i32))?;
        a.shl(r11, 2)?;
        a.mov(r12, qword_ptr(rdi + NnCall::AKS as i32))?;
        a.shl(r12, 2)?;
        a.mov(r13, qword_ptr(rdi + NnCall::LDB as i32))?;
        a.shl(r13, bsz.trailing_zeros())?;
        a.mov(r14, qword_ptr(rdi + NnCall::LDC as i32))?;
        a.shl(r14, 2)?;
        a.xor(ebx, ebx)?;
        a.set_label(&mut ib_loop)?;
        a.xor(ebp, ebp)?;
        a.set_label(&mut jb_loop)?;
        if spec.acc {
            for i in 0..4usize {
                a.lea(rcx, qword_ptr(rbx + i as i32))?;
                a.imul_2(rcx, r14)?;
                a.add(rcx, qword_ptr(rdi + NnCall::C as i32))?;
                a.lea(rcx, qword_ptr(rcx + rbp * 4))?;
                a.vmovups(YMM[2 * i], ymmword_ptr(rcx))?;
                a.vmovups(YMM[2 * i + 1], ymmword_ptr(rcx + 32))?;
            }
        } else {
            for y in &YMM[..8] {
                a.vxorps(*y, *y, *y)?;
            }
        }
        a.mov(rax, rbx)?;
        a.imul_2(rax, r11)?;
        a.add(rax, qword_ptr(rdi + NnCall::A as i32))?;
        a.lea(rdx, qword_ptr(r11 + r11 * 2))?;
        a.add(rdx, rax)?;
        a.mov(rsi, rbp)?;
        a.shl(rsi, bsz.trailing_zeros())?;
        a.add(rsi, qword_ptr(rdi + NnCall::B as i32))?;
        if spec.sk {
            a.mov(r15, qword_ptr(rdi + NnCall::SK as i32))?;
        }
        a.mov(rcx, r10)?;
        a.set_label(&mut kloop)?;
        if spec.b_i8 {
            a.vpmovsxbd(ymm8, qword_ptr(rsi))?;
            a.vpmovsxbd(ymm9, qword_ptr(rsi + 8))?;
            a.vcvtdq2ps(ymm8, ymm8)?;
            a.vcvtdq2ps(ymm9, ymm9)?;
        } else if spec.b_bf16 {
            a.vpmovzxwd(ymm8, xmmword_ptr(rsi))?;
            a.vpmovzxwd(ymm9, xmmword_ptr(rsi + 16))?;
            a.vpslld(ymm8, ymm8, 16u32)?;
            a.vpslld(ymm9, ymm9, 16u32)?;
        } else {
            a.vmovups(ymm8, ymmword_ptr(rsi))?;
            a.vmovups(ymm9, ymmword_ptr(rsi + 32))?;
        }
        a.add(rsi, r13)?;
        if spec.sk {
            a.vbroadcastss(ymm11, dword_ptr(r15))?;
            a.add(r15, 4)?;
        }
        let arow = [
            dword_ptr(rax),
            dword_ptr(rax + r11),
            dword_ptr(rax + r11 * 2),
            dword_ptr(rdx),
        ];
        for (i, m) in arow.into_iter().enumerate() {
            a.vbroadcastss(ymm10, m)?;
            if spec.sk {
                a.vmulps(ymm10, ymm10, ymm11)?;
            }
            a.vfmadd231ps(YMM[2 * i], ymm8, ymm10)?;
            a.vfmadd231ps(YMM[2 * i + 1], ymm9, ymm10)?;
        }
        a.add(rax, r12)?;
        a.add(rdx, r12)?;
        a.dec(rcx)?;
        a.jne(kloop)?;
        for i in 0..4usize {
            a.lea(rcx, qword_ptr(rbx + i as i32))?;
            a.imul_2(rcx, r14)?;
            a.add(rcx, qword_ptr(rdi + NnCall::C as i32))?;
            a.lea(rcx, qword_ptr(rcx + rbp * 4))?;
            if spec.cs {
                a.mov(rax, qword_ptr(rdi + NnCall::RS as i32))?;
                a.vmulps(YMM[2 * i], YMM[2 * i], ymmword_ptr(rax + rbp * 4))?;
                a.vmulps(
                    YMM[2 * i + 1],
                    YMM[2 * i + 1],
                    ymmword_ptr(rax + rbp * 4 + 32),
                )?;
            }
            if spec.rs {
                a.mov(rax, qword_ptr(rdi + NnCall::RS as i32))?;
                a.lea(rdx, qword_ptr(rbx + i as i32))?;
                a.vbroadcastss(ymm10, dword_ptr(rax + rdx * 4))?;
                a.vmulps(YMM[2 * i], YMM[2 * i], ymm10)?;
                a.vmulps(YMM[2 * i + 1], YMM[2 * i + 1], ymm10)?;
            }
            if spec.beta {
                a.vbroadcastss(ymm10, dword_ptr(rdi + NnCall::BETA as i32))?;
                for j in 0..2usize {
                    a.vmovups(ymm11, ymmword_ptr(rcx + 32 * j as i32))?;
                    a.vfmadd231ps(YMM[2 * i + j], ymm11, ymm10)?;
                }
            }
            for j in 0..2usize {
                a.vmovups(ymmword_ptr(rcx + 32 * j as i32), YMM[2 * i + j])?;
            }
        }
        a.add(rbp, 16)?;
        a.cmp(rbp, r9)?;
        a.jb(jb_loop)?;
        a.add(rbx, 4)?;
        a.cmp(rbx, r8)?;
        a.jb(ib_loop)?;
        a.set_label(&mut exit)?;
        for r in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        a.vzeroupper()?;
        a.ret()
    })
}

/// [`nn`] on `zmm`: tiles of 8 rows × 32 columns (sixteen `zmm` accumulators: the FMA latency no
/// longer bounds the loop), the last rows (m % 8 = 4) by a tile of 4 rows (eight), by default;
/// `OLALA_NN_MR=4` = every tile of 4; the last 16 columns of a tile masked off when `n % 32 = 16`.
/// Every output is the same chain of fused terms in `k` order as the `ymm` kernel: same bits.
fn nn_z(spec: NnSpec) -> Res<Vec<u8>> {
    // Default tiles of 8 rows (Ryzen 9 9900X `--q4` with the key blocks: prefill +4 % at 512, +6 %
    // at 2048, +9 % at 8064, same bits); `OLALA_NN_MR=4` = the witness, every tile of 4 rows.
    let mr8 = !std::env::var("OLALA_NN_MR").is_ok_and(|v| v == "4");
    nn_z_mr(spec, mr8)
}

fn nn_z_mr(spec: NnSpec, mr8: bool) -> Res<Vec<u8>> {
    let bsz: u32 = if spec.b_i8 {
        1
    } else if spec.b_bf16 {
        2
    } else {
        4
    };
    build(|a| {
        let mut exit = a.create_label();
        let mut ib_loop = a.create_label();
        let mut ib_next = a.create_label();
        for r in [rbx, rbp, r12, r13, r14, r15] {
            a.push(r)?;
        }
        // r9 n; r11, r12, r13, r14: the strides in bytes; rbx the tile's first row, rbp its first
        // column; rows 0..3 of a tile at rax, rax + r11, rax + 2·r11, rdx; rows 4..7 at
        // r10, r10 + r11, r10 + 2·r11, r8.
        a.mov(r9, qword_ptr(rdi + NnCall::N as i32))?;
        for f in [NnCall::M, NnCall::N, NnCall::K] {
            a.cmp(qword_ptr(rdi + f as i32), 0)?;
            a.je(exit)?;
        }
        a.mov(r11, qword_ptr(rdi + NnCall::ARS as i32))?;
        a.shl(r11, 2)?;
        a.mov(r12, qword_ptr(rdi + NnCall::AKS as i32))?;
        a.shl(r12, 2)?;
        a.mov(r13, qword_ptr(rdi + NnCall::LDB as i32))?;
        a.shl(r13, bsz.trailing_zeros())?;
        a.mov(r14, qword_ptr(rdi + NnCall::LDC as i32))?;
        a.shl(r14, 2)?;
        a.xor(ebx, ebx)?;
        a.set_label(&mut ib_loop)?;
        let acc = |i: usize, c: usize| {
            if 2 * i + c < 16 {
                ZMM[2 * i + c]
            } else {
                ZH[2 * i + c - 16]
            }
        };
        let (b0, b1, bc, skr) = (ZH[0], ZH[1], ZH[2], ZH[3]);
        let tile = |a: &mut CodeAssembler, mr: usize, ib_next: CodeLabel| -> R {
            let (mut jb_loop, mut kloop) = (a.create_label(), a.create_label());
            a.xor(ebp, ebp)?;
            a.set_label(&mut jb_loop)?;
            // k1: the second 16 columns of the tile exist (n − j ≥ 32), else they are neither read
            // nor written.
            a.mov(rax, r9)?;
            a.sub(rax, rbp)?;
            a.xor(edx, edx)?;
            a.cmp(rax, 32)?;
            a.setae(dl)?;
            a.neg(edx)?;
            a.kmovw(k1, edx)?;
            for i in 0..mr {
                if spec.acc {
                    a.lea(rcx, qword_ptr(rbx + i as i32))?;
                    a.imul_2(rcx, r14)?;
                    a.add(rcx, qword_ptr(rdi + NnCall::C as i32))?;
                    a.lea(rcx, qword_ptr(rcx + rbp * 4))?;
                    a.vmovups(acc(i, 0), zmmword_ptr(rcx))?;
                    a.vmovups(acc(i, 1).k1().z(), zmmword_ptr(rcx + 64))?;
                    continue;
                }
                for c in 0..2 {
                    a.vpxord(acc(i, c), acc(i, c), acc(i, c))?;
                }
            }
            a.mov(rax, rbx)?;
            a.imul_2(rax, r11)?;
            a.add(rax, qword_ptr(rdi + NnCall::A as i32))?;
            a.lea(rdx, qword_ptr(r11 + r11 * 2))?;
            a.add(rdx, rax)?;
            if mr == 8 {
                a.lea(r10, qword_ptr(rax + r11 * 4))?;
                a.lea(r8, qword_ptr(rdx + r11 * 4))?;
            }
            a.mov(rsi, rbp)?;
            a.shl(rsi, bsz.trailing_zeros())?;
            a.add(rsi, qword_ptr(rdi + NnCall::B as i32))?;
            if spec.sk {
                a.mov(r15, qword_ptr(rdi + NnCall::SK as i32))?;
            }
            a.mov(rcx, qword_ptr(rdi + NnCall::K as i32))?;
            a.set_label(&mut kloop)?;
            if spec.b_i8 {
                a.vpmovsxbd(b0, xmmword_ptr(rsi))?;
                a.vpmovsxbd(b1.k1().z(), xmmword_ptr(rsi + 16))?;
                a.vcvtdq2ps(b0, b0)?;
                a.vcvtdq2ps(b1, b1)?;
            } else if spec.b_bf16 {
                a.vpmovzxwd(b0, ymmword_ptr(rsi))?;
                a.vpmovzxwd(b1.k1().z(), ymmword_ptr(rsi + 32))?;
                a.vpslld(b0, b0, 16u32)?;
                a.vpslld(b1, b1, 16u32)?;
            } else {
                a.vmovups(b0, zmmword_ptr(rsi))?;
                a.vmovups(b1.k1().z(), zmmword_ptr(rsi + 64))?;
            }
            a.add(rsi, r13)?;
            if spec.sk {
                a.vbroadcastss(skr, dword_ptr(r15))?;
                a.add(r15, 4)?;
            }
            let arow = [
                dword_ptr(rax),
                dword_ptr(rax + r11),
                dword_ptr(rax + r11 * 2),
                dword_ptr(rdx),
                dword_ptr(r10),
                dword_ptr(r10 + r11),
                dword_ptr(r10 + r11 * 2),
                dword_ptr(r8),
            ];
            for (i, m) in arow.into_iter().take(mr).enumerate() {
                a.vbroadcastss(bc, m)?;
                if spec.sk {
                    a.vmulps(bc, bc, skr)?;
                }
                a.vfmadd231ps(acc(i, 0), b0, bc)?;
                a.vfmadd231ps(acc(i, 1), b1, bc)?;
            }
            a.add(rax, r12)?;
            a.add(rdx, r12)?;
            if mr == 8 {
                a.add(r10, r12)?;
                a.add(r8, r12)?;
            }
            a.dec(rcx)?;
            a.jne(kloop)?;
            for i in 0..mr {
                a.lea(rcx, qword_ptr(rbx + i as i32))?;
                a.imul_2(rcx, r14)?;
                a.add(rcx, qword_ptr(rdi + NnCall::C as i32))?;
                a.lea(rcx, qword_ptr(rcx + rbp * 4))?;
                if spec.cs {
                    a.mov(rax, qword_ptr(rdi + NnCall::RS as i32))?;
                    a.vmulps(acc(i, 0), acc(i, 0), zmmword_ptr(rax + rbp * 4))?;
                    a.vmovups(bc.k1().z(), zmmword_ptr(rax + rbp * 4 + 64))?;
                    a.vmulps(acc(i, 1), acc(i, 1), bc)?;
                }
                if spec.rs {
                    a.mov(rax, qword_ptr(rdi + NnCall::RS as i32))?;
                    a.lea(rdx, qword_ptr(rbx + i as i32))?;
                    a.vbroadcastss(bc, dword_ptr(rax + rdx * 4))?;
                    a.vmulps(acc(i, 0), acc(i, 0), bc)?;
                    a.vmulps(acc(i, 1), acc(i, 1), bc)?;
                }
                if spec.beta {
                    a.vbroadcastss(bc, dword_ptr(rdi + NnCall::BETA as i32))?;
                    a.vmovups(skr, zmmword_ptr(rcx))?;
                    a.vfmadd231ps(acc(i, 0), skr, bc)?;
                    a.vmovups(skr.k1().z(), zmmword_ptr(rcx + 64))?;
                    a.vfmadd231ps(acc(i, 1), skr, bc)?;
                }
                a.vmovups(zmmword_ptr(rcx), acc(i, 0))?;
                a.vmovups(zmmword_ptr(rcx + 64).k1(), acc(i, 1))?;
            }
            a.add(rbp, 32)?;
            a.cmp(rbp, r9)?;
            a.jb(jb_loop)?;
            a.add(rbx, mr as i32)?;
            a.jmp(ib_next)
        };
        if mr8 {
            let mut four = a.create_label();
            a.mov(rax, qword_ptr(rdi + NnCall::M as i32))?;
            a.sub(rax, rbx)?;
            a.cmp(rax, 8)?;
            a.jb(four)?;
            tile(a, 8, ib_next)?;
            a.set_label(&mut four)?;
        }
        tile(a, 4, ib_next)?;
        a.set_label(&mut ib_next)?;
        a.cmp(rbx, qword_ptr(rdi + NnCall::M as i32))?;
        a.jb(ib_loop)?;
        a.set_label(&mut exit)?;
        for r in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        a.vzeroupper()?;
        a.ret()
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Row kernels.

/// `(call: *const EmbedCall, row)`: `x = bf16(x / max(bf16(‖x‖), 1e-12))` in place.
pub fn embed_norm() -> Res<Vec<u8>> {
    build(|a| {
        let f = scalar_enter(a, 0)?;
        a.mov(r12, fld(EmbedCall::D))?;
        a.mov(r13, r12)?;
        a.imul_2(r13, rbp)?;
        a.add(r13, r13)?;
        a.add(r13, fld(EmbedCall::X))?;
        a.vxorps(xmm8, xmm8, xmm8)?;
        a.mov(r8, r13)?;
        a.mov(rcx, r12)?;
        let mut l1 = a.create_label();
        a.set_label(&mut l1)?;
        ldbf(a, xmm9, ptr(r8))?;
        a.vfmadd231ss(xmm8, xmm9, xmm9)?;
        a.add(r8, 2)?;
        a.dec(rcx)?;
        a.jne(l1)?;
        a.vsqrtss(xmm8, xmm8, xmm8)?;
        rbf(a, xmm8)?;
        fconst(a, xmm10, 1e-12)?;
        rbf(a, xmm10)?;
        a.vmaxss(xmm8, xmm8, xmm10)?;
        a.mov(rcx, r12)?;
        let mut l2 = a.create_label();
        a.set_label(&mut l2)?;
        ldbf(a, xmm9, ptr(r13))?;
        a.vdivss(xmm9, xmm9, xmm8)?;
        stbf(a, xmm9, ptr(r13))?;
        a.add(r13, 2)?;
        a.dec(rcx)?;
        a.jne(l2)?;
        f.leave(a)?;
        a.ret()
    })
}

/// `(call: *const GeoCall, row)`: the geodesic residual of OLALA.md §2.3 with the HF module's bf16
/// rounding points (as `a64::geodesic`), x updated in place. `two`: the branch is `bf16(g + g2)`.
pub fn geodesic(two: bool) -> Res<Vec<u8>> {
    if geo_vec_on() {
        geodesic_v(two)
    } else if geo_y_on() {
        geodesic_y(two)
    } else {
        geodesic_s(two)
    }
}

/// Without AVX-512 (or `OLALA_GEO_VEC=y`): [`geodesic_y`] on AVX2; `OLALA_GEO_VEC=0` the scalar
/// witness.
pub fn geo_y_on() -> bool {
    let f = crate::core::isa::feature;
    f("avx2") && !std::env::var_os("OLALA_GEO_VEC").is_some_and(|v| v == "0")
}

/// `OLALA_GEO_VEC=0`: the scalar geodesic (witness); otherwise [`geodesic_v`] on AVX-512
/// (`avx512f`, `avx512bw`).
pub fn geo_vec_on() -> bool {
    let f = crate::core::isa::feature;
    f("avx512f")
        && f("avx512bw")
        && !std::env::var_os("OLALA_GEO_VEC").is_some_and(|v| v == "0" || v == "y")
}

/// The scalar geodesic, instruction for instruction `a64::geodesic` (the witness of
/// [`geodesic_v`]).
pub(super) fn geodesic_s(two: bool) -> Res<Vec<u8>> {
    build(|a| {
        let mut subs = Subs::new(a);
        let f = scalar_enter(a, 0)?;
        geo_setup(a, two)?;
        geo_scalar(a, &mut subs, two)?;
        f.leave(a)?;
        a.ret()?;
        subs.bind(a)
    })
}

/// Elements per block of the vector geodesic's stack tile.
const GEO_BLK: i32 = 256;

/// The geodesic with its element-wise steps sixteen lanes at a time on `zmm` and its four sums in
/// the scalar order: each block of [`GEO_BLK`] elements writes the terms (x², bf16(x²), bf16(x·g);
/// then t) to a stack tile, which scalar `vaddss` / `vfmadd231ss` add one by one in the order of
/// [`geodesic_s`]: same bits. A row whose length is not a multiple of 16 runs the scalar code.
/// Constants of the bf16 rounding in `zmm16`–`zmm18`.
pub(super) fn geodesic_v(two: bool) -> Res<Vec<u8>> {
    build(|a| {
        let mut subs = Subs::new(a);
        let f = scalar_enter(a, 3 * GEO_BLK as usize * 4)?;
        geo_setup(a, two)?;
        let mut scalar = a.create_label();
        let mut done = a.create_label();
        a.test(r12, 15)?;
        a.jne(scalar)?;
        a.mov(eax, 1)?;
        a.vpbroadcastd(zmm16, eax)?;
        a.mov(eax, 0x7fff)?;
        a.vpbroadcastd(zmm17, eax)?;
        a.mov(eax, 0xffff_0000u32 as i32)?;
        a.vpbroadcastd(zmm18, eax)?;
        // bf16 rounding of v in place (nearest even, as `rbf`), through t.
        let vrbf = |a: &mut CodeAssembler, v: AsmRegisterZmm, t: AsmRegisterZmm| -> R {
            a.vpsrld(t, v, 16u32)?;
            a.vpandd(t, t, zmm16)?;
            a.vpaddd(v, v, zmm17)?;
            a.vpaddd(v, v, t)?;
            a.vpandd(v, v, zmm18)
        };
        let vld = |a: &mut CodeAssembler, v: AsmRegisterZmm, m: AsmMemoryOperand| -> R {
            a.vpmovzxwd(v, m)?;
            a.vpslld(v, v, 16u32)
        };
        let rewind = |a: &mut CodeAssembler| -> R {
            a.mov(r8, r13)?;
            a.mov(r9, r14)?;
            if two {
                a.mov(r10, r15)?;
            }
            Ok(())
        };
        let step = |a: &mut CodeAssembler| -> R {
            a.add(r8, 32)?;
            a.add(r9, 32)?;
            if two {
                a.add(r10, 32)?;
            }
            Ok(())
        };
        // x in zmm1, g in zmm2.
        let load = |a: &mut CodeAssembler| -> R {
            vld(a, zmm1, ymmword_ptr(r8))?;
            vld(a, zmm2, ymmword_ptr(r9))?;
            if two {
                vld(a, zmm5, ymmword_ptr(r10))?;
                a.vaddps(zmm2, zmm2, zmm5)?;
                vrbf(a, zmm2, zmm6)?;
            }
            Ok(())
        };
        // t (zmm3) = bf16(g − bf16(c·x)), c broadcast in zmm11.
        let tangent = |a: &mut CodeAssembler| -> R {
            load(a)?;
            a.vmulps(zmm3, zmm11, zmm1)?;
            vrbf(a, zmm3, zmm6)?;
            a.vsubps(zmm3, zmm2, zmm3)?;
            vrbf(a, zmm3, zmm6)
        };
        // Blocks: rdx elements left, rcx (and rsi) this block's count.
        let block = |a: &mut CodeAssembler| -> R {
            a.mov(ecx, GEO_BLK)?;
            a.cmp(rdx, rcx)?;
            a.cmovb(rcx, rdx)?;
            a.mov(rsi, rcx)?;
            a.mov(rax, rsp)
        };
        let blk = GEO_BLK * 4;
        // Pass 1: the terms to the tile, then xx (xmm10) += x², nx2 (xmm8) += bf16(x²), dot (xmm9)
        // += bf16(x·g).
        a.vxorps(xmm8, xmm8, xmm8)?;
        a.vxorps(xmm9, xmm9, xmm9)?;
        a.vxorps(xmm10, xmm10, xmm10)?;
        rewind(a)?;
        a.mov(rdx, r12)?;
        let mut b1 = a.create_label();
        a.set_label(&mut b1)?;
        block(a)?;
        let mut v1 = a.create_label();
        a.set_label(&mut v1)?;
        load(a)?;
        a.vmulps(zmm3, zmm1, zmm1)?;
        a.vmovups(zmmword_ptr(rax), zmm3)?;
        vrbf(a, zmm3, zmm6)?;
        a.vmovups(zmmword_ptr(rax + blk), zmm3)?;
        a.vmulps(zmm4, zmm1, zmm2)?;
        vrbf(a, zmm4, zmm6)?;
        a.vmovups(zmmword_ptr(rax + 2 * blk), zmm4)?;
        a.add(rax, 64)?;
        step(a)?;
        a.sub(rcx, 16)?;
        a.jne(v1)?;
        a.mov(rax, rsp)?;
        a.mov(rcx, rsi)?;
        let mut s1 = a.create_label();
        a.set_label(&mut s1)?;
        for i in 0..16 {
            a.vaddss(xmm10, xmm10, dword_ptr(rax + 4 * i))?;
            a.vaddss(xmm8, xmm8, dword_ptr(rax + blk + 4 * i))?;
            a.vaddss(xmm9, xmm9, dword_ptr(rax + 2 * blk + 4 * i))?;
        }
        a.add(rax, 64)?;
        a.sub(rcx, 16)?;
        a.jne(s1)?;
        a.sub(rdx, rsi)?;
        a.jne(b1)?;
        // c, Rs as in the scalar code.
        rbf(a, xmm8)?;
        fconst(a, xmm3, 1e-12)?;
        rbf(a, xmm3)?;
        a.vmaxss(xmm8, xmm8, xmm3)?;
        rbf(a, xmm9)?;
        a.vdivss(xmm11, xmm9, xmm8)?;
        rbf(a, xmm11)?; // c
        a.vsqrtss(xmm12, xmm10, xmm10)?;
        rbf(a, xmm12)?;
        fconst(a, xmm3, 1e-6)?;
        rbf(a, xmm3)?;
        a.vmaxss(xmm12, xmm12, xmm3)?; // Rs
        a.vbroadcastss(zmm11, xmm11)?;
        // Pass 2: t to the tile, then τ² (xmm13) = fma(t, t, τ²) in order.
        a.vxorps(xmm13, xmm13, xmm13)?;
        rewind(a)?;
        a.mov(rdx, r12)?;
        let mut b2 = a.create_label();
        a.set_label(&mut b2)?;
        block(a)?;
        let mut v2 = a.create_label();
        a.set_label(&mut v2)?;
        tangent(a)?;
        a.vmovups(zmmword_ptr(rax), zmm3)?;
        a.add(rax, 64)?;
        step(a)?;
        a.sub(rcx, 16)?;
        a.jne(v2)?;
        a.mov(rax, rsp)?;
        a.mov(rcx, rsi)?;
        let mut s2 = a.create_label();
        a.set_label(&mut s2)?;
        let tx = [xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7];
        for i in 0..16 {
            let x = tx[i % 8];
            a.vmovss(x, dword_ptr(rax + 4 * i as i32))?;
            a.vfmadd231ss(xmm13, x, x)?;
        }
        a.add(rax, 64)?;
        a.sub(rcx, 16)?;
        a.jne(s2)?;
        a.sub(rdx, rsi)?;
        a.jne(b2)?;
        a.vsqrtss(xmm13, xmm13, xmm13)?;
        rbf(a, xmm13)?;
        fconst(a, xmm3, 1e-8)?;
        rbf(a, xmm3)?;
        a.vmaxss(xmm13, xmm13, xmm3)?; // τs
        a.vdivss(xmm0, xmm13, xmm12)?;
        rbf(a, xmm0)?;
        a.vmovss(xmm1, fls(GeoCall::CLAMP))?;
        a.vminss(xmm0, xmm0, xmm1)?;
        rbf(a, xmm0)?;
        a.vmulss(xmm0, xmm0, fls(GeoCall::SCALE))?;
        a.vaddss(xmm0, xmm0, fls(GeoCall::BIAS))?;
        a.vdivss(xmm0, xmm0, fls(GeoCall::LAYER1))?;
        a.vminss(xmm0, xmm0, xmm1)?;
        subs.sincos(a)?;
        a.vbroadcastss(zmm14, xmm0)?; // sin θ
        a.vbroadcastss(zmm15, xmm1)?; // cos θ
        a.vbroadcastss(zmm13, xmm13)?;
        a.vbroadcastss(zmm12, xmm12)?;
        // Pass 3: out = bf16(x·cos θ + bf16(bf16(t/τs)·Rs)·sin θ), sixteen at a time.
        rewind(a)?;
        a.mov(rcx, r12)?;
        let mut p3 = a.create_label();
        a.set_label(&mut p3)?;
        tangent(a)?;
        a.vdivps(zmm3, zmm3, zmm13)?;
        vrbf(a, zmm3, zmm6)?;
        a.vmulps(zmm3, zmm3, zmm12)?;
        vrbf(a, zmm3, zmm6)?;
        a.vmulps(zmm4, zmm1, zmm15)?;
        a.vmulps(zmm3, zmm3, zmm14)?;
        a.vaddps(zmm4, zmm4, zmm3)?;
        a.vpsrld(zmm6, zmm4, 16u32)?;
        a.vpandd(zmm6, zmm6, zmm16)?;
        a.vpaddd(zmm4, zmm4, zmm17)?;
        a.vpaddd(zmm4, zmm4, zmm6)?;
        a.vpsrld(zmm4, zmm4, 16u32)?;
        a.vpmovdw(ymmword_ptr(r8), zmm4)?;
        step(a)?;
        a.sub(rcx, 16)?;
        a.jne(p3)?;
        a.vzeroupper()?;
        a.jmp(done)?;
        a.set_label(&mut scalar)?;
        geo_scalar(a, &mut subs, two)?;
        a.set_label(&mut done)?;
        f.leave(a)?;
        a.ret()?;
        subs.bind(a)
    })
}

/// [`geodesic_v`] on AVX2: eight lanes at a time on `ymm`, the same stack tile and the four sums in
/// the scalar order (same bits). A row whose length is not a multiple of 8 runs the scalar code.
/// The bf16 rounding's constants in `ymm0` (1) and `ymm7` (0x7fff), reloaded at each block (the
/// sums of pass 2 use `xmm0`–`xmm7`); its final mask is two shifts.
pub(super) fn geodesic_y(two: bool) -> Res<Vec<u8>> {
    build(|a| {
        let mut subs = Subs::new(a);
        let f = scalar_enter(a, 3 * GEO_BLK as usize * 4)?;
        geo_setup(a, two)?;
        let mut scalar = a.create_label();
        let mut done = a.create_label();
        a.test(r12, 7)?;
        a.jne(scalar)?;
        let consts = |a: &mut CodeAssembler| -> R {
            a.mov(eax, 1)?;
            a.vmovd(xmm0, eax)?;
            a.vpbroadcastd(ymm0, xmm0)?;
            a.mov(eax, 0x7fff)?;
            a.vmovd(xmm7, eax)?;
            a.vpbroadcastd(ymm7, xmm7)
        };
        let vrbf = |a: &mut CodeAssembler, v: AsmRegisterYmm, t: AsmRegisterYmm| -> R {
            a.vpsrld(t, v, 16u32)?;
            a.vpand(t, t, ymm0)?;
            a.vpaddd(v, v, ymm7)?;
            a.vpaddd(v, v, t)?;
            a.vpsrld(v, v, 16u32)?;
            a.vpslld(v, v, 16u32)
        };
        let vld = |a: &mut CodeAssembler, v: AsmRegisterYmm, m: AsmMemoryOperand| -> R {
            a.vpmovzxwd(v, m)?;
            a.vpslld(v, v, 16u32)
        };
        let rewind = |a: &mut CodeAssembler| -> R {
            a.mov(r8, r13)?;
            a.mov(r9, r14)?;
            if two {
                a.mov(r10, r15)?;
            }
            Ok(())
        };
        let step = |a: &mut CodeAssembler| -> R {
            a.add(r8, 16)?;
            a.add(r9, 16)?;
            if two {
                a.add(r10, 16)?;
            }
            Ok(())
        };
        // x in ymm1, g in ymm2.
        let load = |a: &mut CodeAssembler| -> R {
            vld(a, ymm1, xmmword_ptr(r8))?;
            vld(a, ymm2, xmmword_ptr(r9))?;
            if two {
                vld(a, ymm5, xmmword_ptr(r10))?;
                a.vaddps(ymm2, ymm2, ymm5)?;
                vrbf(a, ymm2, ymm6)?;
            }
            Ok(())
        };
        // t (ymm3) = bf16(g − bf16(c·x)), c broadcast in ymm11.
        let tangent = |a: &mut CodeAssembler| -> R {
            load(a)?;
            a.vmulps(ymm3, ymm11, ymm1)?;
            vrbf(a, ymm3, ymm6)?;
            a.vsubps(ymm3, ymm2, ymm3)?;
            vrbf(a, ymm3, ymm6)
        };
        let block = |a: &mut CodeAssembler| -> R {
            consts(a)?;
            a.mov(ecx, GEO_BLK)?;
            a.cmp(rdx, rcx)?;
            a.cmovb(rcx, rdx)?;
            a.mov(rsi, rcx)?;
            a.mov(rax, rsp)
        };
        let blk = GEO_BLK * 4;
        // Pass 1.
        a.vxorps(xmm8, xmm8, xmm8)?;
        a.vxorps(xmm9, xmm9, xmm9)?;
        a.vxorps(xmm10, xmm10, xmm10)?;
        rewind(a)?;
        a.mov(rdx, r12)?;
        let mut b1 = a.create_label();
        a.set_label(&mut b1)?;
        block(a)?;
        let mut v1 = a.create_label();
        a.set_label(&mut v1)?;
        load(a)?;
        a.vmulps(ymm3, ymm1, ymm1)?;
        a.vmovups(ymmword_ptr(rax), ymm3)?;
        vrbf(a, ymm3, ymm6)?;
        a.vmovups(ymmword_ptr(rax + blk), ymm3)?;
        a.vmulps(ymm4, ymm1, ymm2)?;
        vrbf(a, ymm4, ymm6)?;
        a.vmovups(ymmword_ptr(rax + 2 * blk), ymm4)?;
        a.add(rax, 32)?;
        step(a)?;
        a.sub(rcx, 8)?;
        a.jne(v1)?;
        a.mov(rax, rsp)?;
        a.mov(rcx, rsi)?;
        let mut s1 = a.create_label();
        a.set_label(&mut s1)?;
        for i in 0..8 {
            a.vaddss(xmm10, xmm10, dword_ptr(rax + 4 * i))?;
            a.vaddss(xmm8, xmm8, dword_ptr(rax + blk + 4 * i))?;
            a.vaddss(xmm9, xmm9, dword_ptr(rax + 2 * blk + 4 * i))?;
        }
        a.add(rax, 32)?;
        a.sub(rcx, 8)?;
        a.jne(s1)?;
        a.sub(rdx, rsi)?;
        a.jne(b1)?;
        // c, Rs as in the scalar code.
        rbf(a, xmm8)?;
        fconst(a, xmm3, 1e-12)?;
        rbf(a, xmm3)?;
        a.vmaxss(xmm8, xmm8, xmm3)?;
        rbf(a, xmm9)?;
        a.vdivss(xmm11, xmm9, xmm8)?;
        rbf(a, xmm11)?; // c
        a.vsqrtss(xmm12, xmm10, xmm10)?;
        rbf(a, xmm12)?;
        fconst(a, xmm3, 1e-6)?;
        rbf(a, xmm3)?;
        a.vmaxss(xmm12, xmm12, xmm3)?; // Rs
        a.vbroadcastss(ymm11, xmm11)?;
        // Pass 2.
        a.vxorps(xmm13, xmm13, xmm13)?;
        rewind(a)?;
        a.mov(rdx, r12)?;
        let mut b2 = a.create_label();
        a.set_label(&mut b2)?;
        block(a)?;
        let mut v2 = a.create_label();
        a.set_label(&mut v2)?;
        tangent(a)?;
        a.vmovups(ymmword_ptr(rax), ymm3)?;
        a.add(rax, 32)?;
        step(a)?;
        a.sub(rcx, 8)?;
        a.jne(v2)?;
        a.mov(rax, rsp)?;
        a.mov(rcx, rsi)?;
        let mut s2 = a.create_label();
        a.set_label(&mut s2)?;
        let tx = [xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7];
        for i in 0..8 {
            let x = tx[i];
            a.vmovss(x, dword_ptr(rax + 4 * i as i32))?;
            a.vfmadd231ss(xmm13, x, x)?;
        }
        a.add(rax, 32)?;
        a.sub(rcx, 8)?;
        a.jne(s2)?;
        a.sub(rdx, rsi)?;
        a.jne(b2)?;
        a.vsqrtss(xmm13, xmm13, xmm13)?;
        rbf(a, xmm13)?;
        fconst(a, xmm3, 1e-8)?;
        rbf(a, xmm3)?;
        a.vmaxss(xmm13, xmm13, xmm3)?; // τs
        a.vdivss(xmm0, xmm13, xmm12)?;
        rbf(a, xmm0)?;
        a.vmovss(xmm1, fls(GeoCall::CLAMP))?;
        a.vminss(xmm0, xmm0, xmm1)?;
        rbf(a, xmm0)?;
        a.vmulss(xmm0, xmm0, fls(GeoCall::SCALE))?;
        a.vaddss(xmm0, xmm0, fls(GeoCall::BIAS))?;
        a.vdivss(xmm0, xmm0, fls(GeoCall::LAYER1))?;
        a.vminss(xmm0, xmm0, xmm1)?;
        subs.sincos(a)?;
        a.vbroadcastss(ymm14, xmm0)?; // sin θ
        a.vbroadcastss(ymm15, xmm1)?; // cos θ
        a.vbroadcastss(ymm13, xmm13)?;
        a.vbroadcastss(ymm12, xmm12)?;
        consts(a)?;
        // Pass 3.
        rewind(a)?;
        a.mov(rcx, r12)?;
        let mut p3 = a.create_label();
        a.set_label(&mut p3)?;
        tangent(a)?;
        a.vdivps(ymm3, ymm3, ymm13)?;
        vrbf(a, ymm3, ymm6)?;
        a.vmulps(ymm3, ymm3, ymm12)?;
        vrbf(a, ymm3, ymm6)?;
        a.vmulps(ymm4, ymm1, ymm15)?;
        a.vmulps(ymm3, ymm3, ymm14)?;
        a.vaddps(ymm4, ymm4, ymm3)?;
        a.vpsrld(ymm6, ymm4, 16u32)?;
        a.vpand(ymm6, ymm6, ymm0)?;
        a.vpaddd(ymm4, ymm4, ymm7)?;
        a.vpaddd(ymm4, ymm4, ymm6)?;
        a.vpsrld(ymm4, ymm4, 16u32)?;
        a.vextracti128(xmm6, ymm4, 1)?;
        a.vpackusdw(xmm4, xmm4, xmm6)?;
        a.vmovdqu(xmmword_ptr(r8), xmm4)?;
        step(a)?;
        a.sub(rcx, 8)?;
        a.jne(p3)?;
        a.vzeroupper()?;
        a.jmp(done)?;
        a.set_label(&mut scalar)?;
        geo_scalar(a, &mut subs, two)?;
        a.set_label(&mut done)?;
        f.leave(a)?;
        a.ret()?;
        subs.bind(a)
    })
}

/// r12 d, r13 the x row, r14 the g row, r15 the g2 row (`rbx` the call, `rbp` the row).
fn geo_setup(a: &mut CodeAssembler, two: bool) -> R {
    a.mov(r12, fld(GeoCall::D))?;
    a.lea(rdx, qword_ptr(r12 + r12))?;
    a.imul_2(rdx, rbp)?;
    a.mov(r13, fld(GeoCall::X))?;
    a.add(r13, rdx)?;
    a.mov(r14, fld(GeoCall::G))?;
    a.add(r14, rdx)?;
    if two {
        a.mov(r15, fld(GeoCall::G2))?;
        a.add(r15, rdx)?;
    }
    Ok(())
}

/// The three scalar passes of the geodesic (after [`geo_setup`]).
fn geo_scalar(a: &mut CodeAssembler, subs: &mut Subs, two: bool) -> R {
    {
        // cursors r8 (x), r9 (g), r10 (g2), count rcx.
        let rewind = |a: &mut CodeAssembler| -> R {
            a.mov(r8, r13)?;
            a.mov(r9, r14)?;
            if two {
                a.mov(r10, r15)?;
            }
            a.mov(rcx, r12)
        };
        let step = |a: &mut CodeAssembler| -> R {
            a.add(r8, 2)?;
            a.add(r9, 2)?;
            if two {
                a.add(r10, 2)?;
            }
            Ok(())
        };
        // x in xmm1, g in xmm2.
        let load = |a: &mut CodeAssembler| -> R {
            ldbf(a, xmm1, ptr(r8))?;
            ldbf(a, xmm2, ptr(r9))?;
            if two {
                ldbf(a, xmm5, ptr(r10))?;
                a.vaddss(xmm2, xmm2, xmm5)?;
                rbf(a, xmm2)?;
            }
            Ok(())
        };
        // Pass 1: nx2 (xmm8) = Σ bf16(x²), dot (xmm9) = Σ bf16(x·g), xx (xmm10) = Σ x².
        a.vxorps(xmm8, xmm8, xmm8)?;
        a.vxorps(xmm9, xmm9, xmm9)?;
        a.vxorps(xmm10, xmm10, xmm10)?;
        rewind(a)?;
        let mut p1 = a.create_label();
        a.set_label(&mut p1)?;
        load(a)?;
        a.vmulss(xmm3, xmm1, xmm1)?;
        a.vaddss(xmm10, xmm10, xmm3)?;
        rbf(a, xmm3)?;
        a.vaddss(xmm8, xmm8, xmm3)?;
        a.vmulss(xmm3, xmm1, xmm2)?;
        rbf(a, xmm3)?;
        a.vaddss(xmm9, xmm9, xmm3)?;
        step(a)?;
        a.dec(rcx)?;
        a.jne(p1)?;
        rbf(a, xmm8)?;
        fconst(a, xmm3, 1e-12)?;
        rbf(a, xmm3)?;
        a.vmaxss(xmm8, xmm8, xmm3)?;
        rbf(a, xmm9)?;
        a.vdivss(xmm11, xmm9, xmm8)?;
        rbf(a, xmm11)?; // c
        a.vsqrtss(xmm12, xmm10, xmm10)?;
        rbf(a, xmm12)?;
        fconst(a, xmm3, 1e-6)?;
        rbf(a, xmm3)?;
        a.vmaxss(xmm12, xmm12, xmm3)?; // Rs
                                       // t (xmm3) = bf16(g − bf16(c·x)).
        let tangent = |a: &mut CodeAssembler| -> R {
            load(a)?;
            a.vmulss(xmm3, xmm11, xmm1)?;
            rbf(a, xmm3)?;
            a.vsubss(xmm3, xmm2, xmm3)?;
            rbf(a, xmm3)
        };
        // Pass 2: τ² (xmm13) = Σ t².
        a.vxorps(xmm13, xmm13, xmm13)?;
        rewind(a)?;
        let mut p2 = a.create_label();
        a.set_label(&mut p2)?;
        tangent(a)?;
        a.vfmadd231ss(xmm13, xmm3, xmm3)?;
        step(a)?;
        a.dec(rcx)?;
        a.jne(p2)?;
        a.vsqrtss(xmm13, xmm13, xmm13)?;
        rbf(a, xmm13)?;
        fconst(a, xmm3, 1e-8)?;
        rbf(a, xmm3)?;
        a.vmaxss(xmm13, xmm13, xmm3)?; // τs
        a.vdivss(xmm0, xmm13, xmm12)?;
        rbf(a, xmm0)?;
        a.vmovss(xmm1, fls(GeoCall::CLAMP))?;
        a.vminss(xmm0, xmm0, xmm1)?;
        rbf(a, xmm0)?;
        a.vmulss(xmm0, xmm0, fls(GeoCall::SCALE))?;
        a.vaddss(xmm0, xmm0, fls(GeoCall::BIAS))?;
        a.vdivss(xmm0, xmm0, fls(GeoCall::LAYER1))?;
        a.vminss(xmm0, xmm0, xmm1)?;
        subs.sincos(a)?;
        a.vmovaps(xmm14, xmm0)?;
        a.vmovaps(xmm15, xmm1)?;
        // Pass 3: out = bf16(x·cos θ + bf16(bf16(t/τs)·Rs)·sin θ).
        rewind(a)?;
        let mut p3 = a.create_label();
        a.set_label(&mut p3)?;
        tangent(a)?;
        a.vdivss(xmm3, xmm3, xmm13)?;
        rbf(a, xmm3)?;
        a.vmulss(xmm3, xmm3, xmm12)?;
        rbf(a, xmm3)?;
        a.vmulss(xmm4, xmm1, xmm15)?;
        a.vmulss(xmm3, xmm3, xmm14)?;
        a.vaddss(xmm4, xmm4, xmm3)?;
        stbf(a, xmm4, ptr(r8))?;
        step(a)?;
        a.dec(rcx)?;
        a.jne(p3)?;
    }
    Ok(())
}

/// AVX-512 row helpers: `zmm16` = 1, `zmm17` = 0x7fff, `zmm18` = 0xffff_0000 (dwords), for [`zrbf`]
/// and [`zst`].
pub(super) fn zconsts(a: &mut CodeAssembler) -> R {
    a.mov(eax, 1)?;
    a.vpbroadcastd(zmm16, eax)?;
    a.mov(eax, 0x7fff)?;
    a.vpbroadcastd(zmm17, eax)?;
    a.mov(eax, 0xffff_0000u32 as i32)?;
    a.vpbroadcastd(zmm18, eax)
}
/// Sixteen f32 of `v` rounded to bf16 in place (nearest even, as [`rbf`]); `t` a temporary.
pub(super) fn zrbf(a: &mut CodeAssembler, v: AsmRegisterZmm, t: AsmRegisterZmm) -> R {
    a.vpsrld(t, v, 16u32)?;
    a.vpandd(t, t, zmm16)?;
    a.vpaddd(v, v, zmm17)?;
    a.vpaddd(v, v, t)?;
    a.vpandd(v, v, zmm18)
}
/// Sixteen bf16 at `m` widened to f32 in `v`.
pub(super) fn zld(a: &mut CodeAssembler, v: AsmRegisterZmm, m: AsmMemoryOperand) -> R {
    a.vpmovzxwd(v, m)?;
    a.vpslld(v, v, 16u32)
}
/// Sixteen f32 of `v` rounded to bf16 (as [`stbf`]) and stored at `m`; `v` destroyed, `t` a
/// temporary.
pub(super) fn zst(
    a: &mut CodeAssembler,
    v: AsmRegisterZmm,
    t: AsmRegisterZmm,
    m: AsmMemoryOperand,
) -> R {
    a.vpsrld(t, v, 16u32)?;
    a.vpandd(t, t, zmm16)?;
    a.vpaddd(v, v, zmm17)?;
    a.vpaddd(v, v, t)?;
    a.vpsrld(v, v, 16u32)?;
    a.vpmovdw(m, v)
}

/// AVX2 row helpers: the rounding constants as two 32-byte rows at `[rsp + off]` (dwords 1, then
/// 0x7fff); clobbers `ymm0`, `eax`.
pub(super) fn yconsts(a: &mut CodeAssembler, off: i32) -> R {
    a.mov(eax, 1)?;
    a.vmovd(xmm0, eax)?;
    a.vpbroadcastd(ymm0, xmm0)?;
    a.vmovdqu(ymmword_ptr(rsp + off), ymm0)?;
    a.mov(eax, 0x7fff)?;
    a.vmovd(xmm0, eax)?;
    a.vpbroadcastd(ymm0, xmm0)?;
    a.vmovdqu(ymmword_ptr(rsp + off + 32), ymm0)
}
/// Eight f32 of `v` rounded to bf16 in place (as [`zrbf`]), the constants of [`yconsts`] at `[rsp +
/// off]`.
pub(super) fn yrbf(a: &mut CodeAssembler, v: AsmRegisterYmm, t: AsmRegisterYmm, off: i32) -> R {
    a.vpsrld(t, v, 16u32)?;
    a.vpand(t, t, ymmword_ptr(rsp + off))?;
    a.vpaddd(v, v, ymmword_ptr(rsp + off + 32))?;
    a.vpaddd(v, v, t)?;
    a.vpsrld(v, v, 16u32)?;
    a.vpslld(v, v, 16u32)
}
/// Eight bf16 at `m` widened to f32 in `v`.
pub(super) fn yld(a: &mut CodeAssembler, v: AsmRegisterYmm, m: AsmMemoryOperand) -> R {
    a.vpmovzxwd(v, m)?;
    a.vpslld(v, v, 16u32)
}
/// Eight f32 of `v` rounded to bf16 (as [`stbf`]) and stored at `m`; `v` destroyed, `t` a
/// temporary.
pub(super) fn yst(
    a: &mut CodeAssembler,
    v: AsmRegisterYmm,
    t: AsmRegisterYmm,
    m: AsmMemoryOperand,
    off: i32,
) -> R {
    a.vpsrld(t, v, 16u32)?;
    a.vpand(t, t, ymmword_ptr(rsp + off))?;
    a.vpaddd(v, v, ymmword_ptr(rsp + off + 32))?;
    a.vpaddd(v, v, t)?;
    a.vpsrld(v, v, 16u32)?;
    a.vextracti128(mvec::xm(t), v, 1)?;
    a.vpackusdw(mvec::xm(v), mvec::xm(v), mvec::xm(t))?;
    a.vmovdqu(m, mvec::xm(v))
}

/// [`emit_rms_bf16_z`] on AVX2 (`len` a multiple of 8; [`yconsts`] at `[rsp + off]`): the sum of
/// squares one `vfmadd231ss` at a time in order, the scaling eight lanes at a time. Clobbers `rcx`,
/// `xmm8`–`xmm11`, `ymm1`–`ymm5`, `eax`, `r11`.
pub(super) fn emit_rms_bf16_y(a: &mut CodeAssembler, len: usize, off: i32) -> R {
    assert!(len % 8 == 0);
    a.vxorps(xmm8, xmm8, xmm8)?;
    let tx = [xmm9, xmm10, xmm11];
    for i in 0..len {
        let x = tx[i % 3];
        a.vmovss(x, dword_ptr(r8 + 4 * i as i32))?;
        a.vfmadd231ss(xmm8, x, x)?;
    }
    fconst(a, xmm9, len as f32)?;
    a.vdivss(xmm8, xmm8, xmm9)?;
    a.vaddss(xmm8, xmm8, xmm15)?;
    a.vsqrtss(xmm8, xmm8, xmm8)?;
    fconst(a, xmm9, 1.0)?;
    a.vdivss(xmm8, xmm9, xmm8)?;
    a.vbroadcastss(ymm4, xmm8)?;
    a.vbroadcastss(ymm5, xmm9)?;
    for i in 0..len / 8 {
        a.vmulps(ymm1, ymm4, ymmword_ptr(r8 + 32 * i as i32))?;
        yrbf(a, ymm1, ymm3, off)?;
        yld(a, ymm2, xmmword_ptr(r9))?;
        a.vaddps(ymm2, ymm2, ymm5)?;
        yrbf(a, ymm2, ymm3, off)?;
        a.vmulps(ymm1, ymm1, ymm2)?;
        yst(a, ymm1, ymm3, xmmword_ptr(r10), off)?;
        a.add(r9, 16)?;
        a.add(r10, 16)?;
    }
    Ok(())
}

/// [`emit_rms_bf16`] for `len` (a multiple of 16) f32 values at `r8`: the sum of squares one
/// `vfmadd231ss` at a time in order (same bits), the scaling sixteen lanes at a time on `zmm`.
/// Needs [`zconsts`]; `eps` in `xmm15`. Advances `r9` and `r10`; clobbers `rcx`, `xmm8`–`xmm11`,
/// `zmm19`–`zmm23`, `eax`, `r11`.
pub(super) fn emit_rms_bf16_z(a: &mut CodeAssembler, len: usize) -> R {
    assert!(len % 16 == 0);
    a.vxorps(xmm8, xmm8, xmm8)?;
    let tx = [xmm9, xmm10, xmm11];
    for i in 0..len {
        let x = tx[i % 3];
        a.vmovss(x, dword_ptr(r8 + 4 * i as i32))?;
        a.vfmadd231ss(xmm8, x, x)?;
    }
    fconst(a, xmm9, len as f32)?;
    a.vdivss(xmm8, xmm8, xmm9)?;
    a.vaddss(xmm8, xmm8, xmm15)?;
    a.vsqrtss(xmm8, xmm8, xmm8)?;
    fconst(a, xmm9, 1.0)?;
    a.vdivss(xmm8, xmm9, xmm8)?;
    a.vbroadcastss(zmm19, xmm8)?;
    a.vbroadcastss(zmm20, xmm9)?;
    for i in 0..len / 16 {
        a.vmulps(zmm21, zmm19, zmmword_ptr(r8 + 64 * i as i32))?;
        zrbf(a, zmm21, zmm23)?;
        zld(a, zmm22, ymmword_ptr(r9))?;
        a.vaddps(zmm22, zmm22, zmm20)?;
        zrbf(a, zmm22, zmm23)?;
        a.vmulps(zmm21, zmm21, zmm22)?;
        zst(a, zmm21, zmm23, ymmword_ptr(r10))?;
        a.add(r9, 32)?;
        a.add(r10, 32)?;
    }
    Ok(())
}

/// Emit the zero-centred RMSNorm of `len` values (bf16, or f32 with `src_f32`) at `r8` with the
/// bf16 weights at `r9` into bf16 at `r10`: `bf16(bf16(x·r)·bf16(1 + w))`, `r = 1/sqrt(Σx²/len +
/// eps)` in f32; `eps` in `xmm15`. Advances `r9` and `r10`; clobbers `rcx`, `rsi`, `xmm8`–`xmm11`,
/// `eax`, `r11`.
pub(super) fn emit_rms_bf16(a: &mut CodeAssembler, len: usize, src_f32: bool) -> R {
    let sz = if src_f32 { 4 } else { 2 };
    let load = |a: &mut CodeAssembler, x: AsmRegisterXmm| -> R {
        if src_f32 {
            a.vmovss(x, dword_ptr(rsi))
        } else {
            ldbf(a, x, ptr(rsi))
        }
    };
    a.vxorps(xmm8, xmm8, xmm8)?;
    a.mov(rsi, r8)?;
    a.mov(ecx, len as u32)?;
    let mut l1 = a.create_label();
    a.set_label(&mut l1)?;
    load(a, xmm9)?;
    a.vfmadd231ss(xmm8, xmm9, xmm9)?;
    a.add(rsi, sz)?;
    a.dec(rcx)?;
    a.jne(l1)?;
    fconst(a, xmm9, len as f32)?;
    a.vdivss(xmm8, xmm8, xmm9)?;
    a.vaddss(xmm8, xmm8, xmm15)?;
    a.vsqrtss(xmm8, xmm8, xmm8)?;
    fconst(a, xmm9, 1.0)?;
    a.vdivss(xmm8, xmm9, xmm8)?;
    a.mov(rsi, r8)?;
    a.mov(ecx, len as u32)?;
    let mut l2 = a.create_label();
    a.set_label(&mut l2)?;
    load(a, xmm10)?;
    a.vmulss(xmm10, xmm10, xmm8)?;
    rbf(a, xmm10)?;
    ldbf(a, xmm11, ptr(r9))?;
    fconst(a, xmm9, 1.0)?;
    a.vaddss(xmm11, xmm11, xmm9)?;
    rbf(a, xmm11)?;
    a.vmulss(xmm10, xmm10, xmm11)?;
    stbf(a, xmm10, ptr(r10))?;
    a.add(rsi, sz)?;
    a.add(r9, 2)?;
    a.add(r10, 2)?;
    a.dec(rcx)?;
    a.jne(l2)
}

/// `(call: *const RmsCall, task = token·per_token + i)`: sub-row `i` of a token (`len` bf16 values
/// at `x + token·x_stride + i·len`), weight `w0` for `i < half` else `w1`, into `out +
/// token·out_stride + i·len`.
pub fn rms(len: usize) -> Res<Vec<u8>> {
    build(|a| {
        let f = scalar_enter(a, 0)?;
        a.mov(rax, rbp)?;
        a.xor(edx, edx)?;
        a.div(fld(RmsCall::PER_TOKEN))?; // rax token, rdx i
        a.mov(r8, fld(RmsCall::X_STRIDE))?;
        a.imul_2(r8, rax)?;
        a.imul_3(rcx, rdx, len as i32)?;
        a.add(r8, rcx)?;
        a.add(r8, r8)?;
        a.add(r8, fld(RmsCall::X))?;
        a.mov(r10, fld(RmsCall::OUT_STRIDE))?;
        a.imul_2(r10, rax)?;
        a.add(r10, rcx)?;
        a.add(r10, r10)?;
        a.add(r10, fld(RmsCall::OUT))?;
        a.mov(r9, fld(RmsCall::W0))?;
        a.cmp(rdx, fld(RmsCall::HALF))?;
        a.cmovae(r9, fld(RmsCall::W1))?;
        a.vmovss(xmm15, fls(RmsCall::EPS))?;
        emit_rms_bf16(a, len, false)?;
        f.leave(a)?;
        a.ret()
    })
}

/// `(call: *const RouteCall, token t)`: `s = σ(logit)`, the `K` largest `s + bias` (ties: the lower
/// expert), `p = bf16(s/(Σ s + 1e-20)·scaling)` with the sum in choice order, then the pairs sorted
/// by expert id.
pub fn route(experts: usize, top_k: usize) -> Res<Vec<u8>> {
    build(|a| {
        let mut subs = Subs::new(a);
        let f = scalar_enter(a, 16 * top_k)?;
        let ids = |k: usize| qword_ptr(rsp + (8 * k) as i32);
        let sc = |k: usize| dword_ptr(rsp + (8 * top_k + 4 * k) as i32);
        a.mov(rdi, fld(RouteCall::TABLES))?;
        a.mov(r12, fld(RouteCall::LDL))?;
        a.imul_2(r12, rbp)?;
        a.shl(r12, 2)?;
        a.add(r12, fld(RouteCall::LOGITS))?;
        a.imul_3(r13, rbp, (4 * experts) as i32)?;
        a.add(r13, fld(RouteCall::SCRATCH))?;
        a.mov(r14, fld(RouteCall::BIAS))?;
        a.xor(r15d, r15d)?;
        let mut l1 = a.create_label();
        a.set_label(&mut l1)?;
        a.vmovss(xmm0, dword_ptr(r12 + r15 * 4))?;
        subs.sigmoid(a)?;
        a.vaddss(xmm0, xmm0, dword_ptr(r14 + r15 * 4))?;
        a.vmovss(dword_ptr(r13 + r15 * 4), xmm0)?;
        a.inc(r15)?;
        a.cmp(r15, experts as i32)?;
        a.jb(l1)?;
        a.vxorps(xmm9, xmm9, xmm9)?;
        for k in 0..top_k {
            fconst(a, xmm8, f32::NEG_INFINITY)?;
            a.xor(r8d, r8d)?;
            a.xor(r15d, r15d)?;
            let mut ls = a.create_label();
            let mut skip = a.create_label();
            a.set_label(&mut ls)?;
            a.vmovss(xmm0, dword_ptr(r13 + r15 * 4))?;
            a.vucomiss(xmm0, xmm8)?;
            a.jbe(skip)?;
            a.vmovaps(xmm8, xmm0)?;
            a.mov(r8, r15)?;
            a.set_label(&mut skip)?;
            a.inc(r15)?;
            a.cmp(r15, experts as i32)?;
            a.jb(ls)?;
            fconst(a, xmm0, f32::NEG_INFINITY)?;
            a.vmovss(dword_ptr(r13 + r8 * 4), xmm0)?;
            a.mov(ids(k), r8)?;
            a.vmovss(xmm0, dword_ptr(r12 + r8 * 4))?;
            subs.sigmoid(a)?;
            a.vmovss(sc(k), xmm0)?;
            a.vaddss(xmm9, xmm9, xmm0)?;
        }
        fconst(a, xmm1, 1e-20)?;
        a.vaddss(xmm9, xmm9, xmm1)?;
        a.vmovss(xmm10, fls(RouteCall::SCALING))?;
        for k in 0..top_k {
            a.vmovss(xmm0, sc(k))?;
            a.vdivss(xmm0, xmm0, xmm9)?;
            a.vmulss(xmm0, xmm0, xmm10)?;
            rbf(a, xmm0)?;
            a.vmovss(sc(k), xmm0)?;
        }
        for pass in 0..top_k {
            for k in 0..top_k.saturating_sub(1 + pass) {
                let mut keep = a.create_label();
                a.mov(r8, ids(k))?;
                a.mov(r9, ids(k + 1))?;
                a.cmp(r8, r9)?;
                a.jbe(keep)?;
                a.mov(ids(k), r9)?;
                a.mov(ids(k + 1), r8)?;
                a.vmovss(xmm0, sc(k))?;
                a.vmovss(xmm1, sc(k + 1))?;
                a.vmovss(sc(k), xmm1)?;
                a.vmovss(sc(k + 1), xmm0)?;
                a.set_label(&mut keep)?;
            }
        }
        a.imul_3(r10, rbp, (4 * top_k) as i32)?;
        a.mov(r8, fld(RouteCall::IDS))?;
        a.add(r8, r10)?;
        a.mov(r9, fld(RouteCall::PROBS))?;
        a.add(r9, r10)?;
        for k in 0..top_k {
            a.mov(rax, ids(k))?;
            a.mov(dword_ptr(r8 + (4 * k) as i32), eax)?;
            a.vmovss(xmm0, sc(k))?;
            a.vmovss(dword_ptr(r9 + (4 * k) as i32), xmm0)?;
        }
        f.leave(a)?;
        a.ret()?;
        subs.bind(a)
    })
}

/// `(call: *const CombineCall, token t)`: `out[d] = bf16(Σ_k p_k·e_k[d])`, products then sums in
/// f32, slot order.
pub fn combine(top_k: usize) -> Res<Vec<u8>> {
    build(|a| {
        let f = scalar_enter(a, 0)?;
        a.imul_3(r12, rbp, (8 * top_k) as i32)?;
        a.add(r12, fld(CombineCall::PTRS))?;
        a.imul_3(r13, rbp, (4 * top_k) as i32)?;
        a.add(r13, fld(CombineCall::PROBS))?;
        a.mov(r15, fld(CombineCall::LAT))?;
        a.mov(r14, r15)?;
        a.imul_2(r14, rbp)?;
        a.add(r14, r14)?;
        a.add(r14, fld(CombineCall::OUT))?;
        a.xor(ecx, ecx)?;
        let mut ld = a.create_label();
        a.set_label(&mut ld)?;
        a.vxorps(xmm8, xmm8, xmm8)?;
        for k in 0..top_k {
            a.mov(rdx, qword_ptr(r12 + (8 * k) as i32))?;
            ldbf(a, xmm9, ptr(rdx + rcx * 2))?;
            a.vmulss(xmm9, xmm9, dword_ptr(r13 + (4 * k) as i32))?;
            a.vaddss(xmm8, xmm8, xmm9)?;
        }
        stbf(a, xmm8, ptr(r14 + rcx * 2))?;
        a.inc(rcx)?;
        a.cmp(rcx, r15)?;
        a.jb(ld)?;
        f.leave(a)?;
        a.ret()
    })
}

/// `(call: *const ArgmaxCall, _)`: the first index of the largest of `n` bf16 values.
pub fn argmax() -> Res<Vec<u8>> {
    build(|a| {
        let f = scalar_enter(a, 0)?;
        a.mov(r8, fld(ArgmaxCall::X))?;
        a.mov(r9, fld(ArgmaxCall::N))?;
        fconst(a, xmm8, f32::NEG_INFINITY)?;
        a.xor(r10d, r10d)?;
        a.xor(ecx, ecx)?;
        let mut l = a.create_label();
        let mut skip = a.create_label();
        a.set_label(&mut l)?;
        ldbf(a, xmm0, ptr(r8 + rcx * 2))?;
        a.vucomiss(xmm0, xmm8)?;
        a.jbe(skip)?;
        a.vmovaps(xmm8, xmm0)?;
        a.mov(r10, rcx)?;
        a.set_label(&mut skip)?;
        a.inc(rcx)?;
        a.cmp(rcx, r9)?;
        a.jb(l)?;
        a.mov(r9, fld(ArgmaxCall::OUT))?;
        a.mov(dword_ptr(r9), r10d)?;
        f.leave(a)?;
        a.ret()
    })
}

#[cfg(test)]
/// `(call: *const SinCosCall, i)`: `sin[i], cos[i]` of `x[i]` (the test hook of [`sincos_body`]).
pub fn sincos_test() -> Res<Vec<u8>> {
    build(|a| {
        let mut subs = Subs::new(a);
        let f = scalar_enter(a, 0)?;
        a.mov(r8, fld(SinCosCall::X))?;
        a.vmovss(xmm0, dword_ptr(r8 + rbp * 4))?;
        subs.sincos(a)?;
        a.mov(r8, fld(SinCosCall::SIN))?;
        a.vmovss(dword_ptr(r8 + rbp * 4), xmm0)?;
        a.mov(r8, fld(SinCosCall::COS))?;
        a.vmovss(dword_ptr(r8 + rbp * 4), xmm1)?;
        f.leave(a)?;
        a.ret()?;
        subs.bind(a)
    })
}
