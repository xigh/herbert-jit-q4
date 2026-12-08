//! Qwen4's kernels (`qwen4_moe`, transformers' `modeling_qwen4_moe.py`), emitted with iced-x86: the
//! gated mixers of the residual streams (`Qwen4MoeTextGatedResidual`) and the n-gram embedding's
//! layer (`Qwen4MoeTextPLELayer`), around the projections the lowering runs on the common GEMM
//! (`schedule/qwen4.rs`).
//!
//! Scalar SSE, every value in f32, the sums of squares in f64, the exponential the exact one of
//! [`math::exp_body`] (`σ(x) = 1 / (1 + exp(−x))`, called locally): a first port, written for its
//! bits, not yet for its speed. The streams are f32 in memory (the reference keeps them in the
//! model's dtype, f32 for the oracle); the normed streams `hn` and the block's input `xn` are bf16,
//! rounded to nearest even, the GEMM's input.

use super::{math, ExecutionError, GeneratedKernel};
use crate::jit::execution::abi::{
    Bf16Call, Qwen4InjectNormCall, Qwen4MixerBandCall, Qwen4PleCall, Qwen4PleRowsCall, Qwen4Rows,
    Qwen4UpMixCall,
};
use iced_x86::code_asm::*;
use std::mem::offset_of;

fn err(e: impl std::fmt::Display) -> ExecutionError {
    ExecutionError(e.to_string())
}

/// `x` ← the bf16 at `m`, widened.
fn load_bf16(
    a: &mut CodeAssembler,
    x: AsmRegisterXmm,
    m: AsmMemoryOperand,
) -> Result<(), IcedError> {
    a.movzx(eax, word_ptr(m))?;
    a.shl(eax, 16)?;
    a.movd(x, eax)
}

/// The f32 of `x` rounded to bf16 (nearest even, `core::tensor::f32_to_bf16`'s integer formula) at
/// `m`; clobbers `eax`, `edx`.
fn store_bf16(
    a: &mut CodeAssembler,
    x: AsmRegisterXmm,
    m: AsmMemoryOperand,
) -> Result<(), IcedError> {
    a.movd(eax, x)?;
    a.mov(edx, eax)?;
    a.shr(edx, 16)?;
    a.and(edx, 1)?;
    a.add(eax, 0x7fff)?;
    a.add(eax, edx)?;
    a.shr(eax, 16)?;
    a.mov(word_ptr(m), ax)
}

/// `x` ← the f32 constant `v`; clobbers `eax`.
fn constant(a: &mut CodeAssembler, x: AsmRegisterXmm, v: f32) -> Result<(), IcedError> {
    a.mov(eax, v.to_bits())?;
    a.movd(x, eax)
}

/// The local routines a kernel calls: `sig` (`xmm0` ← `σ(xmm0)`, tables in `rdi`; clobbers `rax`,
/// `rcx`, `rdx`, `r11`, `xmm1`–`xmm6`) and the exponential it calls.
fn emit_sigmoid(a: &mut CodeAssembler, sig: &mut CodeLabel, fma: bool) -> Result<(), IcedError> {
    let mut exp = a.create_label();
    a.set_label(sig)?;
    a.movd(eax, xmm0)?;
    a.xor(eax, 0x8000_0000u32)?;
    a.movd(xmm0, eax)?;
    a.call(exp)?;
    constant(a, xmm1, 1.0)?;
    a.addss(xmm0, xmm1)?;
    a.divss(xmm1, xmm0)?;
    a.movaps(xmm0, xmm1)?;
    a.ret()?;
    a.set_label(&mut exp)?;
    math::exp_body(a, fma)
}

fn assemble(
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>,
) -> Result<GeneratedKernel, ExecutionError> {
    let mut a = CodeAssembler::new(64).map_err(err)?;
    build(&mut a).map_err(err)?;
    // SAFETY: SysV64, returns normally, preserves the callee-saved registers it uses, reads and
    // writes only the buffers its arguments point at (bounds fixed by the lowering).
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}

/// The RMS norm of one stream: `(x: *const f32, w: *const u16, hn: *mut u16)`, `xmm0` = eps;
/// `hn[i] = bf16(x[i] · r · (1 + w[i]))`, `r = 1 / sqrt(Σx² / h + eps)` (the sum in f64, left to
/// right).
pub(crate) fn hc_norm(h: usize) -> Result<GeneratedKernel, ExecutionError> {
    if h == 0 || h > (i32::MAX as usize) / 8 {
        return Err(ExecutionError(format!("no Qwen4 stream norm of {h}")));
    }
    assemble(|a| hc_norm_body(a, h))
}

fn hc_norm_body(a: &mut CodeAssembler, h: usize) -> Result<(), IcedError> {
    {
        let mut sum = a.create_label();
        let mut apply = a.create_label();
        // `store_bf16` clobbers `edx`.
        a.mov(r9, rdx)?;
        a.xorpd(xmm1, xmm1)?;
        a.xor(eax, eax)?;
        a.set_label(&mut sum)?;
        a.cvtss2sd(xmm2, dword_ptr(rdi + rax * 4))?;
        a.mulsd(xmm2, xmm2)?;
        a.addsd(xmm1, xmm2)?;
        a.inc(rax)?;
        a.cmp(rax, h as i32)?;
        a.jb(sum)?;
        a.cvtsd2ss(xmm1, xmm1)?;
        constant(a, xmm2, h as f32)?;
        a.divss(xmm1, xmm2)?;
        a.addss(xmm1, xmm0)?;
        a.sqrtss(xmm1, xmm1)?;
        constant(a, xmm3, 1.0)?;
        a.movaps(xmm0, xmm3)?;
        a.divss(xmm0, xmm1)?;
        a.xor(r8d, r8d)?;
        a.set_label(&mut apply)?;
        a.movss(xmm1, dword_ptr(rdi + r8 * 4))?;
        a.mulss(xmm1, xmm0)?;
        load_bf16(a, xmm2, rsi + r8 * 2)?;
        a.addss(xmm2, xmm3)?;
        a.mulss(xmm1, xmm2)?;
        store_bf16(a, xmm1, r9 + r8 * 2)?;
        a.inc(r8)?;
        a.cmp(r8, h as i32)?;
        a.jb(apply)?;
        a.ret()
    }
}

/// `count` values of the mixer's activation: `(tables, dn: *const f32, u: *mut u16)`, `xmm0` = `1 /
/// hc`; `u[i] = bf16(silu(dn[i] / hc))`.
pub(crate) fn hc_act(count: usize, fma: bool) -> Result<GeneratedKernel, ExecutionError> {
    if count == 0 || count > (i32::MAX as usize) / 8 {
        return Err(ExecutionError(format!(
            "no Qwen4 mixer activation of {count}"
        )));
    }
    assemble(|a| {
        let mut sig = a.create_label();
        let mut next = a.create_label();
        a.mov(r8, rsi)?;
        a.mov(r9, rdx)?;
        a.movaps(xmm7, xmm0)?;
        a.xor(r10d, r10d)?;
        a.set_label(&mut next)?;
        a.movss(xmm0, dword_ptr(r8 + r10 * 4))?;
        a.mulss(xmm0, xmm7)?;
        a.movaps(xmm8, xmm0)?;
        a.call(sig)?;
        a.mulss(xmm0, xmm8)?;
        store_bf16(a, xmm0, r9 + r10 * 2)?;
        a.inc(r10)?;
        a.cmp(r10, count as i32)?;
        a.jb(next)?;
        a.ret()?;
        emit_sigmoid(a, &mut sig, fma)
    })
}

/// `count` columns of the block's input: `(tables, up: *const f32, hn: *const u16, xn: *mut u16)`,
/// `xmm0` = `1 / hc`; `xn[i] = bf16(Σ_s σ(up[s·h + i]) · hn[s·h + i] / hc)`, the streams in order.
pub(crate) fn hc_mix(
    hc: usize,
    h: usize,
    count: usize,
    fma: bool,
) -> Result<GeneratedKernel, ExecutionError> {
    if hc == 0 || count == 0 || hc * h > (i32::MAX as usize) / 8 {
        return Err(ExecutionError(format!(
            "no Qwen4 mix of {hc} streams of {h}"
        )));
    }
    assemble(|a| hc_mix_body(a, hc, h, count, fma))
}

fn hc_mix_body(
    a: &mut CodeAssembler,
    hc: usize,
    h: usize,
    count: usize,
    fma: bool,
) -> Result<(), IcedError> {
    {
        let mut sig = a.create_label();
        let mut next = a.create_label();
        a.push(rbx)?;
        a.mov(r8, rsi)?;
        a.mov(r9, rdx)?;
        a.mov(r10, rcx)?;
        a.movaps(xmm7, xmm0)?;
        a.xor(ebx, ebx)?;
        a.set_label(&mut next)?;
        a.xorps(xmm9, xmm9)?;
        for s in 0..hc {
            a.movss(xmm0, dword_ptr(r8 + rbx * 4 + (s * h * 4) as i32))?;
            a.call(sig)?;
            load_bf16(a, xmm1, r9 + rbx * 2 + (s * h * 2) as i32)?;
            a.mulss(xmm0, xmm1)?;
            a.addss(xmm9, xmm0)?;
        }
        a.mulss(xmm9, xmm7)?;
        store_bf16(a, xmm9, r10 + rbx * 2)?;
        a.inc(rbx)?;
        a.cmp(rbx, count as i32)?;
        a.jb(next)?;
        a.pop(rbx)?;
        a.ret()?;
        emit_sigmoid(a, &mut sig, fma)
    }
}

/// The first block's streams: `(x: *mut f32, y: *const u16)`, `x[i] = y[i]` (the embedding, in
/// every stream).
pub(crate) fn hc_init(h: usize) -> Result<GeneratedKernel, ExecutionError> {
    if h == 0 || h > (i32::MAX as usize) / 8 {
        return Err(ExecutionError(format!("no Qwen4 stream of {h}")));
    }
    assemble(|a| hc_init_body(a, h))
}

fn hc_init_body(a: &mut CodeAssembler, h: usize) -> Result<(), IcedError> {
    let mut next = a.create_label();
    a.xor(r8d, r8d)?;
    a.set_label(&mut next)?;
    load_bf16(a, xmm0, rsi + r8 * 2)?;
    a.movss(dword_ptr(rdi + r8 * 4), xmm0)?;
    a.inc(r8)?;
    a.cmp(r8, h as i32)?;
    a.jb(next)?;
    a.ret()
}

/// A block's output into one stream: `(tables, x: *mut f32, y: *const u16, gate: *const f32, zero:
/// *mut u16)`, `xmm0` = `1 / hc`; `x[i] += g · y[i]`, `g = 2·σ(gate / hc)`; then, when `zero` is
/// not null, its first `zero_len` bf16 set to zero (the next block's output buffer, which it adds
/// into).
pub(crate) fn hc_inject(
    h: usize,
    zero_len: usize,
    fma: bool,
) -> Result<GeneratedKernel, ExecutionError> {
    if h == 0 || h > (i32::MAX as usize) / 8 || zero_len > (i32::MAX as usize) / 4 {
        return Err(ExecutionError(format!("no Qwen4 injection of {h}")));
    }
    assemble(|a| hc_inject_body(a, h, zero_len, fma))
}

fn hc_inject_body(
    a: &mut CodeAssembler,
    h: usize,
    zero_len: usize,
    fma: bool,
) -> Result<(), IcedError> {
    {
        let mut sig = a.create_label();
        let mut next = a.create_label();
        let mut skip = a.create_label();
        let mut zero = a.create_label();
        a.push(rbx)?;
        a.mov(r9, rsi)?;
        a.mov(r10, rdx)?;
        a.mov(rbx, r8)?;
        a.movaps(xmm7, xmm0)?;
        a.movss(xmm0, dword_ptr(rcx))?;
        a.mulss(xmm0, xmm7)?;
        a.call(sig)?;
        a.addss(xmm0, xmm0)?;
        a.movaps(xmm8, xmm0)?;
        a.xor(r11d, r11d)?;
        a.set_label(&mut next)?;
        load_bf16(a, xmm1, r10 + r11 * 2)?;
        a.mulss(xmm1, xmm8)?;
        a.addss(xmm1, dword_ptr(r9 + r11 * 4))?;
        a.movss(dword_ptr(r9 + r11 * 4), xmm1)?;
        a.inc(r11)?;
        a.cmp(r11, h as i32)?;
        a.jb(next)?;
        if zero_len > 0 {
            a.test(rbx, rbx)?;
            a.je(skip)?;
            a.xor(eax, eax)?;
            a.xor(r11d, r11d)?;
            a.set_label(&mut zero)?;
            a.mov(word_ptr(rbx + r11 * 2), ax)?;
            a.inc(r11)?;
            a.cmp(r11, zero_len as i32)?;
            a.jb(zero)?;
        }
        a.set_label(&mut skip)?;
        a.pop(rbx)?;
        a.ret()?;
        emit_sigmoid(a, &mut sig, fma)
    }
}

/// The PLE layer on one stream `s`: `(call: *const Qwen4PleCall, s)`. With `k = kv[s·h..]` (the
/// stream's key), `v = kv[hc·h..]` (the value, shared), `q` the stream:
/// `kn = (1 + wk)·rms(k)`, `qn = (1 + wq)·rms(q)`, `g = Σ kn·qn / √h`, `g = sign(g)·√max(|g|,
/// 1e-6)`, `gv = σ(g)·v`, `gvn = (1 + wc)·rms(gv)`; per channel `c = s·h + i` the causal conv of
/// `taps` taps at dilation `dil` over `gvn` (its last `(taps − 1)·dil` values in `state[c]`, oldest
/// first), `q[i] += gv[i] + silu(conv)`, the history shifted.
pub(crate) fn ple(
    hc: usize,
    h: usize,
    taps: usize,
    dilation: usize,
    eps: f32,
    fma: bool,
) -> Result<GeneratedKernel, ExecutionError> {
    let hist = (taps.max(1) - 1) * dilation;
    if hc == 0
        || h == 0
        || taps < 2
        || dilation == 0
        || (hc + 1) * h > (i32::MAX as usize) / 8
        || hist * 4 > 4096
    {
        return Err(ExecutionError(format!(
            "no Qwen4 PLE of {hc} streams of {h}, {taps} taps at dilation {dilation}"
        )));
    }
    let field = |f: usize| f as i32;
    assemble(|a| {
        let mut sig = a.create_label();
        let mut p1 = a.create_label();
        let mut p2 = a.create_label();
        let mut p3 = a.create_label();
        let mut p4 = a.create_label();
        let mut positive = a.create_label();
        let mut signed = a.create_label();
        for r in [rbx, rbp, r12, r13, r14, r15] {
            a.push(r)?;
        }
        a.mov(rbx, rdi)?;
        a.mov(
            rdi,
            qword_ptr(rbx + field(offset_of!(Qwen4PleCall, tables))),
        )?;
        // r12 = s·h·4, rbp = s·h·2 (byte offsets of the stream in the f32 and bf16 arrays).
        a.imul_3(r12, rsi, (h * 4) as i32)?;
        a.imul_3(rbp, rsi, (h * 2) as i32)?;
        // Pass 1: Σk², Σq² (f64).
        a.mov(r13, qword_ptr(rbx + field(offset_of!(Qwen4PleCall, kv))))?;
        a.add(r13, r12)?;
        a.mov(
            r14,
            qword_ptr(rbx + field(offset_of!(Qwen4PleCall, streams))),
        )?;
        a.add(r14, r12)?;
        a.xorpd(xmm8, xmm8)?;
        a.xorpd(xmm9, xmm9)?;
        a.xor(r15d, r15d)?;
        a.set_label(&mut p1)?;
        a.cvtss2sd(xmm1, dword_ptr(r13 + r15 * 4))?;
        a.mulsd(xmm1, xmm1)?;
        a.addsd(xmm8, xmm1)?;
        a.cvtss2sd(xmm1, dword_ptr(r14 + r15 * 4))?;
        a.mulsd(xmm1, xmm1)?;
        a.addsd(xmm9, xmm1)?;
        a.inc(r15)?;
        a.cmp(r15, h as i32)?;
        a.jb(p1)?;
        // xmm10 = 1 / rms(k), xmm11 = 1 / rms(q).
        for (acc, inv) in [(xmm8, xmm10), (xmm9, xmm11)] {
            a.cvtsd2ss(acc, acc)?;
            constant(a, xmm1, h as f32)?;
            a.divss(acc, xmm1)?;
            constant(a, xmm1, eps)?;
            a.addss(acc, xmm1)?;
            a.sqrtss(acc, acc)?;
            constant(a, inv, 1.0)?;
            a.divss(inv, acc)?;
        }
        // Pass 2: Σ kn·qn (f64).
        a.mov(r8, qword_ptr(rbx + field(offset_of!(Qwen4PleCall, wk))))?;
        a.add(r8, rbp)?;
        a.mov(r9, qword_ptr(rbx + field(offset_of!(Qwen4PleCall, wq))))?;
        a.add(r9, rbp)?;
        constant(a, xmm15, 1.0)?;
        a.xorpd(xmm12, xmm12)?;
        a.xor(r15d, r15d)?;
        a.set_label(&mut p2)?;
        a.movss(xmm1, dword_ptr(r13 + r15 * 4))?;
        a.mulss(xmm1, xmm10)?;
        load_bf16(a, xmm2, r8 + r15 * 2)?;
        a.addss(xmm2, xmm15)?;
        a.mulss(xmm1, xmm2)?;
        a.movss(xmm3, dword_ptr(r14 + r15 * 4))?;
        a.mulss(xmm3, xmm11)?;
        load_bf16(a, xmm2, r9 + r15 * 2)?;
        a.addss(xmm2, xmm15)?;
        a.mulss(xmm3, xmm2)?;
        a.mulss(xmm1, xmm3)?;
        a.cvtss2sd(xmm1, xmm1)?;
        a.addsd(xmm12, xmm1)?;
        a.inc(r15)?;
        a.cmp(r15, h as i32)?;
        a.jb(p2)?;
        // g = dot / √h; sign(g)·√max(|g|, 1e-6) (sign(0) = 0); xmm13 = σ(g).
        a.cvtsd2ss(xmm12, xmm12)?;
        constant(a, xmm1, (h as f32).sqrt())?;
        a.divss(xmm12, xmm1)?;
        a.movd(eax, xmm12)?;
        a.mov(ecx, eax)?;
        a.and(eax, 0x7fff_ffffu32 as i32)?;
        a.movd(xmm0, eax)?;
        constant(a, xmm1, 1e-6)?;
        a.maxss(xmm0, xmm1)?;
        a.sqrtss(xmm0, xmm0)?;
        a.movd(eax, xmm12)?;
        a.test(eax, 0x7fff_ffffu32 as i32)?;
        a.jne(positive)?;
        a.xorps(xmm0, xmm0)?;
        a.jmp(signed)?;
        a.set_label(&mut positive)?;
        a.test(ecx, ecx)?;
        a.jns(signed)?;
        a.movd(eax, xmm0)?;
        a.xor(eax, 0x8000_0000u32)?;
        a.movd(xmm0, eax)?;
        a.set_label(&mut signed)?;
        a.call(sig)?;
        a.movaps(xmm13, xmm0)?;
        // Pass 3: Σ (σ(g)·v)² (f64); xmm14 = 1 / rms(gv).
        a.mov(r9, qword_ptr(rbx + field(offset_of!(Qwen4PleCall, kv))))?;
        a.add(r9, (hc * h * 4) as i32)?;
        a.xorpd(xmm14, xmm14)?;
        a.xor(r15d, r15d)?;
        a.set_label(&mut p3)?;
        a.movss(xmm1, dword_ptr(r9 + r15 * 4))?;
        a.mulss(xmm1, xmm13)?;
        a.cvtss2sd(xmm1, xmm1)?;
        a.mulsd(xmm1, xmm1)?;
        a.addsd(xmm14, xmm1)?;
        a.inc(r15)?;
        a.cmp(r15, h as i32)?;
        a.jb(p3)?;
        a.cvtsd2ss(xmm14, xmm14)?;
        constant(a, xmm1, h as f32)?;
        a.divss(xmm14, xmm1)?;
        constant(a, xmm1, eps)?;
        a.addss(xmm14, xmm1)?;
        a.sqrtss(xmm14, xmm14)?;
        constant(a, xmm1, 1.0)?;
        a.divss(xmm1, xmm14)?;
        a.movaps(xmm14, xmm1)?;
        // Pass 4: per channel, the conv, the stream, the history. r8 = wc of the stream, r9 = v,
        // r14 = the stream, r13 = the channel's taps, r12 = its history.
        a.mov(r8, qword_ptr(rbx + field(offset_of!(Qwen4PleCall, wc))))?;
        a.add(r8, rbp)?;
        a.imul_3(rax, rsi, (h * taps * 4) as i32)?;
        a.mov(r13, qword_ptr(rbx + field(offset_of!(Qwen4PleCall, conv))))?;
        a.add(r13, rax)?;
        a.imul_3(rax, rsi, (h * hist * 4) as i32)?;
        a.mov(r12, qword_ptr(rbx + field(offset_of!(Qwen4PleCall, state))))?;
        a.add(r12, rax)?;
        a.xor(r15d, r15d)?;
        a.set_label(&mut p4)?;
        // xmm7 = gv, xmm15 = gvn.
        a.movss(xmm7, dword_ptr(r9 + r15 * 4))?;
        a.mulss(xmm7, xmm13)?;
        a.movaps(xmm15, xmm7)?;
        a.mulss(xmm15, xmm14)?;
        load_bf16(a, xmm2, r8 + r15 * 2)?;
        constant(a, xmm1, 1.0)?;
        a.addss(xmm2, xmm1)?;
        a.mulss(xmm15, xmm2)?;
        // conv = Σ_j w[j]·x_j, j = 0..taps, x_j `(taps − 1 − j)·dil` steps back (the current one
        // last); xmm12.
        a.xorps(xmm12, xmm12)?;
        for j in 0..taps {
            a.movss(xmm1, dword_ptr(r13 + (4 * j) as i32))?;
            if j + 1 == taps {
                a.mulss(xmm1, xmm15)?;
            } else {
                let back = (taps - 1 - j) * dilation;
                a.mulss(xmm1, dword_ptr(r12 + (4 * (hist - back)) as i32))?;
            }
            a.addss(xmm12, xmm1)?;
        }
        a.movaps(xmm0, xmm12)?;
        a.call(sig)?;
        a.mulss(xmm0, xmm12)?;
        a.movaps(xmm1, xmm7)?;
        a.addss(xmm1, xmm0)?;
        a.addss(xmm1, dword_ptr(r14 + r15 * 4))?;
        a.movss(dword_ptr(r14 + r15 * 4), xmm1)?;
        for m in 0..hist - 1 {
            a.mov(eax, dword_ptr(r12 + (4 * (m + 1)) as i32))?;
            a.mov(dword_ptr(r12 + (4 * m) as i32), eax)?;
        }
        a.movss(dword_ptr(r12 + (4 * (hist - 1)) as i32), xmm15)?;
        a.add(r13, (taps * 4) as i32)?;
        a.add(r12, (hist * 4) as i32)?;
        a.inc(r15)?;
        a.cmp(r15, h as i32)?;
        a.jb(p4)?;
        for r in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        a.ret()?;
        emit_sigmoid(a, &mut sig, fma)
    })
}

// ── The block prefill: several rows per block ───────────────────────────────

/// The integer argument registers, in order.
const ARGS: [AsmRegister64; 6] = [rdi, rsi, rdx, rcx, r8, r9];

/// The prologue of a row kernel: the task index (in argument `task`) split into its row (`task /
/// tiles`) and its tile (`task % tiles`), argument `i` moved by `row · row_stride + tile ·
/// tile_stride` bytes for each `(i, row_stride, tile_stride)`; the other arguments kept. Clobbers
/// rax, r10, r11.
fn rows_split(
    a: &mut CodeAssembler,
    task: usize,
    tiles: usize,
    moves: &[(usize, usize, usize)],
) -> Result<(), IcedError> {
    a.mov(rax, ARGS[task])?;
    let keeps_rdx = moves.iter().any(|m| m.0 == 2);
    if keeps_rdx {
        a.mov(r11, rdx)?;
    }
    a.xor(edx, edx)?;
    a.mov(r10, tiles as u64)?;
    a.div(r10)?;
    a.mov(r10, rdx)?;
    for &(i, row, tile) in moves {
        let reg = if i == 2 { r11 } else { ARGS[i] };
        if row != 0 {
            a.imul_3(rdx, rax, row as i32)?;
            a.add(reg, rdx)?;
        }
        if tile != 0 {
            a.imul_3(rdx, r10, tile as i32)?;
            a.add(reg, rdx)?;
        }
    }
    if keeps_rdx {
        a.mov(rdx, r11)?;
    }
    Ok(())
}

/// One of the row kernels of a block of several rows ([`Qwen4Rows`]).
pub(crate) fn rows(kind: Qwen4Rows, fma: bool) -> Result<GeneratedKernel, ExecutionError> {
    let big = |n: usize| n == 0 || n > (i32::MAX as usize) / 16;
    match kind {
        Qwen4Rows::Norm { hc, h } => {
            if big(hc * h) {
                return Err(ExecutionError(format!(
                    "no Qwen4 stream norm rows of {hc} × {h}"
                )));
            }
            assemble(|a| {
                rows_split(
                    a,
                    3,
                    hc,
                    &[
                        (0, hc * h * 4, h * 4),
                        (1, 0, h * 2),
                        (2, hc * h * 2, h * 2),
                    ],
                )?;
                hc_norm_body(a, h)
            })
        }
        Qwen4Rows::Mix { hc, h, count } => {
            if big(hc * h) || count == 0 || !h.is_multiple_of(count) {
                return Err(ExecutionError(format!(
                    "no Qwen4 mix rows of {hc} × {h} by {count}"
                )));
            }
            assemble(|a| {
                rows_split(
                    a,
                    4,
                    h / count,
                    &[
                        (1, hc * h * 4, count * 4),
                        (2, hc * h * 2, count * 2),
                        (3, h * 2, count * 2),
                    ],
                )?;
                hc_mix_body(a, hc, h, count, fma)
            })
        }
        Qwen4Rows::Init { hc, h } => {
            if big(hc * h) {
                return Err(ExecutionError(format!(
                    "no Qwen4 stream init rows of {hc} × {h}"
                )));
            }
            assemble(|a| {
                rows_split(a, 2, hc, &[(0, hc * h * 4, h * 4), (1, h * 2, 0)])?;
                hc_init_body(a, h)
            })
        }
        Qwen4Rows::Inject { hc, h, zero_len } => {
            if big(hc * h) || hc > 16 {
                return Err(ExecutionError(format!(
                    "no Qwen4 injection rows of {hc} × {h}"
                )));
            }
            assemble(|a| {
                let mut moves = vec![(1, hc * h * 4, h * 4), (2, h * 2, 0), (3, 16 * 4, 4)];
                if zero_len > 0 {
                    moves.push((4, h * 2, zero_len * 2));
                }
                rows_split(a, 5, hc, &moves)?;
                hc_inject_body(a, h, zero_len, fma)
            })
        }
        Qwen4Rows::Scores { layout, experts } => {
            if layout == 0
                || experts == 0
                || !experts.is_multiple_of(16)
                || experts * layout * 32 > i32::MAX as usize
            {
                return Err(ExecutionError(format!(
                    "no gather of the scores of {experts} experts over {layout} rows"
                )));
            }
            // bf16 scores: 16 of a block are 32 bytes.
            assemble(|a| {
                rows_split(a, 2, 1, &[(0, 32, 0), (1, experts * 2, 0)])?;
                for j in 0..experts / 16 {
                    let at = (j * layout * 32) as i32;
                    a.movups(xmm0, xmmword_ptr(rdi + at))?;
                    a.movups(xmm1, xmmword_ptr(rdi + at + 16))?;
                    a.movups(xmmword_ptr(rsi + (j * 32) as i32), xmm0)?;
                    a.movups(xmmword_ptr(rsi + (j * 32 + 16) as i32), xmm1)?;
                }
                a.ret()
            })
        }
        Qwen4Rows::NormStreams { .. }
        | Qwen4Rows::InjectNorm { .. }
        | Qwen4Rows::InjectNormStream { .. } => rows_with(kind, fma, true),
        Qwen4Rows::PleGate { hc, h, eps } => ple_gate_rows(hc, h, eps, fma),
        Qwen4Rows::PleConv {
            hc,
            h,
            taps,
            dilation,
            chunk,
        } => ple_conv_rows(hc, h, taps, dilation, chunk, fma),
        Qwen4Rows::Split { lowrank } => {
            if lowrank == 0 || (lowrank + 16) * 4 > i32::MAX as usize / 4 {
                return Err(ExecutionError(format!("no split of {lowrank} + 16")));
            }
            assemble(|a| {
                rows_split(
                    a,
                    3,
                    1,
                    &[(0, (lowrank + 16) * 4, 0), (1, lowrank * 4, 0), (2, 64, 0)],
                )?;
                a.mov(r8, rdx)?;
                a.mov(rax, rsi)?;
                a.mov(rsi, rdi)?;
                a.mov(rdi, rax)?;
                a.mov(ecx, (lowrank * 4) as u32)?;
                a.rep().movsb()?;
                a.mov(rdi, r8)?;
                a.mov(ecx, 64u32)?;
                a.rep().movsb()?;
                a.ret()
            })
        }
        Qwen4Rows::Copy { bytes } => {
            if bytes == 0 || bytes > i32::MAX as usize {
                return Err(ExecutionError(format!("no copy of {bytes} bytes")));
            }
            assemble(|a| {
                a.mov(rcx, bytes as u64)?;
                a.rep().movsb()?;
                a.ret()
            })
        }
    }
}

/// [`Qwen4Rows::PleGate`]: passes 1 to 3 of [`ple`] on (row, stream), the same operations in the same order;
/// `σ(g)` and `1 / rms(gv)` into `gates[row][stream]`.
fn ple_gate_rows(
    hc: usize,
    h: usize,
    eps: f32,
    fma: bool,
) -> Result<GeneratedKernel, ExecutionError> {
    if hc == 0 || h == 0 || (hc + 1) * h > (i32::MAX as usize) / 8 {
        return Err(ExecutionError(format!(
            "no Qwen4 PLE gate rows of {hc} streams of {h}"
        )));
    }
    let field = |f: usize| f as i32;
    assemble(|a| {
        let mut sig = a.create_label();
        let mut p1 = a.create_label();
        let mut p2 = a.create_label();
        let mut p3 = a.create_label();
        let mut positive = a.create_label();
        let mut signed = a.create_label();
        for r in [rbx, rbp, r12, r13, r14, r15] {
            a.push(r)?;
        }
        a.mov(rbx, rdi)?;
        a.mov(
            rdi,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, tables))),
        )?;
        // [rsp]: the (row, stream)'s gates; [rsp + 8]: the row's value.
        a.sub(rsp, 16)?;
        a.lea(rax, ptr(rsi * 8))?;
        a.add(
            rax,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, gates))),
        )?;
        a.mov(qword_ptr(rsp), rax)?;
        a.mov(rax, rsi)?;
        a.xor(edx, edx)?;
        a.mov(rcx, hc as u64)?;
        a.div(rcx)?; // rax = row, rdx = stream
        a.imul_3(rcx, rax, (h * 4) as i32)?;
        a.add(
            rcx,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, values))),
        )?;
        a.mov(qword_ptr(rsp + 8), rcx)?;
        // r12 = row · hc·h·4 + s·h·4, rbp = s·h·2.
        a.imul_3(r12, rax, (hc * h * 4) as i32)?;
        a.imul_3(rcx, rdx, (h * 4) as i32)?;
        a.add(r12, rcx)?;
        a.imul_3(rbp, rdx, (h * 2) as i32)?;
        // Pass 1: Σk², Σq² (f64).
        a.mov(
            r13,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, keys))),
        )?;
        a.add(r13, r12)?;
        a.mov(
            r14,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, streams))),
        )?;
        a.add(r14, r12)?;
        a.xorpd(xmm8, xmm8)?;
        a.xorpd(xmm9, xmm9)?;
        a.xor(r15d, r15d)?;
        a.set_label(&mut p1)?;
        a.cvtss2sd(xmm1, dword_ptr(r13 + r15 * 4))?;
        a.mulsd(xmm1, xmm1)?;
        a.addsd(xmm8, xmm1)?;
        a.cvtss2sd(xmm1, dword_ptr(r14 + r15 * 4))?;
        a.mulsd(xmm1, xmm1)?;
        a.addsd(xmm9, xmm1)?;
        a.inc(r15)?;
        a.cmp(r15, h as i32)?;
        a.jb(p1)?;
        for (acc, inv) in [(xmm8, xmm10), (xmm9, xmm11)] {
            a.cvtsd2ss(acc, acc)?;
            constant(a, xmm1, h as f32)?;
            a.divss(acc, xmm1)?;
            constant(a, xmm1, eps)?;
            a.addss(acc, xmm1)?;
            a.sqrtss(acc, acc)?;
            constant(a, inv, 1.0)?;
            a.divss(inv, acc)?;
        }
        // Pass 2: Σ kn·qn (f64).
        a.mov(r8, qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, wk))))?;
        a.add(r8, rbp)?;
        a.mov(r9, qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, wq))))?;
        a.add(r9, rbp)?;
        constant(a, xmm15, 1.0)?;
        a.xorpd(xmm12, xmm12)?;
        a.xor(r15d, r15d)?;
        a.set_label(&mut p2)?;
        a.movss(xmm1, dword_ptr(r13 + r15 * 4))?;
        a.mulss(xmm1, xmm10)?;
        load_bf16(a, xmm2, r8 + r15 * 2)?;
        a.addss(xmm2, xmm15)?;
        a.mulss(xmm1, xmm2)?;
        a.movss(xmm3, dword_ptr(r14 + r15 * 4))?;
        a.mulss(xmm3, xmm11)?;
        load_bf16(a, xmm2, r9 + r15 * 2)?;
        a.addss(xmm2, xmm15)?;
        a.mulss(xmm3, xmm2)?;
        a.mulss(xmm1, xmm3)?;
        a.cvtss2sd(xmm1, xmm1)?;
        a.addsd(xmm12, xmm1)?;
        a.inc(r15)?;
        a.cmp(r15, h as i32)?;
        a.jb(p2)?;
        a.cvtsd2ss(xmm12, xmm12)?;
        constant(a, xmm1, (h as f32).sqrt())?;
        a.divss(xmm12, xmm1)?;
        a.movd(eax, xmm12)?;
        a.mov(ecx, eax)?;
        a.and(eax, 0x7fff_ffffu32 as i32)?;
        a.movd(xmm0, eax)?;
        constant(a, xmm1, 1e-6)?;
        a.maxss(xmm0, xmm1)?;
        a.sqrtss(xmm0, xmm0)?;
        a.movd(eax, xmm12)?;
        a.test(eax, 0x7fff_ffffu32 as i32)?;
        a.jne(positive)?;
        a.xorps(xmm0, xmm0)?;
        a.jmp(signed)?;
        a.set_label(&mut positive)?;
        a.test(ecx, ecx)?;
        a.jns(signed)?;
        a.movd(eax, xmm0)?;
        a.xor(eax, 0x8000_0000u32)?;
        a.movd(xmm0, eax)?;
        a.set_label(&mut signed)?;
        a.call(sig)?;
        a.movaps(xmm13, xmm0)?;
        // Pass 3: Σ (σ(g)·v)² (f64); xmm14 = 1 / rms(gv).
        a.mov(r9, qword_ptr(rsp + 8))?;
        a.xorpd(xmm14, xmm14)?;
        a.xor(r15d, r15d)?;
        a.set_label(&mut p3)?;
        a.movss(xmm1, dword_ptr(r9 + r15 * 4))?;
        a.mulss(xmm1, xmm13)?;
        a.cvtss2sd(xmm1, xmm1)?;
        a.mulsd(xmm1, xmm1)?;
        a.addsd(xmm14, xmm1)?;
        a.inc(r15)?;
        a.cmp(r15, h as i32)?;
        a.jb(p3)?;
        a.cvtsd2ss(xmm14, xmm14)?;
        constant(a, xmm1, h as f32)?;
        a.divss(xmm14, xmm1)?;
        constant(a, xmm1, eps)?;
        a.addss(xmm14, xmm1)?;
        a.sqrtss(xmm14, xmm14)?;
        constant(a, xmm1, 1.0)?;
        a.divss(xmm1, xmm14)?;
        a.mov(rax, qword_ptr(rsp))?;
        a.movss(dword_ptr(rax), xmm13)?;
        a.movss(dword_ptr(rax + 4), xmm1)?;
        a.add(rsp, 16)?;
        for r in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        a.ret()?;
        emit_sigmoid(a, &mut sig, fma)
    })
}

/// [`Qwen4Rows::PleConv`]: pass 4 of [`ple`] on the `chunk` channels of the task (one stream's), the block's rows in
/// order, each with its (row, stream)'s gates: the same operations in the same order as the decode
/// row after row.
fn ple_conv_rows(
    hc: usize,
    h: usize,
    taps: usize,
    dilation: usize,
    chunk: usize,
    fma: bool,
) -> Result<GeneratedKernel, ExecutionError> {
    let hist = (taps.max(1) - 1) * dilation;
    if hc == 0
        || h == 0
        || taps < 2
        || dilation == 0
        || chunk == 0
        || !h.is_multiple_of(chunk)
        || (hc + 1) * h * taps.max(hist) > (i32::MAX as usize) / 8
        || hist * 4 > 4096
    {
        return Err(ExecutionError(format!(
            "no Qwen4 PLE conv rows of {hc} streams of {h}, {taps} taps at dilation {dilation}"
        )));
    }
    let field = |f: usize| f as i32;
    assemble(|a| {
        let mut sig = a.create_label();
        let mut row = a.create_label();
        let mut p4 = a.create_label();
        let mut done = a.create_label();
        for r in [rbx, rbp, r12, r13, r14, r15] {
            a.push(r)?;
        }
        // [rsp]: the stream; [rsp + 8]: the first channel in it; [rsp + 16]: the row; [rsp + 24]: the rows;
        // [rsp + 32]: the end channel.
        a.sub(rsp, 40)?;
        a.mov(rbx, rdi)?;
        a.mov(
            rdi,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, tables))),
        )?;
        a.imul_3(rax, rsi, chunk as i32)?;
        a.xor(edx, edx)?;
        a.mov(rcx, h as u64)?;
        a.div(rcx)?;
        a.mov(qword_ptr(rsp), rax)?;
        a.mov(qword_ptr(rsp + 8), rdx)?;
        a.add(rdx, chunk as i32)?;
        a.mov(qword_ptr(rsp + 32), rdx)?;
        a.mov(qword_ptr(rsp + 16), 0)?;
        a.mov(
            rax,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, rows))),
        )?;
        a.mov(rax, qword_ptr(rax))?;
        a.mov(qword_ptr(rsp + 24), rax)?;
        a.test(rax, rax)?;
        a.je(done)?;
        a.set_label(&mut row)?;
        // xmm13 = σ(g), xmm14 = 1 / rms(gv) of (row, stream).
        a.mov(rax, qword_ptr(rsp + 16))?;
        a.imul_3(rax, rax, hc as i32)?;
        a.add(rax, qword_ptr(rsp))?;
        a.mov(
            rcx,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, gates))),
        )?;
        a.movss(xmm13, dword_ptr(rcx + rax * 8))?;
        a.movss(xmm14, dword_ptr(rcx + rax * 8 + 4))?;
        // r8 = wc of the stream, r9 = the row's value, r14 = the row's stream, r13 = the first
        // channel's taps, r12 = its history, r15 = the channel in the stream.
        a.mov(rax, qword_ptr(rsp))?;
        a.imul_3(rcx, rax, (h * 2) as i32)?;
        a.mov(r8, qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, wc))))?;
        a.add(r8, rcx)?;
        a.imul_3(rcx, rax, (h * 4) as i32)?;
        a.mov(
            r14,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, streams))),
        )?;
        a.add(r14, rcx)?;
        a.mov(rdx, qword_ptr(rsp + 16))?;
        a.imul_3(rcx, rdx, (hc * h * 4) as i32)?;
        a.add(r14, rcx)?;
        a.imul_3(rcx, rdx, (h * 4) as i32)?;
        a.mov(
            r9,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, values))),
        )?;
        a.add(r9, rcx)?;
        // The channel s·h + first.
        a.imul_3(rax, rax, h as i32)?;
        a.add(rax, qword_ptr(rsp + 8))?;
        a.imul_3(rcx, rax, (taps * 4) as i32)?;
        a.mov(
            r13,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, conv))),
        )?;
        a.add(r13, rcx)?;
        a.imul_3(rcx, rax, (hist * 4) as i32)?;
        a.mov(
            r12,
            qword_ptr(rbx + field(offset_of!(Qwen4PleRowsCall, state))),
        )?;
        a.add(r12, rcx)?;
        a.mov(r15, qword_ptr(rsp + 8))?;
        a.set_label(&mut p4)?;
        a.movss(xmm7, dword_ptr(r9 + r15 * 4))?;
        a.mulss(xmm7, xmm13)?;
        a.movaps(xmm15, xmm7)?;
        a.mulss(xmm15, xmm14)?;
        load_bf16(a, xmm2, r8 + r15 * 2)?;
        constant(a, xmm1, 1.0)?;
        a.addss(xmm2, xmm1)?;
        a.mulss(xmm15, xmm2)?;
        a.xorps(xmm12, xmm12)?;
        for j in 0..taps {
            a.movss(xmm1, dword_ptr(r13 + (4 * j) as i32))?;
            if j + 1 == taps {
                a.mulss(xmm1, xmm15)?;
            } else {
                let back = (taps - 1 - j) * dilation;
                a.mulss(xmm1, dword_ptr(r12 + (4 * (hist - back)) as i32))?;
            }
            a.addss(xmm12, xmm1)?;
        }
        a.movaps(xmm0, xmm12)?;
        a.call(sig)?;
        a.mulss(xmm0, xmm12)?;
        a.movaps(xmm1, xmm7)?;
        a.addss(xmm1, xmm0)?;
        a.addss(xmm1, dword_ptr(r14 + r15 * 4))?;
        a.movss(dword_ptr(r14 + r15 * 4), xmm1)?;
        for m in 0..hist - 1 {
            a.mov(eax, dword_ptr(r12 + (4 * (m + 1)) as i32))?;
            a.mov(dword_ptr(r12 + (4 * m) as i32), eax)?;
        }
        a.movss(dword_ptr(r12 + (4 * (hist - 1)) as i32), xmm15)?;
        a.add(r13, (taps * 4) as i32)?;
        a.add(r12, (hist * 4) as i32)?;
        a.inc(r15)?;
        a.cmp(r15, qword_ptr(rsp + 32))?;
        a.jb(p4)?;
        a.mov(rax, qword_ptr(rsp + 16))?;
        a.inc(rax)?;
        a.mov(qword_ptr(rsp + 16), rax)?;
        a.cmp(rax, qword_ptr(rsp + 24))?;
        a.jb(row)?;
        a.set_label(&mut done)?;
        a.add(rsp, 40)?;
        for r in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        a.ret()?;
        emit_sigmoid(a, &mut sig, fma)
    })
}

// ── The same kernels on 8 lanes (AVX2 + FMA, `Knobs::qwen4_simd`) ─────────────
//
// Every value goes through the operations of the scalar body, in its order: the σ of `emit_sigmoid`
// with the exponential of `math::exp_body` (fma form) on four f64 lanes (`vcvtps2pd`, the same FMA,
// the table by `vpgatherqq`, `vcvtpd2ps`), its special inputs (|x| ≥ 88: +inf above 88.72284, 0
// below −103.972084, NaN as x + x) blended after; the bf16 rounding of `store_bf16` on dwords.
// Hence the bits of the scalar bodies.

/// The frame of a vector body: constants broadcast to 32 bytes at `rbp − FRAME + slot · 32`.
const FRAME: i32 = 12 * 32;
const S_SIGN: i32 = 0;
const S_ONE: i32 = 1;
const S_HUGE: i32 = 2;
const S_TINY: i32 = 3;
const S_INF: i32 = 4;
const S_E2: i32 = 5;
const S_C31: i32 = 6;
const S_LSB: i32 = 7;
const S_RND: i32 = 8;
const S_SCALE: i32 = 9;

fn slot(k: i32) -> AsmMemoryOperand {
    ymmword_ptr(rbp - FRAME + k * 32)
}

/// `push rbp; mov rbp, rsp; sub rsp, FRAME`, the constants of [`vsig`] and of [`vstore_bf16`] in
/// the frame and in `ymm9`–`ymm13` (INV, SHIFT, 1.0, E0, E1 as f64), `xmm0` (an argument: 1/hc)
/// broadcast into `S_SCALE`. Clobbers `rax`, `r11`, `ymm0`, `ymm1`.
fn vframe(a: &mut CodeAssembler) -> Result<(), IcedError> {
    use super::math_data::{E0, E1, E2, INV, SHIFT};
    a.push(rbp)?;
    a.mov(rbp, rsp)?;
    a.sub(rsp, FRAME)?;
    a.vbroadcastss(ymm1, xmm0)?;
    a.vmovups(slot(S_SCALE), ymm1)?;
    for (k, bits) in [
        (S_SIGN, 0x8000_0000u32),
        (S_ONE, 1.0f32.to_bits()),
        (S_HUGE, 88.722_84_f32.to_bits()),
        (S_TINY, (-103.972_084_f32).to_bits()),
        (S_INF, 0x7f80_0000),
        (S_LSB, 1),
        (S_RND, 0x7fff),
    ] {
        a.mov(eax, bits)?;
        a.vmovd(xmm1, eax)?;
        a.vbroadcastss(ymm1, xmm1)?;
        a.vmovups(slot(k), ymm1)?;
    }
    for (k, bits) in [(S_E2, E2), (S_C31, 31u64)] {
        a.mov(r11, bits)?;
        a.vmovq(xmm1, r11)?;
        a.vbroadcastsd(ymm1, xmm1)?;
        a.vmovups(slot(k), ymm1)?;
    }
    for (r, bits) in [
        (ymm9, INV),
        (ymm10, SHIFT),
        (ymm11, 1.0f64.to_bits()),
        (ymm12, E0),
        (ymm13, E1),
    ] {
        a.mov(r11, bits)?;
        a.vmovq(xmm1, r11)?;
        a.vbroadcastsd(r, xmm1)?;
    }
    Ok(())
}

fn vframe_end(a: &mut CodeAssembler) -> Result<(), IcedError> {
    a.mov(rsp, rbp)?;
    a.pop(rbp)?;
    a.vzeroupper()?;
    a.ret()
}

/// `ymm2` ← the f64 core of `math::exp_body` on the four f64 of `ymm1` (tables in `rdi`); clobbers
/// `ymm1`, `ymm3`–`ymm6`.
fn vexp_core(a: &mut CodeAssembler) -> Result<(), IcedError> {
    a.vmovapd(ymm2, ymm9)?;
    a.vfmadd213pd(ymm2, ymm1, ymm10)?; // kd = INV·z + SHIFT
    a.vpand(ymm5, ymm2, slot(S_C31))?; // i = ki & 31
    a.vpsllq(ymm4, ymm2, 47)?; // t = ki << 47
    a.vsubpd(ymm2, ymm2, ymm10)?; // kd − SHIFT
    a.vmovapd(ymm3, ymm9)?;
    a.vfmsub213pd(ymm3, ymm1, ymm2)?; // r = INV·z − kd
    a.vpcmpeqd(ymm6, ymm6, ymm6)?;
    a.vpgatherqq_3(ymm1, qword_ptr(rdi + ymm5 * 8), ymm6)?; // T[i]
    a.vpaddq(ymm4, ymm4, ymm1)?; // s = t + T[i]
    a.vmovapd(ymm2, ymm12)?;
    a.vfmadd213pd(ymm2, ymm3, ymm13)?; // p = r·E0 + E1
    a.vmulpd(ymm5, ymm3, ymm3)?; // r²
    a.vfmadd132pd(ymm3, ymm11, slot(S_E2))?; // q = r·E2 + 1
    a.vfmadd132pd(ymm2, ymm3, ymm5)?; // y = p·r² + q
    a.vmulpd(ymm2, ymm2, ymm4)
}

/// The local routine `vsig`: `ymm0` ← σ(`ymm0`) on 8 f32 lanes, the bits of `emit_sigmoid`; tables
/// in `rdi`, the frame of [`vframe`]. Clobbers `ymm1`–`ymm8`.
fn emit_vsig(a: &mut CodeAssembler, label: &mut CodeLabel) -> Result<(), IcedError> {
    a.set_label(label)?;
    a.vxorps(ymm0, ymm0, slot(S_SIGN))?;
    a.vmovaps(ymm7, ymm0)?;
    a.vcvtps2pd(ymm1, xmm0)?;
    vexp_core(a)?;
    a.vcvtpd2ps(xmm8, ymm2)?;
    a.vextractf128(xmm1, ymm7, 1)?;
    a.vcvtps2pd(ymm1, xmm1)?;
    vexp_core(a)?;
    a.vcvtpd2ps(xmm2, ymm2)?;
    a.vinsertf128(ymm8, ymm8, xmm2, 1)?;
    // The special inputs.
    a.vcmpps(ymm1, ymm7, slot(S_HUGE), 0x1e)?; // > 88.72284 (ordered)
    a.vblendvps(ymm8, ymm8, slot(S_INF), ymm1)?;
    a.vcmpps(ymm1, ymm7, slot(S_TINY), 0x11)?; // < −103.972084 (ordered)
    a.vandnps(ymm8, ymm1, ymm8)?;
    a.vcmpps(ymm1, ymm7, ymm7, 3)?; // NaN
    a.vaddps(ymm2, ymm7, ymm7)?;
    a.vblendvps(ymm8, ymm8, ymm2, ymm1)?;
    // 1 / (1 + e)
    a.vaddps(ymm8, ymm8, slot(S_ONE))?;
    a.vmovups(ymm0, slot(S_ONE))?;
    a.vdivps(ymm0, ymm0, ymm8)?;
    a.ret()
}

/// The 8 f32 of `v` rounded to bf16 at `m` (`store_bf16` on dwords); clobbers `t0`, `t1`; the frame
/// of [`vframe`].
fn vstore_bf16(
    a: &mut CodeAssembler,
    v: AsmRegisterYmm,
    m: AsmMemoryOperand,
    t0: AsmRegisterYmm,
    t1: AsmRegisterYmm,
) -> Result<(), IcedError> {
    a.vpsrld(t0, v, 16)?;
    a.vpand(t0, t0, slot(S_LSB))?;
    a.vpaddd(t1, v, slot(S_RND))?;
    a.vpaddd(t1, t1, t0)?;
    a.vpsrld(t1, t1, 16)?;
    a.vpackusdw(t1, t1, t1)?;
    a.vpermq(t1, t1, 0x08)?;
    let x: AsmRegisterXmm = xmm_of(t1);
    a.vmovdqu(xmmword_ptr(m), x)
}

fn xmm_of(y: AsmRegisterYmm) -> AsmRegisterXmm {
    const Y: [AsmRegisterYmm; 16] = [
        ymm0, ymm1, ymm2, ymm3, ymm4, ymm5, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11, ymm12, ymm13,
        ymm14, ymm15,
    ];
    const X: [AsmRegisterXmm; 16] = [
        xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13,
        xmm14, xmm15,
    ];
    X[Y.iter().position(|r| *r == y).unwrap()]
}

/// `v` ← the 8 bf16 at `m`, widened.
fn vload_bf16(
    a: &mut CodeAssembler,
    v: AsmRegisterYmm,
    m: AsmMemoryOperand,
) -> Result<(), IcedError> {
    a.vpmovzxwd(v, xmmword_ptr(m))?;
    a.vpslld(v, v, 16)
}

/// [`hc_mix_body`] on 8 lanes (`count` a multiple of 8).
fn hc_mix_body_simd(
    a: &mut CodeAssembler,
    hc: usize,
    h: usize,
    count: usize,
) -> Result<(), IcedError> {
    let mut sig = a.create_label();
    let mut next = a.create_label();
    vframe(a)?;
    a.mov(r8, rsi)?;
    a.mov(r9, rdx)?;
    a.mov(r10, rcx)?;
    a.xor(r11d, r11d)?;
    a.set_label(&mut next)?;
    a.vxorps(ymm14, ymm14, ymm14)?;
    for s in 0..hc {
        a.vmovups(ymm0, ymmword_ptr(r8 + r11 * 4 + (s * h * 4) as i32))?;
        a.call(sig)?;
        vload_bf16(a, ymm15, r9 + r11 * 2 + (s * h * 2) as i32)?;
        a.vmulps(ymm0, ymm0, ymm15)?;
        a.vaddps(ymm14, ymm14, ymm0)?;
    }
    a.vmulps(ymm14, ymm14, slot(S_SCALE))?;
    vstore_bf16(a, ymm14, r10 + r11 * 2, ymm1, ymm2)?;
    a.add(r11, 8)?;
    a.cmp(r11, count as i32)?;
    a.jb(next)?;
    vframe_end(a)?;
    emit_vsig(a, &mut sig)
}

/// [`hc_act`]'s body on 8 lanes (`count` a multiple of 8): `(tables, dn, u)`, `xmm0` = `1 / hc`.
fn hc_act_body_simd(a: &mut CodeAssembler, count: usize) -> Result<(), IcedError> {
    let mut sig = a.create_label();
    let mut next = a.create_label();
    vframe(a)?;
    a.mov(r8, rsi)?;
    a.mov(r9, rdx)?;
    a.xor(r10d, r10d)?;
    a.set_label(&mut next)?;
    a.vmovups(ymm0, ymmword_ptr(r8 + r10 * 4))?;
    a.vmulps(ymm0, ymm0, slot(S_SCALE))?;
    a.vmovaps(ymm14, ymm0)?;
    a.call(sig)?;
    a.vmulps(ymm0, ymm0, ymm14)?;
    vstore_bf16(a, ymm0, r9 + r10 * 2, ymm1, ymm2)?;
    a.add(r10, 8)?;
    a.cmp(r10, count as i32)?;
    a.jb(next)?;
    vframe_end(a)?;
    emit_vsig(a, &mut sig)
}

/// [`hc_act_body_simd`] then the `count` values it wrote quantized as `int8::quantize` would
/// (`Knobs::qwen4_act_quant`, one row): `(tables, dn, u, codes, scales)`, `xmm0` = `1 / hc`;
/// `codes` the task's `count` int8, `scales` its `count / 32` `(scale, sum)` pairs. The same bytes
/// as the activation then the quantization node.
pub(crate) fn hc_act_quant(count: usize) -> Result<GeneratedKernel, ExecutionError> {
    if count == 0
        || !count.is_multiple_of(crate::jit::int8::GROUP)
        || count > (i32::MAX as usize) / 8
    {
        return Err(ExecutionError(format!(
            "no Qwen4 mixer activation and quantization of {count}"
        )));
    }
    assemble(|a| {
        let mut sig = a.create_label();
        let mut next = a.create_label();
        a.push(rbx)?;
        a.push(r12)?;
        a.mov(rbx, rcx)?;
        a.mov(r12, r8)?;
        vframe(a)?;
        a.mov(r8, rsi)?;
        a.mov(r9, rdx)?;
        a.xor(r10d, r10d)?;
        a.set_label(&mut next)?;
        a.vmovups(ymm0, ymmword_ptr(r8 + r10 * 4))?;
        a.vmulps(ymm0, ymm0, slot(S_SCALE))?;
        a.vmovaps(ymm14, ymm0)?;
        a.call(sig)?;
        a.vmulps(ymm0, ymm0, ymm14)?;
        vstore_bf16(a, ymm0, r9 + r10 * 2, ymm1, ymm2)?;
        a.add(r10, 8)?;
        a.cmp(r10, count as i32)?;
        a.jb(next)?;
        a.mov(r8, r9)?;
        a.mov(r10, rbx)?;
        a.mov(r11, r12)?;
        super::int8::emit_groups(a, count / crate::jit::int8::GROUP)?;
        a.mov(rsp, rbp)?;
        a.pop(rbp)?;
        a.vzeroupper()?;
        a.pop(r12)?;
        a.pop(rbx)?;
        a.ret()?;
        emit_vsig(a, &mut sig)
    })
}

/// [`hc_inject_body`] with its loops on 8 lanes (`h` a multiple of 8, `zero_len` of 16): the gate
/// by the scalar σ.
fn hc_inject_body_simd(
    a: &mut CodeAssembler,
    h: usize,
    zero_len: usize,
    fma: bool,
) -> Result<(), IcedError> {
    let mut sig = a.create_label();
    let mut next = a.create_label();
    let mut skip = a.create_label();
    let mut zero = a.create_label();
    a.push(rbx)?;
    a.mov(r9, rsi)?;
    a.mov(r10, rdx)?;
    a.mov(rbx, r8)?;
    a.movaps(xmm7, xmm0)?;
    a.movss(xmm0, dword_ptr(rcx))?;
    a.mulss(xmm0, xmm7)?;
    a.call(sig)?;
    a.addss(xmm0, xmm0)?;
    a.vbroadcastss(ymm8, xmm0)?;
    a.xor(r11d, r11d)?;
    a.set_label(&mut next)?;
    a.vpmovzxwd(ymm1, xmmword_ptr(r10 + r11 * 2))?;
    a.vpslld(ymm1, ymm1, 16)?;
    a.vmulps(ymm1, ymm1, ymm8)?;
    a.vaddps(ymm1, ymm1, ymmword_ptr(r9 + r11 * 4))?;
    a.vmovups(ymmword_ptr(r9 + r11 * 4), ymm1)?;
    a.add(r11, 8)?;
    a.cmp(r11, h as i32)?;
    a.jb(next)?;
    if zero_len > 0 {
        a.test(rbx, rbx)?;
        a.je(skip)?;
        a.vpxor(ymm1, ymm1, ymm1)?;
        a.xor(r11d, r11d)?;
        a.set_label(&mut zero)?;
        a.vmovdqu(ymmword_ptr(rbx + r11 * 2), ymm1)?;
        a.add(r11, 16)?;
        a.cmp(r11, zero_len as i32)?;
        a.jb(zero)?;
    }
    a.set_label(&mut skip)?;
    a.pop(rbx)?;
    a.vzeroupper()?;
    a.ret()?;
    emit_sigmoid(a, &mut sig, fma)
}

/// [`hc_norm_body`] on `streams` streams (≤ 4, `x` by `h` f32, `w` and `hn` by `h` bf16): the f64
/// sums of squares interleaved, each in its order (`vfmadd231sd`: `x²` is exact in f64, so `acc +
/// x²` rounds once as `mulsd` then `addsd`); the apply pass on 8 lanes (`h` a multiple of 8). `(x,
/// w, hn)`, `xmm0` = eps.
fn hc_norm_body_simd(a: &mut CodeAssembler, h: usize, streams: usize) -> Result<(), IcedError> {
    const ACC: [AsmRegisterXmm; 4] = [xmm1, xmm2, xmm3, xmm4];
    const TMP: [AsmRegisterXmm; 4] = [xmm5, xmm6, xmm7, xmm8];
    let mut sum = a.create_label();
    for s in 0..streams {
        a.vxorpd(ACC[s], ACC[s], ACC[s])?;
    }
    a.xor(eax, eax)?;
    a.set_label(&mut sum)?;
    for s in 0..streams {
        a.vcvtss2sd(
            TMP[s],
            TMP[s],
            dword_ptr(rdi + rax * 4 + (s * h * 4) as i32),
        )?;
        a.vfmadd231sd(ACC[s], TMP[s], TMP[s])?;
    }
    a.inc(rax)?;
    a.cmp(rax, h as i32)?;
    a.jb(sum)?;
    // r = 1 / sqrt(Σ / h + eps), as the scalar body.
    a.mov(eax, (h as f32).to_bits())?;
    a.vmovd(xmm9, eax)?;
    a.mov(eax, 1.0f32.to_bits())?;
    a.vmovd(xmm10, eax)?;
    for s in 0..streams {
        a.vcvtsd2ss(ACC[s], ACC[s], ACC[s])?;
        a.vdivss(ACC[s], ACC[s], xmm9)?;
        a.vaddss(ACC[s], ACC[s], xmm0)?;
        a.vsqrtss(ACC[s], ACC[s], ACC[s])?;
        a.vdivss(ACC[s], xmm10, ACC[s])?;
    }
    // Constants of the apply pass: 1.0, 1, 0x7fff.
    a.vbroadcastss(ymm12, xmm10)?;
    a.mov(eax, 1)?;
    a.vmovd(xmm13, eax)?;
    a.vbroadcastss(ymm13, xmm13)?;
    a.mov(eax, 0x7fff)?;
    a.vmovd(xmm14, eax)?;
    a.vbroadcastss(ymm14, xmm14)?;
    for s in 0..streams {
        let mut apply = a.create_label();
        let (xo, wo) = ((s * h * 4) as i32, (s * h * 2) as i32);
        a.vbroadcastss(ymm9, ACC[s])?;
        a.xor(eax, eax)?;
        a.set_label(&mut apply)?;
        a.vmulps(ymm10, ymm9, ymmword_ptr(rdi + rax * 4 + xo))?; // x · r
        a.vpmovzxwd(ymm11, xmmword_ptr(rsi + rax * 2 + wo))?;
        a.vpslld(ymm11, ymm11, 16)?;
        a.vaddps(ymm11, ymm11, ymm12)?; // 1 + w
        a.vmulps(ymm10, ymm10, ymm11)?;
        // bf16, nearest even
        a.vpsrld(ymm5, ymm10, 16)?;
        a.vpand(ymm5, ymm5, ymm13)?;
        a.vpaddd(ymm6, ymm10, ymm14)?;
        a.vpaddd(ymm6, ymm6, ymm5)?;
        a.vpsrld(ymm6, ymm6, 16)?;
        a.vpackusdw(ymm6, ymm6, ymm6)?;
        a.vpermq(ymm6, ymm6, 0x08)?;
        a.vmovdqu(xmmword_ptr(rdx + rax * 2 + wo), xmm6)?;
        a.add(rax, 8)?;
        a.cmp(rax, h as i32)?;
        a.jb(apply)?;
    }
    a.vzeroupper()?;
    a.ret()
}

/// The stream norm, [`hc_norm`] or its 8-lane body.
pub(crate) fn hc_norm_with(h: usize, simd: bool) -> Result<GeneratedKernel, ExecutionError> {
    if !simd || !h.is_multiple_of(8) {
        return hc_norm(h);
    }
    if h > (i32::MAX as usize) / 16 {
        return Err(ExecutionError(format!("no Qwen4 stream norm of {h}")));
    }
    assemble(|a| hc_norm_body_simd(a, h, 1))
}

/// The mixer's activation, [`hc_act`] or its 8-lane body.
pub(crate) fn hc_act_with(
    count: usize,
    fma: bool,
    simd: bool,
) -> Result<GeneratedKernel, ExecutionError> {
    if !simd || !fma || !count.is_multiple_of(8) {
        return hc_act(count, fma);
    }
    if count > (i32::MAX as usize) / 8 {
        return Err(ExecutionError(format!(
            "no Qwen4 mixer activation of {count}"
        )));
    }
    assemble(|a| hc_act_body_simd(a, count))
}

/// The mix, [`hc_mix`] or its 8-lane body.
pub(crate) fn hc_mix_with(
    hc: usize,
    h: usize,
    count: usize,
    fma: bool,
    simd: bool,
) -> Result<GeneratedKernel, ExecutionError> {
    if !simd || !fma || !count.is_multiple_of(8) {
        return hc_mix(hc, h, count, fma);
    }
    if hc == 0 || count == 0 || hc * h > (i32::MAX as usize) / 8 {
        return Err(ExecutionError(format!(
            "no Qwen4 mix of {hc} streams of {h}"
        )));
    }
    assemble(|a| hc_mix_body_simd(a, hc, h, count))
}

/// The injection, [`hc_inject`] or its 8-lane loops.
pub(crate) fn hc_inject_with(
    h: usize,
    zero_len: usize,
    fma: bool,
    simd: bool,
) -> Result<GeneratedKernel, ExecutionError> {
    if !simd || !h.is_multiple_of(8) || !zero_len.is_multiple_of(16) {
        return hc_inject(h, zero_len, fma);
    }
    if h > (i32::MAX as usize) / 8 || zero_len > (i32::MAX as usize) / 4 {
        return Err(ExecutionError(format!("no Qwen4 injection of {h}")));
    }
    assemble(|a| hc_inject_body_simd(a, h, zero_len, fma))
}

/// [`rows`] with the 8-lane bodies when `simd` (and the geometry allows them): the same prologue,
/// the same bits. [`Qwen4Rows::NormStreams`] needs them (the scalar body has one stream).
pub(crate) fn rows_with(
    kind: Qwen4Rows,
    fma: bool,
    simd: bool,
) -> Result<GeneratedKernel, ExecutionError> {
    let big = |n: usize| n == 0 || n > (i32::MAX as usize) / 16;
    match kind {
        Qwen4Rows::NormStreams { hc, h } => {
            if big(hc * h) || hc > 4 || !h.is_multiple_of(8) {
                return Err(ExecutionError(format!(
                    "no Qwen4 stream norm rows of {hc} × {h} by row"
                )));
            }
            assemble(|a| {
                rows_split(a, 3, 1, &[(0, hc * h * 4, 0), (2, hc * h * 2, 0)])?;
                hc_norm_body_simd(a, h, hc)
            })
        }
        Qwen4Rows::InjectNorm { hc, h } => {
            if big(hc * h) || hc > 4 || !h.is_multiple_of(32) || !fma {
                return Err(ExecutionError(format!(
                    "no Qwen4 injection and norm of {hc} × {h}"
                )));
            }
            assemble(|a| inject_norm_rows(a, hc, h))
        }
        Qwen4Rows::InjectNormStream { hc, h } => {
            if big(hc * h)
                || hc == 0
                || !h.is_multiple_of(32)
                || !(h / hc).is_multiple_of(16)
                || !fma
            {
                return Err(ExecutionError(format!(
                    "no Qwen4 injection and norm of a stream of {hc} × {h}"
                )));
            }
            assemble(|a| inject_norm_stream(a, hc, h))
        }
        Qwen4Rows::Norm { hc, h } if simd && h.is_multiple_of(8) && !big(hc * h) => assemble(|a| {
            rows_split(
                a,
                3,
                hc,
                &[
                    (0, hc * h * 4, h * 4),
                    (1, 0, h * 2),
                    (2, hc * h * 2, h * 2),
                ],
            )?;
            hc_norm_body_simd(a, h, 1)
        }),
        Qwen4Rows::Mix { hc, h, count }
            if simd
                && fma
                && count.is_multiple_of(8)
                && !big(hc * h)
                && count > 0
                && h.is_multiple_of(count) =>
        {
            assemble(|a| {
                rows_split(
                    a,
                    4,
                    h / count,
                    &[
                        (1, hc * h * 4, count * 4),
                        (2, hc * h * 2, count * 2),
                        (3, h * 2, count * 2),
                    ],
                )?;
                hc_mix_body_simd(a, hc, h, count)
            })
        }
        Qwen4Rows::Inject { hc, h, zero_len }
            if simd
                && h.is_multiple_of(8)
                && zero_len.is_multiple_of(16)
                && !big(hc * h)
                && hc <= 16 =>
        {
            assemble(|a| {
                let mut moves = vec![(1, hc * h * 4, h * 4), (2, h * 2, 0), (3, 16 * 4, 4)];
                if zero_len > 0 {
                    moves.push((4, h * 2, zero_len * 2));
                }
                rows_split(a, 5, hc, &moves)?;
                hc_inject_body_simd(a, h, zero_len, fma)
            })
        }
        _ => rows(kind, fma),
    }
}

/// `delta_scalar::gated_norm_with(dim, true, true)` (the DeltaNet's norm gated by σ(z), Qwen4) with
/// its apply pass on 8 lanes (`dim` a multiple of 8): the f32 sum of squares left to right as
/// there, then per value `x·r`, `·w`, `·σ(z)` in that order, the f32 written back and its bf16.
/// Same ABI: `(out, z, weight, bf16_out, _, tables, eps)`.
pub(crate) fn gated_norm_sigmoid_simd(dim: usize) -> Result<GeneratedKernel, ExecutionError> {
    if dim == 0 || !dim.is_multiple_of(8) || dim > i32::MAX as usize / 8 {
        return Err(ExecutionError("invalid DeltaNet gated norm width".into()));
    }
    assemble(|a| {
        let mut sig = a.create_label();
        let mut sum = a.create_label();
        let mut apply = a.create_label();
        a.vmovaps(xmm15, xmm0)?; // eps
        vframe(a)?;
        a.mov(r10, rdi)?;
        a.mov(rdi, r9)?; // tables, for `vsig`
        a.vxorps(xmm1, xmm1, xmm1)?;
        a.xor(eax, eax)?;
        a.set_label(&mut sum)?;
        a.vmovss(xmm2, dword_ptr(r10 + rax * 4))?;
        a.vmulss(xmm2, xmm2, xmm2)?;
        a.vaddss(xmm1, xmm1, xmm2)?;
        a.inc(rax)?;
        a.cmp(rax, dim as i32)?;
        a.jb(sum)?;
        a.mov(eax, (dim as f32).to_bits())?;
        a.vmovd(xmm2, eax)?;
        a.vdivss(xmm1, xmm1, xmm2)?;
        a.vaddss(xmm1, xmm1, xmm15)?;
        a.vsqrtss(xmm1, xmm1, xmm1)?;
        a.mov(eax, 1f32.to_bits())?;
        a.vmovd(xmm2, eax)?;
        a.vdivss(xmm2, xmm2, xmm1)?;
        a.vbroadcastss(ymm14, xmm2)?;
        a.xor(r11d, r11d)?;
        a.set_label(&mut apply)?;
        a.vmovups(ymm0, ymmword_ptr(rsi + r11 * 4))?;
        a.call(sig)?;
        a.vmulps(ymm15, ymm14, ymmword_ptr(r10 + r11 * 4))?;
        vload_bf16(a, ymm1, rdx + r11 * 2)?;
        a.vmulps(ymm15, ymm15, ymm1)?;
        a.vmulps(ymm15, ymm15, ymm0)?;
        a.vmovups(ymmword_ptr(r10 + r11 * 4), ymm15)?;
        vstore_bf16(a, ymm15, rcx + r11 * 2, ymm1, ymm2)?;
        a.add(r11, 8)?;
        a.cmp(r11, dim as i32)?;
        a.jb(apply)?;
        vframe_end(a)?;
        emit_vsig(a, &mut sig)
    })
}

/// [`Qwen4Rows::InjectNorm`]: `(call, row)`. The injection of [`hc_inject_body_simd`] on the row's `hc` streams (the
/// gates by the scalar σ, `x += y·g` on 8 lanes, the row's `hidden` values of `zero` cleared), then
/// [`hc_norm_body_simd`] on the same streams, still in L1.
fn inject_norm_rows(a: &mut CodeAssembler, hc: usize, h: usize) -> Result<(), IcedError> {
    const G: [AsmRegisterYmm; 4] = [ymm8, ymm9, ymm10, ymm11];
    const GX: [AsmRegisterXmm; 4] = [xmm8, xmm9, xmm10, xmm11];
    let f = |o: usize| o as i32;
    let mut sig = a.create_label();
    let mut next = a.create_label();
    let mut skip = a.create_label();
    let mut zero = a.create_label();
    let mut norm = a.create_label();
    for r in [rbx, r12, r13, r14, r15] {
        a.push(r)?;
    }
    a.mov(rbx, rdi)?;
    a.mov(r15, rsi)?;
    a.imul_3(r12, r15, (hc * h * 4) as i32)?;
    a.add(
        r12,
        qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, streams))),
    )?;
    a.imul_3(r13, r15, (h * 2) as i32)?;
    a.add(r13, qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, y))))?;
    a.imul_3(r14, r15, 64)?;
    a.add(
        r14,
        qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, gate))),
    )?;
    a.mov(
        rdi,
        qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, tables))),
    )?;
    for s in 0..hc {
        a.movss(xmm0, dword_ptr(r14 + (4 * s) as i32))?;
        a.mulss(
            xmm0,
            dword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, inv))),
        )?;
        a.call(sig)?;
        a.addss(xmm0, xmm0)?;
        a.vbroadcastss(G[s], xmm0)?;
    }
    let _ = GX;
    a.xor(r11d, r11d)?;
    a.set_label(&mut next)?;
    a.vpmovzxwd(ymm1, xmmword_ptr(r13 + r11 * 2))?;
    a.vpslld(ymm1, ymm1, 16)?;
    for s in 0..hc {
        a.vmulps(ymm2, ymm1, G[s])?;
        a.vaddps(ymm2, ymm2, ymmword_ptr(r12 + r11 * 4 + (s * h * 4) as i32))?;
        a.vmovups(ymmword_ptr(r12 + r11 * 4 + (s * h * 4) as i32), ymm2)?;
    }
    a.add(r11, 8)?;
    a.cmp(r11, h as i32)?;
    a.jb(next)?;
    a.mov(
        rax,
        qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, zero))),
    )?;
    a.test(rax, rax)?;
    a.je(skip)?;
    a.imul_3(rcx, r15, (h * 2) as i32)?;
    a.add(rax, rcx)?;
    a.vpxor(ymm1, ymm1, ymm1)?;
    a.xor(r11d, r11d)?;
    a.set_label(&mut zero)?;
    a.vmovdqu(ymmword_ptr(rax + r11 * 2), ymm1)?;
    a.add(r11, 16)?;
    a.cmp(r11, h as i32)?;
    a.jb(zero)?;
    a.set_label(&mut skip)?;
    // The norm of the row's streams: `(x, w, hn)`, `xmm0` = eps.
    a.mov(rdi, r12)?;
    a.mov(rsi, qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, w))))?;
    a.imul_3(rdx, r15, (hc * h * 2) as i32)?;
    a.add(rdx, qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, hn))))?;
    a.vmovss(
        xmm0,
        dword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, eps))),
    )?;
    a.call(norm)?;
    // `quant`: the row's normed streams quantized as `int8::quantize` would
    // (`Knobs::qwen4_norm_quant`).
    let hh = hc * h;
    let mut done = a.create_label();
    a.mov(
        r10,
        qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, quant))),
    )?;
    a.test(r10, r10)?;
    a.je(done)?;
    a.imul_3(rax, r15, crate::jit::int8::a_row_bytes(hh) as i32)?;
    a.add(r10, rax)?;
    a.lea(r11, qword_ptr(r10 + hh as i32))?;
    a.imul_3(r8, r15, (hh * 2) as i32)?;
    a.add(r8, qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, hn))))?;
    super::int8::emit_groups(a, hh / crate::jit::int8::GROUP)?;
    a.vzeroupper()?;
    a.set_label(&mut done)?;
    for r in [r15, r14, r13, r12, rbx] {
        a.pop(r)?;
    }
    a.ret()?;
    emit_sigmoid(a, &mut sig, true)?;
    a.set_label(&mut norm)?;
    hc_norm_body_simd(a, h, hc)
}

/// [`Qwen4Rows::InjectNormStream`]: `(call, s)`, one row. [`hc_inject_body_simd`] on stream `s` (its gate
/// `gate[s]` by the scalar σ, `x += y·g` on 8 lanes, the `h / hc` bf16 of `zero` at `s · h / hc`
/// cleared when `zero` is not null), then [`hc_norm_body_simd`] on that stream: the bits of the
/// decode's `qwen4-inject` then `qwen4-stream-norm`.
fn inject_norm_stream(a: &mut CodeAssembler, hc: usize, h: usize) -> Result<(), IcedError> {
    let f = |o: usize| o as i32;
    let part = h / hc;
    let mut sig = a.create_label();
    let mut next = a.create_label();
    let mut skip = a.create_label();
    let mut zero = a.create_label();
    let mut norm = a.create_label();
    for r in [rbx, r12, r13, r14, r15] {
        a.push(r)?;
    }
    a.mov(rbx, rdi)?;
    a.mov(r15, rsi)?;
    // r12 = the stream, r13 = y, r14 = its gate.
    a.imul_3(r12, r15, (h * 4) as i32)?;
    a.add(
        r12,
        qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, streams))),
    )?;
    a.mov(r13, qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, y))))?;
    a.lea(r14, qword_ptr(r15 * 4))?;
    a.add(
        r14,
        qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, gate))),
    )?;
    a.mov(
        rdi,
        qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, tables))),
    )?;
    a.movss(xmm0, dword_ptr(r14))?;
    a.mulss(
        xmm0,
        dword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, inv))),
    )?;
    a.call(sig)?;
    a.addss(xmm0, xmm0)?;
    a.vbroadcastss(ymm8, xmm0)?;
    a.xor(r11d, r11d)?;
    a.set_label(&mut next)?;
    a.vpmovzxwd(ymm1, xmmword_ptr(r13 + r11 * 2))?;
    a.vpslld(ymm1, ymm1, 16)?;
    a.vmulps(ymm1, ymm1, ymm8)?;
    a.vaddps(ymm1, ymm1, ymmword_ptr(r12 + r11 * 4))?;
    a.vmovups(ymmword_ptr(r12 + r11 * 4), ymm1)?;
    a.add(r11, 8)?;
    a.cmp(r11, h as i32)?;
    a.jb(next)?;
    a.mov(
        rax,
        qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, zero))),
    )?;
    a.test(rax, rax)?;
    a.je(skip)?;
    a.imul_3(rcx, r15, (part * 2) as i32)?;
    a.add(rax, rcx)?;
    a.vpxor(ymm1, ymm1, ymm1)?;
    a.xor(r11d, r11d)?;
    a.set_label(&mut zero)?;
    a.vmovdqu(ymmword_ptr(rax + r11 * 2), ymm1)?;
    a.add(r11, 16)?;
    a.cmp(r11, part as i32)?;
    a.jb(zero)?;
    a.set_label(&mut skip)?;
    // The norm of the stream: `(x, w, hn)`, `xmm0` = eps.
    a.mov(rdi, r12)?;
    a.imul_3(rcx, r15, (h * 2) as i32)?;
    a.mov(rsi, qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, w))))?;
    a.add(rsi, rcx)?;
    a.mov(rdx, qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, hn))))?;
    a.add(rdx, rcx)?;
    a.vmovss(
        xmm0,
        dword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, eps))),
    )?;
    a.call(norm)?;
    // `quant`: the stream's `h / 32` groups of the normed row quantized as `int8::quantize` would.
    let hh = hc * h;
    let groups = h / crate::jit::int8::GROUP;
    let mut done = a.create_label();
    a.mov(
        r10,
        qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, quant))),
    )?;
    a.test(r10, r10)?;
    a.je(done)?;
    a.imul_3(rax, r15, (groups * 8) as i32)?;
    a.lea(r11, qword_ptr(r10 + rax + hh as i32))?;
    a.imul_3(rax, r15, h as i32)?;
    a.add(r10, rax)?;
    a.imul_3(r8, r15, (h * 2) as i32)?;
    a.add(r8, qword_ptr(rbx + f(offset_of!(Qwen4InjectNormCall, hn))))?;
    super::int8::emit_groups(a, groups)?;
    a.vzeroupper()?;
    a.set_label(&mut done)?;
    for r in [r15, r14, r13, r12, rbx] {
        a.pop(r)?;
    }
    a.ret()?;
    emit_sigmoid(a, &mut sig, true)?;
    a.set_label(&mut norm)?;
    hc_norm_body_simd(a, h, 1)
}

/// `up` of a block of rows with the mix in its epilogue: `(call: *const Qwen4UpMixCall, task,
/// scratch)`, task = column block `j` (16 columns of `hidden`) · row tiles + row tile, as a
/// projection's. For each stream `s`, the projection's own micro-kernel (`gemm`'s blob for the
/// tile's height) computes the 16 columns `s·h + 16j..` of the tile's rows into the participant's
/// scratch (`mr` rows of the projection's `ldc`), then per row `xn[16j..] = bf16(Σ_s σ(up_s)·hn_s /
/// hc)` as [`hc_mix_body_simd`]: the bits of `up` then `Mix`, `up` never in memory beyond the
/// scratch's lines.
pub(crate) fn up_mix(
    gemm: &crate::jit::compile::CompiledGemm,
    hc: usize,
    h: usize,
) -> Result<GeneratedKernel, ExecutionError> {
    up_mix_band(gemm, hc, h, crate::jit::knobs::knobs().gemm_band)
}

/// [`up_mix`] with bands of `band` rows (`Knobs::gemm_band`; 0 = off).
pub(crate) fn up_mix_band(
    gemm: &crate::jit::compile::CompiledGemm,
    hc: usize,
    h: usize,
    band: usize,
) -> Result<GeneratedKernel, ExecutionError> {
    let shape = gemm.shape();
    let mr = gemm.tile().mr;
    let (_, n_tiles, blobs) = gemm.lowering_parts();
    let opts = gemm.options();
    let ldc = shape.n * gemm.c_elem_bytes();
    if !opts.neon.w_int8
        || gemm.c_elem_bytes() != 4
        || shape.n != hc * h
        || !h.is_multiple_of(16)
        || hc == 0
        || hc > 8
        || mr == 0
        || blobs.len() != mr
        || n_tiles
            .iter()
            .enumerate()
            .any(|(t, &(off, kind))| off != 16 * t || kind != 0)
        || ldc * mr > i32::MAX as usize / 2
    {
        return Err(ExecutionError(format!(
            "no fused up and mix for {shape:?}, tile of {mr} rows, {} kinds",
            blobs.len() / mr.max(1)
        )));
    }
    let a_row = crate::jit::int8::a_row_bytes(shape.k);
    let b_column =
        crate::jit::int8::block_bytes_s16(shape.k, opts.neon.w_q4, opts.neon.q4_s16) / 16;
    let blocks = h / 16;
    // `Knobs::gemm_band` (rows; 0 = off): row tiles per band.
    let band_tiles = if band > 0 {
        band.div_ceil(mr).max(1)
    } else {
        0
    };
    let f = |o: usize| o as i32;
    let mut a = CodeAssembler::new(64).map_err(err)?;
    let mut entries: Vec<CodeLabel> = blobs.iter().map(|_| a.create_label()).collect();
    let mut sig = a.create_label();
    let emit = |a: &mut CodeAssembler,
                entries: &[CodeLabel],
                sig: &mut CodeLabel|
     -> Result<(), IcedError> {
        let mut exit = a.create_label();
        // rbx call, r12 height, r13 first row, r14 column block, r15 scratch; then the frame of
        // `vframe` on rbp.
        for r in [rbx, r12, r13, r14, r15] {
            a.push(r)?;
        }
        a.mov(rbx, rdi)?;
        a.mov(r15, rdx)?;
        a.mov(rax, qword_ptr(rbx + f(offset_of!(Qwen4UpMixCall, rows))))?;
        a.mov(r10, qword_ptr(rax))?; // rows
        a.test(r10, r10)?;
        a.je(exit)?;
        // Row tiles: ceil(rows / mr); task = j · tiles + tile.
        a.lea(rcx, qword_ptr(r10 + (mr as i32 - 1)))?;
        a.mov(rax, rcx)?;
        a.xor(edx, edx)?;
        a.mov(r11, mr as u64)?;
        a.div(r11)?;
        a.mov(rcx, rax)?;
        a.mov(rax, rsi)?;
        a.xor(edx, edx)?;
        if band_tiles > 0 {
            // `Knobs::gemm_band`, as `bf16::tile_selector`: band = task / (band_tiles · column
            // blocks), then in the band (of `t` tiles) column block = rest / t, tile =
            // band · band_tiles + rest % t.
            a.mov(r9, (band_tiles * blocks) as u64)?;
            a.div(r9)?;
            a.imul_3(r13, rax, band_tiles as i32)?;
            // A band past the last row tile finds no tile (as `bf16::tile_selector`).
            a.cmp(r13, rcx)?;
            a.jae(exit)?;
            a.mov(r9, rcx)?;
            a.sub(r9, r13)?;
            a.mov(r8, band_tiles as u64)?;
            a.cmp(r9, r8)?;
            a.cmova(r9, r8)?;
            a.mov(rax, rdx)?;
            a.xor(edx, edx)?;
            a.div(r9)?;
            a.add(rdx, r13)?;
        } else {
            a.div(rcx)?;
        }
        // A task past the last column block (a grid wider than the call) finds no tile.
        a.cmp(rax, blocks as i32)?;
        a.jae(exit)?;
        a.mov(r14, rax)?;
        a.imul_3(r13, rdx, mr as i32)?;
        a.mov(r12, r10)?;
        a.sub(r12, r13)?;
        a.mov(r11, mr as u64)?;
        a.cmp(r12, r11)?;
        a.cmova(r12, r11)?;
        // The 16 columns of each stream, by the projection's micro-kernel of the tile's height.
        for s in 0..hc {
            a.mov(
                rdi,
                qword_ptr(rbx + f(offset_of!(Qwen4UpMixCall, activations))),
            )?;
            a.imul_3(r10, r13, a_row as i32)?;
            a.add(rdi, r10)?;
            a.mov(rsi, qword_ptr(rbx + f(offset_of!(Qwen4UpMixCall, weights))))?;
            a.lea(r10, qword_ptr(r14 + (s * blocks) as i32))?;
            a.imul_3(r10, r10, (16 * b_column) as i32)?;
            a.add(rsi, r10)?;
            a.lea(rdx, qword_ptr(r15 + (s * 64) as i32))?;
            let mut done = a.create_label();
            for height in 1..=mr {
                let mut next = a.create_label();
                a.cmp(r12, height as i32)?;
                a.jne(next)?;
                a.call(entries[height - 1])?;
                a.jmp(done)?;
                a.set_label(&mut next)?;
                a.nop()?;
            }
            a.set_label(&mut done)?;
        }
        // The mix of the tile's rows.
        a.vmovss(xmm0, dword_ptr(rbx + f(offset_of!(Qwen4UpMixCall, inv))))?;
        vframe(a)?;
        a.mov(rdi, qword_ptr(rbx + f(offset_of!(Qwen4UpMixCall, tables))))?;
        // r8 = hn of the row at column 16j, r9 = xn of the row at 16j, r10 = the scratch row, r11 =
        // rows left.
        a.imul_3(r8, r13, (hc * h * 2) as i32)?;
        a.add(r8, qword_ptr(rbx + f(offset_of!(Qwen4UpMixCall, hn))))?;
        a.imul_3(r9, r13, (h * 2) as i32)?;
        a.add(r9, qword_ptr(rbx + f(offset_of!(Qwen4UpMixCall, xn))))?;
        a.imul_3(rax, r14, 32)?;
        a.add(r8, rax)?;
        a.add(r9, rax)?;
        a.mov(r10, r15)?;
        a.mov(r11, r12)?;
        let mut row = a.create_label();
        a.set_label(&mut row)?;
        for half in 0..2i32 {
            a.vxorps(ymm14, ymm14, ymm14)?;
            for s in 0..hc as i32 {
                a.vmovups(ymm0, ymmword_ptr(r10 + s * 64 + half * 32))?;
                a.call(*sig)?;
                vload_bf16(a, ymm15, r8 + (s * (h as i32) * 2 + half * 16))?;
                a.vmulps(ymm0, ymm0, ymm15)?;
                a.vaddps(ymm14, ymm14, ymm0)?;
            }
            a.vmulps(ymm14, ymm14, slot(S_SCALE))?;
            vstore_bf16(a, ymm14, r9 + half * 16, ymm1, ymm2)?;
        }
        a.add(r8, (hc * h * 2) as i32)?;
        a.add(r9, (h * 2) as i32)?;
        a.add(r10, ldc as i32)?;
        a.dec(r11)?;
        a.jnz(row)?;
        a.mov(rsp, rbp)?;
        a.pop(rbp)?;
        a.vzeroupper()?;
        a.set_label(&mut exit)?;
        for r in [r15, r14, r13, r12, rbx] {
            a.pop(r)?;
        }
        a.ret()?;
        emit_vsig(a, sig)
    };
    emit(&mut a, &entries, &mut sig).map_err(err)?;
    for (blob, label) in blobs.iter().zip(&mut entries) {
        a.set_label(label).map_err(err)?;
        a.db(blob).map_err(err)?;
    }
    // SAFETY: SysV64; the projection's micro-kernels on the tile's rows, the participant's scratch,
    // the rows' `hn` and `xn`.
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}

/// The kernels and geometry of [`mixer_band`].
pub(crate) struct MixerBand<'a> {
    /// Rows of a band (the node's `rows_per_task`).
    pub band: usize,
    /// [`Qwen4Rows::InjectNorm`]'s kernel, `(call, row)`.
    pub inject_norm: &'a GeneratedKernel,
    /// `down`'s tile selector, `(call, task)`, its tile height and column tiles; the row bytes of
    /// its activations and of its f32 output.
    pub down: (&'a GeneratedKernel, usize, usize, usize, usize),
    /// The injection's, the same (`None`: no injection in this mixer).
    pub inject: Option<(&'a GeneratedKernel, usize, usize, usize, usize)>,
    /// The activation's kernel, `(tables, dn, u)` with `xmm0 = 1/hc`, on `chunk` values, `parts`
    /// per row.
    pub act: (&'a GeneratedKernel, usize, usize),
    /// The quantization of `u`, `(call, row)`.
    pub quant: &'a GeneratedKernel,
    /// `up_mix`'s kernel, `(call, task, scratch)`, its tile height, its column blocks; the row
    /// bytes of its activations, of `hn`, of `xn`.
    pub up: (&'a GeneratedKernel, usize, usize, usize, usize, usize),
}

/// `Knobs::qwen4_band`, `(call: *const Qwen4MixerBandCall, band, scratch)`: Qwen4's mixer of the
/// streams on the rows `band·B .. band·B + B` of the block, the nodes of
/// `schedule::qwen4::qwen4_hyper_rows` one after the other on those rows only: the injection and
/// norm of each row, `down` (and the injection logits) by their tile selectors on a copy
/// of their call moved to the band, the activation of each row's `parts`, the quantization of each
/// row of `u`, then `up` and the mix by [`up_mix`] on a copy of its call. The same kernels on the
/// same rows: the same bits; the band's normed streams, activations and outputs stay in the
/// participant's caches between the steps.
pub(crate) fn mixer_band(m: &MixerBand<'_>) -> Result<GeneratedKernel, ExecutionError> {
    let f = |o: usize| o as i32;
    let b = m.band;
    if b == 0 || b > 1 << 20 {
        return Err(ExecutionError(format!("no mixer band of {b} rows")));
    }
    let mut a = CodeAssembler::new(64).map_err(err)?;
    let mut k_in = a.create_label();
    let mut k_down = a.create_label();
    let mut k_inj = a.create_label();
    let mut k_act = a.create_label();
    let mut k_q = a.create_label();
    let mut k_up = a.create_label();
    // Locals: [rsp] a `Bf16Call`, [rsp + 40] the band's rows, [rsp + 48] a `Qwen4UpMixCall`.
    const NR: i32 = 40;
    const UP: i32 = 48;
    let call = |o: usize| o as i32;
    let emit = |a: &mut CodeAssembler,
                k_in: CodeLabel,
                k_down: CodeLabel,
                k_inj: CodeLabel,
                k_act: CodeLabel,
                k_q: CodeLabel,
                k_up: CodeLabel|
     -> Result<(), IcedError> {
        let mut exit = a.create_label();
        for r in [rbx, rbp, r12, r13, r14, r15] {
            a.push(r)?;
        }
        a.sub(rsp, 120)?;
        a.mov(rbx, rdi)?;
        a.mov(r15, rdx)?;
        a.mov(
            rax,
            qword_ptr(rbx + call(offset_of!(Qwen4MixerBandCall, rows))),
        )?;
        a.mov(rax, qword_ptr(rax))?;
        a.imul_3(r12, rsi, b as i32)?;
        a.cmp(r12, rax)?;
        a.jae(exit)?;
        a.mov(r13, rax)?;
        a.sub(r13, r12)?;
        a.mov(rcx, b as u64)?;
        a.cmp(r13, rcx)?;
        a.cmova(r13, rcx)?;
        a.mov(qword_ptr(rsp + NR), r13)?;
        // A loop `r14` from `lo` to `hi` (registers, `hi` in rbp), `body` per iteration.
        let looped = |a: &mut CodeAssembler,
                      body: &mut dyn FnMut(&mut CodeAssembler) -> Result<(), IcedError>|
         -> Result<(), IcedError> {
            let mut top = a.create_label();
            a.set_label(&mut top)?;
            body(a)?;
            a.inc(r14)?;
            a.cmp(r14, rbp)?;
            a.jb(top)
        };
        // 1. The injection and norm of each row.
        a.mov(r14, r12)?;
        a.lea(rbp, qword_ptr(r12 + r13))?;
        looped(a, &mut |a| {
            a.mov(
                rdi,
                qword_ptr(rbx + call(offset_of!(Qwen4MixerBandCall, inject_norm))),
            )?;
            a.mov(rsi, r14)?;
            a.call(k_in)
        })?;
        // 2. `down`, then the injection logits: their call moved to the band, every task of the
        //    band's tiles.
        let gemms: Vec<(usize, (usize, usize, usize, usize), CodeLabel)> = std::iter::once((
            offset_of!(Qwen4MixerBandCall, down),
            (m.down.1, m.down.2, m.down.3, m.down.4),
            k_down,
        ))
        .chain(m.inject.map(|i| {
            (
                offset_of!(Qwen4MixerBandCall, inject),
                (i.1, i.2, i.3, i.4),
                k_inj,
            )
        }))
        .collect();
        for (at, (mr, tiles, a_row, c_row), label) in gemms {
            a.mov(
                rax,
                qword_ptr(rbx + call(at + offset_of!(Bf16Call, activations))),
            )?;
            a.imul_3(rcx, r12, a_row as i32)?;
            a.add(rax, rcx)?;
            a.mov(
                qword_ptr(rsp + call(offset_of!(Bf16Call, activations))),
                rax,
            )?;
            a.mov(
                rax,
                qword_ptr(rbx + call(at + offset_of!(Bf16Call, weights))),
            )?;
            a.mov(qword_ptr(rsp + call(offset_of!(Bf16Call, weights))), rax)?;
            a.mov(
                rax,
                qword_ptr(rbx + call(at + offset_of!(Bf16Call, output))),
            )?;
            a.imul_3(rcx, r12, c_row as i32)?;
            a.add(rax, rcx)?;
            a.mov(qword_ptr(rsp + call(offset_of!(Bf16Call, output))), rax)?;
            a.mov(qword_ptr(rsp + call(offset_of!(Bf16Call, rows))), r13)?;
            a.mov(qword_ptr(rsp + call(offset_of!(Bf16Call, row_count))), 0)?;
            // Tasks: tiles · ceil(rows / mr).
            a.lea(rax, qword_ptr(r13 + (mr as i32 - 1)))?;
            a.xor(edx, edx)?;
            a.mov(rcx, mr as u64)?;
            a.div(rcx)?;
            a.imul_3(rbp, rax, tiles as i32)?;
            a.xor(r14d, r14d)?;
            looped(a, &mut |a| {
                a.mov(rdi, rsp)?;
                a.mov(rsi, r14)?;
                a.call(label)
            })?;
        }
        // 3. The activation of each row's parts, then the quantization of each row of `u`.
        let (_, chunk, parts) = m.act;
        a.imul_3(r14, r12, parts as i32)?;
        a.lea(rbp, qword_ptr(r12 + r13))?;
        a.imul_3(rbp, rbp, parts as i32)?;
        looped(a, &mut |a| {
            a.mov(
                rdi,
                qword_ptr(rbx + call(offset_of!(Qwen4MixerBandCall, tables))),
            )?;
            a.imul_3(rcx, r14, (chunk * 4) as i32)?;
            a.mov(
                rsi,
                qword_ptr(rbx + call(offset_of!(Qwen4MixerBandCall, dn))),
            )?;
            a.add(rsi, rcx)?;
            a.imul_3(rcx, r14, (chunk * 2) as i32)?;
            a.mov(
                rdx,
                qword_ptr(rbx + call(offset_of!(Qwen4MixerBandCall, u))),
            )?;
            a.add(rdx, rcx)?;
            a.movss(
                xmm0,
                dword_ptr(rbx + call(offset_of!(Qwen4MixerBandCall, inv))),
            )?;
            a.call(k_act)
        })?;
        a.mov(r14, r12)?;
        a.lea(rbp, qword_ptr(r12 + r13))?;
        looped(a, &mut |a| {
            a.mov(
                rdi,
                qword_ptr(rbx + call(offset_of!(Qwen4MixerBandCall, quant))),
            )?;
            a.mov(rsi, r14)?;
            a.call(k_q)
        })?;
        // 4. `up` and the mix on a copy of its call moved to the band.
        let (_, mr, blocks, a_row, hn_row, xn_row) = m.up;
        let up = |o: usize| call(offset_of!(Qwen4MixerBandCall, up) + o);
        for (o, row) in [
            (offset_of!(Qwen4UpMixCall, activations), a_row),
            (offset_of!(Qwen4UpMixCall, weights), 0),
            (offset_of!(Qwen4UpMixCall, hn), hn_row),
            (offset_of!(Qwen4UpMixCall, xn), xn_row),
            (offset_of!(Qwen4UpMixCall, tables), 0),
        ] {
            a.mov(rax, qword_ptr(rbx + up(o)))?;
            if row > 0 {
                a.imul_3(rcx, r12, row as i32)?;
                a.add(rax, rcx)?;
            }
            a.mov(qword_ptr(rsp + (UP + o as i32)), rax)?;
        }
        a.lea(rax, qword_ptr(rsp + NR))?;
        a.mov(
            qword_ptr(rsp + (UP + offset_of!(Qwen4UpMixCall, rows) as i32)),
            rax,
        )?;
        a.mov(eax, dword_ptr(rbx + up(offset_of!(Qwen4UpMixCall, inv))))?;
        a.mov(
            dword_ptr(rsp + (UP + offset_of!(Qwen4UpMixCall, inv) as i32)),
            eax,
        )?;
        a.lea(rax, qword_ptr(r13 + (mr as i32 - 1)))?;
        a.xor(edx, edx)?;
        a.mov(rcx, mr as u64)?;
        a.div(rcx)?;
        a.imul_3(rbp, rax, blocks as i32)?;
        a.xor(r14d, r14d)?;
        looped(a, &mut |a| {
            a.lea(rdi, qword_ptr(rsp + UP))?;
            a.mov(rsi, r14)?;
            a.mov(rdx, r15)?;
            a.call(k_up)
        })?;
        a.set_label(&mut exit)?;
        a.add(rsp, 120)?;
        for r in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        a.ret()
    };
    emit(&mut a, k_in, k_down, k_inj, k_act, k_q, k_up).map_err(err)?;
    let _ = f;
    let blobs: Vec<(&mut CodeLabel, Option<&GeneratedKernel>)> = vec![
        (&mut k_in, Some(m.inject_norm)),
        (&mut k_down, Some(m.down.0)),
        (&mut k_inj, m.inject.map(|i| i.0)),
        (&mut k_act, Some(m.act.0)),
        (&mut k_q, Some(m.quant)),
        (&mut k_up, Some(m.up.0)),
    ];
    for (label, blob) in blobs {
        a.set_label(label).map_err(err)?;
        match blob {
            Some(k) => a.db(&k.bytes).map_err(err)?,
            None => a.ret().map_err(err)?,
        }
    }
    // SAFETY: SysV64; each step's kernel on its own call, copied and moved to the band's rows, as
    // the nodes it replaces.
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}
