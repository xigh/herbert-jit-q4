//! Qwen4's n-gram embedding (`Qwen4MoeTextNGramEmbedding`) emitted with iced-x86: the rows a
//! block's tokens hash to, read straight from the mapped table (`ngram_q4b32.bin` or
//! `ngram_int8.bin`) and turned into the bf16 the PLE projection reads, then the token history
//! advanced over the block. No host code between two blocks.
//!
//! - [`gather`], `(call: *const Qwen4NgramCall, task)`, task = row · (layers · heads) + layer ·
//!   heads + head: the row's n-gram tokens from the block's tokens and the history
//!   (`jit::qwen4::Ngram::rows`: `tₖ` the token `k` steps back while the segment reaches it, else
//!   `eos`), `mixed = t₀·m₀ ⊕ … ⊕ t_{n−1}·m_{n−1}` (i64, wrapping) for the head's order `n`,
//!   `rem_euclid(mixed, size) + offset`, its record dequantised (`ngramq::Table::dequant_bf16`: the
//!   f32 value `(q − 8)·d` or `q·s`, exact, rounded to bf16 by `ngram8::bf16_from_f32`'s integer
//!   formula) into the layer's PLE input, row `row`, head `head`.
//! - [`advance`], `(call)`, one task: the block's tokens into the history (`Ngram::advance` row
//!   after row).
//!
//! AVX2 and F16C (the f16 scale by `vcvtph2ps`, exact on subnormals; the engine sets neither FTZ
//! nor DAZ).

use super::{ExecutionError, GeneratedKernel};
use crate::jit::execution::abi::{Qwen4NgramCall, Qwen4NgramCodec, Qwen4NgramSpec};
use iced_x86::code_asm::*;
use std::mem::offset_of;

fn err(e: impl std::fmt::Display) -> ExecutionError {
    ExecutionError(e.to_string())
}

fn assemble(
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>,
) -> Result<GeneratedKernel, ExecutionError> {
    let mut a = CodeAssembler::new(64).map_err(err)?;
    build(&mut a).map_err(err)?;
    // SAFETY: SysV64, returns normally, restores the callee-saved registers it uses, reads the
    // call's tokens, history and table records (row indices within the table:
    // `ngramq::table_for` checks the heads' reach), writes the PLE input rows of its task.
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}

/// Whether `spec` is one the gather emits.
pub(crate) fn supported(spec: &Qwen4NgramSpec) -> Result<(), ExecutionError> {
    let heads = spec.heads();
    let ok_codec = match spec.codec {
        Qwen4NgramCodec::Q4 { block } => {
            block > 0 && block.is_multiple_of(16) && spec.dim.is_multiple_of(block)
        }
        Qwen4NgramCodec::Int8 => spec.dim.is_multiple_of(8),
    };
    if spec.ngram < 2
        || spec.ngram > 6
        || spec.heads_per_ngram == 0
        || spec.layers == 0
        || spec.dim == 0
        || !ok_codec
        || spec.layers * heads > 1 << 16
        || spec.layer_words() * spec.layers * 8 > i32::MAX as usize
        || spec.dim * heads * 2 > i32::MAX as usize / 4096
    {
        return Err(ExecutionError(format!(
            "no emitted n-gram gather for {spec:?}"
        )));
    }
    Ok(())
}

/// `v` (8 f32 in a ymm) rounded to bf16 (`bf16_from_f32`: `(b + 0x7fff + ((b >> 16) & 1)) >> 16`)
/// and stored as 8 u16 at `m`; `ymm12` = 1, `ymm13` = 0x7fff per dword; clobbers `ymm6`, `xmm7`.
fn store_bf16x8(
    a: &mut CodeAssembler,
    v: AsmRegisterYmm,
    vx: AsmRegisterXmm,
    m: AsmMemoryOperand,
) -> Result<(), IcedError> {
    a.vpsrld(ymm6, v, 16)?;
    a.vpand(ymm6, ymm6, ymm12)?;
    a.vpaddd(v, v, ymm13)?;
    a.vpaddd(v, v, ymm6)?;
    a.vpsrld(v, v, 16)?;
    a.vextracti128(xmm7, v, 1)?;
    a.vpackusdw(vx, vx, xmm7)?;
    a.vmovdqu(m, vx)
}

/// The f16 at `m` widened into every lane of `ymm0`; clobbers `eax`.
fn broadcast_f16(a: &mut CodeAssembler, m: AsmMemoryOperand) -> Result<(), IcedError> {
    a.movzx(eax, word_ptr(m))?;
    a.vmovd(xmm0, eax)?;
    a.vcvtph2ps(xmm0, xmm0)?;
    a.vbroadcastss(ymm0, xmm0)
}

/// The record at `rsi` into `dim` bf16 at `rbp`.
fn dequant(a: &mut CodeAssembler, spec: &Qwen4NgramSpec) -> Result<(), IcedError> {
    let dim = spec.dim;
    a.mov(eax, 1u32)?;
    a.vmovd(xmm12, eax)?;
    a.vpbroadcastd(ymm12, xmm12)?;
    a.mov(eax, 0x7fffu32)?;
    a.vmovd(xmm13, eax)?;
    a.vpbroadcastd(ymm13, xmm13)?;
    match spec.codec {
        Qwen4NgramCodec::Q4 { block } => {
            a.mov(eax, 8u32)?;
            a.vmovd(xmm14, eax)?;
            a.vpbroadcastd(ymm14, xmm14)?;
            a.mov(eax, 0x0f0f_0f0fu32)?;
            a.vmovd(xmm15, eax)?;
            a.vpbroadcastd(xmm15, xmm15)?;
            let nb = dim / block;
            for b in 0..nb {
                broadcast_f16(a, rsi + (2 * b) as i32)?;
                for c in 0..block / 16 {
                    let i0 = b * block + c * 16;
                    // 8 bytes, 16 nibbles: value `i` in the nibble `i % 2` of byte `i / 2`, low
                    // first.
                    a.vmovq(xmm1, qword_ptr(rsi + (2 * nb + i0 / 2) as i32))?;
                    a.vpand(xmm2, xmm1, xmm15)?;
                    a.vpsrlw(xmm3, xmm1, 4)?;
                    a.vpand(xmm3, xmm3, xmm15)?;
                    a.vpunpcklbw(xmm2, xmm2, xmm3)?;
                    a.vpmovzxbd(ymm4, xmm2)?;
                    a.vpsrldq(xmm5, xmm2, 8)?;
                    a.vpmovzxbd(ymm5, xmm5)?;
                    for (v, vx, o) in [(ymm4, xmm4, i0), (ymm5, xmm5, i0 + 8)] {
                        a.vpsubd(v, v, ymm14)?;
                        a.vcvtdq2ps(v, v)?;
                        a.vmulps(v, v, ymm0)?;
                        store_bf16x8(a, v, vx, rbp + (2 * o) as i32)?;
                    }
                }
            }
        }
        Qwen4NgramCodec::Int8 => {
            broadcast_f16(a, rsi + 0)?;
            for j in (0..dim).step_by(8) {
                a.vpmovsxbd(ymm4, qword_ptr(rsi + (2 + j) as i32))?;
                a.vcvtdq2ps(ymm4, ymm4)?;
                a.vmulps(ymm4, ymm4, ymm0)?;
                store_bf16x8(a, ymm4, xmm4, rbp + (2 * j) as i32)?;
            }
        }
    }
    Ok(())
}

/// The gather: `(call: *const Qwen4NgramCall, task)`.
pub(crate) fn gather(spec: Qwen4NgramSpec) -> Result<GeneratedKernel, ExecutionError> {
    supported(&spec)?;
    assemble(|a| gather_body(a, &spec))
}

fn gather_body(a: &mut CodeAssembler, spec: &Qwen4NgramSpec) -> Result<(), IcedError> {
    let n = spec.ngram;
    let heads = spec.heads();
    let per = spec.layers * heads;
    let words = spec.layer_words();
    let eos = spec.eos;
    let ple_dim = heads * spec.dim;
    for r in [rbx, rbp, r12, r13, r14, r15] {
        a.push(r)?;
    }
    a.sub(rsp, 64)?;
    // row = task / per, layer = (task % per) / heads, head = task % heads.
    a.mov(rax, rsi)?;
    a.xor(edx, edx)?;
    a.mov(ecx, per as u32)?;
    a.div(rcx)?;
    a.mov(r15, rax)?;
    a.mov(rax, rdx)?;
    a.xor(edx, edx)?;
    a.mov(ecx, heads as u32)?;
    a.div(rcx)?;
    a.mov(r14, rdx)?;
    a.imul_3(r13, rax, (words * 8) as i32)?;
    a.add(
        r13,
        qword_ptr(rdi + offset_of!(Qwen4NgramCall, layers) as i32),
    )?;
    a.mov(
        r8,
        qword_ptr(rdi + offset_of!(Qwen4NgramCall, cursor) as i32),
    )?;
    a.mov(r8, qword_ptr(r8))?;
    a.mov(r9, qword_ptr(rdi + offset_of!(Qwen4NgramCall, hist) as i32))?;
    // t₀ = the row's token; tₖ (k ≥ 1) the token k steps back while the segment reaches it
    // (`r10d`), else eos.
    a.mov(eax, dword_ptr(r8 + r15 * 4))?;
    a.mov(qword_ptr(rsp), rax)?;
    a.mov(r10d, 1u32)?;
    for k in 1..n {
        let mut inblock = a.create_label();
        let mut done = a.create_label();
        a.cmp(r15, k as i32)?;
        a.jae(inblock)?;
        // Before the block: hist[k − row − 1], the history's segment at least k − row long.
        a.mov(rcx, k as u64)?;
        a.sub(rcx, r15)?;
        a.mov(rax, qword_ptr(r9 + rcx * 8 - 8))?;
        a.xor(edx, edx)?;
        a.cmp(qword_ptr(r9 + ((n - 1) * 8) as i32), rcx)?;
        a.setae(dl)?;
        a.and(r10d, edx)?;
        a.jmp(done)?;
        // In the block: tokens[row − k], not an eos.
        a.set_label(&mut inblock)?;
        a.mov(rcx, r15)?;
        a.sub(rcx, k as i32)?;
        a.mov(eax, dword_ptr(r8 + rcx * 4))?;
        a.xor(edx, edx)?;
        a.cmp(eax, eos)?;
        a.setne(dl)?;
        a.and(r10d, edx)?;
        a.set_label(&mut done)?;
        a.mov(edx, eos)?;
        a.test(r10d, r10d)?;
        a.cmovz(rax, rdx)?;
        a.mov(qword_ptr(rsp + (8 * k) as i32), rax)?;
    }
    // The head's order: 2 + head / heads_per_ngram (rbx).
    a.mov(rax, r14)?;
    a.xor(edx, edx)?;
    a.mov(ecx, spec.heads_per_ngram as u32)?;
    a.div(rcx)?;
    a.lea(rbx, qword_ptr(rax + 2))?;
    // mixed = t₀·m₀ ⊕ … ⊕ t_{order−1}·m_{order−1} (r12).
    a.mov(r11, qword_ptr(rsp))?;
    a.imul_2(r11, qword_ptr(r13 + 16))?;
    for p in 1..n {
        a.mov(rax, qword_ptr(rsp + (8 * p) as i32))?;
        a.imul_2(rax, qword_ptr(r13 + (8 * (2 + p)) as i32))?;
        a.xor(r11, rax)?;
        a.cmp(rbx, (p + 1) as i32)?;
        a.cmove(r12, r11)?;
    }
    // rem_euclid(mixed, size) + offset.
    a.mov(rax, r12)?;
    a.cqo()?;
    a.mov(rcx, qword_ptr(r13 + r14 * 8 + (8 * (2 + n)) as i32))?;
    a.idiv(rcx)?;
    a.lea(rax, qword_ptr(rdx + rcx))?;
    a.test(rdx, rdx)?;
    a.cmovs(rdx, rax)?;
    a.add(rdx, qword_ptr(r13 + r14 * 8 + (8 * (2 + n + heads)) as i32))?;
    if spec.rows_only {
        // out[(row · layers · heads + layer-relative head)] as u64, at the layer's address: test
        // only.
        a.imul_3(rax, r15, (heads * 8) as i32)?;
        a.add(rax, qword_ptr(r13 + 8))?;
        a.mov(qword_ptr(rax + r14 * 8), rdx)?;
    } else {
        a.imul_3(rsi, rdx, spec.record_bytes() as i32)?;
        a.add(rsi, qword_ptr(r13))?;
        a.imul_3(rbp, r15, (ple_dim * 2) as i32)?;
        a.imul_3(rax, r14, (spec.dim * 2) as i32)?;
        a.add(rbp, rax)?;
        a.add(rbp, qword_ptr(r13 + 8))?;
        dequant(a, spec)?;
        a.vzeroupper()?;
    }
    a.add(rsp, 64)?;
    for r in [r15, r14, r13, r12, rbp, rbx] {
        a.pop(r)?;
    }
    a.ret()
}

/// The advance: `(call: *const Qwen4NgramCall)`, the block's `rows` tokens into the history in
/// order.
pub(crate) fn advance(spec: Qwen4NgramSpec) -> Result<GeneratedKernel, ExecutionError> {
    supported(&spec)?;
    let n = spec.ngram;
    let eos = spec.eos;
    assemble(|a| {
        let mut top = a.create_label();
        let mut end = a.create_label();
        a.mov(
            r8,
            qword_ptr(rdi + offset_of!(Qwen4NgramCall, cursor) as i32),
        )?;
        a.mov(r8, qword_ptr(r8))?;
        a.mov(
            rcx,
            qword_ptr(rdi + offset_of!(Qwen4NgramCall, rows) as i32),
        )?;
        a.mov(rcx, qword_ptr(rcx))?;
        a.mov(r9, qword_ptr(rdi + offset_of!(Qwen4NgramCall, hist) as i32))?;
        a.xor(eax, eax)?;
        a.test(rcx, rcx)?;
        a.jz(end)?;
        a.set_label(&mut top)?;
        a.mov(edx, dword_ptr(r8 + rax * 4))?;
        for k in (1..n - 1).rev() {
            a.mov(r10, qword_ptr(r9 + (8 * (k - 1)) as i32))?;
            a.mov(qword_ptr(r9 + (8 * k) as i32), r10)?;
        }
        a.mov(qword_ptr(r9), rdx)?;
        // seg = token == eos ? 0 : seg + 1.
        a.mov(r10, qword_ptr(r9 + (8 * (n - 1)) as i32))?;
        a.inc(r10)?;
        a.xor(r11d, r11d)?;
        a.cmp(edx, eos)?;
        a.cmove(r10, r11)?;
        a.mov(qword_ptr(r9 + (8 * (n - 1)) as i32), r10)?;
        a.inc(rax)?;
        a.cmp(rax, rcx)?;
        a.jb(top)?;
        a.set_label(&mut end)?;
        a.ret()
    })
}
