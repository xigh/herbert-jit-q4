//! Qwen4's QSA indexer (`Qwen4MoeTextQSAIndexer`, transformers' `modeling_qwen4_moe.py`), emitted
//! with iced-x86, one attention layer, one row per block (`schedule/qwen4.rs` lowers them around
//! the projection `index_qk_proj · x`):
//!
//! - [`QsaKernel::Query`], one task per query head: `q_h = rope((1 + w_q)·rms(qk_h), position)`;
//! - [`QsaKernel::Key`], one task: the raw key into its slot of the incomplete group (`position %
//!   compress`); at the group's last token, the group's key `rope((1 + w_k)·rms(mean of the group's
//!   raw keys), its first position)`;
//! - [`QsaKernel::Score`], a grid: `score_g = Σ_h relu(q_h · k_g) / √dim` over the complete groups
//!   `g < (position + 1) / compress`, only when they are more than the groups kept;
//! - [`QsaKernel::Select`], one task: while the complete groups are no more than the groups kept
//!   every position is visible, the attention call points at the cache and the position; beyond,
//!   the top `groups` scores (the threshold by a binary search on the scores' bits, which order as
//!   integers since every score is `≥ +0`; at the threshold the lowest groups first), their
//!   positions ascending and those of the incomplete group, and the attention call points at the
//!   gathered rows with `past = count − 1`;
//! - [`QsaKernel::Gather`], a grid: the selected K/V rows of every KV head into the scratch, in
//!   their order.
//!
//! Every value in f32, the sums of squares in f64 (as `qwen4.rs`), the dot products of the scores
//! four lanes at a time (SSE). The RoPE turns pairs `(i, i + half)` on the first `2·half` dims
//! (`rotate_half`), from f32 tables.

use super::{ExecutionError, GeneratedKernel};
use crate::jit::execution::abi::{
    AttentionCall, QsaCall, QsaKernel, QsaRows, QsaRowsAttention, QsaRowsAttentionSpec, QsaSpec,
};
use iced_x86::code_asm::*;
use std::mem::offset_of;

fn err(e: impl std::fmt::Display) -> ExecutionError {
    ExecutionError(e.to_string())
}

fn field(f: usize) -> i32 {
    f as i32
}

/// `x` ← the f32 constant `v`; clobbers `eax`.
fn constant(a: &mut CodeAssembler, x: AsmRegisterXmm, v: f32) -> Result<(), IcedError> {
    a.mov(eax, v.to_bits())?;
    a.movd(x, eax)
}

fn assemble(
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>,
) -> Result<GeneratedKernel, ExecutionError> {
    let mut a = CodeAssembler::new(64).map_err(err)?;
    build(&mut a).map_err(err)?;
    // SAFETY: SysV64, returns normally, preserves the callee-saved registers it uses, reads and
    // writes only the buffers its call points at (bounds fixed by the lowering: positions below
    // the reservation, at most `groups` complete groups selected).
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}

/// `y[0..dim] = x · r · (1 + w)`, `r = 1 / sqrt(Σx² / dim + eps)` (the sum in f64, left to right),
/// then the RoPE of the row at `cos`, `sin` (`half` pairs). `x`, `y` may be the same buffer.
/// Clobbers rax, rdx, r11, xmm0–xmm6.
fn norm_rope(
    a: &mut CodeAssembler,
    s: QsaSpec,
    x: AsmRegister64,
    w: AsmRegister64,
    y: AsmRegister64,
    cos: AsmRegister64,
    sin: AsmRegister64,
) -> Result<(), IcedError> {
    let mut sum = a.create_label();
    let mut apply = a.create_label();
    let mut turn = a.create_label();
    a.xorpd(xmm1, xmm1)?;
    a.xor(r11d, r11d)?;
    a.set_label(&mut sum)?;
    a.cvtss2sd(xmm2, dword_ptr(x + r11 * 4))?;
    a.mulsd(xmm2, xmm2)?;
    a.addsd(xmm1, xmm2)?;
    a.inc(r11)?;
    a.cmp(r11, s.dim as i32)?;
    a.jb(sum)?;
    a.cvtsd2ss(xmm1, xmm1)?;
    constant(a, xmm2, s.dim as f32)?;
    a.divss(xmm1, xmm2)?;
    constant(a, xmm2, s.eps)?;
    a.addss(xmm1, xmm2)?;
    a.sqrtss(xmm1, xmm1)?;
    constant(a, xmm3, 1.0)?;
    a.movaps(xmm0, xmm3)?;
    a.divss(xmm0, xmm1)?;
    a.xor(r11d, r11d)?;
    a.set_label(&mut apply)?;
    a.movss(xmm1, dword_ptr(x + r11 * 4))?;
    a.mulss(xmm1, xmm0)?;
    a.movzx(eax, word_ptr(w + r11 * 2))?;
    a.shl(eax, 16)?;
    a.movd(xmm2, eax)?;
    a.addss(xmm2, xmm3)?;
    a.mulss(xmm1, xmm2)?;
    a.movss(dword_ptr(y + r11 * 4), xmm1)?;
    a.inc(r11)?;
    a.cmp(r11, s.dim as i32)?;
    a.jb(apply)?;
    // The RoPE: `y[i] = a·c − b·s`, `y[i + half] = b·c + a·s` (`q·cos + rotate_half(q)·sin`).
    let hb = (s.half * 4) as i32;
    a.xor(r11d, r11d)?;
    a.set_label(&mut turn)?;
    a.movss(xmm1, dword_ptr(y + r11 * 4))?; // a
    a.movss(xmm2, dword_ptr(y + r11 * 4 + hb))?; // b
    a.movss(xmm3, dword_ptr(cos + r11 * 4))?; // c
    a.movss(xmm4, dword_ptr(sin + r11 * 4))?; // s
    a.movaps(xmm5, xmm1)?;
    a.mulss(xmm5, xmm3)?; // a·c
    a.movaps(xmm6, xmm2)?;
    a.mulss(xmm6, xmm4)?; // b·s
    a.subss(xmm5, xmm6)?;
    a.mulss(xmm2, xmm3)?; // b·c
    a.mulss(xmm1, xmm4)?; // a·s
    a.addss(xmm2, xmm1)?;
    a.movss(dword_ptr(y + r11 * 4), xmm5)?;
    a.movss(dword_ptr(y + r11 * 4 + hb), xmm2)?;
    a.inc(r11)?;
    a.cmp(r11, s.half as i32)?;
    a.jb(turn)?;
    Ok(())
}

/// `reg` ← the RoPE row of position `pos` in the table at field `table` of the call in r8 (`pos ·
/// half` f32 further).
fn rope_row(
    a: &mut CodeAssembler,
    s: QsaSpec,
    reg: AsmRegister64,
    table: usize,
    pos: AsmRegister64,
) -> Result<(), IcedError> {
    a.imul_3(rax, pos, (s.half * 4) as i32)?;
    a.mov(reg, qword_ptr(r8 + field(table)))?;
    a.add(reg, rax)
}

/// `(call, head)`: the query head normed and turned at the row's position.
fn query(s: QsaSpec) -> Result<GeneratedKernel, ExecutionError> {
    assemble(|a| query_body(a, s))
}

fn query_body(a: &mut CodeAssembler, s: QsaSpec) -> Result<(), IcedError> {
    {
        a.push(rbx)?;
        a.mov(r8, rdi)?;
        a.mov(rax, qword_ptr(r8 + field(offset_of!(QsaCall, position))))?;
        a.mov(r9, qword_ptr(rax))?;
        a.imul_3(r10, rsi, (s.dim * 4) as i32)?;
        a.mov(rcx, qword_ptr(r8 + field(offset_of!(QsaCall, qk))))?;
        a.add(rcx, r10)?;
        a.mov(rdx, qword_ptr(r8 + field(offset_of!(QsaCall, q))))?;
        a.add(r10, rdx)?;
        a.mov(rbx, qword_ptr(r8 + field(offset_of!(QsaCall, wq))))?;
        rope_row(a, s, rsi, offset_of!(QsaCall, cos), r9)?;
        rope_row(a, s, rdi, offset_of!(QsaCall, sin), r9)?;
        norm_rope(a, s, rcx, rbx, r10, rsi, rdi)?;
        a.pop(rbx)?;
        a.ret()
    }
}

/// `(call)`: the raw key into the slot `position % compress` of the tail; at the group's last
/// token, the group's key.
fn key(s: QsaSpec) -> Result<GeneratedKernel, ExecutionError> {
    assemble(|a| key_body(a, s))
}

fn key_body(a: &mut CodeAssembler, s: QsaSpec) -> Result<(), IcedError> {
    {
        let mut copy = a.create_label();
        let mut mean = a.create_label();
        let mut done = a.create_label();
        a.push(rbx)?;
        a.mov(r8, rdi)?;
        a.mov(rax, qword_ptr(r8 + field(offset_of!(QsaCall, position))))?;
        a.mov(rax, qword_ptr(rax))?;
        a.xor(edx, edx)?;
        a.mov(rcx, s.compress as u64)?;
        a.div(rcx)?;
        a.mov(r9, rax)?; // the group
        a.mov(r10, rdx)?; // the slot
                          // The raw key into its slot.
        a.mov(rsi, qword_ptr(r8 + field(offset_of!(QsaCall, qk))))?;
        a.add(rsi, (s.heads * s.dim * 4) as i32)?;
        a.imul_3(rdi, r10, (s.dim * 4) as i32)?;
        a.add(rdi, qword_ptr(r8 + field(offset_of!(QsaCall, tail))))?;
        a.xor(r11d, r11d)?;
        a.set_label(&mut copy)?;
        a.movups(xmm0, xmmword_ptr(rsi + r11 * 4))?;
        a.movups(xmmword_ptr(rdi + r11 * 4), xmm0)?;
        a.add(r11, 4)?;
        a.cmp(r11, s.dim as i32)?;
        a.jb(copy)?;
        a.cmp(r10, (s.compress - 1) as i32)?;
        a.jne(done)?;
        // The group's mean, slot by slot in order, into its key.
        a.mov(rsi, qword_ptr(r8 + field(offset_of!(QsaCall, tail))))?;
        a.imul_3(rdi, r9, (s.dim * 4) as i32)?;
        a.add(rdi, qword_ptr(r8 + field(offset_of!(QsaCall, keys))))?;
        constant(a, xmm7, s.compress as f32)?;
        a.xor(r11d, r11d)?;
        a.set_label(&mut mean)?;
        a.movss(xmm0, dword_ptr(rsi + r11 * 4))?;
        for slot in 1..s.compress {
            a.addss(xmm0, dword_ptr(rsi + r11 * 4 + (slot * s.dim * 4) as i32))?;
        }
        a.divss(xmm0, xmm7)?;
        a.movss(dword_ptr(rdi + r11 * 4), xmm0)?;
        a.inc(r11)?;
        a.cmp(r11, s.dim as i32)?;
        a.jb(mean)?;
        // Normed, turned at the group's first position.
        a.imul_3(r9, r9, s.compress as i32)?;
        a.mov(rbx, qword_ptr(r8 + field(offset_of!(QsaCall, wk))))?;
        rope_row(a, s, rsi, offset_of!(QsaCall, cos), r9)?;
        rope_row(a, s, rcx, offset_of!(QsaCall, sin), r9)?;
        norm_rope(a, s, rdi, rbx, rdi, rsi, rcx)?;
        a.set_label(&mut done)?;
        a.pop(rbx)?;
        a.ret()
    }
}

/// rax ← the complete groups of the row, `(position + 1) / compress` (rdx clobbered); call in r8.
fn complete_groups(a: &mut CodeAssembler, s: QsaSpec) -> Result<(), IcedError> {
    a.mov(rax, qword_ptr(r8 + field(offset_of!(QsaCall, position))))?;
    a.mov(rax, qword_ptr(rax))?;
    a.inc(rax)?;
    a.xor(edx, edx)?;
    a.mov(rcx, s.compress as u64)?;
    a.div(rcx)
}

/// r10 ← `total · task / tasks`, r11 ← `total · (task + 1) / tasks` (total in r9, task in rsi; rax,
/// rdx clobbered).
fn slice(a: &mut CodeAssembler, s: QsaSpec) -> Result<(), IcedError> {
    a.mov(rcx, s.tasks as u64)?;
    a.mov(rax, r9)?;
    a.mul(rsi)?;
    a.div(rcx)?;
    a.mov(r10, rax)?;
    a.lea(rax, ptr(rsi + 1))?;
    a.mul(r9)?;
    a.div(rcx)?;
    a.mov(r11, rax)
}

/// `(call, task)`: the scores of the task's slice of the complete groups, when they are more than
/// the groups kept.
fn score(s: QsaSpec) -> Result<GeneratedKernel, ExecutionError> {
    if !s.dim.is_multiple_of(16) {
        return Err(ExecutionError(format!(
            "QSA scores: a head of {} (a multiple of 16)",
            s.dim
        )));
    }
    assemble(|a| score_body(a, s))
}

fn score_body(a: &mut CodeAssembler, s: QsaSpec) -> Result<(), IcedError> {
    {
        let mut exit = a.create_label();
        let mut group = a.create_label();
        a.mov(r8, rdi)?;
        complete_groups(a, s)?;
        a.cmp(rax, s.groups as i32)?;
        a.jbe(exit)?;
        a.mov(r9, rax)?;
        slice(a, s)?;
        a.cmp(r10, r11)?;
        a.jae(exit)?;
        a.mov(rdi, qword_ptr(r8 + field(offset_of!(QsaCall, q))))?;
        a.mov(rsi, qword_ptr(r8 + field(offset_of!(QsaCall, keys))))?;
        a.mov(rdx, qword_ptr(r8 + field(offset_of!(QsaCall, scores))))?;
        a.xorps(xmm15, xmm15)?;
        constant(a, xmm14, (s.dim as f64).sqrt() as f32)?;
        a.set_label(&mut group)?;
        a.imul_3(rcx, r10, (s.dim * 4) as i32)?;
        a.add(rcx, rsi)?;
        a.xorps(xmm13, xmm13)?;
        for h in 0..s.heads {
            // Four accumulators of four lanes, then their sum.
            let acc = [xmm4, xmm5, xmm6, xmm7];
            for r in acc {
                a.xorps(r, r)?;
            }
            for c in 0..s.dim / 4 {
                let r = acc[c % 4];
                a.movups(xmm0, xmmword_ptr(rdi + (h * s.dim * 4 + c * 16) as i32))?;
                a.movups(xmm1, xmmword_ptr(rcx + (c * 16) as i32))?;
                a.mulps(xmm0, xmm1)?;
                a.addps(r, xmm0)?;
            }
            a.addps(xmm4, xmm5)?;
            a.addps(xmm6, xmm7)?;
            a.addps(xmm4, xmm6)?;
            a.movhlps(xmm0, xmm4)?;
            a.addps(xmm4, xmm0)?;
            a.movaps(xmm0, xmm4)?;
            a.shufps(xmm0, xmm0, 0x55)?;
            a.addss(xmm4, xmm0)?;
            // relu: `maxss` returns its second operand, +0, on ±0.
            a.maxss(xmm4, xmm15)?;
            a.addss(xmm13, xmm4)?;
        }
        a.divss(xmm13, xmm14)?;
        a.movss(dword_ptr(rdx + r10 * 4), xmm13)?;
        a.inc(r10)?;
        a.cmp(r10, r11)?;
        a.jb(group)?;
        a.set_label(&mut exit)?;
        a.ret()
    }
}

/// rcx ← the scores (bits at rsi, r9 of them) `≥ edx` as integers (rax clobbered).
fn count_at_least(a: &mut CodeAssembler) -> Result<(), IcedError> {
    let mut next = a.create_label();
    let mut done = a.create_label();
    // Those below, then the complement.
    a.xor(ecx, ecx)?;
    a.xor(eax, eax)?;
    a.test(r9, r9)?;
    a.je(done)?;
    a.set_label(&mut next)?;
    a.cmp(dword_ptr(rsi + rax * 4), edx)?;
    a.adc(rcx, 0)?;
    a.inc(rax)?;
    a.cmp(rax, r9)?;
    a.jb(next)?;
    a.set_label(&mut done)?;
    a.neg(rcx)?;
    a.add(rcx, r9)
}

/// The attention call in rdi pointed at the K/V at fields `keys`, `values`, `stride` of the call in
/// r8, and `past` at the address in rax.
fn point_attention(
    a: &mut CodeAssembler,
    keys: usize,
    values: usize,
    stride: usize,
) -> Result<(), IcedError> {
    a.mov(qword_ptr(rdi + field(offset_of!(AttentionCall, past))), rax)?;
    for (from, to) in [
        (keys, offset_of!(AttentionCall, keys)),
        (values, offset_of!(AttentionCall, values)),
        (stride, offset_of!(AttentionCall, kv_stride)),
    ] {
        a.mov(rax, qword_ptr(r8 + field(from)))?;
        a.mov(qword_ptr(rdi + field(to)), rax)?;
    }
    Ok(())
}

/// `(call)`: the positions the attention sees and where it reads them.
fn select(s: QsaSpec) -> Result<GeneratedKernel, ExecutionError> {
    if s.groups == 0 || s.groups > i32::MAX as usize / 2 {
        return Err(ExecutionError(format!(
            "QSA selection of {} groups",
            s.groups
        )));
    }
    assemble(|a| select_body(a, s))
}

fn select_body(a: &mut CodeAssembler, s: QsaSpec) -> Result<(), IcedError> {
    {
        let mut sparse = a.create_label();
        let mut search = a.create_label();
        let mut lower = a.create_label();
        let mut searched = a.create_label();
        let mut take_loop = a.create_label();
        let mut skip = a.create_label();
        let mut take = a.create_label();
        let mut tail = a.create_label();
        let mut tail_done = a.create_label();
        let mut tie_done = a.create_label();
        let mut exit = a.create_label();
        for r in [rbx, rbp, r12, r13, r14, r15] {
            a.push(r)?;
        }
        a.mov(r8, rdi)?;
        a.mov(rdi, qword_ptr(r8 + field(offset_of!(QsaCall, attention))))?;
        complete_groups(a, s)?;
        a.cmp(rax, s.groups as i32)?;
        a.ja(sparse)?;
        // Every position visible: the cache, the position, no rows gathered.
        a.mov(rax, qword_ptr(r8 + field(offset_of!(QsaCall, position))))?;
        point_attention(
            a,
            offset_of!(QsaCall, cache_keys),
            offset_of!(QsaCall, cache_values),
            offset_of!(QsaCall, cache_stride),
        )?;
        a.mov(rax, qword_ptr(r8 + field(offset_of!(QsaCall, count))))?;
        a.mov(qword_ptr(rax), 0)?;
        a.jmp(exit)?;

        a.set_label(&mut sparse)?;
        a.mov(r9, rax)?; // the complete groups
        a.mov(rsi, qword_ptr(r8 + field(offset_of!(QsaCall, scores))))?;
        // The threshold: the greatest t with at least `groups` scores ≥ t, lo ≤ t < hi.
        a.xor(r12d, r12d)?; // lo
        a.mov(r13, 1u64 << 32)?; // hi
        a.set_label(&mut search)?;
        a.mov(rax, r13)?;
        a.sub(rax, r12)?;
        a.cmp(rax, 1)?;
        a.jbe(searched)?;
        a.lea(rdx, ptr(r12 + r13))?;
        a.shr(rdx, 1)?;
        a.mov(r14, rdx)?;
        count_at_least(a)?;
        a.cmp(rcx, s.groups as i32)?;
        a.jb(lower)?;
        a.mov(r12, r14)?;
        a.jmp(search)?;
        a.set_label(&mut lower)?;
        a.mov(r13, r14)?;
        a.jmp(search)?;
        a.set_label(&mut searched)?;
        // The places left at the threshold: groups − #(> t); a tie when more than `groups` are ≥ t.
        a.mov(rdx, r12)?;
        count_at_least(a)?;
        a.mov(rbx, rcx)?; // ≥ t
        a.lea(rdx, ptr(r12 + 1))?;
        count_at_least(a)?; // > t (t + 1 ≤ 2³², `edx` wraps only when t = 2³² − 1: no score has those bits)
        a.mov(r15, s.groups as u64)?;
        a.sub(r15, rcx)?; // quota at t
        a.mov(rax, qword_ptr(r8 + field(offset_of!(QsaCall, stats))))?;
        a.add(qword_ptr(rax), 1)?;
        a.cmp(rbx, s.groups as i32)?;
        a.jbe(tie_done)?;
        a.add(qword_ptr(rax + 8), 1)?;
        a.set_label(&mut tie_done)?;
        // The groups in order: above t, or at t while places are left.
        a.mov(rdx, qword_ptr(r8 + field(offset_of!(QsaCall, index))))?;
        a.xor(ebx, ebx)?; // positions written
        a.xor(ebp, ebp)?; // the group
        a.xor(r13d, r13d)?; // its first position
        a.set_label(&mut take_loop)?;
        a.mov(eax, dword_ptr(rsi + rbp * 4))?;
        a.cmp(eax, r12d)?;
        a.ja(take)?;
        a.jb(skip)?;
        a.test(r15, r15)?;
        a.je(skip)?;
        a.dec(r15)?;
        a.set_label(&mut take)?;
        for k in 0..s.compress {
            a.lea(eax, ptr(r13 + k as i32))?;
            a.mov(dword_ptr(rdx + rbx * 4 + (k * 4) as i32), eax)?;
        }
        a.add(rbx, s.compress as i32)?;
        a.set_label(&mut skip)?;
        a.add(r13, s.compress as i32)?;
        a.inc(rbp)?;
        a.cmp(rbp, r9)?;
        a.jb(take_loop)?;
        // The incomplete group, the row's position included: r13 = complete · compress up to the
        // position.
        a.mov(rax, qword_ptr(r8 + field(offset_of!(QsaCall, position))))?;
        a.mov(rcx, qword_ptr(rax))?;
        a.set_label(&mut tail)?;
        a.cmp(r13, rcx)?;
        a.ja(tail_done)?;
        a.mov(dword_ptr(rdx + rbx * 4), r13d)?;
        a.inc(rbx)?;
        a.inc(r13)?;
        a.jmp(tail)?;
        a.set_label(&mut tail_done)?;
        a.mov(rax, qword_ptr(r8 + field(offset_of!(QsaCall, count))))?;
        a.mov(qword_ptr(rax), rbx)?;
        a.dec(rbx)?;
        a.mov(rax, qword_ptr(r8 + field(offset_of!(QsaCall, past))))?;
        a.mov(qword_ptr(rax), rbx)?;
        point_attention(
            a,
            offset_of!(QsaCall, scratch_keys),
            offset_of!(QsaCall, scratch_values),
            offset_of!(QsaCall, scratch_stride),
        )?;
        a.set_label(&mut exit)?;
        for r in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        a.ret()
    }
}

/// `(call, task)`: the task's slice of the selected rows, keys and values of every KV head, into
/// the scratch.
fn gather(s: QsaSpec) -> Result<GeneratedKernel, ExecutionError> {
    assemble(|a| {
        let mut exit = a.create_label();
        a.push(rbx)?;
        a.push(r12)?;
        a.push(r13)?;
        a.mov(r8, rdi)?;
        a.mov(rax, qword_ptr(r8 + field(offset_of!(QsaCall, count))))?;
        a.mov(r9, qword_ptr(rax))?;
        a.test(r9, r9)?;
        a.je(exit)?;
        slice(a, s)?;
        a.cmp(r10, r11)?;
        a.jae(exit)?;
        a.mov(rbx, qword_ptr(r8 + field(offset_of!(QsaCall, index))))?;
        let row = (s.head_dim * 2) as i32;
        for (cache, scratch) in [
            (
                offset_of!(QsaCall, cache_keys),
                offset_of!(QsaCall, scratch_keys),
            ),
            (
                offset_of!(QsaCall, cache_values),
                offset_of!(QsaCall, scratch_values),
            ),
        ] {
            for h in 0..s.kv_heads {
                let mut next = a.create_label();
                // r12 = this head's cache, r13 = its scratch.
                a.mov(
                    r12,
                    qword_ptr(r8 + field(offset_of!(QsaCall, cache_stride))),
                )?;
                a.imul_3(r12, r12, (2 * h) as i32)?;
                a.add(r12, qword_ptr(r8 + field(cache)))?;
                a.mov(
                    r13,
                    qword_ptr(r8 + field(offset_of!(QsaCall, scratch_stride))),
                )?;
                a.imul_3(r13, r13, (2 * h) as i32)?;
                a.add(r13, qword_ptr(r8 + field(scratch)))?;
                a.mov(r9, r10)?;
                a.set_label(&mut next)?;
                a.mov(eax, dword_ptr(rbx + r9 * 4))?;
                a.imul_3(rsi, rax, row)?;
                a.add(rsi, r12)?;
                a.imul_3(rdi, r9, row)?;
                a.add(rdi, r13)?;
                a.mov(ecx, row as u32)?;
                a.rep().movsb()?;
                a.inc(r9)?;
                a.cmp(r9, r11)?;
                a.jb(next)?;
            }
        }
        a.set_label(&mut exit)?;
        a.pop(r13)?;
        a.pop(r12)?;
        a.pop(rbx)?;
        a.ret()
    })
}

/// One of the QSA kernels of `spec`.
pub(crate) fn qsa(kind: QsaKernel, s: QsaSpec) -> Result<GeneratedKernel, ExecutionError> {
    if s.heads == 0
        || s.dim == 0
        || !s.dim.is_multiple_of(4)
        || 2 * s.half > s.dim
        || s.compress < 2
        || s.tasks == 0
        || s.dim * s.heads > (i32::MAX as usize) / 8
        || s.head_dim * 2 > i32::MAX as usize / (2 * s.kv_heads.max(1))
    {
        return Err(ExecutionError(format!("no QSA kernel of {s:?}")));
    }
    match kind {
        QsaKernel::Query => query(s),
        QsaKernel::Key => key(s),
        QsaKernel::Score => score(s),
        QsaKernel::Select => select(s),
        QsaKernel::Gather => gather(s),
    }
}

// ── The block prefill: one call per row ─────────────────────────────────────

/// rdi ← the row's call (`calls + row · size_of::<QsaCall>()`), rsi ← the task within the row, from
/// the task in rsi (`row · tiles + task`); rax, rcx, rdx clobbered.
fn pick_row(a: &mut CodeAssembler, tiles: usize) -> Result<(), IcedError> {
    a.mov(rax, rsi)?;
    a.xor(edx, edx)?;
    a.mov(rcx, tiles as u64)?;
    a.div(rcx)?;
    a.imul_3(rax, rax, std::mem::size_of::<QsaCall>() as i32)?;
    a.add(rdi, rax)?;
    a.mov(rsi, rdx)
}

/// One of the indexer's kernels over a block of rows ([`QsaRows`]): the one-row kernels of the
/// decode on each row's call, the same operations in the same order.
pub(crate) fn qsa_rows(kind: QsaRows, s: QsaSpec) -> Result<GeneratedKernel, ExecutionError> {
    // The checks of the one-row kernels.
    for k in [
        QsaKernel::Query,
        QsaKernel::Key,
        QsaKernel::Score,
        QsaKernel::Select,
    ] {
        qsa(k, s)?;
    }
    match kind {
        QsaRows::Positions { rows } => {
            if rows == 0 || rows > i32::MAX as usize / 8 {
                return Err(ExecutionError(format!("QSA positions of {rows} rows")));
            }
            assemble(|a| {
                let mut next = a.create_label();
                a.mov(rax, qword_ptr(rdi))?;
                a.xor(ecx, ecx)?;
                a.set_label(&mut next)?;
                a.mov(qword_ptr(rsi + rcx * 8), rax)?;
                a.inc(rax)?;
                a.inc(rcx)?;
                a.cmp(rcx, rows as i32)?;
                a.jb(next)?;
                a.ret()
            })
        }
        QsaRows::Query => assemble(|a| {
            pick_row(a, s.heads)?;
            query_body(a, s)
        }),
        QsaRows::Score => assemble(|a| {
            pick_row(a, s.tasks)?;
            score_body(a, s)
        }),
        QsaRows::Select => assemble(|a| {
            pick_row(a, 1)?;
            select_body(a, s)
        }),
        QsaRows::Key => assemble(|a| {
            let mut body = a.create_label();
            let mut next = a.create_label();
            let mut done = a.create_label();
            a.push(r12)?;
            a.push(r13)?;
            a.push(r14)?;
            a.mov(r12, rdi)?;
            a.mov(r13, qword_ptr(rsi))?;
            a.xor(r14d, r14d)?;
            a.test(r13, r13)?;
            a.je(done)?;
            a.set_label(&mut next)?;
            a.imul_3(rdi, r14, std::mem::size_of::<QsaCall>() as i32)?;
            a.add(rdi, r12)?;
            a.call(body)?;
            a.inc(r14)?;
            a.cmp(r14, r13)?;
            a.jb(next)?;
            a.set_label(&mut done)?;
            a.pop(r14)?;
            a.pop(r13)?;
            a.pop(r12)?;
            a.ret()?;
            a.set_label(&mut body)?;
            key_body(a, s)
        }),
        QsaRows::Mode => assemble(|a| {
            let mut sparse = a.create_label();
            let mut done = a.create_label();
            a.mov(r8, rdx)?;
            a.mov(r9, qword_ptr(rsi))?;
            // The last row's complete groups: (position + rows) / compress.
            a.mov(rax, qword_ptr(rdi))?;
            a.add(rax, r9)?;
            a.xor(edx, edx)?;
            a.mov(r10, s.compress as u64)?;
            a.div(r10)?;
            a.cmp(rax, s.groups as i32)?;
            a.ja(sparse)?;
            a.mov(qword_ptr(r8), r9)?;
            a.mov(qword_ptr(rcx), 0)?;
            a.jmp(done)?;
            a.set_label(&mut sparse)?;
            a.mov(qword_ptr(r8), 0)?;
            a.mov(qword_ptr(rcx), r9)?;
            a.set_label(&mut done)?;
            a.ret()
        }),
    }
}

/// `(call: *const QsaRowsAttention, task, scores, scratch)`, task = row · kv_heads + KV head: the
/// row's query heads of that KV head on the decode's row kernel `head`, over the cache up to the
/// row's position when its selection is empty, else over its selected rows gathered into `scratch`
/// (`[2][selected][head_dim]` bf16, the participant's).
///
/// With `indexed` (the same head reading its K/V rows by index, `emit_sdpa_indexed`;
/// `Knobs::qsa_indexed`), a sparse row's heads read the selected rows in the cache through the
/// row's index, nothing gathered: the same bits.
///
/// With `grouped` (`Knobs::qsa_group`, `emit_sdpa_indexed_grouped`): a sparse row's query heads of
/// the K/V head in one call, each selected row read once for them; their scores in the
/// participant's `scratch` (unused by the indexed head), `gqa` × (`selected` rounded up to 16, +
/// 16) f32. The same bits as the head once per query head.
pub(crate) fn qsa_rows_attention(
    head: &[u8],
    indexed: Option<&[u8]>,
    grouped: Option<&[u8]>,
    s: QsaRowsAttentionSpec,
) -> Result<GeneratedKernel, ExecutionError> {
    if s.heads == 0
        || s.kv_heads == 0
        || !s.heads.is_multiple_of(s.kv_heads)
        || s.head_dim == 0
        || s.selected == 0
        || [s.q_row, s.out_row, s.selected * s.head_dim * 2]
            .iter()
            .any(|&n| n > i32::MAX as usize / 4)
    {
        return Err(ExecutionError(format!("no QSA row attention of {s:?}")));
    }
    let gqa = s.heads / s.kv_heads;
    let row_bytes = (s.head_dim * 2) as i32;
    let f = |o: usize| o as i32;
    let mut a = CodeAssembler::new(64).map_err(err)?;
    let mut head_label = a.create_label();
    let mut ix_label = a.create_label();
    let mut group_label = a.create_label();
    let gqa_scores = gqa * (s.selected.next_multiple_of(16) + 16) * 4;
    if grouped.is_some() && (indexed.is_none() || gqa_scores > 2 * s.selected * s.head_dim * 2) {
        return Err(ExecutionError(
            "QSA row attention: the grouped head needs the indexed one and room for its scores"
                .into(),
        ));
    }
    let emit = |a: &mut CodeAssembler| -> Result<(), IcedError> {
        let mut exit = a.create_label();
        let mut dense = a.create_label();
        let mut heads = a.create_label();
        let mut gather = a.create_label();
        let mut next = a.create_label();
        for r in [rbx, rbp, r12, r13, r14, r15] {
            a.push(r)?;
        }
        // [rsp]: the end query head; [rsp + 8]: the scratch; [rsp + 16]: the row; [rsp + 24]: the keys it sees.
        a.sub(rsp, 40)?;
        a.mov(rbx, rdi)?;
        a.mov(rbp, rdx)?;
        a.mov(qword_ptr(rsp + 8), rcx)?;
        a.mov(rax, rsi)?;
        a.xor(edx, edx)?;
        a.mov(rcx, s.kv_heads as u64)?;
        a.div(rcx)?; // rax = row, rdx = KV head
        a.mov(
            rcx,
            qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, rows))),
        )?;
        a.cmp(rax, qword_ptr(rcx))?;
        a.jae(exit)?;
        a.mov(qword_ptr(rsp + 16), rax)?;
        a.mov(r15, rdx)?;
        // r13, r14 = this KV head's keys and values in the cache.
        a.mov(
            r13,
            qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, kv_stride))),
        )?;
        a.imul_2(r13, r15)?;
        a.shl(r13, 1)?;
        a.mov(r14, r13)?;
        a.add(
            r13,
            qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, keys))),
        )?;
        a.add(
            r14,
            qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, values))),
        )?;
        // The row's count.
        a.mov(
            rcx,
            qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, count))),
        )?;
        a.mov(rdx, rax)?;
        a.shl(rdx, 4)?;
        a.mov(r9, qword_ptr(rcx + rdx))?;
        a.test(r9, r9)?;
        a.je(dense)?;
        // The selected rows of this KV head into the scratch: keys at [0], values at [selected ·
        // head_dim].
        a.mov(qword_ptr(rsp + 24), r9)?;
        a.mov(
            r10,
            qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, index))),
        )?;
        a.imul_3(rax, rax, (s.selected * 4) as i32)?;
        a.add(r10, rax)?;
        if indexed.is_some() {
            // The row's positions, read by the indexed head from the cache.
            a.mov(qword_ptr(rsp + 32), r10)?;
            a.jmp(heads)?;
        }
        a.xor(r11d, r11d)?;
        a.set_label(&mut gather)?;
        a.mov(eax, dword_ptr(r10 + r11 * 4))?;
        a.imul_3(rax, rax, row_bytes)?;
        a.imul_3(rdi, r11, row_bytes)?;
        a.add(rdi, qword_ptr(rsp + 8))?;
        a.lea(rsi, ptr(r13 + rax))?;
        a.mov(ecx, row_bytes as u32)?;
        a.rep().movsb()?;
        a.imul_3(rdi, r11, row_bytes)?;
        a.add(rdi, qword_ptr(rsp + 8))?;
        a.add(rdi, (s.selected * s.head_dim * 2) as i32)?;
        a.lea(rsi, ptr(r14 + rax))?;
        a.mov(ecx, row_bytes as u32)?;
        a.rep().movsb()?;
        a.inc(r11)?;
        a.cmp(r11, qword_ptr(rsp + 24))?;
        a.jb(gather)?;
        a.mov(r13, qword_ptr(rsp + 8))?;
        a.lea(r14, ptr(r13 + (s.selected * s.head_dim * 2) as i32))?;
        a.jmp(heads)?;
        // Every position up to the row's.
        a.set_label(&mut dense)?;
        a.mov(qword_ptr(rsp + 32), 0)?;
        a.mov(
            rcx,
            qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, position))),
        )?;
        a.mov(rcx, qword_ptr(rcx))?;
        a.add(rcx, qword_ptr(rsp + 16))?;
        a.inc(rcx)?;
        a.mov(qword_ptr(rsp + 24), rcx)?;
        a.set_label(&mut heads)?;
        if grouped.is_some() {
            // A sparse row: every query head of this K/V head in one call (its scores in the
            // scratch).
            let mut one_by_one = a.create_label();
            a.mov(rax, qword_ptr(rsp + 32))?;
            a.test(rax, rax)?;
            a.je(one_by_one)?;
            a.mov(rax, qword_ptr(rsp + 16))?;
            a.imul_3(r10, rax, s.q_row as i32)?;
            a.imul_3(r11, r15, (gqa * s.q_head) as i32)?;
            a.add(r10, r11)?;
            a.mov(
                rdi,
                qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, q))),
            )?;
            a.lea(rdi, ptr(rdi + r10 * 2))?;
            a.imul_3(r10, rax, s.out_row as i32)?;
            a.imul_3(r11, r15, (gqa * s.head_dim) as i32)?;
            a.add(r10, r11)?;
            a.mov(
                rcx,
                qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, output))),
            )?;
            a.lea(rcx, ptr(rcx + r10 * 2))?;
            a.mov(rsi, qword_ptr(rsp + 32))?;
            a.mov(rdx, qword_ptr(rsp + 8))?;
            a.mov(r8, qword_ptr(rsp + 24))?;
            a.mov(r9, r13)?;
            a.mov(rax, r14)?;
            a.movd(
                xmm0,
                dword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, scale))),
            )?;
            a.movd(
                xmm1,
                dword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, sink))),
            )?;
            a.call(group_label)?;
            a.jmp(exit)?;
            a.set_label(&mut one_by_one)?;
        }
        a.imul_3(r12, r15, gqa as i32)?;
        a.lea(rax, ptr(r12 + gqa as i32))?;
        a.mov(qword_ptr(rsp), rax)?;
        a.set_label(&mut next)?;
        a.mov(rax, qword_ptr(rsp + 16))?;
        a.imul_3(r10, rax, s.q_row as i32)?;
        a.imul_3(r11, r12, s.q_head as i32)?;
        a.add(r10, r11)?;
        a.mov(
            rdi,
            qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, q))),
        )?;
        a.lea(rdi, ptr(rdi + r10 * 2))?;
        a.imul_3(r10, rax, s.out_row as i32)?;
        a.imul_3(r11, r12, s.head_dim as i32)?;
        a.add(r10, r11)?;
        a.mov(
            r8,
            qword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, output))),
        )?;
        a.lea(r8, ptr(r8 + r10 * 2))?;
        a.mov(rsi, r13)?;
        a.mov(rdx, r14)?;
        a.mov(rcx, rbp)?;
        a.mov(r9, qword_ptr(rsp + 24))?;
        a.movd(
            xmm0,
            dword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, scale))),
        )?;
        a.movd(
            xmm1,
            dword_ptr(rbx + f(std::mem::offset_of!(QsaRowsAttention, sink))),
        )?;
        if indexed.is_some() {
            let mut plain = a.create_label();
            let mut called = a.create_label();
            a.mov(rax, qword_ptr(rsp + 32))?;
            a.test(rax, rax)?;
            a.je(plain)?;
            a.call(ix_label)?;
            a.jmp(called)?;
            a.set_label(&mut plain)?;
            a.call(head_label)?;
            a.set_label(&mut called)?;
        } else {
            a.call(head_label)?;
        }
        a.inc(r12)?;
        a.cmp(r12, qword_ptr(rsp))?;
        a.jb(next)?;
        a.set_label(&mut exit)?;
        a.add(rsp, 40)?;
        for r in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        a.ret()
    };
    emit(&mut a).map_err(err)?;
    a.set_label(&mut head_label).map_err(err)?;
    a.db(head).map_err(err)?;
    a.set_label(&mut ix_label).map_err(err)?;
    match indexed {
        Some(bytes) => a.db(bytes).map_err(err)?,
        None => a.nop().map_err(err)?,
    }
    a.set_label(&mut group_label).map_err(err)?;
    match grouped {
        Some(bytes) => a.db(bytes).map_err(err)?,
        None => a.nop().map_err(err)?,
    }
    // SAFETY: SysV64; reads the cache rows the row's index names (positions below the reservation)
    // and writes the participant's scratch and the row's output; the head kernel as in the
    // decode's attention selector.
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}
