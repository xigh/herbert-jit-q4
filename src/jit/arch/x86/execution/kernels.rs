//! Small generated data-movement/output kernels for plan lowering.
use super::{ExecutionError, GeneratedKernel};
use iced_x86::code_asm::*;

fn assemble(a: &mut CodeAssembler) -> Result<GeneratedKernel, ExecutionError> {
    let bytes = a.assemble(0).map_err(|e| ExecutionError(e.to_string()))?;
    // SAFETY: these emitters obey SysV64 and only access their declared buffers.
    unsafe { GeneratedKernel::new(bytes) }
}

/// Emit a copy of `bytes` from `[source + source_offset]` to
/// `[destination + destination_offset]`, both known at assembly.
///
/// The width is taken as wide as the machine allows and the move is unrolled,
/// so a short run costs no loop and no string-move startup; past `UNROLL_MAX`
/// chunks it becomes one `rep movsb`, which clobbers rsi, rdi and rcx. The
/// vector registers used sit above the eight the task loop fills with float
/// arguments. Both sides must be disjoint.
pub(super) fn copy_constant(
    a: &mut CodeAssembler,
    destination: AsmRegister64,
    destination_offset: usize,
    source: AsmRegister64,
    source_offset: usize,
    bytes: usize,
) -> Result<(), iced_x86::IcedError> {
    const UNROLL_MAX: usize = 32;
    let widest = match crate::jit::engine_isa() {
        crate::jit::IsaEngine::Avx512 => 64,
        crate::jit::IsaEngine::Avx2 => 32,
        crate::jit::IsaEngine::NeonBf16
        | crate::jit::IsaEngine::Rvv
        | crate::jit::IsaEngine::BelowFloor => 16,
    };
    if bytes == 0 {
        return Ok(());
    }
    let chunks = {
        let (mut left, mut count) = (bytes, 0usize);
        while left > 0 {
            left -= [64, 32, 16, 8, 4, 2, 1]
                .into_iter()
                .find(|width| *width <= widest && *width <= left)
                .unwrap_or(1);
            count += 1;
        }
        count
    };
    if chunks > UNROLL_MAX {
        // Through rax first: either side may already be rsi or rdi.
        a.lea(rax, ptr(source + source_offset as i32))?;
        a.lea(rdi, ptr(destination + destination_offset as i32))?;
        a.mov(rsi, rax)?;
        a.mov(rcx, bytes as u64)?;
        return a.rep().movsb();
    }
    let mut left = bytes;
    let mut at = 0usize;
    while left > 0 {
        let (source_at, destination_at) = (
            (source_offset + at) as i32,
            (destination_offset + at) as i32,
        );
        let width = match left {
            n if n >= 64 && widest >= 64 => {
                a.vmovdqu64(zmm16, ptr(source + source_at))?;
                a.vmovdqu64(ptr(destination + destination_at), zmm16)?;
                64
            }
            n if n >= 32 && widest >= 32 => {
                a.vmovdqu(ymm8, ptr(source + source_at))?;
                a.vmovdqu(ptr(destination + destination_at), ymm8)?;
                32
            }
            n if n >= 16 => {
                a.movups(xmm8, ptr(source + source_at))?;
                a.movups(ptr(destination + destination_at), xmm8)?;
                16
            }
            n if n >= 8 => {
                a.mov(rax, qword_ptr(source + source_at))?;
                a.mov(qword_ptr(destination + destination_at), rax)?;
                8
            }
            n if n >= 4 => {
                a.mov(eax, dword_ptr(source + source_at))?;
                a.mov(dword_ptr(destination + destination_at), eax)?;
                4
            }
            n if n >= 2 => {
                a.mov(ax, word_ptr(source + source_at))?;
                a.mov(word_ptr(destination + destination_at), ax)?;
                2
            }
            _ => {
                a.mov(al, byte_ptr(source + source_at))?;
                a.mov(byte_ptr(destination + destination_at), al)?;
                1
            }
        };
        left -= width;
        at += width;
    }
    Ok(())
}

/// Emit the backend's bf16 argmax `(logits, result_u32, vocabulary_size)`.
/// Uses strict float `>`: first tie wins, NaNs are ignored, all -inf/NaN yields
/// index zero. Vocabulary length must fit a u32 (checked by model lowering).
pub fn argmax_bf16() -> Result<GeneratedKernel, ExecutionError> {
    fn emit(a: &mut CodeAssembler) -> Result<(), iced_x86::IcedError> {
        let mut next = a.create_label();
        let mut keep = a.create_label();
        let mut done = a.create_label();
        a.mov(eax, 0xff800000u32)?;
        a.movd(xmm0, eax)?;
        a.xor(r8d, r8d)?;
        a.xor(ecx, ecx)?;
        a.test(rdx, rdx)?;
        a.je(done)?;
        a.set_label(&mut next)?;
        a.movzx(eax, word_ptr(rdi + rcx * 2))?;
        a.shl(eax, 16)?;
        a.movd(xmm1, eax)?;
        a.ucomiss(xmm1, xmm0)?;
        // Unordered sets CF/ZF, so JBE also skips NaN candidates.
        a.jbe(keep)?;
        a.movaps(xmm0, xmm1)?;
        a.mov(r8d, ecx)?;
        a.set_label(&mut keep)?;
        a.inc(rcx)?;
        a.cmp(rcx, rdx)?;
        a.jb(next)?;
        a.set_label(&mut done)?;
        a.mov(dword_ptr(rsi), r8d)?;
        a.ret()
    }
    let mut a = CodeAssembler::new(64).map_err(|e| ExecutionError(e.to_string()))?;
    emit(&mut a).map_err(|e| ExecutionError(e.to_string()))?;
    assemble(&mut a)
}

/// Emit one slice of a sliced argmax (`Knobs::argmax_tasks`, x86-64): `(logits, slots: *mut u64,
/// vocab, task, slices)`; the slice `[task·c, min((task + 1)·c, vocab))`, `c = ceil(vocab /
/// slices)`, scanned as [`argmax_bf16`] scans the whole (a later value wins only when strictly
/// greater, NaN skipped), its maximum and the index of its first occurrence into `slots[task]` as
/// `(f32 bits << 32) | index` (−inf and the slice's first index when nothing beats −inf).
pub fn argmax_slices() -> Result<GeneratedKernel, ExecutionError> {
    fn emit(a: &mut CodeAssembler) -> Result<(), iced_x86::IcedError> {
        let mut next = a.create_label();
        let mut keep = a.create_label();
        let mut done = a.create_label();
        // rsi = &slots[task]; r10 = chunk = ceil(vocab / slices); r9 = first, r11 = end.
        a.lea(rsi, qword_ptr(rsi + rcx * 8))?;
        a.mov(r11, rdx)?;
        a.lea(rax, qword_ptr(rdx + r8 - 1))?;
        a.xor(edx, edx)?;
        a.div(r8)?;
        a.mov(r10, rax)?;
        a.imul_2(rax, rcx)?;
        a.mov(r9, rax)?;
        a.lea(rcx, qword_ptr(rax + r10))?;
        a.cmp(rcx, r11)?;
        a.cmovb(r11, rcx)?;
        a.mov(eax, 0xff800000u32)?;
        a.movd(xmm0, eax)?;
        a.mov(r8, r9)?;
        a.mov(rcx, r9)?;
        a.cmp(rcx, r11)?;
        a.jae(done)?;
        a.set_label(&mut next)?;
        a.movzx(eax, word_ptr(rdi + rcx * 2))?;
        a.shl(eax, 16)?;
        a.movd(xmm1, eax)?;
        a.ucomiss(xmm1, xmm0)?;
        a.jbe(keep)?;
        a.movaps(xmm0, xmm1)?;
        a.mov(r8, rcx)?;
        a.set_label(&mut keep)?;
        a.inc(rcx)?;
        a.cmp(rcx, r11)?;
        a.jb(next)?;
        a.set_label(&mut done)?;
        a.movd(eax, xmm0)?;
        a.shl(rax, 32)?;
        a.mov(r8d, r8d)?;
        a.or(rax, r8)?;
        a.mov(qword_ptr(rsi), rax)?;
        a.ret()
    }
    let mut a = CodeAssembler::new(64).map_err(|e| ExecutionError(e.to_string()))?;
    emit(&mut a).map_err(|e| ExecutionError(e.to_string()))?;
    assemble(&mut a)
}

/// Emit the merge of a sliced argmax: `(slots: *const u64, argmax: *mut u32, slices)`; the slices
/// in order, a later one winning only when its maximum is strictly greater: the index
/// [`argmax_bf16`] would give (0 when nothing beats −inf).
pub fn argmax_merge() -> Result<GeneratedKernel, ExecutionError> {
    fn emit(a: &mut CodeAssembler) -> Result<(), iced_x86::IcedError> {
        let mut next = a.create_label();
        let mut keep = a.create_label();
        let mut done = a.create_label();
        a.mov(eax, 0xff800000u32)?;
        a.movd(xmm0, eax)?;
        a.xor(r8d, r8d)?;
        a.xor(ecx, ecx)?;
        a.test(rdx, rdx)?;
        a.je(done)?;
        a.set_label(&mut next)?;
        a.mov(rax, qword_ptr(rdi + rcx * 8))?;
        a.mov(r9, rax)?;
        a.shr(rax, 32)?;
        a.movd(xmm1, eax)?;
        a.ucomiss(xmm1, xmm0)?;
        a.jbe(keep)?;
        a.movaps(xmm0, xmm1)?;
        a.mov(r8d, r9d)?;
        a.set_label(&mut keep)?;
        a.inc(rcx)?;
        a.cmp(rcx, rdx)?;
        a.jb(next)?;
        a.set_label(&mut done)?;
        a.mov(dword_ptr(rsi), r8d)?;
        a.ret()
    }
    let mut a = CodeAssembler::new(64).map_err(|e| ExecutionError(e.to_string()))?;
    emit(&mut a).map_err(|e| ExecutionError(e.to_string()))?;
    assemble(&mut a)
}

/// Emit the token embedding lookup: `(token: *const u32, table: *const u16, out: *mut u16, width:
/// usize)`, the bf16 row of `width` elements of the table copied for the token.
pub fn embedding() -> Result<GeneratedKernel, ExecutionError> {
    fn emit(a: &mut CodeAssembler) -> Result<(), iced_x86::IcedError> {
        // The row is contiguous on both sides, so it moves with one string copy
        // instead of a word at a time.
        // `rep movsb` reads its operands in rsi, rdi and rcx: the destination is
        // moved into rdi after the token identifier has been read from it, and the
        // call site reloads all six argument registers from the binding before each
        // task, so clobbering them here costs nothing. A row of zero values moves
        // nothing on its own, which retires the guard the loop needed, and the
        // direction flag is zero throughout the program — nothing ever sets it.
        a.mov(eax, dword_ptr(rdi))?;
        a.imul_2(rax, rcx)?;
        a.lea(rsi, ptr(rsi + rax * 2))?;
        a.mov(rdi, rdx)?;
        a.shl(rcx, 1)?;
        a.rep().movsb()?;
        a.ret()
    }
    let mut a = CodeAssembler::new(64).map_err(|e| ExecutionError(e.to_string()))?;
    emit(&mut a).map_err(|e| ExecutionError(e.to_string()))?;
    assemble(&mut a)
}

/// Restore canonical BF16 vocabulary order from two contiguous packed logit runs.
///
/// Takes a padded source with one readable BF16 guard word, a slice of u32
/// offsets into that source, and a disjoint destination of `rows` BF16 values.
#[allow(dead_code)]
pub(crate) fn mixed_head_gather(rows: usize) -> Result<GeneratedKernel, ExecutionError> {
    if rows == 0 || !rows.is_multiple_of(16) || rows / 16 > i32::MAX as usize {
        return Err(ExecutionError(
            "invalid native mixed-head logit gather width".into(),
        ));
    }
    let build = || -> Result<CodeAssembler, iced_x86::IcedError> {
        let mut a = CodeAssembler::new(64)?;
        a.mov(ecx, (rows / 16) as u32)?;
        let mut top = a.create_label();
        a.set_label(&mut top)?;
        a.vmovdqu32(zmm1, zmmword_ptr(rsi))?;
        a.kxnorw(k1, k1, k1)?;
        a.vpgatherdd(zmm0.k1(), dword_ptr(rdi + zmm1 * 2))?;
        a.vpmovdw(ymmword_ptr(rdx), zmm0)?;
        a.add(rsi, 64)?;
        a.add(rdx, 32)?;
        a.dec(ecx)?;
        a.jne(top)?;
        a.vzeroupper()?;
        a.ret()?;
        Ok(a)
    };
    assemble(&mut build().map_err(|e| ExecutionError(e.to_string()))?)
}

#[cfg(test)]
mod mixed_head_tests {
    use super::*;

    #[test]
    fn native_mixed_head_gather_restores_bf16_token_order() {
        let f = crate::core::isa::feature;
        if !(f("avx512f") && f("avx512bw")) {
            return;
        }
        let count = 64;
        let mut source: Vec<u16> = (0..count).map(|i| (i * 1703 + 0x7f80) as u16).collect();
        source.push(0xdead); // A 32-bit gather may read this after the last logit.
        let map: Vec<_> = (0..count).map(|i| ((i * 13 + 63) % count) as u32).collect();
        let kernel = mixed_head_gather(count).unwrap();
        let page = crate::jit::arch::map_exec(kernel.bytes.len(), |mem| {
            mem.copy_from_slice(&kernel.bytes)
        })
        .unwrap();
        let run: unsafe extern "sysv64" fn(*const u16, *const u32, *mut u16) =
            unsafe { std::mem::transmute(page.as_ptr()) };
        let mut output = vec![0xf00d; count + 1];
        unsafe { run(source.as_ptr(), map.as_ptr(), output.as_mut_ptr()) };
        assert_eq!(output[count], 0xf00d);
        for (&got, &index) in output.iter().zip(&map) {
            assert_eq!(got, source[index as usize]);
        }
    }
}
