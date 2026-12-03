//! Generated SDPA head/chunk traversal: the causal bound of every row and
//! the partial prefill chunks. Calculation never calls the Rust SDPA driver.
use super::{ExecutionError, GeneratedKernel};
pub use crate::jit::execution::abi::{AttentionCall, AttentionSpec};
use crate::jit::sdpa::{CompiledSdpa, CompiledSdpaPrefill};
use iced_x86::code_asm::*;

fn err(e: impl std::fmt::Display) -> ExecutionError {
    ExecutionError(e.to_string())
}

/// Compile the existing decode entry, including the three-call Split form, to
/// an owned relocatable kernel with the same `SdpaHeadFn` SysV64 signature.
pub fn head_kernel(sdpa: &CompiledSdpa) -> Result<GeneratedKernel, ExecutionError> {
    let blobs = sdpa.lowering_blobs();
    if blobs.len() == 1 {
        return unsafe { GeneratedKernel::new(blobs.into_iter().next().unwrap()) };
    }
    let mut a = CodeAssembler::new(64).map_err(err)?;
    let mut labels: Vec<_> = blobs.iter().map(|_| a.create_label()).collect();
    let emit = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.sub(rsp, 72)?;
        for (i, reg) in [rdi, rsi, rdx, rcx, r8, r9].into_iter().enumerate() {
            a.mov(qword_ptr(rsp + (i * 8) as i32), reg)?;
        }
        a.movd(dword_ptr(rsp + 48), xmm1)?;
        // QK(q, k, scores, n, scale).
        a.mov(rdx, rcx)?;
        a.mov(rcx, r9)?;
        a.call(labels[0])?;
        // Softmax(scores, n, sink).
        a.mov(rdi, qword_ptr(rsp + 24))?;
        a.mov(rsi, qword_ptr(rsp + 40))?;
        a.movd(xmm0, dword_ptr(rsp + 48))?;
        a.call(labels[1])?;
        // SV(scores, v, out, n).
        a.mov(rdi, qword_ptr(rsp + 24))?;
        a.mov(rsi, qword_ptr(rsp + 16))?;
        a.mov(rdx, qword_ptr(rsp + 32))?;
        a.mov(rcx, qword_ptr(rsp + 40))?;
        a.call(labels[2])?;
        a.add(rsp, 72)?;
        a.ret()
    };
    emit(&mut a).map_err(err)?;
    for (blob, label) in blobs.iter().zip(&mut labels) {
        a.set_label(label).map_err(err)?;
        a.db(blob).map_err(err)?;
    }
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}

/// Emit `(call: *const AttentionCall, task: usize, worker_scores: *mut f32)`.
/// The caller reserves `ceil(rows / chunk_rows) * heads` tasks. Chunk rows are
/// those of the supplied prefill kernel, or one without it. Every tile takes the block kernel
/// compiled for its rows ([`crate::jit::sdpa::tail_min`]).
pub fn tile_selector(
    sdpa: &CompiledSdpa,
    prefill: Option<&CompiledSdpaPrefill>,
    spec: AttentionSpec,
) -> Result<GeneratedKernel, ExecutionError> {
    tile_selector_with(sdpa, prefill, spec, crate::jit::sdpa::tail_min())
}

/// [`tile_selector`] with `tail_min` given (the measuring arms of one process).
pub(crate) fn tile_selector_with(
    sdpa: &CompiledSdpa,
    prefill: Option<&CompiledSdpaPrefill>,
    spec: AttentionSpec,
    tail_min: usize,
) -> Result<GeneratedKernel, ExecutionError> {
    if spec.heads == 0
        || spec.gqa == 0
        || !spec.heads.is_multiple_of(spec.gqa)
        || spec.head_dim != sdpa.spec().shape.head_dim
        || spec.q_head < spec.head_dim
        || spec
            .heads
            .checked_mul(spec.q_head)
            .is_none_or(|n| n > spec.q_row)
        || spec
            .heads
            .checked_mul(spec.head_dim)
            .is_none_or(|n| n > spec.out_row)
        || [
            spec.heads,
            spec.gqa,
            spec.head_dim,
            spec.q_row,
            spec.q_head,
            spec.out_row,
        ]
        .iter()
        .any(|&n| n > i32::MAX as usize / 2)
    {
        return Err(ExecutionError(
            "invalid generated attention geometry".into(),
        ));
    }
    if let Some(p) = prefill {
        if p.spec().shape != sdpa.spec().shape
            || p.spec().row_stride != spec.q_row
            || p.spec().out_row_stride != spec.out_row
        {
            return Err(ExecutionError(
                "prefill attention kernel incompatible with layer policy".into(),
            ));
        }
    }
    if spec.kv_task && (prefill.is_none() || spec.grouped) {
        return Err(ExecutionError(
            "kv_task: the block kernel, in the default order".into(),
        ));
    }
    if spec.ahead > 0
        && (spec.window == 0 || !spec.whole_block || spec.ahead > i32::MAX as usize / 2)
    {
        return Err(ExecutionError(
            "`ahead` bounds the keys of a whole-block row in a window".into(),
        ));
    }
    if spec.segments && (!spec.whole_block || spec.window > 0 || spec.kv_task) {
        return Err(ExecutionError(
            "`segments`: a whole-block layer without a window".into(),
        ));
    }
    // A sliding layer takes the block kernel of its window (`SdpaPrefillSpec::window`): the chunk's
    // absolute `past` goes in as for a causal one, the kernel moves past the keys before the
    // window. A whole-block layer with a window takes the bidirectional one only (`ahead =
    // window − 1`, `|q − k| < window`), the end of the keys in `rax`.
    if prefill.is_some() && spec.whole_block && spec.window > 0 && spec.ahead + 1 != spec.window {
        return Err(ExecutionError(
            "the unmasked block kernel's window is `|q − k| < window`".into(),
        ));
    }
    if prefill.is_some_and(|p| p.spec().window != spec.window) {
        return Err(ExecutionError(
            "a sliding-window layer takes the block kernel of its window".into(),
        ));
    }
    if prefill.is_some_and(|p| p.spec().full != spec.whole_block) {
        return Err(ExecutionError(
            "a whole-block layer takes the block kernel without the causal mask, and only it"
                .into(),
        ));
    }
    let chunk_rows = prefill.map_or(1, CompiledSdpaPrefill::rows);
    let head = head_kernel(sdpa)?;
    let blocks = prefill.map_or_else(Vec::new, block_variants);
    emit_selector(spec, chunk_rows, head, blocks, tail_min.max(1))
}

/// The bytes of the block kernels of `prefill`'s spec for `1..=rows` rows, index `r − 1`
/// ([`crate::jit::sdpa::prefill_variants`]).
fn block_variants(prefill: &CompiledSdpaPrefill) -> Vec<Option<Vec<u8>>> {
    crate::jit::sdpa::prefill_variants(prefill)
        .iter()
        .map(|p| p.as_ref().map(|p| p.lowering_bytes()))
        .collect()
}

/// The selector with a head kernel that only returns: a row it would serve keeps the output it had.
/// The tests prove with it that every tile of a pass takes a block kernel.
#[cfg(test)]
pub(crate) fn tile_selector_blocks_only(
    prefill: &CompiledSdpaPrefill,
    spec: AttentionSpec,
) -> Result<GeneratedKernel, ExecutionError> {
    emit_selector(
        spec,
        prefill.rows(),
        GeneratedKernel::ret()?,
        block_variants(prefill),
        1,
    )
}

/// The row kernel over the rows `[r13, r14)` of query head r12 (KV head r15), then a jump to
/// `done`.
fn emit_rows(
    a: &mut CodeAssembler,
    spec: AttentionSpec,
    head_label: CodeLabel,
    done: CodeLabel,
) -> Result<(), iced_x86::IcedError> {
    let mut row_loop = a.create_label();
    a.set_label(&mut row_loop)?;
    a.mov(
        rax,
        qword_ptr(rbx + std::mem::offset_of!(AttentionCall, past) as i32),
    )?;
    a.mov(r9, qword_ptr(rax))?;
    // R9 = visible keys: the causal past plus the row itself.
    a.add(r9, r13)?;
    a.inc(r9)?;
    // R10 = byte offset of this KV head: every cache starts at position 0.
    a.mov(
        r10,
        qword_ptr(rbx + std::mem::offset_of!(AttentionCall, kv_stride) as i32),
    )?;
    a.imul_2(r10, r15)?;
    a.shl(r10, 1)?;
    if spec.window > 0 {
        // A sliding window: the last `window` keys. r11 = min(n, window); the key and value
        // pointers move by the keys before the window.
        a.mov(r11, spec.window as u64)?;
        a.cmp(r9, r11)?;
        a.cmovb(r11, r9)?;
        a.mov(rax, r9)?;
        a.sub(rax, r11)?;
        if spec.whole_block {
            // The keys up to the end of the block, from the row's window start (rax); with `ahead`,
            // up to `ahead` keys past the row at most (rcx, free until `arguments`).
            if spec.ahead > 0 {
                a.lea(rcx, ptr(r9 + spec.ahead as i32))?;
            }
            block_end(a, r9)?;
            if spec.ahead > 0 {
                a.cmp(r9, rcx)?;
                a.cmova(r9, rcx)?;
            }
            a.sub(r9, rax)?;
        } else {
            a.mov(r9, r11)?;
        }
        a.imul_3(rax, rax, (2 * spec.head_dim) as i32)?;
        a.add(r10, rax)?;
    } else if spec.segments {
        a.mov(
            r11,
            qword_ptr(rbx + std::mem::offset_of!(AttentionCall, segments) as i32),
        )?;
        segment_keys(a, spec)?;
    } else if spec.whole_block {
        block_end(a, r9)?;
    }
    arguments(a, spec)?;
    a.call(head_label)?;
    a.inc(r13)?;
    a.cmp(r13, r14)?;
    a.jb(row_loop)?;
    a.jmp(done)
}

/// The rows `[r13, r14)` of query head r12 (KV head r15), their count in `[rsp + 16]`: the block
/// kernel compiled for that count, or the row kernel when there is none (`blocks[count − 1]`
/// absent, or fewer than `tail_min` rows). Then a jump to `done`.
fn emit_tile(
    a: &mut CodeAssembler,
    spec: AttentionSpec,
    blocks: &[Option<Vec<u8>>],
    block_labels: &[CodeLabel],
    tail_min: usize,
    head_label: CodeLabel,
    done: CodeLabel,
) -> Result<(), iced_x86::IcedError> {
    // A full tile always takes its block kernel: `tail_min` bounds the partial ones only.
    let tail_min = tail_min.min(blocks.len());
    let mut rows = a.create_label();
    let count = qword_ptr(rsp + 16);
    if tail_min > 1 {
        a.cmp(count, tail_min as i32)?;
        a.jb(rows)?;
    }
    for (i, b) in blocks.iter().enumerate() {
        if b.is_none() && i + 1 >= tail_min {
            a.cmp(count, (i + 1) as i32)?;
            a.je(rows)?;
        }
    }
    a.mov(
        r10,
        qword_ptr(rbx + std::mem::offset_of!(AttentionCall, kv_stride) as i32),
    )?;
    a.imul_2(r10, r15)?;
    a.shl(r10, 1)?;
    if spec.segments {
        // The tile's rows are in one input: its keys.
        a.mov(
            r11,
            qword_ptr(rbx + std::mem::offset_of!(AttentionCall, segments) as i32),
        )?;
        segment_keys(a, spec)?;
    } else if spec.whole_block && spec.window > 0 {
        // The bidirectional window: the tile's absolute `past` as for a causal window, the end of
        // the keys in rax (`arguments` leaves it).
        a.mov(
            rax,
            qword_ptr(rbx + std::mem::offset_of!(AttentionCall, past) as i32),
        )?;
        a.mov(r9, qword_ptr(rax))?;
        a.add(r9, r13)?;
        block_end(a, rax)?;
    } else if spec.whole_block {
        // The block kernel without the mask takes the keys every row sees.
        block_end(a, r9)?;
    } else {
        a.mov(
            rax,
            qword_ptr(rbx + std::mem::offset_of!(AttentionCall, past) as i32),
        )?;
        a.mov(r9, qword_ptr(rax))?;
        a.add(r9, r13)?;
    }
    arguments(a, spec)?;
    // The kernel of the count, the full tile's first: the commonest.
    let present: Vec<usize> = (0..blocks.len())
        .rev()
        .filter(|&i| blocks[i].is_some() && i + 1 >= tail_min)
        .collect();
    for (n, &i) in present.iter().enumerate() {
        if n + 1 < present.len() {
            let mut next = a.create_label();
            a.cmp(count, (i + 1) as i32)?;
            a.jne(next)?;
            a.call(block_labels[i])?;
            a.jmp(done)?;
            a.set_label(&mut next)?;
        } else {
            a.call(block_labels[i])?;
            a.jmp(done)?;
        }
    }
    a.set_label(&mut rows)?;
    a.nop()?;
    emit_rows(a, spec, head_label, done)
}

/// Each task: query head r12 (or the query heads of KV head r15 in turn, `kv_task`) over the chunk
/// `[r13, r14)` of `chunk_rows` rows, the last chunk partial. With block kernels (`blocks[r − 1]`
/// for `r` rows), every tile takes the one of its count; with `segments`, a chunk across inputs is
/// cut where an input starts, each part the kernel of its count on its input's keys. Without them,
/// the row kernel row by row.
fn emit_selector(
    spec: AttentionSpec,
    chunk_rows: usize,
    head: GeneratedKernel,
    blocks: Vec<Option<Vec<u8>>>,
    tail_min: usize,
) -> Result<GeneratedKernel, ExecutionError> {
    let mut a = CodeAssembler::new(64).map_err(err)?;
    let mut head_label = a.create_label();
    let mut block_labels: Vec<CodeLabel> = blocks.iter().map(|_| a.create_label()).collect();
    let has_block = blocks.last().is_some_and(Option::is_some);
    let labels = block_labels.clone();
    let emit = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        let mut exit = a.create_label();
        let mut head_loop = a.create_label();
        let mut next_head = a.create_label();
        for reg in [rbx, rbp, r12, r13, r14, r15] {
            a.push(reg)?;
        }
        // [rsp]: the end of the query heads of a `kv_task`; [rsp + 8]: the first row of the chunk; [rsp + 16]: the
        // rows of a tile; [rsp + 24]: the end of the chunk while its parts run (`segments`).
        a.sub(rsp, 40)?;
        a.mov(rbx, rdi)?;
        a.mov(rbp, rdx)?;
        a.mov(
            rax,
            qword_ptr(rbx + std::mem::offset_of!(AttentionCall, rows) as i32),
        )?;
        a.mov(r8, qword_ptr(rax))?;
        a.test(r8, r8)?;
        a.je(exit)?;
        a.mov(rax, r8)?;
        a.xor(edx, edx)?;
        a.mov(r11, chunk_rows as u64)?;
        a.div(r11)?;
        a.test(rdx, rdx)?;
        a.setne(dl)?;
        a.movzx(edx, dl)?;
        a.add(rax, rdx)?;
        a.mov(rcx, rax)?; // chunks
        a.mov(rax, rsi)?;
        a.xor(edx, edx)?;
        if spec.kv_task {
            // Task = KV head · chunks + chunk: the query heads `kv · gqa ..` in turn.
            a.div(rcx)?;
            a.imul_3(r12, rax, spec.gqa as i32)?;
            a.lea(rax, ptr(r12 + spec.gqa as i32))?;
            a.mov(qword_ptr(rsp), rax)?;
        } else if spec.grouped {
            a.mov(r10, spec.gqa as u64)?;
            a.div(r10)?;
            a.mov(r12, rdx)?; // q head within KV group
            a.xor(edx, edx)?;
            a.div(rcx)?; // KV head and chunk
            a.imul_3(rax, rax, spec.gqa as i32)?;
            a.add(r12, rax)?;
        } else {
            a.div(rcx)?;
            a.mov(r12, rax)?;
        }
        a.cmp(r12, spec.heads as i32)?;
        a.jae(exit)?;
        a.imul_3(r13, rdx, chunk_rows as i32)?;
        a.lea(r14, ptr(r13 + chunk_rows as i32))?;
        a.cmp(r14, r8)?;
        a.cmova(r14, r8)?;
        a.mov(qword_ptr(rsp + 8), r13)?;
        a.mov(rax, r12)?;
        a.xor(edx, edx)?;
        a.mov(r10, spec.gqa as u64)?;
        a.div(r10)?;
        a.mov(r15, rax)?;
        a.set_label(&mut head_loop)?;
        a.mov(r13, qword_ptr(rsp + 8))?;
        let done = if spec.kv_task { next_head } else { exit };
        if !has_block {
            emit_rows(a, spec, head_label, done)?;
        } else if spec.segments {
            // The chunk in parts, one per input: r14 the end of the part while it runs.
            let mut part = a.create_label();
            let mut scan = a.create_label();
            let mut scanned = a.create_label();
            let mut part_done = a.create_label();
            a.mov(qword_ptr(rsp + 24), r14)?;
            a.set_label(&mut part)?;
            a.mov(
                r11,
                qword_ptr(rbx + std::mem::offset_of!(AttentionCall, segments) as i32),
            )?;
            a.mov(eax, dword_ptr(r11 + r13 * 8))?;
            a.mov(rcx, r13)?;
            a.set_label(&mut scan)?;
            a.inc(rcx)?;
            a.cmp(rcx, qword_ptr(rsp + 24))?;
            a.jae(scanned)?;
            a.cmp(eax, dword_ptr(r11 + rcx * 8))?;
            a.je(scan)?;
            a.set_label(&mut scanned)?;
            a.mov(r14, rcx)?;
            a.sub(rcx, r13)?;
            a.mov(qword_ptr(rsp + 16), rcx)?;
            emit_tile(a, spec, &blocks, &labels, tail_min, head_label, part_done)?;
            a.set_label(&mut part_done)?;
            a.mov(r13, r14)?;
            a.mov(r14, qword_ptr(rsp + 24))?;
            a.cmp(r13, r14)?;
            a.jb(part)?;
            a.jmp(done)?;
        } else {
            a.mov(rax, r14)?;
            a.sub(rax, r13)?;
            a.mov(qword_ptr(rsp + 16), rax)?;
            emit_tile(a, spec, &blocks, &labels, tail_min, head_label, done)?;
        }
        if spec.kv_task {
            a.set_label(&mut next_head)?;
            a.inc(r12)?;
            a.cmp(r12, qword_ptr(rsp))?;
            a.jb(head_loop)?;
        }
        a.set_label(&mut exit)?;
        a.add(rsp, 40)?;
        for reg in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(reg)?;
        }
        a.ret()
    };
    emit(&mut a).map_err(err)?;
    a.set_label(&mut head_label).map_err(err)?;
    a.db(&head.bytes).map_err(err)?;
    for (blob, label) in blocks.iter().zip(&mut block_labels) {
        if let Some(blob) = blob {
            a.set_label(label).map_err(err)?;
            a.db(blob).map_err(err)?;
        }
    }
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}

/// [`AttentionSpec::segments`]: with r11 the segments and r13 the row, r9 = the keys of the row's input and r10
/// moved to its first one (rax clobbered).
fn segment_keys(a: &mut CodeAssembler, spec: AttentionSpec) -> Result<(), iced_x86::IcedError> {
    a.mov(eax, dword_ptr(r11 + r13 * 8))?;
    a.mov(r9d, dword_ptr(r11 + r13 * 8 + 4))?;
    a.sub(r9, rax)?;
    a.imul_3(rax, rax, (2 * spec.head_dim) as i32)?;
    a.add(r10, rax)?;
    Ok(())
}

/// `reg` = the end of the block, `past + rows` (r11 clobbered): the keys a whole-block row sees.
fn block_end(a: &mut CodeAssembler, reg: AsmRegister64) -> Result<(), iced_x86::IcedError> {
    a.mov(
        r11,
        qword_ptr(rbx + std::mem::offset_of!(AttentionCall, rows) as i32),
    )?;
    a.mov(reg, qword_ptr(r11))?;
    a.mov(
        r11,
        qword_ptr(rbx + std::mem::offset_of!(AttentionCall, past) as i32),
    )?;
    a.add(reg, qword_ptr(r11))?;
    Ok(())
}

// R10 = byte offset within each KV buffer, R9 = n/past. Live state is in
// callee-saved registers; every generated head may clobber all argument registers.
fn arguments(a: &mut CodeAssembler, spec: AttentionSpec) -> Result<(), iced_x86::IcedError> {
    a.mov(
        rsi,
        qword_ptr(rbx + std::mem::offset_of!(AttentionCall, keys) as i32),
    )?;
    a.add(rsi, r10)?;
    a.mov(
        rdx,
        qword_ptr(rbx + std::mem::offset_of!(AttentionCall, values) as i32),
    )?;
    a.add(rdx, r10)?;
    a.mov(rcx, rbp)?;
    a.mov(
        rdi,
        qword_ptr(rbx + std::mem::offset_of!(AttentionCall, q) as i32),
    )?;
    a.imul_3(r10, r13, spec.q_row as i32)?;
    a.imul_3(r11, r12, spec.q_head as i32)?;
    a.add(r10, r11)?;
    a.lea(rdi, ptr(rdi + r10 * 2))?;
    a.mov(
        r8,
        qword_ptr(rbx + std::mem::offset_of!(AttentionCall, output) as i32),
    )?;
    a.imul_3(r10, r13, spec.out_row as i32)?;
    a.imul_3(r11, r12, spec.head_dim as i32)?;
    a.add(r10, r11)?;
    a.lea(r8, ptr(r8 + r10 * 2))?;
    a.movd(
        xmm0,
        dword_ptr(rbx + std::mem::offset_of!(AttentionCall, scale) as i32),
    )?;
    a.movd(
        xmm1,
        dword_ptr(rbx + std::mem::offset_of!(AttentionCall, sink) as i32),
    )?;
    Ok(())
}
