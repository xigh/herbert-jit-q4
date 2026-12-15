//! Generated traversal of the existing bf16 R16 projection kernels.
use super::{ExecutionError, GeneratedKernel};
use crate::jit::compile::CompiledGemm;
use crate::jit::emit::b_block_bytes;
pub use crate::jit::execution::abi::Bf16Call;
use iced_x86::code_asm::*;

fn err(e: impl std::fmt::Display) -> ExecutionError {
    ExecutionError(e.to_string())
}

/// Emit `(call: *const Bf16Call, task: usize)`. The tasks run the grid in
/// N-external / M-internal order; input offsets, variable column widths and
/// M/N tails follow the column plan of `CompiledGemm`.
/// All copied kernels retain their original instruction streams.
pub fn tile_selector(gemm: &CompiledGemm) -> Result<GeneratedKernel, ExecutionError> {
    tile_selector_band(gemm, crate::jit::knobs::knobs().gemm_band)
}

/// [`tile_selector`] with bands of `band` rows (`Knobs::gemm_band`; 0 = off).
pub fn tile_selector_band(
    gemm: &CompiledGemm,
    band: usize,
) -> Result<GeneratedKernel, ExecutionError> {
    let shape = gemm.shape();
    let mr = gemm.tile().mr;
    let ce = gemm.c_elem_bytes();
    let (format, n_tiles, blobs) = gemm.lowering_parts();
    let int8 = gemm.options().neon.w_int8;
    let a_row = if int8 {
        Some(crate::jit::int8::a_row_bytes(shape.k))
    } else {
        shape.k.checked_mul(format.elem_bytes())
    };
    let b_column = if int8 {
        Some(crate::jit::int8::packed_block_bytes(shape.k, &gemm.options().neon) / 16)
    } else {
        shape.k_pairs().checked_mul(4)
    };
    if [
        a_row,
        b_column,
        Some(shape.n),
        Some(n_tiles.len()),
        Some(mr),
    ]
    .into_iter()
    .any(|v| v.is_none_or(|n| n > i32::MAX as usize))
    {
        return Err(ExecutionError(
            "bf16 projection exceeds addressing domain".into(),
        ));
    }
    debug_assert!(int8 || b_column.unwrap() * 16 == b_block_bytes(shape.k_pairs()));
    // `Knobs::gemm_band` (rows; 0 = off): row tiles per band.
    let band_tiles = if band > 0 {
        band.div_ceil(mr).max(1)
    } else {
        0
    };
    if band_tiles * n_tiles.len() > i32::MAX as usize {
        return Err(ExecutionError(
            "bf16 projection band exceeds addressing domain".into(),
        ));
    }
    // Runs keep the selector proportional to distinct widths/tails, even for a
    // large language head with thousands of equal-width column tiles.
    let mut runs = Vec::new();
    let mut start = 0;
    while start < n_tiles.len() {
        let kind = n_tiles[start].1;
        let mut end = start + 1;
        while end < n_tiles.len() && n_tiles[end].1 == kind {
            end += 1;
        }
        let width = if end - start > 1 {
            n_tiles[start + 1].0 - n_tiles[start].0
        } else {
            0
        };
        runs.push((start, end, n_tiles[start].0, width, kind));
        start = end;
    }
    let mut a = CodeAssembler::new(64).map_err(err)?;
    let mut entries: Vec<_> = blobs.iter().map(|_| a.create_label()).collect();
    let mut kinds: Vec<_> = (0..blobs.len() / mr).map(|_| a.create_label()).collect();
    let emit = |a: &mut CodeAssembler,
                entries: &[CodeLabel],
                kinds: &mut [CodeLabel]|
     -> Result<(), iced_x86::IcedError> {
        let mut exit = a.create_label();
        let mut rows_ready = a.create_label();
        // Three pushes align the stack for SysV64 calls on every OS.
        for reg in [rbx, r12, r13] {
            a.push(reg)?;
        }
        a.mov(rbx, rdi)?;
        a.mov(
            r10,
            qword_ptr(rbx + std::mem::offset_of!(Bf16Call, rows) as i32),
        )?;
        a.mov(
            rax,
            qword_ptr(rbx + std::mem::offset_of!(Bf16Call, row_count) as i32),
        )?;
        a.test(rax, rax)?;
        a.je(rows_ready)?;
        a.mov(r10, qword_ptr(rax))?;
        a.set_label(&mut rows_ready)?;
        a.test(r10, r10)?;
        a.je(exit)?;
        // Overflow-free ceil(rows / mr).
        a.mov(rax, r10)?;
        a.xor(edx, edx)?;
        a.mov(r11, mr as u64)?;
        a.div(r11)?;
        a.test(rdx, rdx)?;
        a.setne(dl)?;
        a.movzx(edx, dl)?;
        a.add(rax, rdx)?;
        a.mov(rcx, rax)?;
        a.mov(rax, rsi)?;
        a.xor(edx, edx)?;
        if band_tiles > 0 {
            // `Knobs::gemm_band`: bands of `band_tiles` row tiles, each band's tasks every column
            // tile (outer) by its row tiles (inner): band = task / (band_tiles · column
            // tiles), then in the band (of `t` tiles, fewer in the last one) column =
            // rest / t, row tile = band · band_tiles + rest % t.
            a.mov(r9, (band_tiles * n_tiles.len()) as u64)?;
            a.div(r9)?;
            a.imul_3(r13, rax, band_tiles as i32)?;
            // A band past the last row tile: the grid's spare tasks (a call whose row count is
            // below its grid's, e.g. `mtp-fc-hidden`) find no tile, as the columns-outer order's
            // do; without this, `rcx − r13` wraps and the task runs a full tile past the rows.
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
        // RAX=column tile, R13=first row, R12=height.
        a.imul_3(r13, rdx, mr as i32)?;
        a.mov(r12, r10)?;
        a.sub(r12, r13)?;
        a.cmp(r12, r11)?;
        a.cmova(r12, r11)?;
        for &(start, end, offset, width, kind) in &runs {
            let mut next = a.create_label();
            a.cmp(rax, end as i32)?;
            a.jae(next)?;
            a.mov(r9, rax)?;
            a.sub(r9, start as i32)?;
            a.imul_3(r9, r9, width as i32)?;
            a.add(r9, offset as i32)?;
            a.jmp(kinds[kind])?;
            a.set_label(&mut next)?;
            a.nop()?;
        }
        a.jmp(exit)?;
        for (kind, label) in kinds.iter_mut().enumerate() {
            a.set_label(label)?;
            a.mov(
                rdi,
                qword_ptr(rbx + std::mem::offset_of!(Bf16Call, activations) as i32),
            )?;
            a.imul_3(r10, r13, a_row.unwrap() as i32)?;
            a.add(rdi, r10)?;
            a.mov(
                rsi,
                qword_ptr(rbx + std::mem::offset_of!(Bf16Call, weights) as i32),
            )?;
            a.imul_3(r10, r9, b_column.unwrap() as i32)?;
            a.add(rsi, r10)?;
            a.mov(
                rdx,
                qword_ptr(rbx + std::mem::offset_of!(Bf16Call, output) as i32),
            )?;
            a.imul_3(r10, r13, shape.n as i32)?;
            a.add(r10, r9)?;
            a.imul_3(r10, r10, ce as i32)?;
            a.add(rdx, r10)?;
            for height in 1..=mr {
                let mut next = a.create_label();
                a.cmp(r12, height as i32)?;
                a.jne(next)?;
                a.call(entries[kind * mr + height - 1])?;
                a.jmp(exit)?;
                a.set_label(&mut next)?;
                a.nop()?;
            }
            a.jmp(exit)?;
        }
        a.set_label(&mut exit)?;
        for reg in [r13, r12, rbx] {
            a.pop(reg)?;
        }
        a.ret()
    };
    emit(&mut a, &entries, &mut kinds).map_err(err)?;
    for (blob, label) in blobs.iter().zip(&mut entries) {
        a.set_label(label).map_err(err)?;
        a.db(blob).map_err(err)?;
    }
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}

/// Emit `(call: *const Bf16MultiCall, task: usize)`: several projections of one input in one node
/// (`Knobs::x86_fuse`), their column tiles one after the other (part `i` owns the column tiles
/// `s_i..e_i`, over every row tile). A task jumps into its part's own [`tile_selector`] (copied
/// whole) with that part's call and task index: each projection runs its kernels as in a node of
/// its own, hence the same bits.
///
/// `one_row`: the node runs on blocks of one row only (the decode), so every part has one row tile
/// whatever its tile height, and the heights may differ. `prefetch_tasks`: that many tasks after
/// the projections', each bringing its share of `call.prefetch_bytes` at `call.prefetch` into the
/// caches (`prefetcht1` by line; nothing written).
pub fn multi_tile_selector(
    parts: &[&CompiledGemm],
    one_row: bool,
    prefetch_tasks: usize,
) -> Result<GeneratedKernel, ExecutionError> {
    use crate::jit::execution::abi::Bf16MultiCall;
    if parts.is_empty() || parts.len() > 16 {
        return Err(ExecutionError(
            "a fused projection node takes one to sixteen parts".into(),
        ));
    }
    let mr = if one_row { 1 } else { parts[0].tile().mr };
    if !one_row && parts.iter().any(|p| p.tile().mr != mr) {
        return Err(ExecutionError(
            "the parts of a fused projection node must share the tile height".into(),
        ));
    }
    if prefetch_tasks > 64 {
        return Err(ExecutionError("at most 64 prefetching tasks".into()));
    }
    let selectors: Vec<GeneratedKernel> = parts
        .iter()
        .map(|p| tile_selector(p))
        .collect::<Result<_, _>>()?;
    let mut bounds = Vec::with_capacity(parts.len());
    let mut start = 0usize;
    for p in parts {
        bounds.push((start, start + p.n_tile_count()));
        start += p.n_tile_count();
    }
    if start > i32::MAX as usize || mr > i32::MAX as usize {
        return Err(ExecutionError(
            "fused projection exceeds addressing domain".into(),
        ));
    }
    let first = std::mem::offset_of!(Bf16MultiCall, calls);
    let mut a = CodeAssembler::new(64).map_err(err)?;
    let mut entries: Vec<CodeLabel> = selectors.iter().map(|_| a.create_label()).collect();
    let emit = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        let mut exit = a.create_label();
        let mut rows_ready = a.create_label();
        a.mov(
            r10,
            qword_ptr(rdi + (first + std::mem::offset_of!(Bf16Call, rows)) as i32),
        )?;
        a.mov(
            rax,
            qword_ptr(rdi + (first + std::mem::offset_of!(Bf16Call, row_count)) as i32),
        )?;
        a.test(rax, rax)?;
        a.je(rows_ready)?;
        a.mov(r10, qword_ptr(rax))?;
        a.set_label(&mut rows_ready)?;
        a.test(r10, r10)?;
        a.je(exit)?;
        // r8 = m_tiles = ceil(rows / mr); rax = column tile over all parts, rdx = row tile.
        a.lea(rax, qword_ptr(r10 + (mr as i32 - 1)))?;
        a.xor(edx, edx)?;
        a.mov(r11, mr as u64)?;
        a.div(r11)?;
        a.mov(r8, rax)?;
        a.mov(rax, rsi)?;
        a.xor(edx, edx)?;
        a.div(r8)?;
        if one_row {
            // One row: one row tile; a later row would be refused by the parts' own selectors'
            // bounds, never asked.
            a.cmp(r10, 1)?;
            a.jne(exit)?;
        }
        for (i, &(s, e)) in bounds.iter().enumerate() {
            let mut next = a.create_label();
            a.cmp(rax, e as i32)?;
            a.jae(next)?;
            // The part's task: (column tile − s) · m_tiles + row tile; its call.
            a.sub(rax, s as i32)?;
            a.imul_2(rax, r8)?;
            a.add(rax, rdx)?;
            a.mov(rsi, rax)?;
            a.add(rdi, (first + i * std::mem::size_of::<Bf16Call>()) as i32)?;
            a.jmp(entries[i])?;
            a.set_label(&mut next)?;
            a.nop()?;
        }
        if prefetch_tasks > 0 {
            // Task j = rax − start of the prefetching tasks: lines [j·chunk, min((j + 1)·chunk,
            // bytes)), chunk = ceil(bytes / tasks) rounded up to a line.
            let mut line = a.create_label();
            a.cmp(rax, (start + prefetch_tasks) as i32)?;
            a.jae(exit)?;
            a.sub(rax, start as i32)?;
            a.mov(
                rcx,
                qword_ptr(rdi + std::mem::offset_of!(Bf16MultiCall, prefetch_bytes) as i32),
            )?;
            a.mov(
                r9,
                qword_ptr(rdi + std::mem::offset_of!(Bf16MultiCall, prefetch) as i32),
            )?;
            a.test(r9, r9)?;
            a.je(exit)?;
            // r11 = chunk.
            a.lea(r11, qword_ptr(rcx + (prefetch_tasks * 64 - 1) as i32))?;
            a.mov(r10, rax)?;
            a.mov(rax, r11)?;
            a.xor(edx, edx)?;
            a.mov(r8, (prefetch_tasks * 64) as u64)?;
            a.div(r8)?;
            a.shl(rax, 6)?;
            a.mov(r11, rax)?;
            // r8 = first byte, r10 = end byte (clamped to bytes).
            a.imul_2(r10, r11)?;
            a.mov(r8, r10)?;
            a.add(r10, r11)?;
            a.cmp(r10, rcx)?;
            a.cmova(r10, rcx)?;
            a.cmp(r8, r10)?;
            a.jae(exit)?;
            a.set_label(&mut line)?;
            a.prefetcht1(byte_ptr(r9 + r8))?;
            a.add(r8, 64)?;
            a.cmp(r8, r10)?;
            a.jb(line)?;
        }
        a.set_label(&mut exit)?;
        a.ret()
    };
    emit(&mut a).map_err(err)?;
    for (selector, label) in selectors.iter().zip(&mut entries) {
        a.set_label(label).map_err(err)?;
        a.db(&selector.bytes).map_err(err)?;
    }
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}

/// Wrap `inner` (a task kernel whose task index is its second argument, `rsi`) so that the node
/// also prefetches memory on tasks of its own (`Knobs::qwen4_prefetch_mixer`): tasks
/// `0..inner_tasks` jump into `inner` unchanged; task `inner_tasks + j` brings its share of the
/// `ranges` (`(address, bytes, tasks)` each, the addresses fixed at the lowering) into the caches
/// by `prefetcht1`, one line at a time, and returns. Nothing is written: the bits of `inner`.
pub fn with_prefetch(
    inner: &[u8],
    inner_tasks: usize,
    ranges: &[(u64, usize, usize)],
) -> Result<GeneratedKernel, ExecutionError> {
    if ranges.iter().any(|&(_, b, t)| t == 0 || b == 0) || inner_tasks > i32::MAX as usize / 2 {
        return Err(ExecutionError("prefetch wrapper: empty range".into()));
    }
    let mut a = CodeAssembler::new(64).map_err(err)?;
    let mut inner_label = a.create_label();
    let build =
        |a: &mut CodeAssembler, inner_label: &mut CodeLabel| -> Result<(), iced_x86::IcedError> {
            let mut exit = a.create_label();
            a.cmp(rsi, inner_tasks as i32)?;
            a.jb(*inner_label)?;
            let mut first = inner_tasks;
            for &(base, bytes, tasks) in ranges {
                let mut next = a.create_label();
                let mut line = a.create_label();
                let chunk = bytes.div_ceil(tasks).next_multiple_of(64);
                a.cmp(rsi, (first + tasks) as i32)?;
                a.jae(next)?;
                a.mov(rax, rsi)?;
                a.sub(rax, first as i32)?;
                a.imul_3(rax, rax, chunk as i32)?;
                a.lea(rcx, qword_ptr(rax + chunk as i32))?;
                a.mov(rdx, bytes as u64)?;
                a.cmp(rcx, rdx)?;
                a.cmova(rcx, rdx)?;
                a.mov(r8, base)?;
                a.cmp(rax, rcx)?;
                a.jae(exit)?;
                a.set_label(&mut line)?;
                a.prefetcht1(byte_ptr(r8 + rax))?;
                a.add(rax, 64)?;
                a.cmp(rax, rcx)?;
                a.jb(line)?;
                a.jmp(exit)?;
                a.set_label(&mut next)?;
                a.nop()?;
                first += tasks;
            }
            a.set_label(&mut exit)?;
            a.ret()
        };
    build(&mut a, &mut inner_label).map_err(err)?;
    a.set_label(&mut inner_label).map_err(err)?;
    a.db(inner).map_err(err)?;
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}

/// Process a consecutive group of expert grids between two generated barriers.
/// Each task is one virtual worker; it takes the original contiguous range
/// inside each expert and skips empty experts.
pub(crate) fn expert_wave(
    gemm: &CompiledGemm,
    experts: usize,
    workers: usize,
) -> Result<GeneratedKernel, ExecutionError> {
    let selector = tile_selector(gemm)?;
    let mr = gemm.tile().mr as i32;
    let columns = gemm.n_tile_count() as i32;
    let mut a = CodeAssembler::new(64).map_err(err)?;
    let mut dispatch = a.create_label();
    let emit = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        let saved = [rbx, r12, r13, r14, r15];
        for reg in saved { a.push(reg)?; }
        a.mov(rbx, rdi)?;
        a.mov(r12, rsi)?;
        a.mov(r13, experts as u64)?;
        let mut expert = a.create_label();
        let mut next = a.create_label();
        let mut tile = a.create_label();
        a.set_label(&mut expert)?;
        a.mov(rdi, qword_ptr(rbx))?;
        a.mov(rax, qword_ptr(rdi + std::mem::offset_of!(Bf16Call, row_count) as i32))?;
        a.mov(rax, qword_ptr(rax))?;
        a.test(rax, rax)?;
        a.je(next)?;
        a.add(rax, mr - 1)?;
        a.xor(edx, edx)?;
        a.mov(rcx, mr as u64)?;
        a.div(rcx)?;
        a.imul_3(r15, rax, columns)?;
        a.lea(rax, qword_ptr(r15 + (workers as i32 - 1)))?;
        a.xor(edx, edx)?;
        a.mov(rcx, workers as u64)?;
        a.div(rcx)?;
        a.mov(r14, r12)?;
        a.imul_2(r14, rax)?;
        a.add(rax, r14)?;
        a.cmp(r15, rax)?;
        a.cmova(r15, rax)?;
        a.cmp(r14, r15)?;
        a.jae(next)?;
        a.set_label(&mut tile)?;
        a.mov(rdi, qword_ptr(rbx))?;
        a.mov(rsi, r14)?;
        a.call(dispatch)?;
        a.inc(r14)?;
        a.cmp(r14, r15)?;
        a.jb(tile)?;
        a.set_label(&mut next)?;
        a.add(rbx, 8)?;
        a.dec(r13)?;
        a.jne(expert)?;
        for reg in saved.into_iter().rev() { a.pop(reg)?; }
        a.ret()
    };
    emit(&mut a).map_err(err)?;
    a.set_label(&mut dispatch).map_err(err)?;
    a.db(&selector.bytes).map_err(err)?;
    unsafe { GeneratedKernel::new(a.assemble(0).map_err(err)?) }
}
