//! The indexed `Chained` decode head for **several query heads that share one K/V head** (Qwen4's
//! sparse attention, `Knobs::qsa_group`): the same operations on the same values as
//! [`emit_sdpa_indexed`] called once per head, in another order, so that every selected K/V row is
//! read from memory once for the group instead of once per head.
//!
//! - QK by groups of `g` positions ([`emit_qk_group_decode`]'s body), the group's rows once, then
//!   each head on them (its `q` reloaded from L1, `K` the memory operand as in the head: the rows
//!   stay in L1 between heads); the remainder `n % g` and the `-inf` padding per head by
//!   [`emit_qk`] (one chain), as the head does.
//! - The softmax of each head on its own scores ([`emit_softmax`]), unchanged.
//! - SV by chunks of 16 positions: per head, its accumulators reloaded from the frame (f32, exact),
//!   the chunk's rows accumulated in order as [`emit_sv`] does, the accumulators stored back; each
//!   lane keeps one chain in position order, hence the same sums. The bf16 epilogue per head at the
//!   end.
//!
//! ABI: `rdi` = `q` of the first head, `rsi` = the `n` u32 positions, `rdx` = the scores, `heads` ×
//! `s_stride` f32, `rcx` = output of the first head, `r8` = `n`, `r9` = the K/V head's first row of
//! K, `rax` = its first row of V; `xmm0` scale, `xmm1` sink. Head `h` reads `q + h · q_stride`
//! bytes and writes `out + h · out_stride` bytes.

use super::*;

/// Frame layout past the fixed zones: saved arguments, then the SV accumulators of every head.
const G_Q: i32 = FRAME_BYTES;
const G_POS: i32 = FRAME_BYTES + 8;
const G_SC: i32 = FRAME_BYTES + 16;
const G_OUT: i32 = FRAME_BYTES + 24;
const G_N: i32 = FRAME_BYTES + 32;
const G_K: i32 = FRAME_BYTES + 40;
const G_V: i32 = FRAME_BYTES + 48;
const G_SINK: i32 = FRAME_BYTES + 56;
const G_REMPOS: i32 = FRAME_BYTES + 64;
const G_REMOFF: i32 = FRAME_BYTES + 72;
const G_ACC: i32 = FRAME_BYTES + 128;

/// Positions per SV chunk.
const CHUNK: i32 = 16;

/// The grouped head (module documentation). Refused (`Err`) outside what it reproduces: the
/// `Chained` form, a QK group of 8 or 16, `head_dim` a multiple of 32 (no tail), every SV
/// accumulator in a register, the inline exp.
pub fn emit_sdpa_indexed_grouped(
    spec: &SdpaKernelSpec,
    heads: usize,
    q_stride: usize,
    out_stride: usize,
    s_stride: usize,
) -> Result<Vec<u8>> {
    spec.check()
        .map_err(|d| HerbertError::Backend(format!("backend_jit sdpa: {d}")))?;
    let g = spec.qk_group as usize;
    let nv = spec.shape.vecs();
    if spec.form != SdpaForm::Chained
        || !(g == 8 || g == 16)
        || !spec.shape.head_dim.is_multiple_of(32)
        || spec.sv_acc_in_regs() != nv
        || spec.exp != ExpStrategy::Inline
        || heads == 0
        || heads > 16
        || !s_stride.is_multiple_of(16)
        || [q_stride, out_stride, s_stride * 4 * heads]
            .iter()
            .any(|&b| b > i32::MAX as usize / 4)
    {
        return Err(HerbertError::Backend(format!(
            "backend_jit: no grouped indexed head for {heads} heads, group {g}, head_dim {}",
            spec.shape.head_dim
        )));
    }
    build(
        spec,
        heads,
        q_stride as i32,
        out_stride as i32,
        (s_stride * 4) as i32,
    )
    .map_err(|e| HerbertError::Backend(format!("backend_jit: grouped indexed head: {e}")))
}

fn build(
    spec: &SdpaKernelSpec,
    heads: usize,
    q_stride: i32,
    out_stride: i32,
    s_bytes: i32,
) -> std::result::Result<Vec<u8>, EmitErr> {
    let g = spec.qk_group as usize;
    let nv = spec.shape.vecs();
    let n32 = nv.div_ceil(2);
    let row_bytes = spec.shape.kv_row_bytes() as i32;
    let acc_bytes = (heads * nv * 64) as i32;
    let mut asm = CodeAssembler::new(64)?;
    let mut f = RegFile::new();
    prologue(&mut asm, FRAME_BYTES + 128 + acc_bytes)?;
    set_tail_masks(&mut asm, spec.shape)?;
    // The arguments, kept.
    asm.mov(qword_ptr(rsp + G_Q), rdi)?;
    asm.mov(qword_ptr(rsp + G_POS), rsi)?;
    asm.mov(qword_ptr(rsp + G_SC), rdx)?;
    asm.mov(qword_ptr(rsp + G_OUT), rcx)?;
    asm.mov(qword_ptr(rsp + G_N), r8)?;
    asm.mov(qword_ptr(rsp + G_K), r9)?;
    asm.mov(qword_ptr(rsp + G_V), rax)?;
    asm.vmovss(dword_ptr(rsp + G_SINK), XMM[1])?;
    // The scale where `stash_scale` puts it for a QK group.
    asm.vmovss(dword_ptr(rsp + QK_SCALE), XMM[0])?;

    // ── QK, groups of `g` positions ──────────────────────────────────
    {
        let regs = QkGroupRegs::alloc(&mut f, n32, g, 1)?;
        let mut no_group = asm.create_label();
        let mut loop_top = asm.create_label();
        asm.mov(r11, r8)?;
        asm.shr(r11, g.trailing_zeros())?;
        // r10 = the group's byte offset in each head's scores; rsi walks the positions.
        asm.xor(r10d, r10d)?;
        asm.test(r11, r11)?;
        asm.jz(no_group)?;
        set_qk_mask(&mut asm, g)?;
        asm.vbroadcastss(ZMM[regs.scale.idx()], dword_ptr(rsp + QK_SCALE))?;
        asm.set_label(&mut loop_top)?;
        for h in 0..heads {
            asm.mov(rdi, qword_ptr(rsp + G_Q))?;
            for (c, qr) in regs.q.iter().enumerate() {
                load_bf16_block(
                    &mut asm,
                    spec.shape,
                    c,
                    qr.idx(),
                    zmmword_ptr(rdi + (h as i32 * q_stride + (c * 64) as i32)),
                )?;
            }
            for a in &regs.acc {
                asm.vxorps(ZMM[a.idx()], ZMM[a.idx()], ZMM[a.idx()])?;
            }
            for (m, a) in regs.acc.iter().enumerate() {
                let j = qk_position(m, g) as i32;
                asm.mov(eax, dword_ptr(rsi + j * 4))?;
                asm.imul_3(rax, rax, row_bytes)?;
                asm.add(rax, r9)?;
                for c in 0..n32 {
                    dot_bf16_block(
                        &mut asm,
                        spec.shape,
                        c,
                        a.idx(),
                        regs.q[c].idx(),
                        zmmword_ptr(rax + (c * 64) as i32),
                    )?;
                }
            }
            let s = qk_reduce(&mut asm, &regs.acc, regs.tmp)?;
            asm.vmulps(ZMM[s], ZMM[s], ZMM[regs.scale.idx()])?;
            asm.mov(rax, qword_ptr(rsp + G_SC))?;
            asm.add(rax, r10)?;
            store_scores(&mut asm, g, s, zmmword_ptr(rax + h as i32 * s_bytes))?;
        }
        asm.add(rsi, 4 * g as i32)?;
        asm.add(r10, 4 * g as i32)?;
        asm.dec(r11)?;
        asm.jnz(loop_top)?;
        asm.set_label(&mut no_group)?;
        asm.mov(qword_ptr(rsp + G_REMPOS), rsi)?;
        asm.mov(qword_ptr(rsp + G_REMOFF), r10)?;
        regs.free(&mut f);
    }
    // The remainder `n % g` and the padding, per head, as the head does after its groups.
    {
        let qk = QkRegs::alloc(&mut f, spec, 1)?;
        for h in 0..heads {
            asm.vmovss(XMM[qk.scale.x()], dword_ptr(rsp + QK_SCALE))?;
            asm.mov(rdi, qword_ptr(rsp + G_Q))?;
            if h > 0 {
                asm.add(rdi, h as i32 * q_stride)?;
            }
            asm.mov(rsi, qword_ptr(rsp + G_REMPOS))?;
            asm.mov(rdx, qword_ptr(rsp + G_SC))?;
            asm.add(rdx, qword_ptr(rsp + G_REMOFF))?;
            if h > 0 {
                asm.add(rdx, h as i32 * s_bytes)?;
            }
            asm.mov(r10, qword_ptr(rsp + G_N))?;
            asm.mov(rcx, r10)?;
            asm.and(rcx, g as i32 - 1)?;
            asm.mov(r9, qword_ptr(rsp + G_K))?;
            emit_qk(&mut asm, spec, &qk, true)?;
        }
        qk.free(&mut f);
    }

    // ── Softmax of each head ─────────────────────────────────────────
    {
        let sink = f.low(SINK_ROLE)?;
        let consts = Some(ExpConsts::alloc(&mut f)?);
        let sm = SoftmaxRegs::alloc(&mut f, spec.exp)?;
        let e = Exp {
            strategy: spec.exp,
            consts,
        };
        if let Some(k) = consts {
            load_exp_constants(&mut asm, &k)?;
        }
        for h in 0..heads {
            asm.vmovss(XMM[sink.x()], dword_ptr(rsp + G_SINK))?;
            asm.mov(rdi, qword_ptr(rsp + G_SC))?;
            if h > 0 {
                asm.add(rdi, h as i32 * s_bytes)?;
            }
            asm.mov(r11, qword_ptr(rsp + G_N))?;
            asm.add(r11, 15i32)?;
            asm.shr(r11, 4u32)?;
            emit_softmax(&mut asm, spec.shape.sink, &sm, sink, &e)?;
        }
        sm.free(&mut f);
        f.free_low(sink);
        if let Some(k) = consts {
            for c in [k.neg87, k.log2e, k.c4, k.c3, k.c2, k.c1, k.c0, k.one] {
                f.free(c);
            }
        }
    }

    // ── SV by chunks of 16 positions ─────────────────────────────────
    {
        let sv = SvRegs::alloc(&mut f, spec)?;
        // The accumulators of every head, zero.
        let z = sv.tmp[0].idx();
        asm.vxorps(ZMM[z], ZMM[z], ZMM[z])?;
        for i in 0..(heads * nv) as i32 {
            asm.vmovups(zmmword_ptr(rsp + G_ACC + 64 * i), ZMM[z])?;
        }
        let mut chunk_top = asm.create_label();
        let mut done = asm.create_label();
        asm.mov(r9, qword_ptr(rsp + G_V))?;
        // r10 = the chunk's first position (bytes of u32 / f32: · 4), r8 = positions left.
        asm.xor(r10d, r10d)?;
        asm.mov(r8, qword_ptr(rsp + G_N))?;
        asm.test(r8, r8)?;
        asm.jz(done)?;
        asm.set_label(&mut chunk_top)?;
        // r11 = min(16, left).
        asm.mov(r11, CHUNK as u64)?;
        asm.cmp(r8, r11)?;
        asm.cmovb(r11, r8)?;
        for h in 0..heads {
            let mut row_top = asm.create_label();
            for c in 0..nv {
                asm.vmovups(
                    ZMM[sv.acc[c].idx()],
                    zmmword_ptr(rsp + G_ACC + ((h * nv + c) * 64) as i32),
                )?;
            }
            asm.mov(rdi, qword_ptr(rsp + G_SC))?;
            asm.add(rdi, r10)?;
            if h > 0 {
                asm.add(rdi, h as i32 * s_bytes)?;
            }
            asm.mov(rsi, qword_ptr(rsp + G_POS))?;
            asm.add(rsi, r10)?;
            asm.mov(rcx, r11)?;
            asm.set_label(&mut row_top)?;
            asm.vbroadcastss(ZMM[sv.score.idx()], dword_ptr(rdi))?;
            asm.mov(eax, dword_ptr(rsi))?;
            asm.imul_3(rax, rax, row_bytes)?;
            asm.add(rax, r9)?;
            for c in 0..nv {
                let t = sv.tmp[c % 4];
                load_bf16_f32_at(&mut asm, spec.shape, c, t.into(), rax, (c * 32) as i32)?;
                asm.vfmadd231ps(ZMM[sv.acc[c].idx()], ZMM[t.idx()], ZMM[sv.score.idx()])?;
            }
            asm.add(rdi, 4)?;
            asm.add(rsi, 4)?;
            asm.dec(rcx)?;
            asm.jnz(row_top)?;
            for c in 0..nv {
                asm.vmovups(
                    zmmword_ptr(rsp + G_ACC + ((h * nv + c) * 64) as i32),
                    ZMM[sv.acc[c].idx()],
                )?;
            }
        }
        asm.lea(r10, qword_ptr(r10 + r11 * 4))?;
        asm.sub(r8, r11)?;
        asm.jnz(chunk_top)?;
        asm.set_label(&mut done)?;
        // The bf16 epilogue of each head.
        asm.mov(rdx, qword_ptr(rsp + G_OUT))?;
        for h in 0..heads {
            for c in 0..nv {
                let t = sv.tmp[c % 4];
                asm.vmovups(
                    ZMM[sv.acc[c].idx()],
                    zmmword_ptr(rsp + G_ACC + ((h * nv + c) * 64) as i32),
                )?;
                asm.vcvtneps2bf16(YMM[t.y()], ZMM[sv.acc[c].idx()])?;
                store_bf16_at(
                    &mut asm,
                    spec.shape,
                    c,
                    ymmword_ptr(rdx + (h as i32 * out_stride + (c * 32) as i32)),
                    t,
                )?;
            }
        }
    }
    epilogue(&mut asm)?;
    Ok(asm.assemble(0)?)
}
