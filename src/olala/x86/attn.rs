//! The attention kernels of Olala on x86-64 (`v_raw`, `v_shift`, `softmax`, `v_out`, OLALA.md
//! §2.5): the counterparts of `a64::v_raw`, `a64::v_shift`, `a64::softmax`, `a64::v_out`, operation
//! for operation (a fused `fmadd` is a `vfmadd231ss`, the bf16 roundings at the same points).
//! Scalar VEX code, the conventions of `mod.rs`: `rbx` the call, `rbp` the token, `rdi` the exp/log
//! tables, floats that live across a subroutine in `xmm8`–`xmm15`.
use super::super::calls::*;
use super::{
    emit_rms_bf16, emit_rms_bf16_y, emit_rms_bf16_z, fconst, fld, fls, ldbf, rbf, scalar_enter,
    stbf, yconsts, yld, yrbf, yst, zconsts, zld, zrbf, zst, Res, Subs,
};
use iced_x86::code_asm::*;

/// `(call: *const VRawCall, token t)`: `k[g][d] = bf16(bf16(Σ_r Ak[g][r]·Bk[r][d])·(1/R))` (the sum
/// fused, in `r` order), same for v, into row t + 1 of the raw buffer (`[2][KV][HD]` bf16 per row).
pub fn v_raw(g: VGeom) -> Res<Vec<u8>> {
    let VGeom { kv, hd, rank, .. } = g;
    super::build(|a| {
        let f = scalar_enter(a, 0)?;
        a.mov(rax, fld(VRawCall::LDP))?;
        a.imul_2(rax, rbp)?;
        a.mov(r12, fld(VRawCall::PROJ))?;
        a.lea(r12, ptr(r12 + rax * 2))?; // projection row
        a.lea(rax, ptr(rbp + 1))?;
        a.imul_3(rax, rax, (2 * 2 * kv * hd) as i32)?;
        a.mov(r13, fld(VRawCall::RAW))?;
        a.add(r13, rax)?; // raw row t + 1
        fconst(a, xmm14, 1.0 / rank as f32)?;
        for (which, (fa, fb)) in [
            (VRawCall::OFF_AK, VRawCall::OFF_BK),
            (VRawCall::OFF_AV, VRawCall::OFF_BV),
        ]
        .into_iter()
        .enumerate()
        {
            a.mov(r8, fld(fa))?;
            a.lea(r8, ptr(r12 + r8 * 2))?; // A
            a.mov(r9, fld(fb))?;
            a.lea(r9, ptr(r12 + r9 * 2))?; // B
            a.lea(r10, ptr(r13 + (2 * which * kv * hd) as i32))?; // out cursor
            a.xor(r14d, r14d)?; // g
            let mut lg = a.create_label();
            a.set_label(&mut lg)?;
            a.imul_3(rcx, r14, rank as i32)?; // g·R
            a.xor(r15d, r15d)?; // d
            let mut ld = a.create_label();
            a.set_label(&mut ld)?;
            a.vxorps(xmm8, xmm8, xmm8)?;
            for rr in 0..rank {
                ldbf(a, xmm9, ptr(r8 + rcx * 2 + (2 * rr) as i32))?; // Ak[g·R + rr]
                ldbf(a, xmm10, ptr(r9 + r15 * 2 + (2 * rr * hd) as i32))?; // Bk[rr][d]
                a.vfmadd231ss(xmm8, xmm9, xmm10)?;
            }
            rbf(a, xmm8)?;
            a.vmulss(xmm8, xmm8, xmm14)?;
            stbf(a, xmm8, ptr(r10))?;
            a.add(r10, 2)?;
            a.inc(r15)?;
            a.cmp(r15, hd as i32)?;
            a.jb(ld)?;
            a.inc(r14)?;
            a.cmp(r14, kv as i32)?;
            a.jb(lg)?;
        }
        f.leave(a)?;
        a.ret()
    })
}

/// `(call: *const VShiftCall, token t)`: the token shift (`α = bf16(σ(shift))`, 0 at position 0; `k̃
/// = bf16(bf16(α·k_prev) + bf16(bf16(1 − α)·k))` on the raw rows t and t + 1), `k_norm` on k̃ into
/// the transposed key cache (`[KV][HD][cap]`, column = position) through the bf16 scratch row t of
/// `kscr`, ṽ into the value cache (`[KV][cap][HD]`), and `q_norm` on every query head times
/// `scaler[h]·ln(min(pos + 1, window))`, rounded to bf16, into the f32 query tile
/// (`[KV][rows][HD]`, row `t·G + h mod G`). Locals: `4·HD` bytes (k̃ in f32, then the normed query
/// head in bf16).
pub fn v_shift(g: VGeom) -> Res<Vec<u8>> {
    let VGeom { qh, kv, hd, .. } = g;
    let grp = qh / kv;
    let zv = vshift_z_on() && hd % 16 == 0;
    let nz = hd / 16;
    // yv: the same loops on AVX2, eight lanes, the rounding constants at [rsp + 6·hd] (`yconsts`).
    let yv = !zv && vshift_y_on() && hd % 8 == 0;
    let ny = hd / 8;
    let yc = (6 * hd) as i32;
    super::build(|a| {
        let mut subs = Subs::new(a);
        // zv, yv: [rsp] f32 row (k̃, ṽ, then each query head widened), [rsp + 4·hd] the normed query
        // head in bf16.
        let f = scalar_enter(
            a,
            if zv {
                6 * hd
            } else if yv {
                6 * hd + 64
            } else {
                4 * hd
            },
        )?;
        if zv {
            zconsts(a)?;
        }
        if yv {
            yconsts(a, yc)?;
        }
        a.mov(rdi, fld(VShiftCall::TABLES))?;
        a.vmovss(xmm15, fls(VShiftCall::EPS))?;
        a.mov(rax, fld(VShiftCall::LDP))?;
        a.imul_2(rax, rbp)?;
        a.mov(r12, fld(VShiftCall::PROJ))?;
        a.lea(r12, ptr(r12 + rax * 2))?; // projection row
        a.mov(r13, fld(VShiftCall::POS0))?;
        a.add(r13, rbp)?; // pos
        a.imul_3(rax, rbp, (2 * 2 * kv * hd) as i32)?;
        a.mov(r14, fld(VShiftCall::RAW))?;
        a.add(r14, rax)?; // raw row t (prev); row t + 1 at + 2·2·kv·hd
        for which in 0..2usize {
            a.xor(r15d, r15d)?; // g
            let mut lg = a.create_label();
            a.set_label(&mut lg)?;
            // α
            a.vxorps(xmm12, xmm12, xmm12)?;
            let mut alpha0 = a.create_label();
            a.test(r13, r13)?;
            a.je(alpha0)?;
            a.mov(
                rcx,
                fld(if which == 0 {
                    VShiftCall::OFF_SK
                } else {
                    VShiftCall::OFF_SV
                }),
            )?;
            a.add(rcx, r15)?;
            ldbf(a, xmm0, ptr(r12 + rcx * 2))?;
            subs.sigmoid(a)?;
            rbf(a, xmm0)?;
            a.vmovaps(xmm12, xmm0)?;
            a.set_label(&mut alpha0)?;
            fconst(a, xmm13, 1.0)?;
            a.vsubss(xmm13, xmm13, xmm12)?;
            rbf(a, xmm13)?;
            if zv {
                a.vbroadcastss(zmm24, xmm12)?;
                a.vbroadcastss(zmm25, xmm13)?;
            }
            if yv {
                a.vbroadcastss(ymm4, xmm12)?;
                a.vbroadcastss(ymm5, xmm13)?;
            }
            // prev r8, cur r9, f32 k̃ / ṽ at [rsp]
            a.imul_3(r8, r15, (2 * hd) as i32)?;
            a.add(r8, r14)?;
            if which != 0 {
                a.add(r8, (2 * which * kv * hd) as i32)?;
            }
            a.lea(r9, ptr(r8 + (2 * 2 * kv * hd) as i32))?;
            if zv {
                for i in 0..nz as i32 {
                    zld(a, zmm1, ymmword_ptr(r8 + 32 * i))?;
                    zld(a, zmm2, ymmword_ptr(r9 + 32 * i))?;
                    a.vmulps(zmm1, zmm1, zmm24)?;
                    zrbf(a, zmm1, zmm3)?;
                    a.vmulps(zmm2, zmm2, zmm25)?;
                    zrbf(a, zmm2, zmm3)?;
                    a.vaddps(zmm1, zmm1, zmm2)?;
                    zrbf(a, zmm1, zmm3)?;
                    a.vmovups(zmmword_ptr(rsp + 64 * i), zmm1)?;
                }
            }
            if yv {
                for i in 0..ny as i32 {
                    yld(a, ymm1, xmmword_ptr(r8 + 16 * i))?;
                    yld(a, ymm2, xmmword_ptr(r9 + 16 * i))?;
                    a.vmulps(ymm1, ymm1, ymm4)?;
                    yrbf(a, ymm1, ymm3, yc)?;
                    a.vmulps(ymm2, ymm2, ymm5)?;
                    yrbf(a, ymm2, ymm3, yc)?;
                    a.vaddps(ymm1, ymm1, ymm2)?;
                    yrbf(a, ymm1, ymm3, yc)?;
                    a.vmovups(ymmword_ptr(rsp + 32 * i), ymm1)?;
                }
            }
            a.mov(r10, rsp)?;
            a.mov(ecx, hd as u32)?;
            let mut ld = a.create_label();
            if !zv && !yv {
                a.set_label(&mut ld)?;
                ldbf(a, xmm8, ptr(r8))?;
                ldbf(a, xmm9, ptr(r9))?;
                a.vmulss(xmm8, xmm8, xmm12)?;
                rbf(a, xmm8)?;
                a.vmulss(xmm9, xmm9, xmm13)?;
                rbf(a, xmm9)?;
                a.vaddss(xmm8, xmm8, xmm9)?;
                rbf(a, xmm8)?;
                a.vmovss(dword_ptr(r10), xmm8)?;
                a.add(r8, 2)?;
                a.add(r9, 2)?;
                a.add(r10, 4)?;
                a.dec(rcx)?;
                a.jne(ld)?;
            }
            if which == 0 {
                // k_norm into the bf16 scratch: with `kt_store` its rows [t][g] (moved into the
                // transposed cache for all the tokens at once), else row t (reused
                // by every group) copied into the column here.
                a.mov(r8, rsp)?;
                a.mov(r9, fld(VShiftCall::KN_W))?;
                if kt_store_on() {
                    a.imul_3(rax, rbp, kv as i32)?;
                    a.add(rax, r15)?;
                    a.imul_3(rax, rax, (2 * hd) as i32)?;
                } else {
                    a.imul_3(rax, rbp, (2 * hd) as i32)?;
                }
                a.mov(r10, fld(VShiftCall::KSCR))?;
                a.add(r10, rax)?;
                a.mov(rdx, r10)?;
                if zv {
                    emit_rms_bf16_z(a, hd)?;
                } else if yv {
                    emit_rms_bf16_y(a, hd, yc)?;
                } else {
                    emit_rms_bf16(a, hd, true)?;
                }
            }
            if which == 0 && !kt_store_on() {
                // copy to the transposed key cache: kt[g][d][pos]
                a.imul_3(rax, r15, hd as i32)?;
                a.imul_2(rax, fld(VShiftCall::CAP))?;
                a.add(rax, r13)?;
                a.mov(r8, fld(VShiftCall::KT))?;
                a.lea(r8, ptr(r8 + rax * 2))?;
                a.mov(r9, fld(VShiftCall::CAP))?;
                a.add(r9, r9)?;
                a.mov(ecx, hd as u32)?;
                let mut lc = a.create_label();
                a.set_label(&mut lc)?;
                a.movzx(eax, word_ptr(rdx))?;
                a.mov(word_ptr(r8), ax)?;
                a.add(rdx, 2)?;
                a.add(r8, r9)?;
                a.dec(rcx)?;
                a.jne(lc)?;
            } else if which != 0 {
                // ṽ into v[g][pos][·]
                a.mov(rax, r15)?;
                a.imul_2(rax, fld(VShiftCall::CAP))?;
                a.add(rax, r13)?;
                a.imul_3(rax, rax, (2 * hd) as i32)?;
                a.mov(r8, fld(VShiftCall::V))?;
                a.add(r8, rax)?;
                if zv {
                    for i in 0..nz as i32 {
                        a.vmovups(zmm1, zmmword_ptr(rsp + 64 * i))?;
                        zst(a, zmm1, zmm2, ymmword_ptr(r8 + 32 * i))?;
                    }
                } else if yv {
                    for i in 0..ny as i32 {
                        a.vmovups(ymm1, ymmword_ptr(rsp + 32 * i))?;
                        yst(a, ymm1, ymm2, xmmword_ptr(r8 + 16 * i), yc)?;
                    }
                } else {
                    a.mov(r10, rsp)?;
                    a.mov(ecx, hd as u32)?;
                    let mut lc = a.create_label();
                    a.set_label(&mut lc)?;
                    a.vmovss(xmm8, dword_ptr(r10))?;
                    stbf(a, xmm8, ptr(r8))?;
                    a.add(r8, 2)?;
                    a.add(r10, 4)?;
                    a.dec(rcx)?;
                    a.jne(lc)?;
                }
            }
            a.inc(r15)?;
            a.cmp(r15, kv as i32)?;
            a.jb(lg)?;
        }
        // ln(min(pos + 1, window)) → xmm14
        a.lea(rax, ptr(r13 + 1))?;
        a.mov(rcx, fld(VShiftCall::WINDOW))?;
        a.cmp(rax, rcx)?;
        a.cmovae(rax, rcx)?;
        a.vxorps(xmm0, xmm0, xmm0)?;
        a.vcvtsi2ss(xmm0, xmm0, rax)?;
        subs.log(a)?;
        a.vmovaps(xmm14, xmm0)?;
        a.xor(r15d, r15d)?; // h
        let mut lh = a.create_label();
        a.set_label(&mut lh)?;
        a.mov(rax, fld(VShiftCall::OFF_Q))?;
        a.lea(r8, ptr(r12 + rax * 2))?;
        a.imul_3(rax, r15, (2 * hd) as i32)?;
        a.add(r8, rax)?;
        a.mov(r9, fld(VShiftCall::QN_W))?;
        if zv {
            for i in 0..nz as i32 {
                zld(a, zmm1, ymmword_ptr(r8 + 32 * i))?;
                a.vmovups(zmmword_ptr(rsp + 64 * i), zmm1)?;
            }
            a.mov(r8, rsp)?;
            a.lea(r10, ptr(rsp + (4 * hd) as i32))?;
            emit_rms_bf16_z(a, hd)?;
        } else if yv {
            for i in 0..ny as i32 {
                yld(a, ymm1, xmmword_ptr(r8 + 16 * i))?;
                a.vmovups(ymmword_ptr(rsp + 32 * i), ymm1)?;
            }
            a.mov(r8, rsp)?;
            a.lea(r10, ptr(rsp + (4 * hd) as i32))?;
            emit_rms_bf16_y(a, hd, yc)?;
        } else {
            a.mov(r10, rsp)?;
            emit_rms_bf16(a, hd, false)?;
        }
        // factor = scaler[h]·ln(·); q = bf16(factor·q) → qbuf[h / G][t·G + h % G][·]
        a.mov(rax, fld(VShiftCall::SCALER))?;
        a.vmovss(xmm12, dword_ptr(rax + r15 * 4))?;
        a.vmulss(xmm12, xmm12, xmm14)?;
        a.mov(rax, r15)?;
        a.xor(edx, edx)?;
        a.mov(ecx, grp as u32)?;
        a.div(rcx)?; // rax group, rdx within
        a.imul_2(rax, fld(VShiftCall::QROWS))?;
        a.imul_3(rcx, rbp, grp as i32)?;
        a.add(rax, rcx)?;
        a.add(rax, rdx)?;
        a.imul_3(rax, rax, (4 * hd) as i32)?;
        a.mov(r8, fld(VShiftCall::QBUF))?;
        a.add(r8, rax)?;
        if zv {
            a.vbroadcastss(zmm24, xmm12)?;
            for i in 0..nz as i32 {
                zld(a, zmm1, ymmword_ptr(rsp + (4 * hd) as i32 + 32 * i))?;
                a.vmulps(zmm1, zmm1, zmm24)?;
                zrbf(a, zmm1, zmm3)?;
                a.vmovups(zmmword_ptr(r8 + 64 * i), zmm1)?;
            }
        }
        if yv {
            a.vbroadcastss(ymm4, xmm12)?;
            for i in 0..ny as i32 {
                yld(a, ymm1, xmmword_ptr(rsp + (4 * hd) as i32 + 16 * i))?;
                a.vmulps(ymm1, ymm1, ymm4)?;
                yrbf(a, ymm1, ymm3, yc)?;
                a.vmovups(ymmword_ptr(r8 + 32 * i), ymm1)?;
            }
        }
        a.mov(r10, rsp)?;
        a.mov(ecx, hd as u32)?;
        let mut lq = a.create_label();
        if !zv && !yv {
            a.set_label(&mut lq)?;
            ldbf(a, xmm8, ptr(r10))?;
            a.vmulss(xmm8, xmm8, xmm12)?;
            rbf(a, xmm8)?;
            a.vmovss(dword_ptr(r8), xmm8)?;
            a.add(r10, 2)?;
            a.add(r8, 4)?;
            a.dec(rcx)?;
            a.jne(lq)?;
        }
        a.inc(r15)?;
        a.cmp(r15, qh as i32)?;
        a.jb(lh)?;
        if zv || yv {
            a.vzeroupper()?;
        }
        f.leave(a)?;
        a.ret()?;
        subs.bind(a)
    })
}

/// `v_shift` on AVX-512 (`avx512f`, `avx512bw`; default): the element loops sixteen lanes at a
/// time, the RMS sums one `vfmadd231ss` at a time in order (same bits); `OLALA_VSHIFT_Z=0` the
/// scalar loops.
pub fn vshift_z_on() -> bool {
    if let Some(m) = VSHIFT_OVERRIDE.with(std::cell::Cell::get) {
        return m == 1;
    }
    let f = crate::core::isa::feature;
    f("avx512f")
        && f("avx512bw")
        && !std::env::var_os("OLALA_VSHIFT_Z").is_some_and(|v| v == "0" || v == "y")
}

/// `v_shift` on AVX2 (no AVX-512, or `OLALA_VSHIFT_Z=y`): the same loops eight lanes at a time on
/// `ymm` (same bits); `OLALA_VSHIFT_Z=0` the scalar loops.
pub fn vshift_y_on() -> bool {
    if let Some(m) = VSHIFT_OVERRIDE.with(std::cell::Cell::get) {
        return m == 2;
    }
    crate::core::isa::feature("avx2")
        && !std::env::var_os("OLALA_VSHIFT_Z").is_some_and(|v| v == "0")
}

thread_local! {
    /// Tests: the loops of the `v_shift` emitted on this thread (0 scalar, 1 `zmm`, 2 `ymm`).
    pub(in crate::olala) static VSHIFT_OVERRIDE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// `kt_store` after `v_shift` (default), or `OLALA_KT_STORE=0`: `v_shift` writes the key cache
/// column itself.
pub fn kt_store_on() -> bool {
    !std::env::var_os("OLALA_KT_STORE").is_some_and(|v| v == "0")
}

/// `(call: *const KtStoreCall, task)`: the 16 dimensions `16·(task mod HD/16) ..` of the group
/// `task / (HD/16)`, every token: `kt[g][d][pos0 + i] = src[i][g][d]` (`a64::kt_store`).
pub fn kt_store(g: VGeom) -> Res<Vec<u8>> {
    let VGeom { kv, hd, .. } = g;
    assert!(hd % 16 == 0);
    super::build(|a| {
        let f = scalar_enter(a, 0)?;
        let mut done = a.create_label();
        a.mov(r13, fld(KtStoreCall::T))?;
        a.test(r13, r13)?;
        a.je(done)?;
        a.mov(r12, rbp)?;
        a.shl(r12, 4)?; // g·HD + 16·blk
        a.mov(rax, r12)?;
        a.imul_2(rax, fld(KtStoreCall::CAP))?;
        a.add(rax, fld(KtStoreCall::POS0))?;
        a.mov(r14, fld(KtStoreCall::KT))?;
        a.lea(r14, ptr(r14 + rax * 2))?; // kt row of the first dimension, column pos0
        a.mov(r15, fld(KtStoreCall::SRC))?;
        a.lea(r15, ptr(r15 + r12 * 2))?; // src[0][g][16·blk]
        a.mov(rbx, fld(KtStoreCall::CAP))?;
        a.add(rbx, rbx)?; // bytes between kt rows
        a.mov(ecx, 16)?;
        let mut ld = a.create_label();
        a.set_label(&mut ld)?;
        a.mov(r8, r15)?;
        a.mov(r9, r14)?;
        a.mov(r10, r13)?;
        let mut li = a.create_label();
        a.set_label(&mut li)?;
        a.movzx(eax, word_ptr(r8))?;
        a.add(r8, (2 * kv * hd) as i32)?;
        a.mov(word_ptr(r9), ax)?;
        a.add(r9, 2)?;
        a.dec(r10)?;
        a.jne(li)?;
        a.add(r15, 2)?;
        a.add(r14, rbx)?;
        a.dec(ecx)?;
        a.jne(ld)?;
        a.set_label(&mut done)?;
        f.leave(a)?;
        a.ret()
    })
}

/// The attention softmax: [`softmax_v`] (eight lanes, the same bits) when the `mvec` lanes are
/// there and `OLALA_SMX` is not 0, else [`softmax_s`] (scalar, the witness).
pub fn softmax(grp: usize) -> Res<Vec<u8>> {
    if super::mvec::level() > 0 && smx_on() {
        softmax_v(grp)
    } else {
        softmax_s(grp)
    }
}

/// `OLALA_SMX` (default 1): 0 = the scalar softmax.
pub fn smx_on() -> bool {
    std::env::var_os("OLALA_SMX").is_none_or(|v| v != "0")
}

/// [`softmax_s`] eight keys at a time (`zmm` or `ymm` lanes as `mvec`): tanh, exp and the division
/// are `mvec`'s lane-by-lane copies of the scalar subroutines, the max is exact in any order, and Σ
/// is still added one key at a time in key order (the lanes taken out in order), so every value has
/// the scalar kernel's bits. The keys past the last group of eight run the scalar loops.
pub fn softmax_v(grp: usize) -> Res<Vec<u8>> {
    use super::mvec;
    super::build(|a| {
        let mut subs = Subs::new(a);
        let mut slow = a.create_label();
        let pool = mvec::Pool::new(0);
        let pb = mvec::POOL_BYTES as i32;
        let (o_scale, o_icap, o_cap, o_red) = (pb, pb + 32, pb + 64, pb + 96);
        let f = scalar_enter(a, mvec::POOL_BYTES + 128)?;
        pool.fill(a)?;
        a.mov(rdi, fld(SoftmaxCall::TABLES))?;
        mvec::load_table(a, &pool)?;
        a.vmovss(xmm12, fls(SoftmaxCall::SCALE))?;
        a.vmovss(xmm13, fls(SoftmaxCall::CAP))?;
        fconst(a, xmm14, 1.0)?;
        a.vdivss(xmm14, xmm14, xmm13)?; // 1/cap
        for (x, o) in [(xmm12, o_scale), (xmm14, o_icap), (xmm13, o_cap)] {
            a.vbroadcastss(ymm0, x)?;
            a.vmovups(ymmword_ptr(rsp + o), ymm0)?;
        }
        a.mov(r12, fld(SoftmaxCall::ROWS))?;
        a.mov(r13, fld(SoftmaxCall::COLS))?;
        a.xor(r14d, r14d)?; // row i
        let mut lr = a.create_label();
        let mut done = a.create_label();
        a.test(r12, r12)?;
        a.je(done)?;
        a.set_label(&mut lr)?;
        a.mov(rax, fld(SoftmaxCall::LDG))?;
        a.imul_2(rax, r14)?;
        a.mov(r15, fld(SoftmaxCall::G))?;
        a.lea(r15, ptr(r15 + rax * 4))?; // row
        a.mov(rax, r14)?;
        a.xor(edx, edx)?;
        a.mov(ecx, grp as u32)?;
        a.div(rcx)?;
        a.add(rax, fld(SoftmaxCall::POS_FIRST))?;
        a.inc(rax)?; // valid count
        a.cmp(rax, r13)?;
        a.cmovae(rax, r13)?;
        a.mov(r8, rax)?;
        a.mov(r10, rax)?;
        a.and(r10, -8i32)?; // keys in groups of eight
                            // Pass 1, groups: s = cap·tanh(x·scale·(1/cap)) stored, lane max in ymm10.
        fconst(a, xmm8, f32::NEG_INFINITY)?;
        a.vbroadcastss(ymm10, xmm8)?;
        a.xor(r9d, r9d)?;
        let mut l1t = a.create_label();
        let mut l1v = a.create_label();
        a.cmp(r9, r10)?;
        a.jae(l1t)?;
        a.set_label(&mut l1v)?;
        a.vmovups(ymm11, ymmword_ptr(r15 + r9 * 4))?;
        a.vmulps(ymm11, ymm11, ymmword_ptr(rsp + o_scale))?;
        a.vmulps(ymm11, ymm11, ymmword_ptr(rsp + o_icap))?;
        mvec::vtanh8(a, &pool, slow, ymm11, ymm15, ymm7, ymm8)?;
        a.vmulps(ymm15, ymm15, ymmword_ptr(rsp + o_cap))?;
        a.vmovups(ymmword_ptr(r15 + r9 * 4), ymm15)?;
        a.vmaxps(ymm10, ymm10, ymm15)?;
        a.add(r9, 8)?;
        a.cmp(r9, r10)?;
        a.jb(l1v)?;
        a.set_label(&mut l1t)?;
        a.vmovups(ymmword_ptr(rsp + o_red), ymm10)?;
        fconst(a, xmm8, f32::NEG_INFINITY)?;
        for i in 0..8 {
            a.vmaxss(xmm8, xmm8, dword_ptr(rsp + (o_red + 4 * i)))?;
        }
        // Pass 1, the last keys one by one (the scalar loop).
        let mut l1e = a.create_label();
        let mut l1 = a.create_label();
        a.cmp(r9, r8)?;
        a.jae(l1e)?;
        a.set_label(&mut l1)?;
        a.vmovss(xmm0, dword_ptr(r15 + r9 * 4))?;
        a.vmulss(xmm0, xmm0, xmm12)?;
        a.vmulss(xmm0, xmm0, xmm14)?;
        subs.tanh(a)?;
        a.vmulss(xmm0, xmm0, xmm13)?;
        a.vmovss(dword_ptr(r15 + r9 * 4), xmm0)?;
        a.vmaxss(xmm8, xmm8, xmm0)?;
        a.inc(r9)?;
        a.cmp(r9, r8)?;
        a.jb(l1)?;
        a.set_label(&mut l1e)?;
        // Pass 2: e = exp(s − max) stored, Σ one key at a time in key order.
        a.vxorps(xmm9, xmm9, xmm9)?;
        a.vbroadcastss(ymm10, xmm8)?;
        a.xor(r9d, r9d)?;
        let mut l2t = a.create_label();
        let mut l2v = a.create_label();
        a.cmp(r9, r10)?;
        a.jae(l2t)?;
        a.set_label(&mut l2v)?;
        a.vmovups(ymm11, ymmword_ptr(r15 + r9 * 4))?;
        a.vsubps(ymm11, ymm11, ymm10)?;
        mvec::vexp8(a, &pool, slow, ymm11, ymm15)?;
        a.vmovups(ymmword_ptr(r15 + r9 * 4), ymm15)?;
        a.vextractf128(xmm1, ymm15, 1)?;
        a.vaddss(xmm9, xmm9, xmm15)?;
        for i in 1..4u32 {
            a.vpermilps(xmm0, xmm15, i)?;
            a.vaddss(xmm9, xmm9, xmm0)?;
        }
        a.vaddss(xmm9, xmm9, xmm1)?;
        for i in 1..4u32 {
            a.vpermilps(xmm0, xmm1, i)?;
            a.vaddss(xmm9, xmm9, xmm0)?;
        }
        a.add(r9, 8)?;
        a.cmp(r9, r10)?;
        a.jb(l2v)?;
        a.set_label(&mut l2t)?;
        let mut l2e = a.create_label();
        let mut l2 = a.create_label();
        a.cmp(r9, r8)?;
        a.jae(l2e)?;
        a.set_label(&mut l2)?;
        a.vmovss(xmm0, dword_ptr(r15 + r9 * 4))?;
        a.vsubss(xmm0, xmm0, xmm8)?;
        subs.exp(a)?;
        a.vmovss(dword_ptr(r15 + r9 * 4), xmm0)?;
        a.vaddss(xmm9, xmm9, xmm0)?;
        a.inc(r9)?;
        a.cmp(r9, r8)?;
        a.jb(l2)?;
        a.set_label(&mut l2e)?;
        // Pass 3: p = e / Σ.
        a.vbroadcastss(ymm10, xmm9)?;
        a.xor(r9d, r9d)?;
        let mut l3t = a.create_label();
        let mut l3v = a.create_label();
        a.cmp(r9, r10)?;
        a.jae(l3t)?;
        a.set_label(&mut l3v)?;
        a.vmovups(ymm11, ymmword_ptr(r15 + r9 * 4))?;
        a.vdivps(ymm11, ymm11, ymm10)?;
        a.vmovups(ymmword_ptr(r15 + r9 * 4), ymm11)?;
        a.add(r9, 8)?;
        a.cmp(r9, r10)?;
        a.jb(l3v)?;
        a.set_label(&mut l3t)?;
        let mut l3e = a.create_label();
        let mut l3 = a.create_label();
        a.cmp(r9, r8)?;
        a.jae(l3e)?;
        a.set_label(&mut l3)?;
        a.vmovss(xmm0, dword_ptr(r15 + r9 * 4))?;
        a.vdivss(xmm0, xmm0, xmm9)?;
        a.vmovss(dword_ptr(r15 + r9 * 4), xmm0)?;
        a.inc(r9)?;
        a.cmp(r9, r8)?;
        a.jb(l3)?;
        a.set_label(&mut l3e)?;
        // Zeros after the valid keys: eight at a time, then one by one.
        a.vxorps(ymm11, ymm11, ymm11)?;
        let mut lz = a.create_label();
        let mut lz1 = a.create_label();
        let mut l4 = a.create_label();
        let mut zdone = a.create_label();
        a.lea(rax, ptr(r9 + 8))?;
        a.cmp(rax, r13)?;
        a.ja(lz1)?;
        a.set_label(&mut lz)?;
        a.vmovups(ymmword_ptr(r15 + r9 * 4), ymm11)?;
        a.add(r9, 8)?;
        a.lea(rax, ptr(r9 + 8))?;
        a.cmp(rax, r13)?;
        a.jbe(lz)?;
        a.set_label(&mut lz1)?;
        a.cmp(r9, r13)?;
        a.jae(zdone)?;
        a.set_label(&mut l4)?;
        a.mov(dword_ptr(r15 + r9 * 4), 0)?;
        a.inc(r9)?;
        a.cmp(r9, r13)?;
        a.jb(l4)?;
        a.set_label(&mut zdone)?;
        a.inc(r14)?;
        a.cmp(r14, r12)?;
        a.jb(lr)?;
        a.set_label(&mut done)?;
        a.vzeroupper()?;
        f.leave(a)?;
        a.ret()?;
        mvec::bind_slow(a, &mut subs, &mut slow, &pool)?;
        subs.bind(a)
    })
}

/// `(call: *const SoftmaxCall, _)`: each row `i` of the score tile (`rows × cols`, stride `ldg`),
/// token `i / G`, keys `0 ..= pos_first + i / G`: `s = cap·tanh(x·scale·(1/cap))`, `p = exp(s −
/// max)/Σ`, zeros after.
pub fn softmax_s(grp: usize) -> Res<Vec<u8>> {
    super::build(|a| {
        let mut subs = Subs::new(a);
        let f = scalar_enter(a, 0)?;
        a.mov(rdi, fld(SoftmaxCall::TABLES))?;
        a.vmovss(xmm12, fls(SoftmaxCall::SCALE))?;
        a.vmovss(xmm13, fls(SoftmaxCall::CAP))?;
        fconst(a, xmm14, 1.0)?;
        a.vdivss(xmm14, xmm14, xmm13)?; // 1/cap
        a.mov(r12, fld(SoftmaxCall::ROWS))?;
        a.mov(r13, fld(SoftmaxCall::COLS))?;
        a.xor(r14d, r14d)?; // row i
        let mut lr = a.create_label();
        let mut done = a.create_label();
        a.test(r12, r12)?;
        a.je(done)?;
        a.set_label(&mut lr)?;
        a.mov(rax, fld(SoftmaxCall::LDG))?;
        a.imul_2(rax, r14)?;
        a.mov(r15, fld(SoftmaxCall::G))?;
        a.lea(r15, ptr(r15 + rax * 4))?; // row
        a.mov(rax, r14)?;
        a.xor(edx, edx)?;
        a.mov(ecx, grp as u32)?;
        a.div(rcx)?;
        a.add(rax, fld(SoftmaxCall::POS_FIRST))?;
        a.inc(rax)?; // valid count
        a.cmp(rax, r13)?;
        a.cmovae(rax, r13)?;
        a.mov(r8, rax)?;
        // softcap and max
        fconst(a, xmm8, f32::NEG_INFINITY)?;
        a.xor(r9d, r9d)?;
        let mut l1 = a.create_label();
        a.set_label(&mut l1)?;
        a.vmovss(xmm0, dword_ptr(r15 + r9 * 4))?;
        a.vmulss(xmm0, xmm0, xmm12)?;
        a.vmulss(xmm0, xmm0, xmm14)?;
        subs.tanh(a)?;
        a.vmulss(xmm0, xmm0, xmm13)?;
        a.vmovss(dword_ptr(r15 + r9 * 4), xmm0)?;
        a.vmaxss(xmm8, xmm8, xmm0)?;
        a.inc(r9)?;
        a.cmp(r9, r8)?;
        a.jb(l1)?;
        a.vxorps(xmm9, xmm9, xmm9)?;
        a.xor(r9d, r9d)?;
        let mut l2 = a.create_label();
        a.set_label(&mut l2)?;
        a.vmovss(xmm0, dword_ptr(r15 + r9 * 4))?;
        a.vsubss(xmm0, xmm0, xmm8)?;
        subs.exp(a)?;
        a.vmovss(dword_ptr(r15 + r9 * 4), xmm0)?;
        a.vaddss(xmm9, xmm9, xmm0)?;
        a.inc(r9)?;
        a.cmp(r9, r8)?;
        a.jb(l2)?;
        a.xor(r9d, r9d)?;
        let mut l3 = a.create_label();
        a.set_label(&mut l3)?;
        a.vmovss(xmm0, dword_ptr(r15 + r9 * 4))?;
        a.vdivss(xmm0, xmm0, xmm9)?;
        a.vmovss(dword_ptr(r15 + r9 * 4), xmm0)?;
        a.inc(r9)?;
        a.cmp(r9, r8)?;
        a.jb(l3)?;
        let mut zdone = a.create_label();
        let mut l4 = a.create_label();
        a.cmp(r9, r13)?;
        a.jae(zdone)?;
        a.set_label(&mut l4)?;
        a.mov(dword_ptr(r15 + r9 * 4), 0)?;
        a.inc(r9)?;
        a.cmp(r9, r13)?;
        a.jb(l4)?;
        a.set_label(&mut zdone)?;
        a.inc(r14)?;
        a.cmp(r14, r12)?;
        a.jb(lr)?;
        a.set_label(&mut done)?;
        f.leave(a)?;
        a.ret()?;
        subs.bind(a)
    })
}

/// `(call: *const VOutCall, token t)`: `out = bf16(bf16(o_sig) − bf16(λ·bf16(o_noise)))`, `λ =
/// bf16(σ(λ_raw))`, times `bf16(silu(bf16(gate + bias)))`, rounded, for the signal heads in order
/// (`g·SNR + s`).
pub fn v_out(g: VGeom) -> Res<Vec<u8>> {
    let VGeom { qh, kv, hd, .. } = g;
    let grp = qh / kv;
    let snr = grp - 1;
    super::build(|a| {
        let mut subs = Subs::new(a);
        let f = scalar_enter(a, 0)?;
        a.mov(rdi, fld(VOutCall::TABLES))?;
        a.vmovss(xmm15, fls(VOutCall::GATE_BIAS))?;
        a.mov(rax, fld(VOutCall::LDP))?;
        a.imul_2(rax, rbp)?;
        a.mov(r12, fld(VOutCall::PROJ))?;
        a.lea(r12, ptr(r12 + rax * 2))?; // projection row
        a.mov(rax, fld(VOutCall::LDY))?;
        a.imul_2(rax, rbp)?;
        a.mov(r13, fld(VOutCall::Y))?;
        a.lea(r13, ptr(r13 + rax * 2))?; // output cursor
        a.mov(r14, fld(VOutCall::OFF_GATE))?;
        a.lea(r14, ptr(r12 + r14 * 2))?; // gate cursor
        a.xor(r15d, r15d)?; // g
        let mut lg = a.create_label();
        a.set_label(&mut lg)?;
        a.mov(rcx, fld(VOutCall::OFF_LAM))?;
        a.add(rcx, r15)?;
        ldbf(a, xmm0, ptr(r12 + rcx * 2))?;
        subs.sigmoid(a)?;
        rbf(a, xmm0)?;
        a.vmovaps(xmm12, xmm0)?;
        // O rows of the group: o + (g·rows + t·G + s)·HD
        a.mov(rax, fld(VOutCall::OROWS))?;
        a.imul_2(rax, r15)?;
        a.imul_3(rcx, rbp, grp as i32)?;
        a.add(rax, rcx)?;
        a.imul_3(rax, rax, (4 * hd) as i32)?;
        a.mov(r8, fld(VOutCall::O))?;
        a.add(r8, rax)?; // signal rows
        a.lea(r9, ptr(r8 + (4 * snr * hd) as i32))?; // noise row
        for sgn in 0..snr {
            a.xor(r10d, r10d)?; // d
            let mut ld = a.create_label();
            a.set_label(&mut ld)?;
            a.vmovss(xmm8, dword_ptr(r8 + r10 * 4 + (4 * sgn * hd) as i32))?;
            rbf(a, xmm8)?;
            a.vmovss(xmm9, dword_ptr(r9 + r10 * 4))?;
            rbf(a, xmm9)?;
            a.vmulss(xmm9, xmm9, xmm12)?;
            rbf(a, xmm9)?;
            a.vsubss(xmm8, xmm8, xmm9)?;
            rbf(a, xmm8)?;
            ldbf(a, xmm0, ptr(r14))?;
            a.add(r14, 2)?;
            a.vaddss(xmm0, xmm0, xmm15)?;
            rbf(a, xmm0)?;
            subs.silu(a)?;
            rbf(a, xmm0)?;
            a.vmulss(xmm8, xmm8, xmm0)?;
            stbf(a, xmm8, ptr(r13))?;
            a.add(r13, 2)?;
            a.inc(r10)?;
            a.cmp(r10, hd as i32)?;
            a.jb(ld)?;
        }
        a.inc(r15)?;
        a.cmp(r15, kv as i32)?;
        a.jb(lg)?;
        f.leave(a)?;
        a.ret()?;
        subs.bind(a)
    })
}

#[cfg(test)]
mod tests {
    //! The four kernels against scalar references written from the a64 kernels (OLALA.md §2.5): the
    //! same f32 operations and bf16 rounding points; exp and log in f64 rounded to f32 (the
    //! engine's are f64 inside).
    use super::super::super::calls::*;
    use super::super::super::*;

    fn rng(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
    fn bf(x: f32) -> u16 {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }
    fn fb(b: u16) -> f32 {
        f32::from_bits(u32::from(b) << 16)
    }
    fn r16(x: f32) -> f32 {
        fb(bf(x))
    }
    fn kern(bytes: std::result::Result<Vec<u8>, String>) -> Kern {
        Kern::new(bytes.map_err(HerbertError::Config)).unwrap()
    }
    fn exp32(x: f32) -> f32 {
        f64::from(x).exp() as f32
    }
    fn sigmoid(x: f32) -> f32 {
        1.0 / (exp32(-x) + 1.0)
    }
    fn silu(x: f32) -> f32 {
        x / (exp32(-x) + 1.0)
    }
    fn tanh(x: f32) -> f32 {
        let e = exp32(-(x.abs() + x.abs()));
        let t = (1.0 - e) / (1.0 + e);
        if x >= 0.0 {
            t
        } else {
            -t
        }
    }
    /// Zero-centred RMSNorm to bf16 (`emit_rms_bf16`).
    fn rms(x: &[f32], w: &[u16], eps: f32) -> Vec<u16> {
        let mut ss = 0f32;
        for &v in x {
            ss = v.mul_add(v, ss);
        }
        let r = 1.0 / (ss / x.len() as f32 + eps).sqrt();
        x.iter()
            .zip(w)
            .map(|(&v, &w)| bf(r16(v * r) * r16(fb(w) + 1.0)))
            .collect()
    }
    fn rand_bf(n: usize, k: f32, seed: &mut u64) -> Vec<u16> {
        (0..n).map(|_| bf(rng(seed) * k)).collect()
    }
    const GEOMS: [VGeom; 2] = [
        VGeom {
            qh: 8,
            kv: 2,
            hd: 16,
            rank: 4,
        },
        VGeom {
            qh: 48,
            kv: 12,
            hd: 128,
            rank: 4,
        },
    ];

    #[test]
    fn v_raw_matches_reference() {
        let mut seed = 11u64;
        for g in GEOMS {
            let k = kern(super::v_raw(g));
            let (kv, hd, rk) = (g.kv, g.hd, g.rank);
            let (off_ak, off_av, off_bk) = (0, kv * rk, 2 * kv * rk);
            let off_bv = off_bk + rk * hd;
            let ldp = off_bv + rk * hd + 5;
            let t = 3;
            let proj = rand_bf(t * ldp, 2.0, &mut seed);
            let row = 2 * kv * hd;
            let init = rand_bf((t + 1) * row, 1.0, &mut seed);
            let mut raw = init.clone();
            let call = VRawCall {
                proj: proj.as_ptr(),
                ldp,
                off_ak,
                off_av,
                off_bk,
                off_bv,
                raw: raw.as_mut_ptr(),
            };
            for i in 0..t {
                unsafe { k.call(&call, i) };
            }
            assert_eq!(raw[..row], init[..row], "v_raw: row 0 changed");
            for i in 0..t {
                let p = &proj[i * ldp..];
                for (which, (oa, ob)) in
                    [(off_ak, off_bk), (off_av, off_bv)].into_iter().enumerate()
                {
                    for gg in 0..kv {
                        for d in 0..hd {
                            let mut s = 0f32;
                            for r in 0..rk {
                                s = fb(p[oa + gg * rk + r]).mul_add(fb(p[ob + r * hd + d]), s);
                            }
                            let want = bf(r16(s) * (1.0 / rk as f32));
                            let got = raw[(i + 1) * row + which * kv * hd + gg * hd + d];
                            assert_eq!(got, want, "v_raw {g:?} t {i} which {which} g {gg} d {d}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn v_shift_matches_reference() {
        let mut seed = 12u64;
        // The scalar loops, the `zmm` loops (with AVX-512) and the `ymm` loops: each against the
        // reference, bit for bit.
        let z = crate::core::isa::feature("avx512f") && crate::core::isa::feature("avx512bw");
        let modes: Vec<u8> = if z { vec![0, 1, 2] } else { vec![0, 2] };
        for (g, mode) in GEOMS
            .iter()
            .flat_map(|&g| modes.iter().map(move |&m| (g, m)))
        {
            super::VSHIFT_OVERRIDE.with(|c| c.set(Some(mode)));
            let k = kern(super::v_shift(g));
            super::VSHIFT_OVERRIDE.with(|c| c.set(None));
            let (qh, kv, hd) = (g.qh, g.kv, g.hd);
            let grp = qh / kv;
            let t = 4;
            for (pos0, window) in [(0usize, 1024usize), (0, 2), (5, 3), (5, 1024)] {
                let (off_q, off_sk, off_sv) = (0, qh * hd, qh * hd + kv);
                let ldp = qh * hd + 2 * kv + 3;
                let proj = rand_bf(t * ldp, 3.0, &mut seed);
                let row = 2 * kv * hd;
                let raw = rand_bf((t + 1) * row, 1.5, &mut seed);
                let qn_w = rand_bf(hd, 0.5, &mut seed);
                let kn_w = rand_bf(hd, 0.5, &mut seed);
                let scaler: Vec<f32> = (0..qh).map(|_| 1.0 + rng(&mut seed) * 0.5).collect();
                let cap = pos0 + t + 3;
                let qrows = (t + 1) * grp;
                let (mut kt, mut v) = (
                    vec![0xdeadu16; kv * hd * cap],
                    vec![0xdeadu16; kv * cap * hd],
                );
                let mut qbuf = vec![-7f32; kv * qrows * hd];
                let mut kscr = vec![0u16; t * kv * hd];
                let eps = 1e-6f32;
                let call = VShiftCall {
                    proj: proj.as_ptr(),
                    ldp,
                    off_q,
                    off_sk,
                    off_sv,
                    raw: raw.as_ptr(),
                    qn_w: qn_w.as_ptr(),
                    kn_w: kn_w.as_ptr(),
                    scaler: scaler.as_ptr(),
                    kt: kt.as_mut_ptr(),
                    v: v.as_mut_ptr(),
                    cap,
                    pos0,
                    qbuf: qbuf.as_mut_ptr(),
                    qrows,
                    window,
                    kscr: kscr.as_mut_ptr(),
                    eps,
                    tables: tables(),
                };
                for i in 0..t {
                    unsafe { k.call(&call, i) };
                }
                if super::kt_store_on() {
                    // `v_shift` left the normed keys in `kscr[t][g]`: move them into the transposed
                    // cache.
                    let ks = kern(super::kt_store(g));
                    let kc = KtStoreCall {
                        src: kscr.as_ptr(),
                        kt: kt.as_mut_ptr(),
                        cap,
                        pos0,
                        t,
                    };
                    for task in 0..kv * hd / 16 {
                        unsafe { ks.call(&kc, task) };
                    }
                }
                let (mut wkt, mut wv) = (
                    vec![0xdeadu16; kv * hd * cap],
                    vec![0xdeadu16; kv * cap * hd],
                );
                let mut wq = vec![-7f32; kv * qrows * hd];
                for i in 0..t {
                    let pos = pos0 + i;
                    let p = &proj[i * ldp..];
                    for which in 0..2 {
                        for gg in 0..kv {
                            let alpha = if pos == 0 {
                                0.0
                            } else {
                                r16(sigmoid(fb(p[[off_sk, off_sv][which] + gg])))
                            };
                            let beta = r16(1.0 - alpha);
                            let x: Vec<f32> = (0..hd)
                                .map(|d| {
                                    let o = which * kv * hd + gg * hd + d;
                                    r16(r16(fb(raw[i * row + o]) * alpha)
                                        + r16(fb(raw[(i + 1) * row + o]) * beta))
                                })
                                .collect();
                            if which == 0 {
                                for (d, b) in rms(&x, &kn_w, eps).into_iter().enumerate() {
                                    wkt[(gg * hd + d) * cap + pos] = b;
                                }
                            } else {
                                for d in 0..hd {
                                    wv[(gg * cap + pos) * hd + d] = bf(x[d]);
                                }
                            }
                        }
                    }
                    let lw = ((pos + 1).min(window) as f64).ln() as f32;
                    for h in 0..qh {
                        let q: Vec<f32> = (0..hd).map(|d| fb(p[off_q + h * hd + d])).collect();
                        let fac = scaler[h] * lw;
                        for (d, b) in rms(&q, &qn_w, eps).into_iter().enumerate() {
                            wq[((h / grp) * qrows + i * grp + h % grp) * hd + d] = r16(fb(b) * fac);
                        }
                    }
                }
                assert_eq!(
                    kt, wkt,
                    "v_shift {g:?} mode {mode} pos0 {pos0} window {window}: key cache"
                );
                assert_eq!(
                    v, wv,
                    "v_shift {g:?} mode {mode} pos0 {pos0} window {window}: value cache"
                );
                for (j, (&a, &b)) in qbuf.iter().zip(&wq).enumerate() {
                    assert!(a.to_bits() == b.to_bits(), "v_shift {g:?} mode {mode} pos0 {pos0} window {window}: qbuf[{j}] {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn softmax_matches_reference() {
        let mut seed = 13u64;
        for g in GEOMS {
            let grp = g.qh / g.kv;
            let k = kern(super::softmax(grp));
            for (pos_first, tq, cap) in [
                (0usize, 1usize, 50f32),
                (0, 5, 5.0),
                (7, 3, 5.0),
                (20, 16, 30.0),
            ] {
                let rows = tq * grp;
                let cols = (pos_first + tq).next_multiple_of(16);
                let ldg = cols + 3;
                let scale = 0.3f32;
                let init: Vec<f32> = (0..rows * ldg).map(|_| rng(&mut seed) * 40.0).collect();
                let mut sc = init.clone();
                let call = SoftmaxCall {
                    g: sc.as_mut_ptr(),
                    rows,
                    cols,
                    ldg,
                    pos_first,
                    scale,
                    cap,
                    tables: tables(),
                };
                unsafe { k.call(&call, 0) };
                for i in 0..rows {
                    let valid = (pos_first + i / grp + 1).min(cols);
                    let s: Vec<f32> = (0..valid)
                        .map(|j| tanh(init[i * ldg + j] * scale * (1.0 / cap)) * cap)
                        .collect();
                    let m = s.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
                    let e: Vec<f32> = s.iter().map(|&x| exp32(x - m)).collect();
                    let sum = e.iter().fold(0f32, |a, &x| a + x);
                    for j in 0..ldg {
                        let got = sc[i * ldg + j];
                        if j < valid {
                            let want = e[j] / sum;
                            assert!((got - want).abs() <= 1e-6 * want + 1e-12, "softmax {g:?} pos_first {pos_first} row {i} col {j}: {got} vs {want}");
                        } else if j < cols {
                            assert_eq!(
                                got.to_bits(),
                                0,
                                "softmax {g:?} row {i} col {j}: masked not zero"
                            );
                        } else {
                            assert_eq!(
                                got.to_bits(),
                                init[i * ldg + j].to_bits(),
                                "softmax {g:?} row {i} col {j}: past cols written"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn v_out_matches_reference() {
        let mut seed = 14u64;
        for g in GEOMS {
            let k = kern(super::v_out(g));
            let (qh, kv, hd) = (g.qh, g.kv, g.hd);
            let grp = qh / kv;
            let snr = grp - 1;
            let t = 3;
            let orows = (t + 1) * grp;
            let o: Vec<f32> = (0..kv * orows * hd).map(|_| rng(&mut seed) * 2.0).collect();
            let (off_lam, off_gate) = (0, kv);
            let ny = kv * snr * hd;
            let ldp = kv + ny + 1;
            let proj = rand_bf(t * ldp, 4.0, &mut seed);
            let ldy = ny + 2;
            let mut y = vec![0xbeefu16; t * ldy];
            let gate_bias = 0.25f32;
            let call = VOutCall {
                o: o.as_ptr(),
                orows,
                proj: proj.as_ptr(),
                ldp,
                off_lam,
                off_gate,
                y: y.as_mut_ptr(),
                ldy,
                gate_bias,
                tables: tables(),
            };
            for i in 0..t {
                unsafe { k.call(&call, i) };
            }
            for i in 0..t {
                let p = &proj[i * ldp..];
                for gg in 0..kv {
                    let lam = r16(sigmoid(fb(p[off_lam + gg])));
                    let base = (gg * orows + i * grp) * hd;
                    for s in 0..snr {
                        for d in 0..hd {
                            let sig = r16(o[base + s * hd + d]);
                            let noise = r16(r16(o[base + snr * hd + d]) * lam);
                            let diff = r16(sig - noise);
                            let gate = r16(silu(r16(
                                fb(p[off_gate + (gg * snr + s) * hd + d]) + gate_bias
                            )));
                            let want = bf(diff * gate);
                            let got = y[i * ldy + (gg * snr + s) * hd + d];
                            assert_eq!(got, want, "v_out {g:?} t {i} g {gg} s {s} d {d}");
                        }
                    }
                }
                assert_eq!(
                    y[i * ldy + ny..(i + 1) * ldy],
                    [0xbeef, 0xbeef],
                    "v_out: past the row written"
                );
            }
        }
    }
}
