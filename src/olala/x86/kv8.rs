//! The 8-bit K/V cache of the attention layers (`OLALA_KV8`): one f32 scale per (group, position)
//! and row of `HD` values, `s = absmax / 127`, codes `q = round_even(x · (127 / absmax))` (0 when
//! the row is all zeros), int8. The keys are read as `f32(q)` by the Q·Kᵀ product then each column
//! times its `s` (`NnSpec::cs`), the values as `f32(q)` with `s` folded into the softmax weight
//! (`NnSpec::sk`); the bf16 rows come from `kscr` (keys) and the value scratch `v_shift` writes
//! with the 8-bit values (`Kv8Call::vld`). Deterministic: max is exact in any order, every code one
//! multiply and one rounding. `ymm` code (AVX2; also what an AVX-512 host runs: a row of 128 per
//! call).
use super::super::calls::*;
use super::{fld, scalar_enter, Res, R};
use iced_x86::code_asm::*;

/// One row: `hd` bf16 at `[r8]` → `hd` int8 at `[r9]`, scale at `[r10]`. `ymm15` = |·| mask,
/// `xmm14` = 127.
fn quant_row(a: &mut CodeAssembler, hd: usize) -> R {
    let n = (hd / 8) as i32;
    a.vxorps(ymm0, ymm0, ymm0)?;
    for c in 0..n {
        a.vpmovzxwd(ymm1, xmmword_ptr(r8 + 16 * c))?;
        a.vpslld(ymm1, ymm1, 16u32)?;
        a.vpand(ymm1, ymm1, ymm15)?;
        a.vmaxps(ymm0, ymm0, ymm1)?;
    }
    a.vextractf128(xmm1, ymm0, 1)?;
    a.vmaxps(xmm0, xmm0, xmm1)?;
    a.vpermilps(xmm1, xmm0, 0x4e)?;
    a.vmaxps(xmm0, xmm0, xmm1)?;
    a.vpermilps(xmm1, xmm0, 0xb1)?;
    a.vmaxps(xmm0, xmm0, xmm1)?;
    a.vdivss(xmm2, xmm0, xmm14)?;
    a.vmovss(dword_ptr(r10), xmm2)?;
    a.vdivss(xmm3, xmm14, xmm0)?;
    a.vxorps(xmm4, xmm4, xmm4)?;
    a.vcmpss(xmm5, xmm0, xmm4, 4)?; // amax ≠ 0
    a.vandps(xmm3, xmm3, xmm5)?;
    a.vbroadcastss(ymm3, xmm3)?;
    for c in 0..n {
        a.vpmovzxwd(ymm1, xmmword_ptr(r8 + 16 * c))?;
        a.vpslld(ymm1, ymm1, 16u32)?;
        a.vmulps(ymm1, ymm1, ymm3)?;
        a.vcvtps2dq(ymm1, ymm1)?;
        a.vextracti128(xmm2, ymm1, 1)?;
        a.vpackssdw(xmm1, xmm1, xmm2)?;
        a.vpacksswb(xmm1, xmm1, xmm1)?;
        a.vmovq(qword_ptr(r9 + 8 * c), xmm1)?;
    }
    Ok(())
}

/// `(call: *const Kv8Call, task)`, task = `i·KV + g`: the key row (`k`) and the value row (`v`) of
/// token `i`, group `g` (see [`Kv8Call`]).
pub fn kv8_quant(g: VGeom, k: bool, v: bool) -> Res<Vec<u8>> {
    let VGeom { kv, hd, .. } = g;
    if hd % 8 != 0 {
        return Err(format!(
            "olala x86 kv8_quant: head dim {hd} not a multiple of 8"
        ));
    }
    super::build(|a| {
        let f = scalar_enter(a, 0)?;
        a.mov(eax, 0x7fff_ffffu32)?;
        a.vmovd(xmm15, eax)?;
        a.vpbroadcastd(ymm15, xmm15)?;
        a.mov(eax, 127.0f32.to_bits())?;
        a.vmovd(xmm14, eax)?;
        // i = task / KV → r12, g = task % KV → r13; row = g·cap + pos0 + i → r14
        a.mov(rax, rbp)?;
        a.xor(edx, edx)?;
        a.mov(ecx, kv as u32)?;
        a.div(rcx)?;
        a.mov(r12, rax)?;
        a.mov(r13, rdx)?;
        a.mov(r14, r13)?;
        a.imul_2(r14, fld(Kv8Call::CAP))?;
        a.add(r14, fld(Kv8Call::POS0))?;
        a.add(r14, r12)?;
        if k {
            a.imul_3(rax, rbp, (2 * hd) as i32)?;
            a.mov(r8, fld(Kv8Call::KSRC))?;
            a.add(r8, rax)?;
            a.imul_3(rax, rbp, hd as i32)?;
            a.mov(r9, fld(Kv8Call::KDST))?;
            a.add(r9, rax)?;
            a.mov(r10, fld(Kv8Call::KS))?;
            a.lea(r10, ptr(r10 + r14 * 4))?;
            quant_row(a, hd)?;
        }
        if v {
            a.mov(rax, r13)?;
            a.imul_2(rax, fld(Kv8Call::VLD))?;
            a.add(rax, r12)?;
            a.imul_3(rax, rax, (2 * hd) as i32)?;
            a.mov(r8, fld(Kv8Call::V))?;
            a.add(r8, rax)?;
            a.imul_3(rax, r14, hd as i32)?;
            a.mov(r9, fld(Kv8Call::V8))?;
            a.add(r9, rax)?;
            a.mov(r10, fld(Kv8Call::VS))?;
            a.lea(r10, ptr(r10 + r14 * 4))?;
            quant_row(a, hd)?;
        }
        a.vzeroupper()?;
        f.leave(a)?;
        a.ret()
    })
}

/// `(call: *const KtStoreCall, task)`: the byte [`super::kt_store`]: the 16 dimensions `16·(task
/// mod HD/16) ..` of the group `task / (HD/16)`, every token: `kt8[g][d][pos0 + i] = src[i][g][d]`
/// (int8; `src`/`kt` cast).
pub fn kt8_store(g: VGeom) -> Res<Vec<u8>> {
    let VGeom { kv, hd, .. } = g;
    if hd % 16 != 0 {
        return Err(format!(
            "olala x86 kt8_store: head dim {hd} not a multiple of 16"
        ));
    }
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
        a.add(r14, rax)?; // kt8 row of the first dimension, column pos0
        a.mov(r15, fld(KtStoreCall::SRC))?;
        a.add(r15, r12)?; // src[0][g][16·blk]
        a.mov(rbx, fld(KtStoreCall::CAP))?; // bytes between kt8 rows (the call is no longer needed)
        a.mov(ecx, 16)?;
        let mut ld = a.create_label();
        a.set_label(&mut ld)?;
        a.mov(r8, r15)?;
        a.mov(r9, r14)?;
        a.mov(r10, r13)?;
        let mut li = a.create_label();
        a.set_label(&mut li)?;
        a.movzx(eax, byte_ptr(r8))?;
        a.add(r8, (kv * hd) as i32)?;
        a.mov(byte_ptr(r9), al)?;
        a.add(r9, 1)?;
        a.dec(r10)?;
        a.jne(li)?;
        a.add(r15, 1)?;
        a.add(r14, rbx)?;
        a.dec(ecx)?;
        a.jne(ld)?;
        a.set_label(&mut done)?;
        f.leave(a)?;
        a.ret()
    })
}
