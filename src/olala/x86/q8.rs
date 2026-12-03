//! 8-bit weights for the decode linear layers (`OLALA_Q8`): the Metal engine's format
//! (`herbert-metal-q4`, `q4::quantize_q8`): per row the `k` int8 codes (absmax / 127 per group of
//! `g` along k, symmetric, round to nearest), then the `k / g` f32 scales, the row padded to 16
//! bytes ([`super::super::q8_stride`]). The activations stay bf16 widened exactly to f32 (never
//! quantized: Olala's outliers); every weight is `f32(q)·s` (one rounding, as the Metal decode
//! kernels), f32 accumulation by fma, bf16 output (nearest even).
use super::*;

/// `(call: *const Q8LinCall, task)`: the columns `16·task … 16·task + 15` (whole quads; `n` a
/// multiple of 4, `k` of `g`), every row one after the other (decode: one row). Per quad and row,
/// two sets of four accumulators (the even and odd steps of a group), added, folded and reduced as
/// [`super::linear`]. A row's bits do not depend on `m` nor on the task split. `z`: `zmm` (16 k a
/// step, `g` a multiple of 16), else `ymm` (8 k, AVX2).
pub fn q8lin(g: usize, z: bool) -> Res<Vec<u8>> {
    let l = if z { 16 } else { 8 };
    if g == 0 || g % l != 0 {
        return Err(format!("olala x86 q8lin: group {g} not a multiple of {l}"));
    }
    build(|a| {
        let (mut exit, mut quad, mut row, mut grp) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        for r in [rbx, rbp, r12, r13, r14, r15] {
            a.push(r)?;
        }
        a.mov(rbx, rsi)?;
        a.shl(rbx, 4)?;
        a.mov(r15, qword_ptr(rdi + Q8LinCall::N as i32))?;
        a.cmp(r15, rbx)?;
        a.jbe(exit)?;
        a.lea(rdx, qword_ptr(rbx + 16))?;
        a.cmp(r15, rdx)?;
        a.cmova(r15, rdx)?;
        a.mov(r12, qword_ptr(rdi + Q8LinCall::K as i32))?;
        a.cmp(qword_ptr(rdi + Q8LinCall::M as i32), 0)?;
        a.je(exit)?;
        a.test(r12, r12)?;
        a.je(exit)?;
        let w = [r8, r9, r10, r11];
        a.set_label(&mut quad)?;
        a.mov(rax, qword_ptr(rdi + Q8LinCall::WS as i32))?;
        a.mov(r8, rbx)?;
        a.imul_2(r8, rax)?;
        a.add(r8, qword_ptr(rdi + Q8LinCall::W as i32))?;
        a.lea(r9, qword_ptr(r8 + rax))?;
        a.lea(r10, qword_ptr(r9 + rax))?;
        a.lea(r11, qword_ptr(r10 + rax))?;
        a.xor(r14, r14)?;
        a.set_label(&mut row)?;
        a.mov(rbp, qword_ptr(rdi + Q8LinCall::LDA as i32))?;
        a.imul_2(rbp, r14)?;
        a.add(rbp, rbp)?;
        a.add(rbp, qword_ptr(rdi + Q8LinCall::A as i32))?;
        for i in 0..8 {
            a.vxorps(YMM[i], YMM[i], YMM[i])?;
        }
        a.xor(ecx, ecx)?;
        a.mov(r13, r12)?;
        a.set_label(&mut grp)?;
        for s in 0..g / l {
            if z {
                if s == 0 {
                    for j in 0..4 {
                        a.vbroadcastss(ZMM[8 + j], dword_ptr(w[j] + r13))?;
                    }
                }
                a.vpmovzxwd(zmm12, ymmword_ptr(rbp + rcx * 2 + (2 * l * s) as i32))?;
                a.vpslld(zmm12, zmm12, 16u32)?;
                for j in 0..4 {
                    a.vpmovsxbd(zmm13, xmmword_ptr(w[j] + rcx + (l * s) as i32))?;
                    a.vcvtdq2ps(zmm13, zmm13)?;
                    a.vmulps(zmm13, zmm13, ZMM[8 + j])?;
                    a.vfmadd231ps(ZMM[j + 4 * (s % 2)], zmm12, zmm13)?;
                }
            } else {
                if s == 0 {
                    for j in 0..4 {
                        a.vbroadcastss(YMM[8 + j], dword_ptr(w[j] + r13))?;
                    }
                }
                a.vpmovzxwd(ymm12, xmmword_ptr(rbp + rcx * 2 + (2 * l * s) as i32))?;
                a.vpslld(ymm12, ymm12, 16u32)?;
                for j in 0..4 {
                    a.vpmovsxbd(ymm13, qword_ptr(w[j] + rcx + (l * s) as i32))?;
                    a.vcvtdq2ps(ymm13, ymm13)?;
                    a.vmulps(ymm13, ymm13, YMM[8 + j])?;
                    a.vfmadd231ps(YMM[j + 4 * (s % 2)], ymm12, ymm13)?;
                }
            }
        }
        a.add(rcx, g as i32)?;
        a.add(r13, 4)?;
        a.cmp(rcx, r12)?;
        a.jb(grp)?;
        for j in 0..4 {
            if z {
                a.vaddps(ZMM[j], ZMM[j], ZMM[j + 4])?;
                a.vextractf64x4(ymm12, ZMM[j], 1)?;
                a.vaddps(YMM[j], YMM[j], ymm12)?;
            } else {
                a.vaddps(YMM[j], YMM[j], YMM[j + 4])?;
            }
        }
        a.vhaddps(ymm12, ymm0, ymm1)?;
        a.vhaddps(ymm13, ymm2, ymm3)?;
        a.vhaddps(ymm12, ymm12, ymm13)?;
        a.vextractf128(xmm13, ymm12, 1)?;
        a.vaddps(xmm12, xmm12, xmm13)?;
        bcast(a, ymm14, xmm14, 1)?;
        bcast(a, ymm15, xmm15, 0x7fff)?;
        round_lanes_x(a, xmm12, xmm13, xmm14, xmm15)?;
        a.vpackusdw(xmm12, xmm12, xmm12)?;
        a.mov(rdx, qword_ptr(rdi + Q8LinCall::LDO as i32))?;
        a.imul_2(rdx, r14)?;
        a.add(rdx, rdx)?;
        a.add(rdx, qword_ptr(rdi + Q8LinCall::OUT as i32))?;
        a.vmovq(qword_ptr(rdx + rbx * 2), xmm12)?;
        a.inc(r14)?;
        a.cmp(r14, qword_ptr(rdi + Q8LinCall::M as i32))?;
        a.jb(row)?;
        a.add(rbx, 4)?;
        a.cmp(rbx, r15)?;
        a.jb(quad)?;
        a.set_label(&mut exit)?;
        for r in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(r)?;
        }
        a.vzeroupper()?;
        a.ret()
    })
}
