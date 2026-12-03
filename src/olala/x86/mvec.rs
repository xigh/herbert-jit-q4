//! AVX-512 lanes for the Mamba-3 row kernels (`m_prep`, `m_out`): exp, silu, tanh and sincos eight
//! lanes at a time, the operations of the scalar subroutines lane by lane (exp:
//! `execution/math.rs`'s `exp_body`, f64 inside, its table read by two `vpermi2q`; sincos:
//! [`super::sincos_body`]), so every lane has the bits of the scalar code. A group of eight with a
//! lane outside exp's core range (|x| ≥ 88, inf, NaN) runs the scalar exp on its eight
//! lanes instead (same bits by construction).
//!
//! `OLALA_MVEC`: 0 the scalar kernels (witness); 1 `m_out` vectorised; 2 also the angles of
//! `m_prep` (tanh, θ, sincos); 3 (default) also its element loops (B/C + biases, the rotation,
//! V·mimo_x). Needs `avx512f`, `dq`, `bw`, `vl`, and the Olala geometry (P, N, angles multiples of
//! 8, rank 4); else the scalar kernels.
//!
//! Without AVX-512 (or `OLALA_MVEC_Y=1`), the same levels run on AVX2 + FMA (`Pool::y`): each group
//! of eight is two halves of four f64 lanes in `ymm`, the exp table read by `vpgatherqq` at
//! `[rdi]`, the constants as 32-byte rows of the pool instead of embedded broadcasts, the lane
//! masks as sign bits (`vblendvpd`, shifts). Same operations lane by lane, so the same bits again.
//! Temporaries `ymm1`–`ymm6` (sincos `ymm0`–`ymm7`).
//!
//! Conventions: the constant pool at `[rsp + cp]` (8-byte slots, [`Pool`]), the exp table in
//! `zmm28`–`zmm31` ([`load_table`]), temporaries `zmm1`–`zmm6`, `k2`, `k3`; the scalar fallback
//! clobbers `rax`, `rcx`, `rdx`, `r11`, `xmm0`–`xmm6`.
use super::{Subs, R};
use crate::jit::execution::math_data::{E0, E1, E2, INV, SHIFT};
use iced_x86::code_asm::*;
use iced_x86::Register;
use std::cell::Cell;

thread_local! {
    /// Tests: the level for the kernels emitted on this thread.
    pub(in crate::olala) static LEVEL_OVERRIDE: Cell<Option<u8>> = const { Cell::new(None) };
}

thread_local! {
    /// Tests: the `ymm` lanes for the kernels emitted on this thread, on a CPU with AVX-512 too.
    pub(in crate::olala) static Y_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

fn z_ok() -> bool {
    let f = crate::core::isa::feature;
    f("avx512f") && f("avx512dq") && f("avx512bw") && f("avx512vl")
}

/// The lanes of the kernels: `ymm` (AVX2 + FMA) without AVX-512 or with `OLALA_MVEC_Y=1`, else
/// `zmm`.
pub fn ymm() -> bool {
    if let Some(y) = Y_OVERRIDE.with(Cell::get) {
        return y || !z_ok();
    }
    !z_ok() || std::env::var_os("OLALA_MVEC_Y").is_some_and(|v| v != "0")
}

/// The level asked (`OLALA_MVEC`, default 3) if this CPU has the instructions (AVX-512 F/DQ/BW/VL,
/// or AVX2 + FMA for the `ymm` lanes); 0 otherwise.
pub fn level() -> u8 {
    let f = crate::core::isa::feature;
    if !(z_ok() || (f("avx2") && f("fma"))) {
        return 0;
    }
    if let Some(l) = LEVEL_OVERRIDE.with(Cell::get) {
        return l;
    }
    std::env::var("OLALA_MVEC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
}

/// Slots of the constant pool.
pub mod slot {
    pub const INV: i32 = 0;
    pub const SHIFT: i32 = 1;
    pub const ONE_D: i32 = 2;
    pub const E0: i32 = 3;
    pub const E1: i32 = 4;
    pub const E2: i32 = 5;
    pub const B16: i32 = 6;
    pub const ABS: i32 = 7;
    pub const T88: i32 = 8;
    pub const SIGN: i32 = 9;
    pub const ONE_F: i32 = 10;
    pub const ONE_I: i32 = 11;
    pub const BIAS: i32 = 12;
    pub const TWO_I: i32 = 13;
    pub const PI: i32 = 14;
    pub const TAU: i32 = 15;
    pub const F2PI: i32 = 16;
    pub const HI: i32 = 17;
    pub const LO: i32 = 18;
    pub const NEGZ: i32 = 19;
    /// sin coefficients −1/6 … 1/13! (6 slots), then cos −1/2 … −1/14! (7 slots).
    pub const SC: i32 = 20;
    pub const CC: i32 = 26;
    /// 31: exp's table index (`ymm` lanes).
    pub const M31: i32 = 33;
    pub const N: usize = 34;
}

/// The constant pool and the fallback buffer: `N` slots, then 64 bytes; then, for the `ymm` lanes,
/// each slot as a 32-byte row of dwords, then as a row of qwords.
pub const POOL_BYTES: usize = 8 * slot::N + 64 + 64 * slot::N;

/// The slots read as rows of dwords, and as rows of qwords, by the `ymm` lanes.
const WD: [i32; 9] = [
    slot::ABS,
    slot::T88,
    slot::SIGN,
    slot::ONE_F,
    slot::ONE_I,
    slot::BIAS,
    slot::TWO_I,
    slot::PI,
    slot::TAU,
];
const WQ: [i32; 23] = [
    slot::INV,
    slot::SHIFT,
    slot::ONE_D,
    slot::E0,
    slot::E1,
    slot::E2,
    slot::F2PI,
    slot::HI,
    slot::LO,
    slot::M31,
    slot::SC,
    slot::SC + 1,
    slot::SC + 2,
    slot::SC + 3,
    slot::SC + 4,
    slot::SC + 5,
    slot::CC,
    slot::CC + 1,
    slot::CC + 2,
    slot::CC + 3,
    slot::CC + 4,
    slot::CC + 5,
    slot::CC + 6,
];

pub struct Pool {
    pub cp: i32,
    /// The `ymm` lanes ([`ymm`]).
    pub y: bool,
}
impl Pool {
    pub fn new(cp: i32) -> Pool {
        Pool { cp, y: ymm() }
    }
    fn wd(&self, s: i32) -> AsmMemoryOperand {
        ymmword_ptr(rsp + (self.cp + 8 * (slot::N as i32 + 8) + 32 * s))
    }
    fn wq(&self, s: i32) -> AsmMemoryOperand {
        ymmword_ptr(rsp + (self.cp + 8 * (slot::N as i32 + 8) + 32 * (slot::N as i32 + s)))
    }
    /// A dword constant against eight f32 lanes: an embedded broadcast (`zmm` lanes) or its pool
    /// row (`ymm`).
    pub fn vd(&self, s: i32) -> AsmMemoryOperand {
        if self.y {
            self.wd(s)
        } else {
            self.d(s)
        }
    }
    fn q(&self, s: i32) -> AsmMemoryOperand {
        qword_bcst(rsp + (self.cp + 8 * s))
    }
    fn d(&self, s: i32) -> AsmMemoryOperand {
        dword_bcst(rsp + (self.cp + 8 * s))
    }
    fn m(&self, s: i32) -> AsmMemoryOperand {
        qword_ptr(rsp + (self.cp + 8 * s))
    }
    /// The fallback buffer: eight inputs, then eight results.
    fn buf(&self, off: i32) -> i32 {
        self.cp + 8 * slot::N as i32 + off
    }
    /// Fill the pool (clobbers `rax`).
    pub fn fill(&self, a: &mut CodeAssembler) -> R {
        let hi = f64::from_bits(std::f64::consts::FRAC_PI_2.to_bits() & !((1u64 << 20) - 1));
        let lo = std::f64::consts::FRAC_PI_2 - hi;
        let f = |v: f32| u64::from(v.to_bits());
        let d = |v: f64| v.to_bits();
        let mut v: Vec<(i32, u64)> = vec![
            (slot::INV, INV),
            (slot::SHIFT, SHIFT),
            (slot::ONE_D, d(1.0)),
            (slot::E0, E0),
            (slot::E1, E1),
            (slot::E2, E2),
            (slot::B16, 16),
            (slot::ABS, 0x7fff_ffff),
            (slot::T88, f(88.0)),
            (slot::SIGN, 0x8000_0000),
            (slot::ONE_F, f(1.0)),
            (slot::ONE_I, 1),
            (slot::BIAS, 0x7fff),
            (slot::TWO_I, 2),
            (slot::PI, f(std::f32::consts::PI)),
            (slot::TAU, f(std::f32::consts::TAU)),
            (slot::F2PI, d(std::f64::consts::FRAC_2_PI)),
            (slot::HI, d(hi)),
            (slot::LO, d(lo)),
            (slot::NEGZ, d(-0.0)),
        ];
        let sc = [
            -1.0 / 6.0,
            1.0 / 120.0,
            -1.0 / 5040.0,
            1.0 / 362880.0,
            -1.0 / 39916800.0,
            1.0 / 6227020800.0,
        ];
        let cc = [
            -0.5,
            1.0 / 24.0,
            -1.0 / 720.0,
            1.0 / 40320.0,
            -1.0 / 3628800.0,
            1.0 / 479001600.0,
            -1.0 / 87178291200.0,
        ];
        v.extend(
            sc.iter()
                .enumerate()
                .map(|(i, &c)| (slot::SC + i as i32, d(c))),
        );
        v.extend(
            cc.iter()
                .enumerate()
                .map(|(i, &c)| (slot::CC + i as i32, d(c))),
        );
        v.push((slot::M31, 31));
        for (s, bits) in v {
            a.mov(rax, bits)?;
            a.mov(self.m(s), rax)?;
        }
        if self.y {
            for s in WD {
                a.vpbroadcastd(ymm0, dword_ptr(rsp + (self.cp + 8 * s)))?;
                a.vmovdqu(self.wd(s), ymm0)?;
            }
            for s in WQ {
                a.vpbroadcastq(ymm0, self.m(s))?;
                a.vmovdqu(self.wq(s), ymm0)?;
            }
        }
        Ok(())
    }
}

/// The 32 entries of exp's table (at `[rdi]`) into `zmm28`–`zmm31` (nothing for the `ymm` lanes,
/// which gather from `[rdi]`).
pub fn load_table(a: &mut CodeAssembler, p: &Pool) -> R {
    if p.y {
        return Ok(());
    }
    for (i, z) in [zmm28, zmm29, zmm30, zmm31].into_iter().enumerate() {
        a.vmovdqu64(z, zmmword_ptr(rdi + 64 * i as i32))?;
    }
    Ok(())
}

/// The fallback of [`vexp8`]: the scalar exp on the eight inputs at the buffer, the results after
/// them. Called with `call` (so the buffer is 8 bytes further from `rsp`); ends with `ret`.
pub fn bind_slow(a: &mut CodeAssembler, subs: &mut Subs, label: &mut CodeLabel, p: &Pool) -> R {
    a.set_label(label)?;
    for i in 0..8 {
        a.vmovss(xmm0, dword_ptr(rsp + (p.buf(4 * i) + 8)))?;
        subs.exp(a)?;
        a.vmovss(dword_ptr(rsp + (p.buf(32 + 4 * i) + 8)), xmm0)?;
    }
    a.ret()
}

/// `out = exp(x)` on eight f32 lanes (`x`, `out` `ymm`; `x` not in `ymm1`–`ymm6`, kept). The
/// operations of `exp_body` (fma = true) in f64 lanes; a group with a lane |x| ≥ 88 (or inf, NaN)
/// goes through `slow`.
pub fn vexp8(
    a: &mut CodeAssembler,
    p: &Pool,
    slow: CodeLabel,
    x: AsmRegisterYmm,
    out: AsmRegisterYmm,
) -> R {
    if p.y {
        return vexp8_y(a, p, slow, x, out);
    }
    a.vcvtps2pd(zmm1, x)?;
    // z = INV·x + SHIFT (fused); its low bits: the table index (bit 4 in k2), the exponent from bit
    // 5.
    a.vbroadcastsd(zmm2, p.m(slot::INV))?;
    a.vfmadd213pd(zmm2, zmm1, p.q(slot::SHIFT))?;
    a.vptestmq(k2, zmm2, p.q(slot::B16))?;
    a.vmovdqa64(zmm3, zmm2)?;
    a.vpermi2q(zmm3, zmm28, zmm29)?;
    a.vmovdqa64(zmm4, zmm2)?;
    a.vpermi2q(zmm4, zmm30, zmm31)?;
    a.vmovdqa64(zmm3.k2(), zmm4)?;
    a.vpsllq(zmm4, zmm2, 47u32)?;
    a.vpaddq(zmm4, zmm4, zmm3)?; // s
    a.vsubpd(zmm2, zmm2, p.q(slot::SHIFT))?; // k
    a.vbroadcastsd(zmm5, p.m(slot::INV))?;
    a.vfmsub213pd(zmm5, zmm1, zmm2)?; // r = INV·x − k (fused)
    a.vbroadcastsd(zmm6, p.m(slot::E0))?;
    a.vfmadd213pd(zmm6, zmm5, p.q(slot::E1))?; // r·E0 + E1
    a.vmulpd(zmm2, zmm5, zmm5)?; // r²
    a.vbroadcastsd(zmm3, p.m(slot::E2))?;
    a.vfmadd213pd(zmm3, zmm5, p.q(slot::ONE_D))?; // r·E2 + 1
    a.vfmadd213pd(zmm6, zmm2, zmm3)?; // r²·(r·E0 + E1) + (r·E2 + 1)
    a.vmulpd(zmm6, zmm6, zmm4)?;
    a.vcvtpd2ps(out, zmm6)?;
    // |x| ≥ 88 (bits, so inf and NaN too): the scalar exp on the eight lanes.
    let mut done = a.create_label();
    a.vpandd(ymm1, x, p.d(slot::ABS))?;
    a.vpcmpud(k3, ymm1, p.d(slot::T88), 5)?;
    a.kortestb(k3, k3)?;
    a.jz(done)?;
    a.vmovups(ymmword_ptr(rsp + p.buf(0)), x)?;
    a.call(slow)?;
    a.vmovups(out, ymmword_ptr(rsp + p.buf(32)))?;
    a.set_label(&mut done)?;
    a.nop()
}

/// The `xmm` half of a `ymm` register.
pub(super) fn xm(y: AsmRegisterYmm) -> AsmRegisterXmm {
    const X: [AsmRegisterXmm; 16] = [
        xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13,
        xmm14, xmm15,
    ];
    X[Register::from(y).number()]
}

/// [`vexp8`] on the `ymm` lanes: two halves of four f64 lanes (`ymm1`–`ymm6`), the table entry by
/// `vpgatherqq`.
fn vexp8_y(
    a: &mut CodeAssembler,
    p: &Pool,
    slow: CodeLabel,
    x: AsmRegisterYmm,
    out: AsmRegisterYmm,
) -> R {
    for h in 0..2 {
        if h == 0 {
            a.vcvtps2pd(ymm1, xm(x))?;
        } else {
            a.vextractf128(xmm1, x, 1)?;
            a.vcvtps2pd(ymm1, xmm1)?;
        }
        a.vmovupd(ymm2, p.wq(slot::INV))?;
        a.vfmadd213pd(ymm2, ymm1, p.wq(slot::SHIFT))?; // z
        a.vpand(ymm4, ymm2, p.wq(slot::M31))?;
        a.vpcmpeqd(ymm5, ymm5, ymm5)?;
        a.vpgatherqq_3(ymm6, qword_ptr(rdi + ymm4 * 8), ymm5)?;
        a.vpsllq(ymm4, ymm2, 47u32)?;
        a.vpaddq(ymm4, ymm4, ymm6)?; // s
        a.vsubpd(ymm2, ymm2, p.wq(slot::SHIFT))?; // k
        a.vmovupd(ymm5, p.wq(slot::INV))?;
        a.vfmsub213pd(ymm5, ymm1, ymm2)?; // r
        a.vmovupd(ymm6, p.wq(slot::E0))?;
        a.vfmadd213pd(ymm6, ymm5, p.wq(slot::E1))?;
        a.vmulpd(ymm2, ymm5, ymm5)?;
        a.vmovupd(ymm3, p.wq(slot::E2))?;
        a.vfmadd213pd(ymm3, ymm5, p.wq(slot::ONE_D))?;
        a.vfmadd213pd(ymm6, ymm2, ymm3)?;
        a.vmulpd(ymm6, ymm6, ymm4)?;
        if h == 0 {
            a.vcvtpd2ps(xm(out), ymm6)?;
        } else {
            a.vcvtpd2ps(xmm6, ymm6)?;
            a.vinsertf128(out, out, xmm6, 1)?;
        }
    }
    // |x| < 88 on every lane (bits: inf and NaN go slow), else the scalar exp on the eight lanes.
    let mut done = a.create_label();
    a.vpand(ymm1, x, p.wd(slot::ABS))?;
    a.vmovdqu(ymm2, p.wd(slot::T88))?;
    a.vpcmpgtd(ymm2, ymm2, ymm1)?;
    a.vpcmpeqd(ymm3, ymm3, ymm3)?;
    a.vptest(ymm2, ymm3)?;
    a.jb(done)?;
    a.vmovups(ymmword_ptr(rsp + p.buf(0)), x)?;
    a.call(slow)?;
    a.vmovups(out, ymmword_ptr(rsp + p.buf(32)))?;
    a.set_label(&mut done)?;
    a.nop()
}

/// `out = x / (1 + exp(−x))` (`x` kept; `out` not `x`): the scalar `silu` lane by lane.
pub fn vsilu8(
    a: &mut CodeAssembler,
    p: &Pool,
    slow: CodeLabel,
    x: AsmRegisterYmm,
    out: AsmRegisterYmm,
    t: AsmRegisterYmm,
) -> R {
    if p.y {
        a.vpxor(t, x, p.wd(slot::SIGN))?;
    } else {
        a.vpxord(t, x, p.d(slot::SIGN))?;
    }
    vexp8(a, p, slow, t, out)?;
    a.vaddps(out, out, p.vd(slot::ONE_F))?;
    a.vdivps(out, x, out)
}

/// `out = tanh(x)` (the scalar `tanh`: sign·(1 − e)/(1 + e), e = exp(−2|x|), negated where `x < 0`
/// or NaN, not −0). `x` kept; `out`, `t`, `t2` distinct from `x`, outside `ymm1`–`ymm6`.
pub fn vtanh8(
    a: &mut CodeAssembler,
    p: &Pool,
    slow: CodeLabel,
    x: AsmRegisterYmm,
    out: AsmRegisterYmm,
    t: AsmRegisterYmm,
    t2: AsmRegisterYmm,
) -> R {
    if p.y {
        a.vpand(t, x, p.wd(slot::ABS))?;
        a.vaddps(t, t, t)?;
        a.vpxor(t, t, p.wd(slot::SIGN))?;
        vexp8(a, p, slow, t, out)?;
        a.vmovups(t2, p.wd(slot::ONE_F))?;
        a.vsubps(t, t2, out)?;
        a.vaddps(out, t2, out)?;
        a.vdivps(out, t, out)?;
        a.vxorps(t2, t2, t2)?;
        a.vcmpps(t2, x, t2, 0x19)?; // NGE_UQ: x < 0 or unordered
        a.vandps(t2, t2, p.wd(slot::SIGN))?;
        return a.vxorps(out, out, t2);
    }
    a.vpandd(t, x, p.d(slot::ABS))?;
    a.vaddps(t, t, t)?;
    a.vpxord(t, t, p.d(slot::SIGN))?;
    vexp8(a, p, slow, t, out)?;
    a.vbroadcastss(t2, dword_ptr(rsp + (p.cp + 8 * slot::ONE_F)))?;
    a.vsubps(t, t2, out)?;
    a.vaddps(out, t2, out)?;
    a.vdivps(out, t, out)?;
    a.vxorps(t2, t2, t2)?;
    a.vcmpps(k2, x, t2, 0x19)?; // NGE_UQ: x < 0 or unordered
    a.vpxord(out.k2(), out, p.d(slot::SIGN))
}

/// `sin`, `cos` of eight f32 lanes `x` (the scalar `sincos_body` lane by lane). Clobbers
/// `zmm0`–`zmm6`, `ymm7`, `k2`, `k3`; `x` may be `ymm0`–`ymm7`. `sin`, `cos` outside `ymm0`–`ymm7`.
pub fn vsincos8(
    a: &mut CodeAssembler,
    p: &Pool,
    x: AsmRegisterYmm,
    sin: AsmRegisterYmm,
    cos: AsmRegisterYmm,
) -> R {
    if p.y {
        return vsincos8_y(a, p, x, sin, cos);
    }
    a.vcvtps2pd(zmm0, x)?;
    a.vmulpd(zmm1, zmm0, p.q(slot::F2PI))?;
    a.vrndscalepd(zmm1, zmm1, 0)?;
    a.vcvttpd2dq(ymm7, zmm1)?;
    a.vfnmadd231pd(zmm0, zmm1, p.q(slot::HI))?;
    a.vfnmadd231pd(zmm0, zmm1, p.q(slot::LO))?;
    a.vmulpd(zmm2, zmm0, zmm0)?;
    a.vbroadcastsd(zmm3, p.m(slot::SC + 5))?;
    for i in (0..5).rev() {
        a.vfmadd213pd(zmm3, zmm2, p.q(slot::SC + i))?;
    }
    a.vmulpd(zmm3, zmm3, zmm2)?;
    a.vmulpd(zmm3, zmm3, zmm0)?;
    a.vaddpd(zmm3, zmm3, zmm0)?;
    a.vbroadcastsd(zmm5, p.m(slot::CC + 6))?;
    for i in (0..6).rev() {
        a.vfmadd213pd(zmm5, zmm2, p.q(slot::CC + i))?;
    }
    a.vfmadd213pd(zmm5, zmm2, p.q(slot::ONE_D))?;
    // quadrant k mod 4: odd swaps sin and cos; bit 1 negates sin; bit 0 xor bit 1 negates cos.
    a.vptestmd(k2, ymm7, p.d(slot::ONE_I))?;
    a.vmovapd(zmm6, zmm3)?;
    a.vmovapd(zmm3.k2(), zmm5)?;
    a.vmovapd(zmm5.k2(), zmm6)?;
    a.vptestmd(k3, ymm7, p.d(slot::TWO_I))?;
    a.vxorpd(zmm3.k3(), zmm3, p.q(slot::NEGZ))?;
    a.vpsrld(ymm6, ymm7, 1u32)?;
    a.vpxord(ymm6, ymm6, ymm7)?;
    a.vptestmd(k3, ymm6, p.d(slot::ONE_I))?;
    a.vxorpd(zmm5.k3(), zmm5, p.q(slot::NEGZ))?;
    a.vcvtpd2ps(sin, zmm3)?;
    a.vcvtpd2ps(cos, zmm5)
}

/// [`vsincos8`] on the `ymm` lanes: `x` through the fallback buffer, two halves of four f64 lanes;
/// the quadrant bits moved to the sign bit (`vblendvpd` swaps, `vxorpd` negates).
fn vsincos8_y(
    a: &mut CodeAssembler,
    p: &Pool,
    x: AsmRegisterYmm,
    sin: AsmRegisterYmm,
    cos: AsmRegisterYmm,
) -> R {
    a.vmovups(ymmword_ptr(rsp + p.buf(0)), x)?;
    for h in 0..2 {
        a.vcvtps2pd(ymm0, xmmword_ptr(rsp + p.buf(16 * h)))?;
        a.vmulpd(ymm1, ymm0, p.wq(slot::F2PI))?;
        a.vroundpd(ymm1, ymm1, 0)?;
        a.vcvttpd2dq(xmm7, ymm1)?;
        a.vfnmadd231pd(ymm0, ymm1, p.wq(slot::HI))?;
        a.vfnmadd231pd(ymm0, ymm1, p.wq(slot::LO))?;
        a.vmulpd(ymm2, ymm0, ymm0)?;
        a.vmovupd(ymm3, p.wq(slot::SC + 5))?;
        for i in (0..5).rev() {
            a.vfmadd213pd(ymm3, ymm2, p.wq(slot::SC + i))?;
        }
        a.vmulpd(ymm3, ymm3, ymm2)?;
        a.vmulpd(ymm3, ymm3, ymm0)?;
        a.vaddpd(ymm3, ymm3, ymm0)?;
        a.vmovupd(ymm5, p.wq(slot::CC + 6))?;
        for i in (0..6).rev() {
            a.vfmadd213pd(ymm5, ymm2, p.wq(slot::CC + i))?;
        }
        a.vfmadd213pd(ymm5, ymm2, p.wq(slot::ONE_D))?;
        a.vpmovsxdq(ymm6, xmm7)?;
        a.vpsllq(ymm4, ymm6, 63u32)?; // bit 0: swap
        a.vblendvpd(ymm1, ymm3, ymm5, ymm4)?;
        a.vblendvpd(ymm5, ymm5, ymm3, ymm4)?;
        a.vpsrlq(ymm4, ymm6, 1u32)?;
        a.vpsllq(ymm4, ymm4, 63u32)?; // bit 1: −sin
        a.vxorpd(ymm1, ymm1, ymm4)?;
        a.vpsrlq(ymm2, ymm6, 1u32)?;
        a.vpxor(ymm2, ymm2, ymm6)?;
        a.vpsllq(ymm2, ymm2, 63u32)?; // bit 0 xor bit 1: −cos
        a.vxorpd(ymm5, ymm5, ymm2)?;
        if h == 0 {
            a.vcvtpd2ps(xm(sin), ymm1)?;
            a.vcvtpd2ps(xm(cos), ymm5)?;
        } else {
            a.vcvtpd2ps(xmm1, ymm1)?;
            a.vcvtpd2ps(xmm2, ymm5)?;
            a.vinsertf128(sin, sin, xmm1, 1)?;
            a.vinsertf128(cos, cos, xmm2, 1)?;
        }
    }
    Ok(())
}

/// Eight bf16 at `m` widened to f32 in `y`.
pub fn ldbf8(a: &mut CodeAssembler, y: AsmRegisterYmm, m: AsmMemoryOperand) -> R {
    a.vpmovzxwd(y, m)?;
    a.vpslld(y, y, 16u32)
}

/// Eight f32 of `v` rounded to bf16 (nearest even, as `stbf`) and stored at `m`; `v` destroyed, `t`
/// a temporary.
pub fn stbf8(
    a: &mut CodeAssembler,
    p: &Pool,
    v: AsmRegisterYmm,
    t: AsmRegisterYmm,
    m: AsmMemoryOperand,
) -> R {
    if p.y {
        a.vpsrld(t, v, 16u32)?;
        a.vpand(t, t, p.wd(slot::ONE_I))?;
        a.vpaddd(v, v, p.wd(slot::BIAS))?;
        a.vpaddd(v, v, t)?;
        a.vpsrld(v, v, 16u32)?;
        a.vextracti128(xm(t), v, 1)?;
        a.vpackusdw(xm(v), xm(v), xm(t))?;
        return a.vmovdqu(m, xm(v));
    }
    a.vpsrld(t, v, 16u32)?;
    a.vpandd(t, t, p.d(slot::ONE_I))?;
    a.vpaddd(v, v, p.d(slot::BIAS))?;
    a.vpaddd(v, v, t)?;
    a.vpsrld(v, v, 16u32)?;
    a.vpmovdw(m, v)
}
