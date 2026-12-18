//! Olala's kernels emitted for AArch64 (`crates/a64`): the two matrix products (a linear layer
//! `x·Wᵀ` over bf16 or f32 operands, and a small f32 `A·B` with strided `A` for the Mamba-3 block
//! form and the attention tiles), and the model's own row kernels (normalised embedding, geodesic
//! residual, zero-centred RMSNorm, the Mamba-3 preparation, block weights and output, the
//! attention's shift/norm/scale, its softmax with softcap, its differential output and
//! gate, the router, the expert combine, the argmax). Every kernel is `extern "C" fn(call: *const
//! Call, task: usize)`; the order of the operations and the bf16 rounding points are those of
//! `OLALA.md` §2 and of the HF module. exp and log are the engine's (`execution/math.rs`, f64
//! inside); sin and cos are emitted here (range reduction by π/2 in f64, Taylor polynomials of
//! degree 13 and 14 in f64 on [−π/4, π/4], one rounding to f32).

use super::calls::*;
use crate::jit::arch::aarch64::execution::math;
use a64::*;

type Res<T> = std::result::Result<T, String>;

fn finish(a: Asm) -> Res<Vec<u8>> {
    a.finish().map(|c| c.bytes).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------------------------------------------
// Small emission helpers. Convention of the scalar kernels: x19 the call, x20 the task, x0 the
// exp/log tables (preserved by the subroutines), x1..x3, x16, x17, d0..d7 clobbered by the
// subroutines; live floats in s16..s31.

/// `s(sd) = bf16 at m`, widened.
fn ldbf(a: &mut Asm, sd: u8, m: Mem) {
    a.ldrh(W16, m);
    a.lsl(W16, W16, 16);
    a.fmov_from_gp(s(sd), W16);
}
/// Store `s(sd)` rounded to bf16 (nearest even).
fn stbf(a: &mut Asm, sd: u8, m: Mem) {
    a.bfcvt(h(7), s(sd));
    a.str(h(7), m);
}
/// Round `s(sd)` to bf16 in place.
fn rbf(a: &mut Asm, sd: u8) {
    a.bfcvt(h(7), s(sd));
    a.fmov_to_gp(W16, s(7));
    a.lsl(W16, W16, 16);
    a.fmov_from_gp(s(sd), W16);
}
fn fconst(a: &mut Asm, sd: u8, x: f32) {
    a.mov_imm(W16, u64::from(x.to_bits()));
    a.fmov_from_gp(s(sd), W16);
}
fn ldx(a: &mut Asm, rd: R, field: usize) {
    a.ldr(rd, mem(X19, field as i64));
}
fn lds(a: &mut Asm, sd: u8, field: usize) {
    a.ldr(s(sd), mem(X19, field as i64));
}

/// The subroutines a kernel calls, bound once at its end.
struct Subs {
    exp: Label,
    log: Label,
    sincos: Label,
    used: [bool; 3],
}
impl Subs {
    fn new(a: &mut Asm) -> Self {
        Subs {
            exp: a.label(),
            log: a.label(),
            sincos: a.label(),
            used: [false; 3],
        }
    }
    /// `s0 = exp(s0)`.
    fn exp(&mut self, a: &mut Asm) {
        self.used[0] = true;
        a.bl(self.exp);
    }
    fn log(&mut self, a: &mut Asm) {
        self.used[1] = true;
        a.bl(self.log);
    }
    /// `s0, s1 = sin(s0), cos(s0)`.
    fn sincos(&mut self, a: &mut Asm) {
        self.used[2] = true;
        a.bl(self.sincos);
    }
    /// `s0 = 1 / (1 + exp(−s0))`.
    fn sigmoid(&mut self, a: &mut Asm) {
        a.fneg(s(0), s(0));
        self.exp(a);
        a.fmov_imm(s(1), 1.0);
        a.fadd(s(0), s(0), s(1));
        a.fdiv(s(0), s(1), s(0));
    }
    /// `s0 = s0 / (1 + exp(−s0))`; keeps the input in s7 (exp clobbers d1..d6, not d7).
    fn silu(&mut self, a: &mut Asm) {
        a.fmov(s(7), s(0));
        a.fneg(s(0), s(0));
        self.exp(a);
        a.fmov_imm(s(1), 1.0);
        a.fadd(s(0), s(0), s(1));
        a.fdiv(s(0), s(7), s(0));
    }
    /// `s0 = softplus(s0)`: `s0` above 20, `exp(s0)` below −15, `log(1 + exp(s0))` between. Uses
    /// s5, s6.
    fn softplus(&mut self, a: &mut Asm) {
        let done = a.label();
        let low = a.label();
        fconst(a, 5, 20.0);
        a.fcmp(s(0), Some(s(5)));
        a.bgt(done);
        fconst(a, 5, -15.0);
        a.fcmp(s(0), Some(s(5)));
        a.blt(low);
        self.exp(a);
        a.fmov_imm(s(1), 1.0);
        a.fadd(s(0), s(0), s(1));
        self.log(a);
        a.b(done);
        a.bind(low);
        self.exp(a);
        a.bind(done);
    }
    /// `s0 = tanh(s0) = sign·(1 − e)/(1 + e)`, `e = exp(−2|s0|)`. Uses s5, s7 (the input across
    /// exp).
    fn tanh(&mut self, a: &mut Asm) {
        a.fmov(s(7), s(0));
        a.fabs(s(0), s(0));
        a.fadd(s(0), s(0), s(0));
        a.fneg(s(0), s(0));
        self.exp(a);
        a.fmov_imm(s(1), 1.0);
        a.fsub(s(5), s(1), s(0));
        a.fadd(s(0), s(1), s(0));
        a.fdiv(s(0), s(5), s(0));
        a.fneg(s(5), s(0));
        a.fcmp(s(7), None);
        a.fcsel(s(0), s(5), s(0), Cond::Mi);
    }
    fn bind(self, a: &mut Asm) {
        if self.used[0] {
            a.bind(self.exp);
            math::exp_body(a, true);
        }
        if self.used[1] {
            a.bind(self.log);
            math::log_body(a, true);
        }
        if self.used[2] {
            a.bind(self.sincos);
            sincos_body(a);
        }
    }
}

fn dconst(a: &mut Asm, dd: u8, x: f64) {
    a.mov_imm(X16, x.to_bits());
    a.fmov_from_gp(d(dd), X16);
}

/// `(s0) -> (s0 = sin, s1 = cos)`: `k = round(x·2/π)`, `r = x − k·π/2` (two-part π/2, f64), the
/// Taylor polynomials of sin (to r¹³) and cos (to r¹⁴) in f64 on |r| ≤ π/4 (truncation below
/// 3e-14), the quadrant `k mod 4`, one rounding to f32 each. Clobbers d0..d7, x16, x17. Ends with
/// `ret`.
pub(crate) fn sincos_body(a: &mut Asm) {
    a.fcvt(d(0), s(0));
    dconst(a, 1, std::f64::consts::FRAC_2_PI);
    a.fmul(d(1), d(0), d(1));
    a.frintn(d(1), d(1));
    a.fcvtzs_gp(X17, d(1));
    // π/2 = HI + LO, HI with 33 significant bits so k·HI is exact for |k| < 2^20.
    let hi = f64::from_bits(std::f64::consts::FRAC_PI_2.to_bits() & !((1u64 << 20) - 1));
    let lo = std::f64::consts::FRAC_PI_2 - hi;
    dconst(a, 2, hi);
    a.fmsub(d(0), d(1), d(2), d(0));
    dconst(a, 2, lo);
    a.fmsub(d(0), d(1), d(2), d(0));
    a.fmul(d(2), d(0), d(0)); // r²
                              // sin: r + r·r²·(S1 + r²(S2 + … S6))
    let sc = [
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5040.0,
        1.0 / 362880.0,
        -1.0 / 39916800.0,
        1.0 / 6227020800.0,
    ];
    dconst(a, 3, sc[5]);
    for &c in sc[..5].iter().rev() {
        dconst(a, 4, c);
        a.fmadd(d(3), d(3), d(2), d(4));
    }
    a.fmul(d(3), d(3), d(2));
    a.fmul(d(3), d(3), d(0));
    a.fadd(d(3), d(3), d(0)); // sin r
    let cc = [
        -0.5,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40320.0,
        -1.0 / 3628800.0,
        1.0 / 479001600.0,
        -1.0 / 87178291200.0,
    ];
    dconst(a, 5, cc[6]);
    for &c in cc[..6].iter().rev() {
        dconst(a, 4, c);
        a.fmadd(d(5), d(5), d(2), d(4));
    }
    a.fmov_imm(d(4), 1.0);
    a.fmadd(d(5), d(5), d(2), d(4)); // cos r
                                     // Quadrant: odd k swaps sin and cos; sin negated for k mod 4 in {2, 3}, cos for {1, 2}.
    let even = a.label();
    a.tst(X17, 1u64);
    a.beq(even);
    a.fmov(d(6), d(3));
    a.fmov(d(3), d(5));
    a.fmov(d(5), d(6));
    a.bind(even);
    let sin_pos = a.label();
    a.tst(X17, 2u64);
    a.beq(sin_pos);
    a.fneg(d(3), d(3));
    a.bind(sin_pos);
    let cos_pos = a.label();
    a.eor(X16, X17, X17.lsr(1));
    a.tst(X16, 1u64);
    a.beq(cos_pos);
    a.fneg(d(5), d(5));
    a.bind(cos_pos);
    a.fcvt(s(0), d(3));
    a.fcvt(s(1), d(5));
    a.ret();
}

/// The callee-saved registers every scalar kernel keeps.
const SAVED: [R; 10] = [X19, X20, X21, X22, X23, X24, X25, X26, X27, X28];

fn scalar_enter(a: &mut Asm, locals: usize) -> crate::jit::arch::aarch64::util::Frame {
    let f = crate::jit::arch::aarch64::util::Frame::enter(a, true, &SAVED, true, locals);
    a.mov(X19, X0);
    a.mov(X20, X1);
    f
}

// ---------------------------------------------------------------------------------------------------------------
// Linear layer: out[r][c] = Σ_k a[r][k]·w[c][k], f32 accumulation (two lanes groups of 4 per 8
// values of k).

/// How the bf16 × bf16 linear layer multiplies, `OLALA_LIN_BF` at load (each one its own bits).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LinBf {
    /// `widen` (until 2026-11-20 the only one; the witness): both operands widened (`shll`),
    /// `fmla` f32; lane `j` sums `k ≡ j, j + 4 (mod 8)`.
    Widen,
    /// Default: `bfmlalb` then `bfmlalt` (IEEE fused, the products exact as with `fmla`); lane `j`
    /// sums `k ≡ 2j, 2j + 1 (mod 8)`: same precision, another order. M3 Ultra, 16 threads,
    /// `--q4`: prefill +9.8 %.
    Mlal,
    /// `dot`: `bfdot` (FEAT_EBF16 absent on the M3: the pair sum and the accumulation rounded to
    /// odd, subnormals flushed, FPCR ignored).
    Dot,
}
pub fn lin_bf() -> LinBf {
    match std::env::var("OLALA_LIN_BF").as_deref() {
        Ok("widen") => LinBf::Widen,
        Ok("dot") => LinBf::Dot,
        _ => LinBf::Mlal,
    }
}

/// `(call: *const LinCall, task)`: the columns `16·task … 16·task + 15` (whole quads; `n` a
/// multiple of 4, `k` of 8), every row. The four weight rows of a quad stay in L1 while all row
/// tiles of 4 stream past them.
pub fn linear(spec: LinSpec) -> Res<Vec<u8>> {
    let native = if spec.a_f32 || spec.w_f32 {
        LinBf::Widen
    } else {
        lin_bf()
    };
    let (asz, wsz) = (
        if spec.a_f32 { 4u64 } else { 2 },
        if spec.w_f32 { 4u64 } else { 2 },
    );
    let osz: u64 = if spec.out == LinOut::F32 { 4 } else { 2 };
    let mut a = Asm::new();
    let frame = crate::jit::arch::aarch64::util::Frame::enter(&mut a, false, &SAVED, true, 0);
    let exit = a.label();
    let quad = a.label();
    let row_loop = a.label();
    let row_next = a.label();
    a.mov(X19, X0);
    a.lsl(X20, X1, 4);
    ldx(&mut a, X24, LinCall::M);
    a.cbz(X24, exit);
    ldx(&mut a, X25, LinCall::K);
    a.lsr(X25, X25, 3);
    a.cbz(X25, exit);
    ldx(&mut a, X26, LinCall::LDA);
    a.lsl(X26, X26, asz.trailing_zeros());
    ldx(&mut a, X27, LinCall::LDO);
    a.lsl(X27, X27, osz.trailing_zeros());
    ldx(&mut a, X28, LinCall::K);
    a.lsl(X28, X28, wsz.trailing_zeros());
    ldx(&mut a, X21, LinCall::N);
    a.subs(X21, X21, X20);
    a.bls(exit);
    a.mov_imm(X9, 16);
    a.cmp(X21, X9);
    a.csel(X21, X21, X9, Cond::Lo);
    a.lsr(X21, X21, 2);
    a.cbz(X21, exit);
    if !spec.w_f32 && std::env::var_os("OLALA_GEMV").is_some_and(|v| v == "1") {
        // One row and four whole quads (decode): the 16 columns together, 16 independent sums
        // instead of 4 (each column's sum in the same order as below: same bits). Off by
        // default, OLALA_GEMV=1 at load: measured on the M3 Ultra, decode −4.7 % bf16 /
        // −1.9 % --q4 at 8 threads, +0.8 % at 16.
        let general = a.label();
        a.cmp(X24, 1u64);
        a.bne(general);
        a.cmp(X21, 4u64);
        a.bne(general);
        ldx(&mut a, X1, LinCall::W);
        a.madd(X1, X20, X28, X1);
        a.add(X2, X1, X28);
        a.add(X3, X2, X28);
        a.add(X4, X3, X28);
        a.lsl(X6, X28, 2); // 4 rows
        a.lsl(X7, X28, 3); // 8 rows
        a.add(X8, X6, X7); // 12 rows
        ldx(&mut a, X9, LinCall::A);
        let acc = |qd: usize, j: usize| (16 + 4 * qd + j) as u8;
        for r in 16..32u8 {
            a.movi(v(r).d2(), 0);
        }
        a.mov(X5, X25);
        let kloop = a.label();
        a.bind(kloop);
        if spec.a_f32 {
            a.ldr(q(0), post(X9, 16));
            a.ldr(q(1), post(X9, 16));
        } else {
            a.ldr(q(8), post(X9, 16));
            a.shll(v(0).s4(), v(8).h4());
            a.shll(v(1).s4(), v(8).h8());
        }
        let wrows = [X1, X2, X3, X4];
        for j in 0..4 {
            for qd in 0..4 {
                let (t, lo, hi) = (
                    (2 + 3 * (qd % 2)) as u8,
                    (3 + 3 * (qd % 2)) as u8,
                    (4 + 3 * (qd % 2)) as u8,
                );
                match qd {
                    0 => a.ldr(q(t), at(wrows[j])),
                    _ => a.ldr(q(t), idx(wrows[j], [X6, X7, X8][qd - 1])),
                }
                a.shll(v(lo).s4(), v(t).h4());
                a.shll(v(hi).s4(), v(t).h8());
                a.fmla(v(acc(qd, j)).s4(), v(0).s4(), v(lo).s4());
                a.fmla(v(acc(qd, j)).s4(), v(1).s4(), v(hi).s4());
            }
            a.add(wrows[j], wrows[j], 16u64);
        }
        a.subs(X5, X5, 1u64);
        a.bne(kloop);
        a.mov_imm(X23, 0);
        for qd in 0..4 {
            a.add(X22, X20, (4 * qd) as u64);
            lin_store(&mut a, spec, osz, acc(qd, 0), 0);
        }
        a.b(exit);
        a.bind(general);
    }
    a.mov(X22, X20);
    a.bind(quad);
    ldx(&mut a, X13, LinCall::W);
    a.madd(X13, X22, X28, X13);
    a.add(X14, X13, X28);
    a.add(X15, X14, X28);
    a.add(X17, X15, X28);
    a.mov_imm(X23, 0);
    a.bind(row_loop);
    let tiles: Vec<Label> = (0..4).map(|_| a.label()).collect();
    a.sub(X6, X24, X23);
    a.cmp(X6, 4u64);
    a.bhs(tiles[3]);
    a.cmp(X6, 3u64);
    a.beq(tiles[2]);
    a.cmp(X6, 2u64);
    a.beq(tiles[1]);
    a.b(tiles[0]);
    let arows = [X9, X10, X11, X12];
    let wrows = [X1, X2, X3, X4];
    for mr in 1..=4usize {
        a.bind(tiles[mr - 1]);
        ldx(&mut a, X9, LinCall::A);
        a.madd(X9, X23, X26, X9);
        for i in 1..mr {
            a.add(arows[i], arows[i - 1], X26);
        }
        a.mov(X1, X13);
        a.mov(X2, X14);
        a.mov(X3, X15);
        a.mov(X4, X17);
        let acc = |i: usize, j: usize| (16 + 4 * i + j) as u8;
        for i in 0..mr {
            for j in 0..4 {
                a.movi(v(acc(i, j)).d2(), 0);
            }
        }
        a.mov(X5, X25);
        let kloop = a.label();
        a.bind(kloop);
        if native != LinBf::Widen {
            // bf16 × bf16 without widening: the A rows raw in v0..v3, each weight row raw in v8/v9.
            for i in 0..mr {
                a.ldr(q(i as u8), post(arows[i], 16));
            }
            for j in 0..4 {
                let wr = (8 + j % 2) as u8;
                a.ldr(q(wr), post(wrows[j], 16));
                for i in 0..mr {
                    match native {
                        LinBf::Dot => a.bfdot(v(acc(i, j)).s4(), v(i as u8).h8(), v(wr).h8()),
                        _ => a.bfmlalb(v(acc(i, j)).s4(), v(i as u8).h8(), v(wr).h8()),
                    }
                }
                if native == LinBf::Mlal {
                    for i in 0..mr {
                        a.bfmlalt(v(acc(i, j)).s4(), v(i as u8).h8(), v(wr).h8());
                    }
                }
            }
            a.subs(X5, X5, 1u64);
            a.bne(kloop);
            for i in 0..mr {
                lin_store(&mut a, spec, osz, acc(i, 0), i);
            }
            a.add(X23, X23, mr as u64);
            a.b(row_next);
            continue;
        }
        for i in 0..mr {
            let (lo, hi) = ((2 * i) as u8, (2 * i + 1) as u8);
            if spec.a_f32 {
                a.ldr(q(lo), post(arows[i], 16));
                a.ldr(q(hi), post(arows[i], 16));
            } else {
                a.ldr(q(8), post(arows[i], 16));
                a.shll(v(lo).s4(), v(8).h4());
                a.shll(v(hi).s4(), v(8).h8());
            }
        }
        for j in 0..4 {
            if spec.w_f32 {
                a.ldr(q(9), post(wrows[j], 16));
                a.ldr(q(10), post(wrows[j], 16));
            } else {
                a.ldr(q(8), post(wrows[j], 16));
                a.shll(v(9).s4(), v(8).h4());
                a.shll(v(10).s4(), v(8).h8());
            }
            for i in 0..mr {
                a.fmla(v(acc(i, j)).s4(), v((2 * i) as u8).s4(), v(9).s4());
                a.fmla(v(acc(i, j)).s4(), v((2 * i + 1) as u8).s4(), v(10).s4());
            }
        }
        a.subs(X5, X5, 1u64);
        a.bne(kloop);
        for i in 0..mr {
            lin_store(&mut a, spec, osz, acc(i, 0), i);
        }
        a.add(X23, X23, mr as u64);
        a.b(row_next);
    }
    a.bind(row_next);
    a.cmp(X23, X24);
    a.blo(row_loop);
    a.add(X22, X22, 4u64);
    a.subs(X21, X21, 1u64);
    a.bne(quad);
    a.bind(exit);
    frame.leave(&mut a);
    a.ret();
    finish(a)
}

/// Reduce the four accumulators `acc .. acc + 3` of one quad (row `X23 + i`, first column `X22`)
/// and store it. Clobbers v8, v9, X6, X7.
fn lin_store(a: &mut Asm, spec: LinSpec, osz: u64, acc: u8, i: usize) {
    a.faddp(v(8).s4(), v(acc).s4(), Some(v(acc + 1).s4()));
    a.faddp(v(9).s4(), v(acc + 2).s4(), Some(v(acc + 3).s4()));
    a.faddp(v(8).s4(), v(8).s4(), Some(v(9).s4()));
    ldx(a, X6, LinCall::OUT);
    a.add(X7, X23, i as u64);
    a.madd(X6, X7, X27, X6);
    a.lsl(X7, X22, osz.trailing_zeros());
    a.add(X6, X6, X7);
    match spec.out {
        LinOut::F32 => a.str(q(8), at(X6)),
        LinOut::Bf16 => {
            a.bfcvtn(v(8).h4(), v(8).s4());
            a.str(d(8), at(X6));
        }
        LinOut::Bf16Relu2 => {
            a.bfcvtn(v(8).h4(), v(8).s4());
            a.shll(v(8).s4(), v(8).h4());
            a.movi(v(9).d2(), 0);
            a.fmax(v(8).s4(), v(8).s4(), v(9).s4());
            a.fmul(v(8).s4(), v(8).s4(), v(8).s4());
            a.bfcvtn(v(8).h4(), v(8).s4());
            a.str(d(8), at(X6));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4-bit weights (`--q4`): the engine's quantizing node and Q4 micro-kernels, driven here.

/// The engine's int8 quantizing node for rows of `k` bf16 (`execution/int8.rs`): `(call: *const
/// PackCall, row)`.
pub fn quantize(k: usize) -> Res<Vec<u8>> {
    crate::jit::arch::aarch64::execution::int8::quantize(k)
        .map(|g| g.bytes)
        .map_err(|e| e.0)
}

/// The engine's Q4 micro-kernel (`gemm_q4.rs`, the kernel of up to four rows) for `mr` rows, `k`
/// values, bf16 out `ldo_bytes` apart: `(a: *const u8, w_block: *const u8, c: *mut u8)`.
pub fn q4_micro(mr: usize, k: usize, ldo_bytes: usize) -> Res<Vec<u8>> {
    if mr > 4 {
        return q4_micro8(mr, k, ldo_bytes);
    }
    use crate::jit::arch::aarch64::gemm_q4;
    use crate::jit::emit::{AFormat, KernelOptions, MicroKernelSpec, NeonOptions};
    let spec = MicroKernelSpec {
        mr,
        nr: crate::jit::ir::ROWS_INTERLEAVED,
        k_pairs: k / 2,
        k_odd: false,
        lda_bytes: crate::jit::int8::a_row_bytes(k),
        a_fmt: AFormat::Bf16,
        ldc_bytes: ldo_bytes,
        n_tail: 16,
        out_bf16: true,
        opts: KernelOptions {
            neon: NeonOptions {
                w_int8: true,
                w_q4: true,
                ..Default::default()
            },
            ..Default::default()
        },
        k_dynamic: false,
    };
    gemm_q4::check(&spec).map_err(|d| format!("q4 micro-kernel {mr} rows, k {k}: {d}"))?;
    gemm_q4::emit4(&spec).map_err(|e| e.to_string())
}

/// Rows per tile of [`qlin`] and the fewest rows `m` of a call that takes it (fewer: tiles of at
/// most 4): `OLALA_Q4_TILE` (1 to 8, default 8: [`q4_micro8`]; 4 the old tiles),
/// `OLALA_Q4_TILE_MIN` (default 64: the dense projections, not the experts' slices). As
/// `x86::q4_tile`. M3 Ultra (16 threads, `--q4`, prefill): `m_in_proj` 77.2 → 73.1 ms, `a_proj`
/// 38.0 → 36.2 ms; pp512 within the noise.
pub fn q4_tile() -> (usize, usize) {
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    (
        env("OLALA_Q4_TILE")
            .filter(|r| (1..=8).contains(r))
            .unwrap_or(8),
        env("OLALA_Q4_TILE_MIN").unwrap_or(64).min(1 << 30),
    )
}

/// The Q4 micro-kernel of 5 to 8 rows, same arguments as [`q4_micro`]: the arithmetic of
/// `gemm_q4::emit4` (two passes of eight columns; per group of 32 `k` the integer sums by `sdot`,
/// then per row `fmul` of the column scales by the row's scale, `scvtf`, `fmla` into the f32 sums),
/// in the same order: the same bits. One unpacking of a weight step serves eight rows instead of
/// four. Registers: int32 sums `v0..v15` (row `i`: `v2i`, `v2i+1`), A `v16..v23` (row `i`, half a
/// group: sixteen `k`), W `v24`/`v25`, their shifted or masked copies `v26`/`v27`, the mask `v28`;
/// the f32 sums on the stack (`[sp + 32·i]`), loaded and stored once per group.
fn q4_micro8(mr: usize, k: usize, ldo_bytes: usize) -> Res<Vec<u8>> {
    use crate::jit::arch::aarch64::util::{add_imm, Frame};
    use crate::jit::int8::{a_row_bytes, GROUP, Q4_GROUP_BYTES};
    if !(5..=8).contains(&mr) || k % GROUP != 0 {
        return Err(format!("q4 micro-kernel of {mr} rows, k {k}"));
    }
    let lda = a_row_bytes(k) as i64;
    let groups = k / GROUP;
    const RW: [R; 8] = [X0, X3, X4, X5, X6, X7, X8, X9];
    const SC: [R; 8] = [X10, X11, X12, X13, X14, X15, X19, X20];
    let acc = |i: usize, c: usize| (2 * i + c) as u8;
    let mut a = Asm::new();
    let frame = Frame::enter(&mut a, false, &[X19, X20, X21, X22, X23], true, 32 * mr);
    a.mov(X21, X0);
    a.mov(X22, X1);
    a.movi(v(28).b16(), 0xf0);
    for h in 0..2usize {
        for i in 0..mr {
            add_imm(&mut a, RW[i], X21, i as i64 * lda, X16);
            add_imm(&mut a, SC[i], RW[i], k as i64, X16);
        }
        a.mov(X1, X22);
        a.movi(v(26).d2(), 0);
        for i in 0..mr {
            a.stp(q(26), q(26), mem(SP, 32 * i as i64));
        }
        let top = a.label();
        a.mov_imm(X23, groups as u64);
        a.bind(top);
        for i in 0..mr {
            for c in 0..2 {
                a.movi(v(acc(i, c)).d2(), 0);
            }
        }
        for hg in 0..2usize {
            for i in 0..mr {
                a.ldr(q(16 + i as u8), post(RW[i], 16));
            }
            for t in 2 * hg..2 * hg + 2 {
                a.ldp(q(24), q(25), mem(X1, (t * 64 + 32 * h) as i64));
                for (half, step) in [(0usize, 2 * t), (1, 2 * t + 1)] {
                    for c in 0..2u8 {
                        if half == 0 {
                            a.shl(v(26 + c).b16(), v(24 + c).b16(), 4);
                        } else {
                            a.and_v(v(26 + c).b16(), v(24 + c).b16(), v(28).b16());
                        }
                    }
                    for i in 0..mr {
                        for c in 0..2u8 {
                            a.sdot(
                                v(acc(i, c as usize)).s4(),
                                v(26 + c).b16(),
                                v(16 + i as u8).s((step % 4) as u8),
                            );
                        }
                    }
                }
            }
        }
        a.ldp(q(24), q(25), mem(X1, (256 + 32 * h) as i64));
        add_imm(&mut a, X1, X1, Q4_GROUP_BYTES as i64, X16);
        for i in 0..mr {
            a.ldr(s(16), post(SC[i], 4));
            for c in 0..2u8 {
                a.fmul(v(26 + c).s4(), v(24 + c).s4(), v(16).s(0));
            }
            for c in 0..2 {
                a.scvtf(v(acc(i, c)).s4(), v(acc(i, c)).s4());
            }
            a.ldp(q(17), q(18), mem(SP, 32 * i as i64));
            for c in 0..2u8 {
                a.fmla(v(17 + c).s4(), v(acc(i, c as usize)).s4(), v(26 + c).s4());
            }
            a.stp(q(17), q(18), mem(SP, 32 * i as i64));
        }
        a.subs(X23, X23, 1);
        a.bne(top);
        // The eight columns of this pass, bf16.
        for i in 0..mr {
            add_imm(&mut a, X16, X2, (i * ldo_bytes) as i64, X17);
            a.ldp(q(17), q(18), mem(SP, 32 * i as i64));
            crate::jit::arch::aarch64::elem::narrow(&mut a, 26, 17, 18);
            a.str(q(26), mem(X16, (16 * h) as i64));
        }
    }
    frame.leave(&mut a);
    a.ret();
    finish(a)
}

/// 8-bit weights (`OLALA_Q8`): not written on AArch64 yet (x86-64 only).
pub fn q8lin(_g: usize, _z: bool) -> Res<Vec<u8>> {
    Err("olala: OLALA_Q8 (8-bit decode weights) is x86-64 only for now".into())
}

/// `(call: *const QLinCall, task)`: the R16 block `task` of the weights (columns `16·task … 16·task
/// + 15`) against every row, by tiles of up to [`q4_tile`] rows, each one call of `kern[mr − 1]`.
/// With `relu2`, every tile written is then turned in place into `bf16(relu(x)²)` (`x` the bf16 the
/// micro-kernel stored): the rounding points of [`LinOut::Bf16Relu2`].
pub fn qlin(relu2: bool) -> Res<Vec<u8>> {
    let mut a = Asm::new();
    let frame = crate::jit::arch::aarch64::util::Frame::enter(&mut a, true, &SAVED, false, 0);
    let exit = a.label();
    let top = a.label();
    a.mov(X19, X0);
    ldx(&mut a, X21, QLinCall::M);
    a.cbz(X21, exit);
    ldx(&mut a, X22, QLinCall::LDA);
    ldx(&mut a, X23, QLinCall::LDO);
    ldx(&mut a, X24, QLinCall::W);
    ldx(&mut a, X9, QLinCall::WBLOCK);
    a.madd(X24, X1, X9, X24);
    ldx(&mut a, X25, QLinCall::OUT);
    a.lsl(X9, X1, 5);
    a.add(X25, X25, X9);
    ldx(&mut a, X26, QLinCall::A);
    // x28: the tile's rows for this call (`q4_tile`: up to `tile` when m ≥ `min`, else up to 4).
    let (tile, min) = q4_tile();
    a.mov_imm(X9, 4.min(tile) as u64);
    a.mov_imm(X10, tile as u64);
    a.mov_imm(X11, min as u64);
    a.cmp(X21, X11);
    a.csel(X28, X10, X9, Cond::Hs);
    a.bind(top);
    a.cmp(X21, X28);
    a.csel(X27, X21, X28, Cond::Lo);
    a.add(X9, X19, (QLinCall::KERN - 8) as u64);
    a.lsl(X10, X27, 3);
    a.add(X9, X9, X10);
    a.ldr(X9, at(X9));
    a.mov(X0, X26);
    a.mov(X1, X24);
    a.mov(X2, X25);
    a.blr(X9);
    if relu2 {
        let rows = a.label();
        a.mov(X10, X25);
        a.mov(X11, X27);
        a.movi(v(7).d2(), 0);
        a.bind(rows);
        a.ldp(q(0), q(1), at(X10));
        for r in 0..2u8 {
            a.shll(v(2).s4(), v(r).h4());
            a.shll(v(3).s4(), v(r).h8());
            for t in 2..4u8 {
                a.fmax(v(t).s4(), v(t).s4(), v(7).s4());
                a.fmul(v(t).s4(), v(t).s4(), v(t).s4());
            }
            a.bfcvtn(v(r).h4(), v(2).s4());
            a.bfcvtn(v(r).h8(), v(3).s4());
        }
        a.stp(q(0), q(1), at(X10));
        a.add(X10, X10, X23);
        a.subs(X11, X11, 1u64);
        a.bne(rows);
    }
    a.madd(X26, X27, X22, X26);
    a.madd(X25, X27, X23, X25);
    a.subs(X21, X21, X27);
    a.bne(top);
    a.bind(exit);
    frame.leave(&mut a);
    a.ret();
    finish(a)
}

// ---------------------------------------------------------------------------------------------------------------
// Small f32 product: C[i][j] = β·C[i][j] + rs[i]·Σ_k A[i·ars + k·aks]·sk[k]·B[k·ldb + j]; m % 4 ==
// 0, n % 16 == 0.

/// `OLALA_NN_PF=<bytes>` (unset or 0 = none): a `prfm pldl1keep` that many bytes ahead in the
/// current row of B at each step of `k` of [`nn`] (the transposed key cache: 128 rows `cap` apart,
/// too many streams for the hardware prefetcher). Loads nothing into a register: same bits.
fn nn_pf() -> Option<i64> {
    std::env::var("OLALA_NN_PF")
        .ok()
        .and_then(|v| v.parse::<i64>().ok())
        .filter(|&v| v > 0 && v % 8 == 0 && v < 32768)
}

/// Default on (M3 Ultra p8064 `--q4` prefill 470.5 → 482.1, 1 run; same bits); `OLALA_NN_A4=0` =
/// the witness.
fn nn_a4() -> bool {
    !std::env::var("OLALA_NN_A4").is_ok_and(|v| v == "0")
}

/// The Q·Kᵀ of the decode (one query tile): [`nn`] with a prefetch `OLALA_NN_PF_DEC` bytes ahead in
/// each row of the transposed key cache (default 128 = the next 128-byte line; 0 = none, the
/// witness). M3 Ultra p8064 `--q4` with `OLALA_NN_PF=128` on every `nn`: decode 61 → 67 tok/s,
/// prefill −1.3 % (1 run): hence the decode only.
pub fn nn_dec(spec: NnSpec) -> Res<Vec<u8>> {
    let pf = std::env::var("OLALA_NN_PF_DEC")
        .ok()
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(128);
    nn_opts(
        spec,
        nn_a4(),
        Some(pf).filter(|&v| v > 0 && v % 8 == 0 && v < 32768),
    )
}

/// `(call: *const NnCall, _)`: the whole product, tiles of 4 rows × 16 columns, `k` in order.
pub fn nn(spec: NnSpec) -> Res<Vec<u8>> {
    nn_opts(spec, nn_a4(), nn_pf())
}

fn nn_opts(spec: NnSpec, a4: bool, pf: Option<i64>) -> Res<Vec<u8>> {
    if spec.b_i8 || spec.cs {
        return Err("olala AArch64 nn: int8 B / column scale (OLALA_KV8) not written".into());
    }
    let bsz: u64 = if spec.b_bf16 { 2 } else { 4 };
    let mut a = Asm::new();
    let frame = crate::jit::arch::aarch64::util::Frame::enter(&mut a, false, &SAVED, true, 0);
    let exit = a.label();
    let ib_loop = a.label();
    let jb_loop = a.label();
    let kloop = a.label();
    a.mov(X19, X0);
    ldx(&mut a, X22, NnCall::M);
    ldx(&mut a, X23, NnCall::N);
    ldx(&mut a, X24, NnCall::K);
    a.cbz(X22, exit);
    a.cbz(X23, exit);
    a.cbz(X24, exit);
    ldx(&mut a, X25, NnCall::ARS);
    a.lsl(X25, X25, 2);
    ldx(&mut a, X26, NnCall::AKS);
    a.lsl(X26, X26, 2);
    ldx(&mut a, X27, NnCall::LDB);
    a.lsl(X27, X27, bsz.trailing_zeros());
    ldx(&mut a, X28, NnCall::LDC);
    a.lsl(X28, X28, 2);
    a.mov_imm(X20, 0);
    a.bind(ib_loop);
    a.mov_imm(X21, 0);
    a.bind(jb_loop);
    let acc = |i: usize, j: usize| (16 + 4 * i + j) as u8;
    for i in 0..4 {
        if spec.acc {
            ldx(&mut a, X6, NnCall::C);
            a.add(X7, X20, i as u64);
            a.madd(X6, X7, X28, X6);
            a.lsl(X8, X21, 2);
            a.add(X6, X6, X8);
            for j in 0..4 {
                a.ldr(q(acc(i, j)), mem(X6, 16 * j as i64));
            }
            continue;
        }
        for j in 0..4 {
            a.movi(v(acc(i, j)).d2(), 0);
        }
    }
    let arows = [X9, X10, X11, X12];
    ldx(&mut a, X9, NnCall::A);
    a.madd(X9, X20, X25, X9);
    for i in 1..4 {
        a.add(arows[i], arows[i - 1], X25);
    }
    ldx(&mut a, X13, NnCall::B);
    a.lsl(X6, X21, bsz.trailing_zeros());
    a.add(X13, X13, X6);
    if spec.sk {
        ldx(&mut a, X14, NnCall::SK);
    }
    a.mov(X5, X24);
    // `OLALA_NN_A4=1`: when A goes along `k` (aks = 1) and `k % 4 = 0`, four steps of `k` per pass
    // with each row of A loaded once as a vector (lanes = the four steps): the same `fmla` on
    // the same accumulators in `k` order.
    let k_done = a.label();
    if a4 && !spec.sk {
        let k4loop = a.label();
        a.cmp(X26, 4u64);
        a.bne(kloop);
        a.tst(X24, 3u64);
        a.bne(kloop);
        a.bind(k4loop);
        for i in 0..4 {
            a.ldr(q(4 + i as u8), post(arows[i], 16));
        }
        for u in 0..4u8 {
            if spec.b_bf16 {
                a.ldr(q(2), at(X13));
                a.ldr(q(3), mem(X13, 16));
                a.shll(v(0).s4(), v(2).h4());
                a.shll(v(1).s4(), v(2).h8());
                a.shll(v(2).s4(), v(3).h4());
                a.shll(v(3).s4(), v(3).h8());
            } else {
                for j in 0..4u8 {
                    a.ldr(q(j), mem(X13, 16 * i64::from(j)));
                }
            }
            if let Some(pf) = pf {
                a.prfm(Prefetch::PLDL1KEEP, mem(X13, pf));
            }
            a.add(X13, X13, X27);
            for i in 0..4 {
                for j in 0..4 {
                    a.fmla(v(acc(i, j)).s4(), v(j as u8).s4(), v(4 + i as u8).s(u));
                }
            }
        }
        a.subs(X5, X5, 4u64);
        a.bne(k4loop);
        a.b(k_done);
    }
    a.bind(kloop);
    if spec.b_bf16 {
        a.ldr(q(4), at(X13));
        a.ldr(q(5), mem(X13, 16));
        a.shll(v(0).s4(), v(4).h4());
        a.shll(v(1).s4(), v(4).h8());
        a.shll(v(2).s4(), v(5).h4());
        a.shll(v(3).s4(), v(5).h8());
    } else {
        for j in 0..4u8 {
            a.ldr(q(j), mem(X13, 16 * i64::from(j)));
        }
    }
    if let Some(pf) = pf {
        a.prfm(Prefetch::PLDL1KEEP, mem(X13, pf));
    }
    a.add(X13, X13, X27);
    if spec.sk {
        a.ldr(s(8), post(X14, 4));
    }
    for i in 0..4 {
        let r = (4 + i) as u8;
        a.ldr(s(r), at(arows[i]));
        a.add(arows[i], arows[i], X26);
        if spec.sk {
            a.fmul(s(r), s(r), s(8));
        }
        for j in 0..4 {
            a.fmla(v(acc(i, j)).s4(), v(j as u8).s4(), v(r).s(0));
        }
    }
    a.subs(X5, X5, 1u64);
    a.bne(kloop);
    a.bind(k_done);
    // Epilogue: row scale, β·C, store.
    for i in 0..4 {
        ldx(&mut a, X6, NnCall::C);
        a.add(X7, X20, i as u64);
        a.madd(X6, X7, X28, X6);
        a.lsl(X8, X21, 2);
        a.add(X6, X6, X8);
        if spec.rs {
            ldx(&mut a, X8, NnCall::RS);
            a.ldr(s(8), idx_scaled(X8, X7));
            a.dup(v(8).s4(), v(8).s(0));
            for j in 0..4 {
                a.fmul(v(acc(i, j)).s4(), v(acc(i, j)).s4(), v(8).s4());
            }
        }
        if spec.beta {
            lds(&mut a, 9, NnCall::BETA);
            for j in 0..4 {
                a.ldr(q(10), mem(X6, 16 * j as i64));
                a.fmla(v(acc(i, j)).s4(), v(10).s4(), v(9).s(0));
            }
        }
        for j in 0..4 {
            a.str(q(acc(i, j)), mem(X6, 16 * j as i64));
        }
    }
    a.add(X21, X21, 16u64);
    a.cmp(X21, X23);
    a.blo(jb_loop);
    a.add(X20, X20, 4u64);
    a.cmp(X20, X22);
    a.blo(ib_loop);
    a.bind(exit);
    frame.leave(&mut a);
    a.ret();
    finish(a)
}

// ---------------------------------------------------------------------------------------------------------------
// Row kernels.

/// `(call: *const EmbedCall, row)`: `x = bf16(x / max(bf16(‖x‖), 1e-12))` in place.
pub fn embed_norm() -> Res<Vec<u8>> {
    let mut a = Asm::new();
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X21, EmbedCall::D);
    ldx(&mut a, X9, EmbedCall::X);
    a.lsl(X10, X21, 1);
    a.madd(X9, X20, X10, X9);
    a.movi(v(16).d2(), 0);
    a.mov(X10, X9);
    a.mov(X11, X21);
    let l1 = a.label();
    a.bind(l1);
    ldbf(&mut a, 17, post(X10, 2));
    a.fmadd(s(16), s(17), s(17), s(16));
    a.subs(X11, X11, 1u64);
    a.bne(l1);
    a.fsqrt(s(16), s(16));
    rbf(&mut a, 16);
    fconst(&mut a, 18, 1e-12);
    rbf(&mut a, 18);
    a.fmax(s(16), s(16), s(18));
    a.mov(X11, X21);
    let l2 = a.label();
    a.bind(l2);
    ldbf(&mut a, 17, at(X9));
    a.fdiv(s(17), s(17), s(16));
    stbf(&mut a, 17, post(X9, 2));
    a.subs(X11, X11, 1u64);
    a.bne(l2);
    f.leave(&mut a);
    a.ret();
    finish(a)
}

/// Emit `s(dst) = bf16(g)` or `bf16(g + g2)` from the cursors x10 (g) and x11 (g2, if `two`),
/// advancing them.
fn load_g(a: &mut Asm, dst: u8, two: bool) {
    ldbf(a, dst, post(X10, 2));
    if two {
        ldbf(a, 6, post(X11, 2));
        a.fadd(s(dst), s(dst), s(6));
        rbf(a, dst);
    }
}

/// `(call: *const GeoCall, row)`: the geodesic residual of OLALA.md §2.3 with the HF module's bf16
/// rounding points (squares and products rounded before their f32 sums, the sums, `c`, `t`, `u`,
/// `R`, `u·R` rounded), θ and the final combination in f32, x updated in place. `g2` non-null: the
/// branch is `bf16(g + g2)`.
pub fn geodesic(two: bool) -> Res<Vec<u8>> {
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X21, GeoCall::D);
    a.lsl(X22, X21, 1);
    ldx(&mut a, X23, GeoCall::X);
    a.madd(X23, X20, X22, X23);
    ldx(&mut a, X24, GeoCall::G);
    a.madd(X24, X20, X22, X24);
    if two {
        ldx(&mut a, X25, GeoCall::G2);
        a.madd(X25, X20, X22, X25);
    }
    let rewind = |a: &mut Asm| {
        a.mov(X9, X23);
        a.mov(X10, X24);
        if two {
            a.mov(X11, X25);
        }
        a.mov(X12, X21);
    };
    // Pass 1: nx2 = Σ bf16(x²), dot = Σ bf16(x·g), xx = Σ x².
    a.movi(v(16).d2(), 0);
    a.movi(v(17).d2(), 0);
    a.movi(v(18).d2(), 0);
    rewind(&mut a);
    let p1 = a.label();
    a.bind(p1);
    ldbf(&mut a, 24, post(X9, 2));
    load_g(&mut a, 25, two);
    a.fmul(s(26), s(24), s(24));
    a.fadd(s(18), s(18), s(26));
    rbf(&mut a, 26);
    a.fadd(s(16), s(16), s(26));
    a.fmul(s(26), s(24), s(25));
    rbf(&mut a, 26);
    a.fadd(s(17), s(17), s(26));
    a.subs(X12, X12, 1u64);
    a.bne(p1);
    rbf(&mut a, 16);
    fconst(&mut a, 26, 1e-12);
    rbf(&mut a, 26);
    a.fmax(s(16), s(16), s(26));
    rbf(&mut a, 17);
    a.fdiv(s(19), s(17), s(16));
    rbf(&mut a, 19); // c
    a.fsqrt(s(20), s(18));
    rbf(&mut a, 20);
    fconst(&mut a, 26, 1e-6);
    rbf(&mut a, 26);
    a.fmax(s(20), s(20), s(26)); // Rs
                                 // Pass 2: τ² = Σ t², t = bf16(g − bf16(c·x)).
    let tangent = |a: &mut Asm| {
        ldbf(a, 24, post(X9, 2));
        load_g(a, 25, two);
        a.fmul(s(26), s(19), s(24));
        rbf(a, 26);
        a.fsub(s(26), s(25), s(26));
        rbf(a, 26);
    };
    a.movi(v(21).d2(), 0);
    rewind(&mut a);
    let p2 = a.label();
    a.bind(p2);
    tangent(&mut a);
    a.fmadd(s(21), s(26), s(26), s(21));
    a.subs(X12, X12, 1u64);
    a.bne(p2);
    a.fsqrt(s(21), s(21));
    rbf(&mut a, 21);
    fconst(&mut a, 26, 1e-8);
    rbf(&mut a, 26);
    a.fmax(s(21), s(21), s(26)); // τs
                                 // θ = min(bf16(min(bf16(τs/Rs), π/4)), …) then (θ·scale + bias)/(l + 1), min π/4, in f32.
    a.fdiv(s(0), s(21), s(20));
    rbf(&mut a, 0);
    lds(&mut a, 1, GeoCall::CLAMP);
    a.fmin(s(0), s(0), s(1));
    rbf(&mut a, 0);
    lds(&mut a, 2, GeoCall::SCALE);
    a.fmul(s(0), s(0), s(2));
    lds(&mut a, 2, GeoCall::BIAS);
    a.fadd(s(0), s(0), s(2));
    lds(&mut a, 2, GeoCall::LAYER1);
    a.fdiv(s(0), s(0), s(2));
    a.fmin(s(0), s(0), s(1));
    subs.sincos(&mut a);
    a.fmov(s(22), s(0));
    a.fmov(s(23), s(1));
    // Pass 3: out = bf16(x·cos θ + bf16(bf16(t/τs)·Rs)·sin θ).
    rewind(&mut a);
    let p3 = a.label();
    a.bind(p3);
    tangent(&mut a);
    a.fdiv(s(26), s(26), s(21));
    rbf(&mut a, 26);
    a.fmul(s(26), s(26), s(20));
    rbf(&mut a, 26);
    a.fmul(s(27), s(24), s(23));
    a.fmul(s(26), s(26), s(22));
    a.fadd(s(27), s(27), s(26));
    a.sub(X13, X9, 2u64);
    stbf(&mut a, 27, at(X13));
    a.subs(X12, X12, 1u64);
    a.bne(p3);
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

/// Emit the zero-centred RMSNorm of `len` bf16 values at x9 with the bf16 weights at x10 into bf16
/// at x11: `bf16(bf16(x·r)·bf16(1 + w))`, `r = 1/sqrt(Σx²/len + eps)` in f32; `eps` in s31.
/// Clobbers x12, x13, s24..s27.
fn emit_rms_bf16(a: &mut Asm, len: usize, src_f32: bool) {
    a.movi(v(24).d2(), 0);
    a.mov(X13, X9);
    a.mov_imm(X12, len as u64);
    let l1 = a.label();
    a.bind(l1);
    if src_f32 {
        a.ldr(s(25), post(X13, 4));
    } else {
        ldbf(a, 25, post(X13, 2));
    }
    a.fmadd(s(24), s(25), s(25), s(24));
    a.subs(X12, X12, 1u64);
    a.bne(l1);
    fconst(a, 25, len as f32);
    a.fdiv(s(24), s(24), s(25));
    a.fadd(s(24), s(24), s(31));
    a.fsqrt(s(24), s(24));
    a.fmov_imm(s(25), 1.0);
    a.fdiv(s(24), s(25), s(24));
    a.mov(X13, X9);
    a.mov_imm(X12, len as u64);
    let l2 = a.label();
    a.bind(l2);
    if src_f32 {
        a.ldr(s(26), post(X13, 4));
    } else {
        ldbf(a, 26, post(X13, 2));
    }
    a.fmul(s(26), s(26), s(24));
    rbf(a, 26);
    ldbf(a, 27, post(X10, 2));
    a.fmov_imm(s(25), 1.0);
    a.fadd(s(27), s(27), s(25));
    rbf(a, 27);
    a.fmul(s(26), s(26), s(27));
    stbf(a, 26, post(X11, 2));
    a.subs(X12, X12, 1u64);
    a.bne(l2);
}

/// `(call: *const RmsCall, task = token·per_token + i)`: sub-row `i` of a token (`len` bf16 values
/// at `x + token·x_stride + i·len`), weight `w0` for `i < half` else `w1`, into `out +
/// token·out_stride + i·len`.
pub fn rms(len: usize) -> Res<Vec<u8>> {
    let mut a = Asm::new();
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X21, RmsCall::PER_TOKEN);
    a.udiv(X22, X20, X21);
    a.msub(X23, X22, X21, X20); // i
    ldx(&mut a, X9, RmsCall::X);
    ldx(&mut a, X12, RmsCall::X_STRIDE);
    a.lsl(X12, X12, 1);
    a.madd(X9, X22, X12, X9);
    ldx(&mut a, X11, RmsCall::OUT);
    ldx(&mut a, X12, RmsCall::OUT_STRIDE);
    a.lsl(X12, X12, 1);
    a.madd(X11, X22, X12, X11);
    a.mov_imm(X12, (2 * len) as u64);
    a.madd(X9, X23, X12, X9);
    a.madd(X11, X23, X12, X11);
    ldx(&mut a, X10, RmsCall::W0);
    ldx(&mut a, X12, RmsCall::HALF);
    a.cmp(X23, X12);
    ldx(&mut a, X12, RmsCall::W1);
    a.csel(X10, X10, X12, Cond::Lo);
    lds(&mut a, 31, RmsCall::EPS);
    emit_rms_bf16(&mut a, len, false);
    f.leave(&mut a);
    a.ret();
    finish(a)
}

// ---------------------------------------------------------------------------------------------------------------
// Mamba-3 MIMO, block form (OLALA.md §2.4).

/// `(call: *const MPrepCall, head j)`: for each token of the block in order, dt, the log-decay
/// `a·dt` (cumulated into L), γ = σ(trap)·dt, δ = (1 − σ(trap))·dt, the head's angles (`θ +=
/// π·tanh(ang)·dt`, wrapped to [−π, π]), `k_r = rot(Bn_r + B_bias)`, `q_r = rot(Cn_r + C_bias)` (k
/// transposed into `Kt[n][e]`, `e = R·(t + 1) + r`; the carried k' in `e < R`), `v_r = x·mimo_x` (V
/// rows, the carried v' first). Then the row scales `exp(L_t)`, the state weights `c_e` and decay
/// `exp(L_{T−1})`, zero padding up to E, and the new carry (last k, v).
pub fn m_prep(g: MGeom) -> Res<Vec<u8>> {
    let fits = g.r == 4 && g.angles % 4 == 0 && g.n % 4 == 0 && g.p % 4 == 0 && 2 * g.angles <= g.n;
    m_prep_l(g, if fits { mvec() } else { 0 })
}

/// `m_prep` at level `lvl` of `OLALA_MVEC` (same bits at every level): ≥ 2 the angles four at a
/// time ([`m_prep_angles_v`]), ≥ 3 also the rank loops ([`m_prep_ranks_v`]).
pub fn m_prep_l(g: MGeom, lvl: u32) -> Res<Vec<u8>> {
    let MGeom {
        p,
        n,
        r,
        angles,
        emax,
        ..
    } = g;
    let lay = g.layout();
    let per_head = 2 * p + 3;
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    // locals: cos[angles], sin[angles], then (level 3) the tile of the token's keys [R][N], then 16
    // bytes for vexp4
    let f = scalar_enter(&mut a, 8 * angles + 4 * r * n + 16);
    ldx(&mut a, X0, MPrepCall::TABLES);
    ldx(&mut a, X22, MPrepCall::WS);
    ldx(&mut a, X9, MPrepCall::WS_STRIDE);
    a.madd(X22, X20, X9, X22);
    ldx(&mut a, X23, MPrepCall::THETA);
    madd_c(&mut a, X23, X20, (4 * angles) as u64, X23);
    ldx(&mut a, X28, MPrepCall::T);
    // E = round16((T + 1)·R) into x27.
    a.add(X27, X28, 1u64);
    mul_c(&mut a, X27, X27, r as u64);
    a.add(X27, X27, 15u64);
    a.and(X27, X27, !15u64);
    let ws = |a: &mut Asm, rd: R, off: usize| add_c(a, rd, X22, (4 * off) as i64);
    // Carry rows: Kt[nn][rr] = kcar[j][rr][nn], V[rr][pp] = vcar[j][rr][pp].
    ldx(&mut a, X9, MPrepCall::KCAR);
    madd_c(&mut a, X9, X20, (4 * r * n) as u64, X9);
    ws(&mut a, X10, lay.kt);
    for rr in 0..r {
        a.mov_imm(X12, n as u64);
        add_c(&mut a, X11, X10, (4 * rr) as i64);
        let l = a.label();
        a.bind(l);
        a.ldr(s(24), post(X9, 4));
        a.str(s(24), at(X11));
        add_c(&mut a, X11, X11, (4 * emax) as i64);
        a.subs(X12, X12, 1u64);
        a.bne(l);
    }
    ldx(&mut a, X9, MPrepCall::VCAR);
    madd_c(&mut a, X9, X20, (4 * r * p) as u64, X9);
    ws(&mut a, X10, lay.v);
    a.mov_imm(X12, (r * p) as u64);
    let lv = a.label();
    a.bind(lv);
    a.ldr(s(24), post(X9, 4));
    a.str(s(24), post(X10, 4));
    a.subs(X12, X12, 1u64);
    a.bne(lv);
    // Padding: columns e in (T+1)R..E of Kt, rows of V, entries of cvec.
    a.add(X9, X28, 1u64);
    mul_c(&mut a, X9, X9, r as u64); // first pad e
    let pad_done = a.label();
    let pad = a.label();
    a.cmp(X9, X27);
    a.bhs(pad_done);
    a.bind(pad);
    ws(&mut a, X10, lay.kt);
    a.add(X10, X10, X9.lsl(2));
    a.mov_imm(X12, n as u64);
    let lk = a.label();
    a.bind(lk);
    a.str(WZR, at(X10));
    add_c(&mut a, X10, X10, (4 * emax) as i64);
    a.subs(X12, X12, 1u64);
    a.bne(lk);
    ws(&mut a, X10, lay.v);
    madd_c(&mut a, X10, X9, (4 * p) as u64, X10);
    a.mov_imm(X12, p as u64);
    let lp = a.label();
    a.bind(lp);
    a.str(WZR, post(X10, 4));
    a.subs(X12, X12, 1u64);
    a.bne(lp);
    ws(&mut a, X10, lay.cvec);
    a.str(WZR, idx_scaled(X10, X9));
    a.add(X9, X9, 1u64);
    a.cmp(X9, X27);
    a.blo(pad);
    a.bind(pad_done);
    // Tokens.
    a.movi(v(16).d2(), 0); // L
    a.mov_imm(X21, 0);
    let tok = a.label();
    let tok_done = a.label();
    a.cbz(X28, tok_done);
    a.bind(tok);
    // urow = u + t·ldu·2 + j·per_head·2 → x24
    ldx(&mut a, X24, MPrepCall::U);
    ldx(&mut a, X9, MPrepCall::LDU);
    a.mul(X9, X9, X21);
    a.add(X24, X24, X9.lsl(1));
    madd_c(&mut a, X24, X20, (2 * per_head) as u64, X24);
    // dt
    ldbf(&mut a, 0, mem(X24, (2 * 2 * p) as i64));
    ldx(&mut a, X9, MPrepCall::DT_BIAS);
    a.ldr(s(1), idx_scaled(X9, X20));
    a.fadd(s(0), s(0), s(1));
    subs.softplus(&mut a);
    a.fmov(s(17), s(0)); // dt
                         // a = min(−softplus(A_raw), −1e-4); L += a·dt
    ldbf(&mut a, 0, mem(X24, (2 * (2 * p + 1)) as i64));
    subs.softplus(&mut a);
    a.fneg(s(0), s(0));
    fconst(&mut a, 1, -1e-4);
    a.fmin(s(0), s(0), s(1));
    a.fmul(s(0), s(0), s(17));
    a.fadd(s(16), s(16), s(0));
    ws(&mut a, X9, lay.l);
    a.str(s(16), idx_scaled(X9, X21));
    // trap
    ldbf(&mut a, 0, mem(X24, (2 * (2 * p + 2)) as i64));
    subs.sigmoid(&mut a);
    a.fmul(s(1), s(0), s(17));
    ws(&mut a, X9, lay.gam);
    a.str(s(1), idx_scaled(X9, X21));
    a.fmov_imm(s(1), 1.0);
    a.fsub(s(0), s(1), s(0));
    a.fmul(s(0), s(0), s(17));
    ws(&mut a, X9, lay.del);
    a.str(s(0), idx_scaled(X9, X21));
    // angles: θ_i += π·tanh(ang_i)·dt, wrapped; cos/sin to the locals.
    if lvl >= 2 {
        m_prep_angles_v(&mut a, &mut subs, angles, n);
    } else {
        ldx(&mut a, X25, MPrepCall::ANG);
        ldx(&mut a, X9, MPrepCall::LDA);
        a.mul(X9, X9, X21);
        a.add(X25, X25, X9.lsl(1));
        a.mov_imm(X26, 0);
        let ang = a.label();
        a.bind(ang);
        a.ldrh(W16, idx_scaled(X25, X26));
        a.lsl(W16, W16, 16);
        a.fmov_from_gp(s(0), W16);
        subs.tanh(&mut a);
        fconst(&mut a, 1, std::f32::consts::PI);
        a.fmul(s(0), s(0), s(1));
        a.fmul(s(0), s(0), s(17));
        a.ldr(s(1), idx_scaled(X23, X26));
        a.fadd(s(0), s(1), s(0));
        // wrap: θ −= 2π·round(θ/2π)
        fconst(&mut a, 2, std::f32::consts::TAU);
        a.fdiv(s(3), s(0), s(2));
        a.frintn(s(3), s(3));
        a.fmsub(s(0), s(3), s(2), s(0));
        a.str(s(0), idx_scaled(X23, X26));
        subs.sincos(&mut a);
        a.lsl(X9, X26, 2);
        a.add(X9, SP, X9);
        a.str(s(1), at(X9)); // cos
        add_c(&mut a, X9, X9, (4 * angles) as i64);
        a.str(s(0), at(X9)); // sin
        a.add(X26, X26, 1u64);
        a.cmp(X26, angles as u64);
        a.blo(ang);
    }
    if lvl >= 3 {
        m_prep_ranks_v(&mut a, g, &lay);
    } else {
        // ranks
        for rr in 0..r {
            // e = R(t+1) + rr → x26; Kt column base x10 = kt + e·4; Q row x11 = q + (tR + rr)·n·4
            a.add(X26, X21, 1u64);
            mul_c(&mut a, X26, X26, r as u64);
            a.add(X26, X26, rr as u64);
            ws(&mut a, X10, lay.kt);
            a.add(X10, X10, X26.lsl(2));
            mul_c(&mut a, X11, X21, r as u64);
            a.add(X11, X11, rr as u64);
            mul_c(&mut a, X11, X11, (4 * n) as u64);
            ws(&mut a, X12, lay.q);
            a.add(X11, X11, X12);
            // B row x13, C row x14 (normalised, bf16)
            ldx(&mut a, X13, MPrepCall::DYN);
            ldx(&mut a, X9, MPrepCall::LDD);
            a.mul(X9, X9, X21);
            a.add(X13, X13, X9.lsl(1));
            add_c(&mut a, X13, X13, (2 * rr * n) as i64);
            add_c(&mut a, X14, X13, (2 * r * n) as i64);
            // biases x15 (B), x4 (C): + ((j·R + rr)·N)·4
            ldx(&mut a, X15, MPrepCall::B_BIAS);
            ldx(&mut a, X4, MPrepCall::C_BIAS);
            mul_c(&mut a, X9, X20, (4 * r * n) as u64);
            add_c(&mut a, X9, X9, (4 * rr * n) as i64);
            a.add(X15, X15, X9);
            a.add(X4, X4, X9);
            a.mov(X5, X10);
            a.mov_imm(X12, n as u64);
            let ln = a.label();
            a.bind(ln);
            ldbf(&mut a, 24, post(X13, 2));
            a.ldr(s(25), post(X15, 4));
            a.fadd(s(24), s(24), s(25));
            a.str(s(24), at(X5));
            add_c(&mut a, X5, X5, (4 * emax) as i64);
            ldbf(&mut a, 24, post(X14, 2));
            a.ldr(s(25), post(X4, 4));
            a.fadd(s(24), s(24), s(25));
            a.str(s(24), post(X11, 4));
            a.subs(X12, X12, 1u64);
            a.bne(ln);
            sub_c(&mut a, X11, X11, (4 * n) as i64);
            // rotate pairs (i, i + n/2), i < angles
            for i in 0..angles {
                let (cos_off, sin_off) = ((4 * i) as i64, (4 * (angles + i)) as i64);
                a.ldr(s(26), mem(SP, cos_off));
                a.ldr(s(27), mem(SP, sin_off));
                for (base, stride) in [(X10, 4 * emax), (X11, 4)] {
                    add_c(&mut a, X5, base, (stride * i) as i64);
                    add_c(&mut a, X6, base, (stride * (i + n / 2)) as i64);
                    a.ldr(s(24), at(X5));
                    a.ldr(s(25), at(X6));
                    a.fmul(s(28), s(24), s(26));
                    a.fmul(s(29), s(25), s(27));
                    a.fsub(s(28), s(28), s(29));
                    a.fmul(s(29), s(24), s(27));
                    a.fmul(s(30), s(25), s(26));
                    a.fadd(s(29), s(29), s(30));
                    a.str(s(28), at(X5));
                    a.str(s(29), at(X6));
                }
            }
            // v: V[e][pp] = x[pp]·mimo_x[j][rr][pp]
            ws(&mut a, X10, lay.v);
            madd_c(&mut a, X10, X26, (4 * p) as u64, X10);
            add_c(&mut a, X13, X24, (2 * p) as i64);
            ldx(&mut a, X14, MPrepCall::MIMO_X);
            mul_c(&mut a, X9, X20, (4 * r * p) as u64);
            add_c(&mut a, X9, X9, (4 * rr * p) as i64);
            a.add(X14, X14, X9);
            a.mov_imm(X12, p as u64);
            let lx = a.label();
            a.bind(lx);
            ldbf(&mut a, 24, post(X13, 2));
            a.ldr(s(25), post(X14, 4));
            a.fmul(s(24), s(24), s(25));
            a.str(s(24), post(X10, 4));
            a.subs(X12, X12, 1u64);
            a.bne(lx);
        }
    }
    a.add(X21, X21, 1u64);
    a.cmp(X21, X28);
    a.blo(tok);
    a.bind(tok_done);
    // Scales: rs[tR + rr] = exp(L_t); sdecay = exp(L_{T−1}); cvec.
    a.mov_imm(X21, 0);
    let ls = a.label();
    a.bind(ls);
    ws(&mut a, X9, lay.l);
    a.ldr(s(0), idx_scaled(X9, X21));
    subs.exp(&mut a);
    ws(&mut a, X9, lay.rs);
    mul_c(&mut a, X10, X21, (4 * r) as u64);
    a.add(X9, X9, X10);
    for rr in 0..r {
        a.str(s(0), mem(X9, (4 * rr) as i64));
    }
    a.add(X21, X21, 1u64);
    a.cmp(X21, X28);
    a.blo(ls);
    ws(&mut a, X9, lay.l);
    a.sub(X10, X28, 1u64);
    a.ldr(s(18), idx_scaled(X9, X10)); // L_{T−1}
    a.fmov(s(0), s(18));
    subs.exp(&mut a);
    ws(&mut a, X9, lay.sdecay);
    a.str(s(0), at(X9));
    // carry e < R: exp(L_{T−1})·δ_0
    ws(&mut a, X9, lay.del);
    a.ldr(s(1), at(X9));
    a.fmul(s(0), s(0), s(1));
    ws(&mut a, X9, lay.cvec);
    for rr in 0..r {
        a.str(s(0), mem(X9, (4 * rr) as i64));
    }
    // s ≥ 0: exp(L_{T−1} − L_s)·(γ_s + [s < T−1]·δ_{s+1})
    a.mov_imm(X21, 0);
    let lc = a.label();
    a.bind(lc);
    ws(&mut a, X9, lay.l);
    a.ldr(s(0), idx_scaled(X9, X21));
    a.fsub(s(0), s(18), s(0));
    subs.exp(&mut a);
    ws(&mut a, X9, lay.gam);
    a.ldr(s(1), idx_scaled(X9, X21));
    a.add(X10, X21, 1u64);
    let last = a.label();
    a.cmp(X10, X28);
    a.bhs(last);
    ws(&mut a, X9, lay.del);
    a.ldr(s(2), idx_scaled(X9, X10));
    a.fadd(s(1), s(1), s(2));
    a.bind(last);
    a.fmul(s(0), s(0), s(1));
    ws(&mut a, X9, lay.cvec);
    mul_c(&mut a, X11, X10, (4 * r) as u64);
    a.add(X9, X9, X11);
    for rr in 0..r {
        a.str(s(0), mem(X9, (4 * rr) as i64));
    }
    a.add(X21, X21, 1u64);
    a.cmp(X21, X28);
    a.blo(lc);
    // New carry: kcar[j][rr][nn] = Kt[nn][R·T + rr], vcar[j][rr][·] = V[R·T + rr][·].
    mul_c(&mut a, X26, X28, r as u64);
    ldx(&mut a, X9, MPrepCall::KCAR);
    madd_c(&mut a, X9, X20, (4 * r * n) as u64, X9);
    for rr in 0..r {
        ws(&mut a, X10, lay.kt);
        a.add(X10, X10, X26.lsl(2));
        add_c(&mut a, X10, X10, (4 * rr) as i64);
        a.mov_imm(X12, n as u64);
        let l = a.label();
        a.bind(l);
        a.ldr(s(24), at(X10));
        a.str(s(24), post(X9, 4));
        add_c(&mut a, X10, X10, (4 * emax) as i64);
        a.subs(X12, X12, 1u64);
        a.bne(l);
    }
    ldx(&mut a, X9, MPrepCall::VCAR);
    madd_c(&mut a, X9, X20, (4 * r * p) as u64, X9);
    ws(&mut a, X10, lay.v);
    madd_c(&mut a, X10, X26, (4 * p) as u64, X10);
    a.mov_imm(X12, (r * p) as u64);
    let lv2 = a.label();
    a.bind(lv2);
    a.ldr(s(24), post(X10, 4));
    a.str(s(24), post(X9, 4));
    a.subs(X12, X12, 1u64);
    a.bne(lv2);
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

/// `(call: *const MWeightsCall, head j)`: `G[tR + r][sR + r'] ·= exp(L_t − L_{s−1})·([s ≥
/// 1]·γ_{s−1} + [s − 1 < t]·δ_s)` for the column block `s` (0 = the carry, `L_{−1} = 0`), zero
/// above the diagonal and in the padding.
pub fn m_weights(g: MGeom) -> Res<Vec<u8>> {
    let MGeom { r, emax, .. } = g;
    let lay = g.layout();
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X0, MWeightsCall::TABLES);
    ldx(&mut a, X22, MWeightsCall::WS);
    ldx(&mut a, X9, MWeightsCall::WS_STRIDE);
    a.madd(X22, X20, X9, X22);
    ldx(&mut a, X28, MWeightsCall::T);
    a.add(X27, X28, 1u64);
    mul_c(&mut a, X27, X27, r as u64);
    a.add(X27, X27, 15u64);
    a.and(X27, X27, !15u64);
    mov_c(&mut a, X9, r as u64);
    a.udiv(X27, X27, X9); // column blocks
    let ws = |a: &mut Asm, rd: R, off: usize| add_c(a, rd, X22, (4 * off) as i64);
    a.mov_imm(X21, 0); // t
    let lt = a.label();
    let ls = a.label();
    let zero = a.label();
    let apply = a.label();
    a.bind(lt);
    a.mov_imm(X23, 0); // column block sb
    a.bind(ls);
    // valid: sb ≤ t + 1 and sb ≤ T
    a.add(X9, X21, 1u64);
    a.cmp(X23, X9);
    a.bhi(zero);
    a.cmp(X23, X28);
    a.bhi(zero);
    ws(&mut a, X9, lay.l);
    a.ldr(s(0), idx_scaled(X9, X21));
    a.movi(v(1).d2(), 0);
    let carry = a.label();
    a.cbz(X23, carry);
    a.sub(X10, X23, 1u64);
    a.ldr(s(1), idx_scaled(X9, X10));
    a.bind(carry);
    a.fsub(s(0), s(0), s(1));
    subs.exp(&mut a);
    a.movi(v(17).d2(), 0);
    let no_gam = a.label();
    a.cbz(X23, no_gam);
    ws(&mut a, X9, lay.gam);
    a.sub(X10, X23, 1u64);
    a.ldr(s(17), idx_scaled(X9, X10));
    a.bind(no_gam);
    let no_del = a.label();
    a.cmp(X23, X21);
    a.bhi(no_del); // s − 1 < t  ⇔  sb ≤ t
    ws(&mut a, X9, lay.del);
    a.ldr(s(1), idx_scaled(X9, X23));
    a.fadd(s(17), s(17), s(1));
    a.bind(no_del);
    a.fmul(s(16), s(0), s(17));
    a.b(apply);
    a.bind(zero);
    a.movi(v(16).d2(), 0);
    a.bind(apply);
    // rows tR..tR+R−1, columns sb·R..sb·R+R−1
    ws(&mut a, X9, lay.g);
    mul_c(&mut a, X10, X21, (4 * r * emax) as u64);
    a.add(X9, X9, X10);
    mul_c(&mut a, X10, X23, (4 * r) as u64);
    a.add(X9, X9, X10);
    for rr in 0..r {
        for c in 0..r {
            let off = (4 * (rr * emax + c)) as i64;
            a.ldr(s(24), mem(X9, off));
            a.fmul(s(24), s(24), s(16));
            a.str(s(24), mem(X9, off));
        }
    }
    a.add(X23, X23, 1u64);
    a.cmp(X23, X27);
    a.blo(ls);
    a.add(X21, X21, 1u64);
    a.cmp(X21, X28);
    a.blo(lt);
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

/// `(call: *const MOutCall, head j)`: `y[t][jP + p] = bf16(Σ_r mimo_o[j][r][p]·(O[tR + r][p] +
/// D_j·V[R(t+1) + r][p]) ·silu(z[p]·mimo_z[j][r][p]))`.
pub fn m_out(g: MGeom) -> Res<Vec<u8>> {
    if mvec() >= 1 && g.p % 4 == 0 {
        return m_out_v(g);
    }
    m_out_s(g)
}

/// `OLALA_MVEC` at load, same bits at every level: 0 = the scalar `m_out` and `m_prep` (the
/// witnesses), 1 = [`m_out_v`], 2 = + the angles of `m_prep` four at a time, 3 (default) = + its
/// rank loops. All levels bit for bit against 0 (`vec_tests`); M3 Ultra 16 threads `--q4` pp512
/// 577.6 (1) → 610.8 (3), 2026-11-20.
pub fn mvec() -> u32 {
    std::env::var("OLALA_MVEC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
}

fn dupd(a: &mut Asm, vr: u8, x: f64) {
    a.mov_imm(X16, x.to_bits());
    a.dup_gp(v(vr).d2(), X16);
}
fn dupf(a: &mut Asm, vr: u8, x: f32) {
    a.mov_imm(W16, u64::from(x.to_bits()));
    a.dup_gp(v(vr).s4(), W16);
}

/// The angle loop of `m_prep` four angles at a time, the scalar loop's operations lane by lane:
/// `tanh` (through [`vexp4`]; the sign by `fcmlt #0`, as the scalar `fcsel mi`), `θ + π·tanh·dt`,
/// the wrap (`fdiv`, `frintn`, `fmls` for its `fmsub`), then [`sincos_body`] in f64 lanes (the
/// quadrant by masks). In: x21 the token, x23 θ of the head, s17 dt, x0 the tables. cos and sin
/// into the locals at sp (the exp scratch after the key tile of R = 4 rows of `n`). Clobbers
/// v0..v7, v18..v31, x9, x16, x25, x26.
fn m_prep_angles_v(a: &mut Asm, subs: &mut Subs, angles: usize, n: usize) {
    vexp_consts(a);
    dupf(a, 20, 1.0);
    dupf(a, 21, std::f32::consts::PI);
    dupf(a, 22, std::f32::consts::TAU);
    a.dup(v(23).s4(), v(17).s(0));
    ldx(a, X25, MPrepCall::ANG);
    ldx(a, X9, MPrepCall::LDA);
    a.mul(X9, X9, X21);
    a.add(X25, X25, X9.lsl(1));
    a.mov_imm(X26, 0);
    let ang = a.label();
    a.bind(ang);
    a.ldr(d(0), post(X25, 8));
    a.shll(v(0).s4(), v(0).h4());
    a.mov_v(v(7).b16(), v(0).b16());
    a.fabs(v(0).s4(), v(0).s4());
    a.fadd(v(0).s4(), v(0).s4(), v(0).s4());
    a.fneg(v(0).s4(), v(0).s4());
    vexp4(a, subs, (8 * angles + 4 * 4 * n) as i64);
    a.fsub(v(1).s4(), v(20).s4(), v(0).s4());
    a.fadd(v(0).s4(), v(20).s4(), v(0).s4());
    a.fdiv(v(0).s4(), v(1).s4(), v(0).s4());
    a.fneg(v(1).s4(), v(0).s4());
    a.fcmlt_zero(v(2).s4(), v(7).s4());
    a.bsl(v(2).b16(), v(1).b16(), v(0).b16()); // tanh
    a.fmul(v(2).s4(), v(2).s4(), v(21).s4());
    a.fmul(v(2).s4(), v(2).s4(), v(23).s4());
    a.add(X9, X23, X26.lsl(4));
    a.ldr(q(3), at(X9));
    a.fadd(v(2).s4(), v(3).s4(), v(2).s4());
    a.fdiv(v(3).s4(), v(2).s4(), v(22).s4());
    a.frintn(v(3).s4(), v(3).s4());
    a.fmls(v(2).s4(), v(3).s4(), v(22).s4());
    a.str(q(2), at(X9));
    // sincos of v2, two lanes at a time in f64.
    let hi = f64::from_bits(std::f64::consts::FRAC_PI_2.to_bits() & !((1u64 << 20) - 1));
    let lo = std::f64::consts::FRAC_PI_2 - hi;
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
    for half in 0..2u8 {
        a.fcvtl(v(3).d2(), if half == 0 { v(2).s2() } else { v(2).s4() });
        dupd(a, 4, std::f64::consts::FRAC_2_PI);
        a.fmul(v(4).d2(), v(3).d2(), v(4).d2());
        a.frintn(v(4).d2(), v(4).d2());
        a.fcvtzs(v(5).d2(), v(4).d2()); // k
        a.mov_v(v(6).b16(), v(3).b16());
        dupd(a, 0, hi);
        a.fmls(v(6).d2(), v(4).d2(), v(0).d2());
        dupd(a, 0, lo);
        a.fmls(v(6).d2(), v(4).d2(), v(0).d2()); // r
        a.fmul(v(1).d2(), v(6).d2(), v(6).d2()); // r²
                                                 // sin: p = S6; p = p·r² + c (fused) down to S1; then p·r²·r + r.
        let (mut pr, mut tr) = (18u8, 0u8);
        dupd(a, pr, sc[5]);
        for &c in sc[..5].iter().rev() {
            dupd(a, tr, c);
            a.fmla(v(tr).d2(), v(pr).d2(), v(1).d2());
            std::mem::swap(&mut pr, &mut tr);
        }
        a.fmul(v(pr).d2(), v(pr).d2(), v(1).d2());
        a.fmul(v(pr).d2(), v(pr).d2(), v(6).d2());
        a.fadd(v(19).d2(), v(pr).d2(), v(6).d2()); // sin r → v19
        let (mut pc, mut tc) = (18u8, 0u8);
        dupd(a, pc, cc[6]);
        for &c in cc[..6].iter().rev() {
            dupd(a, tc, c);
            a.fmla(v(tc).d2(), v(pc).d2(), v(1).d2());
            std::mem::swap(&mut pc, &mut tc);
        }
        dupd(a, tc, 1.0);
        a.fmla(v(tc).d2(), v(pc).d2(), v(1).d2()); // cos r → v(tc)
        let cr = tc;
        let other = if cr == 0 { 18u8 } else { 0u8 };
        // Quadrant: odd k swaps; sin negated for k & 2, cos for (k ^ k >> 1) & 1.
        a.shl(v(3).d2(), v(5).d2(), 63);
        a.sshr(v(3).d2(), v(3).d2(), 63); // odd mask
        a.mov_v(v(4).b16(), v(3).b16());
        a.bsl(v(3).b16(), v(cr).b16(), v(19).b16()); // sin'
        a.bsl(v(4).b16(), v(19).b16(), v(cr).b16()); // cos'
        a.shl(v(other).d2(), v(5).d2(), 62);
        a.ushr(v(other).d2(), v(other).d2(), 63);
        a.shl(v(other).d2(), v(other).d2(), 63);
        a.eor_v(v(3).b16(), v(3).b16(), v(other).b16());
        a.ushr(v(other).d2(), v(5).d2(), 1);
        a.eor_v(v(other).b16(), v(other).b16(), v(5).b16());
        a.shl(v(other).d2(), v(other).d2(), 63);
        a.eor_v(v(4).b16(), v(4).b16(), v(other).b16());
        a.fcvtn(v(3).s2(), v(3).d2());
        a.fcvtn(v(4).s2(), v(4).d2());
        a.lsl(X9, X26, 4);
        a.add(X9, SP, X9);
        a.str(d(4), mem(X9, (8 * half) as i64)); // cos
        add_c(a, X9, X9, (4 * angles) as i64);
        a.str(d(3), mem(X9, (8 * half) as i64)); // sin
    }
    a.add(X26, X26, 1u64);
    a.cmp(X26, (angles / 4) as u64);
    a.blo(ang);
}

/// The rank loops of `m_prep` four elements at a time (R = 4), the scalar loops' operations lane by
/// lane: k and q (`bf16 + bias`), the rotation of the pairs (i, i + N/2), i < angles, (four `fmul`,
/// `fsub`, `fadd`, unfused), v (`x·mimo_x`). The keys go to the tile at sp + 8·angles, then by 4×4
/// transposes into the four adjacent columns R(t+1)..R(t+1)+3 of Kt. In: x21 the token, x24 the u
/// row, x22 the head's workspace, cos/sin at sp. Clobbers v24..v31, x4..x6, x9..x15.
fn m_prep_ranks_v(a: &mut Asm, g: MGeom, lay: &MLayout) {
    let MGeom {
        p,
        n,
        r,
        angles,
        emax,
        ..
    } = g;
    let ws = |a: &mut Asm, rd: R, off: usize| add_c(a, rd, X22, (4 * off) as i64);
    let tile = (8 * angles) as i64;
    for rr in 0..r {
        // Q row x11 = q + (tR + rr)·n·4; B row x13, C row x14; biases x15, x4; tile row x5.
        mul_c(a, X11, X21, r as u64);
        a.add(X11, X11, rr as u64);
        mul_c(a, X11, X11, (4 * n) as u64);
        ws(a, X12, lay.q);
        a.add(X11, X11, X12);
        ldx(a, X13, MPrepCall::DYN);
        ldx(a, X9, MPrepCall::LDD);
        a.mul(X9, X9, X21);
        a.add(X13, X13, X9.lsl(1));
        add_c(a, X13, X13, (2 * rr * n) as i64);
        add_c(a, X14, X13, (2 * r * n) as i64);
        ldx(a, X15, MPrepCall::B_BIAS);
        ldx(a, X4, MPrepCall::C_BIAS);
        mul_c(a, X9, X20, (4 * r * n) as u64);
        add_c(a, X9, X9, (4 * rr * n) as i64);
        a.add(X15, X15, X9);
        a.add(X4, X4, X9);
        add_c(a, X5, SP, tile + (4 * rr * n) as i64);
        a.mov(X6, X11);
        a.mov_imm(X12, (n / 4) as u64);
        let ln = a.label();
        a.bind(ln);
        a.ldr(d(24), post(X13, 8));
        a.shll(v(24).s4(), v(24).h4());
        a.ldr(q(25), post(X15, 16));
        a.fadd(v(24).s4(), v(24).s4(), v(25).s4());
        a.str(q(24), post(X5, 16));
        a.ldr(d(24), post(X14, 8));
        a.shll(v(24).s4(), v(24).h4());
        a.ldr(q(25), post(X4, 16));
        a.fadd(v(24).s4(), v(24).s4(), v(25).s4());
        a.str(q(24), post(X6, 16));
        a.subs(X12, X12, 1u64);
        a.bne(ln);
        add_c(a, X5, SP, tile + (4 * rr * n) as i64);
        for c in 0..angles / 4 {
            a.ldr(q(26), mem(SP, (16 * c) as i64));
            a.ldr(q(27), mem(SP, (4 * angles + 16 * c) as i64));
            for base in [X5, X11] {
                let (o1, o2) = ((16 * c) as i64, (16 * c + 2 * n) as i64);
                a.ldr(q(24), mem(base, o1));
                a.ldr(q(25), mem(base, o2));
                a.fmul(v(28).s4(), v(24).s4(), v(26).s4());
                a.fmul(v(29).s4(), v(25).s4(), v(27).s4());
                a.fsub(v(28).s4(), v(28).s4(), v(29).s4());
                a.fmul(v(29).s4(), v(24).s4(), v(27).s4());
                a.fmul(v(30).s4(), v(25).s4(), v(26).s4());
                a.fadd(v(29).s4(), v(29).s4(), v(30).s4());
                a.str(q(28), mem(base, o1));
                a.str(q(29), mem(base, o2));
            }
        }
        // v: V[R(t+1) + rr][pp] = x[pp]·mimo_x[j][rr][pp]
        a.add(X9, X21, 1u64);
        mul_c(a, X9, X9, r as u64);
        add_c(a, X9, X9, rr as i64);
        ws(a, X10, lay.v);
        madd_c(a, X10, X9, (4 * p) as u64, X10);
        add_c(a, X13, X24, (2 * p) as i64);
        ldx(a, X14, MPrepCall::MIMO_X);
        mul_c(a, X9, X20, (4 * r * p) as u64);
        add_c(a, X9, X9, (4 * rr * p) as i64);
        a.add(X14, X14, X9);
        a.mov_imm(X12, (p / 4) as u64);
        let lx = a.label();
        a.bind(lx);
        a.ldr(d(24), post(X13, 8));
        a.shll(v(24).s4(), v(24).h4());
        a.ldr(q(25), post(X14, 16));
        a.fmul(v(24).s4(), v(24).s4(), v(25).s4());
        a.str(q(24), post(X10, 16));
        a.subs(X12, X12, 1u64);
        a.bne(lx);
    }
    // The tile [4][N] into Kt[nn][R(t+1) .. R(t+1) + 3].
    a.add(X9, X21, 1u64);
    mul_c(a, X9, X9, r as u64);
    ws(a, X10, lay.kt);
    a.add(X10, X10, X9.lsl(2));
    add_c(a, X5, SP, tile);
    for c in 0..n / 4 {
        for rr in 0..4u8 {
            a.ldr(q(24 + rr), mem(X5, (4 * rr as usize * n + 16 * c) as i64));
        }
        a.trn1(v(28).s4(), v(24).s4(), v(25).s4());
        a.trn2(v(29).s4(), v(24).s4(), v(25).s4());
        a.trn1(v(30).s4(), v(26).s4(), v(27).s4());
        a.trn2(v(31).s4(), v(26).s4(), v(27).s4());
        a.trn1(v(24).d2(), v(28).d2(), v(30).d2());
        a.trn1(v(25).d2(), v(29).d2(), v(31).d2());
        a.trn2(v(26).d2(), v(28).d2(), v(30).d2());
        a.trn2(v(27).d2(), v(29).d2(), v(31).d2());
        for m in 0..4u8 {
            add_c(a, X9, X10, (4 * emax * (4 * c + m as usize)) as i64);
            a.str(q(24 + m), at(X9));
        }
    }
}

/// The constants of [`vexp4`]: INV, SHIFT, E0, E1, E2, 1.0 (f64, both lanes) in v24..v29, 88.0f32's
/// bits in v30, the absolute-value mask in v31 (.4s). Clobbers x16.
fn vexp_consts(a: &mut Asm) {
    use crate::jit::execution::math_data::{E0, E1, E2, INV, SHIFT};
    for (r, bits) in [
        (24u8, INV),
        (25, SHIFT),
        (26, E0),
        (27, E1),
        (28, E2),
        (29, 1.0f64.to_bits()),
    ] {
        a.mov_imm(X16, bits);
        a.dup_gp(v(r).d2(), X16);
    }
    a.mov_imm(W16, u64::from(88.0f32.to_bits()));
    a.dup_gp(v(30).s4(), W16);
    a.mov_imm(W16, 0x7fff_ffff);
    a.dup_gp(v(31).s4(), W16);
}

/// `v0.4s = exp(v0.4s)`, each lane the bits of the engine's scalar exp (`execution/math.rs`, fma
/// form): the same f64 operations lane by lane (`fmls` + `fneg` for its `fnmsub`: only the sign of
/// an exact zero differs, and it only meets `r·r`, `r·E2 + 1` and `E0·r + E1`). Four lanes with |x|
/// ≥ 88, inf or NaN anywhere: the four through the scalar exp (`subs`), through the 16 bytes at `sp
/// + scr`. Needs [`vexp_consts`] and the tables in x0; clobbers v1..v6, x1..x3, x16.
fn vexp4(a: &mut Asm, subs: &mut Subs, scr: i64) {
    let slow = a.label();
    let done = a.label();
    a.and_v(v(1).b16(), v(0).b16(), v(31).b16());
    a.cmhs(v(1).s4(), v(1).s4(), v(30).s4());
    a.addv(s(1), v(1).s4());
    a.fmov_to_gp(W16, s(1));
    a.cbnz(W16, slow);
    a.fcvtl(v(2).d2(), v(0).s2());
    a.fcvtl(v(3).d2(), v(0).s4());
    for x in [2u8, 3] {
        a.mov_v(v(4).b16(), v(25).b16());
        a.fmla(v(4).d2(), v(24).d2(), v(x).d2()); // kd = INV·x + SHIFT
        a.fsub(v(5).d2(), v(4).d2(), v(25).d2()); // kd − SHIFT
        a.mov_v(v(6).b16(), v(5).b16());
        a.fmls(v(6).d2(), v(24).d2(), v(x).d2());
        a.fneg(v(6).d2(), v(6).d2()); // r = INV·x − (kd − SHIFT)
        for l in 0..2u8 {
            a.umov(X1, v(4).d(l));
            a.and(X2, X1, 31u64);
            a.lsl(X1, X1, 47);
            a.ldr(X3, idx_scaled(X0, X2));
            a.add(X1, X1, X3);
            a.ins_gp(v(5).d(l), X1); // scale
        }
        a.mov_v(v(4).b16(), v(27).b16());
        a.fmla(v(4).d2(), v(26).d2(), v(6).d2()); // E0·r + E1
        a.fmul(v(x).d2(), v(6).d2(), v(6).d2()); // r²
        a.mov_v(v(1).b16(), v(29).b16());
        a.fmla(v(1).d2(), v(6).d2(), v(28).d2()); // r·E2 + 1
        a.fmla(v(1).d2(), v(4).d2(), v(x).d2()); // (E0·r + E1)·r² + (r·E2 + 1)
        a.fmul(v(x).d2(), v(1).d2(), v(5).d2());
    }
    a.fcvtn(v(0).s2(), v(2).d2());
    a.fcvtn(v(0).s4(), v(3).d2());
    a.b(done);
    a.bind(slow);
    a.str(q(0), mem(SP, scr));
    for l in 0..4i64 {
        a.ldr(s(0), mem(SP, scr + 4 * l));
        subs.exp(a);
        a.str(s(0), mem(SP, scr + 4 * l));
    }
    a.ldr(q(0), mem(SP, scr));
    a.bind(done);
}

/// [`m_out_s`] four `p` at a time (`p % 4 == 0`): the same operations in the same order on each
/// lane (`o + D·v` unfused, silu = `x / (exp(−x) + 1)` through [`vexp4`], the product, `fmla` over
/// the ranks in order, bf16 store).
pub fn m_out_v(g: MGeom) -> Res<Vec<u8>> {
    let MGeom { p, r, .. } = g;
    let lay = g.layout();
    let per_head = 2 * p + 3;
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    let f = scalar_enter(&mut a, 16);
    ldx(&mut a, X0, MOutCall::TABLES);
    vexp_consts(&mut a);
    a.mov_imm(W16, u64::from(1.0f32.to_bits()));
    a.dup_gp(v(21).s4(), W16);
    ldx(&mut a, X22, MOutCall::WS);
    ldx(&mut a, X9, MOutCall::WS_STRIDE);
    a.madd(X22, X20, X9, X22);
    ldx(&mut a, X28, MOutCall::T);
    ldx(&mut a, X9, MOutCall::D);
    a.ldr(s(18), idx_scaled(X9, X20));
    a.dup(v(18).s4(), v(18).s(0));
    ldx(&mut a, X5, MOutCall::MIMO_Z);
    madd_c(&mut a, X5, X20, (4 * r * p) as u64, X5);
    ldx(&mut a, X6, MOutCall::MIMO_O);
    madd_c(&mut a, X6, X20, (4 * r * p) as u64, X6);
    a.mov_imm(X21, 0);
    let lt = a.label();
    let done = a.label();
    a.cbz(X28, done);
    a.bind(lt);
    ldx(&mut a, X24, MOutCall::U);
    ldx(&mut a, X9, MOutCall::LDU);
    a.mul(X9, X9, X21);
    a.add(X24, X24, X9.lsl(1));
    madd_c(&mut a, X24, X20, (2 * per_head) as u64, X24); // z row
    ldx(&mut a, X25, MOutCall::Y);
    ldx(&mut a, X9, MOutCall::LDY);
    a.mul(X9, X9, X21);
    a.add(X25, X25, X9.lsl(1));
    madd_c(&mut a, X25, X20, (2 * p) as u64, X25);
    // O rows tR.. → x26, V rows R(t+1).. → x27, mimo_z → x23, mimo_o → x7 (all advanced by 16 bytes
    // per quad of p)
    add_c(&mut a, X26, X22, (4 * lay.o) as i64);
    madd_c(&mut a, X26, X21, (4 * r * p) as u64, X26);
    add_c(&mut a, X27, X26, 4 * ((lay.v + r * p) as i64 - lay.o as i64));
    a.mov(X23, X5);
    a.mov(X7, X6);
    a.mov_imm(X8, (p / 4) as u64);
    let lp = a.label();
    a.bind(lp);
    a.movi(v(16).d2(), 0);
    a.ldr(d(17), post(X24, 8));
    a.shll(v(17).s4(), v(17).h4()); // z
    for rr in 0..r {
        let off = (4 * rr * p) as i64;
        a.ldr(q(19), mem(X26, off));
        a.ldr(q(22), mem(X27, off));
        a.fmul(v(22).s4(), v(22).s4(), v(18).s4());
        a.fadd(v(19).s4(), v(19).s4(), v(22).s4()); // o = O + D·V
        a.ldr(q(20), mem(X23, off));
        a.fmul(v(20).s4(), v(20).s4(), v(17).s4()); // x = mimo_z·z
        a.fneg(v(0).s4(), v(20).s4());
        vexp4(&mut a, &mut subs, 0);
        a.fadd(v(0).s4(), v(0).s4(), v(21).s4());
        a.fdiv(v(0).s4(), v(20).s4(), v(0).s4()); // silu
        a.fmul(v(19).s4(), v(19).s4(), v(0).s4());
        a.ldr(q(22), mem(X7, off));
        a.fmla(v(16).s4(), v(22).s4(), v(19).s4());
    }
    a.bfcvtn(v(16).h4(), v(16).s4());
    a.str(d(16), post(X25, 8));
    for rp in [X26, X27, X23, X7] {
        a.add(rp, rp, 16u64);
    }
    a.subs(X8, X8, 1u64);
    a.bne(lp);
    a.add(X21, X21, 1u64);
    a.cmp(X21, X28);
    a.blo(lt);
    a.bind(done);
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

/// The scalar `m_out` (`OLALA_MVEC=0`), one `p` at a time.
pub fn m_out_s(g: MGeom) -> Res<Vec<u8>> {
    let MGeom { p, r, .. } = g;
    let lay = g.layout();
    let per_head = 2 * p + 3;
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X0, MOutCall::TABLES);
    ldx(&mut a, X22, MOutCall::WS);
    ldx(&mut a, X9, MOutCall::WS_STRIDE);
    a.madd(X22, X20, X9, X22);
    ldx(&mut a, X28, MOutCall::T);
    ldx(&mut a, X9, MOutCall::D);
    a.ldr(s(20), idx_scaled(X9, X20));
    a.mov_imm(X21, 0);
    let lt = a.label();
    let done = a.label();
    a.cbz(X28, done);
    a.bind(lt);
    ldx(&mut a, X24, MOutCall::U);
    ldx(&mut a, X9, MOutCall::LDU);
    a.mul(X9, X9, X21);
    a.add(X24, X24, X9.lsl(1));
    madd_c(&mut a, X24, X20, (2 * per_head) as u64, X24); // z row
    ldx(&mut a, X25, MOutCall::Y);
    ldx(&mut a, X9, MOutCall::LDY);
    a.mul(X9, X9, X21);
    a.add(X25, X25, X9.lsl(1));
    madd_c(&mut a, X25, X20, (2 * p) as u64, X25);
    a.mov_imm(X23, 0); // p
    let lp = a.label();
    a.bind(lp);
    a.movi(v(21).d2(), 0);
    a.ldrh(W16, idx_scaled(X24, X23));
    a.lsl(W16, W16, 16);
    a.fmov_from_gp(s(22), W16); // z
    for rr in 0..r {
        // o = O[tR + rr][p] + D·V[R(t+1) + rr][p]
        add_c(&mut a, X9, X22, (4 * lay.o) as i64);
        mul_c(&mut a, X10, X21, r as u64);
        add_c(&mut a, X10, X10, rr as i64);
        mul_c(&mut a, X10, X10, p as u64);
        a.add(X10, X10, X23);
        a.ldr(s(23), idx_scaled(X9, X10));
        add_c(&mut a, X9, X22, (4 * lay.v) as i64);
        a.add(X10, X21, 1u64);
        mul_c(&mut a, X10, X10, r as u64);
        add_c(&mut a, X10, X10, rr as i64);
        mul_c(&mut a, X10, X10, p as u64);
        a.add(X10, X10, X23);
        a.ldr(s(24), idx_scaled(X9, X10));
        a.fmul(s(24), s(24), s(20));
        a.fadd(s(23), s(23), s(24));
        // silu(z·mimo_z[j][rr][p]); index (j·R + rr)·P + p
        mul_c(&mut a, X10, X20, (r * p) as u64);
        add_c(&mut a, X10, X10, (rr * p) as i64);
        a.add(X10, X10, X23);
        ldx(&mut a, X9, MOutCall::MIMO_Z);
        a.ldr(s(0), idx_scaled(X9, X10));
        a.fmul(s(0), s(0), s(22));
        subs.silu(&mut a);
        a.fmul(s(23), s(23), s(0));
        ldx(&mut a, X9, MOutCall::MIMO_O);
        a.ldr(s(24), idx_scaled(X9, X10));
        a.fmadd(s(21), s(24), s(23), s(21));
    }
    stbf(&mut a, 21, post(X25, 2));
    a.add(X23, X23, 1u64);
    a.cmp(X23, p as u64);
    a.blo(lp);
    a.add(X21, X21, 1u64);
    a.cmp(X21, X28);
    a.blo(lt);
    a.bind(done);
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

// ---------------------------------------------------------------------------------------------------------------
// Attention mixer (OLALA.md §2.5).

/// `(call: *const VRawCall, token t)`: `k[g][d] = bf16(bf16(Σ_r Ak[g][r]·Bk[r][d])/R)`, same for v,
/// into row t + 1 of the raw buffer (`[2][KV][HD]` bf16 per row).
pub fn v_raw(g: VGeom) -> Res<Vec<u8>> {
    let VGeom { kv, hd, rank, .. } = g;
    let mut a = Asm::new();
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X21, VRawCall::PROJ);
    ldx(&mut a, X9, VRawCall::LDP);
    a.mul(X9, X9, X20);
    a.add(X21, X21, X9.lsl(1)); // row
    ldx(&mut a, X22, VRawCall::RAW);
    a.add(X9, X20, 1u64);
    mul_c(&mut a, X9, X9, (2 * 2 * kv * hd) as u64);
    a.add(X22, X22, X9);
    fconst(&mut a, 30, 1.0 / rank as f32);
    for (which, (fa, fb)) in [
        (VRawCall::OFF_AK, VRawCall::OFF_BK),
        (VRawCall::OFF_AV, VRawCall::OFF_BV),
    ]
    .into_iter()
    .enumerate()
    {
        ldx(&mut a, X23, fa);
        a.add(X23, X21, X23.lsl(1));
        ldx(&mut a, X24, fb);
        a.add(X24, X21, X24.lsl(1));
        add_c(&mut a, X25, X22, (2 * which * kv * hd) as i64);
        a.mov_imm(X26, 0); // g
        let lg = a.label();
        a.bind(lg);
        a.mov_imm(X27, 0); // d
        let ld = a.label();
        a.bind(ld);
        a.movi(v(16).d2(), 0);
        for rr in 0..rank {
            // Ak[g·R + rr]
            mul_c(&mut a, X9, X26, rank as u64);
            add_c(&mut a, X9, X9, rr as i64);
            a.ldrh(W16, idx_scaled(X23, X9));
            a.lsl(W16, W16, 16);
            a.fmov_from_gp(s(17), W16);
            add_c(&mut a, X9, X27, (rr * hd) as i64);
            a.ldrh(W16, idx_scaled(X24, X9));
            a.lsl(W16, W16, 16);
            a.fmov_from_gp(s(18), W16);
            a.fmadd(s(16), s(17), s(18), s(16));
        }
        rbf(&mut a, 16);
        a.fmul(s(16), s(16), s(30));
        stbf(&mut a, 16, post(X25, 2));
        a.add(X27, X27, 1u64);
        a.cmp(X27, hd as u64);
        a.blo(ld);
        a.add(X26, X26, 1u64);
        a.cmp(X26, kv as u64);
        a.blo(lg);
    }
    f.leave(&mut a);
    a.ret();
    finish(a)
}

/// `(call: *const VShiftCall, token t)`: the token shift (`α = bf16(σ(shift))`, 0 at position 0; `k̃
/// = bf16(bf16(α·k_prev) + bf16(bf16(1 − α)·k))` on the raw rows t and t + 1), `k_norm` on k̃ into
/// the transposed key cache (`[KV][HD][cap]`, column = position), ṽ into the value cache
/// (`[KV][cap][HD]`), and `q_norm` on every query head times `scaler[h]·ln(min(pos + 1, window))`,
/// rounded to bf16, into the f32 query tile (`[KV][rows][HD]`, row `t·G + h mod G`).
pub fn v_shift(g: VGeom) -> Res<Vec<u8>> {
    let VGeom { qh, kv, hd, .. } = g;
    let grp = qh / kv;
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    let f = scalar_enter(&mut a, 4 * hd);
    ldx(&mut a, X0, VShiftCall::TABLES);
    lds(&mut a, 31, VShiftCall::EPS);
    ldx(&mut a, X21, VShiftCall::PROJ);
    ldx(&mut a, X9, VShiftCall::LDP);
    a.mul(X9, X9, X20);
    a.add(X21, X21, X9.lsl(1)); // projection row
    ldx(&mut a, X22, VShiftCall::POS0);
    a.add(X22, X22, X20); // pos
    ldx(&mut a, X23, VShiftCall::RAW);
    mul_c(&mut a, X9, X20, (2 * 2 * kv * hd) as u64);
    a.add(X23, X23, X9); // raw row t (prev); row t+1 at + 2·2·kv·hd
    for which in 0..2usize {
        a.mov_imm(X24, 0); // g
        let lg = a.label();
        a.bind(lg);
        // α
        a.movi(v(20).d2(), 0);
        let alpha0 = a.label();
        a.cbz(X22, alpha0);
        ldx(
            &mut a,
            X9,
            if which == 0 {
                VShiftCall::OFF_SK
            } else {
                VShiftCall::OFF_SV
            },
        );
        a.add(X9, X9, X24);
        a.ldrh(W16, idx_scaled(X21, X9));
        a.lsl(W16, W16, 16);
        a.fmov_from_gp(s(0), W16);
        subs.sigmoid(&mut a);
        rbf(&mut a, 0);
        a.fmov(s(20), s(0));
        a.bind(alpha0);
        a.fmov_imm(s(21), 1.0);
        a.fsub(s(21), s(21), s(20));
        rbf(&mut a, 21);
        // prev x25, cur x26
        mul_c(&mut a, X9, X24, (2 * hd) as u64);
        add_c(&mut a, X9, X9, (2 * which * kv * hd) as i64);
        a.add(X25, X23, X9);
        add_c(&mut a, X26, X25, (2 * 2 * kv * hd) as i64);
        a.mov(X27, SP);
        a.mov_imm(X12, hd as u64);
        let ld = a.label();
        a.bind(ld);
        ldbf(&mut a, 24, post(X25, 2));
        ldbf(&mut a, 25, post(X26, 2));
        a.fmul(s(24), s(24), s(20));
        rbf(&mut a, 24);
        a.fmul(s(25), s(25), s(21));
        rbf(&mut a, 25);
        a.fadd(s(24), s(24), s(25));
        rbf(&mut a, 24);
        a.str(s(24), post(X27, 4));
        a.subs(X12, X12, 1u64);
        a.bne(ld);
        if which == 0 {
            // k_norm into the key scratch kscr[t][g][·] (bf16); `kt_store` moves it into the
            // transposed cache for all the tokens at once (a column store per token and
            // dimension touched a page each). OLALA_KT_STORE=0 at load: the column
            // stores here, as before (measurement).
            a.mov(X9, SP);
            ldx(&mut a, X10, VShiftCall::KN_W);
            ldx(&mut a, X11, VShiftCall::KSCR);
            if kt_store_on() {
                madd_c(&mut a, X13, X20, kv as u64, X24);
                mul_c(&mut a, X13, X13, (2 * hd) as u64);
            } else {
                mul_c(&mut a, X13, X20, (2 * hd) as u64); // a row per token, reused by every group
            }
            a.add(X11, X11, X13);
            a.mov(X28, X11);
            emit_rms_bf16(&mut a, hd, true);
            if !kt_store_on() {
                ldx(&mut a, X9, VShiftCall::KT);
                ldx(&mut a, X10, VShiftCall::CAP);
                mul_c(&mut a, X11, X24, hd as u64);
                a.mul(X11, X11, X10);
                a.add(X11, X11, X22);
                a.add(X9, X9, X11.lsl(1));
                a.lsl(X10, X10, 1);
                a.mov_imm(X12, hd as u64);
                let lc = a.label();
                a.bind(lc);
                a.ldrh(W16, post(X28, 2));
                a.strh(W16, at(X9));
                a.add(X9, X9, X10);
                a.subs(X12, X12, 1u64);
                a.bne(lc);
            }
        } else {
            // ṽ into v[g][pos][·]
            ldx(&mut a, X9, VShiftCall::V);
            ldx(&mut a, X10, VShiftCall::CAP);
            a.mul(X11, X24, X10);
            a.add(X11, X11, X22);
            mul_c(&mut a, X11, X11, (2 * hd) as u64);
            a.add(X9, X9, X11);
            a.mov(X27, SP);
            a.mov_imm(X12, hd as u64);
            let lc = a.label();
            a.bind(lc);
            a.ldr(s(24), post(X27, 4));
            stbf(&mut a, 24, post(X9, 2));
            a.subs(X12, X12, 1u64);
            a.bne(lc);
        }
        a.add(X24, X24, 1u64);
        a.cmp(X24, kv as u64);
        a.blo(lg);
    }
    // ln(min(pos + 1, window)) → s19
    a.add(X9, X22, 1u64);
    ldx(&mut a, X10, VShiftCall::WINDOW);
    a.cmp(X9, X10);
    a.csel(X9, X9, X10, Cond::Lo);
    a.scvtf_gp(s(0), X9);
    subs.log(&mut a);
    a.fmov(s(19), s(0));
    a.mov_imm(X24, 0); // h
    let lh = a.label();
    a.bind(lh);
    ldx(&mut a, X9, VShiftCall::OFF_Q);
    a.add(X9, X21, X9.lsl(1));
    madd_c(&mut a, X9, X24, (2 * hd) as u64, X9);
    ldx(&mut a, X10, VShiftCall::QN_W);
    a.mov(X11, SP);
    emit_rms_bf16(&mut a, hd, false);
    // factor = scaler[h]·ln(·); q = bf16(factor·q) → qbuf[h / G][t·G + h % G][·]
    ldx(&mut a, X9, VShiftCall::SCALER);
    a.ldr(s(18), idx_scaled(X9, X24));
    a.fmul(s(18), s(18), s(19));
    mov_c(&mut a, X10, grp as u64);
    a.udiv(X11, X24, X10); // group
    a.msub(X12, X11, X10, X24); // within
    ldx(&mut a, X13, VShiftCall::QROWS);
    a.mul(X11, X11, X13);
    mul_c(&mut a, X13, X20, grp as u64);
    a.add(X11, X11, X13);
    a.add(X11, X11, X12);
    mul_c(&mut a, X11, X11, (4 * hd) as u64);
    ldx(&mut a, X9, VShiftCall::QBUF);
    a.add(X9, X9, X11);
    a.mov(X10, SP);
    a.mov_imm(X12, hd as u64);
    let lq = a.label();
    a.bind(lq);
    ldbf(&mut a, 24, post(X10, 2));
    a.fmul(s(24), s(24), s(18));
    rbf(&mut a, 24);
    a.str(s(24), post(X9, 4));
    a.subs(X12, X12, 1u64);
    a.bne(lq);
    a.add(X24, X24, 1u64);
    a.cmp(X24, qh as u64);
    a.blo(lh);
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

/// `kt_store` after `v_shift` (default), or `OLALA_KT_STORE=0`: `v_shift` writes the key cache
/// column itself.
pub fn kt_store_on() -> bool {
    !std::env::var_os("OLALA_KT_STORE").is_some_and(|v| v == "0")
}

/// `(call: *const KtStoreCall, task)`: the 16 dimensions `16·(task mod HD/16) ..` of the group
/// `task / (HD/16)`, every token: `kt[g][d][pos0 + i] = src[i][g][d]`.
pub fn kt_store(g: VGeom) -> Res<Vec<u8>> {
    let VGeom { kv, hd, .. } = g;
    assert!(hd % 16 == 0);
    let mut a = Asm::new();
    let f = scalar_enter(&mut a, 0);
    let done = a.label();
    ldx(&mut a, X21, KtStoreCall::T);
    a.cbz(X21, done);
    // g·HD + 16·blk = 16·task: the first dimension row of this task in both layouts.
    a.lsl(X22, X20, 4);
    ldx(&mut a, X23, KtStoreCall::CAP);
    ldx(&mut a, X9, KtStoreCall::KT);
    a.mul(X10, X22, X23);
    ldx(&mut a, X11, KtStoreCall::POS0);
    a.add(X10, X10, X11);
    a.add(X24, X9, X10.lsl(1)); // kt row of the first dimension, column pos0
    ldx(&mut a, X9, KtStoreCall::SRC);
    a.add(X25, X9, X22.lsl(1)); // src[0][g][16·blk]
    a.lsl(X23, X23, 1); // bytes between kt rows
    mov_c(&mut a, X26, (2 * kv * hd) as u64); // bytes between src tokens
    a.mov_imm(X27, 16);
    let ld = a.label();
    a.bind(ld);
    a.mov(X9, X25);
    a.mov(X10, X24);
    a.mov(X12, X21);
    let li = a.label();
    a.bind(li);
    a.ldrh(W16, at(X9));
    a.add(X9, X9, X26);
    a.strh(W16, post(X10, 2));
    a.subs(X12, X12, 1u64);
    a.bne(li);
    a.add(X25, X25, 2u64);
    a.add(X24, X24, X23);
    a.subs(X27, X27, 1u64);
    a.bne(ld);
    a.bind(done);
    f.leave(&mut a);
    a.ret();
    finish(a)
}

/// The attention softmax: [`softmax_v`] (four lanes, the same bits) unless `OLALA_SMX=0` (or
/// `OLALA_MVEC=0`), else [`softmax_s`] (scalar, the witness).
pub fn softmax(grp: usize) -> Res<Vec<u8>> {
    if mvec() > 0 && std::env::var_os("OLALA_SMX").is_none_or(|v| v != "0") {
        softmax_v(grp)
    } else {
        softmax_s(grp)
    }
}

/// [`softmax_s`] four keys at a time: tanh through [`vexp4`] with the scalar `tanh`'s operations
/// lane by lane (sign by `fcmlt #0`, as its `fcmp; mi`), exp through [`vexp4`], the division per
/// lane; the max is exact in any order (`fmax` of ±0 is +0 either way) and Σ is still added one key
/// at a time in key order (the lanes taken out in order), so every value has the scalar kernel's
/// bits. The keys past the last group of four run the scalar loops.
pub fn softmax_v(grp: usize) -> Res<Vec<u8>> {
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    let f = scalar_enter(&mut a, 16);
    ldx(&mut a, X0, SoftmaxCall::TABLES);
    vexp_consts(&mut a);
    lds(&mut a, 28, SoftmaxCall::SCALE);
    lds(&mut a, 29, SoftmaxCall::CAP);
    a.fmov_imm(s(30), 1.0);
    a.fdiv(s(30), s(30), s(29)); // 1/cap
    a.dup(v(18).s4(), v(28).s(0));
    a.dup(v(19).s4(), v(30).s(0));
    a.dup(v(20).s4(), v(29).s(0));
    a.fmov_imm(s(22), 1.0);
    a.dup(v(22).s4(), v(22).s(0));
    ldx(&mut a, X21, SoftmaxCall::ROWS);
    ldx(&mut a, X22, SoftmaxCall::COLS);
    a.mov_imm(X23, 0);
    let lr = a.label();
    let done = a.label();
    a.cbz(X21, done);
    a.bind(lr);
    ldx(&mut a, X24, SoftmaxCall::G);
    ldx(&mut a, X9, SoftmaxCall::LDG);
    a.mul(X9, X9, X23);
    a.add(X24, X24, X9.lsl(2));
    mov_c(&mut a, X9, grp as u64);
    a.udiv(X25, X23, X9);
    ldx(&mut a, X9, SoftmaxCall::POS_FIRST);
    a.add(X25, X25, X9);
    a.add(X25, X25, 1u64); // valid count
    a.cmp(X25, X22);
    a.csel(X25, X25, X22, Cond::Lo);
    a.and(X10, X25, !3u64); // keys in groups of four
                            // Pass 1, groups: s = cap·tanh(x·scale·(1/cap)) stored, lane max in v21.
    fconst(&mut a, 16, f32::NEG_INFINITY);
    a.dup(v(21).s4(), v(16).s(0));
    a.mov_imm(X26, 0);
    let l1t = a.label();
    let l1v = a.label();
    a.cmp(X26, X10);
    a.bhs(l1t);
    a.bind(l1v);
    a.add(X9, X24, X26.lsl(2));
    a.ldr(q(0), at(X9));
    a.fmul(v(0).s4(), v(0).s4(), v(18).s4());
    a.fmul(v(0).s4(), v(0).s4(), v(19).s4());
    a.mov_v(v(23).b16(), v(0).b16());
    a.fabs(v(0).s4(), v(0).s4());
    a.fadd(v(0).s4(), v(0).s4(), v(0).s4());
    a.fneg(v(0).s4(), v(0).s4());
    vexp4(&mut a, &mut subs, 0);
    a.fsub(v(1).s4(), v(22).s4(), v(0).s4());
    a.fadd(v(0).s4(), v(22).s4(), v(0).s4());
    a.fdiv(v(0).s4(), v(1).s4(), v(0).s4());
    a.fneg(v(1).s4(), v(0).s4());
    a.fcmlt_zero(v(2).s4(), v(23).s4());
    a.bit(v(0).b16(), v(1).b16(), v(2).b16());
    a.fmul(v(0).s4(), v(0).s4(), v(20).s4());
    a.add(X9, X24, X26.lsl(2));
    a.str(q(0), at(X9));
    a.fmax(v(21).s4(), v(21).s4(), v(0).s4());
    a.add(X26, X26, 4u64);
    a.cmp(X26, X10);
    a.blo(l1v);
    a.bind(l1t);
    a.fmaxv(s(16), v(21).s4());
    let l1e = a.label();
    let l1 = a.label();
    a.cmp(X26, X25);
    a.bhs(l1e);
    a.bind(l1);
    a.ldr(s(0), idx_scaled(X24, X26));
    a.fmul(s(0), s(0), s(28));
    a.fmul(s(0), s(0), s(30));
    subs.tanh(&mut a);
    a.fmul(s(0), s(0), s(29));
    a.str(s(0), idx_scaled(X24, X26));
    a.fmax(s(16), s(16), s(0));
    a.add(X26, X26, 1u64);
    a.cmp(X26, X25);
    a.blo(l1);
    a.bind(l1e);
    // Pass 2: e = exp(s − max) stored, Σ one key at a time in key order.
    a.movi(v(17).d2(), 0);
    a.dup(v(21).s4(), v(16).s(0));
    a.mov_imm(X26, 0);
    let l2t = a.label();
    let l2v = a.label();
    a.cmp(X26, X10);
    a.bhs(l2t);
    a.bind(l2v);
    a.add(X9, X24, X26.lsl(2));
    a.ldr(q(0), at(X9));
    a.fsub(v(0).s4(), v(0).s4(), v(21).s4());
    vexp4(&mut a, &mut subs, 0);
    a.add(X9, X24, X26.lsl(2));
    a.str(q(0), at(X9));
    a.fadd(s(17), s(17), s(0));
    for l in 1..4u8 {
        a.dup_scalar(s(1), v(0).s(l));
        a.fadd(s(17), s(17), s(1));
    }
    a.add(X26, X26, 4u64);
    a.cmp(X26, X10);
    a.blo(l2v);
    a.bind(l2t);
    let l2e = a.label();
    let l2 = a.label();
    a.cmp(X26, X25);
    a.bhs(l2e);
    a.bind(l2);
    a.ldr(s(0), idx_scaled(X24, X26));
    a.fsub(s(0), s(0), s(16));
    subs.exp(&mut a);
    a.str(s(0), idx_scaled(X24, X26));
    a.fadd(s(17), s(17), s(0));
    a.add(X26, X26, 1u64);
    a.cmp(X26, X25);
    a.blo(l2);
    a.bind(l2e);
    // Pass 3: p = e / Σ.
    a.dup(v(21).s4(), v(17).s(0));
    a.mov_imm(X26, 0);
    let l3t = a.label();
    let l3v = a.label();
    a.cmp(X26, X10);
    a.bhs(l3t);
    a.bind(l3v);
    a.add(X9, X24, X26.lsl(2));
    a.ldr(q(0), at(X9));
    a.fdiv(v(0).s4(), v(0).s4(), v(21).s4());
    a.str(q(0), at(X9));
    a.add(X26, X26, 4u64);
    a.cmp(X26, X10);
    a.blo(l3v);
    a.bind(l3t);
    let l3e = a.label();
    let l3 = a.label();
    a.cmp(X26, X25);
    a.bhs(l3e);
    a.bind(l3);
    a.ldr(s(0), idx_scaled(X24, X26));
    a.fdiv(s(0), s(0), s(17));
    a.str(s(0), idx_scaled(X24, X26));
    a.add(X26, X26, 1u64);
    a.cmp(X26, X25);
    a.blo(l3);
    a.bind(l3e);
    // Zeros after the valid keys: four at a time, then one by one.
    a.movi(v(1).d2(), 0);
    let lz = a.label();
    let lz1 = a.label();
    let zdone = a.label();
    let l4 = a.label();
    a.add(X9, X26, 4u64);
    a.cmp(X9, X22);
    a.bhi(lz1);
    a.bind(lz);
    a.add(X9, X24, X26.lsl(2));
    a.str(q(1), at(X9));
    a.add(X26, X26, 4u64);
    a.add(X9, X26, 4u64);
    a.cmp(X9, X22);
    a.bls(lz);
    a.bind(lz1);
    a.cmp(X26, X22);
    a.bhs(zdone);
    a.bind(l4);
    a.str(WZR, idx_scaled(X24, X26));
    a.add(X26, X26, 1u64);
    a.cmp(X26, X22);
    a.blo(l4);
    a.bind(zdone);
    a.add(X23, X23, 1u64);
    a.cmp(X23, X21);
    a.blo(lr);
    a.bind(done);
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

/// `(call: *const SoftmaxCall, _)`: each row `i` of the score tile (`rows × cols`, stride `ldg`),
/// token `i / G`, keys `0 ..= pos_first + i / G`: `s = cap·tanh(x·scale/cap)`, `p = exp(s −
/// max)/Σ`, zeros after.
pub fn softmax_s(grp: usize) -> Res<Vec<u8>> {
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X0, SoftmaxCall::TABLES);
    lds(&mut a, 28, SoftmaxCall::SCALE);
    lds(&mut a, 29, SoftmaxCall::CAP);
    a.fmov_imm(s(30), 1.0);
    a.fdiv(s(30), s(30), s(29)); // 1/cap
    ldx(&mut a, X21, SoftmaxCall::ROWS);
    ldx(&mut a, X22, SoftmaxCall::COLS);
    a.mov_imm(X23, 0);
    let lr = a.label();
    let done = a.label();
    a.cbz(X21, done);
    a.bind(lr);
    ldx(&mut a, X24, SoftmaxCall::G);
    ldx(&mut a, X9, SoftmaxCall::LDG);
    a.mul(X9, X9, X23);
    a.add(X24, X24, X9.lsl(2));
    mov_c(&mut a, X9, grp as u64);
    a.udiv(X25, X23, X9);
    ldx(&mut a, X9, SoftmaxCall::POS_FIRST);
    a.add(X25, X25, X9);
    a.add(X25, X25, 1u64); // valid count
    a.cmp(X25, X22);
    a.csel(X25, X25, X22, Cond::Lo);
    // softcap and max
    fconst(&mut a, 16, f32::NEG_INFINITY);
    a.mov_imm(X26, 0);
    let l1 = a.label();
    a.bind(l1);
    a.ldr(s(0), idx_scaled(X24, X26));
    a.fmul(s(0), s(0), s(28));
    a.fmul(s(0), s(0), s(30));
    subs.tanh(&mut a);
    a.fmul(s(0), s(0), s(29));
    a.str(s(0), idx_scaled(X24, X26));
    a.fmax(s(16), s(16), s(0));
    a.add(X26, X26, 1u64);
    a.cmp(X26, X25);
    a.blo(l1);
    a.movi(v(17).d2(), 0);
    a.mov_imm(X26, 0);
    let l2 = a.label();
    a.bind(l2);
    a.ldr(s(0), idx_scaled(X24, X26));
    a.fsub(s(0), s(0), s(16));
    subs.exp(&mut a);
    a.str(s(0), idx_scaled(X24, X26));
    a.fadd(s(17), s(17), s(0));
    a.add(X26, X26, 1u64);
    a.cmp(X26, X25);
    a.blo(l2);
    a.mov_imm(X26, 0);
    let l3 = a.label();
    a.bind(l3);
    a.ldr(s(0), idx_scaled(X24, X26));
    a.fdiv(s(0), s(0), s(17));
    a.str(s(0), idx_scaled(X24, X26));
    a.add(X26, X26, 1u64);
    a.cmp(X26, X25);
    a.blo(l3);
    let zdone = a.label();
    let l4 = a.label();
    a.cmp(X26, X22);
    a.bhs(zdone);
    a.bind(l4);
    a.str(WZR, idx_scaled(X24, X26));
    a.add(X26, X26, 1u64);
    a.cmp(X26, X22);
    a.blo(l4);
    a.bind(zdone);
    a.add(X23, X23, 1u64);
    a.cmp(X23, X21);
    a.blo(lr);
    a.bind(done);
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

/// `(call: *const VOutCall, token t)`: `out = bf16(bf16(o_sig) − bf16(λ·bf16(o_noise)))`, `λ =
/// bf16(σ(λ_raw))`, times `bf16(silu(bf16(gate + bias)))`, rounded, for the signal heads in order
/// (`g·SNR + s`).
pub fn v_out(g: VGeom) -> Res<Vec<u8>> {
    let VGeom { qh, kv, hd, .. } = g;
    let grp = qh / kv;
    let snr = grp - 1;
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X0, VOutCall::TABLES);
    lds(&mut a, 30, VOutCall::GATE_BIAS);
    ldx(&mut a, X21, VOutCall::PROJ);
    ldx(&mut a, X9, VOutCall::LDP);
    a.mul(X9, X9, X20);
    a.add(X21, X21, X9.lsl(1));
    ldx(&mut a, X22, VOutCall::Y);
    ldx(&mut a, X9, VOutCall::LDY);
    a.mul(X9, X9, X20);
    a.add(X22, X22, X9.lsl(1));
    ldx(&mut a, X26, VOutCall::OFF_GATE);
    a.add(X26, X21, X26.lsl(1)); // gate cursor
    a.mov_imm(X23, 0); // g
    let lg = a.label();
    a.bind(lg);
    ldx(&mut a, X9, VOutCall::OFF_LAM);
    a.add(X9, X9, X23);
    a.ldrh(W16, idx_scaled(X21, X9));
    a.lsl(W16, W16, 16);
    a.fmov_from_gp(s(0), W16);
    subs.sigmoid(&mut a);
    rbf(&mut a, 0);
    a.fmov(s(20), s(0));
    // O rows of the group: o + (g·rows + t·G + s)·HD
    ldx(&mut a, X24, VOutCall::O);
    ldx(&mut a, X9, VOutCall::OROWS);
    a.mul(X9, X9, X23);
    mul_c(&mut a, X10, X20, grp as u64);
    a.add(X9, X9, X10);
    mul_c(&mut a, X9, X9, (4 * hd) as u64);
    a.add(X24, X24, X9);
    add_c(&mut a, X25, X24, (4 * snr * hd) as i64); // noise row
    for sgn in 0..snr {
        a.mov_imm(X27, 0);
        let ld = a.label();
        a.bind(ld);
        add_c(&mut a, X9, X24, (4 * sgn * hd) as i64);
        a.ldr(s(21), idx_scaled(X9, X27));
        rbf(&mut a, 21);
        a.ldr(s(22), idx_scaled(X25, X27));
        rbf(&mut a, 22);
        a.fmul(s(22), s(22), s(20));
        rbf(&mut a, 22);
        a.fsub(s(21), s(21), s(22));
        rbf(&mut a, 21);
        ldbf(&mut a, 0, post(X26, 2));
        a.fadd(s(0), s(0), s(30));
        rbf(&mut a, 0);
        subs.silu(&mut a);
        rbf(&mut a, 0);
        a.fmul(s(21), s(21), s(0));
        stbf(&mut a, 21, post(X22, 2));
        a.add(X27, X27, 1u64);
        a.cmp(X27, hd as u64);
        a.blo(ld);
    }
    a.add(X23, X23, 1u64);
    a.cmp(X23, kv as u64);
    a.blo(lg);
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

// ---------------------------------------------------------------------------------------------------------------
// MoE (OLALA.md §2.6).

/// `(call: *const RouteCall, token t)`: `s = σ(logit)`, the `K` largest `s + bias` (ties: the lower
/// expert), `p = bf16(s/(Σ s + 1e-20)·scaling)` with the sum in choice order, then the pairs sorted
/// by expert id.
pub fn route(experts: usize, top_k: usize) -> Res<Vec<u8>> {
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    let f = scalar_enter(&mut a, 16 * top_k);
    ldx(&mut a, X0, RouteCall::TABLES);
    ldx(&mut a, X21, RouteCall::LOGITS);
    ldx(&mut a, X9, RouteCall::LDL);
    a.mul(X9, X9, X20);
    a.add(X21, X21, X9.lsl(2));
    ldx(&mut a, X22, RouteCall::SCRATCH);
    mul_c(&mut a, X9, X20, (4 * experts) as u64);
    a.add(X22, X22, X9);
    ldx(&mut a, X23, RouteCall::BIAS);
    // scratch = σ(logit) + bias
    a.mov_imm(X24, 0);
    let l1 = a.label();
    a.bind(l1);
    a.ldr(s(0), idx_scaled(X21, X24));
    subs.sigmoid(&mut a);
    a.ldr(s(1), idx_scaled(X23, X24));
    a.fadd(s(0), s(0), s(1));
    a.str(s(0), idx_scaled(X22, X24));
    a.add(X24, X24, 1u64);
    a.cmp(X24, experts as u64);
    a.blo(l1);
    // selection: locals [k] ids (8 bytes) at SP, scores (f32) at SP + 8K
    a.movi(v(17).d2(), 0); // Σ s
    for k in 0..top_k {
        fconst(&mut a, 16, f32::NEG_INFINITY);
        a.mov_imm(X25, 0);
        a.mov_imm(X24, 0);
        let ls = a.label();
        let skip = a.label();
        a.bind(ls);
        a.ldr(s(0), idx_scaled(X22, X24));
        a.fcmp(s(0), Some(s(16)));
        a.ble(skip);
        a.fmov(s(16), s(0));
        a.mov(X25, X24);
        a.bind(skip);
        a.add(X24, X24, 1u64);
        a.cmp(X24, experts as u64);
        a.blo(ls);
        fconst(&mut a, 0, f32::NEG_INFINITY);
        a.str(s(0), idx_scaled(X22, X25));
        a.str(X25, mem(SP, (8 * k) as i64));
        a.ldr(s(0), idx_scaled(X21, X25));
        subs.sigmoid(&mut a);
        a.str(s(0), mem(SP, (8 * top_k + 4 * k) as i64));
        a.fadd(s(17), s(17), s(0));
    }
    fconst(&mut a, 1, 1e-20);
    a.fadd(s(17), s(17), s(1));
    lds(&mut a, 18, RouteCall::SCALING);
    for k in 0..top_k {
        let off = (8 * top_k + 4 * k) as i64;
        a.ldr(s(0), mem(SP, off));
        a.fdiv(s(0), s(0), s(17));
        a.fmul(s(0), s(0), s(18));
        rbf(&mut a, 0);
        a.str(s(0), mem(SP, off));
    }
    // bubble sort by id
    for pass in 0..top_k {
        for k in 0..top_k.saturating_sub(1 + pass) {
            let keep = a.label();
            a.ldr(X9, mem(SP, (8 * k) as i64));
            a.ldr(X10, mem(SP, (8 * (k + 1)) as i64));
            a.cmp(X9, X10);
            a.bls(keep);
            a.str(X10, mem(SP, (8 * k) as i64));
            a.str(X9, mem(SP, (8 * (k + 1)) as i64));
            let (o1, o2) = ((8 * top_k + 4 * k) as i64, (8 * top_k + 4 * (k + 1)) as i64);
            a.ldr(s(0), mem(SP, o1));
            a.ldr(s(1), mem(SP, o2));
            a.str(s(1), mem(SP, o1));
            a.str(s(0), mem(SP, o2));
            a.bind(keep);
        }
    }
    ldx(&mut a, X9, RouteCall::IDS);
    mul_c(&mut a, X10, X20, (4 * top_k) as u64);
    a.add(X9, X9, X10);
    ldx(&mut a, X11, RouteCall::PROBS);
    a.add(X11, X11, X10);
    for k in 0..top_k {
        a.ldr(X12, mem(SP, (8 * k) as i64));
        a.str(W12, mem(X9, (4 * k) as i64));
        a.ldr(s(0), mem(SP, (8 * top_k + 4 * k) as i64));
        a.str(s(0), mem(X11, (4 * k) as i64));
    }
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

/// `(call: *const CombineCall, token t)`: `out[d] = bf16(Σ_k p_k·e_k[d])`, products then sums in
/// f32, slot order.
pub fn combine(top_k: usize) -> Res<Vec<u8>> {
    let mut a = Asm::new();
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X21, CombineCall::PTRS);
    mul_c(&mut a, X9, X20, (8 * top_k) as u64);
    a.add(X21, X21, X9);
    ldx(&mut a, X22, CombineCall::PROBS);
    mul_c(&mut a, X9, X20, (4 * top_k) as u64);
    a.add(X22, X22, X9);
    ldx(&mut a, X23, CombineCall::OUT);
    ldx(&mut a, X24, CombineCall::LAT);
    a.mul(X9, X24, X20);
    a.add(X23, X23, X9.lsl(1));
    a.mov_imm(X25, 0);
    let ld = a.label();
    a.bind(ld);
    a.movi(v(16).d2(), 0);
    for k in 0..top_k {
        a.ldr(X9, mem(X21, (8 * k) as i64));
        a.ldrh(W16, idx_scaled(X9, X25));
        a.lsl(W16, W16, 16);
        a.fmov_from_gp(s(17), W16);
        a.ldr(s(18), mem(X22, (4 * k) as i64));
        a.fmul(s(17), s(17), s(18));
        a.fadd(s(16), s(16), s(17));
    }
    stbf(&mut a, 16, post(X23, 2));
    a.add(X25, X25, 1u64);
    a.cmp(X25, X24);
    a.blo(ld);
    f.leave(&mut a);
    a.ret();
    finish(a)
}

/// `(call: *const ArgmaxCall, _)`: the first index of the largest of `n` bf16 values.
pub fn argmax() -> Res<Vec<u8>> {
    let mut a = Asm::new();
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X21, ArgmaxCall::X);
    ldx(&mut a, X22, ArgmaxCall::N);
    fconst(&mut a, 16, f32::NEG_INFINITY);
    a.mov_imm(X23, 0);
    a.mov_imm(X24, 0);
    let l = a.label();
    let skip = a.label();
    a.bind(l);
    a.ldrh(W16, idx_scaled(X21, X24));
    a.lsl(W16, W16, 16);
    a.fmov_from_gp(s(0), W16);
    a.fcmp(s(0), Some(s(16)));
    a.ble(skip);
    a.fmov(s(16), s(0));
    a.mov(X23, X24);
    a.bind(skip);
    a.add(X24, X24, 1u64);
    a.cmp(X24, X22);
    a.blo(l);
    ldx(&mut a, X9, ArgmaxCall::OUT);
    a.str(W23, at(X9));
    f.leave(&mut a);
    a.ret();
    finish(a)
}

#[cfg(test)]
/// `(call: *const SinCosCall, i)`: `sin[i], cos[i]` of `x[i]` (the test hook of [`sincos_body`]).
pub fn sincos_test() -> Res<Vec<u8>> {
    let mut a = Asm::new();
    let mut subs = Subs::new(&mut a);
    let f = scalar_enter(&mut a, 0);
    ldx(&mut a, X9, SinCosCall::X);
    a.ldr(s(0), idx_scaled(X9, X20));
    subs.sincos(&mut a);
    ldx(&mut a, X9, SinCosCall::SIN);
    a.str(s(0), idx_scaled(X9, X20));
    ldx(&mut a, X9, SinCosCall::COS);
    a.str(s(1), idx_scaled(X9, X20));
    f.leave(&mut a);
    a.ret();
    subs.bind(&mut a);
    finish(a)
}

// Immediate helpers through x16 (never live across them).
fn mov_c(a: &mut Asm, rd: R, imm: u64) {
    a.mov_imm(rd, imm);
}
fn add_c(a: &mut Asm, rd: R, rn: R, imm: i64) {
    crate::jit::arch::aarch64::util::add_imm(a, rd, rn, imm, X16);
}
fn sub_c(a: &mut Asm, rd: R, rn: R, imm: i64) {
    add_c(a, rd, rn, -imm);
}
fn mul_c(a: &mut Asm, rd: R, rn: R, imm: u64) {
    crate::jit::arch::aarch64::util::mul_imm(a, rd, rn, imm, X16);
}
fn madd_c(a: &mut Asm, rd: R, rn: R, imm: u64, ra: R) {
    crate::jit::arch::aarch64::util::madd_imm(a, rd, rn, imm, ra, X16);
}

#[cfg(test)]
mod isa_bench {
    //! `cargo test --release --lib olala::a64::isa_bench -- --ignored --nocapture`: the throughput
    //! of the multiply-accumulate instructions the linear kernels could use, 16 independent
    //! accumulators, one thread.
    use super::*;

    fn kernel(op: &dyn Fn(&mut Asm, u8)) -> super::super::Kern {
        let mut a = Asm::new();
        a.ldr(X2, at(X0));
        for r in 16..32u8 {
            a.movi(v(r).d2(), 0);
        }
        a.movi(v(0).d2(), 0);
        a.movi(v(1).d2(), 0);
        let top = a.label();
        a.bind(top);
        for r in 16..32u8 {
            op(&mut a, r);
        }
        a.subs(X2, X2, 1u64);
        a.bne(top);
        a.ret();
        super::super::Kern::new(finish(a).map_err(super::super::err)).unwrap()
    }

    #[test]
    #[ignore]
    fn isa_throughput() {
        let ops: Vec<(&str, usize, Box<dyn Fn(&mut Asm, u8)>)> = vec![
            (
                "fmla .4s",
                4,
                Box::new(|a: &mut Asm, r| a.fmla(v(r).s4(), v(0).s4(), v(1).s4())),
            ),
            (
                "bfmlalb",
                4,
                Box::new(|a: &mut Asm, r| a.bfmlalb(v(r).s4(), v(0).h8(), v(1).h8())),
            ),
            (
                "bfdot",
                8,
                Box::new(|a: &mut Asm, r| a.bfdot(v(r).s4(), v(0).h8(), v(1).h8())),
            ),
            (
                "bfmmla",
                16,
                Box::new(|a: &mut Asm, r| a.bfmmla(v(r).s4(), v(0).h8(), v(1).h8())),
            ),
            (
                "sdot",
                16,
                Box::new(|a: &mut Asm, r| a.sdot(v(r).s4(), v(0).b16(), v(1).b16())),
            ),
            (
                "sdot elem",
                16,
                Box::new(|a: &mut Asm, r| a.sdot(v(r).s4(), v(0).b16(), v(1).s(2))),
            ),
            (
                "smmla",
                32,
                Box::new(|a: &mut Asm, r| a.smmla(v(r).s4(), v(0).b16(), v(1).b16())),
            ),
            (
                "shll",
                0,
                Box::new(|a: &mut Asm, r| a.shll(v(r).s4(), v(0).h4())),
            ),
            (
                "zip1 .2d",
                0,
                Box::new(|a: &mut Asm, r| a.zip1(v(r).d2(), v(0).d2(), v(1).d2())),
            ),
            // Mixes (MAC/ns of the product alone; compare with the pure rows): does the other op
            // share its pipes? The other op writes v2..v7 only (v8..v15 are
            // callee-saved).
            (
                "sdot+shl/2",
                16,
                Box::new(|a: &mut Asm, r| {
                    a.sdot(v(r).s4(), v(0).b16(), v(1).s(2));
                    if r % 2 == 0 {
                        a.shl(v(2 + (r - 16) % 6).b16(), v(1).b16(), 4);
                    }
                }),
            ),
            (
                "sdot+movi0/2",
                16,
                Box::new(|a: &mut Asm, r| {
                    a.sdot(v(r).s4(), v(0).b16(), v(1).s(2));
                    if r % 2 == 0 {
                        a.movi(v(2 + (r - 16) % 6).d2(), 0);
                    }
                }),
            ),
            (
                "sdot+fmul/2",
                16,
                Box::new(|a: &mut Asm, r| {
                    a.sdot(v(r).s4(), v(0).b16(), v(1).s(2));
                    if r % 2 == 0 {
                        a.fmul(v(2 + (r - 16) % 6).s4(), v(0).s4(), v(1).s4());
                    }
                }),
            ),
            (
                "smmla+shl",
                32,
                Box::new(|a: &mut Asm, r| {
                    a.smmla(v(r).s4(), v(0).b16(), v(1).b16());
                    a.shl(v(2 + (r - 16) % 6).b16(), v(1).b16(), 4);
                }),
            ),
            (
                "smmla+fmul",
                32,
                Box::new(|a: &mut Asm, r| {
                    a.smmla(v(r).s4(), v(0).b16(), v(1).b16());
                    a.fmul(v(2 + (r - 16) % 6).s4(), v(0).s4(), v(1).s4());
                }),
            ),
            (
                "smmla+zip/2",
                32,
                Box::new(|a: &mut Asm, r| {
                    a.smmla(v(r).s4(), v(0).b16(), v(1).b16());
                    if r % 2 == 0 {
                        a.zip1(v(2 + (r - 16) % 6).d2(), v(0).d2(), v(1).d2());
                    }
                }),
            ),
        ];
        for (name, macs, op) in ops.iter().chain(ops.iter()) {
            let k = kernel(op.as_ref());
            let iters: u64 = 4_000_000;
            unsafe { k.call(&iters as *const u64, 0) };
            let t = std::time::Instant::now();
            unsafe { k.call(&iters as *const u64, 0) };
            let ns = t.elapsed().as_secs_f64() * 1e9 / (iters as f64 * 16.0);
            eprintln!(
                "{name:10} {:.3} ns/insn, {:.2} insn/ns, {:.1} MAC/ns",
                ns,
                1.0 / ns,
                *macs as f64 / ns
            );
        }
    }
}

#[cfg(test)]
mod lin_bench {
    //! `cargo test --release --lib olala::a64::lin_bench -- --ignored --nocapture`: the bf16
    //! `linear` on the shape of `experts_out` (256 experts, n 384, k 768, `rows` rows each),
    //! one thread and `OLALA_LB_THREADS` threads, cold (four layers of weights, 604 MB, each
    //! read once) and warm (every task on expert 0's weights).
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    #[ignore]
    fn experts_out_shape() {
        let k = super::super::Kern::new(
            linear(LinSpec {
                a_f32: false,
                w_f32: false,
                out: LinOut::Bf16,
            })
            .map_err(super::super::err),
        )
        .unwrap();
        let (e, n, kd, layers) = (256usize, 384usize, 768usize, 4usize);
        let threads: usize = std::env::var("OLALA_LB_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let w: Vec<u16> = vec![0x3f80; layers * e * n * kd + 64];
        for rows in [12usize, 16, 4] {
            let a: Vec<u16> = vec![0x3f80; e * rows * kd + 64];
            let mut o: Vec<u16> = vec![0; e * rows * n];
            // OLALA_LB_WOFF / OLALA_LB_AOFF: byte offsets (even) of the weights and of A, to see
            // misalignment.
            let off = |v: &str| {
                std::env::var(v)
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(0)
            };
            let (wp, ap, op) = (
                w.as_ptr() as usize + off("OLALA_LB_WOFF"),
                a.as_ptr() as usize + off("OLALA_LB_AOFF"),
                o.as_mut_ptr() as usize,
            );
            let tasks_per = n / 16;
            // Persistent threads (as the engine's team): `reps` passes over the layers, a barrier
            // between layers.
            let reps = 8usize;
            let claim: usize = std::env::var("OLALA_LB_CLAIM")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1);
            let run = |nt: usize, warm: bool| -> f64 {
                let next: Vec<AtomicUsize> =
                    (0..reps * layers).map(|_| AtomicUsize::new(0)).collect();
                let bar = std::sync::Barrier::new(nt);
                let t0 = std::time::Instant::now();
                std::thread::scope(|sc| {
                    for _ in 0..nt {
                        sc.spawn(|| {
                            for pass in 0..reps * layers {
                                let l = pass % layers;
                                // OLALA_LB_CLAIM=c: c consecutive tasks per atomic claim (the
                                // engine: 1).
                                let mut mine = 0..0;
                                loop {
                                    let i = match mine.next() {
                                        Some(i) => i,
                                        None => {
                                            let i0 = next[pass].fetch_add(claim, Ordering::Relaxed);
                                            mine = i0..(i0 + claim).min(e * tasks_per);
                                            match mine.next() {
                                                Some(i) => i,
                                                None => break,
                                            }
                                        }
                                    };
                                    let (x, task) = (i / tasks_per, i % tasks_per);
                                    let wx = if warm { 0 } else { l * e + x };
                                    let call = LinCall {
                                        a: (ap + 2 * x * rows * kd) as *const u8,
                                        w: (wp + 2 * wx * n * kd) as *const u8,
                                        out: (op + 2 * x * rows * n) as *mut u8,
                                        m: rows,
                                        k: kd,
                                        n,
                                        lda: kd,
                                        ldo: n,
                                    };
                                    unsafe { k.call(&call, task) };
                                }
                                bar.wait();
                            }
                        });
                    }
                });
                t0.elapsed().as_secs_f64() / (reps * layers) as f64
            };
            for (nt, warm) in [(1, false), (1, true), (threads, false), (threads, true)] {
                run(nt, warm);
                let sec = run(nt, warm);
                let macs = (e * rows * n * kd) as f64;
                let bytes = (e * n * kd * 2) as f64;
                eprintln!(
                    "rows {rows:2} threads {nt:2} {}: {:.3} ms/layer, {:.1} MAC/ns ({:.1} per thread), weights {:.1} GB/s",
                    if warm { "warm" } else { "cold" },
                    sec * 1e3,
                    macs / sec / 1e9,
                    macs / sec / 1e9 / nt as f64,
                    bytes / sec / 1e9
                );
            }
        }
    }
}

#[cfg(test)]
mod q4_tests {
    //! The Q4 micro-kernel of 5..8 rows against the 4-row kernel on the same rows, bit for bit.
    use super::*;
    type MicroFn = unsafe extern "C" fn(*const u8, *const u8, *mut u8);

    #[test]
    fn q4_micro8_same_bits_as_four_rows() {
        use crate::jit::int8::{a_row_bytes, pack_q4, GROUP};
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for &k in &[384usize, 768, 1536] {
            let lda = a_row_bytes(k);
            let ldo = 40usize; // bf16 per output row (16 used)
                               // 16 weight rows × k (bf16), packed.
            let w: Vec<u16> = (0..16 * k)
                .map(|_| {
                    let f = ((rnd() % 2001) as f32 - 1000.0) * 1e-3;
                    (f.to_bits() >> 16) as u16
                })
                .collect();
            let wp = pack_q4(&w, 16, k);
            // 8 rows of A: k int8 codes then k/32 f32 scales.
            let mut a = vec![0u8; 8 * lda];
            for r in 0..8 {
                for j in 0..k {
                    a[r * lda + j] = rnd() as u8;
                }
                for g in 0..k / GROUP {
                    let sc = 1e-3 * (1 + rnd() % 1000) as f32;
                    a[r * lda + k + 4 * g..r * lda + k + 4 * g + 4]
                        .copy_from_slice(&sc.to_le_bytes());
                }
            }
            let kern = |mr: usize| {
                super::super::Kern::new(q4_micro(mr, k, 2 * ldo).map_err(super::super::err))
                    .unwrap()
            };
            let ks: Vec<_> = (1..=8).map(kern).collect();
            let f = |mr: usize| -> MicroFn { unsafe { std::mem::transmute(ks[mr - 1].f) } };
            for mr in 5..=8usize {
                let mut o8 = vec![0x7fc1u16; 8 * ldo];
                let mut o4 = vec![0x7fc1u16; 8 * ldo];
                unsafe {
                    f(mr)(a.as_ptr(), wp.as_ptr(), o8.as_mut_ptr() as *mut u8);
                    f(4)(a.as_ptr(), wp.as_ptr(), o4.as_mut_ptr() as *mut u8);
                    f(mr - 4)(
                        a.as_ptr().add(4 * lda),
                        wp.as_ptr(),
                        o4.as_mut_ptr().add(4 * ldo) as *mut u8,
                    );
                }
                assert_eq!(o8, o4, "k {k}, {mr} rows");
                assert!(o8[..16].iter().any(|&x| x != 0), "k {k}: all zero");
            }
        }
    }
}

#[cfg(test)]
mod vec_tests {
    //! The vector kernels against their scalar witnesses, bit for bit.
    use super::*;

    fn kern(b: Res<Vec<u8>>) -> super::super::Kern {
        super::super::Kern::new(b.map_err(super::super::err)).unwrap()
    }
    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }
    fn bf(x: f32) -> u16 {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }

    #[test]
    fn nn_acc_split_k_same_bits_as_one_call() {
        let one = NnSpec {
            b_bf16: true,
            rs: false,
            sk: false,
            beta: false,
            acc: false,
            b_i8: false,
            cs: false,
        };
        let (k1, k2) = (kern(nn(one)), kern(nn(NnSpec { acc: true, ..one })));
        let mut rng = Rng(21);
        for (m, n, kk, cut) in [
            (64usize, 128usize, 1040usize, 512usize),
            (4, 128, 100, 48),
            (12, 48, 777, 256),
            (64, 128, 2048, 1024),
        ] {
            let a: Vec<f32> = (0..m * kk).map(|_| rng.f()).collect();
            let b: Vec<u16> = (0..kk * n).map(|_| bf(rng.f())).collect();
            let mut c1 = vec![0f32; m * n];
            let mut c2 = vec![0f32; m * n];
            let call = |c: &mut Vec<f32>, k0: usize, len: usize| NnCall {
                a: a[k0..].as_ptr(),
                b: b[k0 * n..].as_ptr() as _,
                c: c.as_mut_ptr(),
                m,
                k: len,
                n,
                ars: kk,
                aks: 1,
                ldb: n,
                ldc: n,
                rs: std::ptr::null(),
                sk: std::ptr::null(),
                beta: 0.0,
            };
            unsafe { k1.call(&call(&mut c1, 0, kk), 0) };
            let mut k0 = 0;
            while k0 < kk {
                let len = cut.min(kk - k0);
                let cl = call(&mut c2, k0, len);
                unsafe {
                    if k0 == 0 {
                        k1.call(&cl, 0)
                    } else {
                        k2.call(&cl, 0)
                    }
                };
                k0 += len;
            }
            let b1: Vec<u32> = c1.iter().map(|x| x.to_bits()).collect();
            let b2: Vec<u32> = c2.iter().map(|x| x.to_bits()).collect();
            assert_eq!(b1, b2, "nn acc m {m} n {n} k {kk} cut {cut}");
        }
    }

    #[test]
    fn nn_a4_same_bits_as_plain() {
        let mut rng = Rng(33);
        for spec in [
            NnSpec {
                b_bf16: true,
                rs: false,
                sk: false,
                beta: false,
                acc: false,
                b_i8: false,
                cs: false,
            },
            NnSpec {
                b_bf16: false,
                rs: true,
                sk: false,
                beta: true,
                acc: false,
                b_i8: false,
                cs: false,
            },
            NnSpec {
                b_bf16: true,
                rs: false,
                sk: true,
                beta: false,
                acc: false,
                b_i8: false,
                cs: false,
            },
            NnSpec {
                b_bf16: true,
                rs: false,
                sk: false,
                beta: false,
                acc: true,
                b_i8: false,
                cs: false,
            },
        ] {
            let (k1, k2) = (
                kern(nn_opts(spec, false, None)),
                kern(nn_opts(spec, true, Some(256))),
            );
            for (m, n, kk, aks) in [
                (4usize, 1024usize, 128usize, 1usize),
                (64, 128, 1040, 1),
                (8, 48, 777, 1),
                (4, 32, 100, 1),
                (4, 16, 64, 3),
            ] {
                let ars = kk * aks;
                let a: Vec<f32> = (0..m * ars).map(|_| rng.f()).collect();
                let bw = if spec.b_bf16 { 1 } else { 2 };
                let b: Vec<u16> = (0..kk * n * bw).map(|_| bf(rng.f())).collect();
                let rs: Vec<f32> = (0..m).map(|_| rng.f()).collect();
                let sk: Vec<f32> = (0..kk).map(|_| rng.f()).collect();
                let c0: Vec<f32> = (0..m * n).map(|_| rng.f()).collect();
                let (mut c1, mut c2) = (c0.clone(), c0.clone());
                let call = |c: &mut Vec<f32>| NnCall {
                    a: a.as_ptr(),
                    b: b.as_ptr() as _,
                    c: c.as_mut_ptr(),
                    m,
                    k: kk,
                    n,
                    ars,
                    aks,
                    ldb: n,
                    ldc: n,
                    rs: rs.as_ptr(),
                    sk: sk.as_ptr(),
                    beta: 0.5,
                };
                unsafe { k1.call(&call(&mut c1), 0) };
                unsafe { k2.call(&call(&mut c2), 0) };
                let b1: Vec<u32> = c1.iter().map(|x| x.to_bits()).collect();
                let b2: Vec<u32> = c2.iter().map(|x| x.to_bits()).collect();
                assert_eq!(b1, b2, "nn a4 {spec:?} m {m} n {n} k {kk} aks {aks}");
                assert_ne!(c1, c0);
            }
        }
    }

    #[test]
    fn softmax_vector_same_bits_as_scalar() {
        let (ks, kv) = (kern(softmax_s(4)), kern(softmax_v(4)));
        let mut rng = Rng(5);
        for cols in [1usize, 3, 4, 5, 8, 33, 100, 1029] {
            for pos_first in [0usize, 3, cols / 2, cols] {
                for amp in [1.0f32, 60.0, 5000.0, 1e5] {
                    let (rows, ldg) = (8usize, cols + 3);
                    let g: Vec<f32> = (0..rows * ldg).map(|_| rng.f() * amp).collect();
                    let (mut g1, mut g2) = (g.clone(), g.clone());
                    let c1 = SoftmaxCall {
                        g: g1.as_mut_ptr(),
                        rows,
                        cols,
                        ldg,
                        pos_first,
                        scale: 0.0884,
                        cap: 150.0,
                        tables: tables(),
                    };
                    let c2 = SoftmaxCall {
                        g: g2.as_mut_ptr(),
                        rows,
                        cols,
                        ldg,
                        pos_first,
                        scale: 0.0884,
                        cap: 150.0,
                        tables: tables(),
                    };
                    unsafe { ks.call(&c1, 0) };
                    unsafe { kv.call(&c2, 0) };
                    let b1: Vec<u32> = g1.iter().map(|x| x.to_bits()).collect();
                    let b2: Vec<u32> = g2.iter().map(|x| x.to_bits()).collect();
                    assert_eq!(
                        b1, b2,
                        "softmax vec cols {cols} pos_first {pos_first} amp {amp}"
                    );
                    assert_ne!(g1, g);
                }
            }
        }
    }

    #[test]
    fn m_out_vector_same_bits_as_scalar() {
        let (h, p, n, r, tmax) = (3usize, 64usize, 128usize, 4usize, 70usize);
        let g = MGeom {
            h,
            p,
            n,
            r,
            angles: 32,
            tmax,
            emax: e_of(tmax, r),
        };
        let lay = g.layout();
        let (ks, kv) = (kern(m_out_s(g)), kern(m_out_v(g)));
        let mut rng = Rng(11);
        let per_head = 2 * p + 3;
        // z: ordinary values, then the edges of exp's range (|z·mimo_z| around 88, 104, huge, inf,
        // NaN).
        let edges = [
            0.0f32,
            -0.0,
            87.9,
            -87.9,
            88.5,
            -88.5,
            104.0,
            -104.0,
            1e14,
            -1e14,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e-30,
        ];
        let ldu = h * per_head + 5;
        let u: Vec<u16> = (0..tmax * ldu)
            .map(|i| {
                if i % 7 == 3 {
                    bf(edges[(i / 7) % edges.len()])
                } else {
                    bf(4.0 * rng.f())
                }
            })
            .collect();
        let mut ws: Vec<f32> = (0..h * lay.len).map(|_| 3.0 * rng.f()).collect();
        for x in ws.iter_mut().step_by(97) {
            *x = 1e14;
        }
        let dd: Vec<f32> = (0..h).map(|_| rng.f()).collect();
        let mz: Vec<f32> = (0..h * r * p)
            .map(|i| if i % 5 == 0 { 1.0 } else { 2.0 * rng.f() })
            .collect();
        let mo: Vec<f32> = (0..h * r * p).map(|_| rng.f()).collect();
        for t in [1usize, 5, 64, tmax] {
            let mut ys = vec![0u16; t * h * p];
            let mut yv = vec![0u16; t * h * p];
            for (k, y) in [(&ks, &mut ys), (&kv, &mut yv)] {
                let call = MOutCall {
                    ws: ws.as_mut_ptr(),
                    ws_stride: 4 * lay.len,
                    t,
                    u: u.as_ptr(),
                    ldu,
                    d: dd.as_ptr(),
                    mimo_z: mz.as_ptr(),
                    mimo_o: mo.as_ptr(),
                    y: y.as_mut_ptr(),
                    ldy: h * p,
                    tables: tables(),
                };
                for j in 0..h {
                    unsafe { k.call(&call, j) };
                }
            }
            let diff = ys.iter().zip(&yv).filter(|(a, b)| a != b).count();
            assert_eq!(
                diff,
                0,
                "t {t}: {diff} of {} differ; first {:?}",
                ys.len(),
                ys.iter().zip(&yv).position(|(a, b)| a != b)
            );
        }
    }

    /// `m_prep` at `OLALA_MVEC` levels 2 (angles) and 3 (angles + ranks) against level 0 (scalar),
    /// bit for bit: the workspace, θ, and the carried k and v, for several block lengths, with
    /// dt, A, trap and the angle inputs at the edges (0, ±1e-30, huge, ±inf) and θ starting at
    /// ±π and beyond.
    #[test]
    fn m_prep_vector_same_bits_as_scalar() {
        let (h, p, n, r, angles, tmax) = (3usize, 64usize, 128usize, 4usize, 32usize, 64usize);
        let g = MGeom {
            h,
            p,
            n,
            r,
            angles,
            tmax,
            emax: e_of(tmax, r),
        };
        let lay = g.layout();
        let ks: Vec<_> = [0u32, 2, 3].iter().map(|&l| kern(m_prep_l(g, l))).collect();
        let mut rng = Rng(29);
        let per_head = 2 * p + 3;
        let ldu = h * per_head + 5;
        let edges = [
            0.0f32,
            -0.0,
            1e-30,
            -1e-30,
            9.0,
            -9.0,
            30.0,
            -30.0,
            1e14,
            -1e14,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        // u: x (p..2p), then dt, A_raw, trap at 2p, 2p+1, 2p+2; every 9th token's dt / A / trap at
        // the edges.
        let u: Vec<u16> = (0..tmax * ldu)
            .map(|i| {
                let (tk, c) = (i / ldu, (i % ldu) % per_head);
                // finite edges only here: an infinite dt would make θ NaN for the rest of the block
                if c >= 2 * p && tk % 9 == 4 {
                    bf(edges[(i / 3) % 8])
                } else {
                    bf(3.0 * rng.f())
                }
            })
            .collect();
        let ldd = 2 * r * n + 3;
        let dynv: Vec<u16> = (0..tmax * ldd)
            .map(|i| {
                if i % 211 == 7 {
                    bf(1e14)
                } else {
                    bf(2.0 * rng.f())
                }
            })
            .collect();
        let lda = angles + 3;
        let ang: Vec<u16> = (0..tmax * lda)
            .map(|i| {
                if i % 5 == 2 {
                    bf(edges[(i / 5) % edges.len()])
                } else {
                    bf(4.0 * rng.f())
                }
            })
            .collect();
        let dt_bias: Vec<f32> = (0..h).map(|_| rng.f()).collect();
        let b_bias: Vec<f32> = (0..h * r * n).map(|_| rng.f()).collect();
        let c_bias: Vec<f32> = (0..h * r * n).map(|_| rng.f()).collect();
        let mimo_x: Vec<f32> = (0..h * r * p).map(|_| 2.0 * rng.f()).collect();
        let theta0: Vec<f32> = (0..h * angles)
            .map(|i| match i % 7 {
                0 => std::f32::consts::PI,
                1 => -std::f32::consts::PI,
                2 => 0.0,
                _ => 4.0 * rng.f(),
            })
            .collect();
        let kcar0: Vec<f32> = (0..h * r * n).map(|_| rng.f()).collect();
        let vcar0: Vec<f32> = (0..h * r * p).map(|_| rng.f()).collect();
        let ws0: Vec<f32> = (0..h * lay.len).map(|i| i as f32 * 0.5).collect();
        for t in [1usize, 2, 5, 33, 63, 64] {
            let mut outs = Vec::new();
            for k in &ks {
                let (mut theta, mut kcar, mut vcar, mut ws) =
                    (theta0.clone(), kcar0.clone(), vcar0.clone(), ws0.clone());
                // two blocks in a row, so the carried θ, k and v of the first feed the second
                for blk in 0..2 {
                    let call = MPrepCall {
                        u: u.as_ptr(),
                        ldu,
                        dyn_: dynv.as_ptr(),
                        ldd,
                        ang: ang.as_ptr(),
                        lda,
                        dt_bias: dt_bias.as_ptr(),
                        b_bias: b_bias.as_ptr(),
                        c_bias: c_bias.as_ptr(),
                        mimo_x: mimo_x.as_ptr(),
                        theta: theta.as_mut_ptr(),
                        kcar: kcar.as_mut_ptr(),
                        vcar: vcar.as_mut_ptr(),
                        ws: ws.as_mut_ptr(),
                        ws_stride: 4 * lay.len,
                        t: if blk == 0 { t } else { tmax - t + 1 },
                        tables: tables(),
                    };
                    for j in 0..h {
                        unsafe { k.call(&call, j) };
                    }
                }
                assert!(
                    theta.iter().all(|x| x.is_finite()),
                    "θ not finite: the test lost its coverage"
                );
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                outs.push([bits(&ws), bits(&theta), bits(&kcar), bits(&vcar)]);
            }
            for (li, o) in outs.iter().enumerate().skip(1) {
                for (name, (a, b)) in ["ws", "theta", "kcar", "vcar"]
                    .iter()
                    .zip(outs[0].iter().zip(o))
                {
                    let diff = a.iter().zip(b).filter(|(x, y)| x != y).count();
                    let first = a.iter().zip(b).position(|(x, y)| x != y);
                    assert_eq!(
                        diff,
                        0,
                        "level {} t {t} {name}: {diff} of {} differ; first {first:?}",
                        [0, 2, 3][li],
                        a.len()
                    );
                }
            }
        }
    }
}
