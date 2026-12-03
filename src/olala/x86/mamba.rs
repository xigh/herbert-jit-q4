//! The Mamba-3 kernels of Olala on x86-64 (`m_prep`, `m_weights`, `m_out`): the counterparts of
//! `a64::m_prep`, `a64::m_weights`, `a64::m_out`, operation for operation (the same order, the same
//! roundings; the wrap of the angles `θ − k·2π` fused as AArch64's `fmsub`, `m_out`'s accumulation
//! fused as its `fmadd`). Scalar VEX code.
//!
//! Registers, the three kernels: `rbx` the call, `rbp` the head j, `rdi` the tables, `r12` the
//! head's workspace, `r13` T, `r14` the token t. Floats that live across a subroutine in
//! `xmm8`–`xmm11` (AArch64's `s16`…), the loops without calls in `xmm0`–`xmm6` (`s24`…`s30`).
use super::super::calls::*;
use super::{build, fconst, fld, fneg, ldbf, mvec, scalar_enter, stbf, Res, Subs, R};
use iced_x86::code_asm::*;

/// `[r12 + idx·scale + 4·off + extra]`, a workspace element (`off` in f32 elements).
fn wsm(idx: AsmRegister64, scale: u32, off: usize, extra: i32) -> AsmMemoryOperand {
    dword_ptr(r12 + idx * scale + ((4 * off) as i32 + extra))
}

/// `(call: *const MPrepCall, head j)`: see `a64::m_prep`. Here `r8` the head's θ (then the Q row in
/// the ranks), `r9` the token's row of u, `r10` its row of angles, `r15` E, then the angle index,
/// then e; cos and sin of the angles at `[rsp]`, `[rsp + 4·angles]`.
pub fn m_prep(g: MGeom) -> Res<Vec<u8>> {
    let lv = if vec_geom(g) { mvec::level() } else { 0 };
    m_prep_l(g, lv)
}

/// [`m_prep`] at a level of `mvec` (0 scalar; ≥ 2 the angles eight at a time; ≥ 3 the element loops
/// too, the keys of the four ranks in a stack tile `[R][N]` stored into Kt's four adjacent columns
/// by 4×4 transposes).
pub fn m_prep_l(g: MGeom, lv: u8) -> Res<Vec<u8>> {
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
    let (va, ve) = (lv >= 2, lv >= 3);
    let pool = mvec::Pool::new((8 * angles) as i32);
    let ktmp = (8 * angles + mvec::POOL_BYTES) as i32;
    build(|a| -> R {
        let mut subs = Subs::new(a);
        let mut slow = a.create_label();
        let locals =
            8 * angles + if va { mvec::POOL_BYTES } else { 0 } + if ve { 4 * r * n } else { 0 };
        let f = scalar_enter(a, locals)?;
        a.mov(rdi, fld(MPrepCall::TABLES))?;
        if va {
            pool.fill(a)?;
            mvec::load_table(a, &pool)?;
        }
        a.mov(r12, fld(MPrepCall::WS))?;
        a.mov(rax, fld(MPrepCall::WS_STRIDE))?;
        a.imul_2(rax, rbp)?;
        a.add(r12, rax)?;
        a.mov(r13, fld(MPrepCall::T))?;
        // E = round16((T + 1)·R) into r15.
        a.lea(r15, qword_ptr(r13 + 1))?;
        a.imul_3(r15, r15, r as i32)?;
        a.add(r15, 15)?;
        a.and(r15, -16)?;
        // Carry rows: Kt[nn][rr] = kcar[j][rr][nn], V[rr][pp] = vcar[j][rr][pp].
        a.imul_3(rsi, rbp, (4 * r * n) as i32)?;
        a.add(rsi, fld(MPrepCall::KCAR))?;
        for rr in 0..r {
            a.lea(r11, qword_ptr(r12 + (4 * (lay.kt + rr)) as i32))?;
            a.mov(ecx, n as u32)?;
            let mut l = a.create_label();
            a.set_label(&mut l)?;
            a.vmovss(xmm1, dword_ptr(rsi))?;
            a.add(rsi, 4)?;
            a.vmovss(dword_ptr(r11), xmm1)?;
            a.add(r11, (4 * emax) as i32)?;
            a.dec(rcx)?;
            a.jne(l)?;
        }
        a.imul_3(rsi, rbp, (4 * r * p) as i32)?;
        a.add(rsi, fld(MPrepCall::VCAR))?;
        a.lea(r11, qword_ptr(r12 + (4 * lay.v) as i32))?;
        a.mov(ecx, (r * p) as u32)?;
        let mut lv = a.create_label();
        a.set_label(&mut lv)?;
        a.vmovss(xmm1, dword_ptr(rsi))?;
        a.add(rsi, 4)?;
        a.vmovss(dword_ptr(r11), xmm1)?;
        a.add(r11, 4)?;
        a.dec(rcx)?;
        a.jne(lv)?;
        // Padding: columns e in (T+1)R..E of Kt, rows of V, entries of cvec (e in r9).
        a.lea(r9, qword_ptr(r13 + 1))?;
        a.imul_3(r9, r9, r as i32)?;
        let mut pad_done = a.create_label();
        let mut pad = a.create_label();
        a.cmp(r9, r15)?;
        a.jae(pad_done)?;
        a.set_label(&mut pad)?;
        a.lea(r11, qword_ptr(r12 + r9 * 4 + (4 * lay.kt) as i32))?;
        a.mov(ecx, n as u32)?;
        let mut lk = a.create_label();
        a.set_label(&mut lk)?;
        a.mov(dword_ptr(r11), 0)?;
        a.add(r11, (4 * emax) as i32)?;
        a.dec(rcx)?;
        a.jne(lk)?;
        a.imul_3(r11, r9, (4 * p) as i32)?;
        a.lea(r11, qword_ptr(r12 + r11 + (4 * lay.v) as i32))?;
        a.mov(ecx, p as u32)?;
        let mut lp = a.create_label();
        a.set_label(&mut lp)?;
        a.mov(dword_ptr(r11), 0)?;
        a.add(r11, 4)?;
        a.dec(rcx)?;
        a.jne(lp)?;
        a.mov(wsm(r9, 4, lay.cvec, 0), 0)?;
        a.inc(r9)?;
        a.cmp(r9, r15)?;
        a.jb(pad)?;
        a.set_label(&mut pad_done)?;
        // Tokens.
        a.vxorps(xmm8, xmm8, xmm8)?; // L
        a.xor(r14d, r14d)?;
        let mut tok = a.create_label();
        let mut tok_done = a.create_label();
        a.test(r13, r13)?;
        a.je(tok_done)?;
        a.set_label(&mut tok)?;
        if va {
            a.vzeroupper()?;
        }
        // urow = u + t·ldu·2 + j·per_head·2 → r9
        a.mov(rax, fld(MPrepCall::LDU))?;
        a.imul_2(rax, r14)?;
        a.mov(r9, fld(MPrepCall::U))?;
        a.lea(r9, qword_ptr(r9 + rax * 2))?;
        a.imul_3(rax, rbp, (2 * per_head) as i32)?;
        a.add(r9, rax)?;
        // dt
        ldbf(a, xmm0, ptr(r9 + (2 * 2 * p) as i32))?;
        a.mov(rax, fld(MPrepCall::DT_BIAS))?;
        a.vmovss(xmm1, dword_ptr(rax + rbp * 4))?;
        a.vaddss(xmm0, xmm0, xmm1)?;
        subs.softplus(a)?;
        a.vmovaps(xmm9, xmm0)?; // dt
                                // a = min(−softplus(A_raw), −1e-4); L += a·dt
        ldbf(a, xmm0, ptr(r9 + (2 * (2 * p + 1)) as i32))?;
        subs.softplus(a)?;
        fneg(a, xmm0, xmm1)?;
        fconst(a, xmm1, -1e-4)?;
        a.vminss(xmm0, xmm0, xmm1)?;
        a.vmulss(xmm0, xmm0, xmm9)?;
        a.vaddss(xmm8, xmm8, xmm0)?;
        a.vmovss(wsm(r14, 4, lay.l, 0), xmm8)?;
        // trap
        ldbf(a, xmm0, ptr(r9 + (2 * (2 * p + 2)) as i32))?;
        subs.sigmoid(a)?;
        a.vmulss(xmm1, xmm0, xmm9)?;
        a.vmovss(wsm(r14, 4, lay.gam, 0), xmm1)?;
        fconst(a, xmm1, 1.0)?;
        a.vsubss(xmm0, xmm1, xmm0)?;
        a.vmulss(xmm0, xmm0, xmm9)?;
        a.vmovss(wsm(r14, 4, lay.del, 0), xmm0)?;
        // angles: θ_i += π·tanh(ang_i)·dt, wrapped; cos/sin to the locals.
        a.imul_3(r8, rbp, (4 * angles) as i32)?;
        a.add(r8, fld(MPrepCall::THETA))?;
        a.mov(rax, fld(MPrepCall::LDA))?;
        a.imul_2(rax, r14)?;
        a.mov(r10, fld(MPrepCall::ANG))?;
        a.lea(r10, qword_ptr(r10 + rax * 2))?;
        if va {
            for g8 in 0..angles / 8 {
                let o = (32 * g8) as i32;
                // xmm8 (L) and xmm9 (dt) live: ymm12–ymm15 here.
                mvec::ldbf8(a, ymm12, xmmword_ptr(r10 + (16 * g8) as i32))?;
                mvec::vtanh8(a, &pool, slow, ymm12, ymm13, ymm14, ymm15)?;
                a.vmulps(ymm13, ymm13, pool.vd(mvec::slot::PI))?;
                a.vbroadcastss(ymm14, xmm9)?;
                a.vmulps(ymm13, ymm13, ymm14)?;
                a.vaddps(ymm13, ymm13, ymmword_ptr(r8 + o))?;
                a.vdivps(ymm14, ymm13, pool.vd(mvec::slot::TAU))?;
                a.vroundps(ymm14, ymm14, 0)?;
                a.vfnmadd231ps(ymm13, ymm14, pool.vd(mvec::slot::TAU))?;
                a.vmovups(ymmword_ptr(r8 + o), ymm13)?;
                mvec::vsincos8(a, &pool, ymm13, ymm14, ymm15)?;
                a.vmovups(ymmword_ptr(rsp + o), ymm15)?;
                a.vmovups(ymmword_ptr(rsp + o + (4 * angles) as i32), ymm14)?;
            }
        } else {
            a.xor(r15d, r15d)?;
            let mut ang = a.create_label();
            a.set_label(&mut ang)?;
            ldbf(a, xmm0, ptr(r10 + r15 * 2))?;
            subs.tanh(a)?;
            fconst(a, xmm1, std::f32::consts::PI)?;
            a.vmulss(xmm0, xmm0, xmm1)?;
            a.vmulss(xmm0, xmm0, xmm9)?;
            a.vmovss(xmm1, dword_ptr(r8 + r15 * 4))?;
            a.vaddss(xmm0, xmm1, xmm0)?;
            // wrap: θ −= 2π·round(θ/2π) (nearest even, fused as fmsub)
            fconst(a, xmm2, std::f32::consts::TAU)?;
            a.vdivss(xmm3, xmm0, xmm2)?;
            a.vroundss(xmm3, xmm3, xmm3, 0)?;
            a.vfnmadd231ss(xmm0, xmm3, xmm2)?;
            a.vmovss(dword_ptr(r8 + r15 * 4), xmm0)?;
            subs.sincos(a)?;
            a.vmovss(dword_ptr(rsp + r15 * 4), xmm1)?; // cos
            a.vmovss(dword_ptr(rsp + r15 * 4 + (4 * angles) as i32), xmm0)?; // sin
            a.inc(r15)?;
            a.cmp(r15, angles as i32)?;
            a.jb(ang)?;
        }
        // ranks
        if ve {
            prep_ranks_v(a, g, &pool, ktmp)?;
        }
        for rr in 0..if ve { 0 } else { r } {
            // e = R(t+1) + rr → r15; Q row r8 = ws + 4·q + (tR + rr)·n·4
            a.lea(r15, qword_ptr(r14 + 1))?;
            a.imul_3(r15, r15, r as i32)?;
            a.add(r15, rr as i32)?;
            a.imul_3(rax, r14, r as i32)?;
            a.add(rax, rr as i32)?;
            a.imul_3(rax, rax, (4 * n) as i32)?;
            a.lea(r8, qword_ptr(r12 + rax + (4 * lay.q) as i32))?;
            // B row rsi (C row at + 2RN), biases rdx (B), r10 (C): + ((j·R + rr)·N)·4
            a.mov(rax, fld(MPrepCall::LDD))?;
            a.imul_2(rax, r14)?;
            a.mov(rsi, fld(MPrepCall::DYN))?;
            a.lea(rsi, qword_ptr(rsi + rax * 2 + (2 * rr * n) as i32))?;
            a.imul_3(rax, rbp, (4 * r * n) as i32)?;
            a.add(rax, (4 * rr * n) as i32)?;
            a.mov(rdx, fld(MPrepCall::B_BIAS))?;
            a.add(rdx, rax)?;
            a.mov(r10, fld(MPrepCall::C_BIAS))?;
            a.add(r10, rax)?;
            // Kt column cursor r11
            a.lea(r11, qword_ptr(r12 + r15 * 4 + (4 * lay.kt) as i32))?;
            a.xor(ecx, ecx)?;
            let mut ln = a.create_label();
            a.set_label(&mut ln)?;
            ldbf(a, xmm1, ptr(rsi + rcx * 2))?;
            a.vmovss(xmm2, dword_ptr(rdx + rcx * 4))?;
            a.vaddss(xmm1, xmm1, xmm2)?;
            a.vmovss(dword_ptr(r11), xmm1)?;
            a.add(r11, (4 * emax) as i32)?;
            ldbf(a, xmm1, ptr(rsi + rcx * 2 + (2 * r * n) as i32))?;
            a.vmovss(xmm2, dword_ptr(r10 + rcx * 4))?;
            a.vaddss(xmm1, xmm1, xmm2)?;
            a.vmovss(dword_ptr(r8 + rcx * 4), xmm1)?;
            a.inc(rcx)?;
            a.cmp(rcx, n as i32)?;
            a.jb(ln)?;
            // rotate pairs (i, i + n/2), i < angles
            for i in 0..angles {
                a.vmovss(xmm3, dword_ptr(rsp + (4 * i) as i32))?; // cos
                a.vmovss(xmm4, dword_ptr(rsp + (4 * (angles + i)) as i32))?; // sin
                let pairs = [
                    (
                        wsm(r15, 4, lay.kt, (4 * emax * i) as i32),
                        wsm(r15, 4, lay.kt, (4 * emax * (i + n / 2)) as i32),
                    ),
                    (
                        dword_ptr(r8 + (4 * i) as i32),
                        dword_ptr(r8 + (4 * (i + n / 2)) as i32),
                    ),
                ];
                for (m5, m6) in pairs {
                    a.vmovss(xmm1, m5)?;
                    a.vmovss(xmm2, m6)?;
                    a.vmulss(xmm5, xmm1, xmm3)?;
                    a.vmulss(xmm6, xmm2, xmm4)?;
                    a.vsubss(xmm5, xmm5, xmm6)?;
                    a.vmulss(xmm6, xmm1, xmm4)?;
                    a.vmulss(xmm0, xmm2, xmm3)?;
                    a.vaddss(xmm6, xmm6, xmm0)?;
                    a.vmovss(m5, xmm5)?;
                    a.vmovss(m6, xmm6)?;
                }
            }
            // v: V[e][pp] = x[pp]·mimo_x[j][rr][pp]; V row rsi, mimo_x rdx, x at r9 + 2P
            a.imul_3(rsi, r15, (4 * p) as i32)?;
            a.lea(rsi, qword_ptr(r12 + rsi + (4 * lay.v) as i32))?;
            a.imul_3(rdx, rbp, (4 * r * p) as i32)?;
            a.add(rdx, (4 * rr * p) as i32)?;
            a.add(rdx, fld(MPrepCall::MIMO_X))?;
            a.xor(ecx, ecx)?;
            let mut lx = a.create_label();
            a.set_label(&mut lx)?;
            ldbf(a, xmm1, ptr(r9 + rcx * 2 + (2 * p) as i32))?;
            a.vmovss(xmm2, dword_ptr(rdx + rcx * 4))?;
            a.vmulss(xmm1, xmm1, xmm2)?;
            a.vmovss(dword_ptr(rsi + rcx * 4), xmm1)?;
            a.inc(rcx)?;
            a.cmp(rcx, p as i32)?;
            a.jb(lx)?;
        }
        a.inc(r14)?;
        a.cmp(r14, r13)?;
        a.jb(tok)?;
        a.set_label(&mut tok_done)?;
        if va {
            a.vzeroupper()?;
        }
        // Scales: rs[tR + rr] = exp(L_t); sdecay = exp(L_{T−1}); cvec.
        a.xor(r14d, r14d)?;
        let mut ls = a.create_label();
        a.set_label(&mut ls)?;
        a.vmovss(xmm0, wsm(r14, 4, lay.l, 0))?;
        subs.exp(a)?;
        a.imul_3(rax, r14, (4 * r) as i32)?;
        for rr in 0..r {
            a.vmovss(dword_ptr(r12 + rax + (4 * (lay.rs + rr)) as i32), xmm0)?;
        }
        a.inc(r14)?;
        a.cmp(r14, r13)?;
        a.jb(ls)?;
        a.vmovss(xmm10, wsm(r13, 4, lay.l, -4))?; // L_{T−1}
        a.vmovaps(xmm0, xmm10)?;
        subs.exp(a)?;
        a.vmovss(dword_ptr(r12 + (4 * lay.sdecay) as i32), xmm0)?;
        // carry e < R: exp(L_{T−1})·δ_0
        a.vmovss(xmm1, dword_ptr(r12 + (4 * lay.del) as i32))?;
        a.vmulss(xmm0, xmm0, xmm1)?;
        for rr in 0..r {
            a.vmovss(dword_ptr(r12 + (4 * (lay.cvec + rr)) as i32), xmm0)?;
        }
        // s ≥ 0: exp(L_{T−1} − L_s)·(γ_s + [s < T−1]·δ_{s+1})
        a.xor(r14d, r14d)?;
        let mut lc = a.create_label();
        a.set_label(&mut lc)?;
        a.vmovss(xmm0, wsm(r14, 4, lay.l, 0))?;
        a.vsubss(xmm0, xmm10, xmm0)?;
        subs.exp(a)?;
        a.vmovss(xmm1, wsm(r14, 4, lay.gam, 0))?;
        a.lea(r15, qword_ptr(r14 + 1))?;
        let mut last = a.create_label();
        a.cmp(r15, r13)?;
        a.jae(last)?;
        a.vmovss(xmm2, wsm(r15, 4, lay.del, 0))?;
        a.vaddss(xmm1, xmm1, xmm2)?;
        a.set_label(&mut last)?;
        a.vmulss(xmm0, xmm0, xmm1)?;
        a.imul_3(rax, r15, (4 * r) as i32)?;
        for rr in 0..r {
            a.vmovss(dword_ptr(r12 + rax + (4 * (lay.cvec + rr)) as i32), xmm0)?;
        }
        a.inc(r14)?;
        a.cmp(r14, r13)?;
        a.jb(lc)?;
        // New carry: kcar[j][rr][nn] = Kt[nn][R·T + rr], vcar[j][rr][·] = V[R·T + rr][·].
        a.imul_3(r15, r13, r as i32)?;
        a.imul_3(rsi, rbp, (4 * r * n) as i32)?;
        a.add(rsi, fld(MPrepCall::KCAR))?;
        for rr in 0..r {
            a.lea(r11, qword_ptr(r12 + r15 * 4 + (4 * (lay.kt + rr)) as i32))?;
            a.mov(ecx, n as u32)?;
            let mut l = a.create_label();
            a.set_label(&mut l)?;
            a.vmovss(xmm1, dword_ptr(r11))?;
            a.vmovss(dword_ptr(rsi), xmm1)?;
            a.add(rsi, 4)?;
            a.add(r11, (4 * emax) as i32)?;
            a.dec(rcx)?;
            a.jne(l)?;
        }
        a.imul_3(rsi, rbp, (4 * r * p) as i32)?;
        a.add(rsi, fld(MPrepCall::VCAR))?;
        a.imul_3(r11, r15, (4 * p) as i32)?;
        a.lea(r11, qword_ptr(r12 + r11 + (4 * lay.v) as i32))?;
        a.mov(ecx, (r * p) as u32)?;
        let mut lv2 = a.create_label();
        a.set_label(&mut lv2)?;
        a.vmovss(xmm1, dword_ptr(r11))?;
        a.add(r11, 4)?;
        a.vmovss(dword_ptr(rsi), xmm1)?;
        a.add(rsi, 4)?;
        a.dec(rcx)?;
        a.jne(lv2)?;
        f.leave(a)?;
        a.ret()?;
        if va {
            mvec::bind_slow(a, &mut subs, &mut slow, &pool)?;
        }
        subs.bind(a)
    })
}

/// The ranks of one token of [`m_prep_l`] at level 3 (the scalar loop's registers: `r9` the u row,
/// `r12` the workspace, `r14` t; cos and sin at `[rsp]`). Per rank: K = B + bias into the stack
/// tile, Q = C + bias into its row, both rotated, V = x·mimo_x; then the tile into Kt's columns
/// R(t+1)…R(t+1)+3, four keys a store.
fn prep_ranks_v(a: &mut CodeAssembler, g: MGeom, pool: &mvec::Pool, ktmp: i32) -> R {
    let MGeom {
        p,
        n,
        r,
        angles,
        emax,
        ..
    } = g;
    let lay = g.layout();
    let _ = pool;
    for rr in 0..r {
        let kt = ktmp + (4 * rr * n) as i32;
        a.imul_3(rax, r14, r as i32)?;
        a.add(rax, rr as i32)?;
        a.imul_3(rax, rax, (4 * n) as i32)?;
        a.lea(r8, qword_ptr(r12 + rax + (4 * lay.q) as i32))?;
        a.mov(rax, fld(MPrepCall::LDD))?;
        a.imul_2(rax, r14)?;
        a.mov(rsi, fld(MPrepCall::DYN))?;
        a.lea(rsi, qword_ptr(rsi + rax * 2 + (2 * rr * n) as i32))?;
        a.imul_3(rax, rbp, (4 * r * n) as i32)?;
        a.add(rax, (4 * rr * n) as i32)?;
        a.mov(rdx, fld(MPrepCall::B_BIAS))?;
        a.add(rdx, rax)?;
        a.mov(r10, fld(MPrepCall::C_BIAS))?;
        a.add(r10, rax)?;
        for c in 0..n / 8 {
            let o = (32 * c) as i32;
            mvec::ldbf8(a, ymm1, xmmword_ptr(rsi + (16 * c) as i32))?;
            a.vaddps(ymm1, ymm1, ymmword_ptr(rdx + o))?;
            a.vmovups(ymmword_ptr(rsp + kt + o), ymm1)?;
            mvec::ldbf8(a, ymm1, xmmword_ptr(rsi + (16 * c + 2 * r * n) as i32))?;
            a.vaddps(ymm1, ymm1, ymmword_ptr(r10 + o))?;
            a.vmovups(ymmword_ptr(r8 + o), ymm1)?;
        }
        for g8 in 0..angles / 8 {
            let o = (32 * g8) as i32;
            let h = (4 * (n / 2)) as i32;
            a.vmovups(ymm3, ymmword_ptr(rsp + o))?; // cos
            a.vmovups(ymm4, ymmword_ptr(rsp + o + (4 * angles) as i32))?; // sin
            for (m5, m6) in [
                (ymmword_ptr(rsp + kt + o), ymmword_ptr(rsp + kt + o + h)),
                (ymmword_ptr(r8 + o), ymmword_ptr(r8 + o + h)),
            ] {
                a.vmovups(ymm1, m5)?;
                a.vmovups(ymm2, m6)?;
                a.vmulps(ymm5, ymm1, ymm3)?;
                a.vmulps(ymm6, ymm2, ymm4)?;
                a.vsubps(ymm5, ymm5, ymm6)?;
                a.vmulps(ymm6, ymm1, ymm4)?;
                a.vmulps(ymm0, ymm2, ymm3)?;
                a.vaddps(ymm6, ymm6, ymm0)?;
                a.vmovups(m5, ymm5)?;
                a.vmovups(m6, ymm6)?;
            }
        }
        // V[R(t+1) + rr][·] = x·mimo_x[j][rr][·]
        a.lea(rax, qword_ptr(r14 + 1))?;
        a.imul_3(rax, rax, r as i32)?;
        a.add(rax, rr as i32)?;
        a.imul_3(rsi, rax, (4 * p) as i32)?;
        a.lea(rsi, qword_ptr(r12 + rsi + (4 * lay.v) as i32))?;
        a.imul_3(rdx, rbp, (4 * r * p) as i32)?;
        a.add(rdx, (4 * rr * p) as i32)?;
        a.add(rdx, fld(MPrepCall::MIMO_X))?;
        for c in 0..p / 8 {
            let o = (32 * c) as i32;
            mvec::ldbf8(a, ymm1, xmmword_ptr(r9 + (16 * c + 2 * p) as i32))?;
            a.vmulps(ymm1, ymm1, ymmword_ptr(rdx + o))?;
            a.vmovups(ymmword_ptr(rsi + o), ymm1)?;
        }
    }
    // Kt[nn][R(t+1) + rr] = tile[rr][nn], 4×4 at a time.
    a.lea(r11, qword_ptr(r14 + 1))?;
    a.imul_3(r11, r11, (4 * r) as i32)?;
    a.lea(r11, qword_ptr(r12 + r11 + (4 * lay.kt) as i32))?;
    for nn in (0..n).step_by(4) {
        let xs = [xmm0, xmm1, xmm2, xmm3];
        for (rr, &x) in xs.iter().enumerate() {
            a.vmovups(x, xmmword_ptr(rsp + ktmp + (4 * (rr * n + nn)) as i32))?;
        }
        a.vunpcklps(xmm4, xmm0, xmm1)?;
        a.vunpckhps(xmm5, xmm0, xmm1)?;
        a.vunpcklps(xmm6, xmm2, xmm3)?;
        a.vunpckhps(xmm7, xmm2, xmm3)?;
        a.vmovlhps(xmm0, xmm4, xmm6)?;
        a.vmovhlps(xmm1, xmm6, xmm4)?;
        a.vmovlhps(xmm2, xmm5, xmm7)?;
        a.vmovhlps(xmm3, xmm7, xmm5)?;
        for (c, &x) in xs.iter().enumerate() {
            a.vmovups(xmmword_ptr(r11 + (4 * emax * (nn + c)) as i32), x)?;
        }
    }
    Ok(())
}

/// `(call: *const MWeightsCall, head j)`: see `a64::m_weights`. `r15` the column blocks, `r8` the
/// block sb; `xmm8` the weight (`s16`), `xmm9` γ + δ (`s17`).
pub fn m_weights(g: MGeom) -> Res<Vec<u8>> {
    let MGeom { r, emax, .. } = g;
    let lay = g.layout();
    build(|a| -> R {
        let mut subs = Subs::new(a);
        let f = scalar_enter(a, 0)?;
        a.mov(rdi, fld(MWeightsCall::TABLES))?;
        a.mov(r12, fld(MWeightsCall::WS))?;
        a.mov(rax, fld(MWeightsCall::WS_STRIDE))?;
        a.imul_2(rax, rbp)?;
        a.add(r12, rax)?;
        a.mov(r13, fld(MWeightsCall::T))?;
        a.lea(rax, qword_ptr(r13 + 1))?;
        a.imul_3(rax, rax, r as i32)?;
        a.add(rax, 15)?;
        a.and(rax, -16)?;
        a.mov(ecx, r as u32)?;
        a.xor(edx, edx)?;
        a.div(rcx)?;
        a.mov(r15, rax)?; // column blocks
        a.xor(r14d, r14d)?; // t
        let mut lt = a.create_label();
        let mut ls = a.create_label();
        let mut zero = a.create_label();
        let mut apply = a.create_label();
        a.set_label(&mut lt)?;
        a.xor(r8d, r8d)?; // column block sb
        a.set_label(&mut ls)?;
        // valid: sb ≤ t + 1 and sb ≤ T
        a.lea(rax, qword_ptr(r14 + 1))?;
        a.cmp(r8, rax)?;
        a.ja(zero)?;
        a.cmp(r8, r13)?;
        a.ja(zero)?;
        a.vmovss(xmm0, wsm(r14, 4, lay.l, 0))?;
        a.vxorps(xmm1, xmm1, xmm1)?;
        let mut carry = a.create_label();
        a.test(r8, r8)?;
        a.je(carry)?;
        a.vmovss(xmm1, wsm(r8, 4, lay.l, -4))?;
        a.set_label(&mut carry)?;
        a.vsubss(xmm0, xmm0, xmm1)?;
        subs.exp(a)?;
        a.vxorps(xmm9, xmm9, xmm9)?;
        let mut no_gam = a.create_label();
        a.test(r8, r8)?;
        a.je(no_gam)?;
        a.vmovss(xmm9, wsm(r8, 4, lay.gam, -4))?;
        a.set_label(&mut no_gam)?;
        let mut no_del = a.create_label();
        a.cmp(r8, r14)?;
        a.ja(no_del)?; // s − 1 < t  ⇔  sb ≤ t
        a.vmovss(xmm1, wsm(r8, 4, lay.del, 0))?;
        a.vaddss(xmm9, xmm9, xmm1)?;
        a.set_label(&mut no_del)?;
        a.vmulss(xmm8, xmm0, xmm9)?;
        a.jmp(apply)?;
        a.set_label(&mut zero)?;
        a.vxorps(xmm8, xmm8, xmm8)?;
        a.set_label(&mut apply)?;
        // rows tR..tR+R−1, columns sb·R..sb·R+R−1
        a.imul_3(rax, r14, (4 * r * emax) as i32)?;
        a.imul_3(rcx, r8, (4 * r) as i32)?;
        a.add(rax, rcx)?;
        a.add(rax, r12)?;
        for rr in 0..r {
            for c in 0..r {
                let m = dword_ptr(rax + (4 * (lay.g + rr * emax + c)) as i32);
                a.vmovss(xmm1, m)?;
                a.vmulss(xmm1, xmm1, xmm8)?;
                a.vmovss(m, xmm1)?;
            }
        }
        a.inc(r8)?;
        a.cmp(r8, r15)?;
        a.jb(ls)?;
        a.inc(r14)?;
        a.cmp(r14, r13)?;
        a.jb(lt)?;
        f.leave(a)?;
        a.ret()?;
        subs.bind(a)
    })
}

/// `(call: *const MOutCall, head j)`: see `a64::m_out`. `r9` the z row, `r10` the y cursor, `r8` p,
/// `r15` the index `(j·R + rr)·P + p` (kept across silu); `xmm8` D_j (`s20`), `xmm9` the sum
/// (`s21`), `xmm10` z (`s22`), `xmm11` o (`s23`).
pub fn m_out(g: MGeom) -> Res<Vec<u8>> {
    if mvec::level() >= 1 && vec_geom(g) {
        return m_out_v(g);
    }
    m_out_s(g)
}

/// The geometry the AVX-512 kernels take: P, N and the angles multiples of 8, rank 4.
fn vec_geom(g: MGeom) -> bool {
    g.p % 8 == 0 && g.n % 8 == 0 && g.angles % 8 == 0 && g.r == 4 && g.angles <= g.n / 2
}

/// [`m_out`] on eight p at a time (`mvec`): the same operations lane by lane, the same bits. `rbp`
/// holds mimo_o of the head, `r15` its mimo_z, `rsi` the token's O rows, `r8` its V rows, `r9` z,
/// `r10` y; `ymm15` D_j.
fn m_out_v(g: MGeom) -> Res<Vec<u8>> {
    let MGeom { p, r, .. } = g;
    let lay = g.layout();
    let per_head = 2 * p + 3;
    build(|a| -> R {
        let mut subs = Subs::new(a);
        let mut slow = a.create_label();
        let pool = mvec::Pool::new(0);
        let f = scalar_enter(a, mvec::POOL_BYTES + 16)?;
        let (sz, sy) = (mvec::POOL_BYTES as i32, mvec::POOL_BYTES as i32 + 8);
        pool.fill(a)?;
        a.mov(rdi, fld(MOutCall::TABLES))?;
        mvec::load_table(a, &pool)?;
        a.mov(r12, fld(MOutCall::WS))?;
        a.mov(rax, fld(MOutCall::WS_STRIDE))?;
        a.imul_2(rax, rbp)?;
        a.add(r12, rax)?;
        a.mov(r13, fld(MOutCall::T))?;
        a.mov(rax, fld(MOutCall::D))?;
        a.vbroadcastss(ymm15, dword_ptr(rax + rbp * 4))?;
        a.imul_3(rax, rbp, (4 * r * p) as i32)?;
        a.mov(r15, fld(MOutCall::MIMO_Z))?;
        a.add(r15, rax)?;
        a.mov(rsi, fld(MOutCall::MIMO_O))?;
        a.add(rsi, rax)?;
        a.imul_3(r9, rbp, (2 * per_head) as i32)?; // z column offset of the head
        a.imul_3(r10, rbp, (2 * p) as i32)?; // y column offset
        a.mov(rbp, rsi)?;
        a.mov(qword_ptr(rsp + sz), r9)?;
        a.mov(qword_ptr(rsp + sy), r10)?;
        a.xor(r14d, r14d)?;
        let mut lt = a.create_label();
        let mut done = a.create_label();
        a.test(r13, r13)?;
        a.je(done)?;
        a.set_label(&mut lt)?;
        a.mov(rax, fld(MOutCall::LDU))?;
        a.imul_2(rax, r14)?;
        a.mov(r9, fld(MOutCall::U))?;
        a.lea(r9, qword_ptr(r9 + rax * 2))?;
        a.add(r9, qword_ptr(rsp + sz))?;
        a.mov(rax, fld(MOutCall::LDY))?;
        a.imul_2(rax, r14)?;
        a.mov(r10, fld(MOutCall::Y))?;
        a.lea(r10, qword_ptr(r10 + rax * 2))?;
        a.add(r10, qword_ptr(rsp + sy))?;
        // O rows tR.., V rows R(t+1)..
        a.imul_3(rsi, r14, (4 * r * p) as i32)?;
        a.lea(rsi, qword_ptr(r12 + rsi + (4 * lay.o) as i32))?;
        a.lea(r8, qword_ptr(r14 + 1))?;
        a.imul_3(r8, r8, (4 * r * p) as i32)?;
        a.lea(r8, qword_ptr(r12 + r8 + (4 * lay.v) as i32))?;
        for c in 0..p / 8 {
            mvec::ldbf8(a, ymm8, xmmword_ptr(r9 + (16 * c) as i32))?; // z
            a.vxorps(ymm9, ymm9, ymm9)?;
            for rr in 0..r {
                let off = (4 * (rr * p + 8 * c)) as i32;
                // o = O + D·V
                a.vmulps(ymm11, ymm15, ymmword_ptr(r8 + off))?;
                a.vaddps(ymm10, ymm11, ymmword_ptr(rsi + off))?;
                // silu(z·mimo_z)
                a.vmulps(ymm12, ymm8, ymmword_ptr(r15 + off))?;
                mvec::vsilu8(a, &pool, slow, ymm12, ymm13, ymm14)?;
                a.vmulps(ymm10, ymm10, ymm13)?;
                a.vfmadd231ps(ymm9, ymm10, ymmword_ptr(rbp + off))?;
            }
            mvec::stbf8(a, &pool, ymm9, ymm11, xmmword_ptr(r10 + (16 * c) as i32))?;
        }
        a.inc(r14)?;
        a.cmp(r14, r13)?;
        a.jb(lt)?;
        a.set_label(&mut done)?;
        a.vzeroupper()?;
        f.leave(a)?;
        a.ret()?;
        mvec::bind_slow(a, &mut subs, &mut slow, &pool)?;
        subs.bind(a)
    })
}

/// [`m_out`], scalar (`OLALA_MVEC=0`, or no AVX-512).
pub fn m_out_s(g: MGeom) -> Res<Vec<u8>> {
    let MGeom { p, r, .. } = g;
    let lay = g.layout();
    let per_head = 2 * p + 3;
    build(|a| -> R {
        let mut subs = Subs::new(a);
        let f = scalar_enter(a, 0)?;
        a.mov(rdi, fld(MOutCall::TABLES))?;
        a.mov(r12, fld(MOutCall::WS))?;
        a.mov(rax, fld(MOutCall::WS_STRIDE))?;
        a.imul_2(rax, rbp)?;
        a.add(r12, rax)?;
        a.mov(r13, fld(MOutCall::T))?;
        a.mov(rax, fld(MOutCall::D))?;
        a.vmovss(xmm8, dword_ptr(rax + rbp * 4))?;
        a.xor(r14d, r14d)?;
        let mut lt = a.create_label();
        let mut done = a.create_label();
        a.test(r13, r13)?;
        a.je(done)?;
        a.set_label(&mut lt)?;
        a.mov(rax, fld(MOutCall::LDU))?;
        a.imul_2(rax, r14)?;
        a.mov(r9, fld(MOutCall::U))?;
        a.lea(r9, qword_ptr(r9 + rax * 2))?;
        a.imul_3(rax, rbp, (2 * per_head) as i32)?;
        a.add(r9, rax)?; // z row
        a.mov(rax, fld(MOutCall::LDY))?;
        a.imul_2(rax, r14)?;
        a.mov(r10, fld(MOutCall::Y))?;
        a.lea(r10, qword_ptr(r10 + rax * 2))?;
        a.imul_3(rax, rbp, (2 * p) as i32)?;
        a.add(r10, rax)?;
        a.xor(r8d, r8d)?; // p
        let mut lp = a.create_label();
        a.set_label(&mut lp)?;
        a.vxorps(xmm9, xmm9, xmm9)?;
        ldbf(a, xmm10, ptr(r9 + r8 * 2))?; // z
        for rr in 0..r {
            // o = O[tR + rr][p] + D·V[R(t+1) + rr][p]
            a.imul_3(rax, r14, r as i32)?;
            a.add(rax, rr as i32)?;
            a.imul_3(rax, rax, p as i32)?;
            a.add(rax, r8)?;
            a.vmovss(xmm11, wsm(rax, 4, lay.o, 0))?;
            a.lea(rax, qword_ptr(r14 + 1))?;
            a.imul_3(rax, rax, r as i32)?;
            a.add(rax, rr as i32)?;
            a.imul_3(rax, rax, p as i32)?;
            a.add(rax, r8)?;
            a.vmovss(xmm1, wsm(rax, 4, lay.v, 0))?;
            a.vmulss(xmm1, xmm1, xmm8)?;
            a.vaddss(xmm11, xmm11, xmm1)?;
            // silu(z·mimo_z[j][rr][p]); index (j·R + rr)·P + p
            a.imul_3(r15, rbp, (r * p) as i32)?;
            a.add(r15, (rr * p) as i32)?;
            a.add(r15, r8)?;
            a.mov(rax, fld(MOutCall::MIMO_Z))?;
            a.vmovss(xmm0, dword_ptr(rax + r15 * 4))?;
            a.vmulss(xmm0, xmm0, xmm10)?;
            subs.silu(a)?;
            a.vmulss(xmm11, xmm11, xmm0)?;
            a.mov(rax, fld(MOutCall::MIMO_O))?;
            a.vmovss(xmm1, dword_ptr(rax + r15 * 4))?;
            a.vfmadd231ss(xmm9, xmm1, xmm11)?;
        }
        stbf(a, xmm9, ptr(r10))?;
        a.add(r10, 2)?;
        a.inc(r8)?;
        a.cmp(r8, p as i32)?;
        a.jb(lp)?;
        a.inc(r14)?;
        a.cmp(r14, r13)?;
        a.jb(lt)?;
        a.set_label(&mut done)?;
        f.leave(a)?;
        a.ret()?;
        subs.bind(a)
    })
}
