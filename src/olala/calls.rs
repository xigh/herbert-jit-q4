//! The call records of Olala's emitted kernels (`#[repr(C)]`, read by field offset) and the
//! geometry they are emitted for. Shared by every target; only AArch64 emits them today.
#![allow(missing_docs)]
// The field offsets and some layout fields are read only by the AArch64 emitter (`a64.rs`).
#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]

use std::mem::offset_of;

macro_rules! offsets {
    ($ty:ident { $($konst:ident = $field:ident),* $(,)? }) => {
        impl $ty { $(pub const $konst: usize = offset_of!($ty, $field);)* }
    };
}

pub type Tables = crate::jit::execution::math_data::Tables;
pub fn tables() -> *const Tables {
    &crate::jit::execution::math_data::TABLES
}

/// What a linear layer stores: f32, bf16, or `bf16(relu(bf16(·))²)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum LinOut {
    F32,
    Bf16,
    Bf16Relu2,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct LinSpec {
    pub a_f32: bool,
    pub w_f32: bool,
    pub out: LinOut,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LinCall {
    pub a: *const u8,
    pub w: *const u8,
    pub out: *mut u8,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub lda: usize,
    pub ldo: usize,
}
offsets!(LinCall { A = a, W = w, OUT = out, M = m, K = k, N = n, LDA = lda, LDO = ldo });

pub use q8call::Q8LinCall;
mod q8call {
    #![allow(dead_code)]
    use std::mem::offset_of;
    /// A linear layer over 8-bit weights (`OLALA_Q8`): `a` bf16 rows (`lda` elements apart), `w`
    /// the 8-bit rows (`ws` bytes apart: `k` int8 codes then the `k / g` f32 scales), `out`
    /// bf16 (`ldo` elements apart).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Q8LinCall {
        pub a: *const u8,
        pub w: *const u8,
        pub out: *mut u8,
        pub m: usize,
        pub k: usize,
        pub n: usize,
        pub lda: usize,
        pub ldo: usize,
        pub ws: usize,
    }
    offsets!(Q8LinCall { A = a, W = w, OUT = out, M = m, K = k, N = n, LDA = lda, LDO = ldo, WS = ws });
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct NnSpec {
    pub b_bf16: bool,
    pub rs: bool,
    pub sk: bool,
    pub beta: bool,
    /// The accumulators start from C (instead of 0): a product over `k` cut in pieces, each call
    /// continuing the previous one's chain of fused terms, has the bits of one call over the
    /// whole `k` (no `rs`, no `beta`).
    pub acc: bool,
    /// B in int8 (sign-extended, converted exactly to f32; the 8-bit K/V cache, `OLALA_KV8`).
    /// x86-64 only.
    pub b_i8: bool,
    /// A scale per output column, `C[i][j] = (Σ_k …)·cs[j]` once after the `k` chain; `cs` is
    /// passed in the `rs` slot of [`NnCall`] (no `rs`, no `beta`, no `acc`). x86-64 only.
    pub cs: bool,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NnCall {
    pub a: *const f32,
    pub b: *const u8,
    pub c: *mut f32,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub ars: usize,
    pub aks: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub rs: *const f32,
    pub sk: *const f32,
    pub beta: f32,
}
offsets!(NnCall { A = a, B = b, C = c, M = m, K = k, N = n, ARS = ars, AKS = aks, LDB = ldb, LDC = ldc, RS = rs, SK = sk, BETA = beta });

#[repr(C)]
pub struct EmbedCall {
    pub x: *mut u16,
    pub d: usize,
}
offsets!(EmbedCall { X = x, D = d });

#[repr(C)]
pub struct GeoCall {
    pub x: *mut u16,
    pub g: *const u16,
    pub g2: *const u16,
    pub d: usize,
    pub scale: f32,
    pub bias: f32,
    pub layer1: f32,
    pub clamp: f32,
}
offsets!(GeoCall { X = x, G = g, G2 = g2, D = d, SCALE = scale, BIAS = bias, LAYER1 = layer1, CLAMP = clamp });

#[repr(C)]
pub struct RmsCall {
    pub x: *const u16,
    pub w0: *const u16,
    pub w1: *const u16,
    pub out: *mut u16,
    pub per_token: usize,
    pub half: usize,
    pub x_stride: usize,
    pub out_stride: usize,
    pub eps: f32,
}
offsets!(RmsCall { X = x, W0 = w0, W1 = w1, OUT = out, PER_TOKEN = per_token, HALF = half, X_STRIDE = x_stride, OUT_STRIDE = out_stride, EPS = eps });

/// The Mamba-3 geometry: heads, head dim P, state N, rank R, rotated angles, longest block, padded
/// extended width.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct MGeom {
    pub h: usize,
    pub p: usize,
    pub n: usize,
    pub r: usize,
    pub angles: usize,
    pub tmax: usize,
    pub emax: usize,
}
/// Offsets (f32 elements) of a head's workspace.
#[derive(Clone, Copy, Debug)]
pub struct MLayout {
    pub kt: usize,
    pub q: usize,
    pub v: usize,
    pub g: usize,
    pub o: usize,
    pub l: usize,
    pub gam: usize,
    pub del: usize,
    pub rs: usize,
    pub cvec: usize,
    pub sdecay: usize,
    pub len: usize,
}
impl MGeom {
    pub fn new(h: usize, p: usize, n: usize, r: usize, angles: usize, tmax: usize) -> Self {
        MGeom {
            h,
            p,
            n,
            r,
            angles,
            tmax,
            emax: e_of(tmax, r),
        }
    }
    pub fn layout(&self) -> MLayout {
        let (tr, e) = (self.tmax * self.r, self.emax);
        let mut at = 0usize;
        let mut take = |n: usize| {
            let o = at;
            at += n.next_multiple_of(16);
            o
        };
        let kt = take(self.n * e);
        let q = take(tr * self.n);
        let v = take(e * self.p);
        let g = take(tr * e);
        let o = take(tr * self.p);
        let l = take(self.tmax);
        let gam = take(self.tmax);
        let del = take(self.tmax);
        let rs = take(tr);
        let cvec = take(e);
        let sdecay = take(1);
        MLayout {
            kt,
            q,
            v,
            g,
            o,
            l,
            gam,
            del,
            rs,
            cvec,
            sdecay,
            len: at,
        }
    }
}
/// The padded extended width of a block of `t` tokens: the carry and the tokens, R rows each, to
/// 16.
pub fn e_of(t: usize, r: usize) -> usize {
    ((t + 1) * r).next_multiple_of(16)
}

#[repr(C)]
pub struct MPrepCall {
    pub u: *const u16,
    pub ldu: usize,
    pub dyn_: *const u16,
    pub ldd: usize,
    pub ang: *const u16,
    pub lda: usize,
    pub dt_bias: *const f32,
    pub b_bias: *const f32,
    pub c_bias: *const f32,
    pub mimo_x: *const f32,
    pub theta: *mut f32,
    pub kcar: *mut f32,
    pub vcar: *mut f32,
    pub ws: *mut f32,
    pub ws_stride: usize,
    pub t: usize,
    pub tables: *const Tables,
}
offsets!(MPrepCall { U = u, LDU = ldu, DYN = dyn_, LDD = ldd, ANG = ang, LDA = lda, DT_BIAS = dt_bias, B_BIAS = b_bias, C_BIAS = c_bias, MIMO_X = mimo_x, THETA = theta, KCAR = kcar, VCAR = vcar, WS = ws, WS_STRIDE = ws_stride, T = t, TABLES = tables });

#[repr(C)]
pub struct MWeightsCall {
    pub ws: *mut f32,
    pub ws_stride: usize,
    pub t: usize,
    pub tables: *const Tables,
}
offsets!(MWeightsCall { WS = ws, WS_STRIDE = ws_stride, T = t, TABLES = tables });

#[repr(C)]
pub struct MOutCall {
    pub ws: *mut f32,
    pub ws_stride: usize,
    pub t: usize,
    pub u: *const u16,
    pub ldu: usize,
    pub d: *const f32,
    pub mimo_z: *const f32,
    pub mimo_o: *const f32,
    pub y: *mut u16,
    pub ldy: usize,
    pub tables: *const Tables,
}
offsets!(MOutCall { WS = ws, WS_STRIDE = ws_stride, T = t, U = u, LDU = ldu, D = d, MIMO_Z = mimo_z, MIMO_O = mimo_o, Y = y, LDY = ldy, TABLES = tables });

/// The attention geometry: query heads, KV (noise) heads, head dim, TPA rank.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct VGeom {
    pub qh: usize,
    pub kv: usize,
    pub hd: usize,
    pub rank: usize,
}

#[repr(C)]
pub struct VRawCall {
    pub proj: *const u16,
    pub ldp: usize,
    pub off_ak: usize,
    pub off_av: usize,
    pub off_bk: usize,
    pub off_bv: usize,
    pub raw: *mut u16,
}
offsets!(VRawCall { PROJ = proj, LDP = ldp, OFF_AK = off_ak, OFF_AV = off_av, OFF_BK = off_bk, OFF_BV = off_bv, RAW = raw });

#[repr(C)]
pub struct VShiftCall {
    pub proj: *const u16,
    pub ldp: usize,
    pub off_q: usize,
    pub off_sk: usize,
    pub off_sv: usize,
    pub raw: *const u16,
    pub qn_w: *const u16,
    pub kn_w: *const u16,
    pub scaler: *const f32,
    pub kt: *mut u16,
    pub v: *mut u16,
    pub cap: usize,
    pub pos0: usize,
    pub qbuf: *mut f32,
    pub qrows: usize,
    pub window: usize,
    pub kscr: *mut u16,
    pub eps: f32,
    pub tables: *const Tables,
}
offsets!(VShiftCall { PROJ = proj, LDP = ldp, OFF_Q = off_q, OFF_SK = off_sk, OFF_SV = off_sv, RAW = raw, QN_W = qn_w, KN_W = kn_w, SCALER = scaler, KT = kt, V = v, CAP = cap, POS0 = pos0, QBUF = qbuf, QROWS = qrows, WINDOW = window, KSCR = kscr, EPS = eps, TABLES = tables });

/// `kt_store`: the normalized keys of `t` tokens (`src` `[t][KV][HD]` bf16, written by `v_shift` on
/// AArch64) into the transposed key cache `kt` (`[KV][HD][cap]`, columns `pos0 .. pos0 + t`).
#[repr(C)]
pub struct KtStoreCall {
    pub src: *const u16,
    pub kt: *mut u16,
    pub cap: usize,
    pub pos0: usize,
    pub t: usize,
}
offsets!(KtStoreCall { SRC = src, KT = kt, CAP = cap, POS0 = pos0, T = t });

pub use kv8call::Kv8Call;
mod kv8call {
    #![allow(dead_code)]
    use std::mem::offset_of;
    /// The 8-bit K/V cache (`OLALA_KV8`), task `i·KV + g` (token `i`, group `g`): the normalized
    /// key row `ksrc[i][g][·]` (bf16) to `kdst[i][g][·]` (int8, then moved into `kt8` by the
    /// byte `kt_store`) and the value row `v[g·vld + i][·]` (bf16, written by `v_shift`) to
    /// `v8[g][pos0 + i][·]`; scales `ks`/`vs` `[g][pos]` f32.
    #[repr(C)]
    pub struct Kv8Call {
        pub ksrc: *const u16,
        pub kdst: *mut u8,
        pub ks: *mut f32,
        pub v: *const u16,
        pub v8: *mut u8,
        pub vs: *mut f32,
        pub cap: usize,
        pub pos0: usize,
        /// Rows of a group in `v`: the value rows are `v[g·vld + i]` (`v_shift` writes them into a
        /// scratch of `MAX_BATCH` rows per group instead of the bf16 cache).
        pub vld: usize,
    }
    offsets!(Kv8Call { KSRC = ksrc, KDST = kdst, KS = ks, V = v, V8 = v8, VS = vs, CAP = cap, POS0 = pos0, VLD = vld });
}

#[repr(C)]
pub struct SoftmaxCall {
    pub g: *mut f32,
    pub rows: usize,
    pub cols: usize,
    pub ldg: usize,
    pub pos_first: usize,
    pub scale: f32,
    pub cap: f32,
    pub tables: *const Tables,
}
offsets!(SoftmaxCall { G = g, ROWS = rows, COLS = cols, LDG = ldg, POS_FIRST = pos_first, SCALE = scale, CAP = cap, TABLES = tables });

#[repr(C)]
pub struct VOutCall {
    pub o: *const f32,
    pub orows: usize,
    pub proj: *const u16,
    pub ldp: usize,
    pub off_lam: usize,
    pub off_gate: usize,
    pub y: *mut u16,
    pub ldy: usize,
    pub gate_bias: f32,
    pub tables: *const Tables,
}
offsets!(VOutCall { O = o, OROWS = orows, PROJ = proj, LDP = ldp, OFF_LAM = off_lam, OFF_GATE = off_gate, Y = y, LDY = ldy, GATE_BIAS = gate_bias, TABLES = tables });

#[repr(C)]
pub struct RouteCall {
    pub logits: *const f32,
    pub ldl: usize,
    pub bias: *const f32,
    pub scratch: *mut f32,
    pub ids: *mut u32,
    pub probs: *mut f32,
    pub scaling: f32,
    pub tables: *const Tables,
}
offsets!(RouteCall { LOGITS = logits, LDL = ldl, BIAS = bias, SCRATCH = scratch, IDS = ids, PROBS = probs, SCALING = scaling, TABLES = tables });

#[repr(C)]
pub struct CombineCall {
    pub ptrs: *const *const u16,
    pub probs: *const f32,
    pub out: *mut u16,
    pub lat: usize,
}
offsets!(CombineCall { PTRS = ptrs, PROBS = probs, OUT = out, LAT = lat });

#[repr(C)]
pub struct ArgmaxCall {
    pub x: *const u16,
    pub n: usize,
    pub out: *mut u32,
}
offsets!(ArgmaxCall { X = x, N = n, OUT = out });

#[cfg(test)]
#[repr(C)]
pub struct SinCosCall {
    pub x: *const f32,
    pub sin: *mut f32,
    pub cos: *mut f32,
}
#[cfg(test)]
offsets!(SinCosCall { X = x, SIN = sin, COS = cos });

/// A linear layer with 4-bit weights (`--q4`): the engine's Q4 format (`jit/int8.rs`, R16 blocks of
/// groups of 32 along `k`) and its micro-kernels (`target/aarch64/gemm_q4.rs`, `mr` = 1..4 rows ×
/// 16 columns, bf16 out), driven over the row tiles of one R16 block per task. `a` holds the
/// activations quantized by the engine's int8 node (rows of `k` int8 then `k/32` f32 scales, `lda`
/// bytes apart); `kern[mr − 1]` the micro-kernel of `mr` rows emitted for this `k` and `ldo`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QLinCall {
    pub a: *const u8,
    pub w: *const u8,
    pub out: *mut u8,
    pub m: usize,
    /// Bytes between two rows of `a`.
    pub lda: usize,
    /// Bytes between two rows of `out`.
    pub ldo: usize,
    /// Bytes of one R16 block of `w`.
    pub wblock: usize,
    /// The micro-kernels for 1, 2, … rows (up to 8: `x86::q4_tile`, `a64::q4_tile`).
    pub kern: [usize; 8],
}
offsets!(QLinCall { A = a, W = w, OUT = out, M = m, LDA = lda, LDO = ldo, WBLOCK = wblock, KERN = kern });

/// The engine's int8 quantizing node (`execution/int8.rs::quantize`) reads its row count through a
/// pointer: the count lives right after the call.
#[repr(C)]
pub struct QuantCall {
    pub pc: crate::jit::execution::abi::PackCall,
    pub rows: usize,
}
