//! Olala-v1.0-mini-7A1B (`model_type` `olala`, `OLALA.md`) in bf16 on the CPU: its own forward,
//! every operation an emitted kernel (`a64.rs` on AArch64; x86-64 not written yet, the engine
//! refuses there). The weights are read in place from the safetensors mapping (bf16 matrices
//! row-major, the F32 tensors copied, kept f32). A forward call takes a block of tokens (a prefill
//! chunk, or one token in decode) through the 36 blocks: the Mamba-3 layers by their block form
//! (blocks of `M_BLOCK` tokens, f32 state carried), the attention by tiles of `Q_TILE` query tokens
//! against the 16-bit cache, the MoE grouped by expert.

#[cfg(target_arch = "aarch64")]
pub(crate) mod a64;
pub(crate) mod calls;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;
#[cfg(target_arch = "x86_64")]
pub use x86::set_q4_sse42;
mod team;
#[cfg(all(test, target_arch = "aarch64"))]
mod tests;

use crate::core::error::{HerbertError, Result};
use crate::core::olala::{OlalaConfig, OlalaMixer};
use calls::*;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Tokens of a Mamba-3 block in the block form (HF's torch fallback uses 64).
pub const M_BLOCK: usize = 64;
/// Query tokens of an attention tile.
pub const Q_TILE: usize = 16;
/// Tokens of one forward call at most (longer prompts go in chunks). 512 since 2026-11-20 (was
/// 256): every routed expert's weights are read once per chunk, so a 512-token prompt in one chunk
/// reads them half as often (`--olala-chunk 256` = the old default).
pub const MAX_BATCH: usize = 512;

fn err(e: impl std::fmt::Display) -> HerbertError {
    HerbertError::Config(format!("olala: {e}"))
}

// ---------------------------------------------------------------------------------------------------------------
// Emitted kernels.

type KFn = unsafe extern "C" fn(*const u8, usize);

pub(crate) struct Kern {
    _map: memmap2::Mmap,
    f: KFn,
}
impl Kern {
    fn new(bytes: Result<Vec<u8>>) -> Result<Kern> {
        let bytes = bytes?;
        let map =
            crate::jit::arch::map_exec(bytes.len(), |m| m.copy_from_slice(&bytes)).map_err(err)?;
        let f: KFn = unsafe { std::mem::transmute(map.as_ptr()) };
        Ok(Kern { _map: map, f })
    }
    /// Run one task on the calling thread.
    pub(crate) unsafe fn call<T>(&self, call: *const T, task: usize) {
        unsafe { (self.f)(call as *const u8, task) }
    }
}

#[cfg(target_arch = "aarch64")]
mod emit {
    use super::*;
    pub fn get(r: std::result::Result<Vec<u8>, String>) -> Result<Vec<u8>> {
        r.map_err(err)
    }
    pub use super::a64::*;
}
#[cfg(target_arch = "x86_64")]
mod emit {
    use super::*;
    pub fn get(r: std::result::Result<Vec<u8>, String>) -> Result<Vec<u8>> {
        r.map_err(err)
    }
    pub use super::x86::*;
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod emit {
    //! Not written yet on this target: every emitter refuses.
    use super::*;
    pub fn get(r: std::result::Result<Vec<u8>, String>) -> Result<Vec<u8>> {
        r.map_err(err)
    }
    fn no() -> std::result::Result<Vec<u8>, String> {
        Err("the Olala kernels are written for AArch64 only (x86-64: to do)".into())
    }
    pub fn linear(_: LinSpec) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn nn(_: NnSpec) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn nn_dec(_: NnSpec) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn embed_norm() -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn geodesic(_: bool) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn rms(_: usize) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn m_prep(_: MGeom) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn m_weights(_: MGeom) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn m_out(_: MGeom) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn v_raw(_: VGeom) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn v_shift(_: VGeom) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn softmax(_: usize) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn v_out(_: VGeom) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn route(_: usize, _: usize) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn combine(_: usize) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn argmax() -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn quantize(_: usize) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn q4_micro(_: usize, _: usize, _: usize) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn qlin(_: bool) -> std::result::Result<Vec<u8>, String> {
        no()
    }
    pub fn q8lin(_: usize, _: bool) -> std::result::Result<Vec<u8>, String> {
        no()
    }
}

/// The Q4 micro-kernels built per shape (1..n rows): x86-64 8; AArch64 4, or `a64::q4_tile` when
/// larger.
#[cfg(target_arch = "aarch64")]
fn q4_kernels() -> usize {
    a64::q4_tile().0.max(4)
}
#[cfg(not(target_arch = "aarch64"))]
fn q4_kernels() -> usize {
    if cfg!(target_arch = "x86_64") {
        8
    } else {
        4
    }
}

#[cfg(target_arch = "aarch64")]
fn kt_store_kern(vg: VGeom) -> Result<Option<Kern>> {
    if !a64::kt_store_on() {
        return Ok(None);
    }
    Kern::new(emit::get(
        a64::kt_store(vg).map_err(|e| format!("kt_store: {e}")),
    ))
    .map(Some)
}
#[cfg(target_arch = "x86_64")]
fn kt_store_kern(vg: VGeom) -> Result<Option<Kern>> {
    if !x86::kt_store_on() {
        return Ok(None);
    }
    Kern::new(emit::get(
        x86::kt_store(vg).map_err(|e| format!("kt_store: {e}")),
    ))
    .map(Some)
}
/// Elsewhere `v_shift` writes the key cache itself.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn kt_store_kern(_: VGeom) -> Result<Option<Kern>> {
    Ok(None)
}

const LIN_BF16: LinSpec = LinSpec {
    a_f32: false,
    w_f32: false,
    out: LinOut::Bf16,
};
const LIN_RELU2: LinSpec = LinSpec {
    a_f32: false,
    w_f32: false,
    out: LinOut::Bf16Relu2,
};
const LIN_ROUTER: LinSpec = LinSpec {
    a_f32: false,
    w_f32: true,
    out: LinOut::F32,
};
const LIN_ROUTER_BF: LinSpec = LinSpec {
    a_f32: false,
    w_f32: false,
    out: LinOut::F32,
};

/// `OLALA_ROUTER_BF16=1`: the MoE router's f32 weights rounded to bf16 at load (nearest even) and
/// read in bf16 (half the bytes: 56.6 → 28.3 MB per decode step); f32 logits as before. Bits change
/// (the routing may). Off.
fn router_bf16() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("OLALA_ROUTER_BF16").is_some_and(|v| v == "1"))
}
const NN_PLAIN: NnSpec = NnSpec {
    b_bf16: false,
    rs: false,
    sk: false,
    beta: false,
    acc: false,
    b_i8: false,
    cs: false,
};
const NN_STATE_OUT: NnSpec = NnSpec {
    b_bf16: false,
    rs: true,
    sk: false,
    beta: true,
    acc: false,
    b_i8: false,
    cs: false,
};
const NN_STATE_UPD: NnSpec = NnSpec {
    b_bf16: false,
    rs: false,
    sk: true,
    beta: true,
    acc: false,
    b_i8: false,
    cs: false,
};
const NN_ATTN: NnSpec = NnSpec {
    b_bf16: true,
    rs: false,
    sk: false,
    beta: false,
    acc: false,
    b_i8: false,
    cs: false,
};
const NN_ATTN_ACC: NnSpec = NnSpec {
    b_bf16: true,
    rs: false,
    sk: false,
    beta: false,
    acc: true,
    b_i8: false,
    cs: false,
};

pub(crate) struct Kernels {
    lin_bf16: Kern,
    lin_relu2: Kern,
    lin_router: Kern,
    /// The router over bf16 weights (`OLALA_ROUTER_BF16=1`), f32 logits.
    lin_router_bf: Kern,
    nn_plain: Kern,
    nn_state_out: Kern,
    nn_state_upd: Kern,
    nn_attn: Kern,
    nn_attn_acc: Kern,
    /// Q·Kᵀ of a lone query tile (decode): [`emit::nn_dec`].
    nn_attn_dec: Kern,
    embed: Kern,
    geo1: Kern,
    geo2: Kern,
    rms_n: Kern,
    m_prep: Kern,
    m_weights: Kern,
    m_out: Kern,
    v_raw: Kern,
    v_shift: Kern,
    /// AArch64: `v_shift` leaves the normalized keys in `kscr`, this moves them into the
    /// transposed cache.
    kt_store: Option<Kern>,
    softmax: Kern,
    v_out: Kern,
    route: Kern,
    combine: Kern,
    argmax: Kern,
    qlin: Kern,
    qlin_relu2: Kern,
    /// The 8-bit decode linear layer (`OLALA_Q8` set), of group [`q8_group`].
    q8lin: Option<Kern>,
    /// The 8-bit K/V cache (`OLALA_KV8`): quantizer, byte `kt_store`, Q·Kᵀ, P·V, P·V carried.
    kv8: Option<[Kern; 5]>,
}
impl Kernels {
    pub(crate) fn new(mg: MGeom, vg: VGeom, experts: usize, top_k: usize) -> Result<Self> {
        let k = |name: &str, r: std::result::Result<Vec<u8>, String>| {
            Kern::new(emit::get(r.map_err(|e| format!("{name}: {e}"))))
        };
        Ok(Kernels {
            lin_bf16: k("lin_bf16", emit::linear(LIN_BF16))?,
            lin_relu2: k("lin_relu2", emit::linear(LIN_RELU2))?,
            lin_router: k("lin_router", emit::linear(LIN_ROUTER))?,
            lin_router_bf: k("lin_router_bf", emit::linear(LIN_ROUTER_BF))?,
            nn_plain: k("nn_plain", emit::nn(NN_PLAIN))?,
            nn_state_out: k("nn_state_out", emit::nn(NN_STATE_OUT))?,
            nn_state_upd: k("nn_state_upd", emit::nn(NN_STATE_UPD))?,
            nn_attn: k("nn_attn", emit::nn(NN_ATTN))?,
            nn_attn_acc: k("nn_attn_acc", emit::nn(NN_ATTN_ACC))?,
            nn_attn_dec: k("nn_attn_dec", emit::nn_dec(NN_ATTN))?,
            embed: k("embed", emit::embed_norm())?,
            geo1: k("geo1", emit::geodesic(false))?,
            geo2: k("geo2", emit::geodesic(true))?,
            rms_n: k("rms_n", emit::rms(mg.n))?,
            m_prep: k("m_prep", emit::m_prep(mg))?,
            m_weights: k("m_weights", emit::m_weights(mg))?,
            m_out: k("m_out", emit::m_out(mg))?,
            v_raw: k("v_raw", emit::v_raw(vg))?,
            v_shift: k("v_shift", emit::v_shift(vg))?,
            kt_store: kt_store_kern(vg)?,
            softmax: k("softmax", emit::softmax(vg.qh / vg.kv))?,
            v_out: k("v_out", emit::v_out(vg))?,
            route: k("route", emit::route(experts, top_k))?,
            combine: k("combine", emit::combine(top_k))?,
            argmax: k("argmax", emit::argmax())?,
            qlin: k("qlin", emit::qlin(false))?,
            qlin_relu2: k("qlin_relu2", emit::qlin(true))?,
            q8lin: if q8_list().is_empty() {
                None
            } else {
                Some(k("q8lin", emit::q8lin(q8_group(), q8_zmm()))?)
            },
            kv8: match kv8_kerns(vg).map_err(|e| err(format!("kv8: {e}")))? {
                None => None,
                Some([a, b, c, d, e]) => Some([
                    Kern::new(Ok(a))?,
                    Kern::new(Ok(b))?,
                    Kern::new(Ok(c))?,
                    Kern::new(Ok(d))?,
                    Kern::new(Ok(e))?,
                ]),
            },
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Per-phase profile (OLALA_PROF=1): wall time of every phase (pool dispatch and sync included), by
// name, prefill (forward of more than one token) and decode apart; printed after each prompt.

mod prof {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;
    type Tab = Vec<(&'static str, bool, f64, u64)>;
    static TAB: Mutex<Tab> = Mutex::new(Vec::new());
    static DECODE: AtomicBool = AtomicBool::new(false);
    pub(super) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("OLALA_PROF").is_some_and(|v| v == "1" || v == "2"))
    }
    /// `OLALA_PROF=2`: also the kernels inside the Mamba heads (`mh:` rows; their lock slows decode
    /// a lot).
    fn heads() -> bool {
        static H: OnceLock<bool> = OnceLock::new();
        *H.get_or_init(|| std::env::var_os("OLALA_PROF").is_some_and(|v| v == "2"))
    }
    pub(super) fn htime<R>(name: &'static str, f: impl FnOnce() -> R) -> R {
        if heads() {
            time(name, f)
        } else {
            f()
        }
    }
    pub(super) fn set_decode(d: bool) {
        DECODE.store(d, Ordering::Relaxed);
    }
    pub(super) fn decode() -> bool {
        DECODE.load(Ordering::Relaxed)
    }
    pub(super) fn start() -> Option<Instant> {
        on().then(Instant::now)
    }
    pub(super) fn stop(name: &'static str, t: Option<Instant>) {
        let Some(t) = t else { return };
        let dt = t.elapsed().as_secs_f64();
        let d = DECODE.load(Ordering::Relaxed);
        let mut tab = TAB.lock().unwrap();
        match tab.iter_mut().find(|e| e.0 == name && e.1 == d) {
            Some(e) => {
                e.2 += dt;
                e.3 += 1;
            }
            None => tab.push((name, d, dt, 1)),
        }
    }
    pub(super) fn time<R>(name: &'static str, f: impl FnOnce() -> R) -> R {
        let t = start();
        let r = f();
        stop(name, t);
        r
    }
    /// The `mh:` rows (inside `mamba_heads`) are summed over the worker threads: CPU time, not wall
    /// time.
    pub(super) fn report() {
        if !on() {
            return;
        }
        let mut tab = TAB.lock().unwrap();
        for d in [false, true] {
            let mut rows: Vec<_> = tab.iter().filter(|e| e.1 == d).cloned().collect();
            let total = rows
                .iter()
                .find(|e| e.0 == "(forward total)")
                .map_or(0.0, |e| e.2);
            let fw = rows
                .iter()
                .find(|e| e.0 == "(forward total)")
                .map_or(1, |e| e.3);
            rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
            let sum: f64 = rows
                .iter()
                .filter(|e| e.0 != "(forward total)" && !e.0.starts_with("mh:"))
                .map(|e| e.2)
                .sum();
            eprintln!(
                "[prof {}] {} forwards, {:.1} ms total, {:.1} ms outside the named phases",
                if d { "decode" } else { "prefill" },
                fw,
                total * 1e3,
                (total - sum) * 1e3
            );
            for e in &rows {
                eprintln!(
                    "[prof {}] {:<26} {:>9.2} ms {:>5.1} % {:>7} calls {:>8.2} us/call",
                    if d { "decode" } else { "prefill" },
                    e.0,
                    e.2 * 1e3,
                    100.0 * e.2 / total.max(1e-12),
                    e.3,
                    1e6 * e.2 / e.3 as f64
                );
            }
        }
        tab.clear();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Parallel phases: a list of (kernel, call, tasks), every task independent, taken from one counter.

struct Job {
    f: KFn,
    call: *const u8,
    tasks: usize,
}
struct SyncPtr<T>(T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
impl<T: Copy> SyncPtr<T> {
    fn get(&self) -> T {
        self.0
    }
}

/// Owns the call records of a phase while it runs.
#[derive(Default)]
struct Phase {
    name: &'static str,
    jobs: Vec<Job>,
    keep: Vec<Box<dyn std::any::Any>>,
}
impl Phase {
    fn new(name: &'static str) -> Phase {
        Phase {
            name,
            ..Phase::default()
        }
    }
    fn add<T: 'static>(&mut self, k: &Kern, call: T, tasks: usize) {
        let b = Box::new(call);
        let p = &*b as *const T as *const u8;
        self.keep.push(b);
        if tasks > 0 {
            self.jobs.push(Job {
                f: k.f,
                call: p,
                tasks,
            });
        }
    }
    fn run(self, workers: usize) {
        let name = self.name;
        let workers = team::wide(name, workers, prof::decode());
        prof::time(name, || self.run_untimed(workers));
    }
    fn run_untimed(self, workers: usize) {
        let starts: Vec<usize> = self
            .jobs
            .iter()
            .scan(0, |acc, j| {
                let s = *acc;
                *acc += j.tasks;
                Some(s)
            })
            .collect();
        let total: usize = self.jobs.iter().map(|j| j.tasks).sum();
        if total == 0 {
            return;
        }
        let next = AtomicUsize::new(0);
        let jobs = SyncPtr(&self.jobs);
        if claim_size(1, 1) == 0 {
            // One task per claim (the old loop, unchanged: OLALA_CLAIM=0).
            let work = |_: usize| {
                let jobs = &jobs;
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= total {
                        break;
                    }
                    let j = starts.partition_point(|&s| s <= i) - 1;
                    let job = &jobs.0[j];
                    unsafe { (job.f)(job.call, i - starts[j]) };
                }
            };
            if workers <= 1 || total == 1 {
                work(0);
            } else {
                dispatch(workers.min(total), workers, &work);
            }
            return;
        }
        // Guided runs of consecutive tasks (OLALA_CLAIM): the bounds laid out here, one `fetch_add`
        // per claim.
        let mut bounds = vec![0usize];
        let mut i = 0;
        while i < total {
            i += claim_size(total - i, workers);
            bounds.push(i.min(total));
        }
        let work = |_: usize| {
            let jobs = &jobs;
            loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                if c + 1 >= bounds.len() {
                    break;
                }
                for i in bounds[c]..bounds[c + 1] {
                    let j = starts.partition_point(|&s| s <= i) - 1;
                    let job = &jobs.0[j];
                    unsafe { (job.f)(job.call, i - starts[j]) };
                }
            }
        };
        if workers <= 1 || total == 1 {
            work(0);
        } else {
            dispatch(workers.min(total), workers, &work);
        }
    }
}

/// Consecutive tasks per claim of a phase, guided (`OLALA_CLAIM=gxcmax`, e.g. `8x24`): `remaining /
/// (workers·g)` clamped to 1..=cmax (sizes laid out before the phase), so the claims shrink to one
/// task at the end of the phase (a heavy last job, as fc_2 after the experts, is not left to a few
/// workers). M3 Ultra, the bench `lin_bench` (experts_out shape, 16 threads): one task per claim 1.
/// 79 ms/layer, 24 per claim 1.17 (presumably the counter's line moving between cores and dies at
/// every task, and consecutive tasks sharing their A rows; not proven). Default AArch64 `2x24` (M3
/// Ultra, 16 threads, `--q4`: pp512 601.8 → 646.3, decode 69.4 → 87 tok/s; `8x24` 633.4, `4x24`
/// 642.5, `1x24` 609.0); default on x86-64 too (Ryzen 9 9900X, 12 threads, `--q4`: 703.4 → 736.0,
/// decode 26.9 → 27.4; bf16 515.1 → 530.5; `1x24` 709–712, `3x24`/`4x24`/`2x16`/`2x48` within
/// 729–740). `claim_size(1, 1) == 0`: off (`OLALA_CLAIM=0`, one `fetch_add` per task, as before).
/// Bits unchanged.
fn claim_size(total: usize, workers: usize) -> usize {
    static C: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    let &(g, cmax) = C.get_or_init(|| {
        let d = (2, 24);
        match std::env::var("OLALA_CLAIM").as_deref() {
            Ok("0") => (0, 0),
            Ok(v) => v
                .split_once('x')
                .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                .filter(|&(g, c)| g > 0 && c > 0)
                .unwrap_or(d),
            Err(_) => d,
        }
    });
    if g == 0 {
        return 0;
    }
    (total / (workers.max(1) * g)).clamp(1, cmax)
}

/// Positions per task of `v_shift` (`OLALA_VSHIFT_RUN`, default 32 = a 64-byte line of the
/// transposed key cache). `OLALA_ATT_KB` (keys; 0 = the whole row at once, the witness): the tiles
/// of the attention go over the keys by blocks of that many (a multiple of 16), so that a block of
/// K and V is read from the cache by every row of the tile. Same bits. Default 1024 (`--q4` p32640:
/// Ryzen 9 9900X prefill 261 → 290, decode 11.6 → 13.7 tok/s; M3 Ultra prefill 186 → 199, decode
/// 21.4 → 31.1).
fn att_kb() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("OLALA_ATT_KB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(1024, |v| v.next_multiple_of(16))
    })
}

/// `OLALA_KV_PAD` (positions, a multiple of 16; default 64, 0 = the witness): added to the row
/// stride of the K/V cache. With the stride a power of two (contexts 8192, 32768) the 128 rows of
/// the transposed key cache (`2·cap` bytes apart) fall in the same cache sets; `--olala-ctx` 8256
/// or 8400 against 8192 at p8064: Ryzen 9 9900X decode +2.5 %, M3 Ultra +4–6 % (1 run each). Same
/// bits (a stride).
fn kv_pad() -> usize {
    std::env::var("OLALA_KV_PAD")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(64, |v| v.next_multiple_of(16))
}

/// Keys of a Q·Kᵀ task of [`Olala::attention_split`].
const ATT_KB: usize = 1024;

/// `OLALA_ATT_SPLIT` (keys; unset or 0 = never, the old path of one task per group): a lone query
/// tile (decode) over at least that many keys goes through [`Olala::attention_split`]. Off until
/// measured (md5 + A/B).
fn att_split() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        match std::env::var("OLALA_ATT_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(n) if n > 0 => n,
            _ => usize::MAX,
        }
    })
}

fn vshift_run() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("OLALA_VSHIFT_RUN")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&r| r > 0)
            .unwrap_or(32)
    })
}

/// `n` independent closures `f(task, worker)` over the pool.
fn par_for(name: &'static str, workers: usize, n: usize, f: impl Fn(usize, usize) + Sync) {
    let workers = team::wide(name, workers, prof::decode());
    prof::time(name, || par_for_untimed(workers, n, f));
}
fn par_for_untimed(workers: usize, n: usize, f: impl Fn(usize, usize) + Sync) {
    let next = AtomicUsize::new(0);
    let work = |w: usize| loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i, w);
    };
    if workers <= 1 || n == 1 {
        work(0);
    } else {
        dispatch(workers.min(n), workers, &work);
    }
}

/// `n` independent closures `f(task, worker)` split statically: member `w` of the `p =
/// workers.min(n)` members runs the tasks `w·n/p .. (w+1)·n/p` in order (the same tasks on the same
/// pinned thread at every call), no counter.
fn par_for_static(name: &'static str, workers: usize, n: usize, f: impl Fn(usize, usize) + Sync) {
    let workers = team::wide(name, workers, prof::decode());
    prof::time(name, || {
        let p = workers.min(n).max(1);
        let work = |w: usize| {
            for i in w * n / p..(w + 1) * n / p {
                f(i, w);
            }
        };
        if p <= 1 {
            work(0);
        } else {
            dispatch(p, workers, &work);
        }
    });
}

/// The heads of a Mamba-3 layer split statically over the workers ([`par_for_static`]) instead of
/// claimed one by one from a counter (`OLALA_MH_STATIC=0`, the witness). Same bits (the heads are
/// independent). Ryzen 9 9900X 12 t `--q4` (2026-11-21, 3 runs): decode p512 30.08 → 30.44, p8064
/// 24.31 → 24.63; `mamba_heads` 70.2 → 58.0 µs per layer.
fn mh_static() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| !std::env::var_os("OLALA_MH_STATIC").is_some_and(|v| v == "0"))
}

/// `work(id)` on `n` threads: Olala's team (`team.rs`), or the engine's pool with
/// `OLALA_POOL=global`.
fn dispatch(n: usize, workers: usize, work: &(impl Fn(usize) + Sync)) {
    if team::use_global() {
        crate::pool::thread_pool::global_pool()
            .collective(n, work, || {})
            .expect("olala: pool");
    } else {
        team::team(workers).run(n, work);
    }
}

/// The kernels of the 4-bit path (`--q4`): the engine's int8 quantizing node per input width, its
/// Q4 micro-kernels (1..4 rows) per (`k`, bytes between output rows).
#[derive(Default)]
pub(crate) struct Q4Set {
    quant: std::collections::HashMap<usize, Kern>,
    micro: std::collections::HashMap<(usize, usize), Vec<Kern>>,
}
impl Q4Set {
    /// Emit the kernels of the Q4 linear layers `(k, ldo)` (`ldo` in bf16 elements) and of the
    /// quantization of rows of each such `k`.
    pub(crate) fn new(uses: &[(usize, usize)]) -> Result<Self> {
        let mut q = Q4Set::default();
        for &(k, ldo) in uses {
            if !q.quant.contains_key(&k) {
                q.quant.insert(k, Kern::new(emit::get(emit::quantize(k)))?);
            }
            if !q.micro.contains_key(&(k, ldo)) {
                let one = |mr: usize| Kern::new(emit::get(emit::q4_micro(mr, k, 2 * ldo)));
                let tile = q4_kernels();
                q.micro
                    .insert((k, ldo), (1..=tile).map(one).collect::<Result<Vec<_>>>()?);
            }
        }
        Ok(q)
    }
}

/// A matrix of the model: bf16 in place (row-major), or 4-bit (`Weights::q4[i]`, the engine's Q4
/// layout), or bf16 with an 8-bit copy for the decode (`Weights::q8[i]`, `OLALA_Q8`).
#[derive(Clone, Copy)]
enum Mat {
    Bf(*const u16),
    Q4(usize),
    Q8(usize),
}
impl Mat {
    fn q4(self) -> bool {
        matches!(self, Mat::Q4(_))
    }
}
/// A matrix from row `row0` on, resolved to its bytes.
#[derive(Clone, Copy)]
enum MRef {
    Bf(*const u8),
    Q4(*const u8),
    /// The bf16 rows (prefill) and the 8-bit rows (decode), `ws` bytes apart.
    Q8 {
        bf: *const u8,
        q: *const u8,
        ws: usize,
    },
}

/// `OLALA_Q8=a,b,…` (`--q4` only): the matrices kept bf16 whose tensor name contains one of them
/// (`mixer_proj`, `fc_2`, and `output_experts`, `up_proj` when they are not 4-bit) get an 8-bit
/// copy read by the decode ([`emit::q8lin`]: int8 weights, absmax per group of [`q8_group`] along
/// k, f32 scale; bf16 activations widened exactly, never quantized); the prefill keeps the bf16
/// matrices. Unset: `mixer_proj,fc_2` with `--q4` on x86-64 (chosen 2026-11-21), none otherwise;
/// empty or `0`: none (the witness). Bits change.
fn q8_list() -> &'static [String] {
    static L: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    L.get_or_init(|| match std::env::var("OLALA_Q8") {
        Ok(v) => v
            .split(',')
            .filter(|x| !x.is_empty() && *x != "0")
            .map(String::from)
            .collect(),
        Err(_) if q4_x86_defaults() => vec!["mixer_proj".to_string(), "fc_2".to_string()],
        Err(_) => Vec::new(),
    })
}
/// Set by [`Olala::load_q4`] when the weights are 4-bit: the x86-64 decode defaults of `--q4`
/// (`OLALA_Q8`, `OLALA_KV8`) apply only then, so bf16 runs and AArch64 keep their bits.
static Q4_LOAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn q4_x86_defaults() -> bool {
    cfg!(target_arch = "x86_64") && Q4_LOAD.load(std::sync::atomic::Ordering::Relaxed)
}
/// `OLALA_Q8_G`: the 8-bit groups along k (default 64, the Metal recipe; a multiple of 16).
fn q8_group() -> usize {
    static G: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *G.get_or_init(|| {
        std::env::var("OLALA_Q8_G")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&g: &usize| g > 0 && g % 16 == 0)
            .unwrap_or(64)
    })
}
/// `OLALA_KV8` (x86-64): the attention layers' K/V cache in 8 bits ([`emit::kv8_quant`]: one f32
/// scale per group, position and row of HD, absmax / 127, int8 codes nearest even). `1` = keys and
/// values, `k` = keys only, `v` = values only; `0` = bf16 (the witness); unset = `1` with `--q4` on
/// x86-64 (chosen 2026-11-21), bf16 otherwise. The keys are read through an int8 copy `kt8`
/// [KV][HD][cap], the values through `v8` [KV][cap][HD]; no bf16 copy of the 8-bit side is kept
/// (`v_shift` writes the values into a scratch, `kv8_quant` quantizes them from there). Bits
/// change.
fn kv8() -> (bool, bool) {
    static M: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("OLALA_KV8").as_deref() {
        Ok("1") | Ok("kv") => (true, true),
        Ok("k") => (true, false),
        Ok("v") => (false, true),
        Err(_) if q4_x86_defaults() => (true, true),
        _ => (false, false),
    })
}
#[cfg(target_arch = "x86_64")]
const NN_QK8: NnSpec = NnSpec {
    b_bf16: false,
    rs: false,
    sk: false,
    beta: false,
    acc: false,
    b_i8: true,
    cs: true,
};
#[cfg(target_arch = "x86_64")]
const NN_PV8: NnSpec = NnSpec {
    b_bf16: false,
    rs: false,
    sk: true,
    beta: false,
    acc: false,
    b_i8: true,
    cs: false,
};
#[cfg(target_arch = "x86_64")]
const NN_PV8_ACC: NnSpec = NnSpec {
    b_bf16: false,
    rs: false,
    sk: true,
    beta: false,
    acc: true,
    b_i8: true,
    cs: false,
};
#[cfg(target_arch = "x86_64")]
fn kv8_kerns(vg: VGeom) -> std::result::Result<Option<[Vec<u8>; 5]>, String> {
    let (kq, vq) = kv8();
    if !kq && !vq {
        return Ok(None);
    }
    if !x86::kt_store_on() {
        return Err("OLALA_KV8 needs kt_store (unset OLALA_KT_STORE)".into());
    }
    Ok(Some([
        x86::kv8_quant(vg, kq, vq)?,
        x86::kt8_store(vg)?,
        x86::nn(NN_QK8)?,
        x86::nn(NN_PV8)?,
        x86::nn(NN_PV8_ACC)?,
    ]))
}
#[cfg(not(target_arch = "x86_64"))]
fn kv8_kerns(_: VGeom) -> std::result::Result<Option<[Vec<u8>; 5]>, String> {
    let (kq, vq) = kv8();
    if kq || vq {
        Err("OLALA_KV8: the 8-bit K/V cache is written for x86-64 only".into())
    } else {
        Ok(None)
    }
}

/// x86: the `zmm` 8-bit kernel where AVX-512 is (`OLALA_Q8_YMM=1`: the AVX2 one).
fn q8_zmm() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let f = crate::core::isa::feature;
        f("avx512f") && f("avx512bw") && !std::env::var_os("OLALA_Q8_YMM").is_some_and(|v| v == "1")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}
/// Bytes of an 8-bit row of `k` (group `g`): the codes, the f32 scales, padded to 16 (the Metal
/// `q4::q8_stride`).
fn q8_stride(k: usize, g: usize) -> usize {
    (k + 4 * (k / g)).next_multiple_of(16)
}
/// `rows` × `k` bf16 at `src` into 8-bit rows (absmax / 127 per group of `g`, round to nearest,
/// codes in ±127, f32 scale; the Metal `q4::quantize_q8`), over `threads` threads. Load time only.
fn quantize_q8(src: *const u16, rows: usize, k: usize, g: usize, threads: usize) -> Vec<u8> {
    let stride = q8_stride(k, g);
    // Linux: transparent huge pages asked before the first touch, as the own bf16 copies
    // (`OLALA_OWN_HUGE=0`: not).
    let mut out: Vec<u8> = Vec::with_capacity(rows * stride);
    #[cfg(target_os = "linux")]
    if !std::env::var_os("OLALA_OWN_HUGE").is_some_and(|v| v == "0") {
        let p = out.as_mut_ptr() as usize;
        let (a, e) = (p.next_multiple_of(4096), (p + rows * stride) & !4095);
        if e > a {
            unsafe {
                libc::madvise(a as *mut libc::c_void, e - a, 14 /* MADV_HUGEPAGE */)
            };
        }
    }
    out.resize(rows * stride, 0);
    let w = unsafe { std::slice::from_raw_parts(src, rows * k) };
    let per = rows.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (t, chunk) in out.chunks_mut(per * stride).enumerate() {
            s.spawn(move || {
                for (j, row) in chunk.chunks_mut(stride).enumerate() {
                    let r = t * per + j;
                    let get = |i: usize| f32::from_bits((w[r * k + i] as u32) << 16);
                    for grp in 0..k / g {
                        let m = (0..g).map(|i| get(grp * g + i).abs()).fold(0f32, f32::max);
                        let sc = m / 127.0;
                        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                        for i in 0..g {
                            row[grp * g + i] =
                                ((get(grp * g + i) * inv).round().clamp(-127.0, 127.0) as i8) as u8;
                        }
                        row[k + 4 * grp..k + 4 * grp + 4].copy_from_slice(&sc.to_le_bytes());
                    }
                }
            });
        }
    });
    out
}
/// An 8-bit copy of a bf16 matrix (`Mat::Q8`).
struct Q8Mat {
    bf: *const u16,
    bytes: Vec<u8>,
    stride: usize,
}

impl Phase {
    /// The engine's int8 quantizing node over `rows` rows of `k` bf16 (`src`, contiguous) into
    /// `dst`.
    fn add_quant(&mut self, q: &Q4Set, src: *const u16, dst: *mut u8, rows: usize, k: usize) {
        let mut b = Box::new(QuantCall {
            pc: crate::jit::execution::abi::PackCall {
                source: src,
                dest: dst as *mut u16,
                rows: std::ptr::null(),
            },
            rows,
        });
        b.pc.rows = &b.rows;
        let p = &*b as *const QuantCall as *const u8;
        self.keep.push(b);
        if rows > 0 {
            self.jobs.push(Job {
                f: q.quant[&k].f,
                call: p,
                tasks: rows,
            });
        }
    }
}

/// A linear layer over bf16 or 4-bit weights: `a` the bf16 input rows (`k` apart), `qa` the same
/// rows quantized (used by the 4-bit path, which needs `n` a multiple of 16), `out` bf16 `ldo`
/// apart; `relu2` the epilogue `bf16(relu(·)²)`.
/// `OLALA_PROF_SPLIT=1` (measurement): the MoE phases one matrix at a time (router, down, fc_1,
/// experts_in, fc_2: one more pool sync each) and the number of experts touched per layer.
fn prof_split() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("OLALA_PROF_SPLIT").is_some_and(|v| v == "1"))
}

fn mlin(
    ph: &mut Phase,
    ks: &Kernels,
    q: &Q4Set,
    m: MRef,
    a: *const u8,
    qa: *const u8,
    out: *mut u8,
    ldo: usize,
    rows: usize,
    k: usize,
    n: usize,
    relu2: bool,
) {
    match m {
        MRef::Bf(p) => lin(
            ph,
            if relu2 { &ks.lin_relu2 } else { &ks.lin_bf16 },
            a,
            k,
            p,
            out,
            ldo,
            rows,
            k,
            n,
        ),
        MRef::Q8 { bf, q, ws } => match &ks.q8lin {
            Some(kq) if prof::decode() && !relu2 => {
                assert!(
                    n % 4 == 0 && k % q8_group() == 0,
                    "olala: q8 linear of n {n}, k {k}"
                );
                ph.add(
                    kq,
                    Q8LinCall {
                        a,
                        w: q,
                        out,
                        m: rows,
                        k,
                        n,
                        lda: k,
                        ldo,
                        ws,
                    },
                    n.div_ceil(16),
                );
            }
            _ => lin(
                ph,
                if relu2 { &ks.lin_relu2 } else { &ks.lin_bf16 },
                a,
                k,
                bf,
                out,
                ldo,
                rows,
                k,
                n,
            ),
        },
        MRef::Q4(p) => {
            assert!(
                n % 16 == 0 && k % crate::jit::int8::GROUP == 0,
                "olala: q4 linear of n {n}, k {k}"
            );
            let mk = &q.micro[&(k, ldo)];
            let call = QLinCall {
                a: qa,
                w: p,
                out,
                m: rows,
                lda: crate::jit::int8::a_row_bytes(k),
                ldo: 2 * ldo,
                wblock: crate::jit::int8::block_bytes(k, true),
                kern: std::array::from_fn(|i| mk.get(i).map_or(0, |k| k.f as usize)),
            };
            ph.add(if relu2 { &ks.qlin_relu2 } else { &ks.qlin }, call, n / 16);
        }
    }
}

fn lin(
    ph: &mut Phase,
    k: &Kern,
    a: *const u8,
    lda: usize,
    w: *const u8,
    out: *mut u8,
    ldo: usize,
    m: usize,
    kdim: usize,
    n: usize,
) {
    // The kernel's contract (whole quads of columns, k by 8): a silent partial product otherwise.
    assert!(
        n % 4 == 0 && kdim % 8 == 0,
        "olala: linear of n {n}, k {kdim}"
    );
    ph.add(
        k,
        LinCall {
            a,
            w,
            out,
            m,
            k: kdim,
            n,
            lda,
            ldo,
        },
        n.div_ceil(16),
    );
}

// ---------------------------------------------------------------------------------------------------------------
// Weights.

struct MW {
    in_proj: Mat,
    in_dyn: Mat,
    b_norm: *const u16,
    c_norm: *const u16,
    b_bias: Vec<f32>,
    c_bias: Vec<f32>,
    mimo_x: Vec<f32>,
    mimo_z: Vec<f32>,
    mimo_o: Vec<f32>,
    d: Vec<f32>,
    dt_bias: Vec<f32>,
}
// The weights are read-only once loaded; the pointers point into the mapping the model owns.
unsafe impl Sync for MW {}
unsafe impl Sync for VW {}
struct VW {
    c_q: Mat,
    a_k: *const u16,
    a_v: *const u16,
    b_k: Mat,
    b_v: Mat,
    shift_k: *const u16,
    shift_v: *const u16,
    lambda: *const u16,
    q_norm: *const u16,
    k_norm: *const u16,
    scaler: Vec<f32>,
    gate: Mat,
}
struct Layer {
    m: Option<MW>,
    v: Option<VW>,
    mixer_proj: Mat,
    geo: [(f32, f32); 2],
    router: Vec<f32>,
    /// `router` rounded to bf16 (`OLALA_ROUTER_BF16=1`; empty otherwise).
    router_bf: Vec<u16>,
    expert_bias: Vec<f32>,
    down: Mat,
    up: Mat,
    w_in: Mat,
    w_out: Mat,
    fc1: Mat,
    fc2: Mat,
}

struct Weights {
    _map: memmap2::Mmap,
    /// Copies of the matrices whose row count is not a multiple of 4 (the linear kernel's quads),
    /// zero rows added.
    _pads: Vec<Vec<u16>>,
    embedding: *const u16,
    lm_head: Mat,
    layers: Vec<Layer>,
    /// The 4-bit matrices (`Mat::Q4`), the engine's Q4 layout (`jit/int8.rs`).
    q4: Vec<Vec<u8>>,
    /// The 8-bit copies (`Mat::Q8`, `OLALA_Q8`).
    q8: Vec<Q8Mat>,
}
// The 4-bit matrices are read-only once packed.
unsafe impl Sync for Layer {}

impl Weights {
    /// Matrix `m` of `k` columns from row `row0` on (a multiple of 16 when 4-bit).
    fn at(&self, m: Mat, row0: usize, k: usize) -> MRef {
        match m {
            Mat::Bf(p) => MRef::Bf(unsafe { p.add(row0 * k) } as *const u8),
            Mat::Q4(i) => {
                debug_assert!(row0 % 16 == 0);
                MRef::Q4(unsafe {
                    self.q4[i]
                        .as_ptr()
                        .add(row0 / 16 * crate::jit::int8::block_bytes(k, true))
                })
            }
            Mat::Q8(i) => {
                let q = &self.q8[i];
                MRef::Q8 {
                    bf: unsafe { q.bf.add(row0 * k) } as *const u8,
                    q: unsafe { q.bytes.as_ptr().add(row0 * q.stride) },
                    ws: q.stride,
                }
            }
        }
    }
}

/// Which matrices are 4-bit (`--q4`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Q4Mode {
    /// All bf16.
    Off,
    /// The candidates of OLALA.md §6 whose rows are a multiple of 16 and columns of 32: `in_proj`,
    /// `in_proj_dyn`, `c_q`, `W_B_k`, `W_B_v`, `gate_proj`, `mixer_proj`, `down_proj`,
    /// `up_proj`, the two expert tensors, `fc_1`, `fc_2`, `lm_head`.
    All,
    /// The same but the matrices that read the outliers of OLALA.md §5 (`mixer_proj`, `fc_2`,
    /// `output_experts`, `up_proj`), kept bf16.
    Keep16,
}

/// What `load_weights` may make 4-bit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cand {
    Yes,
    /// A reader of the outliers (kept bf16 under [`Q4Mode::Keep16`]).
    Outlier,
}

/// Read `buf.len()` bytes of `file` at `off` (the 4-bit candidates are read this way, not through
/// the mapping, so that their bf16 pages do not stay in the process's resident set).
fn read_at(file: &std::fs::File, map: &[u8], off: usize, buf: &mut [u8]) -> Result<()> {
    #[cfg(unix)]
    {
        let _ = map;
        std::os::unix::fs::FileExt::read_exact_at(file, buf, off as u64).map_err(err)
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        buf.copy_from_slice(&map[off..off + buf.len()]);
        Ok(())
    }
}

/// The bf16 matrices read into the engine's own memory instead of in place from the map
/// (`OLALA_OWN=a,b,…`: those whose tensor name contains one of them; `.` all; `0` none). M3 Ultra
/// (M3 Ultra, 16 threads, `--q4`): the same `experts_out` reads its weights in 113–116 ms from the
/// map, 43.9 ms from own memory (the bench `lin_bench`: 42); pp512 647.9 → 716.6 with all of them
/// (`output_experts` alone 708.3), decode 88.0 → 90.4. Why the map is slower is not established
/// (the page cache's pages against anonymous ones). bf16: 450.5 → 536.4. Ryzen 9 9900X (12
/// threads): prefill unchanged, decode +2 % with huge pages (below). Default: all. Load: +0.1 s
/// (`--q4`), +0.4 s (bf16).
fn own_list() -> Vec<String> {
    let v = std::env::var("OLALA_OWN").unwrap_or_else(|_| ".".into());
    if v == "0" {
        return Vec::new();
    }
    v.split(',')
        .filter(|x| !x.is_empty())
        .map(String::from)
        .collect()
}

/// Read the matrices `(file offset, destination, bytes)` in pieces of 2 MiB over `threads` threads.
fn read_all(
    file: &std::fs::File,
    map: &[u8],
    reads: &[(usize, SyncPtr<*mut u8>, usize)],
    threads: usize,
) -> Result<()> {
    const PIECE: usize = 1 << 21;
    let mut jobs = Vec::new();
    for (i, r) in reads.iter().enumerate() {
        let mut o = 0;
        while o < r.2 {
            jobs.push((i, o, PIECE.min(r.2 - o)));
            o += PIECE;
        }
    }
    let next = AtomicUsize::new(0);
    let fail = std::sync::Mutex::new(None);
    std::thread::scope(|sc| {
        for _ in 0..threads.max(1) {
            sc.spawn(|| loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(i, o, n)) = jobs.get(j) else { break };
                let (off, dst, _) = &reads[i];
                // Disjoint pieces of the destination.
                let buf = unsafe { std::slice::from_raw_parts_mut(dst.get().add(o), n) };
                if let Err(e) = read_at(file, map, off + o, buf) {
                    *fail.lock().unwrap() = Some(e);
                    break;
                }
            });
        }
    });
    match fail.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Pack the 4-bit matrices `(file offset, rows, k)` with the engine's packer
/// (`jit/int8.rs::pack_q4`), in pieces of whole R16 blocks over `threads` threads (the bytes of one
/// pass over the whole matrix).
fn pack_all(
    file: &std::fs::File,
    map: &[u8],
    packs: &[(usize, usize, usize)],
    threads: usize,
) -> Result<Vec<Vec<u8>>> {
    use crate::jit::int8::{block_bytes, pack_q4};
    let mut out: Vec<Vec<u8>> = packs
        .iter()
        .map(|&(_, rows, k)| vec![0u8; rows / 16 * block_bytes(k, true)])
        .collect();
    let mut jobs = Vec::new();
    for (i, &(off, rows, k)) in packs.iter().enumerate() {
        let piece = ((1usize << 21) / k / 16 * 16).max(16);
        let mut r = 0;
        while r < rows {
            let n = piece.min(rows - r);
            jobs.push((i, off + 2 * r * k, r, n, k));
            r += n;
        }
    }
    let dst: Vec<SyncPtr<*mut u8>> = out.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
    let next = AtomicUsize::new(0);
    let fail = std::sync::Mutex::new(None);
    std::thread::scope(|sc| {
        for _ in 0..threads.max(1) {
            sc.spawn(|| {
                let mut buf: Vec<u16> = Vec::new();
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(i, off, r, n, k)) = jobs.get(j) else {
                        break;
                    };
                    buf.resize(n * k, 0);
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, 2 * n * k)
                    };
                    if let Err(e) = read_at(file, map, off, bytes) {
                        *fail.lock().unwrap() = Some(e);
                        break;
                    }
                    let packed = pack_q4(&buf, n, k);
                    // Disjoint byte ranges of `out[i]`: rows r..r+n are the R16 blocks r/16.. of
                    // the matrix.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            packed.as_ptr(),
                            dst[i].get().add(r / 16 * block_bytes(k, true)),
                            packed.len(),
                        )
                    };
                }
            });
        }
    });
    if let Some(e) = fail.into_inner().unwrap() {
        return Err(e);
    }
    Ok(out)
}

/// What the load maps ahead of the first prompt (`OLALA_PREFAULT`): `1` (default) the matrices read
/// in place from the checkpoint (the bf16 ones: under `--q4` the four outlier readers, 5.9 GB), so
/// the first prefill does not pay their page faults (the pages the first prompts touch anyway;
/// llama.cpp maps its file with `MAP_POPULATE`); `0` nothing (the old way); `all` the whole file
/// (packed tensors included: RSS).
fn prefault_mode() -> &'static str {
    static M: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    M.get_or_init(|| std::env::var("OLALA_PREFAULT").unwrap_or_else(|_| "1".into()))
}

/// Maps the pages of `ranges` (address, bytes). Linux: `MADV_POPULATE_READ`; elsewhere (or if
/// refused) one read per 4 KiB.
fn prefault(ranges: &[(usize, usize)]) {
    let t = std::time::Instant::now();
    let mut total = 0usize;
    for &(p, len) in ranges {
        let (a, end) = (p & !4095, p + len);
        total += end - a;
        #[cfg(target_os = "linux")]
        let ok = unsafe {
            libc::madvise(
                a as *mut libc::c_void,
                end - a,
                22, /* MADV_POPULATE_READ */
            )
        } == 0;
        #[cfg(not(target_os = "linux"))]
        let ok = false;
        if !ok {
            let mut s = 0u8;
            for i in (a..end).step_by(4096) {
                s ^= unsafe { std::ptr::read_volatile(i as *const u8) };
            }
            std::hint::black_box(s);
        }
    }
    eprintln!(
        "[olala] prefault of {:.2} GB in {:.2} s",
        total as f64 / 1e9,
        t.elapsed().as_secs_f64()
    );
}

fn load_weights(dir: &Path, cfg: &OlalaConfig, mode: Q4Mode, threads: usize) -> Result<Weights> {
    let file = std::fs::File::open(dir.join("model.safetensors")).map_err(err)?;
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(err)?;
    let st = safetensors::SafeTensors::deserialize(&map).map_err(err)?;
    let mut held = Vec::new();
    for (name, view) in st.tensors() {
        held.push((name, format!("{:?}", view.dtype()), view.shape().to_vec()));
    }
    cfg.check_tensors(
        held.iter()
            .map(|(n, d, s)| (n.as_str(), d.as_str(), s.as_slice())),
    )?;
    let bf = |name: &str| -> Result<*const u16> {
        let v = st.tensor(name).map_err(|e| err(format!("{name}: {e}")))?;
        if v.dtype() != safetensors::Dtype::BF16 {
            return Err(err(format!("{name} is not bf16")));
        }
        Ok(v.data().as_ptr() as *const u16)
    };
    let f32v = |name: &str| -> Result<Vec<f32>> {
        let v = st.tensor(name).map_err(|e| err(format!("{name}: {e}")))?;
        match v.dtype() {
            safetensors::Dtype::F32 => Ok(v
                .data()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            // An all-bf16 checkpoint (`check_tensors` accepted it): widened exactly.
            safetensors::Dtype::BF16 => Ok(v
                .data()
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect()),
            _ => Err(err(format!("{name} is not f32"))),
        }
    };
    // A matrix of `rows` × `k` with rows % 4 != 0 (small test models only) is copied with zero rows
    // up to a quad.
    let mut pads: Vec<Vec<u16>> = Vec::new();
    let d = cfg.hidden_size;
    let mut quad = |p: *const u16, rows: usize, k: usize| -> *const u16 {
        if rows % 4 == 0 {
            return p;
        }
        let mut v = vec![0u16; rows.next_multiple_of(4) * k];
        v[..rows * k].copy_from_slice(unsafe { std::slice::from_raw_parts(p, rows * k) });
        let q = v.as_ptr();
        pads.push(v);
        q
    };
    // The 4-bit candidates: (offset in the file, rows, k) to pack.
    let mut packs: Vec<(usize, usize, usize)> = Vec::new();
    // A measuring aid: `OLALA_Q4_SKIP=a,b,…` keeps bf16 every candidate whose tensor name contains
    // one of them.
    let skip: Vec<String> = std::env::var("OLALA_Q4_SKIP")
        .map(|v| {
            v.split(',')
                .filter(|x| !x.is_empty())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    // `OLALA_Q4_ALSO=a,b,…`: under `Keep16` (the `--q4` default), the outlier readers whose name
    // contains one of them are made 4-bit too. Bits change. Ryzen 9 9900X, 12 threads,
    // `output_experts`: pp512 737 → 829 tok/s, decode 27.7 → 29.2; KL against our bf16 on q0
    // 0.277 → 0.174, q1 0.097 → 0.100. Unset: `output_experts,up_proj` since 2026-11-20 (the
    // CPU `--q4` recipe keeps only `mixer_proj` and `fc_2` bf16; Ryzen 9 9900X pp512 737 → 846,
    // 128-step KL vs bf16 0.143 → 0.111; the GPU engines keep the 4-family recipe).
    // `OLALA_Q4_ALSO=` (empty) = the 4-family recipe, the previous default.
    let also: Vec<String> = match std::env::var("OLALA_Q4_ALSO") {
        Ok(v) => v
            .split(',')
            .filter(|x| !x.is_empty())
            .map(String::from)
            .collect(),
        Err(_) => vec!["output_experts".into(), "up_proj".into()],
    };
    // The matrices read in place from the map (address, bytes), for the prefault.
    let mut inplace: Vec<(usize, usize)> = Vec::new();
    // The bf16 matrices read into the engine's own memory (`OLALA_OWN`): (file offset, destination,
    // bytes).
    let own = own_list();
    let mut owned: Vec<Vec<u16>> = Vec::new();
    let mut reads: Vec<(usize, SyncPtr<*mut u8>, usize)> = Vec::new();
    // The 8-bit copies to make (`OLALA_Q8`): (bf16 rows, rows, k), quantized once the bf16 matrices
    // are read.
    let mut q8jobs: Vec<(SyncPtr<*const u16>, usize, usize)> = Vec::new();
    let g8 = q8_group();
    let mut mat = |name: &str,
                   rows: usize,
                   k: usize,
                   cand: Cand,
                   quad: &mut dyn FnMut(*const u16, usize, usize) -> *const u16|
     -> Result<Mat> {
        let p = bf(name)?;
        let mut q8m = |bfp: *const u16, rows: usize, k: usize| -> Mat {
            if mode != Q4Mode::Off
                && k % g8 == 0
                && q8_list().iter().any(|x| name.contains(x.as_str()))
            {
                q8jobs.push((SyncPtr(bfp), rows, k));
                return Mat::Q8(q8jobs.len() - 1);
            }
            Mat::Bf(bfp)
        };
        let q = match (mode, cand) {
            (Q4Mode::Off, _) => false,
            (Q4Mode::Keep16, Cand::Outlier) if !also.iter().any(|x| name.contains(x.as_str())) => {
                false
            }
            _ => {
                rows % 16 == 0
                    && k % crate::jit::int8::GROUP == 0
                    && !skip.iter().any(|x| name.contains(x.as_str()))
            }
        };
        if q {
            packs.push((p as usize - map.as_ptr() as usize, rows, k));
            return Ok(Mat::Q4(packs.len() - 1));
        }
        let q = quad(p, rows, k);
        if q == p && own.iter().any(|x| name.contains(x.as_str())) {
            // Read into the engine's own memory below (`OLALA_OWN`), not through the map.
            let mut v: Vec<u16> = Vec::with_capacity(rows * k);
            let dst = v.as_mut_ptr();
            // Linux: transparent huge pages asked for the buffer before its first touch
            // (`OLALA_OWN_HUGE=0`: not). Ryzen 9 9900X, 12 threads: decode `--q4` 27.22
            // → 27.76, bf16 15.39 → 15.63; prefill unchanged.
            #[cfg(target_os = "linux")]
            if !std::env::var_os("OLALA_OWN_HUGE").is_some_and(|v| v == "0") {
                let (a, e) = (
                    (dst as usize).next_multiple_of(4096),
                    (dst as usize + rows * k * 2) & !4095,
                );
                if e > a {
                    unsafe {
                        libc::madvise(a as *mut libc::c_void, e - a, 14 /* MADV_HUGEPAGE */)
                    };
                }
            }
            reads.push((
                p as usize - map.as_ptr() as usize,
                SyncPtr(dst as *mut u8),
                rows * k * 2,
            ));
            owned.push(v);
            return Ok(q8m(dst, rows, k));
        }
        if q == p {
            inplace.push((p as usize, rows * k * 2));
        }
        Ok(if q == p { q8m(q, rows, k) } else { Mat::Bf(q) })
    };
    let (mo, inner, ny) = (
        cfg.moe,
        cfg.mamba.inner(),
        cfg.attn.signal_heads * cfg.attn.head_dim,
    );
    let (ma, at) = (cfg.mamba, cfg.attn);
    let mut layers = Vec::new();
    for (l, kind) in cfg.layers.iter().enumerate() {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        let scalar = |s: &str| -> Result<f32> { Ok(f32v(&p(s))?[0]) };
        let (m, v) = match kind {
            OlalaMixer::Mamba3 => (
                Some(MW {
                    in_proj: mat(
                        &p("mixer.in_proj.weight"),
                        ma.in_proj_rows(),
                        d,
                        Cand::Yes,
                        &mut quad,
                    )?,
                    in_dyn: mat(
                        &p("mixer.in_proj_dyn.weight"),
                        ma.dyn_rows(),
                        d,
                        Cand::Yes,
                        &mut quad,
                    )?,
                    b_norm: bf(&p("mixer.B_norm.norm.weight"))?,
                    c_norm: bf(&p("mixer.C_norm.norm.weight"))?,
                    b_bias: f32v(&p("mixer.B_bias"))?,
                    c_bias: f32v(&p("mixer.C_bias"))?,
                    mimo_x: f32v(&p("mixer.in_proj_mimo_x"))?,
                    mimo_z: f32v(&p("mixer.in_proj_mimo_z"))?,
                    mimo_o: f32v(&p("mixer.out_proj_mimo"))?,
                    d: f32v(&p("mixer.D"))?,
                    dt_bias: f32v(&p("mixer.dt_bias"))?,
                }),
                None,
            ),
            OlalaMixer::Attention => (
                None,
                Some(VW {
                    c_q: mat(
                        &p("mixer.c_q.weight"),
                        at.q_heads * at.head_dim,
                        d,
                        Cand::Yes,
                        &mut quad,
                    )?,
                    a_k: quad(bf(&p("mixer.W_A_k.weight"))?, at.kv_heads * at.rank, d),
                    a_v: quad(bf(&p("mixer.W_A_v.weight"))?, at.kv_heads * at.rank, d),
                    b_k: mat(
                        &p("mixer.W_B_k.weight"),
                        at.rank * at.head_dim,
                        d,
                        Cand::Yes,
                        &mut quad,
                    )?,
                    b_v: mat(
                        &p("mixer.W_B_v.weight"),
                        at.rank * at.head_dim,
                        d,
                        Cand::Yes,
                        &mut quad,
                    )?,
                    shift_k: quad(bf(&p("mixer.shift_proj_k.weight"))?, at.kv_heads, d),
                    shift_v: quad(bf(&p("mixer.shift_proj_v.weight"))?, at.kv_heads, d),
                    lambda: quad(bf(&p("mixer.lambda_proj.weight"))?, at.kv_heads, d),
                    q_norm: bf(&p("mixer.q_norm.norm.weight"))?,
                    k_norm: bf(&p("mixer.k_norm.norm.weight"))?,
                    scaler: f32v(&p("mixer.softmax_scaler"))?,
                    gate: mat(
                        &p("gate_proj.weight"),
                        at.signal_heads * at.head_dim,
                        d,
                        Cand::Yes,
                        &mut quad,
                    )?,
                }),
            ),
        };
        let mk = if m.is_some() { inner } else { ny };
        layers.push(Layer {
            m,
            v,
            mixer_proj: mat(&p("mixer_proj.weight"), d, mk, Cand::Outlier, &mut quad)?,
            geo: [
                (
                    scalar("geodesic_mixer.scale")?,
                    scalar("geodesic_mixer.bias")?,
                ),
                (scalar("geodesic_mlp.scale")?, scalar("geodesic_mlp.bias")?),
            ],
            router: f32v(&p("mlp.moe_gate.weight"))?,
            router_bf: if router_bf16() {
                f32v(&p("mlp.moe_gate.weight"))?
                    .iter()
                    .map(|x| {
                        let b = x.to_bits();
                        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
                    })
                    .collect()
            } else {
                Vec::new()
            },
            expert_bias: f32v(&p("mlp.expert_bias"))?,
            down: mat(
                &p("mlp.down_proj.weight"),
                mo.latent,
                d,
                Cand::Yes,
                &mut quad,
            )?,
            up: mat(
                &p("mlp.up_proj.weight"),
                d,
                mo.latent,
                Cand::Outlier,
                &mut quad,
            )?,
            w_in: mat(
                &p("mlp.experts.experts.weight"),
                mo.experts * mo.inter,
                mo.latent,
                Cand::Yes,
                &mut quad,
            )?,
            w_out: mat(
                &p("mlp.experts.output_experts.weight"),
                mo.experts * mo.latent,
                mo.inter,
                Cand::Outlier,
                &mut quad,
            )?,
            fc1: mat(
                &p("mlp.shared_experts.fc_1.weight"),
                mo.shared_inter,
                d,
                Cand::Yes,
                &mut quad,
            )?,
            fc2: mat(
                &p("mlp.shared_experts.fc_2.weight"),
                d,
                mo.shared_inter,
                Cand::Outlier,
                &mut quad,
            )?,
        });
    }
    let embedding = bf("model.embedding.weight")?;
    let lm_head = mat("lm_head.weight", cfg.vocab_size, d, Cand::Yes, &mut quad)?;
    drop(st);
    if !reads.is_empty() {
        let t0 = std::time::Instant::now();
        read_all(&file, &map, &reads, threads)?;
        eprintln!(
            "[olala] {} bf16 matrices read into own memory ({:.2} GB) in {:.2} s",
            reads.len(),
            reads.iter().map(|r| r.2).sum::<usize>() as f64 * 1e-9,
            t0.elapsed().as_secs_f64()
        );
        // The capacity was filled by `read_all`.
        for v in owned.iter_mut() {
            unsafe { v.set_len(v.capacity()) };
        }
    }
    pads.extend(owned);
    let t0 = std::time::Instant::now();
    let q8: Vec<Q8Mat> = q8jobs
        .iter()
        .map(|(p, rows, k)| Q8Mat {
            bf: p.get(),
            bytes: quantize_q8(p.get(), *rows, *k, g8, threads),
            stride: q8_stride(*k, g8),
        })
        .collect();
    if !q8.is_empty() {
        let (params, bytes): (usize, usize) = (
            q8jobs.iter().map(|j| j.1 * j.2).sum(),
            q8.iter().map(|m| m.bytes.len()).sum(),
        );
        eprintln!("[olala] q8 (OLALA_Q8={:?}, group {g8}, decode only, {}): {} matrices, {:.3} G weights in {:.3} GB (their bf16 {:.3} GB kept for the prefill), quantized in {:.2} s", q8_list(), if q8_zmm() { "zmm" } else { "ymm" }, q8.len(), params as f64 * 1e-9, bytes as f64 * 1e-9, 2.0 * params as f64 * 1e-9, t0.elapsed().as_secs_f64());
    }
    let t0 = std::time::Instant::now();
    let q4 = pack_all(&file, &map, &packs, threads)?;
    if !packs.is_empty() {
        let (params, bytes): (usize, usize) = (
            packs.iter().map(|p| p.1 * p.2).sum(),
            q4.iter().map(|v| v.len()).sum(),
        );
        eprintln!("[olala] q4 ({mode:?}, outlier readers also 4-bit: {also:?}): {} matrices, {:.2} G weights in {:.2} GB (bf16 {:.2} GB) packed in {:.1} s", packs.len(), params as f64 * 1e-9, bytes as f64 * 1e-9, 2.0 * params as f64 * 1e-9, t0.elapsed().as_secs_f64());
    }
    match prefault_mode() {
        "0" => {}
        "all" => prefault(&[(map.as_ptr() as usize, map.len())]),
        _ => prefault(&inplace),
    }
    Ok(Weights {
        _map: map,
        _pads: pads,
        embedding,
        lm_head,
        layers,
        q4,
        q8,
    })
}

// ---------------------------------------------------------------------------------------------------------------
// State and buffers.

struct MState {
    st: Vec<f32>,    // [H][N][P] (Sᵀ per head)
    theta: Vec<f32>, // [H][A]
    kcar: Vec<f32>,  // [H][R][N]
    vcar: Vec<f32>,  // [H][R][P]
}
struct VState {
    kt: Vec<u16>, // [KV][HD][cap] (empty with the 8-bit keys)
    v: Vec<u16>,  // [KV][cap][HD]
    kt8: Vec<u8>, // OLALA_KV8 keys: [KV][HD][cap] int8, scales `ks` [KV][cap]
    v8: Vec<u8>,  // OLALA_KV8 values: [KV][cap][HD] int8, scales `vsc` [KV][cap]
    ks: Vec<f32>,
    vsc: Vec<f32>,
    raw: Vec<u16>, // the last token's raw k, v: [2][KV][HD]
}

struct Bufs {
    h: Vec<u16>,
    u: Vec<u16>,
    dynr: Vec<u16>,
    dynn: Vec<u16>,
    y: Vec<u16>,
    mix: Vec<u16>,
    ws: Vec<f32>,
    proj: Vec<u16>,
    raw: Vec<u16>,
    kscr: Vec<u16>,
    /// OLALA_KV8 keys: the int8 codes of `kscr` before the byte `kt_store`, [t][KV][HD].
    k8scr: Vec<u8>,
    /// OLALA_KV8 values: `v_shift`'s bf16 value rows [KV][MAX_BATCH][HD] before `kv8_quant`.
    vscr: Vec<u16>,
    qbuf: Vec<f32>,
    obuf: Vec<f32>,
    scores: Vec<f32>,
    logits_r: Vec<f32>,
    route_scr: Vec<f32>,
    ids: Vec<u32>,
    probs: Vec<f32>,
    x0: Vec<u16>,
    xg: Vec<u16>,
    eh: Vec<u16>,
    eo: Vec<u16>,
    ptrs: Vec<usize>,
    rc: Vec<u16>,
    ru: Vec<u16>,
    sh1: Vec<u16>,
    sh2: Vec<u16>,
    logits: Vec<u16>,
    /// The inputs of the 4-bit layers quantized (empty without `--q4`): `h`, `y`, `xg`, `eh`,
    /// `sh1`, `rc`.
    qh: Vec<u8>,
    qy: Vec<u8>,
    qx: Vec<u8>,
    /// `x0` quantized (`t` rows), gathered into `qx` with the bf16 rows.
    qx0: Vec<u8>,
    qe: Vec<u8>,
    qs: Vec<u8>,
    qr: Vec<u8>,
}

/// Olala in bf16 on the CPU.
pub struct Olala {
    pub cfg: OlalaConfig,
    w: Weights,
    k: Kernels,
    q4: Q4Set,
    mg: MGeom,
    vg: VGeom,
    ms: Vec<Option<MState>>,
    vs: Vec<Option<VState>>,
    b: Bufs,
    /// Row stride of the K/V cache in positions: `lim` plus [`kv_pad`].
    cap: usize,
    /// Positions the context holds (`--olala-ctx`, a multiple of 16).
    lim: usize,
    pos: usize,
    workers: usize,
    /// Per-block inputs of every forward since it was set, one entry per forward call (bf16,
    /// `[blocks + 1][T][d]` each), when asked.
    pub hidden: Option<Vec<Vec<u16>>>,
    /// With `hidden`: also the state between the mixer and the MoE of every block (`[2·blocks +
    /// 1][T][d]`; `OLALA_HIDDEN_MID=1`, a debugging aid).
    pub hidden_mid: bool,
    /// A debugging aid (`OLALA_INJECT=FILE`, bf16 `[blocks + 1][L][d]`, e.g. a reference's
    /// per-block inputs): every block starts from the file's rows instead of the previous
    /// block's output, so that the per-block inputs dumped with `hidden` measure each block's
    /// own error.
    inject: Option<Vec<u16>>,
}

const PROJ_PARTS: usize = 9;

impl Olala {
    pub fn load(dir: &Path, threads: usize, cap: usize) -> Result<Olala> {
        Self::load_q4(dir, threads, cap, Q4Mode::Off)
    }

    /// [`Self::load`] with the matrices of `mode` in 4 bits.
    pub fn load_q4(dir: &Path, threads: usize, cap: usize, mode: Q4Mode) -> Result<Olala> {
        Q4_LOAD.store(mode != Q4Mode::Off, std::sync::atomic::Ordering::Relaxed);
        let text = std::fs::read_to_string(dir.join("config.json")).map_err(err)?;
        let cfg = OlalaConfig::from_json(&text)?;
        let (ma, at, mo) = (cfg.mamba, cfg.attn, cfg.moe);
        let d = cfg.hidden_size;
        let lim = cap.next_multiple_of(16).min(at.window);
        let cap = lim + kv_pad();
        let mg = MGeom::new(
            ma.heads,
            ma.head_dim,
            ma.d_state,
            ma.rank,
            ma.angles,
            M_BLOCK,
        );
        let vg = VGeom {
            qh: at.q_heads,
            kv: at.kv_heads,
            hd: at.head_dim,
            rank: at.rank,
        };
        let checks = [
            (d % 8 == 0, "hidden size a multiple of 8"),
            (
                mo.latent % 8 == 0 && mo.inter % 8 == 0 && mo.shared_inter % 8 == 0,
                "MoE widths multiples of 8",
            ),
            (
                ma.head_dim % 16 == 0 && ma.d_state % 16 == 0 && (ma.heads * ma.head_dim) % 8 == 0,
                "Mamba-3 P, N multiples of 16",
            ),
            (
                at.head_dim % 16 == 0 && at.q_heads / at.kv_heads == 4,
                "attention head dim a multiple of 16, groups of 4",
            ),
            (
                16 % ma.rank == 0 && ma.angles <= ma.d_state / 2,
                "Mamba-3 rank dividing 16",
            ),
            (mo.top_k <= 16, "top-k ≤ 16"),
        ];
        for (ok, what) in checks {
            if !ok {
                return Err(err(format!("unsupported geometry: needs {what}")));
            }
        }
        let k = Kernels::new(mg, vg, mo.experts, mo.top_k)?;
        let inject = match std::env::var_os("OLALA_INJECT") {
            Some(f) => Some(
                std::fs::read(&f)
                    .map_err(err)?
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect(),
            ),
            None => None,
        };
        let pack_threads = std::thread::available_parallelism().map_or(threads, |n| n.get());
        let w = load_weights(dir, &cfg, mode, pack_threads)?;
        let mut ms = Vec::new();
        let mut vs = Vec::new();
        for kind in &cfg.layers {
            match kind {
                OlalaMixer::Mamba3 => {
                    ms.push(Some(MState {
                        st: vec![0.0; mg.h * mg.n * mg.p],
                        theta: vec![0.0; mg.h * mg.angles],
                        kcar: vec![0.0; mg.h * mg.r * mg.n],
                        vcar: vec![0.0; mg.h * mg.r * mg.p],
                    }));
                    vs.push(None);
                }
                OlalaMixer::Attention => {
                    ms.push(None);
                    let (kq, vq) = kv8();
                    let n = vg.kv * vg.hd * cap;
                    vs.push(Some(VState {
                        kt: vec![0; if kq { 0 } else { n }],
                        v: vec![0; if vq { 0 } else { n }],
                        kt8: vec![0; if kq { n } else { 0 }],
                        v8: vec![0; if vq { n } else { 0 }],
                        ks: vec![0.0; if kq { vg.kv * cap + 32 } else { 0 }],
                        vsc: vec![0.0; if vq { vg.kv * cap + 32 } else { 0 }],
                        raw: vec![0; 2 * vg.kv * vg.hd],
                    }));
                }
            }
        }
        let t = MAX_BATCH;
        let lay = mg.layout();
        let workers = crate::pool::thread_pool::global_pool()
            .num_workers()
            .max(1)
            .min(threads.max(1));
        let qrows = t * (vg.qh / vg.kv);
        let proj_w = proj_width(&cfg);
        let q4 = if mode == Q4Mode::Off {
            Q4Set::default()
        } else {
            Q4Set::new(&q4_uses(&cfg))?
        };
        let qb = |rows: usize, k: usize| {
            if mode == Q4Mode::Off || k % crate::jit::int8::GROUP != 0 {
                Vec::new()
            } else {
                vec![0u8; crate::jit::int8::a_bytes(rows, k)]
            }
        };
        let b = Bufs {
            h: vec![0; t * d],
            u: vec![0; t * ma.in_proj_rows().next_multiple_of(4)],
            dynr: vec![0; t * ma.dyn_rows().next_multiple_of(4)],
            dynn: vec![0; t * 2 * ma.rank * ma.d_state],
            y: vec![0; t * (ma.inner()).max(at.signal_heads * at.head_dim)],
            mix: vec![0; t * d],
            ws: vec![0.0; mg.h * lay.len],
            proj: vec![0; t * proj_w],
            raw: vec![0; (t + 1) * 2 * vg.kv * vg.hd],
            kscr: vec![0; t * if k.kt_store.is_some() { vg.kv } else { 1 } * vg.hd],
            k8scr: vec![0; if kv8().0 { t * vg.kv * vg.hd } else { 0 }],
            vscr: vec![0; if kv8().1 { vg.kv * t * vg.hd } else { 0 }],
            qbuf: vec![0.0; vg.kv * qrows * vg.hd],
            obuf: vec![0.0; vg.kv * qrows * vg.hd],
            // The tiles' scores per worker, or every group's at once (`attention_split`).
            scores: vec![
                0.0;
                (team::wide_factor() * workers).max(vg.kv) * Q_TILE * (vg.qh / vg.kv) * cap
            ],
            logits_r: vec![0.0; t * mo.experts],
            route_scr: vec![0.0; t * mo.experts],
            ids: vec![0; t * mo.top_k],
            probs: vec![0.0; t * mo.top_k],
            x0: vec![0; t * mo.latent],
            xg: vec![0; t * mo.top_k * mo.latent],
            eh: vec![0; t * mo.top_k * mo.inter],
            eo: vec![0; t * mo.top_k * mo.latent],
            ptrs: vec![0; t * mo.top_k],
            rc: vec![0; t * mo.latent],
            ru: vec![0; t * d],
            sh1: vec![0; t * mo.shared_inter],
            sh2: vec![0; t * d],
            logits: vec![0; cfg.vocab_size],
            qh: qb(t, d),
            qy: qb(t, ma.inner().max(at.signal_heads * at.head_dim)),
            qx: qb(t * mo.top_k, mo.latent),
            qx0: qb(t, mo.latent),
            qe: qb(t * mo.top_k, mo.inter),
            qs: qb(t, mo.shared_inter),
            qr: qb(t, mo.latent),
        };
        Ok(Olala {
            cfg,
            w,
            k,
            q4,
            mg,
            vg,
            ms,
            vs,
            b,
            cap,
            lim,
            pos: 0,
            workers,
            hidden: None,
            hidden_mid: std::env::var_os("OLALA_HIDDEN_MID").is_some_and(|v| v == "1"),
            inject,
        })
    }

    pub fn pos(&self) -> usize {
        self.pos
    }
    pub fn capacity(&self) -> usize {
        self.lim
    }
    pub fn logits(&self) -> &[u16] {
        &self.b.logits
    }

    /// Forget the sequence: zero states and caches.
    pub fn reset(&mut self) {
        for s in self.ms.iter_mut().flatten() {
            s.st.fill(0.0);
            s.theta.fill(0.0);
            s.kcar.fill(0.0);
            s.vcar.fill(0.0);
        }
        for s in self.vs.iter_mut().flatten() {
            s.raw.fill(0);
        }
        self.pos = 0;
    }

    /// The tokens through the model in chunks of at most `chunk` (≤ MAX_BATCH); returns the greedy
    /// id after the last one (the logits of the last row in [`Self::logits`]).
    pub fn feed(&mut self, tokens: &[u32], chunk: usize) -> Result<u32> {
        let chunk = chunk.clamp(1, MAX_BATCH);
        let mut last = 0;
        for c in tokens.chunks(chunk) {
            last = self.forward(c)?;
        }
        Ok(last)
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<u32> {
        prof::set_decode(tokens.len() == 1);
        let tf = prof::start();
        let r = self.forward_inner(tokens);
        prof::stop("(forward total)", tf);
        r
    }

    fn forward_inner(&mut self, tokens: &[u32]) -> Result<u32> {
        let t = tokens.len();
        if t == 0 || t > MAX_BATCH {
            return Err(err("forward of 0 or too many tokens"));
        }
        if self.pos + t > self.lim {
            return Err(err(format!(
                "context full ({} positions reserved)",
                self.lim
            )));
        }
        let d = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        for (i, &id) in tokens.iter().enumerate() {
            if id as usize >= vocab {
                return Err(err(format!("token {id} out of the vocabulary")));
            }
            let src =
                unsafe { std::slice::from_raw_parts(self.w.embedding.add(id as usize * d), d) };
            self.b.h[i * d..(i + 1) * d].copy_from_slice(src);
        }
        let mut ph = Phase::new("embed");
        ph.add(
            &self.k.embed,
            EmbedCall {
                x: self.b.h.as_mut_ptr(),
                d,
            },
            t,
        );
        ph.run(self.workers);
        let mut hidden = self.hidden.as_ref().map(|_| Vec::new());
        for l in 0..self.cfg.layers.len() {
            if let Some(hv) = hidden.as_mut() {
                hv.extend_from_slice(&self.b.h[..t * d]);
            }
            if let Some(inj) = &self.inject {
                let len = inj.len() / ((self.cfg.layers.len() + 1) * d);
                if self.pos + t <= len {
                    let src = &inj[(l * len + self.pos) * d..][..t * d];
                    self.b.h[..t * d].copy_from_slice(src);
                }
            }
            if self.w.layers[l].m.is_some() {
                self.mamba(l, t);
            } else {
                self.attention(l, t);
            }
            if let Some(hv) = hidden.as_mut().filter(|_| self.hidden_mid) {
                hv.extend_from_slice(&self.b.h[..t * d]);
            }
            self.moe(l, t);
        }
        if let (Some(mut hv), Some(all)) = (hidden, self.hidden.as_mut()) {
            hv.extend_from_slice(&self.b.h[..t * d]);
            all.push(hv);
        }
        // Head on the last row.
        let last = unsafe { self.b.h.as_ptr().add((t - 1) * d) };
        if self.w.lm_head.q4() {
            let mut ph = Phase::new("quant:head");
            ph.add_quant(&self.q4, last, self.b.qh.as_mut_ptr(), 1, d);
            ph.run(self.workers);
        }
        let mut ph = Phase::new("lm_head");
        let head = self.w.at(self.w.lm_head, 0, d);
        mlin(
            &mut ph,
            &self.k,
            &self.q4,
            head,
            last as _,
            self.b.qh.as_ptr(),
            self.b.logits.as_mut_ptr() as *mut u8,
            vocab,
            1,
            d,
            vocab,
            false,
        );
        ph.run(self.workers);
        let mut id = 0u32;
        let ta = prof::start();
        unsafe {
            self.k.argmax.call(
                &ArgmaxCall {
                    x: self.b.logits.as_ptr(),
                    n: vocab,
                    out: &mut id,
                },
                0,
            )
        };
        prof::stop("argmax", ta);
        self.pos += t;
        Ok(id)
    }

    /// Threads for a phase of tiny tasks: the calling thread alone in decode (a dispatch costs more
    /// than the work).
    fn small(&self, t: usize) -> usize {
        static POOLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // OLALA_SMALL_POOLED=1: dispatch them anyway (measurement).
        if t == 1
            && !*POOLED
                .get_or_init(|| std::env::var_os("OLALA_SMALL_POOLED").is_some_and(|v| v == "1"))
        {
            1
        } else {
            self.workers
        }
    }

    fn geodesic(&mut self, l: usize, which: usize, t: usize, g: *const u16, g2: *const u16) {
        let (scale, bias) = self.w.layers[l].geo[which];
        let mut ph = Phase::new("geodesic");
        let k = if g2.is_null() {
            &self.k.geo1
        } else {
            &self.k.geo2
        };
        let call = GeoCall {
            x: self.b.h.as_mut_ptr(),
            g,
            g2,
            d: self.cfg.hidden_size,
            scale,
            bias,
            layer1: (l + 1) as f32,
            clamp: std::f32::consts::FRAC_PI_4,
        };
        ph.add(k, call, t);
        ph.run(self.workers);
    }

    fn mamba(&mut self, l: usize, t: usize) {
        let (d, ma, mg) = (self.cfg.hidden_size, self.cfg.mamba, self.mg);
        let lw = &self.w.layers[l];
        let mw = lw.m.as_ref().unwrap();
        // Output widths to whole quads (the padded rows of a small model land in the unused
        // columns).
        let (nu, nd) = (
            ma.in_proj_rows().next_multiple_of(4),
            ma.dyn_rows().next_multiple_of(4),
        );
        let h = self.b.h.as_ptr() as *const u8;
        if mw.in_proj.q4() || mw.in_dyn.q4() {
            let mut ph = Phase::new("quant:h(m)");
            ph.add_quant(&self.q4, self.b.h.as_ptr(), self.b.qh.as_mut_ptr(), t, d);
            ph.run(self.workers);
        }
        let qh = self.b.qh.as_ptr();
        let mut ph = Phase::new("m_in_proj");
        mlin(
            &mut ph,
            &self.k,
            &self.q4,
            self.w.at(mw.in_proj, 0, d),
            h,
            qh,
            self.b.u.as_mut_ptr() as _,
            nu,
            t,
            d,
            nu,
            false,
        );
        mlin(
            &mut ph,
            &self.k,
            &self.q4,
            self.w.at(mw.in_dyn, 0, d),
            h,
            qh,
            self.b.dynr.as_mut_ptr() as _,
            nd,
            t,
            d,
            nd,
            false,
        );
        ph.run(self.workers);
        let rn = 2 * ma.rank * ma.d_state;
        let mut ph = Phase::new("m_rms");
        let rms = RmsCall {
            x: self.b.dynr.as_ptr(),
            w0: mw.b_norm,
            w1: mw.c_norm,
            out: self.b.dynn.as_mut_ptr(),
            per_token: 2 * ma.rank,
            half: ma.rank,
            x_stride: nd,
            out_stride: rn,
            eps: self.cfg.eps,
        };
        ph.add(&self.k.rms_n, rms, t * 2 * ma.rank);
        ph.run(self.small(t));
        // Per head: the blocks of M_BLOCK tokens in order.
        let st = self.ms[l].as_mut().unwrap();
        let args = SyncPtr(MHeadArgs {
            u: self.b.u.as_ptr(),
            ldu: nu,
            dynn: self.b.dynn.as_ptr(),
            ldd: rn,
            ang: unsafe { self.b.dynr.as_ptr().add(rn) },
            lda: nd,
            dt_bias: mw.dt_bias.as_ptr(),
            b_bias: mw.b_bias.as_ptr(),
            c_bias: mw.c_bias.as_ptr(),
            mimo_x: mw.mimo_x.as_ptr(),
            d: mw.d.as_ptr(),
            mimo_z: mw.mimo_z.as_ptr(),
            mimo_o: mw.mimo_o.as_ptr(),
            theta: st.theta.as_mut_ptr(),
            kcar: st.kcar.as_mut_ptr(),
            vcar: st.vcar.as_mut_ptr(),
            st: st.st.as_mut_ptr(),
            ws: self.b.ws.as_mut_ptr(),
            y: self.b.y.as_mut_ptr(),
            ldy: ma.inner(),
        });
        let k = &self.k;
        let inner = ma.inner();
        let head = |j: usize, _: usize| {
            let a = &args;
            unsafe { mamba_head(k, mg, &a.0, j, t) };
        };
        if mh_static() {
            par_for_static("mamba_heads", self.workers, mg.h, head);
        } else {
            par_for("mamba_heads", self.workers, mg.h, head);
        }
        self.mixer_proj(l, t, inner);
        let mix = self.b.mix.as_ptr();
        self.geodesic(l, 0, t, mix, std::ptr::null());
    }

    /// `mix = y · mixer_projᵀ` (`k` = the mixer's output width).
    fn mixer_proj(&mut self, l: usize, t: usize, k: usize) {
        let d = self.cfg.hidden_size;
        let m = self.w.layers[l].mixer_proj;
        if m.q4() {
            let mut ph = Phase::new("quant:y");
            ph.add_quant(&self.q4, self.b.y.as_ptr(), self.b.qy.as_mut_ptr(), t, k);
            ph.run(self.workers);
        }
        let mut ph = Phase::new("mixer_proj");
        mlin(
            &mut ph,
            &self.k,
            &self.q4,
            self.w.at(m, 0, k),
            self.b.y.as_ptr() as _,
            self.b.qy.as_ptr(),
            self.b.mix.as_mut_ptr() as _,
            d,
            t,
            k,
            d,
            false,
        );
        ph.run(self.workers);
    }

    fn attention(&mut self, l: usize, t: usize) {
        let (d, at, vg) = (self.cfg.hidden_size, self.cfg.attn, self.vg);
        let lw = &self.w.layers[l];
        let vw = lw.v.as_ref().unwrap();
        let pw = proj_width(&self.cfg);
        let offs = proj_offsets(&self.cfg);
        let parts: [(Mat, usize); PROJ_PARTS] = [
            (vw.c_q, at.q_heads * at.head_dim),
            (Mat::Bf(vw.a_k), at.kv_heads * at.rank),
            (Mat::Bf(vw.a_v), at.kv_heads * at.rank),
            (vw.b_k, at.rank * at.head_dim),
            (vw.b_v, at.rank * at.head_dim),
            (Mat::Bf(vw.shift_k), at.kv_heads),
            (Mat::Bf(vw.shift_v), at.kv_heads),
            (Mat::Bf(vw.lambda), at.kv_heads),
            (vw.gate, at.signal_heads * at.head_dim),
        ];
        let h = self.b.h.as_ptr() as *const u8;
        if parts.iter().any(|p| p.0.q4()) {
            let mut ph = Phase::new("quant:h(a)");
            ph.add_quant(&self.q4, self.b.h.as_ptr(), self.b.qh.as_mut_ptr(), t, d);
            ph.run(self.workers);
        }
        let mut ph = Phase::new("a_proj");
        for (i, (wm, rows)) in parts.iter().enumerate() {
            let out = unsafe { self.b.proj.as_mut_ptr().add(offs[i]) } as *mut u8;
            mlin(
                &mut ph,
                &self.k,
                &self.q4,
                self.w.at(*wm, 0, d),
                h,
                self.b.qh.as_ptr(),
                out,
                pw,
                t,
                d,
                rows.next_multiple_of(4),
                false,
            );
        }
        ph.run(self.workers);
        let st = self.vs[l].as_mut().unwrap();
        let rawrow = 2 * vg.kv * vg.hd;
        self.b.raw[..rawrow].copy_from_slice(&st.raw);
        let mut ph = Phase::new("v_raw");
        let raw_call = VRawCall {
            proj: self.b.proj.as_ptr(),
            ldp: pw,
            off_ak: offs[1],
            off_av: offs[2],
            off_bk: offs[3],
            off_bv: offs[4],
            raw: self.b.raw.as_mut_ptr(),
        };
        ph.add(&self.k.v_raw, raw_call, t);
        ph.run(self.workers);
        st.raw
            .copy_from_slice(&self.b.raw[t * rawrow..(t + 1) * rawrow]);
        let grp = vg.qh / vg.kv;
        let qrows = MAX_BATCH * grp;
        let shift = VShiftCall {
            proj: self.b.proj.as_ptr(),
            ldp: pw,
            off_q: offs[0],
            off_sk: offs[5],
            off_sv: offs[6],
            raw: self.b.raw.as_ptr(),
            qn_w: vw.q_norm,
            kn_w: vw.k_norm,
            scaler: vw.scaler.as_ptr(),
            kt: st.kt.as_mut_ptr(),
            // OLALA_KV8 values: the rows into `vscr` (row `g·MAX_BATCH + i` = `v + (g·cap + pos0 +
            // i)·HD` with this base and `cap`; `cap` serves only the values here,
            // `kt_store` being on with OLALA_KV8).
            v: if kv8().1 {
                self.b.vscr.as_mut_ptr().wrapping_sub(self.pos * vg.hd)
            } else {
                st.v.as_mut_ptr()
            },
            cap: if kv8().1 { MAX_BATCH } else { self.cap },
            pos0: self.pos,
            qbuf: self.b.qbuf.as_mut_ptr(),
            qrows,
            window: at.window,
            kscr: self.b.kscr.as_mut_ptr(),
            eps: self.cfg.eps,
            tables: tables(),
        };
        // Tokens in runs of `VSHIFT_RUN` positions aligned on the absolute position: two threads
        // never write the same cache line of the transposed key cache (a column per
        // position, 32 positions per line).
        let run = vshift_run();
        let c0 = self.pos / run;
        let runs = (self.pos + t - 1) / run - c0 + 1;
        let (shift, pos0, k) = (SyncPtr(shift), self.pos, &self.k);
        par_for("v_shift", self.workers, runs, |c, _| {
            let lo = ((c0 + c) * run).saturating_sub(pos0);
            let hi = ((c0 + c + 1) * run - pos0).min(t);
            let sh = &shift;
            for i in lo..hi {
                unsafe { k.v_shift.call(&sh.0, i) };
            }
        });
        let small = self.small(t);
        let st = self.vs[l].as_mut().unwrap();
        if let Some(k8) = &self.k.kv8 {
            let (kq, vq) = kv8();
            let at = |v: &mut Vec<f32>| {
                if v.is_empty() {
                    std::ptr::null_mut()
                } else {
                    v.as_mut_ptr()
                }
            };
            let call = Kv8Call {
                ksrc: self.b.kscr.as_ptr(),
                kdst: self.b.k8scr.as_mut_ptr(),
                ks: at(&mut st.ks),
                v: self.b.vscr.as_ptr(),
                v8: if vq {
                    st.v8.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                vs: at(&mut st.vsc),
                cap: self.cap,
                pos0: self.pos,
                vld: MAX_BATCH,
            };
            let mut ph = Phase::new("kv8_quant");
            ph.add(&k8[0], call, t * vg.kv);
            ph.run(small);
            if kq {
                let mut ph = Phase::new("kt8_store");
                ph.add(
                    &k8[1],
                    KtStoreCall {
                        src: self.b.k8scr.as_ptr() as _,
                        kt: st.kt8.as_mut_ptr() as _,
                        cap: self.cap,
                        pos0: self.pos,
                        t,
                    },
                    vg.kv * vg.hd / 16,
                );
                ph.run(small);
            }
        }
        if let (Some(ks), false) = (&self.k.kt_store, kv8().0) {
            let mut ph = Phase::new("kt_store");
            ph.add(
                ks,
                KtStoreCall {
                    src: self.b.kscr.as_ptr(),
                    kt: st.kt.as_mut_ptr(),
                    cap: self.cap,
                    pos0: self.pos,
                    t,
                },
                vg.kv * vg.hd / 16,
            );
            ph.run(small);
        }
        // Attention tiles: (group, query tile).
        let tiles = t.div_ceil(Q_TILE);
        let (cap, pos0) = (self.cap, self.pos);
        if tiles == 1 && (pos0 + t).next_multiple_of(16) >= att_split() {
            self.attention_split(l, t, qrows);
        } else {
            let ctx = SyncPtr((
                self.b.qbuf.as_ptr(),
                self.b.obuf.as_mut_ptr(),
                self.b.scores.as_mut_ptr(),
                st.kt.as_ptr(),
                st.v.as_ptr(),
            ));
            let c8 = SyncPtr((
                st.kt8.as_ptr(),
                st.ks.as_ptr(),
                st.v8.as_ptr(),
                st.vsc.as_ptr(),
            ));
            let (kq, vq) = kv8();
            let k = &self.k;
            let ws_len = Q_TILE * grp * cap;
            let kb = att_kb();
            par_for("attn_tiles", self.workers, vg.kv * tiles, |task, worker| {
                let (qbuf, obuf, scores, kt, vc) = ctx.get();
                let (kt8, ks, v8, vsc) = c8.get();
                let (g, tile) = (task / tiles, task % tiles);
                let t0 = tile * Q_TILE;
                let tq = (t - t0).min(Q_TILE);
                let nk = (pos0 + t0 + tq).next_multiple_of(16);
                unsafe {
                    let sc = scores.add(worker * ws_len);
                    let q = qbuf.add((g * qrows + t0 * grp) * vg.hd);
                    // Keys by blocks of `kb` (`OLALA_ATT_KB`): K and V of a block stay in the cache
                    // for every row of the tile. Q·Kᵀ cut by columns, P·V by
                    // `k` with the accumulators carried (`nn_attn_acc`): same bits.
                    let kb = if kb == 0 { nk } else { kb };
                    let mut k0 = 0;
                    while k0 < nk {
                        let n = kb.min(nk - k0);
                        let s = NnCall {
                            a: q,
                            b: kt.add(g * vg.hd * cap + k0) as _,
                            c: sc.add(k0),
                            m: tq * grp,
                            k: vg.hd,
                            n,
                            ars: vg.hd,
                            aks: 1,
                            ldb: cap,
                            ldc: nk,
                            rs: std::ptr::null(),
                            sk: std::ptr::null(),
                            beta: 0.0,
                        };
                        if kq {
                            let s = NnCall {
                                b: kt8.add(g * vg.hd * cap + k0),
                                rs: ks.add(g * cap + k0),
                                ..s
                            };
                            k.kv8.as_ref().unwrap()[2].call(&s, 0);
                        } else if tiles == 1 {
                            k.nn_attn_dec.call(&s, 0)
                        } else {
                            k.nn_attn.call(&s, 0)
                        };
                        k0 += n;
                    }
                    let sm = SoftmaxCall {
                        g: sc,
                        rows: tq * grp,
                        cols: nk,
                        ldg: nk,
                        pos_first: pos0 + t0,
                        scale: at.scale(),
                        cap: at.softcap,
                        tables: tables(),
                    };
                    k.softmax.call(&sm, 0);
                    let mut k0 = 0;
                    while k0 < nk {
                        let n = kb.min(nk - k0);
                        let o = NnCall {
                            a: sc.add(k0),
                            b: vc.add((g * cap + k0) * vg.hd) as _,
                            c: obuf.add((g * qrows + t0 * grp) * vg.hd),
                            m: tq * grp,
                            k: n,
                            n: vg.hd,
                            ars: nk,
                            aks: 1,
                            ldb: vg.hd,
                            ldc: vg.hd,
                            rs: std::ptr::null(),
                            sk: std::ptr::null(),
                            beta: 0.0,
                        };
                        if vq {
                            let o = NnCall {
                                b: v8.add((g * cap + k0) * vg.hd),
                                sk: vsc.add(g * cap + k0),
                                ..o
                            };
                            k.kv8.as_ref().unwrap()[if k0 == 0 { 3 } else { 4 }].call(&o, 0);
                        } else if k0 == 0 {
                            k.nn_attn.call(&o, 0)
                        } else {
                            k.nn_attn_acc.call(&o, 0)
                        };
                        k0 += n;
                    }
                }
            });
        }
        let ny = at.signal_heads * at.head_dim;
        let mut ph = Phase::new("v_out");
        let out = VOutCall {
            o: self.b.obuf.as_ptr(),
            orows: qrows,
            proj: self.b.proj.as_ptr(),
            ldp: pw,
            off_lam: offs[7],
            off_gate: offs[8],
            y: self.b.y.as_mut_ptr(),
            ldy: ny,
            gate_bias: at.gate_bias,
            tables: tables(),
        };
        ph.add(&self.k.v_out, out, t);
        ph.run(self.workers);
        self.mixer_proj(l, t, ny);
        let mix = self.b.mix.as_ptr();
        self.geodesic(l, 0, t, mix, std::ptr::null());
    }

    /// The attention of one query tile (decode, `t ≤ Q_TILE`) over many keys, split over the
    /// threads in three phases instead of one task per group: Q·Kᵀ by (group, block of
    /// [`ATT_KB`] keys), the softmax by (group, row), P·V by (group, 32 output columns). Each
    /// score, each softmax row and each output value is the same call of the same kernel on the
    /// same operands in the same order as in the tile path (only the cut of the
    /// columns differs), so the bits are those of the tile path.
    fn attention_split(&mut self, l: usize, t: usize, qrows: usize) {
        let (at, vg) = (self.cfg.attn, self.vg);
        let grp = vg.qh / vg.kv;
        let (cap, pos0) = (self.cap, self.pos);
        let st = self.vs[l].as_ref().unwrap();
        let m = t * grp;
        let nk = (pos0 + t).next_multiple_of(16);
        let nb = nk.div_ceil(ATT_KB);
        let ctx = SyncPtr((
            self.b.qbuf.as_ptr(),
            self.b.obuf.as_mut_ptr(),
            self.b.scores.as_mut_ptr(),
            st.kt.as_ptr(),
            st.v.as_ptr(),
        ));
        let c8 = SyncPtr((
            st.kt8.as_ptr(),
            st.ks.as_ptr(),
            st.v8.as_ptr(),
            st.vsc.as_ptr(),
        ));
        let (kq, vq) = kv8();
        let k = &self.k;
        par_for("attn_qk", self.workers, vg.kv * nb, |task, _| {
            let (qbuf, _, scores, kt, _) = ctx.get();
            let (g, b) = (task / nb, task % nb);
            let k0 = b * ATT_KB;
            unsafe {
                let s = NnCall {
                    a: qbuf.add(g * qrows * vg.hd),
                    b: kt.add(g * vg.hd * cap + k0) as _,
                    c: scores.add(g * m * nk + k0),
                    m,
                    k: vg.hd,
                    n: ATT_KB.min(nk - k0),
                    ars: vg.hd,
                    aks: 1,
                    ldb: cap,
                    ldc: nk,
                    rs: std::ptr::null(),
                    sk: std::ptr::null(),
                    beta: 0.0,
                };
                if kq {
                    let (kt8, ks, _, _) = c8.get();
                    let s = NnCall {
                        b: kt8.add(g * vg.hd * cap + k0),
                        rs: ks.add(g * cap + k0),
                        ..s
                    };
                    k.kv8.as_ref().unwrap()[2].call(&s, 0);
                } else {
                    k.nn_attn_dec.call(&s, 0);
                }
            }
        });
        par_for("attn_sm", self.workers, vg.kv * m, |task, _| {
            let (_, _, scores, _, _) = ctx.get();
            let (g, r) = (task / m, task % m);
            let sm = SoftmaxCall {
                g: unsafe { scores.add((g * m + r) * nk) },
                rows: 1,
                cols: nk,
                ldg: nk,
                pos_first: pos0 + r / grp,
                scale: at.scale(),
                cap: at.softcap,
                tables: tables(),
            };
            unsafe { k.softmax.call(&sm, 0) };
        });
        let nc = vg.hd / 32;
        par_for("attn_pv", self.workers, vg.kv * nc, |task, _| {
            let (_, obuf, scores, _, vc) = ctx.get();
            let (g, c) = (task / nc, task % nc);
            unsafe {
                let o = NnCall {
                    a: scores.add(g * m * nk),
                    b: vc.add(g * cap * vg.hd + 32 * c) as _,
                    c: obuf.add(g * qrows * vg.hd + 32 * c),
                    m,
                    k: nk,
                    n: 32,
                    ars: nk,
                    aks: 1,
                    ldb: vg.hd,
                    ldc: vg.hd,
                    rs: std::ptr::null(),
                    sk: std::ptr::null(),
                    beta: 0.0,
                };
                if vq {
                    let (_, _, v8, vsc) = c8.get();
                    let o = NnCall {
                        b: v8.add(g * cap * vg.hd + 32 * c),
                        sk: vsc.add(g * cap),
                        ..o
                    };
                    k.kv8.as_ref().unwrap()[3].call(&o, 0);
                } else {
                    k.nn_attn.call(&o, 0);
                }
            }
        });
    }

    fn moe(&mut self, l: usize, t: usize) {
        let (d, mo) = (self.cfg.hidden_size, self.cfg.moe);
        let lw = &self.w.layers[l];
        let (e, kk, lat, inter, shi) = (mo.experts, mo.top_k, mo.latent, mo.inter, mo.shared_inter);
        let h = self.b.h.as_ptr() as *const u8;
        let (w, q4, ks) = (&self.w, &self.q4, &self.k);
        let small = self.small(t);
        let b = &mut self.b;
        if lw.down.q4() || lw.fc1.q4() {
            let mut ph = Phase::new("quant:h(moe)");
            ph.add_quant(q4, b.h.as_ptr(), b.qh.as_mut_ptr(), t, d);
            ph.run(self.workers);
        }
        let split = prof_split();
        let mut ph = Phase::new(if split {
            "moe:router"
        } else {
            "moe_in(router,down,fc1)"
        });
        if lw.router_bf.is_empty() {
            lin(
                &mut ph,
                &self.k.lin_router,
                h,
                d,
                lw.router.as_ptr() as _,
                b.logits_r.as_mut_ptr() as _,
                e,
                t,
                d,
                e,
            );
        } else {
            lin(
                &mut ph,
                &self.k.lin_router_bf,
                h,
                d,
                lw.router_bf.as_ptr() as _,
                b.logits_r.as_mut_ptr() as _,
                e,
                t,
                d,
                e,
            );
        }
        if split {
            ph.run(self.workers);
            ph = Phase::new("moe:down");
        }
        mlin(
            &mut ph,
            ks,
            q4,
            w.at(lw.down, 0, d),
            h,
            b.qh.as_ptr(),
            b.x0.as_mut_ptr() as _,
            lat,
            t,
            d,
            lat,
            false,
        );
        if split {
            ph.run(self.workers);
            ph = Phase::new("moe:fc1");
        }
        mlin(
            &mut ph,
            ks,
            q4,
            w.at(lw.fc1, 0, d),
            h,
            b.qh.as_ptr(),
            b.sh1.as_mut_ptr() as _,
            shi,
            t,
            d,
            shi,
            true,
        );
        ph.run(self.workers);
        let mut ph = Phase::new("route");
        let rc = RouteCall {
            logits: b.logits_r.as_ptr(),
            ldl: e,
            bias: lw.expert_bias.as_ptr(),
            scratch: b.route_scr.as_mut_ptr(),
            ids: b.ids.as_mut_ptr(),
            probs: b.probs.as_mut_ptr(),
            scaling: mo.scaling,
            tables: tables(),
        };
        ph.add(&self.k.route, rc, t);
        ph.run(self.workers);
        // The expert input quantized before the gather: `t` rows instead of `t·top_k` (same rows,
        // same codes).
        let rows = t * kk;
        let (alat, ainter) = (
            crate::jit::int8::a_row_bytes(lat),
            crate::jit::int8::a_row_bytes(inter),
        );
        // OLALA_QX0=0: quantize the gathered rows instead (measurement).
        static QX0: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let gather_q = lw.w_in.q4()
            && *QX0.get_or_init(|| !std::env::var_os("OLALA_QX0").is_some_and(|v| v == "0"));
        if gather_q || lw.fc2.q4() {
            let mut ph = Phase::new("quant:x0,sh1");
            if gather_q {
                ph.add_quant(q4, b.x0.as_ptr(), b.qx0.as_mut_ptr(), t, lat);
            }
            if lw.fc2.q4() {
                ph.add_quant(q4, b.sh1.as_ptr(), b.qs.as_mut_ptr(), t, shi);
            }
            ph.run(small);
        }
        // Group the rows by expert (bookkeeping only): expert-contiguous slots of xg / eh / eo.
        let tg = prof::start();
        let mut count = vec![0usize; e];
        for &id in &b.ids[..t * kk] {
            count[id as usize] += 1;
        }
        let mut start = vec![0usize; e + 1];
        for i in 0..e {
            start[i + 1] = start[i] + count[i];
        }
        let mut fill = start.clone();
        for row in 0..t {
            for s in 0..kk {
                let id = b.ids[row * kk + s] as usize;
                let slot = fill[id];
                fill[id] += 1;
                if gather_q {
                    b.qx[slot * alat..(slot + 1) * alat]
                        .copy_from_slice(&b.qx0[row * alat..(row + 1) * alat]);
                } else {
                    b.xg[slot * lat..(slot + 1) * lat]
                        .copy_from_slice(&b.x0[row * lat..(row + 1) * lat]);
                }
                b.ptrs[row * kk + s] = unsafe { b.eo.as_ptr().add(slot * lat) } as usize;
            }
        }
        prof::stop("moe_group(rust)", tg);
        if lw.w_in.q4() && !gather_q {
            let mut ph = Phase::new("quant:xg");
            ph.add_quant(q4, b.xg.as_ptr(), b.qx.as_mut_ptr(), rows, lat);
            ph.run(small);
        }
        let mut ph = Phase::new(if split {
            "moe:experts_in"
        } else {
            "experts_in+fc2"
        });
        for x in 0..e {
            if count[x] == 0 {
                continue;
            }
            let a = unsafe { b.xg.as_ptr().add(start[x] * lat) } as *const u8;
            let qa = b.qx.as_ptr().wrapping_add(start[x] * alat);
            let o = unsafe { b.eh.as_mut_ptr().add(start[x] * inter) } as *mut u8;
            mlin(
                &mut ph,
                ks,
                q4,
                w.at(lw.w_in, x * inter, lat),
                a,
                qa,
                o,
                inter,
                count[x],
                lat,
                inter,
                true,
            );
        }
        if split {
            if t > 1 {
                eprintln!(
                    "[experts] t {t} touched {} of {e}",
                    count.iter().filter(|&&c| c > 0).count()
                );
            }
            ph.run(self.workers);
            ph = Phase::new("moe:fc2");
        }
        mlin(
            &mut ph,
            ks,
            q4,
            w.at(lw.fc2, 0, shi),
            b.sh1.as_ptr() as _,
            b.qs.as_ptr(),
            b.sh2.as_mut_ptr() as _,
            d,
            t,
            shi,
            d,
            false,
        );
        ph.run(self.workers);
        if lw.w_out.q4() {
            let mut ph = Phase::new("quant:eh");
            ph.add_quant(q4, b.eh.as_ptr(), b.qe.as_mut_ptr(), rows, inter);
            ph.run(small);
        }
        let mut ph = Phase::new("experts_out");
        for x in 0..e {
            if count[x] == 0 {
                continue;
            }
            let a = unsafe { b.eh.as_ptr().add(start[x] * inter) } as *const u8;
            let qa = b.qe.as_ptr().wrapping_add(start[x] * ainter);
            let o = unsafe { b.eo.as_mut_ptr().add(start[x] * lat) } as *mut u8;
            mlin(
                &mut ph,
                ks,
                q4,
                w.at(lw.w_out, x * lat, inter),
                a,
                qa,
                o,
                lat,
                count[x],
                inter,
                lat,
                false,
            );
        }
        ph.run(self.workers);
        let mut ph = Phase::new("combine");
        ph.add(
            &self.k.combine,
            CombineCall {
                ptrs: b.ptrs.as_ptr() as _,
                probs: b.probs.as_ptr(),
                out: b.rc.as_mut_ptr(),
                lat,
            },
            t,
        );
        ph.run(self.workers);
        if lw.up.q4() {
            let mut ph = Phase::new("quant:rc");
            ph.add_quant(q4, b.rc.as_ptr(), b.qr.as_mut_ptr(), t, lat);
            ph.run(small);
        }
        let mut ph = Phase::new("up_proj");
        mlin(
            &mut ph,
            ks,
            q4,
            w.at(lw.up, 0, lat),
            b.rc.as_ptr() as _,
            b.qr.as_ptr(),
            b.ru.as_mut_ptr() as _,
            d,
            t,
            lat,
            d,
            false,
        );
        ph.run(self.workers);
        let (sh2, ru) = (self.b.sh2.as_ptr(), self.b.ru.as_ptr());
        self.geodesic(l, 1, t, sh2, ru);
    }
}

/// The pointers of one Mamba-3 layer's head loop (rows of the block's tokens, the layer's weights
/// and state).
pub(crate) struct MHeadArgs {
    pub u: *const u16,
    pub ldu: usize,
    pub dynn: *const u16,
    pub ldd: usize,
    pub ang: *const u16,
    pub lda: usize,
    pub dt_bias: *const f32,
    pub b_bias: *const f32,
    pub c_bias: *const f32,
    pub mimo_x: *const f32,
    pub d: *const f32,
    pub mimo_z: *const f32,
    pub mimo_o: *const f32,
    pub theta: *mut f32,
    pub kcar: *mut f32,
    pub vcar: *mut f32,
    pub st: *mut f32,
    pub ws: *mut f32,
    pub y: *mut u16,
    pub ldy: usize,
}

/// Rows per call of the causal G = Q·Kt and O = P·V of a Mamba head (`OLALA_CAUSAL`, default 16; 0
/// = one call over every row and column, the old way). Rounded up to a multiple of 4 and of the
/// rank (whole tokens).
fn causal_rows(r: usize) -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let c = *C.get_or_init(|| {
        std::env::var("OLALA_CAUSAL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    });
    if c == 0 {
        return 0;
    }
    let l = if r % 4 == 0 {
        r
    } else if r % 2 == 0 {
        2 * r
    } else {
        4 * r
    };
    c.next_multiple_of(l)
}

/// Head `j` of a Mamba-3 layer over `t` tokens: blocks of `M_BLOCK` in order (prep, G = Q·Kt,
/// weights, O = P·V, O += exp(L)·Q·Sᵀ, state update, output), every step an emitted kernel.
pub(crate) unsafe fn mamba_head(k: &Kernels, mg: MGeom, a: &MHeadArgs, j: usize, t: usize) {
    let lay = mg.layout();
    let ws_stride = lay.len * 4;
    let wsj = unsafe { a.ws.add(j * lay.len) };
    let stj = unsafe { a.st.add(j * mg.n * mg.p) };
    let null = std::ptr::null();
    let mut t0 = 0;
    while t0 < t {
        let tb = (t - t0).min(mg.tmax);
        let e = e_of(tb, mg.r);
        let tr = tb * mg.r;
        unsafe {
            let prep = MPrepCall {
                u: a.u.add(t0 * a.ldu),
                ldu: a.ldu,
                dyn_: a.dynn.add(t0 * a.ldd),
                ldd: a.ldd,
                ang: a.ang.add(t0 * a.lda),
                lda: a.lda,
                dt_bias: a.dt_bias,
                b_bias: a.b_bias,
                c_bias: a.c_bias,
                mimo_x: a.mimo_x,
                theta: a.theta,
                kcar: a.kcar,
                vcar: a.vcar,
                ws: a.ws,
                ws_stride,
                t: tb,
                tables: tables(),
            };
            prof::htime("mh:m_prep", || k.m_prep.call(&prep, j));
            let f = |o: usize| wsj.add(o);
            // G = Q·Kt
            // Causal skip (`OLALA_CAUSAL`, rows per call; 0 = the whole product at once): the rows
            // of token t only need the column blocks 0..=t+1 of G (later ones are
            // zeroed by m_weights) and the same terms of P·V (the skipped ones are
            // +0·v): rows in blocks of `cr`, columns / k bounded by the block's last token.
            let cr = causal_rows(mg.r);
            let blocks = |f: &mut dyn FnMut(usize, usize, usize)| {
                let step = if cr == 0 { tr } else { cr };
                let mut i0 = 0;
                while i0 < tr {
                    let m = step.min(tr - i0);
                    let nb = if cr == 0 {
                        e
                    } else {
                        (((i0 + m) / mg.r + 1) * mg.r).next_multiple_of(16).min(e)
                    };
                    f(i0, m, nb);
                    i0 += m;
                }
            };
            prof::htime("mh:nn G=QKt", || {
                blocks(&mut |i0, m, nb| {
                    let g = NnCall {
                        a: f(lay.q).add(i0 * mg.n),
                        b: f(lay.kt) as _,
                        c: f(lay.g).add(i0 * mg.emax),
                        m,
                        k: mg.n,
                        n: nb,
                        ars: mg.n,
                        aks: 1,
                        ldb: mg.emax,
                        ldc: mg.emax,
                        rs: null,
                        sk: null,
                        beta: 0.0,
                    };
                    k.nn_plain.call(&g, 0)
                })
            });
            prof::htime("mh:m_weights", || {
                k.m_weights.call(
                    &MWeightsCall {
                        ws: a.ws,
                        ws_stride,
                        t: tb,
                        tables: tables(),
                    },
                    j,
                )
            });
            // O = P·V
            prof::htime("mh:nn O=PV", || {
                blocks(&mut |i0, m, nb| {
                    let o = NnCall {
                        a: f(lay.g).add(i0 * mg.emax),
                        b: f(lay.v) as _,
                        c: f(lay.o).add(i0 * mg.p),
                        m,
                        k: nb,
                        n: mg.p,
                        ars: mg.emax,
                        aks: 1,
                        ldb: mg.p,
                        ldc: mg.p,
                        rs: null,
                        sk: null,
                        beta: 0.0,
                    };
                    k.nn_plain.call(&o, 0)
                })
            });
            // O += exp(L_t)·Q·Sᵀ
            let os = NnCall {
                a: f(lay.q),
                b: stj as _,
                c: f(lay.o),
                m: tr,
                k: mg.n,
                n: mg.p,
                ars: mg.n,
                aks: 1,
                ldb: mg.p,
                ldc: mg.p,
                rs: f(lay.rs),
                sk: null,
                beta: 1.0,
            };
            prof::htime("mh:nn O+=QS", || k.nn_state_out.call(&os, 0));
            // Sᵀ = exp(L_{T−1})·Sᵀ + Kt·diag(c)·V
            let sdecay = *f(lay.sdecay);
            let su = NnCall {
                a: f(lay.kt),
                b: f(lay.v) as _,
                c: stj,
                m: mg.n,
                k: e,
                n: mg.p,
                ars: mg.emax,
                aks: 1,
                ldb: mg.p,
                ldc: mg.p,
                rs: null,
                sk: f(lay.cvec),
                beta: sdecay,
            };
            prof::htime("mh:nn S upd", || k.nn_state_upd.call(&su, 0));
            let out = MOutCall {
                ws: a.ws,
                ws_stride,
                t: tb,
                u: a.u.add(t0 * a.ldu),
                ldu: a.ldu,
                d: a.d,
                mimo_z: a.mimo_z,
                mimo_o: a.mimo_o,
                y: a.y.add(t0 * a.ldy),
                ldy: a.ldy,
                tables: tables(),
            };
            prof::htime("mh:m_out", || k.m_out.call(&out, j));
        }
        t0 += tb;
    }
}

/// The attention projections side by side in one row: q, A_k, A_v, B_k, B_v, shift_k, shift_v, λ,
/// gate, each to a whole quad of columns.
/// The (`k`, output row width) of every linear layer that may be 4-bit.
fn q4_uses(cfg: &OlalaConfig) -> Vec<(usize, usize)> {
    let (d, ma, mo) = (cfg.hidden_size, cfg.mamba, cfg.moe);
    let ny = cfg.attn.signal_heads * cfg.attn.head_dim;
    let all = [
        (d, ma.in_proj_rows().next_multiple_of(4)),
        (d, ma.dyn_rows().next_multiple_of(4)),
        (d, proj_width(cfg)),
        (ma.inner(), d),
        (ny, d),
        (d, mo.latent),
        (d, mo.shared_inter),
        (mo.latent, mo.inter),
        (mo.inter, mo.latent),
        (mo.shared_inter, d),
        (mo.latent, d),
        (d, cfg.vocab_size),
    ];
    all.into_iter()
        .filter(|&(k, _)| k % crate::jit::int8::GROUP == 0)
        .collect()
}

fn proj_widths(cfg: &OlalaConfig) -> [usize; PROJ_PARTS] {
    let at = cfg.attn;
    let w = [
        at.q_heads * at.head_dim,
        at.kv_heads * at.rank,
        at.kv_heads * at.rank,
        at.rank * at.head_dim,
        at.rank * at.head_dim,
        at.kv_heads,
        at.kv_heads,
        at.kv_heads,
        at.signal_heads * at.head_dim,
    ];
    w.map(|x| x.next_multiple_of(4))
}
fn proj_offsets(cfg: &OlalaConfig) -> [usize; PROJ_PARTS] {
    let w = proj_widths(cfg);
    let mut o = [0; PROJ_PARTS];
    for i in 1..PROJ_PARTS {
        o[i] = o[i - 1] + w[i - 1];
    }
    o
}
fn proj_width(cfg: &OlalaConfig) -> usize {
    proj_widths(cfg).iter().sum()
}

// ---------------------------------------------------------------------------------------------------------------
// The command-line run (herbert-bf16-chat on an Olala directory).

/// Options of an Olala run.
pub struct RunOptions {
    /// Prompt ids (a JSON array file); without it, the asks are rendered with the template below.
    pub ids_file: Option<std::path::PathBuf>,
    pub asks: Vec<String>,
    pub max_tokens: usize,
    pub threads: usize,
    /// Prefill chunk (1 = token by token, the decode path).
    pub chunk: usize,
    /// Context positions reserved for the K/V cache (`--olala-ctx`); 0 = the model's window
    /// (`slw_wsize`, 32768). A prompt plus its generated tokens that do not fit are refused
    /// before anything runs.
    pub ctx: usize,
    /// Write the bf16 logits of every written step (`[steps][vocab]`) there.
    pub dump_logits: Option<std::path::PathBuf>,
    /// Write the per-block inputs of the prompt (`[blocks + 1][L][d]` bf16) there.
    pub dump_hidden: Option<std::path::PathBuf>,
    /// Teacher forcing: feed these ids after the prompt (a JSON array, or an object with `ids`)
    /// instead of the greedy ones, so that every step's logits are comparable with a reference
    /// conditioned on them; the greedy ids are still printed.
    pub force_ids: Option<std::path::PathBuf>,
    /// The 4-bit matrices (`--q4`, `--olala-q4-keep16`).
    pub q4: Q4Mode,
}

fn render(tok: &tokenizers::Tokenizer, ask: &str) -> Result<Vec<u32>> {
    // chat_template.jinja with reasoning_effort "none", one user turn, generation prompt.
    let text = format!("<|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n<|channel_start|>final<|content|>");
    Ok(tok.encode(text, false).map_err(err)?.get_ids().to_vec())
}

fn write_u16(path: &Path, v: &[u16]) -> Result<()> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, bytes).map_err(err)
}

pub fn run(dir: &Path, o: &RunOptions) -> Result<()> {
    let t0 = std::time::Instant::now();
    // x86: `--threads N` sizes the pool as on the engine path (`Engine::load`); without it the team
    // is capped at the physical cores whatever N (Ryzen 9 9900X: 24 → 12).
    #[cfg(target_arch = "x86_64")]
    if o.threads > 0 {
        crate::pool::thread_pool::configure_global_pool(o.threads).map_err(err)?;
    }
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(err)?;
    let mut prompts = Vec::new();
    if let Some(f) = &o.ids_file {
        let ids: Vec<u32> =
            serde_json::from_str(&std::fs::read_to_string(f).map_err(err)?).map_err(err)?;
        prompts.push(ids);
    }
    for a in &o.asks {
        prompts.push(render(&tok, a)?);
    }
    if prompts.is_empty() {
        prompts.push(render(&tok, "Quelle est la capitale de la France ?")?);
    }
    let forced: Option<Vec<u32>> = match &o.force_ids {
        None => None,
        Some(f) => {
            let v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(f).map_err(err)?).map_err(err)?;
            let a = v.get("ids").unwrap_or(&v).clone();
            Some(serde_json::from_value(a).map_err(err)?)
        }
    };
    // The context: `--olala-ctx`, else the model's window. Every prompt plus its generated tokens
    // must fit, checked here (a run that would not fit used to stop silently after one token,
    // exit 0).
    let cfg =
        OlalaConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).map_err(err)?)?;
    let window = cfg.attn.window;
    let ctx = if o.ctx == 0 { window } else { o.ctx };
    if ctx > window {
        return Err(err(format!(
            "--olala-ctx {ctx} is past the model's window ({window} positions)"
        )));
    }
    let gen = match &forced {
        Some(f) => o.max_tokens.min(f.len() + 1),
        None => o.max_tokens,
    };
    for (pi, ids) in prompts.iter().enumerate() {
        let need = ids.len() + gen.saturating_sub(1);
        if ids.is_empty() || need > ctx {
            return Err(err(format!(
                "prompt {pi}: {} tokens + {} generated need {need} positions, the context has {ctx} (--olala-ctx, at most {window})",
                ids.len(),
                gen
            )));
        }
    }
    // The `--q4` x86-64 defaults (OLALA_Q8, OLALA_KV8) are read once: set the mode before the K/V
    // size below.
    Q4_LOAD.store(o.q4 != Q4Mode::Off, std::sync::atomic::Ordering::Relaxed);
    let kv_bytes = kv_cache_bytes(&cfg, ctx);
    if let Some(avail) = mem_available() {
        if kv_bytes > avail {
            return Err(err(format!(
                "a K/V cache of {ctx} positions needs {:.2} GB, {:.2} GB of memory available (lower --olala-ctx)",
                kv_bytes as f64 / 1e9,
                avail as f64 / 1e9
            )));
        }
    }
    let mut m = Olala::load_q4(dir, o.threads, ctx, o.q4)?;
    eprintln!(
        "[olala] {} · {} workers · context {} positions (K/V {:.2} GB{}) · loaded in {:.1} s",
        m.cfg.summary(),
        m.workers,
        m.capacity(),
        kv_bytes as f64 / 1e9,
        match kv8() {
            (true, true) => ", 8-bit keys and values",
            (true, false) => ", 8-bit keys",
            (false, true) => ", 8-bit values",
            _ => "",
        },
        t0.elapsed().as_secs_f64()
    );
    for (pi, ids) in prompts.iter().enumerate() {
        m.reset();
        if o.dump_hidden.is_some() {
            m.hidden = Some(Vec::new());
        }
        let tp = std::time::Instant::now();
        let mut next = m.feed(ids, o.chunk)?;
        let prefill = tp.elapsed().as_secs_f64();
        if let (Some(p), Some(chunks)) = (&o.dump_hidden, m.hidden.take()) {
            // Chunks of [blocks + 1][t][d] put back into one [blocks + 1][L][d].
            let d = m.cfg.hidden_size;
            let nb = m.cfg.layers.len() * if m.hidden_mid { 2 } else { 1 } + 1;
            let mut hv = Vec::with_capacity(nb * ids.len() * d);
            for b in 0..nb {
                for c in &chunks {
                    let t = c.len() / (nb * d);
                    hv.extend_from_slice(&c[b * t * d..(b + 1) * t * d]);
                }
            }
            write_u16(&p.with_extension(format!("{pi}.bin")), &hv)?;
        }
        let mut logits = Vec::new();
        let mut out = Vec::new();
        let td = std::time::Instant::now();
        for step in 0..o.max_tokens {
            if o.dump_logits.is_some() {
                logits.extend_from_slice(m.logits());
            }
            out.push(next);
            let feed = match &forced {
                Some(f) => match f.get(step) {
                    Some(&x) => x,
                    None => break,
                },
                None => next,
            };
            if feed == m.cfg.eos_token_id || m.pos() >= m.capacity() {
                break;
            }
            next = m.feed(&[feed], 1)?;
        }
        let decode = td.elapsed().as_secs_f64();
        if let Some(p) = &o.dump_logits {
            write_u16(&p.with_extension(format!("{pi}.bin")), &logits)?;
        }
        println!("{}", tok.decode(&out, false).map_err(err)?);
        eprintln!(
            "[ids] {}",
            out.iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        );
        let steps = out.len().saturating_sub(1).max(1);
        eprintln!(
            "[olala {pi}] {} prompt tokens in {:.3} s ({:.1} tok/s, chunk {}) · {} written, decode {:.2} s ({:.2} tok/s)",
            ids.len(),
            prefill,
            ids.len() as f64 / prefill,
            o.chunk,
            out.len(),
            decode,
            steps as f64 / decode.max(1e-9)
        );
        prof::report();
    }
    Ok(())
}

/// Bytes of the attention layers' K/V cache for `ctx` positions (bf16 keys and values; `OLALA_KV8`:
/// the int8 codes and their f32 scales instead).
fn kv_cache_bytes(cfg: &OlalaConfig, ctx: usize) -> usize {
    let at = cfg.attn;
    let layers = cfg
        .layers
        .iter()
        .filter(|l| matches!(l, OlalaMixer::Attention))
        .count();
    let (kq, vq) = kv8();
    let row = at.kv_heads * ctx.next_multiple_of(16);
    let k = if kq {
        row * (at.head_dim + 4)
    } else {
        row * at.head_dim * 2
    };
    let v = if vq {
        row * (at.head_dim + 4)
    } else {
        row * at.head_dim * 2
    };
    layers * (k + v)
}

/// Memory available to the process, when the system says (Linux `MemAvailable`; macOS the physical
/// memory).
fn mem_available() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        let l = t.lines().find(|l| l.starts_with("MemAvailable:"))?;
        return l
            .split_whitespace()
            .nth(1)?
            .parse::<usize>()
            .ok()
            .map(|k| k * 1024);
    }
    #[cfg(target_os = "macos")]
    {
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = b"hw.memsize\0";
        let r = unsafe {
            libc::sysctlbyname(
                name.as_ptr() as _,
                &mut v as *mut u64 as _,
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        return (r == 0).then_some(v as usize);
    }
    #[allow(unreachable_code)]
    None
}

/// The directory holds an Olala checkpoint (`model_type` `olala` in its config.json).
pub fn is_olala(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .is_some_and(|v| v.get("model_type").and_then(|m| m.as_str()) == Some("olala"))
}
