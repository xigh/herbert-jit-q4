//! Olala's own team of worker threads for its phases: a dispatch is one atomic generation bump,
//! every worker answers with one atomic increment, no mutex and no condition variable on the way
//! (the engine's pool takes its state mutex in every worker at every dispatch: about 65 µs per
//! phase on the M3 Ultra, most of a decode step). Workers spin `SPIN` after their last job, then
//! park (woken by the next dispatch, or by the timeout). `OLALA_POOL=global` keeps the engine's
//! pool (measurement).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const SPIN: Duration = Duration::from_millis(5);

#[derive(Clone, Copy)]
struct Job {
    ctx: *const (),
    f: unsafe fn(*const (), usize),
    n: usize,
}

struct Shared {
    epoch: AtomicU64,
    job: UnsafeCell<Job>,
    acks: AtomicUsize,
    sleepers: AtomicUsize,
    /// The members past `base` (`OLALA_WIDE`): their own generation (bumped only for a job wider
    /// than `base`) and sleepers, so the narrow phases neither wake them nor wait for them.
    epoch2: AtomicU64,
    sleepers2: AtomicUsize,
    threads: OnceLock<Vec<std::thread::Thread>>,
}
// SAFETY: `job` is written by the dispatcher only while every worker has acknowledged the previous
// generation and before the next bump (release), read by the workers after they see the bump
// (acquire).
unsafe impl Sync for Shared {}

pub(crate) struct Team {
    s: &'static Shared,
    size: usize,
    base: usize,
    lock: Mutex<()>,
}

/// `OLALA_POOL=global`: the engine's pool instead of the team.
pub(crate) fn use_global() -> bool {
    static G: OnceLock<bool> = OnceLock::new();
    *G.get_or_init(|| std::env::var("OLALA_POOL").is_ok_and(|v| v == "global"))
}

/// The process's team of `size` threads (the caller is member 0), created at the first call; later
/// calls get it whatever their size.
pub(crate) fn team(size: usize) -> &'static Team {
    static T: OnceLock<Team> = OnceLock::new();
    T.get_or_init(|| {
        // The base size: the workers of the first phase seen by [`wide`] (a wide phase may come
        // first).
        let base = BASE.get().copied().unwrap_or(size).max(1);
        // The extra members need a sibling each: an explicit `OLALA_WIDE`, or SMT and twice the
        // threads available.
        let fits = std::env::var_os("OLALA_WIDE").is_some() || 2 * base <= online_cpus();
        Team::new(if fits { base * wide_factor() } else { base }, base)
    })
}

/// The CPUs online (not the caller's affinity: the engine's pool pins the caller to one CPU).
fn online_cpus() -> usize {
    #[cfg(unix)]
    {
        (unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }).max(1) as usize
    }
    #[cfg(not(unix))]
    {
        std::thread::available_parallelism().map_or(1, |p| p.get())
    }
}
static BASE: OnceLock<usize> = OnceLock::new();
/// The prefill phases run on twice the threads by default (x86-64 Linux with SMT on; Ryzen 9 9900X,
/// 2026-11-20).
const WIDE_DEFAULT: &str = "attn_tiles/experts_in+fc2/mixer_proj/geodesic/m_rms/v_shift";
/// `OLALA_WIDE=<phase>,<phase>,…` (or `/` between names): those phases of the prefill on twice the
/// threads (the extra members on the SMT siblings, [`smt_sibling`]); the team is then twice the
/// size asked. Empty or `0`: off. Unset: [`WIDE_DEFAULT`] on x86-64 Linux with SMT active
/// (`/sys/devices/system/cpu/smt/active`), else off.
fn wide_list() -> &'static [String] {
    static W: OnceLock<Vec<String>> = OnceLock::new();
    W.get_or_init(|| {
        let v = std::env::var("OLALA_WIDE").unwrap_or_else(|_| {
            let smt = cfg!(all(target_arch = "x86_64", target_os = "linux"))
                && std::fs::read_to_string("/sys/devices/system/cpu/smt/active")
                    .is_ok_and(|s| s.trim() == "1");
            if smt {
                WIDE_DEFAULT.to_owned()
            } else {
                String::new()
            }
        });
        v.split([',', '/'])
            .filter(|s| !s.is_empty() && *s != "0")
            .map(str::to_owned)
            .collect()
    })
}
/// 2 with [`wide_list`] non-empty, else 1.
pub(crate) fn wide_factor() -> usize {
    if wide_list().is_empty() {
        1
    } else {
        2
    }
}
/// The threads of phase `name`: twice `workers` in the prefill for a phase of [`wide_list`].
pub(crate) fn wide(name: &str, workers: usize, decode: bool) -> usize {
    if workers > 1 {
        BASE.get_or_init(|| workers);
    }
    if decode || workers <= 1 || !wide_list().iter().any(|w| w == name) {
        workers
    } else {
        workers * 2
    }
}

unsafe fn call<F: Fn(usize) + Sync>(ctx: *const (), id: usize) {
    // SAFETY: `ctx` is the `F` on the dispatcher's stack, alive until every worker has
    // acknowledged.
    unsafe { (*(ctx as *const F))(id) }
}

impl Team {
    fn new(size: usize, base: usize) -> Team {
        let s: &'static Shared = Box::leak(Box::new(Shared {
            epoch: AtomicU64::new(0),
            job: UnsafeCell::new(Job {
                ctx: std::ptr::null(),
                f: call::<fn(usize)>,
                n: 0,
            }),
            acks: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            epoch2: AtomicU64::new(0),
            sleepers2: AtomicUsize::new(0),
            threads: OnceLock::new(),
        }));
        let mut th = Vec::new();
        for id in 1..size {
            let h = std::thread::Builder::new()
                .name(format!("olala-{id}"))
                .spawn(move || {
                    pin(id);
                    worker(s, id, base)
                })
                .expect("olala: spawn a worker");
            th.push(h.thread().clone());
        }
        let _ = s.threads.set(th);
        Team {
            s,
            size,
            base,
            lock: Mutex::new(()),
        }
    }

    /// `f(id)` once on each of `participants` members (`id` 0 on this thread); returns when all are
    /// done.
    pub(crate) fn run<F: Fn(usize) + Sync>(&self, participants: usize, f: &F) {
        let n = participants.clamp(1, self.size);
        if n == 1 {
            f(0);
            return;
        }
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let s = self.s;
        unsafe {
            *s.job.get() = Job {
                ctx: f as *const F as *const (),
                f: call::<F>,
                n,
            }
        };
        s.acks.store(0, Ordering::Relaxed);
        let wide = n > self.base;
        s.epoch.fetch_add(1, Ordering::SeqCst);
        if wide {
            s.epoch2.fetch_add(1, Ordering::SeqCst);
        }
        let th = s.threads.get().unwrap();
        if s.sleepers.load(Ordering::SeqCst) > 0 {
            for t in &th[..self.base - 1] {
                t.unpark();
            }
        }
        if wide && s.sleepers2.load(Ordering::SeqCst) > 0 {
            for t in &th[self.base - 1..] {
                t.unpark();
            }
        }
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0))).is_err() {
            eprintln!("olala: a phase panicked");
            std::process::abort();
        }
        let want = if wide { self.size - 1 } else { self.base - 1 };
        while s.acks.load(Ordering::Acquire) < want {
            std::hint::spin_loop();
        }
    }
}

/// Linux: a spawned thread inherits the caller's affinity, and the engine's pool pins the caller
/// (member 0) to one CPU: unpinned, the whole team time-shares that CPU (36 ms per phase at 12
/// threads on a Ryzen 9 9900X). Member `id` goes to the pool's worker `id` core
/// (`physical_core_ids`), or anywhere past them.
#[cfg(target_os = "linux")]
fn pin(id: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        let ids = crate::pool::topology::physical_core_ids();
        match ids.get(id).copied().or_else(|| smt_sibling(ids, id)) {
            Some(cpu) => libc::CPU_SET(cpu, &mut set),
            None => (0..libc::sysconf(libc::_SC_NPROCESSORS_ONLN).max(1) as usize)
                .for_each(|c| libc::CPU_SET(c, &mut set)),
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            eprintln!(
                "olala: sched_setaffinity for member {id} failed: {}",
                std::io::Error::last_os_error()
            );
        }
    }
}
/// Member `id` past the physical cores (`OLALA_SMT_PIN`, default on; 0 = unpinned): the SMT sibling
/// of core `id − n` (`thread_siblings_list`), so 24 members on 12 cores put two on each core.
#[cfg(target_os = "linux")]
fn smt_sibling(ids: &[usize], id: usize) -> Option<usize> {
    if std::env::var_os("OLALA_SMT_PIN").is_some_and(|v| v == "0") {
        return None;
    }
    let core = *ids.get(id.checked_sub(ids.len())?)?;
    let list = std::fs::read_to_string(format!(
        "/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list"
    ))
    .ok()?;
    let mut cpus = Vec::new();
    for part in list.trim().split(',') {
        match part.split_once('-') {
            Some((a, b)) => cpus.extend(a.parse::<usize>().ok()?..=b.parse::<usize>().ok()?),
            None => cpus.push(part.parse::<usize>().ok()?),
        }
    }
    cpus.into_iter().find(|&c| c != core)
}
#[cfg(not(target_os = "linux"))]
fn pin(_id: usize) {}

fn worker(s: &'static Shared, id: usize, base: usize) {
    let extra = id >= base;
    let (epoch, sleepers) = if extra {
        (&s.epoch2, &s.sleepers2)
    } else {
        (&s.epoch, &s.sleepers)
    };
    // `OLALA_WIDE_SPIN_US`: how long a member past `base` spins after its job (default 50 µs)
    // before it parks.
    let spin = if extra {
        Duration::from_micros(
            std::env::var("OLALA_WIDE_SPIN_US")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(50),
        )
    } else {
        SPIN
    };
    let mut seen = 0u64;
    loop {
        let start = Instant::now();
        let mut tours = 0u32;
        let g = loop {
            let g = epoch.load(Ordering::Acquire);
            if g != seen {
                break g;
            }
            tours = tours.wrapping_add(1);
            if tours.is_multiple_of(64) && start.elapsed() >= spin {
                sleepers.fetch_add(1, Ordering::SeqCst);
                if epoch.load(Ordering::SeqCst) == seen {
                    std::thread::park_timeout(Duration::from_millis(50));
                }
                sleepers.fetch_sub(1, Ordering::SeqCst);
            }
            std::hint::spin_loop();
        };
        seen = g;
        let job = unsafe { *s.job.get() };
        if id < job.n && std::panic::catch_unwind(|| unsafe { (job.f)(job.ctx, id) }).is_err() {
            eprintln!("olala: a phase panicked in worker {id}");
            std::process::abort();
        }
        s.acks.fetch_add(1, Ordering::Release);
    }
}
