//! herbert-qwen4-ngramq MODEL_DIR --codec NAME --out FILE [--threads N] [--sample ROWS] [--slices
//! N] [--iters N] [--seed S]
//!
//! Qwen4's n-gram table (the PLE's `ngram_embedding`, bf16 rows in the checkpoint's shards: 41 GB
//! on Qwen4-35B-A3B) into one file below int8 (`jit/ngramq.rs`), which the engines then read in
//! place of the shards (`--tune ple.ngram=FILE`).
//!
//!   --codec NAME   q4r (4 bits, a scale per row), q4b{B} (a scale per block of B), q4b{B}m (scale
//! and minimum per                  block), l4b{B} (16 learned levels, max|x| per block), vq{S} /
//! vq{S}x{N} (sub-vectors of S, N stages of                  256 learned centroids, a gain per row)
//!   --out FILE     where to write; written to FILE.partial, then renamed
//!   --threads N    threads that learn and encode (default: the machine's)
//!   --sample ROWS  rows the books are learned on (default 262 144), in --slices contiguous slices
//! (default 64)   --iters N      rounds of k-means (default 25)
//!   --seed S       the seed of the initial centroids
//!
//! On stderr: the learning, the progress, then the rows, the blocks of zeros, the scales below
//! f16's normal range, the nonzero blocks whose scale rounds to 0, the relative RMS error over
//! every value (read back in bf16) and the largest error of a row relative to its max|x|.

use herbert_jit_q4::jit::{ngram8, ngramq};
use std::path::PathBuf;

const USAGE: &str = "usage: herbert-qwen4-ngramq MODEL_DIR --codec NAME --out FILE [--threads N] [--sample ROWS] [--slices N] [--iters N] [--seed S]";

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}\n{USAGE}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().ok_or("MODEL_DIR")?);
    let (mut out, mut codec, mut threads) = (
        None,
        None,
        std::thread::available_parallelism().map_or(1, |n| n.get()),
    );
    let mut train = ngramq::Train::default();
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a}: a value"));
        let int = |v: String| v.parse::<usize>().map_err(|e| format!("{a}: {e}"));
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value()?)),
            "--codec" => codec = Some(value()?),
            "--threads" => threads = int(value()?)?,
            "--sample" => train.sample = int(value()?)?,
            "--slices" => train.slices = int(value()?)?,
            "--iters" => train.iters = int(value()?)?,
            "--seed" => train.seed = int(value()?)? as u64,
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    let out = out.ok_or("--out FILE")?;
    let codec = codec.ok_or("--codec NAME")?;
    let dir =
        herbert_jit_q4::model::loader::resolve_model_dir(&model).map_err(|e| e.to_string())?;
    let config = herbert_jit_q4::core::config::Config::from_file(&dir.join("config.json"))
        .map_err(|e| e.to_string())?;
    let q = config.qwen4.as_ref().ok_or_else(|| {
        format!(
            "{}: not a Qwen4 checkpoint (no n-gram table)",
            dir.display()
        )
    })?;
    let sources = q
        .ple_layers
        .iter()
        .enumerate()
        .map(|(i, &l)| ngram8::Source::read(&dir, l, i))
        .collect::<Result<Vec<_>, _>>()?;
    for s in &sources {
        eprintln!(
            "[ngramq] PLE of layer {} (index {}): {} shards, heads reach row {}, fingerprint {}",
            s.layer,
            s.ple_index,
            s.shards.len(),
            s.reach(),
            s.fingerprint()
        );
    }
    eprintln!("[ngramq] codec {codec}, {threads} threads, {train:?}");
    let t = std::time::Instant::now();
    let st = ngramq::write(&dir, &sources, &out, &codec, threads, train, |m| {
        eprintln!("[ngramq] {m}")
    })?;
    let bytes = std::fs::metadata(&out)
        .map_err(|e| format!("{}: {e}", out.display()))?
        .len();
    eprintln!(
        "[ngramq] {}: {bytes} bytes in {:.1} s; codec {codec}; {} rows, {} blocks of zeros, {} scales subnormal, {} rounded to 0; relative RMS error {:.4e}, worst row {:.3e} of its max|x|",
        out.display(),
        t.elapsed().as_secs_f64(),
        st.rows,
        st.note.zero,
        st.note.subnormal,
        st.note.underflow,
        (st.err2 / st.sum2.max(f64::MIN_POSITIVE)).sqrt(),
        st.worst
    );
    Ok(())
}
