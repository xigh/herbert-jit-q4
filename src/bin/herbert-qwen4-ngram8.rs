//! herbert-qwen4-ngram8 MODEL_DIR [--out FILE] [--threads N]
//!
//! Qwen4's n-gram table (the PLE's `ngram_embedding`, bf16 rows in the checkpoint's shards: 41 GB
//! on Qwen4-35B-A3B) into one int8 file, a scale per row (`jit/ngram8.rs`: 20.8 GB), which the
//! engines then read in place of the shards (`--tune ple.ngram`, auto by default when the file is
//! in the model's directory).
//!
//!   --out FILE     where to write (default: MODEL_DIR/ngram_int8.bin); written to FILE.partial,
//! then renamed   --threads N    threads that quantise (default: the machine's)
//!
//! On stderr: the progress, then the rows, the rows of zeros, the scales below f16's normal range,
//! the rows whose scale rounds to 0, the relative RMS error over every value and the largest error
//! of a row relative to its max|x|.

use herbert_jit_q4::jit::ngram8;
use std::path::PathBuf;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}\nusage: herbert-qwen4-ngram8 MODEL_DIR [--out FILE] [--threads N]");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().ok_or("MODEL_DIR")?);
    let (mut out, mut threads) = (
        None,
        std::thread::available_parallelism().map_or(1, |n| n.get()),
    );
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a}: a value"));
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value()?)),
            "--threads" => threads = value()?.parse().map_err(|e| format!("--threads: {e}"))?,
            _ => return Err(format!("unknown argument {a}")),
        }
    }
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
    let out = out.unwrap_or_else(|| dir.join(ngram8::FILE_NAME));
    let sources = q
        .ple_layers
        .iter()
        .enumerate()
        .map(|(i, &l)| ngram8::Source::read(&dir, l, i))
        .collect::<Result<Vec<_>, _>>()?;
    for s in &sources {
        eprintln!(
            "[ngram8] PLE of layer {} (index {}): {} shards, heads reach row {}, fingerprint {}",
            s.layer,
            s.ple_index,
            s.shards.len(),
            s.reach(),
            s.fingerprint()
        );
    }
    let t = std::time::Instant::now();
    let st = ngram8::write(&dir, &sources, &out, threads, |m| eprintln!("[ngram8] {m}"))?;
    let bytes = std::fs::metadata(&out)
        .map_err(|e| format!("{}: {e}", out.display()))?
        .len();
    eprintln!(
        "[ngram8] {}: {bytes} bytes in {:.1} s; {} rows, {} of zeros, {} scales subnormal, {} rounded to 0; relative RMS error {:.3e}, worst row {:.3e} of its max|x|",
        out.display(),
        t.elapsed().as_secs_f64(),
        st.rows,
        st.zero,
        st.subnormal,
        st.underflow,
        (st.err2 / st.sum2.max(f64::MIN_POSITIVE)).sqrt(),
        st.worst
    );
    Ok(())
}
