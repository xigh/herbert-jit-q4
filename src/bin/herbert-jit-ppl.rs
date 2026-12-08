//! herbert-jit-ppl MODEL_DIR TEXT_FILE [options]
//!
//! The perplexity of a model over a raw text, scored as `llama-perplexity` scores it (Qwen's
//! way: no BOS added): the text tokenised whole, cut into windows of
//! `--n-ctx` tokens, and in each window the negative log-likelihood of the tokens of its second
//! half (the logits at position `j` in `n_ctx/2 .. n_ctx − 2` predicting token `j + 1`). Written
//! for Qwen4, which no batched scorer takes: each window goes through
//! `Engine::prefill` up to position `n_ctx/2`, then one token a call, the full logits read after
//! each (the log-softmax in f64 over the bf16 logits).
//!
//!   --n-ctx N            tokens per window (default 512)
//!   --chunks N           at most N windows (default: all)
//!   --threads N          (default: the engine's)
//!   --int8 | --q4        the weights' format, as herbert-jit-ids
//!   --prefill-pass N     the prefill's rows per block (1: token by token)
//!   --tune ple.ngram=auto|bf16|int8|PATH  where Qwen4's n-gram rows come from, as herbert-jit-ids
//!
//! On stdout: per window `[i] ppl` (running), then `Final estimate: PPL = … +/- …`, the windows,
//! the tokens scored, the mean and total NLL (nats), the share of targets that were the argmax, and
//! the UTF-8 bytes of the scored targets (each window's targets decoded together), for bits per
//! byte.

use herbert_jit_q4::engine::{Engine, Measure, Tuning};
use std::io::Write;
use std::path::PathBuf;
use tokenizers::Tokenizer;

fn main() {
    if let Some(code) = herbert_jit_q4::core::isa::refuse_if_below_floor() {
        std::process::exit(code);
    }
    if let Err(e) = run() {
        eprintln!("error: {e}\nusage: herbert-jit-ppl MODEL_DIR TEXT_FILE [--n-ctx N] [--chunks N] [--threads N] [--int8 | --q4] [--prefill-pass N] [--tune ple.ngram=…]");
        std::process::exit(1);
    }
}

/// `−log softmax(l)[target]` in f64, and whether the target is the argmax.
fn nll_of(l: &[u16], target: usize) -> (f64, bool) {
    let f = |b: u16| f32::from_bits((b as u32) << 16) as f64;
    let mut max = f64::NEG_INFINITY;
    let mut arg = 0usize;
    for (i, &b) in l.iter().enumerate() {
        let v = f(b);
        if v > max {
            max = v;
            arg = i;
        }
    }
    let sum: f64 = l.iter().map(|&b| (f(b) - max).exp()).sum();
    (max + sum.ln() - f(l[target]), arg == target)
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().ok_or("MODEL_DIR")?);
    let text_path = args.next().ok_or("TEXT_FILE")?;
    let mut tuning = Tuning::default();
    let (mut n_ctx, mut chunks, mut threads) = (512usize, usize::MAX, 0usize);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a}: a value"));
        match a.as_str() {
            "--n-ctx" => n_ctx = value()?.parse().map_err(|e| format!("--n-ctx: {e}"))?,
            "--chunks" => chunks = value()?.parse().map_err(|e| format!("--chunks: {e}"))?,
            "--threads" => threads = value()?.parse().map_err(|e| format!("--threads: {e}"))?,
            "--int8" => tuning.kernels.neon.w_int8 = true,
            "--q4" => {
                tuning.kernels.neon.w_int8 = true;
                tuning.kernels.neon.w_q4 = true;
            }
            "--tune" => {
                for kv in value()?.split(',') {
                    match kv.trim().split_once('=') {
                        Some(("ple.ngram", v)) => tuning.ple_ngram = v.to_string(),
                        Some(("qwen4.simd", v)) => tuning.kernels.qwen4_simd = v != "0",
                        Some(("qwen4.fuse", v)) => tuning.kernels.qwen4_fuse = v != "0",
                        Some(("qsa.indexed", v)) => tuning.kernels.qsa_indexed = v != "0",
                        Some(("qsa.group", v)) => tuning.kernels.qsa_group = v != "0",
                        Some(("ple.pread", v)) => tuning.kernels.ple_pread = v != "0",
                        Some(("ple.jit", v)) => tuning.kernels.ple_jit = v != "0",
                        Some(("ple.read", "mmap")) => (tuning.kernels.ple_jit, tuning.kernels.ple_ram) = (true, false),
                        Some(("ple.read", "pread")) => (tuning.kernels.ple_jit, tuning.kernels.ple_ram, tuning.kernels.ple_pread) = (false, false, true),
                        Some(("ple.read", "ram")) => (tuning.kernels.ple_jit, tuning.kernels.ple_ram) = (true, true),
                        Some(("qwen4.upmix", v)) => tuning.kernels.qwen4_upmix = v != "0",
                        Some(("qwen4.dec_fuse", v)) => tuning.kernels.qwen4_dec_fuse = v != "0",
                        Some(("proj.fuse", v)) => tuning.kernels.x86_fuse = v != "0",
                        Some(("proj.fuse_rows", v)) => tuning.kernels.x86_fuse_rows = v != "0",
                        Some(("proj.fuse_bf16", v)) => tuning.kernels.x86_fuse_bf16 = v != "0",
                        Some(("quant.chunk", v)) => tuning.kernels.quant_chunk = v.parse().map_err(|e| format!("quant.chunk: {e}"))?,
                        Some(("argmax.tasks", v)) => tuning.kernels.argmax_tasks = v.parse().map_err(|e| format!("argmax.tasks: {e}"))?,
                        Some(("qwen4.prefetch_mixer", v)) => tuning.kernels.qwen4_prefetch_mixer = v.parse().map_err(|e| format!("qwen4.prefetch_mixer: {e}"))?,
                        Some(("act.chunks", v)) => tuning.kernels.act_chunks = v.parse().map_err(|e| format!("act.chunks: {e}"))?,
                        Some(("moe.slots_fuse", v)) => tuning.kernels.moe_slots_fuse = v != "0",
                        Some(("moe.out_chunks", v)) => tuning.kernels.moe_out_chunks = v.parse().map_err(|e| format!("moe.out_chunks: {e}"))?,
                        Some(("qwen4.act_quant", v)) => tuning.kernels.qwen4_act_quant = v != "0",
                        Some(("qwen4.norm_quant", v)) => tuning.kernels.qwen4_norm_quant = v != "0",
                        Some(("qsa.quant", v)) => {
                            tuning.kernels.qsa_quant = v != "0";
                            // `qsa.quant=8`: the indexer's projection in int8 (Qwen4-35B-A3B: 5 heads of 128).
                            if v == "8" {
                                tuning.kernels.int8_n = 640;
                            }
                        }
                        Some(("qwen4.prefetch", v)) => tuning.kernels.qwen4_prefetch = v.parse().map_err(|e| format!("qwen4.prefetch: {e}"))?,
                        Some(("qwen4.dec_upmix", v)) => tuning.kernels.qwen4_dec_upmix = v != "0",
                        Some(("qwen4.inject_q4", v)) => tuning.kernels.qwen4_inject_q4 = v != "0",
                        Some(("moe.route_split", v)) => tuning.kernels.moe_route_split = v != "0",
                        Some(("gemm.band", v)) => (tuning.kernels.gemm_band, tuning.kernels.gemm_band_explicit) = (v.parse().map_err(|e| format!("gemm.band: {e}"))?, true),
                        Some(("qwen4.band", v)) => tuning.kernels.qwen4_band = v.parse().map_err(|e| format!("qwen4.band: {e}"))?,
                        Some(("q4.scale16", v)) => tuning.kernels.q4_scale16 = v.parse().ok().filter(|f| *f <= 2).ok_or_else(|| format!("q4.scale16={v}: 0, 1 or 2"))?,
                        _ => return Err(format!("--tune {kv}: this tool takes ple.ngram=auto|bf16|int8|PATH, qwen4.simd=0|1, qwen4.fuse=0|1, qsa.indexed=0|1, ple.pread=0|1, ple.jit=0|1, ple.read=mmap|pread|ram, qwen4.upmix=0|1, qwen4.inject_q4=0|1, moe.route_split=0|1, q4.scale16=0|1|2, gemm.band=ROWS, qwen4.band=ROWS")),
                    }
                }
            }
            "--prefill-pass" => {
                tuning.kernels.prefill_pass = value()?
                    .parse()
                    .map_err(|e| format!("--prefill-pass: {e}"))?;
                tuning.kernels.prefill_pass_explicit = true;
            }
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    if n_ctx < 4 {
        return Err("--n-ctx: at least 4".into());
    }
    let text = std::fs::read_to_string(&text_path).map_err(|e| format!("{text_path}: {e}"))?;
    let tk_path = herbert_chat::family::model_file(&model, "tokenizer.json");
    let tk = Tokenizer::from_file(&tk_path).map_err(|e| format!("{}: {e}", tk_path.display()))?;
    let t = std::time::Instant::now();
    let tokens: Vec<u32> = tk
        .encode(text.as_str(), false)
        .map_err(|e| format!("tokenize: {e}"))?
        .get_ids()
        .to_vec();
    let n_chunk = (tokens.len() / n_ctx).min(chunks);
    eprintln!(
        "[ppl] {} bytes, {} tokens in {:.1} s; {} windows of {n_ctx}",
        text.len(),
        tokens.len(),
        t.elapsed().as_secs_f64(),
        n_chunk
    );
    let t = std::time::Instant::now();
    let mut e = Engine::load(&model, threads, n_ctx, &tuning, &Measure::none())
        .map_err(|e| e.to_string())?;
    eprintln!(
        "[ppl] loaded in {:.1} s, prefill block {} rows",
        t.elapsed().as_secs_f64(),
        e.prefill_block()
    );
    let first = n_ctx / 2;
    let (mut nll, mut nll2, mut count, mut hits, mut bytes) = (0f64, 0f64, 0usize, 0usize, 0usize);
    let t = std::time::Instant::now();
    let mut out = std::io::stdout();
    for i in 0..n_chunk {
        let w = &tokens[i * n_ctx..(i + 1) * n_ctx];
        e.reset();
        e.prefill(&w[..=first]).map_err(|e| e.to_string())?;
        for j in first..n_ctx - 1 {
            if j > first {
                e.prefill(&w[j..=j]).map_err(|e| e.to_string())?;
            }
            let (v, hit) = nll_of(e.logits(), w[j + 1] as usize);
            nll += v;
            nll2 += v * v;
            count += 1;
            hits += hit as usize;
        }
        bytes += tk
            .decode(&w[first + 1..], false)
            .map_err(|e| format!("decode: {e}"))?
            .len();
        let _ = writeln!(out, "[{}]{:.4}", i + 1, (nll / count as f64).exp());
        let _ = out.flush();
        if (i + 1) % 10 == 0 {
            eprintln!(
                "[ppl] {} / {n_chunk} windows in {:.0} s",
                i + 1,
                t.elapsed().as_secs_f64()
            );
        }
    }
    if count == 0 {
        return Err("no window: the text is shorter than --n-ctx".into());
    }
    let mean = nll / count as f64;
    let var = (nll2 / count as f64 - mean * mean).max(0.0);
    let ppl = mean.exp();
    let err = ppl * (var / (count as f64 - 1.0).max(1.0)).sqrt();
    println!("Final estimate: PPL = {ppl:.4} +/- {err:.5}");
    println!("windows {n_chunk}, tokens scored {count}, mean NLL {mean:.6} nats, total NLL {nll:.3} nats, argmax {:.4}, bytes scored {bytes}, bits per byte {:.5}", hits as f64 / count as f64, nll / std::f64::consts::LN_2 / bytes as f64);
    eprintln!(
        "[ppl] {count} tokens scored in {:.0} s",
        t.elapsed().as_secs_f64()
    );
    Ok(())
}
