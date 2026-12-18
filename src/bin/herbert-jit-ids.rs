//! Feeds token ids to the engine and writes, per greedy step, the top 5 of the logits (id, value),
//! as JSON: what an oracle of the same ids is compared with (Qwen4's port, against transformers).
//!
//! `herbert-jit-ids MODEL_DIR --ids 1,2,3 [--ids …] [--n 16] [--ctx 2048] [--threads N] [--int8 |
//! --q4 [--q4-head-int8]] > out.json`
//!
//! `--tune ple.ngram=auto|bf16|int8|PATH`: where Qwen4's n-gram rows come from (`jit::qwen4::open_tables`).
//! `--continuation-file FILE`: feed these same tokens after each prompt and time the ordinary decode.
//!
//! `--teacher ORACLE.json`: the oracle's prompts, and at step `k` the engine fed the oracle's `k`
//! first generated tokens (one prefill call each), not its own: per step its top 5 and its logits
//! at the oracle's top 5 ids (`at_oracle`), what the gaps along the oracle's path are measured on.
//! `--qsa-groups` (Qwen4): per step, the groups the last attention layer kept beyond the dense part
//! (`qsa`, the first position of each group / `compress`, ascending), what the oracle's
//! indexer kept is compared with.

use herbert_jit_q4::engine::{Engine, Measure, Tuning};
use std::path::PathBuf;

fn main() {
    if let Some(code) = herbert_jit_q4::core::isa::refuse_if_below_floor() {
        std::process::exit(code);
    }
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().ok_or("MODEL_DIR")?);
    let mut tuning = Tuning::default();
    let (mut prompts, mut n, mut ctx, mut threads): (Vec<Vec<u32>>, usize, usize, usize) =
        (Vec::new(), 16, 2048, 0);
    let mut teacher: Option<serde_json::Value> = None;
    let mut continuation = None;
    let mut qsa_groups = false;
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a}: a value"));
        match a.as_str() {
            "--ids" => prompts.push(
                value()?
                    .split(',')
                    .map(|t| t.trim().parse::<u32>().map_err(|e| format!("--ids: {e}")))
                    .collect::<Result<_, _>>()?,
            ),
            "--n" => n = value()?.parse().map_err(|e| format!("--n: {e}"))?,
            "--ctx" => ctx = value()?.parse().map_err(|e| format!("--ctx: {e}"))?,
            "--threads" => threads = value()?.parse().map_err(|e| format!("--threads: {e}"))?,
            "--teacher" => {
                let path = value()?;
                teacher = Some(
                    serde_json::from_slice(
                        &std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?,
                    )
                    .map_err(|e| format!("{path}: {e}"))?,
                );
            }
            "--qsa-groups" => qsa_groups = true,
            "--int8" => tuning.kernels.neon.w_int8 = true,
            "--q4" => {
                tuning.kernels.neon.w_int8 = true;
                tuning.kernels.neon.w_q4 = true;
            }
            "--q4-head-int8" => tuning.kernels.neon.q4_head_int8 = true,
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
                        Some(("decode.workers", v)) => tuning.decode_workers = Some(v.parse().map_err(|e| format!("decode.workers: {e}"))?),
                        Some(("argmax.tasks", v)) => tuning.kernels.argmax_tasks = v.parse().map_err(|e| format!("argmax.tasks: {e}"))?,
                        Some(("qwen4.prefetch_mixer", v)) => tuning.kernels.qwen4_prefetch_mixer = v.parse().map_err(|e| format!("qwen4.prefetch_mixer: {e}"))?,
                        Some(("mtp.probe", v)) => tuning.kernels.mtp_probe = v.parse().map_err(|e| format!("mtp.probe: {e}"))?,
                        Some(("mtp.inline", v)) => tuning.kernels.mtp_inline = v.parse().map_err(|e| format!("mtp.inline: {e}"))?,
                        Some(("mtp.adapt", v)) => tuning.kernels.mtp_adapt = v.parse().map_err(|e| format!("mtp.adapt: {e}"))?,
                        Some(("task.grain", v)) => tuning.kernels.x86_task_grain = v.parse().map_err(|e| format!("task.grain: {e}"))?,
                        Some(("task.guided", v)) => tuning.kernels.x86_task_guided = v != "0",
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
                        Some(("mtp.vocab", v)) => tuning.kernels.mtp_vocab = v.parse().map_err(|e| format!("mtp.vocab: {e}"))?,
                        Some(("mtp.moe_slots", v)) => tuning.kernels.moe_slot_rows = v != "0",
                        Some(("mtp.draft", v)) => tuning.kernels.mtp_draft = v.parse().map_err(|e| format!("mtp.draft: {e}"))?,
                        Some(("gemm.band", v)) => (tuning.kernels.gemm_band, tuning.kernels.gemm_band_explicit) = (v.parse().map_err(|e| format!("gemm.band: {e}"))?, true),
                        Some(("qwen4.band", v)) => tuning.kernels.qwen4_band = v.parse().map_err(|e| format!("qwen4.band: {e}"))?,
                        Some(("mtp.min", v)) => tuning.kernels.mtp_min = v.parse().map_err(|e| format!("mtp.min: {e}"))?,
                        Some(("q4.scale16", v)) => tuning.kernels.q4_scale16 = v.parse().ok().filter(|f| *f <= 2).ok_or_else(|| format!("q4.scale16={v}: 0, 1 or 2"))?,
                        _ => return Err(format!("--tune {kv}: this tool takes ple.ngram=auto|bf16|int8|PATH, qwen4.simd=0|1, qwen4.fuse=0|1, qsa.indexed=0|1, ple.pread=0|1, ple.jit=0|1, ple.read=mmap|pread|ram, qwen4.upmix=0|1, qwen4.inject_q4=0|1, moe.route_split=0|1, mtp.draft=N, mtp.vocab=N, mtp.moe_slots=0|1, mtp.min=N, q4.scale16=0|1|2, gemm.band=ROWS, qwen4.band=ROWS")),
                    }
                }
            }
            "--prefill-pass" => {
                tuning.kernels.prefill_pass = value()?
                    .parse()
                    .map_err(|e| format!("--prefill-pass: {e}"))?;
                tuning.kernels.prefill_pass_explicit = true;
            }
            "--ids-file" | "--continuation-file" => {
                let path = value()?;
                let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                let tokens = text
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|t| !t.is_empty())
                    .map(|t| t.parse::<u32>().map_err(|e| format!("{path}: {e}")))
                    .collect::<Result<Vec<_>, _>>()?;
                if a == "--ids-file" {
                    prompts.push(tokens);
                } else {
                    continuation = Some(tokens);
                }
            }
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    if let Some(tokens) = &continuation {
        if tokens.is_empty() || prompts.is_empty() || teacher.is_some() {
            return Err("--continuation-file requires nonempty tokens and explicit prompts, without --teacher".into());
        }
        if prompts
            .iter()
            .any(|ids| ids.is_empty() || ids.len().saturating_add(tokens.len()) > ctx)
        {
            return Err("Each prompt and its continuation must fit in --ctx".into());
        }
    }
    let t = std::time::Instant::now();
    let mut e =
        Engine::load(&model, threads, ctx, &tuning, &Measure::none()).map_err(|e| e.to_string())?;
    eprintln!("[ids] loaded in {:.1} s", t.elapsed().as_secs_f64());
    eprintln!("[ids] prefill block: {} rows", e.prefill_block());
    // `HERBERT_IDS_LABELS=1`: the decode program's nodes, layer 0 (to compare two builds' plans).
    if std::env::var("HERBERT_IDS_LABELS").is_ok_and(|v| v == "1") {
        if let Some(plan) = e.runner().execution_plan(false) {
            let names: Vec<&str> = plan
                .labels()
                .iter()
                .filter(|l| l.layer.is_none_or(|x| x <= 1))
                .map(|l| l.operation)
                .collect();
            eprintln!(
                "[ids] decode nodes (input, layers 0-1, output): {}",
                names.join(" ")
            );
        }
    }
    for (prefill, name) in [(true, "prefill"), (false, "decode")] {
        if let Some((h, n)) = e.runner().execution_code_digest(prefill) {
            eprintln!("[ids] {name} program: {n} bytes, FNV-1a {h:016x}");
        }
    }
    let to_f = |b: u16| f32::from_bits((b as u32) << 16);
    let top5 = |l: &[u16]| -> Vec<(u32, f32)> {
        let mut v: Vec<(u32, f32)> = l
            .iter()
            .enumerate()
            .map(|(i, &b)| (i as u32, to_f(b)))
            .collect();
        v.select_nth_unstable_by(5, |a, b| b.1.total_cmp(&a.1));
        v.truncate(5);
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    };
    let mut out = Vec::new();
    if let Some(t) = &teacher {
        for p in t["prompts"].as_array().ok_or("--teacher: no prompts")? {
            let ids: Vec<u32> = p["ids"]
                .as_array()
                .ok_or("--teacher: ids")?
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as u32)
                .collect();
            let gen: Vec<u32> = p["gen"]
                .as_array()
                .ok_or("--teacher: gen")?
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as u32)
                .collect();
            e.reset();
            let mut steps = Vec::new();
            let mut ours = Vec::new();
            for k in 0..gen.len().min(n) {
                let next = if k == 0 {
                    e.prefill(&ids)
                } else {
                    e.prefill(&gen[k - 1..k])
                }
                .map_err(|e| e.to_string())?;
                ours.push(next);
                let l = e.logits();
                let at: Vec<(u32, f32)> = p["steps"][k]["top"]
                    .as_array()
                    .ok_or("--teacher: steps")?
                    .iter()
                    .map(|x| {
                        let id = x[0].as_u64().unwrap_or(0) as u32;
                        (id, to_f(l[id as usize]))
                    })
                    .collect();
                let mut step = serde_json::json!({ "top": top5(l), "at_oracle": at });
                if qsa_groups {
                    if let Some((index, _)) = e.runner().qsa_last_selection() {
                        // The kept groups: every fourth position of the first `count − tail` (their
                        // first positions).
                        let groups: Vec<u32> = index
                            .chunks(4)
                            .filter(|c| c.len() == 4 && c[0] % 4 == 0 && c[3] == c[0] + 3)
                            .map(|c| c[0] / 4)
                            .collect();
                        step["qsa"] = serde_json::json!(groups);
                    }
                }
                steps.push(step);
            }
            eprintln!(
                "[ids] teacher-forced {} ids, {} steps: {:?}",
                ids.len(),
                steps.len(),
                &ours[..ours.len().min(16)]
            );
            out.push(serde_json::json!({ "ids": ids, "gen": ours, "forced": gen, "steps": steps }));
        }
        if let Some((_, stats)) = e.runner().qsa_last_selection() {
            eprintln!(
                "[ids] QSA: {} sparse selections, {} with a tie at the threshold",
                stats[0], stats[1]
            );
        }
        println!("{}", serde_json::json!({ "prompts": out }));
        return Ok(());
    }
    let mtp = e.mtp_draft();
    if mtp > 0 {
        eprintln!("[ids] MTP: {mtp} draft(s) per verification");
    }
    let mut decode_step: Option<f64> = None;
    for ids in &prompts {
        e.reset();
        if let Some(tokens) = &continuation {
            let t = std::time::Instant::now();
            let first = e.prefill(ids).map_err(|e| e.to_string())?;
            let prefill_s = t.elapsed().as_secs_f64();
            let mut predictions = Vec::with_capacity(tokens.len());
            let mut remaining = tokens.iter().copied().skip(1);
            let t = std::time::Instant::now();
            let steps = e
                .generate(tokens[0], tokens.len(), &mut |next, _| {
                    predictions.push(next);
                    Ok(remaining.next())
                })
                .map_err(|e| e.to_string())?;
            let decode_s = t.elapsed().as_secs_f64();
            if steps != tokens.len() {
                return Err(format!(
                    "Expected {} decode steps, ran {steps}",
                    tokens.len()
                ));
            }
            eprintln!("[ids] {} prompt tokens, prefill {:.2} tok/s, {steps} forced decode tokens at {:.2} tok/s",
                ids.len(), ids.len() as f64 / prefill_s, steps as f64 / decode_s);
            if std::env::var("HERBERT_DECODE_PROFILE")
                .is_ok_and(|v| v.parse::<usize>().is_ok_and(|k| k >= steps))
            {
                e.decode_profile_report(steps, decode_s);
            }
            out.push(serde_json::json!({ "prompt_tokens": ids.len(), "forced": tokens,
                "first": first, "predictions": predictions, "prefill_s": prefill_s, "decode_s": decode_s }));
            continue;
        }
        if mtp > 0 {
            let t = std::time::Instant::now();
            let (first, drafts) = e.mtp_prefill(ids).map_err(|e| e.to_string())?;
            let prefill_s = t.elapsed().as_secs_f64();
            // `HERBERT_MTP_BENCH=R`: the cost of a verification of 1..=R rows (state taken and
            // restored around each, 8 times, median) and of the MTP layer on 1..=R
            // rows, from this position.
            if let Some(rmax) = std::env::var("HERBERT_MTP_BENCH")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
            {
                let rows: Vec<u32> = std::iter::once(first)
                    .chain(ids.iter().copied().cycle().take(rmax))
                    .collect();
                for r in 1..=rmax.min(e.mtp_width()) {
                    let mut ts = Vec::new();
                    let mut tm = Vec::new();
                    let mut tc = Vec::new();
                    for _ in 0..8 {
                        let t0 = std::time::Instant::now();
                        e.mtp_take().map_err(|e| e.to_string())?;
                        let t1 = std::time::Instant::now();
                        e.mtp_verify(&rows[..r]).map_err(|e| e.to_string())?;
                        let t2 = std::time::Instant::now();
                        e.mtp_run(&rows[..r], e.pos() - r)
                            .map_err(|e| e.to_string())?;
                        let t3 = std::time::Instant::now();
                        e.mtp_restore().map_err(|e| e.to_string())?;
                        let t4 = std::time::Instant::now();
                        ts.push((t2 - t1).as_secs_f64() * 1e3);
                        tm.push((t3 - t2).as_secs_f64() * 1e3);
                        tc.push(((t1 - t0) + (t4 - t3)).as_secs_f64() * 1e3);
                    }
                    let med = |v: &mut Vec<f64>| {
                        v.sort_by(|a, b| a.total_cmp(b));
                        v[v.len() / 2]
                    };
                    eprintln!("[mtp-bench] pos {} rows {r}: verify {:.2} ms, MTP {:.2} ms, take+restore {:.2} ms (median of 8)", e.pos(), med(&mut ts), med(&mut tm), med(&mut tc));
                }
                if std::env::var("HERBERT_MTP_PROFILE").is_ok_and(|v| v == "1") {
                    for r in [1usize, 2] {
                        e.mtp_take().map_err(|e| e.to_string())?;
                        let t0 = std::time::Instant::now();
                        e.mtp_verify(&rows[..r]).map_err(|e| e.to_string())?;
                        let s = t0.elapsed().as_secs_f64();
                        eprintln!(
                            "[mtp-profile] verification of {r} row(s), {:.2} ms",
                            s * 1e3
                        );
                        e.mtp_profile_report(true, r, s);
                        e.mtp_restore().map_err(|e| e.to_string())?;
                    }
                    e.mtp_take().map_err(|e| e.to_string())?;
                    let t0 = std::time::Instant::now();
                    e.generate(first, 1, &mut |_, _| Ok(None))
                        .map_err(|e| e.to_string())?;
                    let s = t0.elapsed().as_secs_f64();
                    eprintln!("[mtp-profile] decode step, {:.2} ms", s * 1e3);
                    e.mtp_profile_report(false, 1, s);
                    e.mtp_restore().map_err(|e| e.to_string())?;
                }
            }
            let mut steps = vec![top5(e.logits())];
            // `Knobs::mtp_inline` (default): the ordinary decode step timed once, from the first
            // prompt's end (state taken and restored around each, 3 times, median; with
            // the top 5 of its logits as each generated token's), for `generate_mtp` to
            // compare the drafts with. After the prompt's own top 5 (the step overwrites the
            // logits).
            if decode_step.is_none()
                && tuning.kernels.mtp_inline > 0
                && tuning.kernels.mtp_probe > 0
            {
                let mut ts = Vec::new();
                for _ in 0..3 {
                    e.mtp_take().map_err(|e| e.to_string())?;
                    let t0 = std::time::Instant::now();
                    e.generate(first, 1, &mut |_, logits| {
                        std::hint::black_box(top5(logits));
                        Ok(None)
                    })
                    .map_err(|e| e.to_string())?;
                    ts.push(t0.elapsed().as_secs_f64());
                    e.mtp_restore().map_err(|e| e.to_string())?;
                }
                ts.sort_by(|a, b| a.total_cmp(b));
                decode_step = Some(ts[1]);
                e.set_mtp_decode_step(decode_step);
                eprintln!(
                    "[ids] MTP inline (mode {}, every {} tokens): ordinary step {:.2} ms",
                    tuning.kernels.mtp_inline,
                    tuning.kernels.mtp_probe,
                    ts[1] * 1e3
                );
            }
            let mut gen = vec![first];
            let t = std::time::Instant::now();
            let mut stats = herbert_jit_q4::jit::MtpStats::default();
            if n > 1 {
                stats = e
                    .generate_mtp(first, drafts, n - 1, &mut |next, logits| {
                        steps.push(top5(logits));
                        gen.push(next);
                        Ok(Some(next))
                    })
                    .map_err(|e| e.to_string())?;
            }
            let decode_s = t.elapsed().as_secs_f64();
            let rate: Vec<String> = stats
                .proposed
                .iter()
                .zip(&stats.accepted)
                .map(|(p, a)| format!("{a}/{p} = {:.1} %", 100.0 * *a as f64 / (*p).max(1) as f64))
                .collect();
            eprintln!(
                "[ids] {} ids, prefill {:.3} s ({:.2} tok/s), {} generated in {:.3} s ({:.2} tok/s): {:?}",
                ids.len(),
                prefill_s,
                ids.len() as f64 / prefill_s,
                gen.len(),
                decode_s,
                (gen.len() - 1) as f64 / decode_s,
                &gen[..gen.len().min(16)]
            );
            eprintln!(
                "[ids] MTP: {} verifications, {:.3} tokens each, acceptance per draft position [{}], {} rollbacks, {} commits, re-verified {} ({} differ); verify {:.3} s, MTP {:.3} s, state copies {:.3} s, {} pauses of the drafts, drafts stopped after {:?} tokens (mtp.inline)",
                stats.cycles,
                (gen.len() - 1) as f64 / stats.cycles.max(1) as f64,
                rate.join(", "),
                stats.rollbacks,
                stats.commits,
                stats.reverified,
                stats.reverify_mismatch,
                stats.verify_s,
                stats.mtp_s,
                stats.copy_s,
                stats.rests,
                stats.inline_off
            );
            out.push(serde_json::json!({ "ids": ids, "gen": gen, "steps": steps.iter().map(|s| serde_json::json!({"top": s})).collect::<Vec<_>>(), "prefill_s": prefill_s, "decode_s": decode_s,
                "mtp": { "draft": mtp, "cycles": stats.cycles, "proposed": stats.proposed, "accepted": stats.accepted, "rollbacks": stats.rollbacks, "commits": stats.commits,
                         "reverified": stats.reverified, "reverify_mismatch": stats.reverify_mismatch, "verify_s": stats.verify_s, "mtp_s": stats.mtp_s, "copy_s": stats.copy_s } }));
            continue;
        }
        let t = std::time::Instant::now();
        let first = e.prefill(ids).map_err(|e| e.to_string())?;
        let prefill_s = t.elapsed().as_secs_f64();
        let mut steps = vec![top5(e.logits())];
        let mut gen = vec![first];
        let t = std::time::Instant::now();
        if n > 1 {
            let mut left = n - 1;
            e.generate(first, n - 1, &mut |next, logits| {
                steps.push(top5(logits));
                gen.push(next);
                left -= 1;
                Ok(if left == 0 { None } else { Some(next) })
            })
            .map_err(|e| e.to_string())?;
        }
        let decode_s = t.elapsed().as_secs_f64();
        eprintln!(
            "[ids] {} ids, prefill {:.3} s ({:.2} tok/s), {} generated in {:.3} s ({:.2} tok/s): {:?}",
            ids.len(),
            prefill_s,
            ids.len() as f64 / prefill_s,
            gen.len(),
            decode_s,
            (gen.len() - 1) as f64 / decode_s,
            &gen[..gen.len().min(16)]
        );
        if n > 1
            && std::env::var("HERBERT_DECODE_PROFILE")
                .is_ok_and(|v| v.parse::<usize>().is_ok_and(|k| k > 0))
        {
            eprintln!("[decode-profile] the decode call of {} tokens, {:.2} ms a token (report below, as the prefill's)", n - 1, decode_s * 1e3 / (n - 1) as f64);
            e.decode_profile_report(n - 1, decode_s);
        }
        out.push(serde_json::json!({ "ids": ids, "gen": gen, "steps": steps.iter().map(|s| serde_json::json!({"top": s})).collect::<Vec<_>>(), "prefill_s": prefill_s, "decode_s": decode_s }));
    }
    if let Some((_, stats)) = e.runner().qsa_last_selection() {
        eprintln!(
            "[ids] QSA: {} sparse selections, {} with a tie at the threshold",
            stats[0], stats[1]
        );
    }
    // The process's huge pages (a run whose weights did not get them reads them through 4 KiB
    // pages).
    if let Ok(r) = std::fs::read_to_string("/proc/self/smaps_rollup") {
        let line: Vec<String> = r
            .lines()
            .filter(|l| l.starts_with("AnonHugePages") || l.starts_with("Rss:"))
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        eprintln!("[ids] memory: {}", line.join(" ; "));
    }
    println!("{}", serde_json::json!({ "prompts": out }));
    Ok(())
}
