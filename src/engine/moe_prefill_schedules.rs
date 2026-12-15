//! Replay deterministic token batches on a real model, with the checkpoint
//! resident before collecting timed samples. Compare the output files across
//! scheduler modes to verify the last prefill and forced decode logits.
use super::{Engine, Measure, MountOptions, Recurrence, Tuning};
use crate::jit::schedule::set_test_expert_schedule;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

#[test]
#[ignore = "requires a local Qwen4 or Gemma4 checkpoint and AVX-512"]
fn replay_moe_prefill_schedules() {
    let dir = std::env::var("HERBERT_MOE_MODEL").expect("set HERBERT_MOE_MODEL");
    let dir = Path::new(&dir);
    let output = std::env::var("HERBERT_MOE_OUTPUT").expect("set HERBERT_MOE_OUTPUT");

    let sizes = std::env::var("HERBERT_MOE_ROWS").unwrap_or_else(|_| "32,128,512,1024".into());
    let sizes: Vec<usize> = sizes.split(',').map(|s| s.parse().unwrap()).collect();
    let max = *sizes.iter().max().unwrap();
    let tokenizer = dir.join("tokenizer.json");
    let tokenizer = if tokenizer.is_file() {
        tokenizer
    } else {
        dir.join("tokenizer-compat/tokenizer.json")
    };
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer).unwrap();
    let prompt = concat!(
        " A memory hierarchy lets a core reuse the data it has loaded. ",
        "We compare two schedules with the same model, prompt and arithmetic. ",
        "En français, un préremplissage regroupe les lignes par expert. ",
        "Une couche peut traiter une même entrée avec plusieurs projections. ",
    )
    .repeat(max.div_ceil(32));
    let ids = tokenizer.encode(prompt, false).unwrap();
    let ids = &ids.get_ids()[..max];
    let mut tuning = Tuning::default();
    tuning.kernels.prefill_pass = max;
    tuning.kernels.prefill_pass_explicit = true;
    tuning.kernels.neon.w_int8 = true;
    tuning.kernels.neon.w_q4 = true;
    let decode_steps = std::env::var("HERBERT_MOE_DECODE_STEPS")
        .map_or(0, |value| value.parse::<usize>().unwrap());
    assert!(decode_steps <= ids.len());
    let mut engine =
        Engine::load(dir, 12, max + 16 + decode_steps, &tuning, &Measure::none()).unwrap();
    assert_eq!(engine.prefill_block(), max);
    let initial_grids = expert_grid_counts(&engine);
    let mut reference = Vec::new();
    for arm in [
        "default", "columns", "wave-8", "wave-8", "columns", "default",
    ] {
        set_test_expert_schedule(arm);
        engine.reset();
        engine.runner.clear_test_kv();
        let weights = Engine::borrow_weights(&engine.model, &engine.layers, &engine.mtp_layer);
        engine
            .runner
            .mount_execution(
                &weights,
                MountOptions {
                    shared_barrier: tuning.shared_barrier,
                    fuse_serial: tuning.fuse_serial,
                    ..MountOptions::default()
                },
            )
            .unwrap();
        if arm == "wave-8" && std::env::var_os("HERBERT_JIT_MOE_PREFILL").is_none() {
            assert_eq!(expert_grid_counts(&engine), initial_grids);
        }
        let measured = measure(&mut engine, arm, &sizes, ids, decode_steps);
        if reference.is_empty() {
            reference = measured;
        } else {
            for ((bytes, recurrence), (expected_bytes, expected_recurrence)) in
                measured.iter().zip(&reference)
            {
                assert!(
                    bytes == expected_bytes,
                    "KV or logits differ for {arm} at {}",
                    recurrence.pos()
                );
                assert!(
                    recurrence.same_bits(expected_recurrence),
                    "recurrent state differs for {arm} at {}",
                    recurrence.pos()
                );
            }
        }
    }
    std::fs::write(
        output,
        b"All scheduler modes: bit-exact sequence state and prefill/decode logits
",
    )
    .unwrap();
}

fn expert_grid_counts(engine: &Engine) -> (usize, usize) {
    let program = engine.runner().execution_program(true).unwrap();
    let labels = program.plan().labels();
    let nodes = |name| {
        labels
            .iter()
            .filter(|label| label.operation == name)
            .count()
    };
    (nodes("moe-gate-up"), nodes("moe-down"))
}

fn measure(
    engine: &mut Engine,
    arm: &str,
    sizes: &[usize],
    ids: &[u32],
    decode_steps: usize,
) -> Vec<(Vec<u8>, Recurrence)> {
    let max = engine.prefill_block();
    let program = engine.runner().execution_program(true).unwrap();
    let labels = program.plan().labels();
    let nodes = |name| {
        labels
            .iter()
            .filter(|label| label.operation == name)
            .count()
    };
    eprintln!(
        "mode={arm} block={max} gate_up_nodes={} down_nodes={}",
        nodes("moe-gate-up"),
        nodes("moe-down")
    );
    let mut snapshots = Vec::new();
    let mut pmu = std::env::var_os("HERBERT_MOE_PERF_CTL").map(|control| {
        let ack = std::env::var_os("HERBERT_MOE_PERF_ACK").unwrap();
        (
            std::fs::OpenOptions::new()
                .write(true)
                .open(control)
                .unwrap(),
            BufReader::new(std::fs::File::open(ack).unwrap()),
        )
    });
    let mut control = |command: &str| {
        if let Some((writer, reader)) = &mut pmu {
            writeln!(writer, "{command}").unwrap();
            writer.flush().unwrap();
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert_eq!(
                line.trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace()),
                "ack"
            );
        }
    };
    for &rows in sizes {
        engine.reset();
        engine.prefill(&ids[..rows]).unwrap();
        let prefill = engine.logits().to_vec();
        let mut timed = Vec::new();
        for _ in 0..5 {
            engine.reset();
            control("enable");
            let start = Instant::now();
            engine.prefill(&ids[..rows]).unwrap();
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            control("disable");
            timed.push(ms);
            assert!(engine.logits() == prefill);
        }
        let mut decode = Vec::new();
        engine
            .generate(ids[0], 1, &mut |_, logits| {
                decode.extend_from_slice(logits);
                Ok(None)
            })
            .unwrap();
        assert_eq!(decode.len(), prefill.len());
        assert_eq!(engine.pos(), rows + 1);
        let mut state = engine.kv_save(rows + 1).unwrap();
        let mut recurrence = engine.recurrence_reserve();
        engine.recurrence_take(&mut recurrence).unwrap();
        for value in prefill.into_iter().chain(decode) {
            state.extend_from_slice(&value.to_le_bytes());
        }
        if decode_steps > 0 {
            // Repeat the same forced continuation in each arm. The prefix
            // and the first decode token above are outside this interval.
            let mut forced = ids[..decode_steps].iter().copied();
            let first = forced.next().unwrap();
            let start = Instant::now();
            let steps = engine
                .generate(first, decode_steps, &mut |_, _| Ok(forced.next()))
                .unwrap();
            let seconds = start.elapsed().as_secs_f64();
            assert_eq!(steps, decode_steps);
            eprintln!("decode mode={arm} prefix={rows} steps={steps} seconds={seconds:.6} tok_per_s={:.3}",
                steps as f64 / seconds);
            for value in engine.logits() {
                state.extend_from_slice(&value.to_le_bytes());
            }
        }
        snapshots.push((state, recurrence));
        timed.sort_by(f64::total_cmp);
        eprintln!(
            "mode={arm} rows={rows} median_ms={:.6} tok_per_s={:.3} samples_ms={timed:?}",
            timed[2],
            rows as f64 * 1000.0 / timed[2]
        );
    }
    snapshots
}
