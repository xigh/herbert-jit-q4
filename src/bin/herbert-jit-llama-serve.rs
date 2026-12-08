//! ```text
//! herbert-jit-llama-serve [MODEL_DIR | org/name[@revision]] [options]
//! herbert-jit-llama-serve --model M --model M [--model M ...] [options]
//! herbert-jit-llama-serve service install|uninstall|start|stop|status [--name NAME] [MODEL [options]]
//! ```
//!
//! MODEL_DIR: a model's directory, or a repository of Hugging Face already in its cache
//! (`src/hub.rs`, downloaded with `hf download`). `service`: the server as a systemd user unit, a
//! LaunchAgent or a Windows service (`src/service.rs`). It listens on 127.0.0.1:8000 by default
//! (`--host 0.0.0.0` for every interface).
//!
//! Gemma 4 (E2B, E4B, 12B, 31B, 26B-A4B) and Qwen3.5 (dense) on the CPU, every kernel emitted at
//! run time, behind llama-server's HTTP API, one slot: herbert-serve's server (the routes, the load
//! and unload, the queue, the prefix reused, the answer streamed with its tool calls and thinking),
//! on this crate's engine (`serve/llama.rs`). Built with `--features serve`.
//!
//! The port opens first; the model loads after (MODEL_DIR), or on `POST /models/load {"model":
//! DIR}`, and leaves on `POST /models/unload` (the memory given back, the server still up).
//!
//! Several models in one process, on one port (`--model M`, twice or more; M as MODEL_DIR, or
//! `NAME=M` to name it in the API): a chat model, an embedding model and a reranker behind
//! `/v1/chat/completions`, `/v1/embeddings` and `/v1/rerank` (herbert-serve routes each request to
//! the model that serves its route, the one its `model` names when several do). They load one after
//! the other and share the options of the command line, the pool (`--threads` workers,
//! one model computing at a time: the pool runs one collective at a time) and the kernel settings,
//! which this engine holds once per process: on AArch64 a chat model then takes its bf16
//! projections on Apple's AMX as the encoders do (`--amx`; `HERBERT_ENCODER_AMX=0` leaves both on
//! the vector kernel), and a model whose settings differ from the first one's (`--tune
//! emb.weights=16` beside a `--q4` chat model, a Qwen3 encoder beside a Gemma chat model) is
//! refused at its load: it goes in a process of its own. Without `--q4` or `--int8` the chat model
//! is in bf16 and the encoders in Q4 (their default): give one of them, or `--tune emb.weights=16`
//! for bf16 everywhere.
//!
//! Gemma 4 keeps the prefix a request shares with the previous one in its K/V cache, and with
//! `--side-slot 1` one more conversation aside (two snapshots of the whole context in
//! memory: a request that shares a longer prefix with it swaps the two); `--prefix-cache DIR`
//! writes the K/V of a request's stable prefix (system messages, tools) to DIR and reads it back,
//! this run or the next (the files are tied to the executable, the machine's instructions, the code
//! of the generated programs, the tuning, the model, the capacity); `--keep-warm SECS` runs one
//! token, a block of two rows and a read of every weight page after SECS without a request, so that
//! the system neither compresses nor evicts the idle server's memory. Its end tokens are those of
//! `config.json` with the family's.
//!
//! Qwen3.5 (`qwen3_5`, `qwen3_5_moe`) starts a request from the live state when the prompt extends
//! it, else from the longest snapshot of the DeltaNet states its prompt extends (`--snapshots`,
//! taken before the last messages of a prompt and at the end of each answer), each lane keeping a
//! conversation's K/V (`--lanes`), else from an empty conversation. LiquidAI's LFM2 and LFM2.5
//! (`lfm2`) and their mixtures of experts (`lfm2_moe`: LFM2-8B-A1B, LFM2-24B-A2B) the same way: the
//! state of their short convolutions does not go back either. LFM3 (`lfm3`: LFM3-1.7B) as well, its
//! sliding layers keeping their whole K/V.
//!
//! The prompt is fed by pieces of one prefill pass: a client that goes away stops it between two of
//! them.
//!
//! Embedding and reranking models, each an encoder in one generated program, `/v1/embeddings` or
//! `/v1/rerank` and no chat route: EmbeddingGemma 2 (`embedding_gemma2`: text and images,
//! `engine/embed_gemma.rs`), XLM-RoBERTa (`xlm-roberta`: BAAI/bge-m3, BAAI/bge-reranker-v2-m3,
//! `engine/xlmr.rs`), the bidirectional LFM2 (`lfm2` with the architecture
//! `Lfm2BidirectionalModel`: LiquidAI/LFM2.5-Embedding-350M on `/v1/embeddings`,
//! LFM2.5-ColBERT-350M on `/v1/rerank` by MaxSim, `engine/lfm2enc.rs`; x86-64); their projections
//! in Q4 by default (`Q4_0`'s grid), bf16 under `--tune emb.weights=16`; the inputs of a request in
//! blocks of `--ctx` rows. A Qwen3 embedding model or reranker takes the same Q4 default, and so
//! does Qwen3-VL-Embedding (its text tower, text only; each input in its chat template, the
//! request's `instruction` as its system message: `herbert_serve::qwen3`).
//! `HERBERT_ENCODER_TIMES=1` prints the times of each block, `HERBERT_ENCODER_PROFILE=1` (x86-64)
//! the encoder's time by operation.
//!
//! Gemma 4 E2B, E4B and 12B read images (x86-64, AArch64): the vision tower (12B: its encoder-free
//! embedder) in emitted kernels, mounted at the first image, its soft tokens fed as one block
//! (`engine/vision.rs`). `HERBERT_VISION_TIMES=1` prints the times of an image,
//! `HERBERT_JIT_FEATS=FILE` writes its soft tokens in f32, `HERBERT_VISION_PROFILE=1` (x86-64) the
//! tower's time by operation; `HERBERT_VISION_ATTN_ROWS=N` sets the queries per block of the
//! tower's attention (8; 0: row by row).
//!
//! They hear recordings (`input_audio`): the audio tower in emitted kernels, mounted at the first
//! recording, its soft tokens fed as causal positions by blocks of 280 (`engine/audio.rs`).
//! `HERBERT_AUDIO_TIMES=1` prints the times of a recording, `HERBERT_JIT_FEATS=FILE` writes its
//! soft tokens, `HERBERT_AUDIO_PROFILE=1` (x86-64) the tower's time by operation.
//!
//! ```text
//!   --threads N          workers (default: the performance cores; `HERBERT_THREADS`)
//!   --int8               int8 weights and activations for the projections
//!   --q4                 4-bit weights (groups of 32, f32 scales, signed max / -8: the grid of
//!                        Q4_0) with int8 activations
//!   --tune emb.weights=16|4  an embedding or reranking model (EmbeddingGemma 2, bge-m3,
//!                        bge-reranker-v2-m3, Qwen3 Embedding and Reranker): its projections in
//!                        bf16 (`16`) or in Q4 (`4`, the default; `--int8` without `emb.weights`
//!                        keeps int8); a chat model is not concerned
//!   --tune emb.q4grid=8|7  an encoder's Q4 grid: `Q4_0`'s `signed max / -8` (8, the default) or
//!                        `absmax / 7` (7)
//!   --tune ple.ngram=auto|bf16|int8|PATH  Qwen4's n-gram rows: the Q4 table `ngram_q4b32.bin`,
//!                        else the int8 table `ngram_int8.bin`, of the model's directory, the first
//!                        that matches the checkpoint (auto, the default; the file used is said), the
//!                        bf16 shards, the int8 table demanded, or the table at PATH
//!                        (`herbert-qwen4-ngramq` and `herbert-qwen4-ngram8` write them)
//!   --tune mtp.draft=N   Qwen4: N drafts of the checkpoint's MTP layer per verification (0, the
//!                        default: not loaded), for the greedy requests and, with `mtp.sample=1`
//!                        (the default), the sampled ones up to `mtp.max_temp` (others decode one
//!                        token at a time, said in the log); the same tokens as without it.
//!                        `mtp.vocab=N`: the draft among the first N tokens (0: all);
//!                        `mtp.moe_slots=0|1`: a block's experts by slot (default 1)
//!   --tune mtp.max_temp=T  Qwen4's MTP: a sampled request with the drafts only up to temperature
//!                        T (default: no ceiling)
//!   --tune mtp.probe=N   Qwen4's MTP, adaptive by measured time: tokens between two timings of
//!                        the drafts (default 32; 0: off)
//!   --tune mtp.inline=M  with mtp.probe: the drafts stopped when slower, 1 = the last window, 2 =
//!                        the mean since they started (default), 3 = two windows in a row; 0: off
//!   --tune mtp.min=N     with mtp.inline: the drafts never stopped before N tokens of a request
//!                        (default 64; 0: from the first check)
//!   --tune qsa.quant=0|1  Qwen4's QSA indexer projection in the int8 / Q4 form of --int8 / --q4
//!                        (1, the default) or in bf16 (0); changes the bits beyond 2 051 positions
//!   --tune qsa.indexed=0|1  Qwen4's sparse attention (x86-64 AVX-512): the selected K/V rows read
//!                        in the cache by index (1, the default) or copied first (0); the same bits
//!   --tune qsa.group=0|1  with qsa.indexed: the query heads of one K/V head in one grouped call
//!                        (1, the default); the same bits
//!   --tune q4.scale16=0|1|2  x86-64 with --q4: the Q4 groups' scales on 16 bits, after each
//!                        group's codes (1, the default) or after an R16 block's codes (2); 0: f32
//!                        scales; the same bits
//!   --q4-grid7           with --q4: scale = absmax / 7 (codes in ±7) instead of the grid of Q4_0
//!   --q4-grid8           with --q4: the grid of Q4_0, the default (accepted for older scripts)
//!   --q4-head-int8       with --q4: the language head stays int8
//!   --q4-sse42           with --q4: the SSE4.2-only micro-kernel (x86-64, a comparison: the engine
//!                        itself needs AVX2 and FMA)
//!   --amx                AArch64: the bf16 projections of a block on Apple's AMX (the bits of the
//!                        vector kernel)
//!   --prefill-workers N  participants of the prefill (default: the whole pool)
//!   --decode-workers N   participants of the decode (default: the whole pool; 8 on x86-64)
//!   --pool-qos C         macOS: the QoS class of the pool's threads and of participant 0
//!                        (interactive, initiated, default, utility, background; none: inherited,
//!                        the default)
//!   --prefill-executor spmd-spin|spmd-hybrid  the barriers of the prefill: spin, or spin then wait
//!                        (HERBERT_HYBRID_WAIT: yield, the default on macOS; condvar elsewhere;
//!                        ulock); default: spmd-hybrid on Apple Silicon, spmd-spin elsewhere
//!   --decode-executor spmd-spin|spmd-hybrid  the same for the decode
//!   --hybrid-spin N      pauses a hybrid participant spins before it waits (default 256 on Apple
//!                        Silicon, 512 elsewhere)
//!   --task-grain N       AArch64: a node's tasks taken by ticket in chunks of tasks /
//!                        (participants · N); 0 = static
//!   --task-guided        AArch64: the chunk recomputed from the remaining tasks at every grab
//!                        (--no-task-guided)
//!   --x86-task-grain N   x86-64: the same ticket hand-out (`lock xadd`), off by default (0: the
//!                        static split)
//!   --x86-task-guided    x86-64 with --x86-task-grain: the guided chunks
//!   --attn-kv-task, --no-attn-kv-task  x86-64: the prefill attention by tasks of one KV head,
//!                        its query heads in turn on one participant, or one task per query head
//!                        (default)
//!   --moe-row-prefill    a mixture-of-experts model prefills one row at a time (x86-64 groups the
//!                        rows by expert)
//!   --prefill-pass N     rows of one prefill pass (default by architecture: 2048 on Qwen4, 4096 on
//!                        Qwen3.5/3.6 MoE, 1024 on Qwen2.5, 256 otherwise)
//!   --deltanet-state bf16|f32  Qwen: the recurrent state rounded to bf16 each time it is stored
//!                        (default, as the K/V cache), or kept in f32
//!   --saved-states 0|1   the former name of `--side-slot`: 1 keeps one more conversation aside
//!   --snapshots N        Qwen: DeltaNet snapshots kept for the prefix cache (default 12; the conv
//!                        and recurrent states of every DeltaNet layer each, allocated on first
//!                        use)
//!   --lanes N            Qwen: K/V caches of `--ctx` positions each (default 2): two conversations
//!                        alternating on the server (a client's side requests between its turns)
//!                        each keep their prefix
//! ```
//!
//! and herbert-serve's options (`--host`, `--port`, `--ctx`, `--alias`, `--log-dir`,
//! `--prefix-cache`, `--prefix-cache-files`, `--keep-warm`, `--side-slot`, `--presence-penalty`).
//!
//! On stderr per request: the prompt, the prefix reused, the speeds, the end.

use herbert_chat::Family;
use herbert_jit_q4::engine::{Engine, Measure, Tuning};
use herbert_jit_q4::serve::llama::Cpu;
use herbert_serve::{Loaded, Loader, ServeOptions};
use std::path::Path;

/// The engine's options the command line sets (`--ctx` is herbert-serve's).
struct Jit {
    threads: usize,
    tuning: Tuning,
    /// `--saved-states 1`: a side state even without `--side-slot`.
    saved_states: bool,
    /// Qwen: `--snapshots`, `--lanes`.
    snapshots: usize,
    lanes: usize,
    /// Qwen: `--pins`, the stable prefixes (tools and system) kept apart from the lanes, K/V and
    /// DeltaNet states.
    pins: usize,
    /// `--tune emb.weights=16|4`: the projections of an embedding or reranking model in 16 bits or
    /// in Q4; `None`, the default: Q4, unless `--q4` or `--int8` says otherwise.
    emb_weights: Option<EmbWeights>,
    /// `--tune emb.q4grid=7`: an encoder's Q4 on the grid `absmax / 7` (the chat's `--q4-grid7`)
    /// instead of `Q4_0`'s `signed max / -8` (`emb.q4grid=8`, the default, as the chat's
    /// `--q4`).
    emb_grid7: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EmbWeights {
    Q4,
    Bf16,
}

impl Jit {
    /// The tuning of an embedding or reranking model: Q4 by default (`--tune emb.weights=4`), bf16
    /// under `--tune emb.weights=16`; without `emb.weights`, `--q4` and `--int8` as given, Q4
    /// when neither is and the CPU has the kernel.
    fn encoder_tuning(&self) -> Tuning {
        let mut t = self.tuning.clone();
        let n = &mut t.kernels.neon;
        match self.emb_weights {
            Some(EmbWeights::Q4) => (n.w_int8, n.w_q4) = (true, true),
            Some(EmbWeights::Bf16) => (n.w_int8, n.w_q4) = (false, false),
            // The default Q4 only where the CPU has the kernel (no RISC-V, no AArch64 without
            // dotprod): bf16 elsewhere, as an explicit `--q4` would be refused there.
            None if !n.w_int8 && herbert_jit_q4::jit::int8::available() => {
                (n.w_int8, n.w_q4) = (true, true)
            }
            None => {}
        }
        // Q4: `Q4_0`'s grid unless `emb.q4grid=7` (Ryzen 9 9900X, bge-m3: cosine to f32 0.939 →
        // 0.951, bge-reranker-v2-m3: mean logit gap 0.59 → 0.44, EmbeddingGemma 2 0.979 →
        // 0.983, Qwen3-Embedding 0.929 → 0.928; the same speed).
        if n.w_q4 {
            n.q4_grid8 = !self.emb_grid7;
        }
        // AArch64: the 16-bit projections of a block on Apple's AMX where the machine has it, the
        // bits of the vector kernel (`--amx`; `HERBERT_ENCODER_AMX=0` leaves them on the
        // vector kernel). bge-m3 in 16 bits on the M3 Ultra: 6.9 → 12.0 extracts/s, the
        // same cosines.
        if cfg!(target_arch = "aarch64")
            && std::env::var("HERBERT_ENCODER_AMX").map_or(true, |v| v != "0")
        {
            t.kernels.gemm_amx = true;
        }
        t
    }
}

/// `eos_token_id` of `config.json` (at its root or in `text_config`), one id or a list.
fn config_eos(dir: &Path) -> Vec<u32> {
    let v: serde_json::Value = std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    match v
        .get("eos_token_id")
        .or_else(|| v.pointer("/text_config/eos_token_id"))
    {
        Some(serde_json::Value::Array(a)) => a
            .iter()
            .filter_map(serde_json::Value::as_u64)
            .map(|n| n as u32)
            .collect(),
        Some(n) => n.as_u64().map(|n| vec![n as u32]).unwrap_or_default(),
        None => Vec::new(),
    }
}

impl Loader for Jit {
    fn build_info(&self) -> String {
        format!(
            "herbert-jit {} (CPU, emitted kernels)",
            env!("CARGO_PKG_VERSION")
        )
    }

    /// Several models in one process: one pool (a collective at a time) and one set of kernel
    /// settings for them all.
    fn several(&self) -> bool {
        true
    }

    fn load(
        &self,
        model_dir: &Path,
        alias: Option<String>,
        so: &ServeOptions,
    ) -> Result<Loaded, String> {
        self.load_model(model_dir, alias, so).map_err(|e| {
            if e.contains("one Engine per process") {
                format!("{e}: the models of one process share their kernel settings, and this one's are not those of the first model loaded (a chat model in bf16 beside encoders in Q4, their default: give --q4, --int8 or --tune emb.weights=16; a model added by /models/load to a server started with one: start the server with every --model; a Qwen3 encoder, Qwen2.5 or Apertus beside another family: no settings in common); serve it from a process of its own")
            } else {
                e
            }
        })
    }
}

impl Jit {
    /// The tuning of a chat model. Beside other models (`--model`, twice or more) on AArch64, its
    /// bf16 projections on Apple's AMX when the encoders' are ([`Jit::encoder_tuning`]): the
    /// kernel settings are the process's, and a chat model without AMX would refuse the
    /// encoders (or they it).
    fn chat_tuning(&self, so: &ServeOptions) -> Tuning {
        let mut t = self.tuning.clone();
        if so.several && self.encoder_tuning().kernels.gemm_amx && !t.kernels.gemm_amx {
            t.kernels.gemm_amx = true;
            eprintln!("[tuning] several models: the chat model's bf16 projections on AMX, as the encoders' (--amx)");
        }
        t
    }

    fn load_model(
        &self,
        model_dir: &Path,
        alias: Option<String>,
        so: &ServeOptions,
    ) -> Result<Loaded, String> {
        let dir = herbert_jit_q4::model::loader::resolve_model_dir(model_dir)
            .map_err(|e| e.to_string())?;
        // EmbeddingGemma 2 (`embedding_gemma2`): its encoder, `/v1/embeddings` only (text, images);
        // `--ctx` caps one input (8 192 positions at most).
        if herbert_jit_q4::engine::embed_gemma::detect(&dir) {
            let engine = herbert_jit_q4::engine::embed_gemma::EmbedGemma::load(
                &dir,
                self.threads,
                so.ctx,
                &self.encoder_tuning(),
            )
            .map_err(|e| e.to_string())?;
            eprintln!(
                "[engine] {}: EmbeddingGemma 2 loaded in {:.1} s, {} positions per input, vectors of {}",
                herbert_jit_q4::core::isa::summary(),
                engine.load_seconds,
                engine.capacity(),
                engine.embedding_dim()
            );
            let desc = format!(
                "threads {}, {}",
                self.threads,
                if engine.quantized {
                    "quantized"
                } else {
                    "bf16"
                }
            );
            return herbert_serve::loaded(
                engine,
                &dir,
                alias,
                so,
                self.build_info(),
                "herbert-jit",
                desc,
            );
        }
        // The bidirectional LFM2 (LFM2.5-Embedding-350M, LFM2.5-ColBERT-350M): its encoder,
        // `/v1/embeddings` (CLS) or `/v1/rerank` (MaxSim), no chat; before the text engine,
        // which takes the causal `lfm2`. `--ctx` caps the tokens of one input (8 192 at
        // most); the inputs of a request run in blocks of 1 024 rows (`HERBERT_LFM2_BLOCK_ROWS`).
        if herbert_jit_q4::engine::lfm2enc::detect(&dir) {
            let engine = herbert_jit_q4::engine::lfm2enc::Lfm2Enc::load(
                &dir,
                self.threads,
                so.ctx,
                &self.encoder_tuning(),
            )
            .map_err(|e| e.to_string())?;
            let head = if engine.token_dim().is_some() {
                "ColBERT, MaxSim"
            } else {
                "CLS"
            };
            eprintln!(
                "[engine] {}: bidirectional LFM2 ({head}) loaded in {:.1} s, {} tokens per input",
                herbert_jit_q4::core::isa::summary(),
                engine.load_seconds,
                engine.capacity()
            );
            let desc = format!(
                "threads {}, bidirectional LFM2 ({head}), {}",
                self.threads,
                if engine.quantized {
                    "quantized"
                } else {
                    "bf16"
                }
            );
            return herbert_serve::loaded(
                engine,
                &dir,
                alias,
                so,
                self.build_info(),
                "herbert-jit",
                desc,
            );
        }
        // XLM-RoBERTa (bge-m3, bge-reranker-v2-m3): an encoder, `/v1/embeddings` or `/v1/rerank`,
        // no chat; `--ctx` caps the tokens of one input (8 192 at most, the model's
        // positions).
        if herbert_jit_q4::engine::xlmr::is_xlmr(&dir) {
            let engine = herbert_jit_q4::engine::xlmr::XlmrEngine::load(
                &dir,
                self.threads,
                so.ctx,
                &self.encoder_tuning(),
            )
            .map_err(|e| e.to_string())?;
            eprintln!(
                "[engine] {}: XLM-RoBERTa ({:?}) loaded in {:.1} s, {} tokens per input",
                herbert_jit_q4::core::isa::summary(),
                engine.c.kind,
                engine.load_seconds,
                engine.capacity()
            );
            let desc = format!(
                "threads {}, {:?}, {}",
                self.threads,
                engine.c.kind,
                if engine.quantized {
                    "quantized"
                } else {
                    "bf16"
                }
            );
            return herbert_serve::loaded(
                engine,
                &dir,
                alias,
                so,
                self.build_info(),
                "herbert-jit",
                desc,
            );
        }
        let family = Family::detect(&dir);
        // A Qwen3 embedding model or reranker: Q4 by default as the other encoders; a chat model
        // keeps the tuning.
        let head = herbert_serve::qwen3::head(&dir)?;
        let tuning = if matches!(head, herbert_serve::qwen3::Head::Lm) {
            self.chat_tuning(so)
        } else {
            // An input in one prefill pass (`--ctx` rows at most), the norms, residual additions
            // and the chain around the attention on the whole team, as Qwen2.5
            // (`Engine::load`); a pass given on the command line is kept.
            // `HERBERT_ENCODER_PASS=N` and `HERBERT_ENCODER_TEAMS=0|1` (measurement).
            let mut t = self.encoder_tuning();
            let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
            if t.kernels.prefill_pass == herbert_jit_q4::jit::schedule::PREFILL_PASS_DEFAULT {
                t.kernels.prefill_pass =
                    env("HERBERT_ENCODER_PASS").unwrap_or(so.ctx.clamp(1, 2048));
            }
            let teams = env("HERBERT_ENCODER_TEAMS").unwrap_or(1) != 0;
            (t.kernels.elem_team, t.kernels.attn_chain_team) = (teams, teams);
            eprintln!(
                "[tuning] Qwen3 encoder: prefill pass {}, teams {teams}",
                t.kernels.prefill_pass
            );
            t
        };
        let engine = Engine::load(&dir, self.threads, so.ctx, &tuning, &Measure::none())
            .map_err(|e| e.to_string())?;
        eprintln!(
            "[engine] {}: loaded in {:.1} s, mounted in {:.1} s, n_ctx {}",
            herbert_jit_q4::core::isa::summary(),
            engine.load_seconds,
            engine.mount_seconds,
            engine.reserved()
        );
        let gemma = family == Family::Gemma;
        let mut cpu = Cpu::new(
            engine,
            gemma,
            if gemma { config_eos(&dir) } else { Vec::new() },
        );
        cpu.head = head;
        eprintln!("[engine] {}", cpu.head.describe());
        if so.side_slot > 0 || self.saved_states {
            if gemma {
                let bytes = cpu.side_enable();
                eprintln!(
                    "[engine] side state: the whole context, {:.2} GiB of memory",
                    bytes as f64 / (1u64 << 30) as f64
                );
            } else {
                eprintln!("[serve] --side-slot: Gemma 4 only, ignored for Qwen3.5 (its lanes and snapshots keep the prefixes)");
            }
        }
        if !gemma {
            let (one, lanes) = cpu.snapshots_and_lanes(self.snapshots, self.lanes);
            eprintln!(
                "[engine] {} lanes ({:.2} GiB for the K/V copies), {} snapshots of {:.1} MiB (allocated on first use)",
                self.lanes.max(1),
                lanes as f64 / (1u64 << 30) as f64,
                self.snapshots,
                one as f64 / (1u64 << 20) as f64
            );
            cpu.pins(self.pins);
            eprintln!("[engine] {} pins of the stable prefixes (tools and system: their K/V and DeltaNet states, allocated when taken)", self.pins);
        }
        let desc = format!("threads {}", self.threads);
        herbert_serve::loaded(cpu, &dir, alias, so, self.build_info(), "herbert-jit", desc)
    }
}

fn main() {
    if let Some(code) = herbert_jit_q4::core::isa::refuse_if_below_floor() {
        std::process::exit(code);
    }
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("service") => {
            if let Err(e) = herbert_jit_q4::service::command(&args[1..]) {
                eprintln!("error: {e}\nusage: {}", herbert_jit_q4::service::USAGE);
                std::process::exit(1);
            }
            return;
        }
        #[cfg(windows)]
        Some("service-run") => {
            if let Err(e) = herbert_jit_q4::service::run_service(&args[1..], serve) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
            return;
        }
        // A model of Hugging Face (`org/name[@revision]`, not a directory that exists): its
        // snapshot in the Hub's cache, where `hf download` put it (`hub`), or an error before the
        // port opens. `POST /models/load` takes directories only. Its repository is the name the
        // API reports, unless --alias says another.
        Some(model) if !model.starts_with("--") => match herbert_jit_q4::hub::model_dir(model) {
            Ok(dir) => {
                if let Some(alias) = herbert_jit_q4::hub::alias_for(model)
                    .filter(|_| !args.iter().any(|a| a == "--alias"))
                {
                    args.extend(["--alias".to_string(), alias]);
                }
                args[0] = dir.to_string_lossy().into_owned();
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        _ => {}
    }
    if let Err(e) = resolve_models(&mut args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    serve(args);
}

/// Each `--model M` (or `--model NAME=M`) whose M is a model of Hugging Face
/// (`org/name[@revision]`, not a directory that exists): downloaded into the Hub's cache as the
/// first model is, and written `NAME=DIR` for herbert-serve, its repository the name the API
/// reports unless NAME says another.
fn resolve_models(args: &mut [String]) -> Result<(), String> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == "--model" {
            let value = args[i + 1].clone();
            let (name, model) = match value.split_once('=') {
                Some((n, m)) if !n.is_empty() && !m.is_empty() && !Path::new(&value).exists() => {
                    (Some(n.to_string()), m.to_string())
                }
                _ => (None, value.clone()),
            };
            let dir = herbert_jit_q4::hub::model_dir(&model)?;
            args[i + 1] = match name.or_else(|| herbert_jit_q4::hub::alias_for(&model)) {
                Some(name) => format!("{name}={}", dir.display()),
                None => dir.to_string_lossy().into_owned(),
            };
            i += 1;
        }
        i += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::resolve_models;

    #[test]
    fn a_model_that_is_a_directory_stays_as_given() {
        let dir = std::env::temp_dir().join(format!("herbert-models-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.to_str().unwrap();
        // Neither a directory nor `org/name`: left to the loader, which says what is wrong.
        let mut args: Vec<String> = [
            d,
            "--model",
            d,
            "--q4",
            "--model",
            &format!("mine={d}"),
            "--model",
            "nowhere",
            "--model",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let before = args.clone();
        resolve_models(&mut args).unwrap();
        assert_eq!(args, before);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

fn serve(args: Vec<String>) {
    let usage = format!(
        "herbert-jit-llama-serve [MODEL_DIR | org/name[@revision]] [--threads N] [--int8 | --q4 [--q4-grid7] [--q4-head-int8] [--q4-sse42]] [--prefill-workers N] [--decode-workers N] [--pool-qos C] [--prefill-executor E] [--decode-executor E] [--hybrid-spin N] [--task-grain N] [--task-guided] [--x86-task-grain N] [--x86-task-guided] [--attn-kv-task] [--moe-row-prefill] [--amx] [--prefill-pass N] [--deltanet-state bf16|f32] [--saved-states 0|1] [--snapshots N] [--lanes N] [--pins N] [--tune emb.weights=16|4,emb.q4grid=8|7,ple.ngram=auto|bf16|int8|PATH,mtp.draft=N,mtp.vocab=N] {}",
        herbert_serve::USAGE
    );
    let threads = std::env::var("HERBERT_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(herbert_jit_q4::core::cpu_detection::get_performance_cpu_count);
    let engine = std::cell::RefCell::new(Some(Jit {
        threads,
        tuning: Tuning::default(),
        saved_states: false,
        snapshots: 12,
        lanes: 2,
        pins: 4,
        emb_weights: None,
        emb_grid7: false,
    }));
    herbert_serve::run_with(
        args,
        &usage,
        |flag, value| {
            let mut o = engine.borrow_mut();
            let o = o.as_mut().unwrap();
            let num = |v: String| v.parse::<usize>().map_err(|e| format!("{flag}: {e}"));
            match flag {
                "--threads" => o.threads = num(value()?)?,
                "--int8" => o.tuning.kernels.neon.w_int8 = true,
                "--q4" => (o.tuning.kernels.neon.w_int8, o.tuning.kernels.neon.w_q4) = (true, true),
                "--q4-sse42" => {
                    (
                        o.tuning.kernels.neon.w_int8,
                        o.tuning.kernels.neon.w_q4,
                        o.tuning.kernels.neon.w_sse42,
                    ) = (true, true, true)
                }
                "--q4-grid8" => o.tuning.kernels.neon.q4_grid8 = true,
                "--q4-grid7" => o.tuning.kernels.neon.q4_grid8 = false,
                "--q4-head-int8" => o.tuning.kernels.neon.q4_head_int8 = true,
                "--moe-row-prefill" => o.tuning.moe_row_prefill = true,
                "--amx" => o.tuning.kernels.gemm_amx = true,
                "--prefill-pass" => {
                    o.tuning.kernels.prefill_pass = num(value()?)?;
                    o.tuning.kernels.prefill_pass_explicit = true;
                }
                "--attn-kv-task" => o.tuning.kernels.attn_kv_task = true,
                "--no-attn-kv-task" => o.tuning.kernels.attn_kv_task = false,
                "--prefill-workers" => o.tuning.prefill_workers = Some(num(value()?)?),
                "--decode-workers" => o.tuning.decode_workers = Some(num(value()?)?),
                "--pool-qos" => {
                    let v = value()?;
                    o.tuning.pool.qos = if v == "none" {
                        None
                    } else {
                        Some(herbert_jit_q4::pool::settings::Qos::parse(&v).ok_or("--pool-qos: interactive, initiated, default, utility, background or none")?)
                    }
                }
                "--prefill-executor" => {
                    o.tuning.prefill_executor =
                        value()?.parse().map_err(|e| format!("{flag}: {e}"))?
                }
                "--decode-executor" => {
                    o.tuning.decode_executor =
                        value()?.parse().map_err(|e| format!("{flag}: {e}"))?
                }
                "--hybrid-spin" => {
                    o.tuning.hybrid_spin =
                        u32::try_from(num(value()?)?).map_err(|e| format!("{flag}: {e}"))?
                }
                "--task-grain" => o.tuning.kernels.task_grain = num(value()?)?,
                "--task-guided" => o.tuning.kernels.task_guided = true,
                "--x86-task-grain" => o.tuning.kernels.x86_task_grain = num(value()?)?,
                "--x86-task-guided" => o.tuning.kernels.x86_task_guided = true,
                "--no-task-guided" => o.tuning.kernels.task_guided = false,
                "--deltanet-state" => {
                    o.tuning.kernels.deltanet_state_f32 = match value()?.as_str() {
                        "bf16" => false,
                        "f32" => true,
                        _ => return Err("--deltanet-state: bf16 or f32".into()),
                    }
                }
                "--saved-states" => match num(value()?)? {
                    0 => o.saved_states = false,
                    1 => o.saved_states = true,
                    _ => return Err("--saved-states: 0 or 1".into()),
                },
                "--snapshots" => o.snapshots = num(value()?)?,
                "--lanes" => o.lanes = num(value()?)?.max(1),
                "--pins" => o.pins = num(value()?)?,
                "--tune" => {
                    for kv in value()?.split(',') {
                        match kv.trim() {
                            "emb.weights=16" | "emb.weights=bf16" => o.emb_weights = Some(EmbWeights::Bf16),
                            "emb.weights=4" | "emb.weights=q4" => o.emb_weights = Some(EmbWeights::Q4),
                            "emb.q4grid=7" => o.emb_grid7 = true,
                            "emb.q4grid=8" => o.emb_grid7 = false,
                            other if other.starts_with("ple.ngram=") => o.tuning.ple_ngram = other["ple.ngram=".len()..].to_string(),
                            other if other.starts_with("qwen4.prefetch=") => o.tuning.kernels.qwen4_prefetch = other["qwen4.prefetch=".len()..].parse().map_err(|e| format!("qwen4.prefetch: {e}"))?,
                            other if other.starts_with("argmax.tasks=") => o.tuning.kernels.argmax_tasks = other["argmax.tasks=".len()..].parse().map_err(|e| format!("argmax.tasks: {e}"))?,
                            other if other.starts_with("moe.out_chunks=") => o.tuning.kernels.moe_out_chunks = other["moe.out_chunks=".len()..].parse().map_err(|e| format!("moe.out_chunks: {e}"))?,
                            "mtp.dec_cache=1" => o.tuning.kernels.mtp_dec_cache = true,
                            other if other.starts_with("mtp.inline=") => o.tuning.kernels.mtp_inline = other["mtp.inline=".len()..].parse().map_err(|e| format!("mtp.inline: {e}"))?,
                            other if other.starts_with("mtp.probe=") => o.tuning.kernels.mtp_probe = other["mtp.probe=".len()..].parse().map_err(|e| format!("mtp.probe: {e}"))?,
                            other if other.starts_with("mtp.reprobe=") => o.tuning.kernels.mtp_reprobe = other["mtp.reprobe=".len()..].parse().map_err(|e| format!("mtp.reprobe: {e}"))?,
                            other if other.starts_with("mtp.accept_min=") => o.tuning.kernels.mtp_accept_min = other["mtp.accept_min=".len()..].parse().map_err(|e| format!("mtp.accept_min: {e}"))?,
                            other if other.starts_with("mtp.max_temp=") => o.tuning.kernels.mtp_max_temp_milli = (other["mtp.max_temp=".len()..].parse::<f32>().map_err(|e| format!("mtp.max_temp: {e}"))? * 1000.0).round() as u32,
                            other if other.starts_with("quant.chunk=") => o.tuning.kernels.quant_chunk = other["quant.chunk=".len()..].parse().map_err(|e| format!("quant.chunk: {e}"))?,
                            "qwen4.simd=0" => o.tuning.kernels.qwen4_simd = false,
                            "qwen4.simd=1" => o.tuning.kernels.qwen4_simd = true,
                            "qwen4.fuse=0" => o.tuning.kernels.qwen4_fuse = false,
                            "qwen4.fuse=1" => o.tuning.kernels.qwen4_fuse = true,
                            "qsa.indexed=0" => o.tuning.kernels.qsa_indexed = false,
                            "qsa.indexed=1" => o.tuning.kernels.qsa_indexed = true,
                            "ple.pread=0" => o.tuning.kernels.ple_pread = false,
                            "ple.pread=1" => o.tuning.kernels.ple_pread = true,
                            "ple.jit=0" => o.tuning.kernels.ple_jit = false,
                            "ple.jit=1" => o.tuning.kernels.ple_jit = true,
                            "ple.read=mmap" => (o.tuning.kernels.ple_jit, o.tuning.kernels.ple_ram) = (true, false),
                            "ple.read=pread" => (o.tuning.kernels.ple_jit, o.tuning.kernels.ple_ram, o.tuning.kernels.ple_pread) = (false, false, true),
                            "ple.read=ram" => (o.tuning.kernels.ple_jit, o.tuning.kernels.ple_ram) = (true, true),
                            "qwen4.upmix=0" => o.tuning.kernels.qwen4_upmix = false,
                            "qwen4.upmix=1" => o.tuning.kernels.qwen4_upmix = true,
                            "qwen4.dec_fuse=0" => o.tuning.kernels.qwen4_dec_fuse = false,
                            "qwen4.act_quant=0" => o.tuning.kernels.qwen4_act_quant = false,
                            "qwen4.act_quant=1" => o.tuning.kernels.qwen4_act_quant = true,
                            "qwen4.norm_quant=0" => o.tuning.kernels.qwen4_norm_quant = false,
                            "qwen4.norm_quant=1" => o.tuning.kernels.qwen4_norm_quant = true,
                            "qsa.group=0" => o.tuning.kernels.qsa_group = false,
                            "qsa.group=1" => o.tuning.kernels.qsa_group = true,
                            "qsa.quant=0" => o.tuning.kernels.qsa_quant = false,
                            "qsa.quant=1" => o.tuning.kernels.qsa_quant = true,
                            "mtp.sample=0" => o.tuning.kernels.mtp_sample = false,
                            "mtp.sample=1" => o.tuning.kernels.mtp_sample = true,
                            "moe.slots_fuse=0" => o.tuning.kernels.moe_slots_fuse = false,
                            "moe.slots_fuse=1" => o.tuning.kernels.moe_slots_fuse = true,
                            "proj.fuse_bf16=0" => o.tuning.kernels.x86_fuse_bf16 = false,
                            "proj.fuse_bf16=1" => o.tuning.kernels.x86_fuse_bf16 = true,
                            "proj.fuse_rows=0" => o.tuning.kernels.x86_fuse_rows = false,
                            "proj.fuse_rows=1" => o.tuning.kernels.x86_fuse_rows = true,
                            "proj.fuse=0" => o.tuning.kernels.x86_fuse = false,
                            "proj.fuse=1" => o.tuning.kernels.x86_fuse = true,
                            "qwen4.dec_fuse=1" => o.tuning.kernels.qwen4_dec_fuse = true,
                            "qwen4.dec_upmix=0" => o.tuning.kernels.qwen4_dec_upmix = false,
                            "qwen4.dec_upmix=1" => o.tuning.kernels.qwen4_dec_upmix = true,
                            "qwen4.inject_q4=0" => o.tuning.kernels.qwen4_inject_q4 = false,
                            "qwen4.inject_q4=1" => o.tuning.kernels.qwen4_inject_q4 = true,
                            "moe.route_split=0" => o.tuning.kernels.moe_route_split = false,
                            "moe.route_split=1" => o.tuning.kernels.moe_route_split = true,
                            "mtp.moe_slots=0" => o.tuning.kernels.moe_slot_rows = false,
                            "mtp.moe_slots=1" => o.tuning.kernels.moe_slot_rows = true,
                            other if other.starts_with("mtp.draft=") => o.tuning.kernels.mtp_draft = other["mtp.draft=".len()..].parse().map_err(|e| format!("--tune {other}: {e}"))?,
                            other if other.starts_with("mtp.vocab=") => o.tuning.kernels.mtp_vocab = other["mtp.vocab=".len()..].parse().map_err(|e| format!("--tune {other}: {e}"))?,
                            other if other.starts_with("gemm.band=") => (o.tuning.kernels.gemm_band, o.tuning.kernels.gemm_band_explicit) = (other["gemm.band=".len()..].parse().map_err(|e| format!("--tune {other}: {e}"))?, true),
                            other if other.starts_with("qwen4.band=") => o.tuning.kernels.qwen4_band = other["qwen4.band=".len()..].parse().map_err(|e| format!("--tune {other}: {e}"))?,
                            other if other.starts_with("mtp.min=") => o.tuning.kernels.mtp_min = other["mtp.min=".len()..].parse().map_err(|e| format!("--tune {other}: {e}"))?,
                            "q4.scale16=0" => o.tuning.kernels.q4_scale16 = 0,
                            "q4.scale16=1" => o.tuning.kernels.q4_scale16 = 1,
                            "q4.scale16=2" => o.tuning.kernels.q4_scale16 = 2,
                            other => return Err(format!("--tune {other}: this engine takes emb.weights=16|4, emb.q4grid=8|7, ple.ngram=auto|bf16|int8|PATH, qwen4.simd=0|1, qwen4.fuse=0|1, qsa.indexed=0|1, ple.pread=0|1, ple.jit=0|1, ple.read=mmap|pread|ram, qwen4.upmix=0|1, qwen4.inject_q4=0|1, moe.route_split=0|1, mtp.draft=N, mtp.vocab=N, mtp.moe_slots=0|1, mtp.min=N, q4.scale16=0|1|2, gemm.band=ROWS, qwen4.band=ROWS")),
                        }
                    }
                }
                _ => return Ok(false),
            }
            Ok(true)
        },
        |_| Ok(engine.take().unwrap()),
    );
}
