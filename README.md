# herbert-jit-q4

LLM inference on the CPU. The weights are quantized to 4 bits (`Q4_0`) when the model loads, from the original Hugging Face safetensors; every compute kernel is emitted at run time (x86-64 with AVX-512 or AVX2, AArch64 with NEON, RISC-V with RVV). The server speaks llama-server's HTTP API, which includes OpenAI's `/v1/chat/completions`.

This repository holds everything needed to build it and to reproduce the published numbers:

- the engine (the crate at the root: `src/`, `crates/a64` and `crates/rv` for the AArch64 and RISC-V emitters);
- `herbert-chat/`: chat templates, answer parsing (content, thinking, tool calls), sampler, detokenization;
- `herbert-serve/`: the HTTP server;
- `bench/`: the benchmark scripts, the raw results and the predictions written before measuring (`bench/README.md`).

One Cargo workspace, one `Cargo.lock`. It builds alone after a clone, with Rust stable and the system's linker.

## Quick start

```sh
git clone https://github.com/xigh/herbert-jit-q4 && cd herbert-jit-q4
cargo build --release --locked --features serve
```

The binaries are in `target/release/`: `herbert-jit-llama-serve` (the server), `herbert-jit-chat` (a command-line chat), `herbert-jit-stream` (x86-64 Linux: the memory bandwidth, STREAM's kernels emitted), `herbert-qwen4-ngramq` and `herbert-qwen4-ngram8` (Qwen4's n-gram table converted once, [below](#qwen4-35b-a3b)), `herbert-jit-ids` and `herbert-jit-ppl` (greedy top-5 for given token ids, and perplexity, to compare with a reference). None downloads anything (no TLS in the build), and no C code is compiled. Rust still links through the system's toolchain, which rustup does not install: on a bare Linux, `cargo build` stops on ``linker `cc` not found`` until it is there (`build-essential` on Debian and Ubuntu, `gcc` elsewhere); on macOS the command line tools (`xcode-select --install`); on Windows, Visual Studio's Build Tools ("Desktop development with C++").

Download a model with Hugging Face's own tool, `hf` (the `huggingface_hub` package), into its standard cache (`~/.cache/huggingface/hub`, or `$HF_HOME/hub`, or `$HF_HUB_CACHE`). Install it in a Python environment of its own, either with Python's `venv`:

```sh
python3 -m venv ~/.venvs/hf
~/.venvs/hf/bin/pip install -U huggingface_hub
export PATH="$HOME/.venvs/hf/bin:$PATH"    # Windows: %USERPROFILE%\.venvs\hf\Scripts
```

or with [uv](https://docs.astral.sh/uv/), which also fetches a recent Python when the machine's is too old (`huggingface_hub` 2.x needs Python 3.10 or later):

```sh
uv tool install huggingface_hub    # puts `hf` in ~/.local/bin
```

Then download only the files the engine reads:

```sh
hf download Qwen/Qwen3.5-0.8B --include "*.json" --include "*.safetensors" --include "*.jinja" \
    --include "*.model" --include "merges.txt" --include "vocab.txt"
```

One pattern per `--include`: in `--include "*.json" "*.safetensors"`, `hf` takes the second pattern for a file name and then ignores the filter, so `config.json` and the tokenizer are not downloaded. The patterns leave out what the engine does not read (GGUF, `.bin`, ONNX weights) when the repository has it. Gated models (Gemma) need a token first: `hf auth login`. The binaries then take `org/name` (or `org/name@revision`) and find it in the cache, or a local model folder.

To free disk space, clean the cache with the same tool, one model at a time, never by deleting the cache folder: it is shared with every other program that uses Hugging Face (transformers, other engines), so its other models are not herbert's to remove.

```sh
hf cache ls --sort size                     # what is there, biggest first
hf cache ls --revisions                     # each downloaded version of each model, with its hash
hf cache rm model/Qwen/Qwen3.5-0.8B --dry-run   # what would go, without removing anything
hf cache rm model/Qwen/Qwen3.5-0.8B         # the whole model, after a confirmation
hf cache rm <revision hash>                 # one version only, the others stay
hf cache prune --dry-run                    # older versions no branch points to any more
hf cache prune
```

A service installed with `herbert-jit-llama-serve service install` keeps the absolute path of the snapshot it was given: remove that model, or that revision, only after `service uninstall`, or the service will no longer start.

Ask a question from the command line:

```sh
target/release/herbert-jit-chat Qwen/Qwen3.5-0.8B --q4 --no-think --max-tokens 64 --ask "What is the capital of France?"
```

Run the server (it listens on `127.0.0.1:8000` by default; `--host 0.0.0.0` opens it to the network):

```sh
target/release/herbert-jit-llama-serve Qwen/Qwen3.5-0.8B --q4
```

and ask it, from another terminal:

```sh
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

Routes: `/v1/chat/completions` (streamed or not, tools, thinking), `/completion` and `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/models`, `/tokenize`, `/apply-template`, `/props`, `/health`, `/models/load`, `/models/unload`.

One model per server is the form above. The three models of a RAG (chat, embeddings, reranking) also fit in one process, on one port, with `--model` once per model:

```sh
for m in google/gemma-4-E2B-it-qat-q4_0-unquantized google/embeddinggemma-2 BAAI/bge-reranker-v2-m3; do
  hf download $m --include "*.json" --include "*.safetensors" --include "*.jinja" \
      --include "*.model" --include "merges.txt" --include "vocab.txt"
done
target/release/herbert-jit-llama-serve --model google/gemma-4-E2B-it-qat-q4_0-unquantized --model google/embeddinggemma-2 --model BAAI/bge-reranker-v2-m3 --q4 --port 8000
```

```sh
curl -s http://127.0.0.1:8000/health        # "ok" once the three are loaded
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/embeddings -H 'Content-Type: application/json' -d '{"input":["What is the notice period?"]}'
curl -s http://127.0.0.1:8000/v1/rerank -H 'Content-Type: application/json' \
  -d '{"query":"What is the notice period?","documents":["The notice period is one month.","Paid leave is 2.5 days a month."]}'
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

Each request goes to the model that serves its route; [Several models in one process](#several-models-in-one-process) says what the models share, what is refused and what was measured.

Useful options: `--q4` (4-bit weights; without it the weights stay bf16), `--threads N` (default: the physical cores, or the performance cores), `--ctx N` (context, default 32768), `--port N`, `--alias NAME`, `--model M` (once per model, above), `--api-key-file F` (to face a network: every route but `/health` then asks `Authorization: Bearer <key>`, the key being F's first line, F readable by its owner only), `--repetition off|on|NGRAM,WINDOW,SHARE[,DIGITS]` (an answer that loops is stopped with `finish_reason` `repetition`; on by default, `12,768,0.55`), `--image-tokens N` (the soft tokens of an image: 70, 140, 280, 560 or 1120 for Gemma 4, 280 without the option). The header of `src/bin/herbert-jit-llama-serve.rs` lists them all.

## Qwen4-35B-A3B

Version 0.2.0 adds Qwen4-35B-A3B (`qwen4_moe`, `Qwen/Qwen4-35B-A3B` on Hugging Face) to the engine, on x86-64 only: AArch64 and RISC-V refuse the model at load ("this target has no Qwen4 kernels"). Its Qwen4 code is the one measured in the article [One level down #008](https://philippe-anel.fr/en/blog/2026/12/08/on-descend-8-qwen4-cpu/) on philippe-anel.fr; this tree merges it with what was added here after 0.1.0 (see [Known limits](#known-limits)).

What the engine runs, every kernel emitted at run time like the rest:

- **The four residual streams and their mixers**: where another model norms its one residual, each Qwen4 layer reads its four streams through a gated mixer (a norm per stream, low-rank projections, a gate per stream) and adds its output back into every stream through a gated injection; norms, mixes and injections are emitted kernels, fused with the projections around them where the bits stay the same (`src/jit/schedule/qwen4.rs`, `src/jit/arch/x86/execution/qwen4.rs`).
- **The PLE's n-gram table**: the table is 41 GB of bf16 in the checkpoint; `herbert-qwen4-ngramq` converts it once to 4-bit codes with a scale per block of 32 (`q4b32`, 11.5 GB), `herbert-qwen4-ngram8` to int8 with a scale per row. With a converted table, emitted kernels hash each token's n-grams, read their rows straight from the mapped file and dequantize them at the start of every block, the token history kept in a buffer they advance: no host code runs between two blocks. The bf16 shards of the checkpoint, used when no converted table is found, are still read on the host.
- **The QSA indexer**: beyond 2 051 positions, each layer's sparse attention selects the K/V rows it reads; the indexer projection and the attention over the selected rows are emitted kernels (`src/jit/arch/x86/execution/qsa.rs`), the selected rows read in place in the cache, the query heads of one K/V head in one call.
- **MTP**: the checkpoint's multi-token prediction layer drafts tokens that the model then verifies in one block of rows; the output is the same as without it. **Adaptive MTP**: the server times the drafts against the ordinary decode step while it answers and stops them when they are slower on average, never before the 64th token of an answer (`--tune mtp.min=N`).
- **Q4 scales on 16 bits**: under `--q4`, the scale of each group of 32 weights is stored on 16 bits when that is exact for the whole matrix (288 bytes instead of 320 for a group of 16 rows × 32 weights), and widened to the same f32 when it is read: the same bits, less memory to read at each token. On by default; `--tune q4.scale16=0` keeps f32 scales.

Convert the n-gram table once, into the model's directory, where the engine finds it on its own:

```sh
hf download Qwen/Qwen4-35B-A3B --local-dir ~/models/Qwen4-35B-A3B
MODEL=~/models/Qwen4-35B-A3B
target/release/herbert-qwen4-ngramq "$MODEL" --codec q4b32 --out "$MODEL/ngram_q4b32.bin"
```

Then start the server, with the MTP on:

```sh
target/release/herbert-jit-llama-serve "$MODEL" --q4 --ctx 8192 --tune mtp.draft=1,mtp.vocab=32768
```

The options that matter for this model, with their defaults:

- `--tune ple.ngram=auto|bf16|int8|PATH`: where the n-gram rows come from. `auto` (the default) takes `ngram_q4b32.bin`, else `ngram_int8.bin`, from the model's directory, the first one written from this checkpoint, else the bf16 shards; the load says which.
- `--tune ple.read=mmap|pread|ram`: how a converted n-gram table is read. `mmap` (the default): the emitted kernels read the mapped file. `pread`: the host reads the rows with `pread`. `ram`: the whole table copied at load into anonymous memory when it fits with a margin (the mapping otherwise, and the load says so). Measured on a Ryzen 9 9900X: the three within 1 % of each other with the table in the page cache; with the table evicted, `mmap` decodes 23 % faster than `pread`; `ram` adds the table's size to the process's memory.
- `--tune mtp.draft=N`: drafts of the MTP layer per verification; 0 by default (the layer is not even loaded). `mtp.vocab=N` draws the draft among the first N tokens of the vocabulary (0: all of it), which makes each draft cheaper without changing the output.
- `--tune mtp.min=N` (default 64), `mtp.probe=N` (default 32), `mtp.inline=M` (default 2: stop the drafts when their mean since the start is slower than the ordinary step; 0 turns the adaptation off), `mtp.max_temp=T` (no ceiling by default: the drafts are also used for sampled requests, a draft kept only when the sampler draws it).
- `--tune q4.scale16=0|1|2` (default 1), `--tune qsa.quant=0|1` (default 1: the indexer projection in the form of `--q4`, which changes the bits beyond 2 051 positions; 0 keeps it in bf16), `--tune qsa.indexed=0|1` and `qsa.group=0|1` (default 1, the same bits either way).
- `--prefill-pass N`: rows per prefill block; unless given, 2 048 for Qwen4 and 4 096 for Qwen3.5/3.6 mixtures of experts (`qwen3_5_moe`) since 0.2.0, 256 for the other models (1 024 for Gemma 4 26B-A4B).
- `--decode-workers N`: 8 by default on x86-64, for every model (the prefill keeps every thread).
- `--pins N` (default 4, Qwen models): the stable prefixes of the requests (tools and system prompt) kept with their K/V and recurrent states, apart from the conversations.

Measured on a Ryzen 9 9900X (12 threads, `--q4 --ctx 16384`, table `q4b32`, the defaults, without the MTP, 7 December 2026): 20.04 tokens/s of decode after a 1 184-token prompt with `ple.read=pread`, 23.5 GB resident; with the default `ple.read=mmap`, 20.05 tokens/s, and the table pages the process touched also count in its resident memory (about 2 GB more), the same physical memory as the page cache holds. The `q4b32` table gives the perplexity of the int8 one (7.0534 against 7.0526). The article has the other measurements, the method and the machines.

Also in this version, for every model: `reasoning_effort` is passed to the chat template (Qwen4's template reads it), and `think_temperature`, `think_top_p`, `think_top_k`, `think_min_p` set a sampling of their own for the thinking; `return_progress: true` on a streamed request sends llama-server's `prompt_progress` events during the prefill; the sampler's seed is mixed (splitmix64), so two neighbouring seeds no longer draw the same sample; `herbert-jit-ids` (greedy top-5 for given token ids, to compare with a reference) and `herbert-jit-ppl` (perplexity over a raw text, as `llama-perplexity` scores it) are built with the rest.

## Several models in one process

`herbert-jit-llama-serve` takes `--model M` several times and serves the models from one process, on one port: the three of a RAG instead of three servers. M is what the model of the one-model form is (a directory, or `org/name[@revision]` of Hugging Face already in the cache), or `NAME=M` to choose the name the API reports; a model given without `--model`, when there is one, is the first, and `--alias` names the first. The models load one after the other in the order given, each on a thread of its own.

| route | goes to |
|---|---|
| `/v1/chat/completions`, `/completion`, `/v1/completions` | the chat model |
| `/v1/embeddings` | the embedding model |
| `/v1/rerank` | the reranker |
| `/tokenize`, `/apply-template` | the chat model, or the model the request's `model` names |
| `/v1/models` | every loaded model |
| `/health` | `ok` once every model is loaded; before, 503 with `models` (ready, loading, queued, error) |
| `/props` | the chat model's, with `models` (name, state, routes) |
| `POST /models/load {"model": DIR, "alias": NAME}` | adds a model (`"add": false` replaces them all, as with one model) |
| `POST /models/unload {"model": NAME}` | unloads that one; without a name, all of them |

The role is told at the load (an embedding model gives vectors, a reranker a score, the rest chats). When several loaded models serve a route, the request's `model` chooses among them by name; a name the server does not hold (clients send `gpt-4o`) takes the first loaded model of the route, and a route no loaded model serves answers 400. With one model (the form of the quick start, or `--model` once) nothing changes: same routes, same answers, `/models/load` replacing the model.

What the models share:

- **The pool.** The engine has one worker pool per process (`--threads` workers) and it runs one computation at a time: two models never compute at the same moment, requests to different models interleave pass by pass (a prefill pass, a decoded token, a block of an encoder) on the same workers.
- **The options.** `--q4`, `--ctx`, `--threads` and the others apply to every model.
- **The kernel settings.** The emitters read one set of settings per process, and a model whose settings differ from the first one's is refused at its load, with the reason in `/health` and on stderr, the others still served. What does not go together: a chat model in bf16 beside encoders in Q4, which is what the command line gives without `--q4` or `--int8` (give one of them, or `--tune emb.weights=16` for bf16 everywhere); `--tune emb.weights=16` beside a `--q4` chat model; a Qwen3 embedding model or reranker beside a Gemma chat model. Those go in a process of their own. On AArch64 the encoders take their bf16 projections on Apple's AMX, so with several models the chat model takes it too (as `--amx` does; `HERBERT_ENCODER_AMX=0` leaves both on the vector kernel).

Measured on a Mac Studio M3 Ultra (macOS 26.5, 20 threads, `--q4`, 2026-12-03, a shared machine that was not idle, one run unless said otherwise), with Gemma 4 E2B, EmbeddingGemma 2 and bge-reranker-v2-m3; on x86-64 and on Linux the code is compiled, not run:

- **The same bytes as three servers.** The bodies of `/v1/embeddings` (one question, 242 extracts, one string) and of `/v1/rerank` (24 documents; 20 documents, top 3) from one process with the three models are, byte for byte, those of three processes of the 0.1.0 binary with one model each; the chat at temperature 0 gives the same text (two requests, one of them streamed). The same holds with the three routes called at the same time (5 rounds of 6 simultaneous requests, 30 bodies), and for every request answered while models load: 109 answers during the first load, then 150 while the reranker is unloaded and loaded again three times (the other answers are 503 "Loading model" and 400 "no loaded model serves /v1/rerank"; the server stays up).
- **One model: nothing changes.** The new binary with one model per process gives the same bytes, the same `/health` and `/v1/models`, and the same chat body but `id`, `created` and `timings` as 0.1.0; `/props` gains one field (`repetition_stop`). A sequence of 29 management requests (unload, load that replaces, errors) differs only by that field and by the `seconds` of the three 202 answers.
- **Other options.** The same bytes with `--int8`, with `--tune emb.weights=16` and with `--q4 --threads 8`. Without `--q4` or `--int8` the two encoders are refused beside the bf16 chat model, as said above. Two chat models (E2B and E4B) are chosen by `model`, each with the text it gives alone.
- **AMX on the chat model.** The first 20 candidates and their logits at every step (two requests, 80 and 64 steps, one after a prompt of 3 980 tokens) are the same files with and without `--amx`, in Q4 and in bf16, and from the chat model of the trio.
- **Load and memory** (3 interleaved rounds, medians). The three models are ready 5.9 s after the launch, against 6.1 s for three processes started one after the other. The process peaks at 6.2 GB of memory footprint, the chat model's own peak while it loads (8.3 GB summed over the three processes), and holds 12.0 GB resident once ready, the mapped checkpoints included (12.6 GB for the three).
- **The command of the quick start**, with the three names of Hugging Face read from the cache `hf download` filled (on port 8447, another server holding 8000 on that machine): ready in 5.4 s once the files are in the system's cache, the vectors are those of the local folders, the scores of the reranker are those of the 0.1.0 binary alone on the same snapshot, and four small RAG clients (Python, Node, Go, Rust) give the same answer as against three servers.

Limits: one request at a time per model, and one model computing at a time (a long chat answer and an embedding request share the workers pass by pass; the throughput of one under the load of the other is not measured); two chat models can be loaded and chosen by `model`, each with its own context in memory; the options are the same for every model (`--ctx` bounds the chat's context and caps an encoder's input); a model that fails to load leaves `/health` at 503 until `/models/unload {"model": NAME}` removes it (a server started with one model that fails to load exits instead, status 1, the reason on stderr); `/models/load` takes directories only; a server started with one model has that model's settings, so on AArch64 an encoder added later by `/models/load` beside a chat model is refused (start the server with every `--model`); a load takes longer while the other models answer requests (the same workers); on Linux the pool pins only the thread of the first model (not measured).

## Run it as a service

The server installs itself as a service of the system, started with the session (Linux, macOS) or the machine (Windows), restarted when it fails. `install` takes the server's own command line; a Hugging Face model must already be in the cache (`hf download` above), and the service gets the absolute path of its snapshot and of the binary.

```sh
target/release/herbert-jit-llama-serve service install Qwen/Qwen3.5-0.8B --q4
target/release/herbert-jit-llama-serve service status
target/release/herbert-jit-llama-serve service stop
target/release/herbert-jit-llama-serve service start
target/release/herbert-jit-llama-serve service uninstall
```

`--name NAME` (right after the action) names the service, `herbert-jit-q4` by default; one service per name.

- **Linux**: a systemd user unit, `~/.config/systemd/user/herbert-jit-q4.service`; its output goes to the journal (`journalctl --user -u herbert-jit-q4`). A user unit stops at the last logout unless `loginctl enable-linger $USER`. A unit to copy by hand is in `packaging/systemd/`.
- **macOS**: a LaunchAgent, `~/Library/LaunchAgents/herbert-jit-q4.plist`; its output in `~/Library/Logs/herbert-jit-q4.log`. A plist to copy by hand is in `packaging/launchd/`.
- **Windows**: a service of the service manager (automatic start, LocalSystem), from an elevated prompt; its output in `%ProgramData%\herbert-jit-q4\herbert-jit-q4.log`.

## Supported models

From the safetensors of Hugging Face (`config.json`, tokenizer, weights), in bf16 or with `--q4`:

- **Gemma 4**: E2B, E4B, 12B, 26B-A4B (mixture of experts), including the QAT `-unquantized` checkpoints; images (vision tower) and, for E2B and E4B, audio (`input_audio`).
- **Qwen3.5 and Qwen3.6** (`qwen3_5`, `qwen3_5_moe`: 0.8B to 9B, 35B-A3B), with their vision tower; **Qwen3-VL** mixture of experts (`qwen3_vl_moe`); Qwen3, Qwen3 MoE and Qwen2.5 text models.
- **LiquidAI LFM2 and LFM2.5** (`lfm2`, `lfm2_moe`: LFM2-8B-A1B, LFM2-24B-A2B), **LFM3** (`lfm3`, LFM3-1.7B) and LFM3-VL (images).
- **Qwen4-35B-A3B** (`qwen4_moe`), x86-64 only, since 0.2.0: see [Qwen4-35B-A3B](#qwen4-35b-a3b).
- **Encoders**, on `/v1/embeddings` and `/v1/rerank`: EmbeddingGemma 2 (text and images), BAAI/bge-m3, BAAI/bge-reranker-v2-m3 (XLM-RoBERTa), Qwen3 Embedding and Reranker.

Added since 0.1.0, with what was run of each (the Mac Studio M3 Ultra is the only machine this code ran on in this tree; on x86-64 it is compiled, not run):

- **LiquidAI LFM2.5-Embedding-350M** on `/v1/embeddings` and **LFM2.5-ColBERT-350M** on `/v1/rerank` (MaxSim), the bidirectional LFM2: x86-64 only (AVX2 or AVX-512). On AArch64 the load is refused with that reason (seen on the M3 Ultra); not run on x86-64 from this tree.
- **OVHcloud's Olala-v1.0-mini-7A1B** (`olala`), with `herbert-jit-chat` only (`--olala-ids FILE` for a prompt given as token ids), in bf16 or `--q4`; the server does not serve it. Its own forward in emitted kernels (`src/olala/`); the contract of the port is `OLALA.md` of [herbert-olala](https://github.com/xigh/herbert-olala), where the measurements of this model are. On the M3 Ultra, in bf16, with the reference's tokens fed after the prompt, the engine's first candidate is transformers' at 61 of 64 steps on one prompt and 63 of 64 on another; free generation follows the reference for 18 to 41 tokens, then differs.
- **Causal rerankers that carry a `1_LogitScore` module on a Qwen2 base** (mixedbread's mxbai-rerank-base-v2) and **Qwen3-VL-Embedding** (its text tower, text only): read by the code, not run for this release.
- **Apertus v1.1** (`apertus`, 0.5B, 1.5B and 4B Instruct): read and generated on x86-64 and AArch64 (xIELU, and Nemotron's squared ReLU and LayerNorm1P, are emitted for NEON too; RISC-V refuses them). The 0.5B's linear RoPE (`rope_scaling` `linear`, factor 1) is read as transformers reads it. The chat template is herbert-chat's, written from the checkpoint's `chat_template.jinja` and swiss-ai's linearisation for OpenAI messages and tools; the conformance bench sets it against the checkpoint's template byte for byte.
  With `--q4` the weights are 4-bit, as for every other model (`HERBERT_APERTUS_INT8=1` loads int8 instead); the load says which in a `[weights]` line. Measured on 2026-12-06 on a Ryzen 5 5500GT (AVX2, 6 threads), against transformers in bf16 over 2 × 1 020 positions (French, English): mean KL of 0.73 / 0.57 (0.5B), 0.51 / 0.40 (1.5B) and 0.32 / 0.28 (4B), within 2 % of llama.cpp's Q4_0 on the same tokens; decode at 89, 94 and 96 % of the memory bandwidth measured on that machine, prefill 13 to 15 times faster than decode.
- **Falcon3** (`llama`, 1B and 3B Instruct): told apart from the other `llama` checkpoints by its chat template. Its turn and tool markers (`<|assistant|>`, `<tool_call>`) are plain text, several tokens each; only `<|endoftext|>` is a token of its own. The answer is split on the decoded text (`herbert-chat/src/textmark.rs`): a JSON list of calls between `<tool_call>` and `</tool_call>` becomes `tool_calls`, anything else stays content. On a request with tools, Falcon3-1B writes another form than the one its template asks for, under transformers in bf16 as here (on a Ryzen 7 5700G, on the same prompts: none of 6 requests at temperature 0, none of 10 draws at 0.7), so its calls mostly come back as content.
- **Nemotron and Llama-architecture small models** (`nemotron`, `llama`): the engine reads them and generates on x86-64 and AArch64, but the output is not yet checked against transformers. Not run for this release.
- **Tool calls**: while the model writes a call, only the tokens that continue a valid call of the request's tools can be drawn (`"tool_constraint": false` in the request turns it off), and a call Gemma 4 writes as plain text, without its tokens, is recovered when it ends the turn. On the M3 Ultra, one request with one tool on Gemma 4 E2B gives the same call as 0.1.0.
- **Images of Gemma 4 E2B and E4B**: their soft tokens are now read causally on every layer, as transformers does (the 12B, 26B-A4B and 31B keep the rows of an image visible to one another); 0.1.0 read them as one block on E2B. One image on the M3 Ultra gives the same answer as 0.1.0; no accuracy measurement in `bench/`.

A mixture of experts prefills its rows grouped by expert (each expert one GEMM over its own rows; `--moe-row-prefill` goes one row at a time). Gemma 4 26B-A4B on the Ryzen 9 9900X, 12 threads, `--q4`: 436 prompt tokens in 1.14 s instead of 20.9 s row by row, the same 54 greedy tokens (a lab measurement whose logs are not in `bench/`).

On x86-64, grouped Qwen4 and Gemma4 prefill dispatches eight consecutive
expert grids in one execution node per projection. Set
`HERBERT_JIT_MOE_PREFILL=default` to restore one grid per expert.
`wave-4` and `wave-16` select other group sizes. `columns` assigns whole
expert weight column tiles to workers. These options use the same projections,
router and reduction. The decode regime keeps its existing schedule.


## Quantization

`--q4` quantizes the projections at load in groups of 32 weights with an f32 scale, activations in int8. The default grid is `Q4_0`'s (scale = signed max / −8, codes in [−8, 7], ggml's rule): at equal weights it gives llama.cpp's KL divergence (`bench/`). `--q4 --q4-grid7` keeps the older grid (scale = absmax / 7, codes in ±7), which has a higher KL; `--q4-grid8` is accepted and changes nothing.

### Experimental native Q4 layouts

For dense Qwen3.5, `hkld` and the Rust engine's `Tuning` expose compact BF16 scales, a nonuniform Q4 table, affine Q4 and Super8. These layouts keep INT8 activations. The ordinary `--q4` command still selects the original G32 format.

For a small check on a CPU that supports the table kernel, set `model` to a local
Qwen3.5-2B checkpoint with its safetensors and `tokenizer.json`. Use a Python
environment with `tokenizers` and `numpy` installed. This example scores 255
positions from one 512-token window of the bundled French corpus:

```sh
cargo build --locked --release -p hkld
mkdir -p run-table
python3 bench/quality/scripts/ids.py "$model" \
  bench/quality/corpus/fr-miserables-t1.txt 512 1 0 0 run-table/corpus.ids
target/release/hkld kld "$model" run-table/corpus.ids run-table/bf16.kld --threads 6
target/release/hkld kld "$model" run-table/corpus.ids run-table/g32.kld --threads 6 --q4
target/release/hkld kld "$model" run-table/corpus.ids run-table/table.kld --threads 6 --q4 --q4-table
python3 bench/quality/scripts/cmp.py run-table/bf16.kld run-table/g32.kld run-table/g32.json
python3 bench/quality/scripts/cmp.py run-table/bf16.kld run-table/table.kld run-table/table.json
```

Check the quantized run's loader log for `[q4-packed-table]` and record CPU features
alongside the two comparisons. On AVX2 hardware that also advertises AVX-VNNI,
export `HERBERT_NO_AVXVNNI=1` before the runs to exercise the AVX2 path.
Use more windows and a second corpus before drawing conclusions about quality.

With a compatible CPU, use `--q4-packed-bf16-scales` for compact G32. To mix formats, give it a `--q4-layout-projections` recipe made of exact checkpoint tensor names and layouts, separated by `+`. For example, `model.layers.0.mlp.down_proj.weight=table` selects the nonuniform table for that projection. `--q4-native-head-rows` accepts a JSON array of zero-based vocabulary row indices to pack in INT8. It uses compact G32 for the other head rows. Mixed layouts and mixed heads require AVX-512 VNNI or the AArch64 BF16 and DotProd path. A calibrated run can combine `--q4-search-sw` with `--q4-packed-importance` and a model-specific importance file.

### Article #009 · Qwen3.5-2B recipe

The results are discussed in [What four bits don't say](https://philippe-anel.fr/en/blog/2026/12/15/on-descend-9-quatre-bits/).

The published sidecars in [the Qwen3.5-2B recipe directory](bench/quality/recipes/qwen35-2b) are the calibration weights, projection layout and 31,040 sorted output-head row IDs used in the original campaign. The row selection metadata records the tokenizer and corpus hashes. To regenerate the row IDs from the original calibration text, run `python3 bench/quality/scripts/select-head-rows.py "$model/tokenizer.json" "$calibration" "$evaluation" head-rows.json --vocab 248320 --fraction 1/8 --mode frequency`. The rank is descending frequency with token ID as the tie-breaker. The supplied importance sidecar contains the original M2 calibration weights, separate from the evaluation corpus.

```sh
recipe=bench/quality/recipes/qwen35-2b
gzip -dc "$recipe/importance.json.gz" > importance.json
target/release/hkld kld "$model" "$ids" mixed.kld --threads 6 --chunks 96 \
  --q4 --q4-grid8 --q4-search-sw --q4-packed-importance importance.json \
  --q4-packed-bf16-scales --q4-layout-projections "$(cat "$recipe/table-projections.txt")" \
  --q4-native-head-rows "$recipe/head-rows.json"
```

The 96-window AVX-512 campaign for *What four bits don't say* used the development engine tree `936ffc155189db5b66f922f90edc2512735779bf`. The v0.3.0 port reproduces the table's exact target-token NLL on a 255-position AVX2 window. The full 96-window campaign and throughput have yet to be replayed on this release.

### HTTP server checks

The HTTP harness starts one server on loopback and sends three chat requests with caching disabled.
It stores the responses, the server's prefill and decode rates, the client request times and the
server process memory in `result.json`. Use a fresh output directory for each run.

```sh
cargo build --release --features serve --bin herbert-jit-llama-serve
python3 bench/http/measure.py --out run-herbert -- \
  target/release/herbert-jit-llama-serve "$model" --q4 --host 127.0.0.1 --port '{port}' --ctx 4096 --threads 6
python3 bench/http/measure.py --out run-llama -- \
  "$llama_server" -m "$gguf" --gpu-layers 0 --device none --parallel 1 \
  --host 127.0.0.1 --port '{port}' --ctx-size 4096 --threads 6
```

Record the model and GGUF revisions, the CPU affinity and the two binary hashes alongside the results.
The requests allow early end of generation. Compare the observed token counts alongside the rates.
Use `--stream` on both measurements to record the time to the first visible text. The default completion
budget is 64 tokens per request. Use `--tokens` on both runs to compare under a different budget.
The output includes the memory measurement scope. On Linux, `--include-children` samples the summed
resident memory of the server and its descendants. Shared pages can be counted in more than one process.

## Reproduce one line of the benchmark

The release compares herbert with llama.cpp `5676dfbe0` (v1.0.0 is `b1b770d90d`, 7 commits later without code changes) and ik_llama.cpp `7aa7e014` on Qwen3.6-35B-A3B in pure `Q4_0` (`bench/q4_0-pure/` makes the GGUF). One line: the Ryzen 9 9900X, 12 threads, a 217-token prompt, published at 377 tok/s prefill and 21.3 tok/s decode. Start the server on the model (`Qwen/Qwen3.6-35B-A3B` once `hf download` has put it in the cache, about 70 GB, or its local folder):

```sh
target/release/herbert-jit-llama-serve Qwen/Qwen3.6-35B-A3B --q4 --threads 12 --ctx 8192
```

then, once it answers `/health`:

```sh
WORDS=78 SUFFIX='' python3 bench/throughput/throughput.py http://127.0.0.1:8000 herbert-g8 res.json
```

Version 0.2.0 changed two defaults that this line depends on. The prefill block now depends on the model's architecture, on every target: 4 096 rows for Qwen3.5/3.6 MoE (`qwen3_5_moe`, so Qwen3.6-35B-A3B), 2 048 for Qwen4, 256 as before for the others; the sweep that chose these sizes was measured on a Ryzen 9 9900X. For Qwen4 the projections also run in bands of 64 rows (`--tune gemm.band=0` turns it off): the same bits, +4 % of prefill on the same machine. On x86-64 only, the decode takes 8 workers instead of the whole pool. Add `--prefill-pass 256 --decode-workers 12` to the server's command to start it with the defaults of 0.1.0.

It prints three repetitions with `prompt_per_second` (prefill) and `predicted_per_second` (decode). `bench/README.md` gives the whole protocol (six arms, one server at a time, nothing else running), the quality measurements (KL against transformers bf16) and the raw results.

## Environment variables

None is needed. `HERBERT_THREADS=N` sets the default worker count (`--threads` wins). The others serve measurement and comparison with a reference; a value of `0` or an empty one turns a switch off.

- Which kernel runs, on stderr: `HERBERT_JIT_PLAN=1` (every kernel compiled, and why a shape was declined), `HERBERT_ATTN_PLAN=1` (the attention of each prefill block), `HERBERT_VISION_PLAN=1` and `HERBERT_ENCODER_PLAN=1` (the attention of each layer of a vision tower or an encoder, at mount).
- Times: `HERBERT_PREFILL_PROFILE=1` (the prefill program's nodes, summed by operation), `HERBERT_VISION_PROFILE=1`, `HERBERT_AUDIO_PROFILE=1`, `HERBERT_ENCODER_PROFILE=1` (the same for the towers and encoders, x86-64), `HERBERT_VISION_TIMES`, `HERBERT_AUDIO_TIMES`, `HERBERT_ENCODER_TIMES` (one line per input); `HERBERT_PERF_MAP=1` writes `/tmp/perf-PID.map` so that `perf report` names the generated code.
- The control arm of a comparison: `HERBERT_NO_AVX512=1` (the AVX2 kernels on an AVX-512 CPU), `HERBERT_NO_BF16=1` (the widening kernels on an AArch64 CPU with BF16), `HERBERT_Q4_YMM=1` (the `ymm` Q4 kernel on an AVX-512 CPU), `HERBERT_Q4_AVX2_I32=1` (the AVX2 Q4 kernel's three-instruction step), `HERBERT_INT8_AVX2_SAT=1` (the former AVX2 int8 step, whose `vpmaddubsw` saturates), `HERBERT_Q4_ROWS=N` (rows of a Q4 tile), `HERBERT_SDPA_SV_TILE=N`, `HERBERT_VISION_SDPA_FORM=fused|split|chained`, `HERBERT_VISION_SDPA_QK=N`, `HERBERT_VISION_ATTN_ROWS=N`, `HERBERT_AUDIO_ATTN_ROWS=N`, `HERBERT_ENCODER_ATTN_ROWS=N` (0: the row kernel), `HERBERT_VISION_ATTN_CYCLIC=0`, `HERBERT_ENCODER_AMX=0`, `HERBERT_ENCODER_ALIGN=N`, `HERBERT_ENCODER_BATCH=N`, `HERBERT_ENCODER_PASS=N`, `HERBERT_ENCODER_TEAMS=0`, `HERBERT_HYBRID_WAIT=condvar|yield|ulock` (how an idle worker waits; `ulock` is a private macOS call).
- Against a reference, layer by layer: `HERBERT_VISION_PATCHES=FILE`, `HERBERT_VISION_PIXELS=FILE` (the tower's input read from a file), `HERBERT_VISION_SOFT=FILE`, `HERBERT_VISION_DEEPSTACK=FILE` (the tower's output read from a file, to test the language model alone), `HERBERT_VISION_DEPTH=N` (the first `N` layers of the tower), `HERBERT_JIT_FEATS=FILE`, `HERBERT_JIT_DEEPSTACK=FILE` (the tower's output written to a file, f32).
- XLM-R encoders (bge-m3): `HERBERT_XLMR_Q4_IMP=0|1|FILE` (the importance of each input column, which weights the choice of their Q4 scales: none, `MODEL/herbert/xlmr-q4-importance.safetensors`, or another file), `HERBERT_XLMR_Q4_IMP_STATS=1`.
- Tests: the speed measurements among the tests are `#[ignore]`d and run by hand (`q4_rows_speed`, `window_attn_speed`, `local_attention_timing`, `sdpa_bench`, `bench_sse42_vs_vnni_q4`, `q4_zmm_speed`, `q4_ymm_dot_speed`: `cargo test --release --lib NAME -- --ignored --nocapture`, the header of each says what it measures); `HERBERT_MODELS=DIR`, where the `#[ignore]`d tests of `herbert-chat` find the tokenizers and templates they need (`cargo test -p herbert-chat -- --ignored`).

## Known limits

- Accuracy (KL against transformers bf16) is measured on AVX-512 only. On AVX2, only the perplexity of Qwen3.6 (same as AVX-512 within 0.2 %, older grid); no KL on NEON yet.
- At equal format (`Q4_0`) the KL of herbert matches llama.cpp's; against Q4_K_M, which keeps some tensors in 6 or 8 bits, it is 1.4 to 3.8 times larger (LFM, Qwen).
- The vision of Gemma 4 26B-A4B and of Qwen3.6 is refused on AVX2 without AVX-512 ("N is not a multiple of 16", measured on Zen 3); not measured on AArch64. On AVX2, the large image of LFM3-VL is slow.
- The vision tower of Gemma 4 26B-A4B against transformers: median cosine 0.998, but isolated tokens fall to 0.22–0.40; the cause is not established.
- Images are decoded by the `image` crate (JPEG, PNG, WebP); its JPEG decoding differs slightly from the reference's.
- On AVX2, Qwen3.6 can end its answer at the first token on a long prompt (the end-of-sequence token wins by a small margin); `ignore_eos` is honored.
- Gemma 4 E2B prefills slower than llama.cpp; on macOS the decode drops at long context.
- Gemma 4 31B: its configuration is read and its template checked, but it has not been run on this engine.
- On Qwen3.6 in `Q4_0`, ik_llama.cpp decodes 2.7 to 8.7 % faster, and prefills long prompts faster: on the Ryzen 9 9900X at 6 125 tokens, +17 % without `-rtr` and +28 % with it; herbert is ahead on short prompts (`bench/results/2026-11-14-replays-grid8/`, medians of three).
- Gemma 4 26B-A4B in bf16 is at a KL of 0.10 from transformers bf16, against a bf16/f32 floor of 0.08; herbert against f32 is not measured.
- A "thought" marker after a tool call was seen once on another engine that shares `herbert-chat`; not checked on this one.
- macOS: a LaunchAgent cannot read a model on an external volume (it stays stuck at load, most likely the privacy permission of launchd on removable volumes); keep the model on the internal disk (`HF_HOME`).
- The Windows service was tested on Windows 11 x86-64 only.
- Since 0.1.0 the code that came after it (several models in one process, the additions listed under "Supported models", `--repetition`, `--api-key-file`) ran on one machine only, a Mac Studio M3 Ultra under macOS. On x86-64 (Linux and Windows) and on RISC-V it is compiled (`cargo check`), not run: the x86-64 attention kernels changed (every partial tile of a prefill now goes through a block kernel), and no x86-64 number of `bench/` was measured again.
- Several models in one process: see the limits of that section.
- Qwen4-35B-A3B runs on x86-64 only, and was measured on CPUs with AVX-512 (Zen 4, Zen 5) only. The code of 0.2.0 is the measured Qwen4 code merged with what was added to this repository after 0.1.0 (Apertus v1.1, Falcon3, the exact int8 product on AVX2 without VNNI); the merged tree was compiled (`cargo check`, x86-64 Linux and Windows, AArch64 macOS, RISC-V), not run.

## License

MIT (`LICENSE`). `third_party/arm-optimized-routines` (the algorithm, constants and tables of the vector `exp` and `log` the three emitters write, `src/jit/execution/math_data.rs`) keeps its own license, MIT OR Apache-2.0 WITH LLVM-exception, used under MIT: see its `LICENSE` and `SOURCE.json`.

## Experimental GPT-OSS-20B runner

The standalone MXFP4 runner requires x86-64 Linux with AVX-512F, BW and DQ. It reads a local GPT-OSS-20B checkpoint and tokenizer. The server keeps its existing model selection.

```sh
cargo build --locked --release --bin herbert-gpt-oss-jit
target/release/herbert-gpt-oss-jit "$GPT_OSS_DIR" 8 1,2,3 256 16
```

The arguments after the checkpoint are the thread count, comma-separated token IDs, context capacity and number of tokens to generate. Use `@prompt.txt` instead of IDs to tokenize a raw text file. To compare with the Vulkan runner, pass identical IDs and append a file name to each command for FP32 logits.

For controlled decode timing on models supported by `herbert-jit-ids`, use `--continuation-file FILE` to feed the same continuation after each prompt.
