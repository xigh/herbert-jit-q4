//! The knobs of the emitters and of the lowering, installed once per process.
//!
//! Every choice a campaign used to make through an environment variable is
//! a field here, with the value that is the measured default today. `main`
//! builds the struct (through `Tuning`), `Engine::load` installs it before
//! any kernel is compiled, and the emitters read it with [`knobs`]. Nothing in
//! the engine reads `std::env`.
//!
//! A knob is not a verdict: each one was kept because it was measured, and
//! the doc of each field says what it changes.

use crate::jit::emit::{NeonMac, NeonOptions, RvvOptions};
use crate::jit::ir::{ExpStrategy, SdpaForm};
use crate::jit::TilePolicy;
use std::sync::OnceLock;

/// The knobs of the emitters and of the lowering, one field per decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Knobs {
    // ── the pass and the GEMM ──────────────────────────────────────────
    /// Rows of one prefill pass. 256 keeps the activations of a pass in L2
    /// (6 MiB at 256 on the 4B); 2048 was −0.7 % of prefill for a larger footprint.
    pub prefill_pass: usize,
    /// `prefill_pass` given on the command line (`--prefill-pass`): the per-architecture default
    /// of `Engine::load` (Qwen4 2048, Qwen3.5/3.6 MoE 4096) does not replace it, 256 included.
    pub prefill_pass_explicit: bool,
    /// How the GEMM tile is chosen: the ISA default (8×48 zmm, 5×16 ymm), one
    /// tile pinned by hand, or the widest tile whose panel fits `l2_budget`.
    pub tile: TilePolicy,
    /// L2 bytes a column panel may occupy under `TilePolicy::PerShape`: three
    /// quarters of the 1 MiB Zen 5 L2.
    pub l2_budget: usize,
    /// Blocks of several rows (the prefill) run their projections on the
    /// target's matrix engine when it has one (AArch64 SME2 `bfmopa`), the
    /// activations packed once per input. No effect on x86-64.
    pub gemm_matrix: bool,
    /// Blocks of several rows run their projections on Apple's AMX
    /// (`arch/aarch64/gemm_amx.rs`), the activations packed by single `K`
    /// for thirty-two rows: with bf16 weights `matfp` bf16 → f32, the order
    /// and the arithmetic of the `bfmlal` vector kernel, hence its bits (M2 and
    /// later: the M1's unit has no bf16, its projections stay on the vector
    /// kernel); with `--f16`, on any Apple M, the bits of the `widen` kernel
    /// of `gemm_f16.rs` for every input (`fma32` f16 × f32, the activations
    /// in f32), or, under `--amx-a f16`, `matfp` f16 → f32 with the
    /// activations rounded to f16 (`NeonOptions::amx_a`).
    /// Takes precedence over SME2 for the projections only: on an M5 the
    /// decode GEMM (`bfdot`), the block attention and the chunked DeltaNet
    /// stay on their defaults. Ignored elsewhere. Off by default.
    pub gemm_amx: bool,
    /// The variants of the AArch64 vector GEMM (the decode, and the prefill
    /// without the matrix engine): the width of the decode tile, a prefetch,
    /// `bfmlal` in place of `bfdot`, two accumulator sets, `ld1` loads, the
    /// tail of the matrix path. Measured: at decode the kernel as
    /// first written already streams at the memory ceiling on the M5 and the
    /// M3 Ultra, no variant gains there; without a matrix engine the prefill
    /// is this kernel, compute-bound, and `bfmlal` (four per cycle against one
    /// `bfdot`) takes the 1 666-token prompt of the M3 Ultra from 141 to 246
    /// tokens/s — the default on a machine without SME2, with the bits of
    /// two fused multiply-adds per pair instead of the measured `bfdot`. On
    /// the matrix path, residue rows up to six run on the `bfdot` tail inside
    /// the SME task — by `bfdot` for one residue row (a 17-token prompt goes
    /// from 121 to 137 tokens/s on the M5, the same bits as the tile; `bfmlal`
    /// gives 123), and from two rows on SME2's `bfdot` into ZA (`SmeDot`, one
    /// instruction per row and pair for the four blocks of the tile, the
    /// tile's bits). `bfmlal` from two rows (a 20-token prompt: 167 padded,
    /// 155 by `bfdot`, 181 by `bfmlal`) was faster than the vector `bfdot` but
    /// not the tile's bits: which rows are residue depends on where a call
    /// ends, so a prompt fed in several calls gave other bits than one call
    /// (`Runner::block_align` 16). `SmeDot` replaced it (measured on the M5,
    /// arms interleaved, indicative under load).
    pub neon: NeonOptions,
    /// The variants of the RISC-V vector kernels (the GEMM reads them through
    /// its `KernelOptions`, the other RISC-V emitters from here).
    pub rvv: RvvOptions,
    // ── the attention (SDPA) ───────────────────────────────────────────
    /// One kernel for QK, softmax and SV (`Chained`), three calls (`Split`), or
    /// the scores kept in registers (`Fused`).
    pub sdpa_form: SdpaForm,
    /// The exponential of the softmax: emitted inline.
    pub sdpa_exp: ExpStrategy,
    /// Queries per prefill block, 0..=8; `0` = the decode kernel row by row.
    pub sdpa_rows: usize,
    /// 16-dimension blocks the SV pass accumulates together; `0` = the widest
    /// the registers allow.
    pub sdpa_dim_blocks: usize,
    /// Prefetch distance in K/V rows, for both kernels; `None` = the emitter's
    /// defaults (0 in prefill, 4 in decode).
    pub sdpa_prefetch: Option<usize>,
    /// Positions whose QK scores share one accumulator chain: `None` = 8, the
    /// measured default, withdrawn for the `Fused` form which refuses it. A
    /// value set here is imposed and its refusal propagates.
    pub sdpa_qk_group: Option<u8>,
    /// Queries sharing one load of `K` in the prefill group loop: `None` = 2,
    /// withdrawn when the shape has no register for it. A value set here is
    /// imposed and its refusal propagates.
    pub sdpa_qk_pair: Option<u8>,
    /// Spill every SV accumulator to L1 (the yardstick of "what an accumulator
    /// costs"): off by default, a measurement option.
    pub sdpa_sv_spill_all: bool,
    /// AArch64: the prefill attention by blocks of sixteen queries of one
    /// head, as two GEMMs on the micro-kernels of the projections — the
    /// scores `Q·Kᵀ` in f32, the softmax of the decode kernel row by row
    /// writing `P` in bf16, then `P·V` — on the matrix engine when the
    /// machine has one (`bfmopa`), on the vector kernel otherwise. The KV
    /// append then also writes, per KV head, `K` and `Vᵀ` in the R16 layout
    /// (as much memory again as the cache). Off: the decode kernel row by row.
    /// The bits change (`P` is rounded to bf16, the sums run in the order of
    /// the GEMM). Measured (interleaved, three repetitions), prefill in
    /// tokens/s: M5 (SME), 1 666 tokens 222.7 →
    /// 239.8, 6 609 tokens 172.1 → 228.4; M3 Ultra (vector `bfmlal`), 244.7 →
    /// 247.8 and 222.4 → 240.6; the same ids on both prompts. A 17-token
    /// prompt stays within the noise (M5 133.9 → 137.2 and 140.9 → 136.6,
    /// Ultra 145 → 133 on runs spread over 110–161) and its answer changes
    /// from the 9th to the 51st token. The default on AArch64.
    pub attn_block: bool,
    // ── the GatedDeltaNet mixer ────────────────────────────────────────
    /// Emit the recurrence with fused multiply-adds (measured at zero gain).
    pub deltanet_fma: bool,
    /// AArch64: the recurrence stores the state once per position (the
    /// first pass no longer writes the decayed state, the second recomputes
    /// it): the same bits, a quarter of the memory operations fewer.
    pub deltanet_store_once: bool,
    /// AArch64: the recurrence loads and stores its state by pairs of
    /// registers; the same bits.
    pub deltanet_pairs: bool,
    /// AArch64: `q · scale` computed once per position instead of once per
    /// slice of the value head; the same bits.
    pub deltanet_q_hoist: bool,
    /// AArch64: lanes per loop of the recurrence's first pass, 32 or 64; the
    /// same bits.
    pub deltanet_pass1_lanes: u8,
    /// AArch64: each value head cut into that many slices of independent
    /// columns, one task each (32 heads × split tasks); 1 = one task per head.
    /// The same bits.
    pub deltanet_vd_split: usize,
    /// AArch64 with SME2: the prefill recurrence by chunks of sixteen
    /// positions in the WY form (`deltanet_chunk.rs`); the bits change (other
    /// sums, other order). The chunks sit on multiples of sixteen absolute
    /// positions, a chunk a call covers in part runs on the head's carry
    /// (`deltanet_chunk::Carry`, in the recurrent state), so that a prompt
    /// fed in several calls gives the bits of one call; after a decode step,
    /// the rest of the open chunk on the sequential kernel. Refused without
    /// a matrix engine, where the sequential form stays.
    /// Measured on the M5 (interleaved, three repetitions),
    /// prefill in tokens/s: 1 666 tokens 241.7 → 279.3, 6 609 tokens 230.9 →
    /// 262.1, 17 tokens 139.1 → 142.7; the same ids on the long prompts, a
    /// 63-token answer diverging at its 57th. The default with SME2.
    pub deltanet_chunked: bool,
    /// The recurrent state kept in f32 between positions, never rounded (`--deltanet-state f32`,
    /// the control). Off (the default): the state is rounded to bf16, the engine's 16-bit format,
    /// as the K/V cache, each time it is stored for the next position (the sequential kernel, each
    /// position; the chunks of sixteen, each chunk's end). The output of a position is computed
    /// from the state before that rounding.
    pub deltanet_state_f32: bool,
    /// The recurrence over V heads on the whole team, or on the caller alone.
    pub deltanet_recurrence_team: bool,
    /// The causal conv over channel ranges on the whole team, or on the caller.
    pub deltanet_conv_team: bool,
    /// The gated norm over row ranges on the whole team, or on the caller.
    pub deltanet_norm_team: bool,
    // ── the team of the small nodes ────────────────────────────────────
    /// At decode (one row), the projections, the attention and the DeltaNet
    /// stages run on the whole team; `false` = one participant per node.
    pub decode_whole_team: bool,
    /// RMS norms and residual additions on the whole team, one task per row
    /// (measured: no gain at decode), instead of participant zero.
    pub elem_team: bool,
    /// The chain around the attention (head norms, RoPE, KV append, output gate)
    /// on the whole team instead of participant zero (measured: no gain).
    pub attn_chain_team: bool,
    /// The prefill attention (x86-64 block kernel) by tasks of one KV head and one chunk of rows,
    /// its `gqa` query heads in turn on the same participant
    /// ([`crate::jit::execution::abi::AttentionSpec::kv_task`]), instead of one task per query
    /// head.
    pub attn_kv_task: bool,
    /// Rows from which an elementwise kernel loops instead of unrolling its
    /// body: 4096 keeps the SwiGLU 9216 body out of the 94 KiB unrolled form.
    pub elem_loop_min: usize,
    /// Tasks of a node handed out dynamically, in chunks of
    /// `ceil(tasks / (participants · grain))` taken with one atomic add, so
    /// that a slower core (the E cores of an Apple M5) takes fewer; 0 = the
    /// static split of the plan. AArch64 only; the results do not change, the
    /// tasks of a node being independent. Measured on the M5, 6 workers,
    /// decode: 13.37 tokens/s static, 13.84 at 8, 13.55 at 16; prefill of 20
    /// rows 72 → 105 tokens/s.
    pub task_grain: usize,
    /// Guided chunks: the size of a chunk is recomputed at every grab as
    /// `max(task_chunk_min, remaining / (participants · grain))`, so the last
    /// chunks of a node shrink to one task and a slow core cannot hold the
    /// barrier with a large one. AArch64 only; the results do not change.
    /// Measured: M5, decode 15.09 → 15.16 tokens/s and the
    /// 1 666-token prefill 220 → 238; M3 Ultra at 16 or 20 threads, decode
    /// 27.0 → 22–26.7 and the long prefill 141 → 115–146 — the grabs of
    /// twenty threads across two dies cost more than the tail they trim.
    /// Measured again on the M5 at the later defaults (interleaved, three
    /// repetitions), prefill in tokens/s: 1 666 tokens
    /// 277.1 → 296.0, 6 609 tokens 262.1 → 277.9, 17 tokens 139.9 → 152.5,
    /// the decode within the noise. The default when the default pool mixes
    /// performance and efficiency cores (`cpu_detection::
    /// default_pool_includes_efficiency_cores`: the M5, not the M3 Ultra,
    /// whose pool is its performance cores).
    pub task_guided: bool,
    /// The smallest chunk a grab takes (static or guided).
    pub task_chunk_min: usize,
    /// The largest chunk a grab takes; 0 = no ceiling.
    pub task_chunk_max: usize,
    /// The ticket counter on its own 128-byte line instead of the line of
    /// the barrier counters, which the waiting participants poll. Measured on
    /// the M5 at decode: 15.09 → 15.21 tokens/s, the same bits. The default
    /// on AArch64.
    pub ticket_line: bool,
    /// x86-64: a node's tasks taken by ticket (`lock xadd`) in chunks of about `tasks /
    /// (participants · N)`, as [`Knobs::task_grain`] does on AArch64; 0 (the default) = the
    /// static split of the plan, the code of before.
    pub x86_task_grain: usize,
    /// x86-64 with [`Knobs::x86_task_grain`]: the chunk recomputed from the remaining tasks at
    /// every grab.
    pub x86_task_guided: bool,
    /// The projections of one input in one node (gate and up; q, k and v; at
    /// decode a, b, qkv and z of DeltaNet, written straight into the a|b row):
    /// one task space, one barrier, one ramp per group. AArch64; the results
    /// do not change. Measured at decode: M5 15.09 → 15.30 tokens/s, M3 Ultra
    /// 26.4 → 27.2. The default on AArch64; ignored on x86-64,
    /// whose target has no fused projection node.
    pub fuse_projections: bool,
    /// The argmax of the logits in that many slices on the team, then a
    /// serial merge, instead of one serial scan; 0 = the serial scan.
    /// AArch64; the result does not change. Measured on the M5 at decode with
    /// 16 slices: 15.09 → 15.23 tokens/s. The default on AArch64.
    pub argmax_tasks: usize,
    /// Qwen4's kernels of the residual streams (norm, activation, mix, injection) on 8 lanes (AVX2
    /// + FMA, x86-64): the same operations per value as the scalar bodies, hence the same bits
    /// (the exponential of `math::exp_body` on four f64 lanes, its table by `vpgatherqq`); the
    /// norm's f64 sums of squares of a row's streams interleaved, each in its order. `false` =
    /// the scalar bodies (`--tune qwen4.simd=0`). Ignored without AVX2 and FMA.
    pub qwen4_simd: bool,
    /// x86-64: the router of a block of rows of a mixture of experts in three nodes
    /// (`abi::RoutePart`: the rows' selections on the team, the experts' rows counted and
    /// every `(row, k)` placed on one task, the copies on the team) instead of one task; the
    /// same values and places. `false` = the one task (`--tune moe.route_split=0`).
    pub moe_route_split: bool,
    /// Qwen4, a block of several rows, with [`Knobs::qwen4_simd`]: an injection into the streams
    /// followed by a mixer of the streams runs with its norm in one node
    /// (`Qwen4Rows::InjectNorm`, one task per row, the streams still in L1 for the norm); the
    /// same operations. `false` = two nodes (`--tune qwen4.fuse=0`).
    pub qwen4_fuse: bool,
    /// Qwen4's sparse attention of a block's rows (beyond 2 051 positions, x86-64 AVX-512): the
    /// decode head reads the selected K/V rows in the cache by index (`emit_sdpa_indexed`)
    /// instead of their copy into the participant's scratch; the same bits. `false` = the copy
    /// (`--tune qsa.indexed=0`).
    pub qsa_indexed: bool,
    /// With [`Knobs::qsa_indexed`]: a sparse row's query heads of one K/V head in one call of a
    /// grouped head (`emit_sdpa_indexed_grouped`: QK by groups of positions then each head, SV
    /// by chunks of 16 positions with the accumulators kept in the frame), every selected row
    /// read once for the group; the same bits. On by default: Ryzen 9 9900X, Qwen4, prefill
    /// 346.4 → 355.3 tokens/s at 4 000 tokens (+2.6 %), 337.4 → 354.2 at 8 000 (+5.0 %), the
    /// same ids and top-5. `--tune qsa.group=0|1`.
    pub qsa_group: bool,
    /// Qwen4's int8 n-gram rows read by `pread` on the file instead of through its mapping
    /// (`jit::qwen4`, host side): the same bytes, no page fault on the 20 GB mapping. `--tune
    /// ple.pread=0|1`.
    pub ple_pread: bool,
    /// Qwen4's n-gram rows of a Q4 or int8 table hashed, read from the mapping and dequantised by
    /// emitted kernels at the start of every block (`arch::x86::execution::ngram`), the token
    /// history in a buffer they advance: no host code between two blocks. `false`: the host
    /// path (`jit::qwen4::Ngram::feed_rows`). The bf16 shards stay on the host. `--tune
    /// ple.jit=0|1`.
    pub ple_jit: bool,
    /// With [`Knobs::ple_jit`]: the whole table read at load into an anonymous buffer (huge pages
    /// advised) when the memory available holds it with a margin, the emitted gather reading
    /// there (no file I/O at run time); the mapping otherwise (said). `--tune
    /// ple.read=mmap|pread|ram` sets this and [`Knobs::ple_jit`] (`pread`: the host path); the
    /// default is `mmap` (Ryzen 9 9900X, 2026-12-08: prefill +0.4 % at 1 184 tokens, +0.9 % at
    /// 4 000, decode equal; cold table +10 % prefill, +23 % decode at 1 184; no memory cost;
    /// `ram` +10.7 GiB Rss for the same speed warm).
    pub ple_ram: bool,
    /// Qwen4, a block of several rows, with [`Knobs::qwen4_simd`] and an int8/Q4 `up`: the `up`
    /// projection of a mixer of the streams with the mix in its epilogue (`qwen4::up_mix`: the
    /// projection's micro-kernels into a scratch in L1, then the mix), the f32 `up` (8 MB a
    /// block of 256 rows) never written; the same bits. `--tune qwen4.upmix=0|1`.
    pub qwen4_upmix: bool,
    /// Qwen4's decode (one row), with [`Knobs::qwen4_simd`]: the injection into the streams and
    /// the norm of the next mixer of the streams in one node, one task per stream
    /// (`Qwen4Rows::InjectNormStream`); the same bits. `--tune qwen4.dec_fuse=0|1`.
    pub qwen4_dec_fuse: bool,
    /// x86-64, a block of one row (the decode): the f32 projections of one input in one node
    /// (`bf16::multi_tile_selector`: each part's own tile selector, its column tiles after the
    /// previous part's, the bf16 parts first), when their tiles share their height; the same
    /// bits. Qwen4's `down` and `inject`, the PLE's `key` and `value`, a DeltaNet's projections.
    /// `--tune proj.fuse=0|1`.
    pub x86_fuse: bool,
    /// [`Knobs::x86_fuse`] on a block of several rows (the prefill): measured slower (−4 % at 1
    /// 184 tokens, Ryzen 9 9900X, 2026-12-06), off by default. `--tune proj.fuse_rows=0|1`.
    pub x86_fuse_rows: bool,
    /// x86-64, the decode: the bf16-output projections of one input in one node
    /// (`bf16::multi_tile_selector`, up to sixteen: the router's sixteen blocks of sixteen
    /// experts, Q/K/V, a shared expert's gate and up, …) instead of one node each; the same
    /// bits. `--tune proj.fuse_bf16=0|1`.
    pub x86_fuse_bf16: bool,
    /// x86-64, one row (the decode): the int8 quantization of a projection's input in chunks of
    /// about this many values, one task each (`int8::quantize_chunks`; groups of 32 are
    /// independent: the same bytes); 0 = one task a row. `--tune quant.chunk=N`.
    pub quant_chunk: usize,
    /// Qwen4's decode, with [`Knobs::x86_fuse`]: the node of a mixer's `down` (and `inject`) also
    /// prefetches the mixer's `up` weights on this many tasks of its own
    /// (`bf16::multi_tile_selector`); nothing written, the same bits. 0 = none. `--tune
    /// qwen4.prefetch=N`.
    pub qwen4_prefetch: usize,
    /// Qwen4's QSA indexer projection in the int8 / Q4 form of `--int8` / `--q4` instead of bf16:
    /// **changes the bits beyond 2 051 positions** (the indexer selects nothing below: the
    /// same bits there). On by default (chosen 2026-12-07): Ryzen 9 9900X,
    /// wikitext-2 windows of 4 096, ΔNLL −0.0044 ± 0.0017 nat/token against bf16 (4 windows),
    /// decode +0.9 % at 1 184 tokens. `--tune qsa.quant=0` for the bf16 indexer.
    pub qsa_quant: bool,
    /// Qwen4, with [`Knobs::qwen4_fuse`] / [`Knobs::qwen4_dec_fuse`]: the fused injection and norm
    /// also writes the int8 activations of the mixer's `down` (`int8::emit_groups` on the
    /// normed values it just wrote), the quantization node dropped; the same bytes. `--tune
    /// qwen4.norm_quant=0|1`.
    pub qwen4_norm_quant: bool,
    /// Qwen4's decode: the mixer's activation also writes the int8 activations of its `up`
    /// (`qwen4::hc_act_quant`), the quantization node dropped; the same bytes. `--tune
    /// qwen4.act_quant=0|1`.
    pub qwen4_act_quant: bool,
    /// x86-64, the decode: the end of a `qwen3_5_moe` expert block (`moe-qwen-out`, the weighted
    /// sum, the shared expert's gate, the residual) split into this many tasks (each computes
    /// the gate, then its part of the row; the same bits); 1 = one task. Qwen3.5/3.6 and
    /// Qwen4. `--tune moe.out_chunks=N`.
    pub moe_out_chunks: usize,
    /// x86-64, the decode of a mixture of experts by slots: the `top_k` slots' gate-up projections
    /// in one node and their down projections in another (`bf16::multi_tile_selector`, each
    /// slot's own tile selector; the router writes the weight of each slot's call as before),
    /// instead of one node per slot; the same bits. `--tune moe.slots_fuse=0|1`.
    pub moe_slots_fuse: bool,
    /// Qwen4's MTP behind the server: a request at temperature > 0 verified by blocks with the
    /// drafts too (the sampler called once per kept token, a draft kept when the sampler draws
    /// it: the same tokens as without); `false` = one token at a time. `--tune
    /// mtp.sample=0|1`.
    pub mtp_sample: bool,
    /// Qwen4's MTP behind the server, a sampled request (`mtp_sample`): only at a temperature up
    /// to this one (above, the one-token drafts are drawn too rarely to pay for the
    /// verification of two rows), in thousandths (`u32::MAX`: no ceiling). `--tune
    /// mtp.max_temp=T` (T a temperature, e.g. 0.7). No ceiling by default (chosen
    /// 2026-12-07: active at every temperature): Ryzen 9 9900X, 5 kinds × French and English, T =
    /// 0.3 to 1.0, code and tool calls +11 to +29 %, free writing −2 to −16 % (English) above
    /// 0.
    pub mtp_max_temp_milli: u32,
    /// Qwen4's MTP, adaptive by measured time: 32 by default with [`Knobs::mtp_inline`] 2
    /// (chosen 2026-12-07, from a sweep on a Ryzen 9 9900X), the server and herbert-jit-ids; 0 =
    /// off. Without `mtp_inline`, behind the server only (0 = off): the first this many tokens
    /// of a request with the drafts, then 8 one at a time; the faster mode for the next
    /// [`Knobs::mtp_reprobe`] tokens (all of them with 0), then measured again. The same
    /// tokens. `--tune mtp.probe=N`.
    pub mtp_probe: usize,
    /// See [`Knobs::mtp_probe`]: tokens between two probes, 0 = none (the decision holds for the
    /// request). `--tune mtp.reprobe=K`.
    pub mtp_reprobe: usize,
    /// With [`Knobs::mtp_probe`]: decide by the acceptance of the probe's drafts (keep the drafts
    /// when at least this percentage) instead of the measured times; 0 = by time. `--tune
    /// mtp.accept_min=P`.
    pub mtp_accept_min: usize,
    /// With [`Knobs::mtp_probe`]: the ordinary decode step timed once (the first probe of the
    /// server), then kept, so later probes decode nothing without the drafts (no switch, the
    /// MTP layer's cache stays whole). `--tune mtp.dec_cache=1`.
    pub mtp_dec_cache: bool,
    /// With [`Knobs::mtp_probe`] and the ordinary step known (timed by the server's first probe):
    /// the drafts in one segment, timed every `mtp_probe` tokens, stopped when slower (no
    /// restart while they win): 1 = the last window slower, 2 = the mean since the segment's
    /// start slower (the default), 3 = two windows in a row slower. 0 = off. herbert-jit-ids
    /// times the ordinary step once from its first prompt (`Engine::set_mtp_decode_step`).
    /// `--tune mtp.inline=M`.
    pub mtp_inline: usize,
    /// Qwen4's decode (x86-64): this many extra tasks of the attention and of the DeltaNet
    /// recurrence prefetch the layer's MLP mixer of the streams (`lowering::mixer_prefetch`,
    /// `bf16::with_prefetch`); nothing written, the same bits. 0 = off. `--tune
    /// qwen4.prefetch_mixer=N`.
    pub qwen4_prefetch_mixer: usize,
    /// x86-64, the decode: a dense MLP's (a shared expert's) SwiGLU in this many tasks (1 = one
    /// task); the same bits. `--tune act.chunks=N`.
    pub act_chunks: usize,
    /// Qwen4's MTP (herbert-jit-ids' loop): when the drafts of the last 8 verifications were
    /// accepted less than this percentage, 16 tokens verified without drafts
    /// (`Engine::generate_mtp`); the same tokens. 0 = off. `--tune mtp.adapt=PERCENT`.
    pub mtp_adapt: usize,
    /// Under `--q4`, the int8 / Q4 projections of exactly this width kept in int8
    /// (`int8::q4_for`); 0 = none. Set by `--tune qsa.quant=8` to Qwen4's QSA indexer width
    /// (`(heads + 1) · dim`, 640: no other projection of the model has it). **Changes the
    /// bits** with `qsa.quant`.
    pub int8_n: usize,
    /// Qwen4's decode (one row), with [`Knobs::qwen4_simd`] and an int8/Q4 `up`: `up` with the mix
    /// in its epilogue (`qwen4::up_mix`, as [`Knobs::qwen4_upmix`] for a block); the same
    /// bits. `--tune qwen4.dec_upmix=0|1`.
    pub qwen4_dec_upmix: bool,
    /// Qwen4 under `--int8` / `--q4`: each mixer's `block_inject_weight` (16 rows, bf16 otherwise)
    /// quantized like the projections and put after `input_mix_weight_down`, one projection of
    /// `lowrank + 16` rows instead of two (its activations quantized too): **changes the
    /// bits** (off by default, `--tune qwen4.inject_q4=1`).
    pub qwen4_inject_q4: bool,
    /// Qwen4: drafts of the checkpoint's MTP layer per verification (self-speculative greedy
    /// decoding); 0 = off, the MTP layer not even loaded (`--tune
    /// mtp.draft=N`).
    pub mtp_draft: usize,
    /// A block of 2 to 8 rows (the MTP's verification): the experts of each row by slot as the
    /// decode runs them (a route per row, `rows · top_k` expert calls) instead of one GEMM per
    /// expert over the rows grouped by expert (256 nodes per layer, nearly all empty). `--tune
    /// mtp.moe_slots=0|1`.
    pub moe_slot_rows: bool,
    /// Qwen4's MTP: its draft chosen among the first `mtp_vocab` tokens only (the head's first
    /// rows, `--tune mtp.vocab=N`); 0 = the whole vocabulary. Changes the drafts, not the
    /// output (the verification keeps it).
    pub mtp_vocab: usize,
    /// x86-64 under `--q4` (grid of `Q4_0`): the scales of the Q4 groups on 16 bits
    /// (`int8::Q4_S16_GROUP_BYTES`, 288 bytes a group instead of 320; the same f32 loaded, the
    /// same bits), 1 = each group's scales after its codes, 2 = an R16 block's codes then its
    /// scales; 0 = f32 scales. A shape with a scale not exact on 16 bits keeps f32 ones.
    /// Default 1 (chosen 2026-12-07; Ryzen 9 9900X, Qwen4, 3 rounds, ids identical to f32
    /// scales: decode 18.66 → 20.04 tok/s at 1 184 tokens, Rss 26.16 → 23.46 GB). `--tune
    /// q4.scale16=0|1|2`.
    pub q4_scale16: u8,
    /// Qwen4's adaptive MTP ([`Knobs::mtp_inline`]): the drafts never stopped before this many
    /// tokens of a request (the window and the mean still measured from the start); 0 = from
    /// the first check. Chosen 2026-12-07. The
    /// same tokens. `--tune mtp.min=N`.
    pub mtp_min: usize,
    /// x86-64, the projections' traversal (`bf16::tile_selector`, `qwen4::up_mix`): the tasks in
    /// bands of this many rows, each band every column tile by its row tiles (the band's
    /// activations reused across the columns, its outputs written row by row), instead of
    /// every column tile over all the rows; the same kernels on the same tiles, the same bits.
    /// 0 = off (columns outer). `--tune gemm.band=ROWS`. 0 by default; `Engine::load` sets 64 for
    /// Qwen4 unless [`Knobs::gemm_band_explicit`].
    pub gemm_band: usize,
    /// `gemm_band` given on the command line: the per-architecture default of `Engine::load` does
    /// not replace it.
    pub gemm_band_explicit: bool,
    /// Qwen4's prefill (x86-64): each mixer of the streams in one node whose task is a band of
    /// this many rows (`x86::execution::qwen4::mixer_band`: injection and norm, `down`,
    /// activation, `up` and the mix on the band, the same kernels, the same bits); 0 = one
    /// node per step. `--tune qwen4.band=ROWS`.
    pub qwen4_band: usize,
}

/// [`Knobs::qwen4_inject_q4`] in force: asked, with the int8 / Q4 projections.
pub fn qwen4_inject_q4() -> bool {
    knobs().qwen4_inject_q4 && knobs().neon.w_int8
}

/// [`Knobs::qwen4_simd`] in force: asked, on x86-64, with AVX2 and FMA.
pub fn qwen4_simd() -> bool {
    cfg!(target_arch = "x86_64")
        && knobs().qwen4_simd
        && crate::core::isa::feature("avx2")
        && crate::core::isa::feature("fma")
}

impl Default for Knobs {
    fn default() -> Self {
        // The AArch64 nodes and, without a matrix engine, the `bfmlal` vector kernel.
        let arm = cfg!(target_arch = "aarch64");
        #[cfg(target_arch = "aarch64")]
        let matrix = crate::jit::arch::aarch64::gemm_sme::available();
        #[cfg(not(target_arch = "aarch64"))]
        let matrix = false;
        Knobs {
            prefill_pass: crate::jit::schedule::PREFILL_PASS_DEFAULT,
            prefill_pass_explicit: false,
            tile: TilePolicy::Default_,
            l2_budget: crate::jit::L2_PANEL_BUDGET,
            gemm_matrix: true,
            gemm_amx: false,
            sdpa_form: SdpaForm::default(),
            sdpa_exp: ExpStrategy::default(),
            sdpa_rows: crate::jit::emit_sdpa::SDPA_PREFILL_MAX_ROWS,
            sdpa_dim_blocks: 0,
            sdpa_prefetch: None,
            sdpa_qk_group: None,
            sdpa_qk_pair: None,
            sdpa_sv_spill_all: false,
            attn_block: arm,
            deltanet_fma: false,
            deltanet_store_once: false,
            deltanet_pairs: false,
            deltanet_q_hoist: false,
            deltanet_pass1_lanes: 32,
            deltanet_vd_split: 1,
            deltanet_chunked: matrix,
            deltanet_state_f32: false,
            deltanet_recurrence_team: true,
            deltanet_conv_team: true,
            deltanet_norm_team: true,
            decode_whole_team: true,
            elem_team: false,
            attn_chain_team: false,
            attn_kv_task: false,
            elem_loop_min: crate::jit::emit_elem::LOOP_MIN_DIM,
            task_grain: 8,
            task_guided: arm
                && crate::core::cpu_detection::default_pool_includes_efficiency_cores(),
            task_chunk_min: 1,
            task_chunk_max: 0,
            ticket_line: arm,
            x86_task_grain: 0,
            x86_task_guided: false,
            fuse_projections: arm,
            argmax_tasks: if arm { 16 } else { 0 },
            qwen4_simd: true,
            moe_route_split: true,
            qwen4_fuse: true,
            qsa_indexed: true,
            qsa_group: true,
            ple_pread: true,
            ple_jit: true,
            ple_ram: false,
            qwen4_upmix: true,
            qwen4_dec_fuse: true,
            x86_fuse: true,
            x86_fuse_rows: false,
            x86_fuse_bf16: true,
            quant_chunk: 1024,
            qwen4_prefetch: 0,
            qsa_quant: true,
            qwen4_norm_quant: true,
            qwen4_act_quant: true,
            moe_out_chunks: 4,
            moe_slots_fuse: true,
            mtp_sample: true,
            mtp_max_temp_milli: u32::MAX,
            mtp_probe: 32,
            mtp_reprobe: 0,
            mtp_accept_min: 0,
            mtp_dec_cache: false,
            mtp_inline: 2,
            qwen4_prefetch_mixer: 0,
            act_chunks: 4,
            mtp_adapt: 0,
            int8_n: 0,
            qwen4_dec_upmix: true,
            qwen4_inject_q4: false,
            mtp_draft: 0,
            moe_slot_rows: true,
            mtp_vocab: 0,
            q4_scale16: 1,
            mtp_min: 64,
            gemm_band: 0,
            gemm_band_explicit: false,
            qwen4_band: 0,
            neon: NeonOptions {
                mac: if arm && !matrix {
                    NeonMac::BfMlal
                } else {
                    NeonMac::BfDot
                },
                tail_rows: 6,
                tail_mac: NeonMac::SmeDot,
                tail_bfdot_max: 1,
                ..NeonOptions::default()
            },
            rvv: RvvOptions::default(),
        }
    }
}

static KNOBS: OnceLock<Knobs> = OnceLock::new();

/// Installs the knobs for the life of the process. A second install with the
/// same values is accepted; different values are refused, because kernels
/// compiled under the first set are cached.
pub fn install(knobs: Knobs) -> Result<(), String> {
    let installed = KNOBS.get_or_init(|| knobs);
    if *installed == knobs {
        Ok(())
    } else {
        Err(
            "the kernel knobs were already installed with other values; one Engine per process"
                .to_string(),
        )
    }
}

/// The installed knobs, or the defaults when nothing was installed.
pub fn knobs() -> &'static Knobs {
    KNOBS.get_or_init(Knobs::default)
}
