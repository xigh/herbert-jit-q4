//! The call structures of the execution plan: the frame, the task grids, and
//! the `#[repr(C)]` records every kernel reads through its one pointer
//! argument. The lowering fills them; the x86 kernels consume them.

use super::math_data::Tables;
use super::ExecutionError;

// ── bf16 ──────────────────────────────────────────────────────────────────

/// Stable projection arguments. Input format and output width belong to the
/// compiled kernel; this context supplies only addresses and the current rows.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bf16Call {
    /// bf16 or f32 activations, matching the compiled input format.
    pub activations: *const u8,
    /// Existing R16 packed bf16 weights.
    pub weights: *const u16,
    /// bf16 or f32 output, matching the compiled output format.
    pub output: *mut u8,
    /// Inline rows when `row_count` is null.
    pub rows: usize,
    /// Optional rows produced by a preceding generated block node.
    pub row_count: *const usize,
}

/// Up to four projections of one input in one node: their tasks form one
/// index space, the column tiles of every part in order
/// ([`crate::jit::knobs::Knobs::fuse_projections`]).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bf16MultiCall {
    /// The calls of the parts; `count` of them are live (at most four on AArch64, sixteen on
    /// x86-64: the decode's expert slots, `Knobs::moe_slots_fuse`, the router's sixteen
    /// blocks, `Knobs::x86_fuse`).
    pub calls: [Bf16Call; 16],
    /// How many parts the node has.
    pub count: usize,
    /// x86-64 (`Knobs::x86_prefetch`): bytes at `prefetch` that the node's last tasks bring into
    /// the caches (the weights of a projection that follows), `prefetch_bytes` of them split
    /// among those tasks; 0 = none.
    pub prefetch: *const u8,
    /// The bytes at `prefetch`.
    pub prefetch_bytes: usize,
}

/// The packing of `A` for the matrix engine: `source` row-major `[rows, K]`
/// bf16, `dest` in blocks of sixteen rows by pairs of `K`. Rows past `rows` in
/// the last block repeat the last row: computed, never stored.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackCall {
    /// Row-major bf16 activations.
    pub source: *const u16,
    /// The packed blocks.
    pub dest: *mut u16,
    /// Current rows, produced by block preparation.
    pub rows: *const usize,
}

// ── kv ────────────────────────────────────────────────────────────────────

/// Cache geometry fixed at mount. The calling model validates the full call's
/// absolute position range and owns the buffers for this geometry.
#[derive(Clone, Copy, Debug)]
pub struct KvSpec {
    /// KV heads.
    pub heads: usize,
    /// bf16 elements per head.
    pub head_dim: usize,
    /// bf16 elements reserved per KV head.
    pub stride: usize,
    /// Positions reserved per KV head.
    pub capacity: usize,
    /// Maximum rows in one block.
    pub max_batch: usize,
    /// AArch64: the append also writes each position into the R16 copies of
    /// `KvCall::keys_r16` and `KvCall::values_r16` (the block attention,
    /// `Knobs::attn_block`). The x86 append refuses it.
    pub r16: bool,
}
impl KvSpec {
    pub(crate) fn validate(self) -> Result<(), ExecutionError> {
        let valid = self.heads > 0
            && self.head_dim > 0
            && self.max_batch > 0
            && self.capacity >= self.max_batch
            && self
                .capacity
                .checked_mul(self.head_dim)
                .is_some_and(|n| n <= self.stride)
            && self
                .heads
                .checked_mul(self.stride)
                .and_then(|n| n.checked_mul(2))
                .is_some_and(|n| n <= isize::MAX as usize)
            && self
                .heads
                .checked_mul(self.head_dim)
                .and_then(|n| n.checked_mul(2))
                .is_some_and(|n| n <= i32::MAX as usize)
            && self.stride <= i32::MAX as usize / 2
            // The R16 copies: whole blocks of sixteen positions and of sixteen dimensions.
            && (!self.r16 || (self.head_dim.is_multiple_of(16) && self.capacity.is_multiple_of(16)));
        if !valid {
            return Err(ExecutionError(
                "invalid generated KV reserve geometry".into(),
            ));
        }
        Ok(())
    }
}
/// Stable cache addresses. Rows and past are produced by block preparation.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvCall {
    /// Head-major keys.
    pub keys: *mut u16,
    /// Head-major values.
    pub values: *mut u16,
    /// Current block's token-major projected/normalized keys.
    pub input_keys: *const u16,
    /// Current block's token-major values.
    pub input_values: *const u16,
    /// Current rows.
    pub rows: *const usize,
    /// Absolute first position of this block.
    pub past: *const usize,
    /// Under `KvSpec::r16`, per KV head (`stride` elements apart): the keys
    /// in the R16 layout with the positions as columns
    /// (`[capacity/16 blocks][head_dim/2 pairs][16][2]`), and the values
    /// transposed in the R16 layout with the dimensions as columns
    /// (`[head_dim/16 blocks][capacity/2 pairs][16][2]`) — the weights of
    /// the two GEMMs of the block attention. Null otherwise.
    pub keys_r16: *mut u16,
    /// The values' R16 copy (`Vᵀ`), as above.
    pub values_r16: *mut u16,
}

// ── attention ─────────────────────────────────────────────────────────────

/// Immutable per-layer geometry, resolved at mount. All strides here are in bf16 elements.
#[derive(Clone, Copy, Debug)]
pub struct AttentionSpec {
    /// Query heads.
    pub heads: usize,
    /// Query heads per KV head.
    pub gqa: usize,
    /// Elements per head.
    pub head_dim: usize,
    /// Elements between query rows (can include the output gate).
    pub q_row: usize,
    /// Elements between query heads (can include the output gate).
    pub q_head: usize,
    /// Elements between output rows.
    pub out_row: usize,
    /// Enumerate the query heads of a KV head adjacently.
    pub grouped: bool,
    /// One task per (KV head, chunk of rows): the `gqa` query heads of the KV head run one after
    /// the other on the same participant, so that the keys and values the first one brought
    /// into its caches serve the others (`Knobs::attn_kv_task`, x86-64 prefill). The caller
    /// reserves `ceil(rows / chunk_rows) · heads / gqa` tasks.
    pub kv_task: bool,
    /// Sliding window: a row sees at most this many keys, the latest ones (itself included); 0 =
    /// every key. A causal layer's prefill takes the block kernel of the same window
    /// (`SdpaPrefillSpec::window`).
    pub window: usize,
    /// Every row sees the keys up to the end of its block (`past + rows`), from its own window's
    /// start: the soft tokens of an image see one another on a sliding layer, and the patches
    /// of the vision tower all see one another. The row kernel,
    /// or the block kernel without the causal mask (`SdpaPrefillSpec::full`: x86-64 with
    /// AVX-512 without a window, AArch64 with or without one).
    pub whole_block: bool,
    /// With `whole_block` and a `window`: the keys past the row it sees at most, `0` for every key
    /// to the end of the block. A bidirectional sliding window `|q − k| ≤ d` (EmbeddingGemma
    /// 2's sliding layers) is `window = d + 1`, `ahead = d`.
    pub ahead: usize,
    /// With `whole_block` and no `window`: the block holds several inputs end to end, and row `r`
    /// sees the keys of its own input only, `[AttentionCall::segments[2r],
    /// AttentionCall::segments[2r + 1])` (rows of the block). A block- kernel chunk whose rows
    /// straddle two inputs runs the row kernel.
    pub segments: bool,
}
/// Stable addresses and generated state for one attention operation. The caller
/// validates all buffer capacities before entry. Count/position pointers remain immutable during
/// the operation.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttentionCall {
    /// Query activations.
    pub q: *const u16,
    /// Head-major KV buffers.
    pub keys: *const u16,
    /// Head-major values.
    pub values: *const u16,
    /// Token-major output.
    pub output: *mut u16,
    /// Current block rows, generated by block preparation.
    pub rows: *const usize,
    /// Absolute position of the first query in this block.
    pub past: *const usize,
    /// bf16 elements per KV head.
    pub kv_stride: usize,
    /// Attention scale.
    pub scale: f32,
    /// Softmax sink (ignored when absent from the compiled shape).
    pub sink: f32,
    /// The R16 copies of `KvCall` (`kv_stride` elements per KV head), read
    /// by the AArch64 block attention; null without it.
    pub keys_r16: *const u16,
    /// The values' R16 copy (`Vᵀ`), as above.
    pub values_r16: *const u16,
    /// [`AttentionSpec::segments`]: per row of the block, the first and the end key of its input; null without it.
    pub segments: *const u32,
}

// ── frame ─────────────────────────────────────────────────────────────────

/// Stable storage owned by a mounted model. No Rust references to fields may
/// remain live while generated code writes the frame.
#[repr(C)]
#[derive(Debug)]
pub struct CallFrame {
    /// Pointer to the caller's token IDs for this call.
    pub tokens: *const u32,
    /// Number of token IDs in this call.
    pub total_tokens: usize,
    /// Absolute model position at the current block; initialized before launch.
    pub position: usize,
    /// Tokens completed in this call; initialized to zero before launch.
    pub processed: usize,
    /// Current block length, written by `begin_block`.
    pub rows: usize,
    /// First token of the current block, written by `begin_block`.
    pub token_cursor: *const u32,
    /// One if this is the last block, zero otherwise.
    pub last_block: usize,
    /// One to run the grids of the last block (`TaskGrid::last_block_only`: the final norm and the
    /// language head), zero to skip them: a prompt fed by pieces runs the head on its last
    /// piece only. Set before launch; the RISC-V `begin_block` does not read it (the head
    /// always runs there).
    pub head: usize,
    /// Preallocated task counters, one for each mounted `TaskGrid`.
    pub counts: *mut usize,
}
/// `ceil(block_rows / rows_per_task) * tasks_per_tile`, optionally only on the
/// final block. A grid with `rows_per_task == max_batch` describes one task per
/// block (or one head operation only on the final block).
#[derive(Clone, Copy, Debug)]
pub struct TaskGrid {
    /// Rows covered by one tile, e.g. GEMM MR or SDPA prefill rows.
    pub rows_per_task: usize,
    /// Tasks per row tile, e.g. number of column tiles or attention heads.
    pub tasks_per_tile: usize,
    /// Skip this grid before the last block, e.g. final norm and language head.
    pub last_block_only: bool,
}
impl TaskGrid {
    /// Validate the grid and compute its maximum task count at mount.
    pub fn capacity(self, max_batch: usize) -> Result<usize, ExecutionError> {
        if self.rows_per_task == 0 || max_batch == 0 {
            return Err(ExecutionError("empty generated block/grid geometry".into()));
        }
        max_batch
            .div_ceil(self.rows_per_task)
            .checked_mul(self.tasks_per_tile)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| ExecutionError("generated task grid capacity overflow".into()))
    }
}

// ── delta ─────────────────────────────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GateCall {
    pub ab: *const f32,
    pub a_log: *const f32,
    pub bias: *const u16,
    pub beta: *mut f32,
    pub decay: *mut f32,
    pub tables: *const Tables,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct InterleaveCall {
    pub a: *const f32,
    pub b: *const f32,
    pub output: *mut f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct L2Call {
    pub qkv: *mut f32,
    pub eps: f32,
}
/// The context of [`l2_gates`]: the [`L2Call`] of the row's Q and K heads,
/// then the [`GateCall`] of its gates, in one word-aligned block.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct L2GatesCall {
    pub l2: L2Call,
    pub gates: GateCall,
}
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub nk: usize,
    pub nv: usize,
    pub hkd: usize,
    pub hvd: usize,
    pub ck: usize,
}
impl Shape {
    pub fn key(self) -> usize {
        self.nk * self.hkd
    }
    pub fn value(self) -> usize {
        self.nv * self.hvd
    }
    pub fn conv(self) -> usize {
        2 * self.key() + self.value()
    }
    pub fn check(self) -> Result<(), ExecutionError> {
        if self.nk == 0
            || self.nv == 0
            || !self.nv.is_multiple_of(self.nk)
            || self.hkd == 0
            || self.hvd == 0
            || self.ck < 2
            || [self.nk, self.nv, self.hkd, self.hvd, self.ck]
                .iter()
                .any(|&n| n > 1 << 16)
            || self
                .conv()
                .checked_mul(self.ck)
                .is_none_or(|n| n > i32::MAX as usize / 4)
            || self
                .nv
                .checked_mul(self.hkd)
                .and_then(|n| n.checked_mul(self.hvd))
                .is_none_or(|n| n > i32::MAX as usize / 4)
        {
            return Err(ExecutionError("invalid generated DeltaNet geometry".into()));
        }
        Ok(())
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RecurrenceCall {
    pub state: *mut f32,
    pub output: *mut f32,
    pub qkv: *const f32,
    pub beta: *const f32,
    pub decay: *const f32,
    pub rows: *const usize,
    /// The absolute position of the block's first row (`CallFrame::position`).
    pub position: *const usize,
    /// One in the prefill program, zero in the decode one: an AArch64 traversal by chunks
    /// carries a partial chunk over in prefill and closes it at decode.
    pub prefill: usize,
    /// Mamba2: the skip `D`, `[num_v_heads]` f32, passed in place of the scale; null on the
    /// DeltaNet.
    pub d: *const f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ConvCall {
    pub data: *mut f32,
    pub weights: *const u16,
    pub state: *mut f32,
    pub rows: *const usize,
    pub tables: *const Tables,
    /// Mamba2: the conv's bias, `[conv_dim]` f32; null on the DeltaNet.
    pub bias: *const f32,
}
/// What LiquidAI's gated short convolution reads and writes (`lfm2`), per row of the block: `B`,
/// `C` and `x` (f32 projections, `width` each, rounded to bf16 by the kernel as the module's bf16
/// `in_proj` is), the conv's weights (bf16, tap-major by blocks of sixteen channels), its state
/// (the last `K` values of `bf16(B · x)` per channel, f32, tap-major by blocks of sixteen), the
/// output `bf16(C · bf16(conv))`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ShortConvCall {
    pub b: *const f32,
    pub c: *const f32,
    pub x: *const f32,
    pub weights: *const u16,
    pub state: *mut f32,
    pub output: *mut u16,
    pub rows: *const usize,
}
/// What the bidirectional short convolution reads and writes (LFM2 as an encoder,
/// `Lfm2BidirectionalModel`), per row of the block: `B`, `C`, `x` in f32 (`B` overwritten by `B ·
/// x`), the weights (bf16, tap-major by blocks of sixteen channels, as [`ShortConvCall`]), each
/// row's place in its input and that input's length (`bounds[2r]`, `bounds[2r + 1]`), the output
/// `bf16(C · conv)`. No state: the conv sees the rows of the block on both sides, zero past
/// either end of the row's input.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ShortConvBidirCall {
    pub b: *mut f32,
    pub c: *const f32,
    pub x: *const f32,
    pub weights: *const u16,
    pub bounds: *const u32,
    pub output: *mut u16,
    pub rows: *const usize,
}
/// What LFM3's gate per head reads and writes, per row of the block: the attention's output (`heads
/// · head_dim` bf16 a row, gated in place) and the gate's logits (`self_attn.gate_proj`, `heads`
/// bf16 a row).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct HeadGateCall {
    pub output: *mut u16,
    pub gate: *const u16,
    pub rows: *const usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NormCall {
    pub output: *mut f32,
    pub gate: *const f32,
    pub weights: *const u16,
    pub output_bf16: *mut u16,
    pub tables: *const Tables,
    pub eps: f32,
}

/// The most experts a token uses.
pub const MAX_TOP_K: usize = 8;

/// The router of a block in three nodes (`Knobs::moe_route_split`, x86-64), in place of the one
/// task of `moe_route_rows`: the same values, the same places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutePart {
    /// `(call, row)`: the row's selection, softmax and scale, its weights and experts
    /// (`weights_out`, `ids`).
    Select,
    /// `(call)`: the rows of each expert counted from `ids`, its calls and grids set, then the
    /// place of every `(row, k)` in order (`pos_out`), `total`.
    Place,
    /// `(call, row)`: the row copied to each of its places in `gathered`.
    Copy,
}

/// How a router turns the scores of a row into the weights of its `top_k` experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteRule {
    /// Gemma 4 (`Gemma4TextRouter`): the softmax of the `top_k` best scores times
    /// `per_expert_scale`, in f32; the slots best first.
    Gemma,
    /// Qwen (`Qwen3_5MoeTopKRouter`): the softmax over every expert, the `top_k` best (the lowest
    /// expert on a tie), divided by their sum when `norm` (`norm_topk_prob`), rounded to bf16;
    /// the slots in increasing expert order, the order in which the module adds the experts
    /// up. `per_expert_scale` is not read.
    Qwen {
        /// `norm_topk_prob`.
        norm: bool,
    },
    /// LiquidAI (`Lfm2MoeTopKRouter`): `s = bf16(σ(score))` per expert, the `top_k` best of `s +
    /// bias` (f32, the bias read from `per_expert_scale`; the lowest expert on a tie), their
    /// `s` divided by `bf16(bf16(Σs) + 1e-6)` when `norm` (the sum in f32 in the order of the
    /// choice), then times the scale of `scale_bits` unless it is one, each step rounded to
    /// bf16 as the module's bf16 tensors are; the slots in increasing expert order, as Qwen's.
    Lfm {
        /// `norm_topk_prob`.
        norm: bool,
        /// `routed_scaling_factor`, its f32 bits.
        scale_bits: u32,
    },
}

/// What `route` reads and writes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RouteCall {
    /// Router scores, bf16, one per expert.
    pub scores: *const u16,
    /// `router.per_expert_scale`, f32, one per expert.
    pub per_expert_scale: *const f32,
    /// The weights of the chosen experts, f32, `top_k` of them.
    pub weights_out: *mut f32,
    /// The address of the weights of expert `e`, for the gate/up GEMMs and for the down GEMMs.
    pub gate_up_table: *const u64,
    /// Same, for the down GEMMs.
    pub down_table: *const u64,
    /// The `weights` field of the call struct of slot `k`, for the gate/up nodes and the down
    /// nodes.
    pub gate_up_slots: [*mut u64; MAX_TOP_K],
    /// Same, for the down nodes.
    pub down_slots: [*mut u64; MAX_TOP_K],
}

/// What `combine` reads and writes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CombineCall {
    /// `top_k` rows of `dim` bf16.
    pub rows: *const u16,
    /// `top_k` weights, f32.
    pub weights: *const f32,
    /// The sum, bf16.
    pub out: *mut u16,
}

/// What `route_rows` reads and writes: the router of a block of rows (the prefill of a
/// mixture-of-experts model), the rows of every expert gathered so that each expert runs one GEMM
/// over its own rows.
///
/// Per row `r` of the block (`frame.rows` of them): the `top_k` best of the `experts` scores, their
/// softmax times `per_expert_scale` into `weights_out[r·top_k + k]`, then, the rows grouped by
/// expert in expert order, the place of each `(r, k)` in that order into `pos_out[r·top_k + k]` and
/// row `r` of `source` copied there in `gathered`. For every expert `e`: `row_counts[e]` its rows,
/// the activations and output of its gate/up call (`gate_up_calls[e]`) and of its down call
/// (`down_calls[e]`) moved to its first row, and the task counts of their grids
/// (`frame.counts[gate_up_grids[e]]`, `frame.counts[down_grids[e]]`) set to `⌈rows / mr⌉ · column
/// tiles`. `total` gets `rows · top_k`, the rows of the activation and of its quantization.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RouteRowsCall {
    /// Router scores, bf16: `experts / 16` blocks of `[max_rows][16]`.
    pub scores: *const u16,
    /// `router.per_expert_scale`, f32, one per expert.
    pub per_expert_scale: *const f32,
    /// The frame of the program: the rows of the block, the task counters.
    pub frame: *const CallFrame,
    /// The weights of the chosen experts, f32, `top_k` per row.
    pub weights_out: *mut f32,
    /// The place of each `(row, k)` among the gathered rows, u32.
    pub pos_out: *mut u32,
    /// Scratch: the expert of each `(r, k)`.
    pub ids: *mut u32,
    /// The rows of each expert, read by its two calls.
    pub row_counts: *mut u64,
    /// Scratch: the next free row of each expert.
    pub cursor: *mut u64,
    /// The quantized rows the experts read (`a_row` bytes each).
    pub source: *const u8,
    /// Their copy, gathered by expert.
    pub gathered: *mut u8,
    /// `rows · top_k`.
    pub total: *mut u64,
    /// The address of the gate/up `Bf16Call` of each expert.
    pub gate_up_calls: *const u64,
    /// The address of the down `Bf16Call` of each expert.
    pub down_calls: *const u64,
    /// The task counter index of the gate/up grid of each expert.
    pub gate_up_grids: *const u64,
    /// The task counter index of the down grid of each expert.
    pub down_grids: *const u64,
    /// The first row of the outputs of the gate/up calls.
    pub gate_up_out: *mut u8,
    /// The first row of the quantized activations of the down calls.
    pub down_in: *const u8,
    /// The first row of the outputs of the down calls.
    pub down_out: *mut u8,
}

/// What `combine_rows` reads and writes, for row `r` (the task): `out[r] = Σ_k weights[r·top_k + k]
/// · rows[pos[r·top_k + k]]`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CombineRowsCall {
    /// The outputs of the experts, gathered, `dim` bf16 each.
    pub rows: *const u16,
    /// The place of each `(row, k)` among them.
    pub pos: *const u32,
    /// The weight of each `(row, k)`, f32.
    pub weights: *const f32,
    /// The sums, bf16, one row per row of the block.
    pub out: *mut u16,
}

/// The geometry `route_rows` is emitted for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteRowsSpec {
    /// Experts of a layer (a multiple of 16).
    pub experts: usize,
    /// Experts a row uses.
    pub top_k: usize,
    /// Rows of a block: the stride of the score blocks.
    pub max_rows: usize,
    /// Bytes of one quantized row the gate/up calls read.
    pub a_row: usize,
    /// Bytes of one row the gate/up calls write.
    pub gate_up_out_row: usize,
    /// Bytes of one quantized row the down calls read.
    pub down_in_row: usize,
    /// Bytes of one row the down calls write.
    pub down_out_row: usize,
    /// `(mr, column tiles)` of the gate/up kernel.
    pub gate_up_tiles: (usize, usize),
    /// `(mr, column tiles)` of the down kernel.
    pub down_tiles: (usize, usize),
    /// How the weights of a row are made.
    pub rule: RouteRule,
}

/// What `qwen_moe_out` reads and writes, for row `r` (the task): the end of
/// `Qwen3_5MoeSparseMoeBlock` and the residual, every step rounded to bf16 as the module's bf16
/// tensors are: `e = Σ_k bf16(w_k · y_k)` added in slot order, each sum rounded; `g =
/// bf16(σ(bf16(shared_gate · xn[r])))`; `x[r] = bf16(x[r] + bf16(e + bf16(g · shared[r])))`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QwenOutCall {
    /// The outputs of the experts, `dim` bf16 each.
    pub rows: *const u16,
    /// The place of each `(row, k)` among them, u32 (`0..top_k` for one row).
    pub pos: *const u32,
    /// The weight of each `(row, k)`, f32 (bf16 values).
    pub weights: *const f32,
    /// The input of the block (`post_attention_layernorm(x)`), `dim` bf16 per row.
    pub xn: *const u16,
    /// `shared_expert_gate`, `dim` bf16.
    pub gate: *const u16,
    /// The shared expert's output, `dim` bf16 per row.
    pub shared: *const u16,
    /// The residual, `dim` bf16 per row, updated in place.
    pub x: *mut u16,
}

/// What Qwen4's PLE kernel reads and writes (`arch::x86::execution::qwen4::ple`), one task per
/// stream.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4PleCall {
    /// The residual streams, `[hc][hidden]` f32, updated in place.
    pub streams: *mut f32,
    /// `[key_proj · e; value_proj · e]`, `hc · hidden + hidden` f32.
    pub kv: *const f32,
    /// `norm_key`, `[hc][hidden]` bf16.
    pub wk: *const u16,
    /// `norm_query`, `[hc][hidden]` bf16.
    pub wq: *const u16,
    /// `norm_conv`, `[hc][hidden]` bf16.
    pub wc: *const u16,
    /// The depthwise conv's taps, `[hc · hidden][taps]` f32.
    pub conv: *const f32,
    /// The conv's history, `[hc · hidden][(taps − 1) · dilation]` f32, oldest first.
    pub state: *mut f32,
    /// The tables of the emitted exponential (`math_data::TABLES`, kept by the plan).
    pub tables: *const u8,
}

/// What Qwen4's emitted n-gram gather reads and writes (`arch::x86::execution::ngram`): the block's
/// tokens, the token history, and per PLE layer its table in the mapped file and its PLE input.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4NgramCall {
    /// `&CallFrame::token_cursor`: the block's first token.
    pub cursor: *const *const u32,
    /// `&CallFrame::rows`: the block's rows.
    pub rows: *const usize,
    /// The history before the block, `ngram` u64 words: the `ngram − 1` last tokens (`[0]` the
    /// latest), then the tokens of the current segment before the next one (`seg`, as
    /// `jit::qwen4::Ngram`'s). Read by the gather, advanced over the block's tokens by the
    /// advance node after it.
    pub hist: *mut u64,
    /// Per PLE layer, [`Qwen4NgramSpec::layer_words`] u64: the address of its table's first
    /// record, the address of its PLE input (`[rows][ple_dim]` bf16), the `ngram` multipliers,
    /// the `heads` sizes, the `heads` offsets (i64).
    pub layers: *const u64,
}

/// How an n-gram table stores a row of `dim` values (`jit::ngramq::Codec`'s two the gather emits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4NgramCodec {
    /// `ngramq`'s `q4b{block}`: `dim / block` f16 `d`, then `dim / 2` bytes of nibbles (low
    /// first): `(q − 8) · d`.
    Q4 {
        /// Values per block.
        block: usize,
    },
    /// `ngram8`'s: an f16 scale, then `dim` int8: `q · s`.
    Int8,
}

/// The geometry of Qwen4's emitted n-gram gather.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4NgramSpec {
    /// The n-gram order (the history holds `ngram − 1` tokens).
    pub ngram: usize,
    /// Heads per order (`heads = (ngram − 1) · heads_per_ngram` rows per token and layer).
    pub heads_per_ngram: usize,
    /// PLE layers.
    pub layers: usize,
    /// Values of a row.
    pub dim: usize,
    /// The record of a row.
    pub codec: Qwen4NgramCodec,
    /// The end of a segment.
    pub eos: u32,
    /// Test only: the gather writes each row's global index (u64, `[rows][layers][heads]`, at the
    /// layer's PLE input address) instead of its values.
    pub rows_only: bool,
}

impl Qwen4NgramSpec {
    /// Rows per token and layer.
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }
    /// A layer's descriptor in [`Qwen4NgramCall::layers`].
    pub fn layer_words(&self) -> usize {
        2 + self.ngram + 2 * self.heads()
    }
    /// The bytes of a record.
    pub fn record_bytes(&self) -> usize {
        match self.codec {
            Qwen4NgramCodec::Q4 { block } => 2 * (self.dim / block) + self.dim / 2,
            Qwen4NgramCodec::Int8 => 2 + self.dim,
        }
    }
}

/// What Qwen4's QSA indexer kernels read and write (`arch::x86::execution::qsa`), one attention
/// layer, one row per block.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaCall {
    /// The row's position (`CallFrame::position`: one row per block).
    pub position: *const usize,
    /// `index_qk_proj · x`, `[heads + 1][dim]` f32: the query heads, then the key.
    pub qk: *const f32,
    /// The query heads normed and turned, `[heads][dim]` f32.
    pub q: *mut f32,
    /// `q_layernorm`, `[dim]` bf16.
    pub wq: *const u16,
    /// `k_layernorm`, `[dim]` bf16.
    pub wk: *const u16,
    /// The RoPE cosines in f32, `[positions][rotary_ndims / 2]`.
    pub cos: *const f32,
    /// The sines, as `cos`.
    pub sin: *const f32,
    /// The raw keys of the incomplete group, `[compress][dim]` f32, slot `position % compress`.
    pub tail: *mut f32,
    /// The compressed keys, `[groups][dim]` f32 (in the K/V reservation of the layer).
    pub keys: *mut f32,
    /// The groups' scores, `[groups]` f32.
    pub scores: *mut f32,
    /// The positions the attention sees, ascending, `[budget + compress − 1]`.
    pub index: *mut u32,
    /// Their count; 0 while every position is visible.
    pub count: *mut usize,
    /// `count − 1`: the attention's `past` beyond the dense part.
    pub past: *mut usize,
    /// The layer's attention call, whose `keys`, `values`, `kv_stride` and `past` the selection
    /// sets every block: the cache and the position while every position is visible, the
    /// gathered rows and `past` beyond.
    pub attention: *mut AttentionCall,
    /// The layer's cached keys, head-major, `cache_stride` bf16 per KV head.
    pub cache_keys: *const u16,
    /// Its cached values, as the keys.
    pub cache_values: *const u16,
    /// bf16 per KV head of the cache.
    pub cache_stride: usize,
    /// The gathered keys, head-major, `scratch_stride` bf16 per KV head.
    pub scratch_keys: *mut u16,
    /// The gathered values, as the keys.
    pub scratch_values: *mut u16,
    /// bf16 per KV head of the gathered rows.
    pub scratch_stride: usize,
    /// `[sparse selections, those with more groups at the threshold than places left]`, counted.
    pub stats: *mut u64,
}

/// The constants of Qwen4's QSA indexer kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaSpec {
    /// Query heads of the indexer.
    pub heads: usize,
    /// Its head width.
    pub dim: usize,
    /// Pairs the RoPE turns (`rotary_ndims / 2`), on the first `2·half` dims.
    pub half: usize,
    /// Tokens per group.
    pub compress: usize,
    /// Groups kept.
    pub groups: usize,
    /// The RMS norms' epsilon.
    pub eps: f32,
    /// The attention's KV heads (the gather).
    pub kv_heads: usize,
    /// The attention's head width.
    pub head_dim: usize,
    /// Tasks of the score and gather grids.
    pub tasks: usize,
}

/// Which QSA kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaKernel {
    /// `(call, head)`: the query head normed and turned.
    Query,
    /// `(call)`: the raw key into the tail; at a group's last token, the group's key.
    Key,
    /// `(call, task)`: the scores of a slice of the complete groups.
    Score,
    /// `(call)`: the top groups, the positions, the attention call.
    Select,
    /// `(call, task)`: a slice of the selected rows into the scratch.
    Gather,
}

// ── Qwen4: the block prefill (several rows per block) ─────────────────────

/// Qwen4's row kernels of a block of several rows (`arch::x86::execution::qwen4`): each is the
/// one-row kernel of the decode, its operations in the same order, behind a prologue that splits
/// the task index into (row, tile) and moves each pointer by its row's and its tile's offsets. The
/// task index is the argument after the kernel's own.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(missing_docs)] // the fields as the one-row kernels' (`qwen4.rs`, `qsa.rs`)
pub enum Qwen4Rows {
    /// `(streams, w, hn, task)`, `xmm0` eps; task = row · hc + stream.
    Norm { hc: usize, h: usize },
    /// `(streams, w, hn, task)`, `xmm0` eps; task = row, its `hc` streams' sums of squares
    /// interleaved (each in its order: the bits of `Norm`). x86-64 with `Knobs::qwen4_simd`.
    NormStreams { hc: usize, h: usize },
    /// `(tables, up, hn, xn, task)`, `xmm0` 1/hc; task = row · (h / count) + column block.
    Mix { hc: usize, h: usize, count: usize },
    /// `(streams, x, task)`; task = row · hc + stream.
    Init { hc: usize, h: usize },
    /// `(tables, streams, y, gate, zero, task)`, `xmm0` 1/hc; task = row · hc + stream; `zero`
    /// cleared by slices of `zero_len` (`h / hc`) when not null. `gate` is `[rows][16]`.
    Inject {
        hc: usize,
        h: usize,
        zero_len: usize,
    },
    /// `(call: *const Qwen4PleRowsCall, task)`: passes 1 to 3 of the PLE on (row, stream), `σ(g)`
    /// and `1 / rms(gv)` into `gates`; task = row · hc + stream.
    PleGate { hc: usize, h: usize, eps: f32 },
    /// `(call: *const Qwen4PleRowsCall, task)`: pass 4 of the PLE on `chunk` channels, the block's
    /// rows in order (the conv's history advanced row by row); task = channel block.
    PleConv {
        hc: usize,
        h: usize,
        taps: usize,
        dilation: usize,
        chunk: usize,
    },
    /// `(call: *const Qwen4InjectNormCall, task)`, task = row: `Inject` on the row's `hc` streams
    /// then `NormStreams` on them (the same operations: the bits of the two nodes). x86-64
    /// with `Knobs::qwen4_simd`.
    InjectNorm { hc: usize, h: usize },
    /// `(call: *const Qwen4InjectNormCall, task)`, task = stream, one row (the decode,
    /// `Knobs::qwen4_dec_fuse`): the injection of `hc_inject` into stream `task` (its gate
    /// `gate[task]`, the `hidden / hc` bf16 of `zero` at `task · hidden / hc` cleared) then
    /// the norm of that stream (the bits of the two nodes). x86-64 with `Knobs::qwen4_simd`.
    InjectNormStream { hc: usize, h: usize },
    /// `(stacked, dn, dinj, task)`, task = row: the row of `[down; inject] · hn` (`lowrank + 16`
    /// f32, `Knobs::qwen4_inject_q4`) split into its `lowrank` values in `dn` and its 16 in
    /// `dinj`.
    Split { lowrank: usize },
    /// `(dst, src)`: `bytes` bytes copied.
    Copy { bytes: usize },
    /// `(src, dst, task)`, task = row: the router's scores of a block of `layout` rows (`[experts
    /// / 16][layout][16]` bf16, as its projections write them) into `[row][experts]` (Qwen4's
    /// MTP verification, one route per row).
    Scores { layout: usize, experts: usize },
}

/// What Qwen4's `up` projection fused with the mix reads and writes (`Knobs::qwen4_upmix`, x86-64):
/// task = column block · row tiles + row tile, as a projection's; per participant, a scratch of
/// `mr` rows of `ldc` bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4UpMixCall {
    /// The quantized `u` (the activations the projection reads).
    pub activations: *const u8,
    /// `up`'s packed weights.
    pub weights: *const u8,
    /// The block's rows.
    pub rows: *const usize,
    /// The normed streams, `[rows][hc][hidden]` bf16.
    pub hn: *const u16,
    /// The block's input, `[rows][hidden]` bf16.
    pub xn: *mut u16,
    /// The tables of the emitted exponential.
    pub tables: *const u8,
    /// `1 / hc`.
    pub inv: f32,
}

/// Qwen4's mixer of the streams on a band of rows (`Knobs::qwen4_band`,
/// `x86::execution::qwen4::mixer_band`): the calls of its five steps, each a node's call of its own
/// (`Bf16Call`s and `Qwen4UpMixCall` copied and offset to the band by the kernel).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4MixerBandCall {
    /// The block's rows.
    pub rows: *const usize,
    /// The injection and norm of every row ([`Qwen4Rows::InjectNorm`], task = row).
    pub inject_norm: *const Qwen4InjectNormCall,
    /// `down` (int8 / Q4, the quantized normed streams to `dn`), for the block's row 0.
    pub down: Bf16Call,
    /// The injection logits (bf16, `hn` to `dinj`), for row 0; its weights null when the mixer has
    /// none.
    pub inject: Bf16Call,
    /// The emitted exponential's tables.
    pub tables: *const u8,
    /// `down`'s output, `[rows][lowrank]` f32.
    pub dn: *const f32,
    /// The activation, `[rows][lowrank]` bf16.
    pub u: *mut u16,
    /// The quantization of `u` (task = row).
    pub quant: *const PackCall,
    /// `up` and the mix, for row 0 (its `rows` replaced by the band's).
    pub up: Qwen4UpMixCall,
    /// `1 / hc`.
    pub inv: f32,
}

/// What [`Qwen4Rows::InjectNorm`] reads and writes (task = row): the injection of `y` into the
/// row's streams, then the norm of the next mixer of the streams on them.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4InjectNormCall {
    /// The tables of the emitted exponential.
    pub tables: *const u8,
    /// The residual streams, `[rows][hc][hidden]` f32, updated in place.
    pub streams: *mut f32,
    /// The block's output, `[rows][hidden]` bf16.
    pub y: *const u16,
    /// The injection logits, `[rows][16]` f32.
    pub gate: *const f32,
    /// Cleared, `[rows][hidden]` bf16, when not null.
    pub zero: *mut u16,
    /// The next mixer's norm weights, `[hc][hidden]` bf16.
    pub w: *const u16,
    /// The normed streams, `[rows][hc][hidden]` bf16.
    pub hn: *mut u16,
    /// The norm's epsilon.
    pub eps: f32,
    /// `1 / hc`.
    pub inv: f32,
    /// `Knobs::qwen4_norm_quant` (x86-64): when not null, the normed streams quantized there as
    /// the int8 activations of the next projections (`[rows][a_row_bytes(hc·hidden)]`,
    /// `int8::quantize`'s bytes); else nothing.
    pub quant: *mut u8,
}

/// What the PLE's row kernels read and write ([`Qwen4Rows::PleGate`], [`Qwen4Rows::PleConv`]).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(missing_docs)] // the fields as the one-row kernels' (`qwen4.rs`, `qsa.rs`)
pub struct Qwen4PleRowsCall {
    /// The residual streams, `[rows][hc][hidden]` f32, updated in place.
    pub streams: *mut f32,
    /// `key_proj · e`, `[rows][hc · hidden]` f32.
    pub keys: *const f32,
    /// `value_proj · e`, `[rows][hidden]` f32.
    pub values: *const f32,
    /// `norm_key`, `norm_query`, `norm_conv`, `[hc][hidden]` bf16 each.
    pub wk: *const u16,
    pub wq: *const u16,
    pub wc: *const u16,
    /// The conv's taps, `[hc · hidden][taps]` f32.
    pub conv: *const f32,
    /// The conv's history, `[hc · hidden][(taps − 1) · dilation]` f32, oldest first.
    pub state: *mut f32,
    /// The tables of the emitted exponential.
    pub tables: *const u8,
    /// `[rows][hc][2]` f32: `σ(g)` and `1 / rms(gv)` of each (row, stream).
    pub gates: *mut f32,
    /// The block's rows (`CallFrame::rows`).
    pub rows: *const usize,
}

/// Qwen4's QSA indexer over a block of rows (`arch::x86::execution::qsa`): the one-row kernels on
/// one [`QsaCall`] per row (`calls`, `[max_batch]`, the row's position in `positions[row]`), behind
/// a prologue that picks the row's call.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(missing_docs)]
pub enum QsaRows {
    /// `(position: *const usize, positions: *mut usize)`: `positions[r] = position + r`, `rows` of
    /// them.
    Positions { rows: usize },
    /// `(calls, task)`: [`QsaKernel::Query`] of (row, head); task = row · heads + head.
    Query,
    /// `(calls, rows: *const usize)`: [`QsaKernel::Key`] of every row in order.
    Key,
    /// `(calls, task)`: [`QsaKernel::Score`] of (row, slice); task = row · tasks + slice.
    Score,
    /// `(calls, task)`: [`QsaKernel::Select`] of the row; task = row (its call's `attention` a
    /// row's own, unread).
    Select,
    /// `(position: *const usize, rows: *const usize, dense: *mut usize, sparse: *mut usize)`: the
    /// block's attention by the block kernel (`dense = rows`, `sparse = 0`) when its last row
    /// sees every position, else by the rows of [`QsaRowsAttention`] (`dense = 0`, `sparse =
    /// rows`).
    Mode,
}

/// The block's attention when a row of it sees only the selected positions: one task per (row, KV
/// head), its query heads in turn on the decode's row kernel, over the cache (a row that sees every
/// position) or over the row's selected K/V rows gathered into the participant's scratch (as the
/// decode gathers them).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(missing_docs)] // the fields as the one-row kernels' (`qwen4.rs`, `qsa.rs`)
pub struct QsaRowsAttention {
    /// Query activations, `q_row` bf16 a row.
    pub q: *const u16,
    /// The cache, head-major, `kv_stride` bf16 per KV head.
    pub keys: *const u16,
    pub values: *const u16,
    pub kv_stride: usize,
    /// Output, `out_row` bf16 a row.
    pub output: *mut u16,
    /// The rows to run (0: the block kernel runs this block), written by [`QsaRows::Mode`].
    pub rows: *const usize,
    /// The block's first position.
    pub position: *const usize,
    /// Per row, the positions it sees (`[max_batch][selected]`), and `[count, count − 1]`
    /// (`[max_batch][2]`; count 0: every position up to the row's).
    pub index: *const u32,
    pub count: *const usize,
    pub scale: f32,
    pub sink: f32,
}

/// The constants of [`QsaRowsAttention`]'s kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(missing_docs)] // the fields as the one-row kernels' (`qwen4.rs`, `qsa.rs`)
pub struct QsaRowsAttentionSpec {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub q_row: usize,
    pub q_head: usize,
    pub out_row: usize,
    /// Positions a row's selection holds at most (`selected_max`, the index's row stride).
    pub selected: usize,
}
