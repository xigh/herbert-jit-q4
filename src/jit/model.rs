//! The runner: the model as a whole, driven token by token.
//!
//! What it holds: the KV cache of every attention layer (bf16, one slice per
//! layer at its own `head_dim`), the two GatedDeltaNet states (conv and
//! recurrent, f32), the RoPE tables in bf16, the logits of the last row, the
//! position. What it does: `mount_execution` lowers both regimes into
//! generated programs (`mounted.rs`); `prefill_mounted` appends rows to the
//! state, `generate_mounted` decodes in one launch with a callback per token.
//! [`Instantaneous`] is the whole state frozen, restorable to an earlier
//! position on a pure-attention model and to its exact position once a
//! DeltaNet state is part of it; it is what the chat saves to disk.

use crate::core::error::{HerbertError, Result};
use crate::jit::schedule::{
    Activation, Budget, DeltaShape, LayerWeights, Mixer, ModelShape, Scheduler,
};

/// What a layer does with the KV cache — **one entry per layer**, in order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanKv {
    /// The layer owns its cache and reserves it for its `head_dim`.
    Own(usize),
    /// No cache — linear mixer.
    Absent,
}

/// The weights of the entire model, **borrowed** from the engine: everything
/// arrives in raw slices. Projections are in R16 format, norms and the embedding
/// table are bf16 vectors.
pub struct ModelWeights<'a> {
    /// Embedding table, `[vocab, hidden]` row-major, bf16.
    pub embed: &'a [u16],
    /// One input per layer, in order.
    pub layers: &'a [LayerWeights<'a>],
    /// Final RMSNorm weights.
    pub final_norm: &'a [u16],
    /// Language head, R16 format, `N = vocab`, `K = hidden`.
    ///
    /// With `tie_word_embeddings`, it's the R16 packing of `embed` — the
    /// base loader already produces it, there's nothing to decide here.
    pub lm_head: &'a [u16],
    /// Encoding recorded when the language head was packed.
    pub lm_head_format: crate::model::weight::PackedWeightFormat,
    pub(crate) mixed_head: Option<&'a crate::model::weight::MixedHeadR16>,
    /// Gemma 4: the per-layer embeddings; `None` on Qwen3.5.
    pub gemma: Option<GemmaModelWeights<'a>>,
    /// Qwen4: the model's last mixer of the streams, which feeds the head in place of the final
    /// norm.
    pub hc_mixer: Option<crate::jit::HyperWeights<'a>>,
    /// Qwen4: the MTP layer and its weights (`--tune mtp.draft=N`); `None` otherwise.
    pub mtp: Option<MtpWeights<'a>>,
}

/// Qwen4's MTP, borrowed (`model::Mtp`).
pub struct MtpWeights<'a> {
    /// Its layer: an attention layer of the model's form (mixers of the streams, QSA indexer,
    /// experts).
    pub layer: &'a LayerWeights<'a>,
    /// `fc_embedding`, R16, `N = K = hidden`.
    pub fc_embedding: &'a [u16],
    /// `fc_hidden`, R16, `N = K = hidden`, on each stream.
    pub fc_hidden: &'a [u16],
    /// `pre_fc_norm_embedding` `[hidden]`, bf16 (`(1 + w)`).
    pub norm_embedding: &'a [u16],
    /// `pre_fc_norm_hidden` `[hc · hidden]`, bf16 (`(1 + w)`), one norm over a row's streams.
    pub norm_hidden: &'a [u16],
    /// Its last mixer of the streams (no injection), before the model's head.
    pub mixer: crate::jit::HyperWeights<'a>,
}

/// The model-level weights of a Gemma 4 model, borrowed (`model/gemma.rs`).
pub struct GemmaModelWeights<'a> {
    /// The per-layer inputs; `None` on a model without them.
    pub ple: Option<PleWeights<'a>>,
}

/// The model-level weights of the per-layer inputs, borrowed.
pub struct PleWeights<'a> {
    /// `embed_tokens_per_layer`, bf16, `[vocab_size_per_layer_input, layers · pl_dim]`.
    pub table: &'a [u16],
    /// `per_layer_model_projection`, R16, `N = layers · pl_dim`, `K = hidden`.
    pub model_proj: &'a [u16],
    /// `per_layer_projection_norm`, `[pl_dim]`.
    pub proj_norm: &'a [u16],
}

/// What is reserved once, at prompt launch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelBudget {
    /// Reserved positions in the KV. The budget in bytes follows
    /// exactly (see [`Runner::reserved_bytes`]).
    pub kv_reserve_tokens: usize,
    /// Size of the vocabulary, hence of the logits buffer.
    pub vocab: usize,
    /// Positions processed in a single prefill pass (see [`Budget::max_batch`]).
    /// `1` = repeated decode prefill; the default cut-off is
    /// [`crate::jit::DEFAULT_MAX_BATCH`].
    pub max_batch: usize,
}

/// A set of `cos`/`sin` tables from the loader, for one value of `rotary_ndims`.
///
/// The tables arrive as f32, arranged `[positions, rotary_ndims/2]`; the
/// [`Runner`] rounds them to bf16 once, during setup. One per distinct
/// `rotary_ndims`: the frequencies depend on the width, so a narrow set is
/// not a prefix of a wide one.
pub struct RopeTableSet<'a> {
    /// `rotary_ndims/2` inputs per position.
    pub rotary_ndims: usize,
    /// `cos`, f32, `[positions, rotary_ndims/2]`.
    pub cos: &'a [f32],
    /// `sin`, same layout.
    pub sin: &'a [f32],
    /// LFM3: the tables of the sliding layers, beside the full layers' set of the same
    /// `rotary_ndims` (the layers whose [`crate::jit::Lfm3LayerWeights::window`] is not 0 read
    /// them).
    pub sliding: bool,
}

/// What to reserve for the model's GatedDeltaNet mixers.
///
/// Sibling of [`ModelBudget`]: it describes **only the reserve**, never the
/// geometry of a layer, which is read from its
/// [`DeltaWeights`](crate::jit::schedule::DeltaWeights).
///
/// `DeltaShape` alone is not enough: the recurrent state size is
/// `num_v_heads · head_k_dim · head_v_dim`, and `head_k_dim` cannot be derived from it
/// (`conv_dim` mixes `num_k_heads` and `head_k_dim` into a single product). Hence
/// [`Self::recurrent_stride`], read by the adapter on the layers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaBudget {
    /// The maxima **over the layers** that size the scheduler's
    /// buffers (see [`Scheduler::with_geometries_delta`]).
    pub shape: DeltaShape,
    /// Number of `linear_attention` layers — the only ones that carry state.
    pub n_layers: usize,
    /// `num_v_heads · head_k_dim · head_v_dim`, **maximum across layers**:
    /// the length of a recurrent state slot.
    pub recurrent_stride: usize,
}

/// The size of the logits buffer: the vocabulary rounded up to the next
/// multiple of 16. The packed head already carries its zero tail block; the
/// logits buffer needs the same room so the last tile can be stored whole.
pub const fn logits_buffer_size(vocab: usize) -> usize {
    vocab.next_multiple_of(crate::jit::ir::ROWS_INTERLEAVED)
}

/// The f32 of the `Carry`s of one DeltaNet layer of `nv` value heads of
/// `hkd × hvd`, 0 when its traversal does not run by chunks (x86-64, no
/// matrix engine, `--no-deltanet-chunked`).
pub fn carry_floats(nv: usize, hkd: usize, hvd: usize) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        use crate::jit::arch::aarch64::deltanet_chunk::{carried, Carry};
        if nv > 0 && carried(hkd, hvd) {
            return nv * Carry::of(hkd, hvd).bytes / 4;
        }
    }
    let _ = (nv, hkd, hvd);
    0
}

/// Serialized snapshot format version. **Increment it as soon as the
/// structure changes**: KV state bytes have no redundancy that would allow
/// detecting that they are being read out of order.
const SNAPSHOT_FORMAT: u32 = 1;

/// 64 GiB — larger than any real snapshot (10.2 GB measured at 128k
/// positions on the Gemma 4 26B), small enough that a corrupted length
/// is refused instead of being allocated.
const MAX_BLOCK_SNAPSHOT: usize = 64 << 30;

fn length(r: &mut impl std::io::Read, element_size: usize) -> std::io::Result<usize> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    let n = u64::from_le_bytes(b) as usize;
    if n.saturating_mul(element_size) > MAX_BLOCK_SNAPSHOT {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("block of {} elements: beyond the ceiling", n),
        ));
    }
    Ok(n)
}

fn write_usizes(w: &mut impl std::io::Write, v: &[usize]) -> std::io::Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    for x in v {
        w.write_all(&(*x as u64).to_le_bytes())?;
    }
    Ok(())
}

fn read_usizes(r: &mut impl std::io::Read) -> std::io::Result<Vec<usize>> {
    let n = length(r, 8)?;
    let mut v = Vec::with_capacity(n);
    let mut b = [0u8; 8];
    for _ in 0..n {
        r.read_exact(&mut b)?;
        v.push(u64::from_le_bytes(b) as usize);
    }
    Ok(v)
}

fn write_u16s(w: &mut impl std::io::Write, v: &[u16]) -> std::io::Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    // A block, not u16 by u16: `kv` is in gigabytes.
    let mut buffer = Vec::with_capacity(v.len() * 2);
    for x in v {
        buffer.extend_from_slice(&x.to_le_bytes());
    }
    w.write_all(&buffer)
}

fn read_u16s(r: &mut impl std::io::Read) -> std::io::Result<Vec<u16>> {
    let n = length(r, 2)?;
    let mut raw = vec![0u8; n * 2];
    r.read_exact(&mut raw)?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn write_f32s(w: &mut impl std::io::Write, v: &[f32]) -> std::io::Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    let mut buffer = Vec::with_capacity(v.len() * 4);
    for x in v {
        buffer.extend_from_slice(&x.to_le_bytes());
    }
    w.write_all(&buffer)
}

fn read_f32s(r: &mut impl std::io::Read) -> std::io::Result<Vec<f32>> {
    let n = length(r, 4)?;
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// `Debug` **hand-written**: a `derive` would dump gigabytes of `kv`
/// as soon as an `Instantaneous` appears in an `unwrap_err()` or an error message.
impl std::fmt::Debug for Instantaneous {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Instantaneous(pos={} filled={} {} bytes)",
            self.pos,
            self.is_filled,
            self.byte_size()
        )
    }
}

/// A frozen [`Runner`] state at a position: the grain of the **prefix cache**
/// of the server (agentic prompt: only re-prefill the delta).
///
/// Reserved once per [`Runner::snapshot_reserve`] (setup), filled by
/// [`Runner::snapshot_take`], replayed by [`Runner::restore_from`] —
/// these two do not allocate. It carries everything that varies between passes:
/// the resident KV per layer, the two DeltaNet states, the logits of the
/// last token (an exact hit makes them free without any recalculation) and `pos`.
/// The **tokens** that identify this state live at the caller: here there is
/// only state, no key.
pub struct Instantaneous {
    /// The original geometry — the footprint that invalidates the snapshot when the
    /// `Runner` is rebuilt (different buffer, different pass, different model).
    kv_offsets: Vec<usize>,
    /// Offsets in [`Self::kv`], `n_layers + 1` entries, same convention as
    /// `Runner::kv_offsets` but at the snapshot's capacities.
    snap_offsets: Vec<usize>,
    /// Positions the slot can hold, per layer:
    /// `min(kv_positions[l], max_positions)`, `0` on a layer without cache.
    snap_positions: Vec<usize>,
    kv: Vec<u16>,
    dn_conv: Vec<f32>,
    dn_recurrent: Vec<f32>,
    logits: Vec<u16>,
    pos: usize,
    is_filled: bool,
}

impl Instantaneous {
    /// Bytes held by the slot: KV, DeltaNet conv and recurrent states, logits.
    pub fn byte_size(&self) -> usize {
        self.kv.len() * 2
            + (self.dn_conv.len() + self.dn_recurrent.len()) * 4
            + self.logits.len() * 2
    }

    /// Frozen state positions (`0` until nothing has been taken).
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Has a state been taken?
    pub fn is_filled(&self) -> bool {
        self.is_filled
    }

    /// Becomes an empty slot again (buffers remain reserved).
    pub fn clear(&mut self) {
        self.is_filled = false;
        self.pos = 0;
    }

    /// The bf16 logits of the last token of the frozen state — what an **exact** hit
    /// renders without recomputing anything. Wider than the vocabulary
    /// (rounded ROWS_INTERLEAVED): the caller slices at its `vocab`.
    pub fn logits(&self) -> &[u16] {
        &self.logits
    }

    // ── Serialization: the snapshot on disk ─────────────────────────
    //
    // The fields are private and must remain so: a snapshot whose offsets
    // were reconstructed elsewhere would be a misaligned KV state, hence
    // plausible but false text. Serialization lives with the structure.
    //
    // The format writes EVERY length (never inferred from a dimension), the geometry first; the
    // reader compares it with the runner's (`compatible_snapshot`): a snapshot taken under a
    // different KV guard is not "almost right", it is unreadable, and it is a refusal that is
    // required, not a conversion.

    /// Writes the snapshot. `is_filled = false` is refused: an empty slot has nothing
    /// to say, and writing it would produce a file we would read for nothing.
    pub fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        if !self.is_filled {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "empty snapshot: nothing to write",
            ));
        }
        w.write_all(&SNAPSHOT_FORMAT.to_le_bytes())?;
        write_usizes(w, &self.kv_offsets)?;
        write_usizes(w, &self.snap_offsets)?;
        write_usizes(w, &self.snap_positions)?;
        write_u16s(w, &self.kv)?;
        write_u16s(w, &self.logits)?;
        write_f32s(w, &self.dn_conv)?;
        write_f32s(w, &self.dn_recurrent)?;
        w.write_all(&(self.pos as u64).to_le_bytes())
    }

    /// Reads an instant. Every length is bounded: a corrupted byte must not
    /// request a 2^64 allocation.
    pub fn read(r: &mut impl std::io::Read) -> std::io::Result<Self> {
        let mut v = [0u8; 4];
        r.read_exact(&mut v)?;
        if u32::from_le_bytes(v) != SNAPSHOT_FORMAT {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "snapshot of another version of format",
            ));
        }
        Ok(Self {
            kv_offsets: read_usizes(r)?,
            snap_offsets: read_usizes(r)?,
            snap_positions: read_usizes(r)?,
            kv: read_u16s(r)?,
            logits: read_u16s(r)?,
            dn_conv: read_f32s(r)?,
            dn_recurrent: read_f32s(r)?,
            pos: {
                let mut b = [0u8; 8];
                r.read_exact(&mut b)?;
                u64::from_le_bytes(b) as usize
            },
            is_filled: true,
        })
    }
}

/// The state of a model with DeltaNet layers that cannot be cut back, apart
/// from its K/V: the conv and recurrent states, the logits of the last token,
/// the position. Reserved by [`Runner::recurrence_reserve`], filled by
/// [`Runner::recurrence_take`], put back by [`Runner::recurrence_restore`];
/// the K/V positions it stands for stay in the cache (the server's snapshots
/// of a Qwen3.5 conversation: they are kept by not being written over).
pub struct Recurrence {
    dn_conv: Vec<f32>,
    dn_recurrent: Vec<f32>,
    logits: Vec<u16>,
    pos: usize,
    is_filled: bool,
    /// Qwen4: the conv histories of the PLE layers end to end, and each PLE layer's n-gram history
    /// `(prev, seg)`; empty elsewhere (its residual streams are rebuilt from the embedding at
    /// every token: no state).
    ple: Vec<f32>,
    ngram: Vec<(Vec<u32>, usize)>,
    /// Qwen4: the raw keys of each attention layer's incomplete QSA group (the compressed keys of
    /// the complete groups stay with the K/V, `Runner::qsa_words`); empty elsewhere.
    qsa: Vec<f32>,
    /// Qwen4's MTP: its incomplete QSA group's raw keys; empty without it.
    mtp_tail: Vec<f32>,
}

impl Recurrence {
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) fn same_bits(&self, other: &Self) -> bool {
        let same = |a: &[f32], b: &[f32]| {
            a.iter().map(|x| x.to_bits()).eq(b.iter().map(|x| x.to_bits()))
        };
        self.is_filled == other.is_filled
            && self.pos == other.pos
            && self.logits == other.logits
            && self.ngram == other.ngram
            && same(&self.dn_conv, &other.dn_conv)
            && same(&self.dn_recurrent, &other.dn_recurrent)
            && same(&self.ple, &other.ple)
            && same(&self.qsa, &other.qsa)
            && same(&self.mtp_tail, &other.mtp_tail)
    }

    /// Bytes held: the two DeltaNet states, Qwen4's PLE histories and QSA tails, and the logits.
    pub fn byte_size(&self) -> usize {
        4 * (self.dn_conv.len()
            + self.dn_recurrent.len()
            + self.ple.len()
            + self.qsa.len()
            + self.mtp_tail.len())
            + 2 * self.logits.len()
            + self.ngram.iter().map(|n| 4 * n.0.len() + 8).sum::<usize>()
    }

    /// The position it stands for (0 while empty).
    pub fn pos(&self) -> usize {
        self.pos
    }
}

/// The K/V rows of one more conversation (a "lane"), at the whole reservation:
/// [`Runner::lane_swap`] exchanges them with the live cache, whose addresses
/// the generated programs hold.
pub struct KvLane {
    kv: Vec<u16>,
    /// Qwen4's MTP: its K/V (its own layer's rows, the same positions); empty without it.
    mtp: Vec<u16>,
}

impl KvLane {
    /// Bytes held.
    pub fn byte_size(&self) -> usize {
        2 * (self.kv.len() + self.mtp.len())
    }
}

/// The model scheduler: it holds the KV, the RoPE tables, and the logits.
pub struct Runner {
    execution_options: crate::jit::execution::ExecutorOptions,
    execution: Option<mounted::ModelExecution>,
    execution_session: crate::jit::execution::ExecutionSession,
    generated_argmax: Box<u32>,
    /// Tokens fed by a one-launch generation, `[reserve]`.
    generation_tokens: crate::core::avec::AVec<u32>,
    argmax_valid: bool,
    sched: Scheduler,
    /// Last prompt row at each layer boundary, in a stable allocation for the mounted copy nodes.
    layer_hidden: Box<[u16]>,
    shape: ModelShape,
    n_layers: usize,
    /// KV of all layers, **exact per layer**:
    /// `Σ_l 2 · n_kv_heads · kv_strides[l]` bf16. The stride is no longer constant,
    /// so the offset of a layer is no longer a product — it is read from
    /// [`Self::kv_offsets`].
    kv: crate::core::avec::AVec<u16>,
    /// Cumulative offsets in [`Self::kv`], in bf16: `n_layers + 1` inputs.
    /// Layer `l` occupies `kv_offsets[l]..kv_offsets[l+1]`, keys first
    /// (`n_kv_heads · kv_strides[l]`), values next. A layer without cache
    /// occupies an **empty** interval.
    ///
    /// Computed **once**, at setup: nothing allocates afterwards.
    kv_offsets: Vec<usize>,
    /// Reserved length per **head and per layer**, in bf16 —
    /// `kv_reserve_tokens · head_dim_l`, with the `head_dim` **of the layer**.
    /// Equals `0` on a layer that has no cache (linear mixer): it then does
    /// not reserve a single byte.
    kv_strides: Vec<usize>,
    /// Positions reserved per KV head, on every layer that has a cache. This
    /// ceiling bounds a pass, and it is explicitly guarded in `advance`.
    kv_reserve_tokens: usize,
    /// AArch64 block attention (`Knobs::attn_block`): each layer with a cache
    /// holds, after its keys and values, their R16 copies — the keys with
    /// the positions as columns, the values transposed with the dimensions
    /// as columns (`KvCall::keys_r16`), `n_kv_heads · kv_strides[l]` each.
    /// The KV append keeps them; a restoration rebuilds them from the cache.
    kv_r16: bool,
    /// One set of tables per **distinct** `rotary_ndims`:
    /// `(rotary_ndims, cos, sin)`, in bf16, `[positions, rotary_ndims/2]`.
    /// A linear sweep, like the activation kernels: one or two sets, and
    /// nothing must allocate during a pass.
    ropes: Vec<(
        usize,
        crate::core::avec::AVec<u16>,
        crate::core::avec::AVec<u16>,
    )>,
    /// LFM3: the sliding layers' `(cos, sin)`, bf16, as long as the set of `ropes` of the same
    /// width.
    rope_sliding: Option<(crate::core::avec::AVec<u16>, crate::core::avec::AVec<u16>)>,
    /// Logits of the last pass, **in bf16**.
    ///
    /// **The buffer is wider than the vocabulary**: rounded up to the next
    /// multiple of 16 (`ir::ROWS_INTERLEAVED`), the room of the head's last
    /// tile ([`logits_buffer_size`]).
    logits: crate::core::avec::AVec<u16>,
    /// The **actual** vocabulary, shorter than `logits` when it is not a
    /// multiple of 16. Everything returned to the caller stops there.
    vocab: usize,
    /// Positions already in the KV.
    pos: usize,
    /// Rolling states of causal conv1d, **one slice per layer
    /// `linear_attention`**: `n_delta · dn_conv_stride` f32. Empty on a
    /// model without a linear mixer.
    ///
    /// Next to the KV, and for the same reason: it is a persistent state that
    /// the scheduler writes and never allocates.
    dn_conv: crate::core::avec::AVec<f32>,
    /// `conv_dim · conv_kernel` — the length of a conv slot.
    dn_conv_stride: usize,
    /// Recurrent states: `n_delta · dn_rec_stride` f32.
    dn_recurrent: crate::core::avec::AVec<f32>,
    /// `num_v_heads · head_k_dim · head_v_dim` — a state location; plus, when
    /// the AArch64 traversal runs by chunks, one `Carry` per value head after
    /// the states (the chunk a call left open: [`carry_floats`]).
    dn_rec_stride: usize,
    /// Qwen4: the n-gram tables of each PLE layer and their token history, fed on the host before
    /// each block (`jit::qwen4`); empty elsewhere.
    qwen4_ngram: Vec<crate::jit::qwen4::Ngram>,
    /// Qwen4's QSA indexer: the u16 words per position of the compressed keys each attention layer
    /// keeps after its values in [`Self::kv`] (`[capacity / compress][dim]` f32; carried by
    /// [`Self::kv_rows`], so by the lanes and the pins as the K/V); 0 elsewhere.
    qsa_words: usize,
    /// The raw keys of each attention layer's incomplete group, `[attention
    /// layers][compress][dim]` f32 (in the [`Recurrence`]; reset with the conversation).
    qsa_tail: crate::core::avec::AVec<f32>,
    /// The RoPE tables in f32 for the indexer, `[positions][rotary_ndims / 2]` each (the
    /// attention's are bf16).
    qsa_rope: (crate::core::avec::AVec<f32>, crate::core::avec::AVec<f32>),
    /// Qwen4's MTP (`--tune mtp.draft=N`, [`Self::enable_mtp`]); `None` otherwise.
    mtp: Option<Box<mtp::MtpState>>,
}

/// What a prefill pass returns to the caller — **nothing but numbers**.
///
/// `Copy`, three scalars, no ownership: the structure is built
/// in the register at the edge of the hot loop and passed by value. No
/// `String`, no `format!`: it's the **CALLER** who formats, outside the loop.
///
/// `processed` and `total` count **tokens of the current prompt**, not
/// passes: that is what a progress bar wants. `seconds` is the time
/// elapsed since the start of this `prefill` (not since the pass), which makes
/// [`Progression::tokens_per_second`] naturally smoothed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Progression {
    /// Tokens of the prompt already absorbed, including the current pass.
    pub processed: usize,
    /// Total prompt tokens to absorb for this call.
    pub total: usize,
    /// Seconds elapsed since the start of this prefill call.
    pub seconds: f32,
}

impl Progression {
    /// The average throughput since the start of the call, in tokens/s.
    ///
    /// A division, no allocation. `0.0` as long as the clock hasn't moved —
    /// never display infinity.
    #[inline]
    pub fn tokens_per_second(&self) -> f32 {
        if self.seconds > 0.0 {
            self.processed as f32 / self.seconds
        } else {
            0.0
        }
    }
}

impl Runner {
    /// Compile the kernels and reserve all model state. The attention geometry
    /// may vary by layer:
    /// `head_dim` and `rotary_ndims` carried by the layer.
    ///
    /// `geometries` = the **distinct** `(head_dim, rotary_ndims)` pairs of the
    /// model, as `widths` is for the MLP. `tables` = a set of `cos`/`sin`
    /// per distinct `rotary_ndims`, each laid out as `[positions, rotary_ndims/2]`.
    ///
    /// `shape.head_dim` must be the **maximum** across layers: it is this one that
    /// sizes the attention buffers. The **KV stride**, however, is per layer:
    /// it comes from `plan_kv`.
    ///
    /// `plan_kv` = **one input per layer, in order**:
    /// `Some(head_dim)` if the layer has its own KV cache, `None` if it
    /// does not (linear mixer). An empty
    /// slice requests a uniform `shape.head_dim` reserve on all layers.
    ///
    /// `plan_kv` must match the weights: a `Mixer::Attention` layer
    /// declared `None`, or declared narrower than its `LayerWeights::head_dim`,
    /// is refused **explicitly** in the first pass by the scheduler's saturation guard,
    /// never by an out-of-bounds indexing.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_geometries(
        shape: ModelShape,
        n_layers: usize,
        budget: ModelBudget,
        tables: &[RopeTableSet<'_>],
        widths: &[(Activation, usize)],
        geometries: &[(usize, usize)],
        plan_kv: &[PlanKv],
        delta: Option<DeltaBudget>,
        execution_options: crate::jit::execution::ExecutorOptions,
    ) -> Result<Self> {
        Self::ascend(
            shape,
            n_layers,
            budget,
            tables,
            widths,
            geometries,
            plan_kv,
            delta,
            execution_options,
        )
    }

    /// The constructor body.
    #[allow(clippy::too_many_arguments)]
    fn ascend(
        shape: ModelShape,
        n_layers: usize,
        budget: ModelBudget,
        tables: &[RopeTableSet<'_>],
        widths: &[(Activation, usize)],
        geometries: &[(usize, usize)],
        plan_kv: &[PlanKv],
        delta: Option<DeltaBudget>,
        execution_options: crate::jit::execution::ExecutorOptions,
    ) -> Result<Self> {
        // Each declared `rotary_ndims` must have its set of tables, and each
        // set must cover the reserve. Stating this here, once: a table too
        // short is caught at the layer, but a **missing** table would cause
        // a refusal during the pass for something visible at setup.
        for &(_, rn) in geometries {
            let half = rn / 2;
            let want = budget.kv_reserve_tokens * half;
            if !tables.iter().any(|t| t.rotary_ndims == rn) {
                return Err(HerbertError::Backend(format!(
                    "backend_jit: no RoPE lookup tables for rotary_ndims={rn}"
                )));
            }
            for t in tables.iter().filter(|t| t.rotary_ndims == rn) {
                if t.cos.len() < want || t.sin.len() < want {
                    return Err(HerbertError::Backend(format!(
                        "backend_jit: tables RoPE too short for rotary_ndims={rn} \
                         ({} reserved positions × {half} = {want}, received \
                         cos={} sin={})",
                        budget.kv_reserve_tokens,
                        t.cos.len(),
                        t.sin.len()
                    )));
                }
            }
        }
        let b = Budget {
            kv_reserve_tokens: budget.kv_reserve_tokens,
            max_batch: budget.max_batch.max(1),
        };
        let sched = match delta {
            Some(d) => Scheduler::with_geometries_delta(shape, b, widths, geometries, d.shape)?,
            None => Scheduler::with_geometries(shape, b, widths, geometries)?,
        };
        // ── Exact per-layer KV reserve ──────────────────────────────────
        //
        // One step per layer and **cumulative** offsets, calculated here, once:
        // since the step is no longer constant, a layer's offset is no longer a
        // product. None of this is recalculated during a pass.
        //
        if !plan_kv.is_empty() && plan_kv.len() != n_layers {
            return Err(HerbertError::Backend(format!(
                "backend_jit: plan KV for {} layers expected for {n_layers}",
                plan_kv.len()
            )));
        }
        // No plan = uniform reservation at the shape's `head_dim`, for
        // single-geometry constructors.
        let plan: Vec<PlanKv> = if plan_kv.is_empty() {
            vec![PlanKv::Own(shape.head_dim); n_layers]
        } else {
            plan_kv.to_vec()
        };
        let kv_strides: Vec<usize> = plan
            .iter()
            .map(|p| match *p {
                PlanKv::Own(h) => budget.kv_reserve_tokens * h,
                PlanKv::Absent => 0,
            })
            .collect();
        let kv_r16 = cfg!(target_arch = "aarch64") && crate::jit::knobs::knobs().attn_block;
        let mut kv_offsets = Vec::with_capacity(n_layers + 1);
        let mut kv_total = 0usize;
        kv_offsets.push(0);
        // Qwen4: each attention layer's compressed keys of the QSA indexer after its values, as
        // many u16 per position.
        let qsa_words = shape.qwen4.map_or(0, |q| q.qsa.words_per_position());
        if qsa_words > 0 && kv_r16 {
            return Err(HerbertError::Backend(
                "qwen4_moe: no R16 copies of the K/V (AArch64 block attention)".into(),
            ));
        }
        for &st in &kv_strides {
            kv_total += if kv_r16 { 4 } else { 2 } * shape.n_kv_heads * st;
            if st > 0 {
                kv_total += qsa_words * budget.kv_reserve_tokens;
            }
            kv_offsets.push(kv_total);
        }
        let qsa_layers = kv_strides.iter().filter(|&&st| st > 0).count();
        let qsa_tail = match shape.qwen4 {
            Some(q) => crate::core::avec::AVec::zeroed(qsa_layers * q.qsa.compress * q.qsa.dim),
            None => crate::core::avec::AVec::new(),
        };
        // The indexer's RoPE in f32: the tables of the attention layers' `rotary_ndims`.
        let qsa_rope = match shape.qwen4 {
            Some(_) => {
                let rn = geometries.first().map_or(0, |&(_, rn)| rn);
                let t = tables
                    .iter()
                    .find(|t| !t.sliding && t.rotary_ndims == rn)
                    .ok_or_else(|| {
                        HerbertError::Backend("qwen4_moe: no RoPE table for the QSA indexer".into())
                    })?;
                let want = budget.kv_reserve_tokens * (rn / 2);
                (
                    crate::core::avec::AVec::from_vec(t.cos[..want].to_vec()),
                    crate::core::avec::AVec::from_vec(t.sin[..want].to_vec()),
                )
            }
            None => (
                crate::core::avec::AVec::new(),
                crate::core::avec::AVec::new(),
            ),
        };
        // The two persistent states of the linear mixer. `AVec::zeroed` already
        // makes them blank: a new `Runner` does not need `reset`.
        let (dn_conv_stride, dn_rec_stride, n_delta) = match delta {
            Some(d) => (
                d.shape.conv_dim * d.shape.conv_kernel,
                crate::jit::recurrence::state_floats(d.recurrent_stride)
                    + carry_floats(
                        d.shape.num_v_heads,
                        d.shape.head_k_dim,
                        d.shape.value_dim / d.shape.num_v_heads.max(1),
                    ),
                d.n_layers,
            ),
            None => (0, 0, 0),
        };
        let runner = Self {
            execution_options,
            execution: None,
            execution_session: crate::jit::execution::ExecutionSession::new(),
            generated_argmax: Box::new(0),
            generation_tokens: crate::core::avec::AVec::new(),
            argmax_valid: false,
            sched,
            layer_hidden: Box::default(),
            shape,
            n_layers,
            kv: crate::core::avec::AVec::zeroed(kv_total),
            kv_offsets,
            kv_strides,
            kv_reserve_tokens: budget.kv_reserve_tokens,
            kv_r16,
            // One set per distinct `rotary_ndims`, converted to bf16 **once**.
            // Sets not declared by `geometries` are not retained: a
            // layer requesting one would be refused by name.
            ropes: {
                let mut v: Vec<(
                    usize,
                    crate::core::avec::AVec<u16>,
                    crate::core::avec::AVec<u16>,
                )> = Vec::new();
                for t in tables.iter().filter(|t| !t.sliding) {
                    let rn = t.rotary_ndims;
                    if !geometries.iter().any(|&(_, r)| r == rn)
                        || v.iter().any(|(r, _, _)| *r == rn)
                    {
                        continue;
                    }
                    let want = budget.kv_reserve_tokens * (rn / 2);
                    v.push((
                        rn,
                        crate::core::avec::AVec::from_vec(
                            t.cos[..want].iter().copied().map(to_bf16).collect(),
                        ),
                        crate::core::avec::AVec::from_vec(
                            t.sin[..want].iter().copied().map(to_bf16).collect(),
                        ),
                    ));
                }
                v
            },
            rope_sliding: tables.iter().find(|t| t.sliding).map(|t| {
                let want = budget.kv_reserve_tokens * (t.rotary_ndims / 2);
                (
                    crate::core::avec::AVec::from_vec(
                        t.cos[..want].iter().copied().map(to_bf16).collect(),
                    ),
                    crate::core::avec::AVec::from_vec(
                        t.sin[..want].iter().copied().map(to_bf16).collect(),
                    ),
                )
            }),
            logits: crate::core::avec::AVec::zeroed(logits_buffer_size(budget.vocab)),
            vocab: budget.vocab,
            pos: 0,
            dn_conv: crate::core::avec::AVec::zeroed(n_delta * dn_conv_stride),
            dn_conv_stride,
            dn_recurrent: crate::core::avec::AVec::zeroed(n_delta * dn_rec_stride),
            dn_rec_stride,
            qwen4_ngram: Vec::new(),
            qsa_words,
            qsa_tail,
            qsa_rope,
            mtp: None,
        };
        Ok(runner)
    }

    /// Reserved bytes — layer buffers, KV, RoPE tables, logits, and the
    /// persistent states of the GatedDeltaNet mixers.
    pub fn reserved_bytes(&self) -> usize {
        self.sched.reserved_bytes()
            + 2 * self.layer_hidden.len()
            + 2 * (self.kv.len()
                + self
                    .ropes
                    .iter()
                    .map(|(_, c, s)| c.len() + s.len())
                    .sum::<usize>()
                + self
                    .rope_sliding
                    .as_ref()
                    .map_or(0, |(c, s)| c.len() + s.len())
                + self.logits.len())
            + 4 * (self.dn_conv.len()
                + self.dn_recurrent.len()
                + self.qsa_tail.len()
                + self.qsa_rope.0.len()
                + self.qsa_rope.1.len())
    }

    pub(crate) fn enable_layer_hidden(&mut self) {
        self.layer_hidden = vec![0; self.n_layers * self.shape.hidden].into_boxed_slice();
    }

    /// BF16 residual rows from the most recent prefill, in layer order, if enabled at mount.
    pub fn layer_hidden(&self) -> &[u16] {
        &self.layer_hidden
    }

    /// The hidden state of the last row of the last pass after the final norm (what the language
    /// head reads: an embedding model's vector), bf16: the final norm writes it at the start of
    /// `x_norm`.
    pub fn final_hidden(&mut self) -> Vec<u16> {
        let h = self.shape.hidden;
        self.sched.buffers().x_norm[..h].to_vec()
    }

    /// Number of lines that the buffers of this `Runner` can carry in one pass.
    ///
    /// Exposed so the caller knows whether it can **reuse** this `Runner`
    /// for a wider pass — the bidirectional embedding needs it, which
    /// requires a single pass.
    pub fn max_batch(&self) -> usize {
        self.sched.max_batch()
    }

    /// Positions already consumed.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Starts from an empty KV **and pristine DeltaNet states**, without
    /// reallocating anything. This is the **start of a prompt**.
    ///
    /// Resetting both states is not a precaution: it is the
    /// only thing that plays for them the role that `cached_len` plays for the KV.
    /// Stale KV is never re-read — the read stops at `cached_len`.
    /// The state of a causal conv and the recurrent state, however, are **independent
    /// of the context** and **always read, in full, from the first position**.
    /// A second prompt launched without this `fill(0.0)` would continue the recurrence of
    /// the first: the text would remain plausible and be wrong, with no
    /// signal — no error, no NaN, no bound exceeded.
    ///
    /// `fill` does not allocate: the two `Vec` keep their length. And the call
    /// is at **launch** of the prompt, never during prefill nor decode.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.argmax_valid = false;
        // Logical reset invalidates every KV row; scratch buffers are overwritten
        // before use. No participant remains after a failed collective returns.
        unsafe {
            self.execution_session.after_model_reset();
        }
        self.dn_conv.fill(0.0);
        self.dn_recurrent.fill(0.0);
        if let Some(q) = self.sched.qwen4_buffers_mut() {
            q.reset();
        }
        for n in &mut self.qwen4_ngram {
            n.reset();
        }
        self.qsa_tail.fill(0.0);
        self.mtp_reset();
    }

    /// Qwen4: the n-gram tables of the PLE layers, in their order (one per PLE layer of the shape).
    pub fn set_qwen4_ngram(&mut self, tables: Vec<crate::jit::qwen4::Ngram>) -> Result<()> {
        let want = self.shape.qwen4.map_or(0, |q| q.ple_layers);
        let width = self.shape.qwen4.map_or(0, |q| q.ple_dim);
        if tables.len() != want || tables.iter().any(|t| t.width() != width) {
            return Err(HerbertError::Backend(format!(
                "qwen4_moe: {} n-gram tables for {want} PLE layers of {width}",
                tables.len()
            )));
        }
        self.qwen4_ngram = tables;
        self.qwen4_ngram_jit()?;
        Ok(())
    }

    /// `Knobs::ple_jit`: the emitted gather set up when every table comes from a Q4 or int8 file
    /// the gather reads (its mapping advised random, its history `eos`); the host path
    /// otherwise (said).
    fn qwen4_ngram_jit(&mut self) -> Result<()> {
        if let Some(b) = self.sched.qwen4_buffers_mut() {
            b.ngram = None;
        }
        let Some(first) = self.qwen4_ngram.first() else {
            return Ok(());
        };
        if !crate::jit::knobs::knobs().ple_jit {
            eprintln!("[qwen4] n-gram rows: host gather (ple.jit=0)");
            return Ok(());
        }
        let x86 = cfg!(target_arch = "x86_64")
            && crate::core::isa::feature("avx2")
            && crate::core::isa::feature("f16c");
        let (ngram, heads_per_ngram, eos) = first.geometry();
        let mut spec: Option<crate::jit::execution::abi::Qwen4NgramSpec> = None;
        let mut layers: Vec<u64> = Vec::new();
        let mut maps = Vec::new();
        for n in &self.qwen4_ngram {
            let Some((map, t)) = n.jit_table() else {
                eprintln!("[qwen4] n-gram rows: host gather (bf16 shards)");
                return Ok(());
            };
            let codec = match t.codec {
                crate::jit::ngramq::Codec::Q4 { block } => {
                    crate::jit::execution::abi::Qwen4NgramCodec::Q4 { block }
                }
                crate::jit::ngramq::Codec::Int8 => {
                    crate::jit::execution::abi::Qwen4NgramCodec::Int8
                }
                c => {
                    eprintln!(
                        "[qwen4] n-gram rows: host gather (codec {} not emitted)",
                        c.name()
                    );
                    return Ok(());
                }
            };
            let s = crate::jit::execution::abi::Qwen4NgramSpec {
                ngram,
                heads_per_ngram,
                layers: self.qwen4_ngram.len(),
                dim: t.dim,
                codec,
                eos,
                rows_only: false,
            };
            if spec.is_some_and(|p| p != s)
                || n.geometry() != (ngram, heads_per_ngram, eos)
                || s.record_bytes() != t.record_bytes()
            {
                eprintln!("[qwen4] n-gram rows: host gather (tables of different geometries)");
                return Ok(());
            }
            spec = Some(s);
            let (mult, sizes, offsets) = n.hash_constants();
            layers.push(map.as_ptr() as u64 + t.offset as u64);
            layers.push(0);
            layers.extend(mult.iter().map(|&v| v as u64));
            layers.extend(sizes.iter().map(|&v| v as u64));
            layers.extend(offsets.iter().map(|&v| v as u64));
            if !maps
                .iter()
                .any(|m: &std::sync::Arc<memmap2::Mmap>| std::sync::Arc::ptr_eq(m, map))
            {
                maps.push(map.clone());
            }
        }
        let spec = spec.expect("a table");
        if !x86 {
            eprintln!("[qwen4] n-gram rows: host gather (the emitted gather needs x86-64 with AVX2 and F16C)");
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if let Err(e) = crate::jit::arch::x86::execution::ngram::supported(&spec) {
            eprintln!("[qwen4] n-gram rows: host gather ({})", e.0);
            return Ok(());
        }
        let mut place = "the file's mapping, advised random";
        if crate::jit::knobs::knobs().ple_ram && maps.len() == 1 {
            // `ple.read=ram`: the whole file in an anonymous buffer, read once here; the
            // descriptors rebased onto it.
            match ram_copy(&maps[0], self.qwen4_ngram[0].table_file().map(|f| &**f)) {
                Ok(ram) => {
                    let (from, to) = (maps[0].as_ptr() as u64, ram.as_ptr() as u64);
                    let words = spec.layer_words();
                    for l in 0..spec.layers {
                        layers[l * words] = layers[l * words] - from + to;
                    }
                    maps = vec![ram];
                    place = "memory (ple.read=ram)";
                }
                Err(e) => eprintln!(
                    "[qwen4] n-gram rows: ple.read=ram refused ({e}); the mapping instead"
                ),
            }
        }
        #[cfg(unix)]
        if place.starts_with("the file") {
            for m in &maps {
                // A hint outside the hot path: its failure changes nothing but the time.
                let _ = m.advise(memmap2::Advice::Random);
            }
        }
        let mut jit = crate::jit::schedule::qwen4::NgramJit {
            spec,
            layers,
            hist: crate::core::avec::AVec::zeroed(ngram),
            maps,
        };
        jit.reset();
        eprintln!(
            "[qwen4] n-gram rows: emitted gather ({:?}, {} layer(s), {} heads of {}, from {place})",
            spec.codec,
            spec.layers,
            spec.heads(),
            spec.dim
        );
        let b = self
            .sched
            .qwen4_buffers_mut()
            .ok_or_else(|| HerbertError::Backend("qwen4_moe: no Qwen4 buffers".into()))?;
        b.ngram = Some(jit);
        Ok(())
    }

    /// Whether the n-gram rows are gathered by the emitted kernels (the host then writes no PLE
    /// input).
    pub(crate) fn ngram_emitted(&self) -> bool {
        self.sched
            .qwen4_buffers()
            .is_some_and(|b| b.ngram.is_some())
    }

    /// The n-gram history of each PLE layer, `(prev, seg)` (the emitted gather's buffer, or each
    /// host table's).
    pub(crate) fn ngram_context(&self) -> Vec<(Vec<u32>, usize)> {
        match self.sched.qwen4_buffers().and_then(|b| b.ngram.as_ref()) {
            Some(j) => self.qwen4_ngram.iter().map(|_| j.context()).collect(),
            None => self.qwen4_ngram.iter().map(|n| n.context()).collect(),
        }
    }

    /// [`Self::ngram_context`] written into `slots` (no allocation).
    pub(crate) fn ngram_context_into(&self, slots: &mut [(Vec<u32>, usize)]) {
        let jit = self.sched.qwen4_buffers().and_then(|b| b.ngram.as_ref());
        for (slot, n) in slots.iter_mut().zip(&self.qwen4_ngram) {
            match jit {
                Some(j) => {
                    let k = j.spec.ngram - 1;
                    for (d, &h) in slot.0.iter_mut().zip(&j.hist[..k]) {
                        *d = h as u32;
                    }
                    slot.1 = j.hist[k] as usize;
                }
                None => {
                    let (prev, seg) = n.context();
                    slot.0.copy_from_slice(&prev);
                    slot.1 = seg;
                }
            }
        }
    }

    /// The history of [`Self::ngram_context`] put back.
    pub(crate) fn ngram_set_context(&mut self, slots: &[(Vec<u32>, usize)]) {
        if let Some(j) = self
            .sched
            .qwen4_buffers_mut()
            .and_then(|b| b.ngram.as_mut())
        {
            if let Some(s) = slots.first() {
                j.set_context(&s.0, s.1);
            }
            return;
        }
        for (n, slot) in self.qwen4_ngram.iter_mut().zip(slots) {
            n.set_context(&slot.0, slot.1);
        }
    }

    /// Qwen4: the PLE input of each PLE layer, written by [`Self::qwen4_feed`].
    fn qwen4_inputs(&mut self) -> Vec<(*mut u16, usize)> {
        match self.sched.qwen4_buffers_mut() {
            Some(b) => b
                .ple_e
                .iter_mut()
                .map(|e| (e.as_mut_ptr(), e.len()))
                .collect(),
            None => Vec::new(),
        }
    }

    /// Rewinds the state to its first `p` positions, without copying: the KV
    /// rows beyond `p` are never read again and the next call overwrites them
    /// (the KV append writes the R16 copies too). Refused on a model with a
    /// recurrent state (DeltaNet does not go backwards) and beyond the current
    /// position. The prefix cache of the server.
    pub fn truncate(&mut self, p: usize) -> Result<()> {
        if p > self.pos {
            return Err(HerbertError::Backend(format!(
                "truncate refused — p={p} beyond the state ({} positions)",
                self.pos
            )));
        }
        if p < self.pos && self.has_recurrence() {
            return Err(HerbertError::Backend(
                "truncate refused — the recurrent state (DeltaNet) does not go backwards"
                    .to_string(),
            ));
        }
        if self.execution_session.needs_reset() {
            return Err(HerbertError::Backend(
                "truncate refused — a failed call needs a reset first".to_string(),
            ));
        }
        if p < self.pos {
            self.pos = p;
            self.argmax_valid = false;
        }
        Ok(())
    }

    // ── The state snapshot ──────────────────────────────────────────

    /// Reserves an [`Instantaneous`] for this `Runner`, sized to
    /// `max_positions` positions.
    ///
    /// **This is the only allocation point for the prefix cache**, to be called at
    /// setup (the adapter reserves its N slots once): neither capture nor
    /// restoration allocate afterwards.
    pub fn snapshot_reserve(&self, max_positions: usize) -> Instantaneous {
        let mut snap_offsets = Vec::with_capacity(self.n_layers + 1);
        let mut snap_positions = Vec::with_capacity(self.n_layers);
        let mut total = 0usize;
        snap_offsets.push(0);
        for l in 0..self.n_layers {
            let cap = if self.kv_strides[l] == 0 {
                0
            } else {
                self.kv_reserve_tokens.min(max_positions)
            };
            snap_positions.push(cap);
            let hd = self.layer_head_dim(l);
            total += 2 * self.shape.n_kv_heads * cap * hd;
            snap_offsets.push(total);
        }
        Instantaneous {
            kv_offsets: self.kv_offsets.clone(),
            snap_offsets,
            snap_positions,
            kv: vec![0; total],
            dn_conv: vec![0.0; self.dn_conv.len()],
            dn_recurrent: vec![0.0; self.dn_recurrent.len()],
            logits: vec![0; self.logits.len()],
            pos: 0,
            is_filled: false,
        }
    }

    /// `head_dim` reserved for layer `l` — `0` on a layer without cache.
    fn layer_head_dim(&self, l: usize) -> usize {
        if self.kv_strides[l] == 0 {
            0
        } else {
            self.kv_strides[l] / self.kv_reserve_tokens
        }
    }

    /// The snapshot is valid only for the geometry that reserved it: the same
    /// KV layout (thus the same reservation and the same pass) and the same
    /// DeltaNet state lengths. A `Runner` rebuilt larger has
    /// other offsets — the snapshot taken before is expired, specifically.
    fn compatible_snapshot(&self, s: &Instantaneous) -> Result<()> {
        // Qwen4: the PLE's conv and n-gram histories are not in an `Instantaneous` (the server
        // takes them through `Recurrence`, its snapshots and pins; the `Instantaneous` is
        // Gemma's side slot and the chat's save).
        if self.shape.qwen4.is_some() {
            return Err(HerbertError::Backend("qwen4_moe: an Instantaneous does not hold the PLE's histories (use the Recurrence snapshots)".to_string()));
        }
        // A snapshot read from a file: its own offsets inside its KV must hold the positions it
        // claims, layer by layer, before anything is sliced with them.
        let nkv = self.shape.n_kv_heads;
        let inside = s.snap_offsets.len() == self.n_layers + 1
            && s.snap_positions.len() == self.n_layers
            && (0..self.n_layers).all(|l| {
                self.kv_strides[l] == 0
                    || (s.pos <= s.snap_positions[l]
                        && s.snap_positions[l]
                            .checked_mul(self.layer_head_dim(l) * 2 * nkv)
                            .and_then(|n| n.checked_add(s.snap_offsets[l]))
                            .is_some_and(|end| end <= s.kv.len()))
            });
        if !inside
            || s.kv_offsets != self.kv_offsets
            || s.dn_conv.len() != self.dn_conv.len()
            || s.dn_recurrent.len() != self.dn_recurrent.len()
            || s.logits.len() != self.logits.len()
        {
            return Err(HerbertError::Backend(
                "backend_jit: the snapshot has been reserved for a different Runner \
                 geometry (KV cache, pass, or model differ) — reclaim it after any \
                 reconstruction"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Copies the current state into `s`: the `pos` first positions of every
    /// owning layer's KV, the DeltaNet states, the last token's logits, `pos`.
    /// No allocation.
    ///
    /// Named refusal if a layer holds more positions than the snapshot's
    /// reserve (`max_positions` too short for this state) — never any
    /// silent truncation.
    pub fn snapshot_take(&self, s: &mut Instantaneous) -> Result<()> {
        if self.execution_session.needs_reset() {
            return Err(HerbertError::Backend(
                "cannot snapshot failed execution before reset or restoration".into(),
            ));
        }
        self.compatible_snapshot(s)?;
        // Invalidated BEFORE the first copy: a grab that fails
        // halfway (slot too short, layer N) would otherwise leave a slot
        // half old half new, still marked valid.
        s.is_filled = false;
        for l in 0..self.n_layers {
            let st = self.kv_strides[l];
            if st == 0 {
                continue;
            }
            let hd = self.layer_head_dim(l);
            let used = self.pos;
            if used > s.snap_positions[l] {
                return Err(HerbertError::Backend(format!(
                    "backend_jit: snapshot rejected — layer {l} holds {used} \
                     positions, the slot buffer holds {} (increase positions_max)",
                    s.snap_positions[l]
                )));
            }
            let snap_st = s.snap_positions[l] * hd;
            let (src_at, dst_at) = (self.kv_offsets[l], s.snap_offsets[l]);
            // Keys then values: both halves have the same layout.
            for half in 0..2 {
                let src0 = src_at + half * self.shape.n_kv_heads * st;
                let dst0 = dst_at + half * self.shape.n_kv_heads * snap_st;
                for h in 0..self.shape.n_kv_heads {
                    let n = used * hd;
                    s.kv[dst0 + h * snap_st..dst0 + h * snap_st + n]
                        .copy_from_slice(&self.kv[src0 + h * st..src0 + h * st + n]);
                }
            }
        }
        s.dn_conv.copy_from_slice(&self.dn_conv);
        s.dn_recurrent.copy_from_slice(&self.dn_recurrent);
        s.logits.copy_from_slice(&self.logits);
        s.pos = self.pos;
        s.is_filled = true;
        Ok(())
    }

    /// Restores the state of `s` **truncated to `p` positions** (`p ≤ s.pos()`), in
    /// place of the current state. No allocation. After this return, the `Runner`
    /// is exactly "a prompt of `p` tokens has just been prefilled":
    /// `continue_prefill`/`step` chain.
    ///
    /// Named refusals — never a silent partial restoration:
    /// - empty snapshot or of a different shape;
    /// - `p > s.pos()` (the state does not go that far);
    /// - `p < s.pos()` on a recurrent state model (DeltaNet does not go backwards: the state is
    ///   that of `s.pos()`, exactly).
    pub fn restore_from(&mut self, s: &Instantaneous, p: usize) -> Result<()> {
        self.compatible_snapshot(s)?;
        if !s.is_filled {
            return Err(HerbertError::Backend(
                "backend_jit: restoration refused — snapshot is empty".to_string(),
            ));
        }
        if p > s.pos {
            return Err(HerbertError::Backend(format!(
                "backend_jit: restoration refused — p={p} beyond snapshot  ({} \
                 positions)",
                s.pos
            )));
        }
        if p < s.pos && self.has_recurrence() {
            return Err(HerbertError::Backend(format!(
                "backend_jit: restoration refused — the recurrent state (DeltaNet) is \
                 at position {}, it does not revert to p={p}; only an EXACT prefix is \
                 restorable on this model",
                s.pos
            )));
        }
        for l in 0..self.n_layers {
            let st = self.kv_strides[l];
            if st == 0 {
                continue;
            }
            let hd = self.layer_head_dim(l);
            // Only the first `p` positions count: beyond `p`, nothing will ever be read again.
            let used = p;
            let snap_st = s.snap_positions[l] * hd;
            let (dst_at, src_at) = (self.kv_offsets[l], s.snap_offsets[l]);
            let nkv = self.shape.n_kv_heads;
            for half in 0..2 {
                let dst0 = dst_at + half * nkv * st;
                let src0 = src_at + half * nkv * snap_st;
                for h in 0..nkv {
                    let n = used * hd;
                    let snap = &s.kv[src0 + h * snap_st..src0 + h * snap_st + n];
                    let live = &mut self.kv[dst0 + h * st..dst0 + h * st + n];
                    // Only from the first position that differs. The R16 copies
                    // hold the bytes of the cache for the positions written since
                    // the last rebuild: the KV append writes both, a restoration
                    // rebuilds both from `from`, a lane swap rebuilds `0..held`
                    // only ([`Runner::lane_swap`]). Within those positions, one
                    // whose bytes are the snapshot's needs neither copy nor
                    // transpose — the common case of `--rewrite-history`, which
                    // restores every turn to a prefix the cache still holds.
                    let from = first_different_row(live, snap, hd);
                    if from == used {
                        continue;
                    }
                    live[from * hd..].copy_from_slice(&snap[from * hd..]);
                    if self.kv_r16 {
                        let (cache, copies) = self.kv.split_at_mut(dst_at + 2 * nkv * st);
                        let rows = &cache[dst0 + h * st..dst0 + h * st + n];
                        let copy =
                            &mut copies[half * nkv * st + h * st..half * nkv * st + (h + 1) * st];
                        if half == 0 {
                            transpose_keys_r16(rows, copy, hd, from, used);
                        } else {
                            transpose_values_r16(
                                rows,
                                copy,
                                hd,
                                self.kv_reserve_tokens,
                                from,
                                used,
                            );
                        }
                    }
                }
            }
        }
        self.dn_conv.copy_from_slice(&s.dn_conv);
        self.dn_recurrent.copy_from_slice(&s.dn_recurrent);
        self.logits.copy_from_slice(&s.logits);
        self.pos = p;
        self.argmax_valid = false;
        unsafe {
            self.execution_session.after_model_reset();
        }
        Ok(())
    }

    // ── The K/V of a prefix as bytes: the server's prefix cache on disk ──

    /// Calls `f` on the K/V rows of positions `0..n`, in order: per layer that
    /// owns a cache, its keys then its values, per KV head, `n · head_dim`
    /// bf16 each. The R16 copies are not part of it (rebuilt from the rows).
    fn kv_rows(&self, n: usize, mut f: impl FnMut(std::ops::Range<usize>)) {
        let nkv = self.shape.n_kv_heads;
        for l in 0..self.n_layers {
            let st = self.kv_strides[l];
            if st == 0 {
                continue;
            }
            let hd = self.layer_head_dim(l);
            for half in 0..2 {
                for h in 0..nkv {
                    let at = self.kv_offsets[l] + (half * nkv + h) * st;
                    f(at..at + n * hd);
                }
            }
            // Qwen4: the compressed keys of the QSA indexer, `qsa_words` per position (those of the
            // groups of the `n` positions; the incomplete group's are rewritten when it
            // completes).
            if self.qsa_words > 0 {
                let at = self.kv_offsets[l] + 2 * nkv * st;
                f(at..at + n * self.qsa_words);
            }
        }
    }

    /// The R16 copies of positions `0..n` rebuilt from the rows (AArch64
    /// block attention): after rows were written from outside the program.
    fn rebuild_r16(&mut self, n: usize) {
        if !self.kv_r16 {
            return;
        }
        let nkv = self.shape.n_kv_heads;
        for l in 0..self.n_layers {
            let st = self.kv_strides[l];
            if st == 0 {
                continue;
            }
            let hd = self.layer_head_dim(l);
            let at = self.kv_offsets[l];
            let (cache, copies) = self.kv.split_at_mut(at + 2 * nkv * st);
            for half in 0..2 {
                for h in 0..nkv {
                    let rows = &cache[at + (half * nkv + h) * st..][..n * hd];
                    let copy = &mut copies[(half * nkv + h) * st..][..st];
                    if half == 0 {
                        transpose_keys_r16(rows, copy, hd, 0, n);
                    } else {
                        transpose_values_r16(rows, copy, hd, self.kv_reserve_tokens, 0, n);
                    }
                }
            }
        }
    }

    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) fn clear_test_kv(&mut self) {
        // Reset normally invalidates rows without zeroing them. A raw state
        // comparison must start each arm with identical padding, including
        // the unwritten compressed key of an incomplete QSA group.
        self.kv.fill(0);
    }

    /// The bytes of the K/V of positions `0..n` (little endian, the order of
    /// `Self::kv_rows`), as [`Self::kv_load`] takes them back. Refused
    /// beyond the current position.
    pub fn kv_save(&self, n: usize) -> Result<Vec<u8>> {
        if n > self.pos {
            return Err(HerbertError::Backend(format!(
                "kv_save of {n} positions past the position {}",
                self.pos
            )));
        }
        if self.execution_session.needs_reset() {
            return Err(HerbertError::Backend(
                "kv_save refused — a failed call needs a reset first".into(),
            ));
        }
        let mut out = Vec::new();
        self.kv_rows(n, |r| out.extend_from_slice(le_bytes(&self.kv[r])));
        Ok(out)
    }

    /// The bytes of [`Self::kv_save`]`(n)` written back: the state is then
    /// those `n` positions (the logits are those of before: at least one token
    /// is fed before sampling). Refused on a model with DeltaNet layers, whose
    /// state is not its K/V alone.
    pub fn kv_load(&mut self, n: usize, bytes: &[u8]) -> Result<()> {
        if self.has_recurrence() {
            return Err(HerbertError::Backend(
                "kv_load refused — the recurrent state (DeltaNet) is not in the K/V".into(),
            ));
        }
        if n >= self.kv_reserve_tokens {
            return Err(HerbertError::Backend(format!(
                "kv_load of {n} positions: {} reserved",
                self.kv_reserve_tokens
            )));
        }
        let mut ranges = Vec::new();
        self.kv_rows(n, |r| ranges.push(r));
        let total: usize = ranges.iter().map(|r| 2 * r.len()).sum();
        if total != bytes.len() {
            return Err(HerbertError::Backend(format!(
                "kv_load of {n} positions: {} bytes, {total} expected",
                bytes.len()
            )));
        }
        let mut at = 0;
        for r in ranges {
            let len = 2 * r.len();
            le_bytes_mut(&mut self.kv[r]).copy_from_slice(&bytes[at..at + len]);
            at += len;
        }
        self.rebuild_r16(n);
        self.pos = n;
        self.argmax_valid = false;
        unsafe {
            self.execution_session.after_model_reset();
        }
        Ok(())
    }

    /// The bytes of [`Self::kv_save`]`(n)` written back over the first `n`
    /// positions of the live K/V, the R16 copies rebuilt, nothing else
    /// touched: on a DeltaNet model, [`Self::recurrence_restore`] of the
    /// snapshot taken at `n` follows (it sets the position). The K/V of a
    /// prefix kept apart from the lanes (herbert-serve's pins).
    pub fn kv_put(&mut self, n: usize, bytes: &[u8]) -> Result<()> {
        if n >= self.kv_reserve_tokens {
            return Err(HerbertError::Backend(format!(
                "kv_put of {n} positions: {} reserved",
                self.kv_reserve_tokens
            )));
        }
        let mut ranges = Vec::new();
        self.kv_rows(n, |r| ranges.push(r));
        let total: usize = ranges.iter().map(|r| 2 * r.len()).sum();
        if total != bytes.len() {
            return Err(HerbertError::Backend(format!(
                "kv_put of {n} positions: {} bytes, {total} expected",
                bytes.len()
            )));
        }
        let mut at = 0;
        for r in ranges {
            let len = 2 * r.len();
            le_bytes_mut(&mut self.kv[r]).copy_from_slice(&bytes[at..at + len]);
            at += len;
        }
        self.rebuild_r16(n);
        Ok(())
    }

    // ── The state of a DeltaNet model apart from its K/V: snapshots, lanes ──

    /// The positions a prompt's call must start on for its rows to have the
    /// bits of one call over the whole prompt. 1 by default everywhere
    /// (Ryzen 9 9900X, M3 Ultra, M5: any split of a ~300-token prompt, Gemma 4 and
    /// Qwen3.5, gives the logits and the K/V of one call): the block
    /// attention's tiles and the DeltaNet chunks sit on multiples of sixteen
    /// positions, not on the call's first row, a chunk a call leaves open
    /// carried to the next one. 16 when the matrix GEMM's residue rows from
    /// two to `tail_rows` run on `bfmlal` (`--gemm-tail-mac bfmlal`; one row,
    /// or `bfdot`, has the tile's bits): which rows are residue depends on
    /// where the call ends.
    pub fn block_align(&self) -> usize {
        #[cfg(target_arch = "aarch64")]
        {
            let k = crate::jit::knobs::knobs();
            let tails = crate::jit::arch::aarch64::gemm_sme::available()
                && k.gemm_matrix
                && k.neon.tail_rows > k.neon.tail_bfdot_max
                && k.neon.tail_mac == crate::jit::emit::NeonMac::BfMlal;
            if tails {
                return 16;
            }
        }
        1
    }

    /// Whether the state holds DeltaNet states (it then cannot be cut back): a recurrent state, or
    /// the conv state alone of LFM2's short convolution.
    pub fn has_recurrence(&self) -> bool {
        !self.dn_recurrent.is_empty() || !self.dn_conv.is_empty()
    }

    /// Reserves a [`Recurrence`] for this `Runner`: the only allocation of one.
    pub fn recurrence_reserve(&self) -> Recurrence {
        let ple = self
            .sched
            .qwen4_buffers()
            .map_or(0, |b| b.ple_state.iter().map(|v| v.len()).sum());
        Recurrence {
            dn_conv: vec![0.0; self.dn_conv.len()],
            dn_recurrent: vec![0.0; self.dn_recurrent.len()],
            logits: vec![0; self.logits.len()],
            pos: 0,
            is_filled: false,
            ple: vec![0.0; ple],
            ngram: self.ngram_context(),
            qsa: vec![0.0; self.qsa_tail.len()],
            mtp_tail: self.mtp_tail().to_vec(),
        }
    }

    /// The DeltaNet states, the logits and the position into `r`; the K/V
    /// stays where it is. No allocation.
    pub fn recurrence_take(&self, r: &mut Recurrence) -> Result<()> {
        if self.execution_session.needs_reset() {
            return Err(HerbertError::Backend(
                "cannot snapshot failed execution before reset or restoration".into(),
            ));
        }
        self.compatible_recurrence(r)?;
        r.dn_conv.copy_from_slice(&self.dn_conv);
        r.dn_recurrent.copy_from_slice(&self.dn_recurrent);
        r.logits.copy_from_slice(&self.logits);
        // Qwen4: the PLE's conv histories and n-gram histories go with the DeltaNet's states.
        if let Some(b) = self.sched.qwen4_buffers() {
            let mut at = 0;
            for v in &b.ple_state {
                r.ple[at..at + v.len()].copy_from_slice(v);
                at += v.len();
            }
        }
        self.ngram_context_into(&mut r.ngram);
        r.qsa.copy_from_slice(&self.qsa_tail);
        r.mtp_tail.copy_from_slice(self.mtp_tail());
        r.pos = self.pos;
        r.is_filled = true;
        Ok(())
    }

    /// `r` back into the state, with the K/V as it is (its first `r.pos()`
    /// positions must be those `r` was taken with): the position it stands for.
    pub fn recurrence_restore(&mut self, r: &Recurrence) -> Result<usize> {
        self.compatible_recurrence(r)?;
        if !r.is_filled {
            return Err(HerbertError::Backend(
                "backend_jit: restoration refused — snapshot is empty".into(),
            ));
        }
        self.dn_conv.copy_from_slice(&r.dn_conv);
        self.dn_recurrent.copy_from_slice(&r.dn_recurrent);
        self.logits.copy_from_slice(&r.logits);
        if let Some(b) = self.sched.qwen4_buffers_mut() {
            let mut at = 0;
            for v in &mut b.ple_state {
                let n = v.len();
                v.copy_from_slice(&r.ple[at..at + n]);
                at += n;
            }
        }
        self.ngram_set_context(&r.ngram);
        self.qsa_tail.copy_from_slice(&r.qsa);
        self.mtp_tail_put(&r.mtp_tail);
        self.pos = r.pos;
        self.argmax_valid = false;
        unsafe {
            self.execution_session.after_model_reset();
        }
        Ok(r.pos)
    }

    fn compatible_recurrence(&self, r: &Recurrence) -> Result<()> {
        let ple = self
            .sched
            .qwen4_buffers()
            .map_or(0, |b| b.ple_state.iter().map(|v| v.len()).sum::<usize>());
        if r.dn_conv.len() != self.dn_conv.len()
            || r.dn_recurrent.len() != self.dn_recurrent.len()
            || r.logits.len() != self.logits.len()
            || r.ple.len() != ple
            || r.qsa.len() != self.qsa_tail.len()
            || r.mtp_tail.len() != self.mtp_tail().len()
            || r.ngram.len() != self.qwen4_ngram.len()
            || r.ngram
                .iter()
                .zip(&self.qwen4_ngram)
                .any(|(a, n)| a.0.len() != n.context().0.len())
        {
            return Err(HerbertError::Backend(
                "backend_jit: the snapshot has been reserved for a different Runner".into(),
            ));
        }
        Ok(())
    }

    /// Reserves a [`KvLane`]: the K/V rows of every owning layer at the whole
    /// reservation, without the R16 copies.
    pub fn lane_reserve(&self) -> KvLane {
        let mut len = 0;
        self.kv_rows(self.kv_reserve_tokens, |r| len += r.len());
        KvLane {
            kv: vec![0; len],
            mtp: vec![0; self.mtp_lane_len()],
        }
    }

    /// The live K/V and `lane` exchanged: the first `max(live, held)`
    /// positions of each layer and head, `live` the positions the live cache
    /// holds, `held` those of the lane; the R16 copies rebuilt for the `held`
    /// positions that came in. The DeltaNet states and the position are left
    /// as they are (restored or reset after). The bytes moved each way.
    pub fn lane_swap(&mut self, lane: &mut KvLane, live: usize, held: usize) -> Result<usize> {
        let n = live.max(held).min(self.kv_reserve_tokens);
        let mut ranges = Vec::new();
        self.kv_rows(self.kv_reserve_tokens, |r| ranges.push(r));
        if ranges.iter().map(|r| r.len()).sum::<usize>() != lane.kv.len() {
            return Err(HerbertError::Backend(
                "backend_jit: the lane has been reserved for a different Runner".into(),
            ));
        }
        let (mut at, mut moved) = (0, 0);
        for r in ranges {
            // Each range is `capacity · head_dim`: the first `n` rows of it.
            let rows = r.len() / self.kv_reserve_tokens * n;
            self.kv[r.start..r.start + rows].swap_with_slice(&mut lane.kv[at..at + rows]);
            (at, moved) = (at + r.len(), moved + 2 * rows);
        }
        if lane.mtp.len() == self.mtp_lane_len() && !lane.mtp.is_empty() {
            self.mtp_lane_swap(&mut lane.mtp, n);
        }
        self.rebuild_r16(held.min(self.kv_reserve_tokens));
        Ok(moved)
    }

    /// Qwen4: the positions the last attention layer of the last row saw beyond the dense part
    /// (empty while every position is visible), and the counts `[sparse selections, boundary
    /// ties]` since the mount (`herbert-jit-ids`).
    pub fn qsa_last_selection(&self) -> Option<(Vec<u32>, [u64; 2])> {
        let b = self.sched.qwen4_buffers()?;
        // The decode's counts, and those of the block prefill's rows.
        let rows = b
            .qsa_row_stats
            .chunks(2)
            .fold([0u64; 2], |acc, c| [acc[0] + c[0], acc[1] + c[1]]);
        Some((
            b.qsa_index[..b.qsa_count[0].min(b.qsa_index.len())].to_vec(),
            [b.qsa_stats[0] + rows[0], b.qsa_stats[1] + rows[1]],
        ))
    }

    /// Logits of the last pass, in bf16.
    pub fn logits(&self) -> &[u16] {
        &self.logits
    }
}

/// The bytes of bf16 words as they lie in memory: little endian on every
/// target of this crate (x86-64, AArch64, RISC-V), the order of the files.
fn le_bytes(w: &[u16]) -> &[u8] {
    const { assert!(cfg!(target_endian = "little")) };
    // SAFETY: the same memory, `u8` has no alignment and no invalid value.
    unsafe { std::slice::from_raw_parts(w.as_ptr().cast(), 2 * w.len()) }
}

/// [`le_bytes`], to write.
fn le_bytes_mut(w: &mut [u16]) -> &mut [u8] {
    // SAFETY: as `le_bytes`; every pair of bytes is a valid `u16`.
    unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr().cast(), 2 * w.len()) }
}

/// The first position (row of `hd` elements) where `live` and `snap` differ,
/// or their length in rows when they are equal.
fn first_different_row(live: &[u16], snap: &[u16], hd: usize) -> usize {
    live.chunks_exact(hd)
        .zip(snap.chunks_exact(hd))
        .position(|(a, b)| a != b)
        .unwrap_or(live.len() / hd)
}

/// The R16 copy of one head's keys for positions `from..to`, from its
/// head-major rows: what the KV append writes (`arch/aarch64/execution/kv.rs`).
fn transpose_keys_r16(keys: &[u16], copy: &mut [u16], hd: usize, from: usize, to: usize) {
    for j in from..to {
        for d in 0..hd {
            copy[r16_key(j, d, hd)] = keys[j * hd + d];
        }
    }
}

/// The R16 copy of one head's values (`Vᵀ`) for positions `from..to`.
fn transpose_values_r16(
    values: &[u16],
    copy: &mut [u16],
    hd: usize,
    capacity: usize,
    from: usize,
    to: usize,
) {
    for j in from..to {
        for d in 0..hd {
            copy[r16_value(j, d, capacity)] = values[j * hd + d];
        }
    }
}

/// Where key `j`, dimension `d` lives in the R16 copy of the keys of one KV
/// head: the positions are the columns, blocks of sixteen of them,
/// `[capacity/16][head_dim/2 pairs][16][2]`.
pub(crate) const fn r16_key(j: usize, d: usize, head_dim: usize) -> usize {
    (j / 16) * 16 * head_dim + (d / 2) * 32 + (j % 16) * 2 + d % 2
}

/// Where key `j`, dimension `d` lives in the R16 copy of the values of one KV
/// head: `Vᵀ`, the dimensions as columns, `[head_dim/16][capacity/2 pairs][16][2]`.
pub(crate) const fn r16_value(j: usize, d: usize, capacity: usize) -> usize {
    (d / 16) * 16 * capacity + (j / 2) * 32 + (d % 16) * 2 + j % 2
}

/// Round to even, like the epilogue `vcvtneps2bf16` of the kernels.
fn to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF).wrapping_add(lsb) >> 16) as u16
}

pub(crate) mod apart;
mod mounted;
mod mtp;
pub use apart::Standalone;
pub use mtp::MtpStats;

impl Runner {
    /// Number of layers of the mounted model.
    pub fn layer_count(&self) -> usize {
        self.n_layers
    }
}

/// `ple.read=ram`: `map`'s bytes copied into an anonymous mapping (huge pages advised), read by 16
/// threads at load; refused when `/proc/meminfo`'s MemAvailable does not hold it with 8 GiB to
/// spare.
fn ram_copy(
    map: &memmap2::Mmap,
    file: Option<&std::fs::File>,
) -> std::result::Result<std::sync::Arc<memmap2::Mmap>, String> {
    let len = map.len();
    let started = std::time::Instant::now();
    #[cfg(not(unix))]
    let _ = file;
    let avail = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| {
            m.lines()
                .find(|l| l.starts_with("MemAvailable:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map(|kb| kb * 1024)
        .ok_or("no MemAvailable in /proc/meminfo")?;
    let margin = 8u64 << 30;
    if (len as u64) + margin > avail {
        return Err(format!(
            "{len} bytes, {avail} available, a margin of {margin}"
        ));
    }
    let mut ram = memmap2::MmapMut::map_anon(len).map_err(|e| e.to_string())?;
    #[cfg(target_os = "linux")]
    let _ = ram.advise(memmap2::Advice::HugePage);
    let threads = 16;
    let chunk = len.div_ceil(threads).next_multiple_of(1 << 21).max(1 << 21);
    std::thread::scope(|s| {
        for (i, dst) in ram.chunks_mut(chunk).enumerate() {
            let src = &map[i * chunk..i * chunk + dst.len()];
            s.spawn(move || {
                // `pread` by pieces of 8 MiB (no page fault on the file's mapping), the mapping
                // when there is no file.
                #[cfg(unix)]
                if let Some(f) = file {
                    use std::os::unix::fs::FileExt;
                    if dst.chunks_mut(8 << 20).enumerate().all(|(k, d)| {
                        f.read_exact_at(d, (i * chunk + k * (8 << 20)) as u64)
                            .is_ok()
                    }) {
                        return;
                    }
                }
                dst.copy_from_slice(src);
            });
        }
    });
    let ram = ram.make_read_only().map_err(|e| e.to_string())?;
    eprintln!(
        "[qwen4] n-gram rows: {len} bytes read into memory in {:.1} s (MemAvailable was {avail})",
        started.elapsed().as_secs_f64()
    );
    Ok(std::sync::Arc::new(ram))
}
