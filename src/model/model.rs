//! What the loader builds: the model in memory, every matrix packed for the
//! emitted GEMM, every vector as the checkpoint stores it.
//!
//! For example, on Qwen3.5-4B: the embedding table `[248320, 2560]` bf16 (1.2 GiB),
//! 32 decoder layers (24 with a GatedDeltaNet mixer, 8 with attention), the
//! final norm, the language head (the embedding table packed R16 when tied),
//! and the RoPE tables for `max_position_embeddings` positions.

use crate::core::config::Config;
use crate::core::tensor::BF16;
use crate::model::weight::PackedBf16R16Weight;

pub struct Model {
    /// `[vocab, hidden]`, row-major bf16: one row is copied per token.
    pub embed_tokens: crate::core::avec::AVec<BF16>,
    pub decoder_layers: Vec<DecoderLayer>,
    /// The final RMSNorm weight, `[hidden]`.
    pub norm: crate::core::avec::AVec<BF16>,
    /// `[vocab, hidden]` packed R16: the last GEMM of a token, `N = vocab`.
    pub lm_head: PackedBf16R16Weight,
    pub(crate) mixed_head: Option<crate::model::weight::MixedHeadR16>,
    pub config: Config,
    /// `cos(pos · θ_i)`, `[max_position_embeddings, rotary_ndims / 2]` f32.
    pub cos_cache: crate::core::avec::AVec<f32>,
    /// `sin`, same layout.
    pub sin_cache: crate::core::avec::AVec<f32>,
    /// Gemma 4 only: the per-layer embeddings and the second RoPE table.
    pub gemma: Option<crate::model::gemma::GemmaModel>,
    /// SmolLM3: the tables of the layers without position, `[positions, NOPE_ROTARY_NDIMS / 2]`,
    /// cos 1 and sin 0.
    pub rope_nope: Option<(crate::core::avec::AVec<f32>, crate::core::avec::AVec<f32>)>,
    /// LFM3: the tables of the sliding layers (`rope_parameters.sliding_attention`, the whole head
    /// rotated), `[positions, rotary_ndims / 2]`; `cos_cache` and `sin_cache` are then the
    /// full layers' zero-tail tables.
    pub rope_sliding: Option<(crate::core::avec::AVec<f32>, crate::core::avec::AVec<f32>)>,
    /// Qwen4: the model's last gated mixer of the streams (`hyper_connection_mixer`, no
    /// injection), which feeds the head in place of the final norm.
    pub hc_mixer: Option<Hyper>,
    /// Qwen4: the checkpoint's multi-token prediction layer (`mtp.*`), loaded under `--tune
    /// mtp.draft=N` (N > 0).
    pub mtp: Option<Mtp>,
}

/// Qwen4's MTP (vLLM `qwen4_exp/*/mtp.py`): `x_s = fc_hidden · ((1 + w_h)·rms(H))_s + fc_embedding
/// · ((1 + w_e)·rms(e))` over the main model's streams `H` (one norm over the `hc · hidden` values)
/// and the next token's embedding `e`, then one attention + experts layer of the model's form and a
/// last mixer of the streams without injection before the head.
pub struct Mtp {
    pub layer: DecoderLayer,
    /// `fc_embedding`, `fc_hidden`, `[hidden, hidden]`.
    pub fc_embedding: PackedBf16R16Weight,
    pub fc_hidden: PackedBf16R16Weight,
    /// `pre_fc_norm_embedding` `[hidden]`, `pre_fc_norm_hidden` `[hc · hidden]`.
    pub norm_embedding: crate::core::avec::AVec<BF16>,
    pub norm_hidden: crate::core::avec::AVec<BF16>,
    /// `mtp.hyper_connection_mixer`.
    pub mixer: Hyper,
}

/// Qwen4: one gated mixer of the residual streams (`Qwen4MoeTextGatedResidual`).
pub struct Hyper {
    /// `hc_norm`, `[hc · hidden]`: the `(1 + w)` of each stream's RMS norm.
    pub norm: crate::core::avec::AVec<BF16>,
    /// `input_mix_weight_down`, `[lowrank, hc · hidden]`.
    pub down: PackedBf16R16Weight,
    /// `block_inject_weight`, `[hc, hc · hidden]`, zero-padded to sixteen rows; `None` on the
    /// model's last mixer.
    pub inject: Option<PackedBf16R16Weight>,
    /// `input_mix_weight_up`, `[hc · hidden, lowrank]`.
    pub up: PackedBf16R16Weight,
}

/// Qwen4: the n-gram embedding's layer (`Qwen4MoeTextPLELayer`), beyond its table (read on the
/// host).
pub struct Qwen4Ple {
    /// `key_proj`, `[hc · hidden, ple_dim]`, and `value_proj`, `[hidden, ple_dim]`.
    pub key: PackedBf16R16Weight,
    pub value: PackedBf16R16Weight,
    /// `norm_key`, `norm_query`, `norm_conv`, `[hc · hidden]` each.
    pub norm_key: crate::core::avec::AVec<BF16>,
    pub norm_query: crate::core::avec::AVec<BF16>,
    pub norm_conv: crate::core::avec::AVec<BF16>,
    /// `conv1d`, `[hc · hidden][taps]`, f32.
    pub conv: crate::core::avec::AVec<f32>,
}

/// Qwen4: what a layer adds, its two mixers of the streams and its PLE.
pub struct Qwen4Layer {
    pub attn: Hyper,
    pub mlp: Hyper,
    pub ple: Option<Qwen4Ple>,
    /// The QSA indexer, on the attention layers.
    pub indexer: Option<Qwen4Indexer>,
}

/// Qwen4: an attention layer's QSA indexer (`Qwen4MoeTextQSAIndexer`).
pub struct Qwen4Indexer {
    /// `index_qk_proj`, `[(heads + 1) · dim, hidden]`: the query heads then the key.
    pub qk: PackedBf16R16Weight,
    /// `q_layernorm`, `k_layernorm`, `[dim]`.
    pub q_norm: crate::core::avec::AVec<BF16>,
    pub k_norm: crate::core::avec::AVec<BF16>,
}

/// The `rotary_ndims` of a layer without position (SmolLM3): its first 16 pairs turn by an angle of
/// zero, the identity through the RoPE kernels of a partial rotation (a multiple of 32, as they
/// want).
pub const NOPE_ROTARY_NDIMS: usize = 32;

/// One decoder layer: `x += mixer(norm(x))` then `x += mlp(norm(x))`.
pub struct DecoderLayer {
    pub input_layernorm: crate::core::avec::AVec<BF16>,
    pub block: LayerBlock,
    pub post_attention_layernorm: crate::core::avec::AVec<BF16>,
    pub mlp: Mlp,
    /// Gemma 4 only.
    pub gemma: Option<crate::model::gemma::GemmaLayer>,
    /// `qwen3_5_moe` only, on its sparse layers: the experts. `mlp` is then the shared expert.
    pub qwen_moe: Option<QwenMoe>,
    /// LFM3 only.
    pub lfm3: Option<Lfm3Layer>,
    /// Qwen4 only.
    pub qwen4: Option<Qwen4Layer>,
}

/// What an LFM3 layer has beyond LFM2's.
pub struct Lfm3Layer {
    /// `post_operator_norm`, `[hidden]`: the mixer's output normed before its residual (empty
    /// without `use_sandwich_norm`).
    pub post_operator_norm: crate::core::avec::AVec<BF16>,
    /// `post_ffn_norm`, `[hidden]`: the MLP's output normed before its residual (empty without
    /// `use_sandwich_norm`).
    pub post_ffn_norm: crate::core::avec::AVec<BF16>,
    /// `self_attn.gate_proj`, `[num_heads, hidden]`: the gate of each head, `o_h · σ(g_h)` after
    /// the attention; empty on a `conv` layer.
    pub head_gate: PackedBf16R16Weight,
    /// The keys a `sliding_attention` layer sees, itself included; 0 on the full layers.
    pub window: usize,
}

/// The sparse MLP of a `qwen3_5_moe` layer beyond its shared expert (which is the layer's [`Mlp`]):
/// `y = Σ_k w_k · expert_k(x) + σ(shared_gate · x) · shared(x)`.
pub struct QwenMoe {
    /// `mlp.gate`, `[experts, hidden]`, kept exact in bf16 as sixteen-row matrices (a selection
    /// must not move with a quantization): block `b` holds the experts `16b..16b+15`.
    pub router: Vec<PackedBf16R16Weight>,
    /// `mlp.shared_expert_gate`, `[hidden]` bf16: the logit of the shared expert's gate.
    pub shared_gate: crate::core::avec::AVec<BF16>,
    /// Per expert: `[2 · inter, hidden]` (gate rows then up rows) and `[hidden, inter]`.
    pub gate_up: Vec<PackedBf16R16Weight>,
    pub down: Vec<PackedBf16R16Weight>,
    /// `lfm2_moe`: `feed_forward.expert_bias`, `[experts]` f32, added to the sigmoid scores for
    /// the choice only; empty elsewhere.
    pub expert_bias: crate::core::avec::AVec<f32>,
}

/// The mixer of a layer.
pub enum LayerBlock {
    Attention(Attention),
    GatedDeltaNet(GatedDeltaNet),
}

/// Grouped-query attention with per-head Q/K norms, partial RoPE and the
/// fused output gate.
pub struct Attention {
    /// `[2 · num_heads · head_dim, hidden]` with the gate: Q rows first, gate
    /// rows next, once the loader has permuted them.
    pub q_proj: PackedBf16R16Weight,
    /// `[num_kv_heads · head_dim, hidden]`.
    pub k_proj: PackedBf16R16Weight,
    pub v_proj: PackedBf16R16Weight,
    /// `[hidden, num_heads · head_dim]`.
    pub o_proj: PackedBf16R16Weight,
    /// `[head_dim]`, applied to every query head before RoPE.
    pub q_norm: crate::core::avec::AVec<BF16>,
    /// `[head_dim]`, applied to every key head before RoPE.
    pub k_norm: crate::core::avec::AVec<BF16>,
    /// Qwen2.5: the biases of `q_proj`, `k_proj`, `v_proj` (`[q_dim]`, `[kv_dim]`, `[kv_dim]`);
    /// empty elsewhere. With them, `q_norm` and `k_norm` are empty: the RoPE alone follows the
    /// projections.
    pub q_bias: crate::core::avec::AVec<BF16>,
    pub k_bias: crate::core::avec::AVec<BF16>,
    pub v_bias: crate::core::avec::AVec<BF16>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_ndims: usize,
}

/// The GatedDeltaNet mixer of the linear-attention layers.
pub struct GatedDeltaNet {
    /// `[2 · num_k_heads · head_k_dim + num_v_heads · head_v_dim, hidden]`: Q, K, V.
    pub in_proj_qkv: PackedBf16R16Weight,
    /// `[num_v_heads · head_v_dim, hidden]`: the output gate.
    pub in_proj_z: PackedBf16R16Weight,
    /// `[num_v_heads, hidden]` f32: the decay gate `α`.
    pub in_proj_a: crate::core::avec::AVec<f32>,
    /// `[num_v_heads, hidden]` f32: the update gate `β`.
    pub in_proj_b: crate::core::avec::AVec<f32>,
    /// `[conv_dim, conv_kernel]` f32: the depthwise causal conv.
    pub conv1d_weight: crate::core::avec::AVec<f32>,
    /// `[num_v_heads]` f32: `decay = exp(−exp(A_log) · softplus(α + dt_bias))`.
    pub a_log: crate::core::avec::AVec<f32>,
    /// `[num_v_heads]` f32.
    pub dt_bias: crate::core::avec::AVec<f32>,
    /// `[head_v_dim]`: the gated RMSNorm weight.
    pub norm_weight: crate::core::avec::AVec<BF16>,
    /// `[hidden, num_v_heads · head_v_dim]`.
    pub out_proj: PackedBf16R16Weight,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel_size: usize,
    /// Granite 4's Mamba2 in the DeltaNet's places (`Config::mamba`): `in_proj_qkv` is `[C | B |
    /// x]` (the conv's channels reordered from the checkpoint's `[x | B | C]` so that C, B, x
    /// sit where q, k, v do), `in_proj_z` the gate, `in_proj_a` the step `dt` (`in_proj_b`
    /// zeros, unused), `norm_weight` `[num_v_heads · head_v_dim]` (one norm over the whole
    /// width). Empty and false on Qwen3.5.
    pub mamba: bool,
    /// `[conv_dim]` f32, the conv's bias (Mamba2), in the reordered channel order.
    pub conv1d_bias: crate::core::avec::AVec<f32>,
    /// `[num_v_heads]` f32, the skip `y += D · x` (Mamba2).
    pub d: crate::core::avec::AVec<f32>,
    /// LiquidAI's gated short convolution in the DeltaNet's places
    /// (`Config::is_short_conv_layer`): `in_proj` split at load into `in_proj_z` (the `B`
    /// rows), `in_proj_c` (`C`) and `in_proj_qkv` (`x`), each `[hidden, hidden]`;
    /// `conv1d_weight` `[hidden, conv_kernel_size]`; `out_proj`; no head, gate or norm
    /// (`num_k_heads`, `num_v_heads`, `head_k_dim` 0, `head_v_dim` the hidden width,
    /// `in_proj_a`, `in_proj_b`, `a_log`, `dt_bias`, `norm_weight` empty). False elsewhere,
    /// `in_proj_c` then empty.
    pub short_conv: bool,
    pub in_proj_c: PackedBf16R16Weight,
}

/// The SwiGLU MLP: `down(silu(gate(x)) · up(x))`.
pub struct Mlp {
    /// `[intermediate, hidden]`.
    pub gate_proj: PackedBf16R16Weight,
    pub up_proj: PackedBf16R16Weight,
    /// `[hidden, intermediate]`.
    pub down_proj: PackedBf16R16Weight,
    pub intermediate_size: usize,
    /// Apertus's xIELU: `[αp, αn, β, ε]` f32 (`αp = softplus(alpha_p)`, `αn = β +
    /// softplus(alpha_n)`); empty elsewhere.
    pub act_params: crate::core::avec::AVec<f32>,
}
