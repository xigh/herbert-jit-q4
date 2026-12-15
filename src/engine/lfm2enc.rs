//! LFM2 as a bidirectional encoder on the CPU: LiquidAI/LFM2.5-Embedding-350M (`model_type` `lfm2`,
//! `architectures` `Lfm2BidirectionalModel`, the repository's `modeling_lfm2_bidirectional.py`) on
//! `/v1/embeddings`, and LiquidAI/LFM2.5-ColBERT-350M (the same layers, then PyLate's `Dense` of
//! every token) on `/v1/rerank` by MaxSim (herbert-serve's `colbert.rs`). The causal LFM2 of the
//! chat models stays on the text engine; this is the other reading of the same layers, two patches
//! apart: the attention sees every row of its input (no causal mask), and the short convolutions
//! are not causal (`conv[t] = Σ_j w[j]·bx[t + j − taps/2]`, `bx` zero past either end of the input:
//! the emitted kernel `short_conv_bidir`). The encoder in one generated program
//! (`jit/schedule/encoder.rs`, [`lower_lfm2_encoder`]): the inputs of a request end to end in
//! blocks of `--ctx` rows, each row's conv bounded by its input and its attention by its input's
//! keys, so a row gets the bits it gets alone.
//!
//! As the other encoders of this engine, everything in memory is bf16 and accumulates in f32 (the
//! residual, the GEMMs' inputs), the projections bf16 or 4-bit under `--q4`; the conv's `B`, `C`,
//! `x` stay f32 from `in_proj` to its output. The embedding model's vector is
//! sentence-transformers' `1_Pooling` (`pooling_mode_cls_token`): the first row (`<|startoftext|>`,
//! which the tokenizer puts before every input) after `embedding_norm`, not normalized (the server
//! normalizes). ColBERT's: every row after `embedding_norm`, through the `Dense` (1024 → 128, no
//! bias nor activation, bf16 whatever `--q4` says, f32 out), each row normalized here. A query of
//! ColBERT comes filled up to 32 rows by its expansion token: those rows go through every layer,
//! the convolutions included, but the attention's keys are the input's first `keys` rows alone
//! ([`Lfm2Enc::token_vectors`]).

use crate::core::avec::AVec;
use crate::core::error::{HerbertError, Result};
use crate::engine::tensors::{from_bf16, to_bf16, Tensors};
use crate::engine::tuning::Tuning;
use crate::jit::execution::build::Mounted;
use crate::jit::model::apart::Apart;
use crate::jit::schedule::encoder::{
    lower_lfm2_encoder, Lfm2EncoderBuffers, Lfm2EncoderLayer, Lfm2EncoderShape, Lfm2EncoderWeights,
};
use crate::jit::Standalone;
use crate::model::PackedBf16R16Weight;
use serde_json::Value;
use std::path::Path;
use std::time::Instant;

fn json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// Whether `dir` holds a bidirectional LFM2 (`model_type` `lfm2`, an `Lfm2BidirectionalModel`
/// architecture): the causal chat models of the same `model_type` go to the text engine.
pub fn detect(dir: &Path) -> bool {
    let Some(v) = json(&dir.join("config.json")) else {
        return false;
    };
    v["model_type"].as_str() == Some("lfm2")
        && v["architectures"].as_array().is_some_and(|a| {
            a.iter()
                .any(|x| x.as_str() == Some("Lfm2BidirectionalModel"))
        })
}

/// The fields of the checkpoint the encoder reads.
#[derive(Clone, Debug)]
pub struct Lfm2EncConfig {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Per layer: an attention layer (`full_attention`), else a short conv (`conv`).
    pub attention: Vec<bool>,
    pub inter: usize,
    pub eps: f32,
    pub theta: f64,
    /// The short conv's taps (`conv_L_cache`, the weight's last dimension).
    pub taps: usize,
    pub vocab: usize,
    pub max_positions: usize,
    /// The vector's size (`1_Pooling`'s `word_embedding_dimension`, or the `Dense`'s
    /// `out_features`).
    pub dim: usize,
    /// A late-interaction model: the directory of its `Dense` (one vector of `dim` per token);
    /// `None`: the CLS vector.
    pub tokens: Option<String>,
}

impl Lfm2EncConfig {
    fn from_dir(dir: &Path, t: &Tensors) -> Result<Lfm2EncConfig> {
        let err = |m: String| HerbertError::Config(m);
        let v =
            json(&dir.join("config.json")).ok_or_else(|| err("config.json: unreadable".into()))?;
        let n = |key: &str| {
            v[key]
                .as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| err(format!("config.json: no {key}")))
        };
        let (hidden, heads, kv_heads) = (
            n("hidden_size")?,
            n("num_attention_heads")?,
            n("num_key_value_heads")?,
        );
        if v["conv_bias"].as_bool() == Some(true) {
            return Err(err(
                "conv_bias: the encoder computes the short conv without a bias".into(),
            ));
        }
        let attention = v["layer_types"]
            .as_array()
            .ok_or_else(|| err("config.json: no layer_types".into()))?
            .iter()
            .map(|x| match x.as_str() {
                Some("full_attention") => Ok(true),
                Some("conv") => Ok(false),
                other => Err(err(format!("layer type {other:?}: conv or full_attention"))),
            })
            .collect::<Result<Vec<bool>>>()?;
        if let Some(r) = v["rope_parameters"]["rope_type"]
            .as_str()
            .filter(|r| *r != "default")
        {
            return Err(err(format!(
                "rope_type {r:?}: the encoder computes the default RoPE"
            )));
        }
        let theta = v["rope_parameters"]["rope_theta"]
            .as_f64()
            .or_else(|| v["rope_theta"].as_f64())
            .unwrap_or(1e6);
        // sentence-transformers' packaging: the transformer, then either the CLS pooling (an
        // embedding model) or a linear projection of every token (`Dense`, PyLate's: a
        // late-interaction model), a normalization at most.
        let modules: Vec<(String, String)> = json(&dir.join("modules.json"))
            .and_then(|m| m.as_array().cloned())
            .ok_or_else(|| err("modules.json: none (the sentence-transformers packaging says how the vector is pooled)".into()))?
            .iter()
            .map(|m| (m["type"].as_str().unwrap_or_default().to_string(), m["path"].as_str().unwrap_or_default().to_string()))
            .collect();
        if let Some((ty, _)) = modules.iter().find(|(ty, _)| {
            !(ty.ends_with("Transformer")
                || ty.ends_with("Pooling")
                || ty.ends_with("Normalize")
                || ty.ends_with("Dense"))
        }) {
            return Err(err(format!(
                "modules.json: {ty} after the transformer is not served"
            )));
        }
        let pool = modules
            .iter()
            .find(|(ty, _)| ty.ends_with("Pooling"))
            .map(|m| m.1.clone());
        let dense = modules
            .iter()
            .find(|(ty, _)| ty.ends_with("Dense"))
            .map(|m| m.1.clone());
        let (dim, tokens) = match (pool, dense) {
            (Some(pool), None) => {
                let pc = json(&dir.join(&pool).join("config.json"))
                    .ok_or_else(|| err(format!("{pool}/config.json: unreadable")))?;
                let others = [
                    "pooling_mode_mean_tokens",
                    "pooling_mode_max_tokens",
                    "pooling_mode_mean_sqrt_len_tokens",
                    "pooling_mode_weightedmean_tokens",
                    "pooling_mode_lasttoken",
                ];
                if pc["pooling_mode_cls_token"].as_bool() != Some(true)
                    || others.iter().any(|k| pc[*k].as_bool() == Some(true))
                {
                    return Err(err(format!("{pool}/config.json: a pooling other than the CLS token alone is not served")));
                }
                (
                    pc["word_embedding_dimension"]
                        .as_u64()
                        .map_or(hidden, |d| d as usize),
                    None,
                )
            }
            (None, Some(dense)) => {
                let dc = json(&dir.join(&dense).join("config.json"))
                    .ok_or_else(|| err(format!("{dense}/config.json: unreadable")))?;
                let identity = dc["activation_function"]
                    .as_str()
                    .is_none_or(|a| a.ends_with("Identity"));
                if dc["in_features"].as_u64() != Some(hidden as u64)
                    || dc["bias"].as_bool() == Some(true)
                    || !identity
                    || dc["use_residual"].as_bool() == Some(true)
                {
                    return Err(err(format!("{dense}/config.json: a Dense other than a linear map of the hidden size, without bias nor activation, is not served")));
                }
                let out = dc["out_features"]
                    .as_u64()
                    .ok_or_else(|| err(format!("{dense}/config.json: no out_features")))?
                    as usize;
                (out, Some(dense))
            }
            _ => {
                return Err(err(
                    "modules.json: a Pooling (CLS) or a Dense of the tokens, one of them".into(),
                ))
            }
        };
        if tokens.is_none() && dim != hidden {
            return Err(err(format!(
                "vectors of {dim} from a hidden size of {hidden}"
            )));
        }
        let shape = |name: &str| {
            t.shape(name)
                .ok_or_else(|| HerbertError::ModelLoad(format!("missing tensor {name}")))
        };
        let w1 = shape("layers.0.feed_forward.w1.weight")?;
        let conv = attention
            .iter()
            .position(|a| !a)
            .map(|l| shape(&format!("layers.{l}.conv.conv.weight")))
            .transpose()?;
        let taps = conv.map_or(v["conv_L_cache"].as_u64().unwrap_or(3) as usize, |s| {
            s[s.len() - 1]
        });
        Ok(Lfm2EncConfig {
            hidden,
            heads,
            kv_heads,
            head_dim: v["head_dim"]
                .as_u64()
                .map_or(hidden / heads, |d| d as usize),
            attention,
            inter: w1[0],
            eps: v["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            theta,
            taps,
            vocab: n("vocab_size")?,
            max_positions: v["max_position_embeddings"]
                .as_u64()
                .map_or(usize::MAX, |p| p as usize),
            dim,
            tokens,
        })
    }
}

struct OwnedLayer {
    norms: [AVec<u16>; 2],
    mixer: Vec<PackedBf16R16Weight>,
    /// The conv's tapped weights, or `q_layernorm` then `k_layernorm`.
    small: AVec<u16>,
    mlp: Vec<PackedBf16R16Weight>,
}

/// The positions of one input at most (the models are trained on 512, which their tokenizers cut
/// at).
pub const CONTEXT: usize = 8192;

/// The rows of a block of several inputs by default: Ryzen 9 9900X (AVX-512), Q4, the same bits
/// whatever the block, ColBERT with 24 candidates of about 340 tokens 725 ms a question at 1 024
/// rows against 733 at 512, 741 at 256, 817 at 2 048, 867 at 4 096 and 1 031 at 8 192;
/// LFM2.5-Embedding 32.7 extracts/s at 1 024 against 29.6 at 2 048.
pub const BLOCK_ROWS: usize = 1024;

pub struct Lfm2Enc {
    pub c: Lfm2EncConfig,
    shape: Lfm2EncoderShape,
    // The program holds the addresses of everything below it: declared first, dropped first.
    program: Mounted,
    buffers: Box<Lfm2EncoderBuffers>,
    #[allow(dead_code)]
    layers: Vec<OwnedLayer>,
    #[allow(dead_code)]
    final_norm: AVec<u16>,
    #[allow(dead_code)]
    dense: Option<PackedBf16R16Weight>,
    /// The bf16 RoPE `cos`, `sin` of positions `0..rows`, `[position][head_dim / 2]`.
    rope: (Vec<u16>, Vec<u16>),
    t: Tensors,
    exec: Standalone,
    tokens: Vec<u32>,
    /// `HERBERT_ENCODER_TIMES=1`: the times of each block on stderr.
    times: bool,
    /// `HERBERT_ENCODER_PROFILE=1`: the encoder's time by operation on stderr.
    profile: bool,
    /// The inputs of one block at most (`HERBERT_ENCODER_BATCH`, 256 by default; 1: one input at a
    /// time).
    pub batch: usize,
    /// The rows of a block of several inputs at most (`HERBERT_LFM2_BLOCK_ROWS`, [`BLOCK_ROWS`] by
    /// default, `--ctx` at most); an input longer than that runs alone, up to `--ctx` rows.
    pub block_rows: usize,
    pub load_seconds: f64,
    /// `--q4` (or `--int8`) took the projections.
    pub quantized: bool,
}

/// The `cos`, `sin` tables of `theta` for a head of `hd`, positions `0..rows`, `[row][hd / 2]` in
/// bf16: the angle `p · θ^(-2i/hd)` in f32 (the inverse frequency in f64, then f32, as
/// transformers), its cosine and sine through f64.
fn rope_tables(theta: f64, hd: usize, rows: usize) -> (Vec<u16>, Vec<u16>) {
    let inv: Vec<f32> = (0..hd / 2)
        .map(|i| (1.0 / theta.powf((2 * i) as f64 / hd as f64)) as f32)
        .collect();
    let (mut cos, mut sin) = (
        Vec::with_capacity(rows * hd / 2),
        Vec::with_capacity(rows * hd / 2),
    );
    for p in 0..rows {
        for &f in &inv {
            let a = p as f32 * f;
            cos.push(to_bf16((a as f64).cos() as f32));
            sin.push(to_bf16((a as f64).sin() as f32));
        }
    }
    (cos, sin)
}

impl Lfm2Enc {
    /// Read, pack and mount the encoder of `dir` for blocks of `capacity` rows at most, on
    /// `threads` workers, with the tuning's knobs (`--q4`, `--int8`).
    pub fn load(dir: &Path, threads: usize, capacity: usize, tuning: &Tuning) -> Result<Lfm2Enc> {
        if !crate::jit::engine_supported() || !cfg!(target_arch = "x86_64") {
            return Err(HerbertError::Backend("bidirectional LFM2: the encoder's short convolution is emitted for x86-64 (AVX2 or AVX-512) only".into()));
        }
        crate::pool::power::opt_out_of_power_throttling();
        // `HERBERT_LFM2_Q4_SEARCH=1` (searched Q4 scales, off `Q4_0`'s grid): `q4.scale16` (16-bit
        // scales, the grid's only) off for this engine, decided before the knobs whatever
        // the weights' order.
        let mut tuning = tuning.clone();
        if std::env::var("HERBERT_LFM2_Q4_SEARCH").is_ok_and(|v| v == "1")
            && tuning.kernels.q4_scale16 != 0
        {
            tuning.kernels.q4_scale16 = 0;
            eprintln!("[lfm2enc] HERBERT_LFM2_Q4_SEARCH=1: q4.scale16=0 (f32 scales)");
        }
        tuning.install()?;
        if threads > 0 {
            crate::pool::thread_pool::configure_global_pool(threads)
                .map_err(|e| HerbertError::Backend(format!("thread pool: {e}")))?;
        }
        let t0 = Instant::now();
        let dir = crate::model::loader::resolve_model_dir(dir)?;
        let t = Tensors::open(&dir, &["model."])?;
        let c = Lfm2EncConfig::from_dir(&dir, &t)?;
        let (h, nh, kvh, hd, inter, taps) =
            (c.hidden, c.heads, c.kv_heads, c.head_dim, c.inter, c.taps);
        if h % 32 != 0
            || nh * hd != h
            || nh % kvh != 0
            || hd % 32 != 0
            || inter % 32 != 0
            || !(1..=4).contains(&taps)
        {
            return Err(HerbertError::Config(format!("hidden {h}, {nh} heads over {kvh} of {hd}, MLP {inter}, conv of {taps}: not served by this encoder")));
        }
        // `HERBERT_LFM2_Q4_SEARCH=1`: each Q4 group's scale by the least-squares search of
        // `pack_q4_weighted` (38 tries around `signed max / −8`, uniform importance)
        // instead of `Q4_0`'s grid; the same storage and kernels.
        let search = crate::jit::int8::q4_for(h)
            && std::env::var("HERBERT_LFM2_Q4_SEARCH").is_ok_and(|v| v == "1");
        let workers = if search {
            crate::pool::thread_pool::global_pool().num_workers()
        } else {
            1
        };
        let ones = vec![1.0f32; h.max(inter)];
        let pack_data = |data: &[u16], n: usize, k: usize| -> Result<PackedBf16R16Weight> {
            if search && crate::jit::int8::gemm(n, k) && crate::jit::int8::q4_for(n) {
                let (bytes, _) =
                    crate::jit::int8::pack_q4_weighted(data, n, k, &ones[..k], workers);
                let words: Vec<u16> = bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                return Ok(PackedBf16R16Weight {
                    data_r16: crate::core::hugepages::HugeVec::from_vec(words),
                    format: crate::model::weight::PackedWeightFormat::quantized_for(n, k),
                    n,
                    k,
                    k_even: k,
                    n_blocks: n.div_ceil(crate::model::weight::ROWS_INTERLEAVED),
                });
            }
            PackedBf16R16Weight::pack_from_row_major_r16_only(data, n, k)
        };
        if search {
            eprintln!("[lfm2enc] HERBERT_LFM2_Q4_SEARCH=1: Q4 scales by least-squares search (pack_q4_weighted, uniform importance)");
        }
        let pack = |name: &str, n: usize, k: usize| -> Result<PackedBf16R16Weight> {
            pack_data(&t.bf16(name, n * k)?, n, k)
        };
        let mut layers = Vec::with_capacity(c.attention.len());
        herbert_chat::progress::stage("weights", 0.0, 0.95);
        for (l, &attention) in c.attention.iter().enumerate() {
            let p = format!("layers.{l}.");
            let norms = [
                AVec::from_vec(t.bf16(&format!("{p}operator_norm.weight"), h)?),
                AVec::from_vec(t.bf16(&format!("{p}ffn_norm.weight"), h)?),
            ];
            let (mixer, small) = if attention {
                let mixer = vec![
                    pack(&format!("{p}self_attn.q_proj.weight"), nh * hd, h)?,
                    pack(&format!("{p}self_attn.k_proj.weight"), kvh * hd, h)?,
                    pack(&format!("{p}self_attn.v_proj.weight"), kvh * hd, h)?,
                    pack(&format!("{p}self_attn.out_proj.weight"), h, nh * hd)?,
                ];
                let mut small = t.bf16(&format!("{p}self_attn.q_layernorm.weight"), hd)?;
                small.extend(t.bf16(&format!("{p}self_attn.k_layernorm.weight"), hd)?);
                (mixer, AVec::from_vec(small))
            } else {
                // `in_proj` is `[B; C; x]`, one projection each.
                let w = t.bf16(&format!("{p}conv.in_proj.weight"), 3 * h * h)?;
                let mut mixer = Vec::with_capacity(4);
                for part in w.chunks_exact(h * h) {
                    mixer.push(pack_data(part, h, h)?);
                }
                mixer.push(pack(&format!("{p}conv.out_proj.weight"), h, h)?);
                // The conv's weights `[h][1][taps]`, tap-major by blocks of sixteen channels as the
                // kernel loads them.
                let cw = t.bf16(&format!("{p}conv.conv.weight"), h * taps)?;
                let tapped: Vec<u16> = (0..h / 16)
                    .flat_map(|b| {
                        (0..taps).flat_map(move |j| (0..16).map(move |lane| (b, j, lane)))
                    })
                    .map(|(b, j, lane)| cw[(b * 16 + lane) * taps + j])
                    .collect();
                (mixer, AVec::from_vec(tapped))
            };
            let mlp = vec![
                pack(&format!("{p}feed_forward.w1.weight"), inter, h)?,
                pack(&format!("{p}feed_forward.w3.weight"), inter, h)?,
                pack(&format!("{p}feed_forward.w2.weight"), h, inter)?,
            ];
            layers.push(OwnedLayer {
                norms,
                mixer,
                small,
                mlp,
            });
            herbert_chat::progress::step(l + 1, c.attention.len());
        }
        let final_norm = AVec::from_vec(t.bf16("embedding_norm.weight", h)?);
        let dense = match &c.tokens {
            Some(d) => {
                let dt = Tensors::open(&dir.join(d), &[])?;
                Some(PackedBf16R16Weight::pack_bf16(
                    &dt.bf16("linear.weight", c.dim * h)?,
                    c.dim,
                    h,
                )?)
            }
            None => None,
        };
        let rows = capacity.clamp(1, CONTEXT.min(c.max_positions));
        let rope = rope_tables(c.theta, hd, rows);
        let quantized = crate::jit::int8::gemm(h, h);
        let shape = Lfm2EncoderShape {
            hidden: h,
            heads: nh,
            kv_heads: kvh,
            head_dim: hd,
            intermediate: inter,
            taps,
            attention: c.attention.clone(),
            eps: c.eps,
            rows,
            dense: if c.tokens.is_some() { c.dim } else { 0 },
        };
        let workers = crate::pool::thread_pool::global_pool().num_workers();
        let mut buffers = Box::new(Lfm2EncoderBuffers::new(&shape, workers));
        let exec = Standalone::new(tuning.executor_options());
        // `HERBERT_ENCODER_PROFILE=1` (x86-64): the program stamps its nodes, their times summed by
        // operation per block.
        let profile = std::env::var_os("HERBERT_ENCODER_PROFILE").is_some();
        let t_read = t0.elapsed().as_secs_f64();
        let program = {
            let weights = Lfm2EncoderWeights {
                final_norm: &final_norm,
                dense: dense.as_ref().map_or(&[][..], |d| &d.data_r16[..]),
                layers: layers
                    .iter()
                    .map(|l| Lfm2EncoderLayer {
                        norms: [&l.norms[0], &l.norms[1]],
                        mixer: std::array::from_fn(|i| &l.mixer[i].data_r16[..]),
                        small: &l.small,
                        mlp: std::array::from_fn(|i| &l.mlp[i].data_r16[..]),
                    })
                    .collect(),
            };
            lower_lfm2_encoder(
                &shape,
                &weights,
                &mut buffers,
                workers,
                exec.apart_spin(),
                profile,
            )
            .map_err(|e| HerbertError::Backend(format!("lfm2 encoder: {e}")))?
        };
        let load_seconds = t0.elapsed().as_secs_f64();
        let convs = c.attention.iter().filter(|a| !**a).count();
        eprintln!(
            "[lfm2enc] {} layers ({convs} short convs of {taps}, {} attention, {nh} heads over {kvh} of {hd}), hidden {h}, MLP {inter}; {}; {} projections; read and packed in {t_read:.2} s, mounted in {:.2} s; {:.0} MiB of buffers for {rows} rows; {} bytes of code; the embedding table ({} rows) stays mapped",
            c.attention.len(),
            c.attention.len() - convs,
            match &c.tokens {
                Some(d) => format!("ColBERT: Dense ({d}) {h} → {} bf16 on every row", c.dim),
                None => "the CLS vector".into(),
            },
            if quantized { if crate::jit::int8::q4_for(h) { "Q4" } else { "int8" } } else { "bf16" },
            load_seconds - t_read,
            buffers.bytes() as f64 / (1u64 << 20) as f64,
            program.program.code().len(),
            c.vocab
        );
        Ok(Lfm2Enc {
            c,
            shape,
            program,
            buffers,
            layers,
            final_norm,
            dense,
            rope,
            t,
            exec,
            tokens: vec![0; rows],
            times: std::env::var_os("HERBERT_ENCODER_TIMES").is_some(),
            profile,
            batch: std::env::var("HERBERT_ENCODER_BATCH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(256),
            block_rows: std::env::var("HERBERT_LFM2_BLOCK_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&r: &usize| r > 0)
                .unwrap_or(BLOCK_ROWS)
                .min(rows),
            load_seconds,
            quantized,
        })
    }

    /// The tokens of one input at most.
    pub fn capacity(&self) -> usize {
        self.shape.rows
    }

    /// The CLS vector's size, `None` for a late-interaction model.
    pub fn embedding_dim(&self) -> Option<usize> {
        self.c.tokens.is_none().then_some(self.c.dim)
    }

    /// A late-interaction model's vectors' size, `None` for an embedding model.
    pub fn token_dim(&self) -> Option<usize> {
        self.c.tokens.as_ref().map(|_| self.c.dim)
    }

    /// The inputs `(ids, keys)` end to end in one block (the first `keys` rows of each attended to,
    /// every row attending to them), the program run; the first row of each input.
    fn encode(&mut self, inputs: &[(&[u32], usize)]) -> Result<Vec<usize>> {
        let t0 = Instant::now();
        let (h, half) = (self.c.hidden, self.c.head_dim / 2);
        let align = crate::engine::xlmr::encoder_align();
        let m = inputs
            .iter()
            .fold(0, |r: usize, i| r.next_multiple_of(align) + i.0.len());
        if inputs
            .iter()
            .any(|i| i.0.is_empty() || i.1 == 0 || i.1 > i.0.len())
            || m > self.shape.rows
        {
            return Err(HerbertError::Backend(format!("{m} rows for {} inputs: between 1 and {} in all, each attending to 1 to its own rows", inputs.len(), self.shape.rows)));
        }
        let b = &mut self.buffers;
        let mut starts = Vec::with_capacity(inputs.len());
        let mut r = 0usize;
        for &(ids, keys) in inputs {
            // The rows up to the input's aligned start: zeros in the previous input's segment, a
            // conv of their own.
            let to = r.next_multiple_of(align);
            if to > r {
                let prev = (b.segments[2 * r - 2], b.segments[2 * r - 1]);
                b.h[r * h..to * h].fill(0);
                for p in r..to {
                    (b.segments[2 * p], b.segments[2 * p + 1]) = prev;
                    (b.bounds[2 * p], b.bounds[2 * p + 1]) = (0, 1);
                }
                r = to;
            }
            starts.push(r);
            let n = ids.len();
            for (p, &id) in ids.iter().enumerate() {
                if id as usize >= self.c.vocab {
                    return Err(HerbertError::Backend(format!(
                        "token {id} past the vocabulary of {}",
                        self.c.vocab
                    )));
                }
                let row = self
                    .t
                    .f32_range("embed_tokens.weight", id as usize * h, h)?;
                for (d, v) in b.h[(r + p) * h..(r + p + 1) * h].iter_mut().zip(row) {
                    *d = to_bf16(v);
                }
                b.cos[(r + p) * half..(r + p + 1) * half]
                    .copy_from_slice(&self.rope.0[p * half..(p + 1) * half]);
                b.sin[(r + p) * half..(r + p + 1) * half]
                    .copy_from_slice(&self.rope.1[p * half..(p + 1) * half]);
                (b.segments[2 * (r + p)], b.segments[2 * (r + p) + 1]) =
                    (r as u32, (r + keys) as u32);
                (b.bounds[2 * (r + p)], b.bounds[2 * (r + p) + 1]) = (p as u32, n as u32);
            }
            r += n;
        }
        if self.profile {
            self.exec.reserve_apart_trace(&self.program)?;
        }
        let t1 = Instant::now();
        self.exec.run_apart(&mut self.program, &self.tokens[..m])?;
        if self.profile {
            crate::engine::vision::print_profile_as(
                "lfm2enc",
                &self.exec,
                &self.program,
                t1.elapsed().as_secs_f64(),
            );
        }
        if self.times {
            eprintln!(
                "[lfm2enc] {} inputs, {m} rows: embedding rows {:.2} ms, encoder {:.1} ms",
                inputs.len(),
                (t1 - t0).as_secs_f64() * 1e3,
                t1.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(starts)
    }

    /// The inputs in blocks of at most `block_rows` rows (one input alone up to
    /// [`Lfm2Enc::capacity`]) and `batch` inputs, in order: `f` takes each block's inputs and
    /// their first rows.
    fn blocks<T>(
        &mut self,
        inputs: &[(&[u32], usize)],
        mut f: impl FnMut(&Lfm2Enc, &[(&[u32], usize)], Vec<usize>) -> Result<Vec<T>>,
    ) -> Result<Vec<T>> {
        let mut out = Vec::with_capacity(inputs.len());
        let (cap, most, align) = (
            self.block_rows,
            self.batch.max(1),
            crate::engine::xlmr::encoder_align(),
        );
        let mut i = 0;
        while i < inputs.len() {
            let (mut j, mut rows) = (i, 0usize);
            while j < inputs.len()
                && j - i < most
                && (j == i || rows.next_multiple_of(align) + inputs[j].0.len() <= cap)
            {
                rows = rows.next_multiple_of(align) + inputs[j].0.len();
                j += 1;
            }
            let starts = self.encode(&inputs[i..j])?;
            out.extend(f(self, &inputs[i..j], starts)?);
            i = j;
        }
        Ok(out)
    }

    /// The embedding model's vectors of `inputs` (their tokens, `<|startoftext|>` first as the
    /// tokenizer writes it): the first row after `embedding_norm`, f32, not normalized.
    pub fn embed_batch(&mut self, inputs: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        if self.c.tokens.is_some() {
            return Err(HerbertError::Backend(
                "a late-interaction model (ColBERT) gives one vector per token: /v1/rerank".into(),
            ));
        }
        let with_keys: Vec<(&[u32], usize)> = inputs.iter().map(|ids| (*ids, ids.len())).collect();
        let h = self.c.hidden;
        self.blocks(&with_keys, |e, _, starts| {
            starts
                .iter()
                .map(|&r| {
                    let v: Vec<f32> = e.buffers.out[r * h..(r + 1) * h]
                        .iter()
                        .map(|&x| from_bf16(x))
                        .collect();
                    if v.iter().any(|x| !x.is_finite()) {
                        return Err(HerbertError::Backend("the CLS row is not finite".into()));
                    }
                    Ok(v)
                })
                .collect()
        })
    }

    /// A late-interaction model's vectors: for each input `(ids, keys)` (its first `keys` rows
    /// attended to, the others attending only: a query's expansion), one row of `dim` values
    /// per token, of unit length (`Dense`, then sentence-transformers' `Normalize`), flat.
    pub fn token_vectors(&mut self, inputs: &[(&[u32], usize)]) -> Result<Vec<Vec<f32>>> {
        if self.c.tokens.is_none() {
            return Err(HerbertError::Backend(
                "an embedding model gives one vector per input: /v1/embeddings".into(),
            ));
        }
        let dim = self.c.dim;
        self.blocks(inputs, |e, block, starts| {
            block
                .iter()
                .zip(starts)
                .map(|(&(ids, _), r)| {
                    let all = &e.buffers.dense[r * dim..(r + ids.len()) * dim];
                    if all.iter().any(|v| !v.is_finite()) {
                        return Err(HerbertError::Backend("a token vector is not finite".into()));
                    }
                    Ok(all
                        .chunks_exact(dim)
                        .flat_map(|row| {
                            let norm = row
                                .iter()
                                .map(|v| (*v as f64) * (*v as f64))
                                .sum::<f64>()
                                .sqrt()
                                .max(1e-12);
                            row.iter().map(move |v| (*v as f64 / norm) as f32)
                        })
                        .collect())
                })
                .collect()
        })
    }
}
