//! The checkpoint, read into packed weights.
//!
//! What enters: the model directory (`config.json`, `*.safetensors`).
//! What comes out: the `Config` and a `Model` whose every matrix is
//! packed in the R16 layout the emitted GEMM reads (`model/weight.rs`): in
//! bf16, exactly the bytes of the checkpoint, or, under `--int8` / `--q4` and for the shapes
//! the int8 GEMM takes, quantized into int8 or 4-bit groups by [`crate::jit::int8::pack`] as
//! it is packed. No cache on
//! disk: the shards are mapped and repacked at every start.
//!
//! One matrix is reordered on the way, not converted: on a model with the fused
//! attention gate (`attn_output_gate`, Qwen3.5), `q_proj` holds `[Q; gate]`
//! rows interleaved per head, and the scheduler expects Q compact then gate
//! compact. The permutation is `crate::jit::schedule::permute_wq_rows`, applied
//! here and nowhere else, to every gated `q_proj`.

use crate::core::config::Config;
use crate::core::error::{HerbertError, Result};
use crate::model::loader;
use crate::model::{Model, PackedBf16R16Weight};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;

/// What the loader did, counted as it goes and printed once: the matrices read, their bf16
/// size in the checkpoint, the gated `q_proj` permuted.
#[derive(Default)]
struct Census {
    tensors: usize,
    bytes: usize,
    permuted_wq: usize,
    /// Tensor kinds, layer index stripped, with their count.
    kinds: BTreeMap<String, usize>,
}

impl Census {
    fn kind(name: &str) -> String {
        match name.split(".layers.").nth(1) {
            Some(rest) => match rest.split_once('.') {
                Some((_, tail)) => tail.to_string(),
                None => rest.to_string(),
            },
            None => name.to_string(),
        }
    }

    fn report(&self) {
        let kinds: Vec<String> = self.kinds.iter().map(|(k, n)| format!("{k}×{n}")).collect();
        eprintln!(
            "[loader] read as bf16: {} matrices packed R16 ({:.2} GiB), {} gated q_proj permuted (packed as int8 / Q4 when asked) — {}",
            self.tensors,
            self.bytes as f64 / (1u64 << 30) as f64,
            self.permuted_wq,
            kinds.join(", ")
        );
    }
}

/// Read the model: every matrix becomes a packed R16 weight, bf16 or, under `--int8` / `--q4`
/// and when its shape allows, int8 or 4-bit groups
/// ([`PackedBf16R16Weight::pack_from_row_major_r16_only`]).
pub fn load_bf16_model(model_dir: &Path, show_progress: bool) -> Result<(Config, Model)> {
    load_bf16_model_with_head_rows(model_dir, show_progress, None, None, None, None, None, None, None, None)
}

pub(crate) fn load_bf16_model_with_head_rows(
    model_dir: &Path,
    show_progress: bool,
    sidecar: Option<&Path>,
    head_rows: Option<&(u8, std::path::PathBuf)>,
    head_errors: Option<&Path>,
    projection_rules: Option<&str>,
    simulation_overlay: Option<&Path>,
    int8_projections: Option<&str>,
    layout_projections: Option<&str>,
    native_head_rows: Option<&Path>,
) -> Result<(Config, Model)> {
    let config = Config::from_file(&model_dir.join("config.json"))?;
    if (crate::jit::knobs::knobs().neon.q4_packed_bf16_scale
        || crate::jit::knobs::knobs().neon.int8_packed_bf16_scale)
        && (!matches!(config.model_type.as_str(), "qwen3_5" | "qwen3_5_text") || config.qwen_moe.is_some())
    {
        return Err(HerbertError::ModelLoad("compact packed BF16 scales require dense Qwen3.5".into()));
    }
    eprintln!(
        "[loader] {} — hidden {}, {} layers, {} heads / {} kv heads × {}, intermediate {}, vocab {}, rotary {} dims, rope_theta {}, tied head {}",
        config.model_type,
        config.hidden_size,
        config.num_layers,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
        config.intermediate_size,
        config.vocab_size,
        config.rotary_ndims,
        config.rope_theta,
        config.tie_word_embeddings
    );
    let permute_wq = config.attn_output_gate;
    let (n_heads, head_dim) = (config.num_attention_heads, config.head_dim);
    let census = Mutex::new(Census::default());
    let importance_mode = crate::jit::knobs::knobs().neon.q4_norm_importance;
    let importance = if importance_mode == 0 {
        None
    } else {
        Some(loader::load_q4_norm_importance(model_dir, &config, importance_mode == 2)?)
    };
    let external = sidecar.map(|path| loader::load_q4_projection_importance(path, &config)).transpose()?;
    let options = &crate::jit::knobs::knobs().neon;
    if (importance.is_some() || external.is_some())
        && (!matches!(options.q4_search, 1..=3)
            || (!options.w4_sim && (!options.w_q4 || !options.w_int8 || !crate::jit::int8::gemm(64, 32))))
    {
        return Err(HerbertError::ModelLoad("importance requires a dense Qwen3.5 Q4 search".into()));
    }
    let packed_shapes = options.q4_packed_shapes.iter().any(|entry| entry.2 != 0);
    let grouped = options.q4_packed_group != 32 || packed_shapes;
    #[cfg(target_arch = "x86_64")]
    let table_backend = crate::jit::arch::x86::gemm_int8::table_available();
    #[cfg(not(target_arch = "x86_64"))]
    let table_backend = cfg!(target_arch = "aarch64");
    #[cfg(target_arch = "x86_64")]
    let super8_backend = table_backend && crate::jit::arch::x86::gemm_int8::zmm();
    #[cfg(not(target_arch = "x86_64"))]
    let super8_backend = table_backend;
    if options.q4_super8 && (!super8_backend || options.q4_affine || options.q4_table) {
        return Err(HerbertError::ModelLoad(
            "D3 Super8 requires AArch64 or AVX-512 VNNI with F16C, and one packed layout".into(),
        ));
    }
    if options.q4_table && (!table_backend || options.q4_affine || options.q4_super8) {
        return Err(HerbertError::ModelLoad(
            "D4 table requires AArch64 or x86 AVX2/VNNI with F16C, and one packed layout".into(),
        ));
    }
    #[cfg(target_arch = "x86_64")]
    let affine_bf16_backend = crate::jit::arch::x86::gemm_int8::zmm();
    #[cfg(not(target_arch = "x86_64"))]
    let affine_bf16_backend = false;
    if options.q4_affine_bf16 && (!affine_bf16_backend || !options.q4_affine) {
        return Err(HerbertError::ModelLoad("D2 BF16 requires affine Q4 on AVX-512 VNNI".into()));
    }
    if (options.q4_affine || options.q4_super8 || options.q4_table)
        && (!(cfg!(target_arch = "aarch64")
            || cfg!(target_arch = "x86_64") && (options.q4_affine_bf16 || crate::core::isa::feature("f16c")))
            || !options.w_q4 || !options.w_int8 || options.w4_sim || options.w_sse42
            || !options.q4_grid8 || options.q4_packed_bf16_scale || grouped
            || !crate::jit::int8::gemm(64, 32)
            || !matches!(config.model_type.as_str(), "qwen3_5" | "qwen3_5_text")
            || config.qwen_moe.is_some())
    {
        return Err(HerbertError::ModelLoad(
            "Specialized Q4 layouts require dense Qwen3.5 Q4 grid 8 with g32".into(),
        ));
    }
    let layout_rules = layout_projections.map(super::projection_rule::packed_layouts).transpose()?;
    #[cfg(target_arch = "x86_64")]
    let mixed_layout_backend = crate::jit::arch::x86::gemm_int8::zmm();
    #[cfg(target_arch = "aarch64")]
    let mixed_layout_backend = crate::jit::gemm::is_supported() && crate::jit::int8::available();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let mixed_layout_backend = false;
    if cfg!(target_arch = "aarch64") && layout_rules.as_ref().is_some_and(|rules| {
        rules.values().any(|&format| format == crate::model::weight::PackedWeightFormat::Q4AffineBf16)
    }) {
        return Err(HerbertError::ModelLoad(
            "per-tensor affine BF16 requires AVX-512 VNNI".into(),
        ));
    }
    if layout_rules.is_some() && (!mixed_layout_backend || !table_backend
        || !options.w_q4 || !options.w_int8 || options.w4_sim || options.w_sse42
        || !options.q4_grid8 || !options.q4_packed_bf16_scale || grouped
        || options.q4_head_int8 || options.q4_affine || options.q4_super8 || options.q4_table
        || int8_projections.is_some()
        || !matches!(config.model_type.as_str(), "qwen3_5" | "qwen3_5_text")
        || config.qwen_moe.is_some())
    {
        return Err(HerbertError::ModelLoad(
            "mixed layouts require dense Qwen3.5 compact Q4 grid 8 on AVX-512 VNNI or AArch64 BF16 and DotProd, with no global layout override".into(),
        ));
    }
    if native_head_rows.is_some()
        && layout_rules.as_ref().is_some_and(|rules| {
            rules.keys().any(|name| matches!(*name, "lm_head.weight" | "lm_head.weight (tied)"))
        })
    {
        return Err(HerbertError::ModelLoad(
            "native mixed head and a per-tensor layout cannot both select the head".into(),
        ));
    }
    let layout_seen = Mutex::new(std::collections::BTreeSet::new());
    let precision_budget = Mutex::new((0u128, 0u128));
    if grouped
        && (!matches!(options.q4_packed_group, 16 | 32 | 64) || !options.q4_packed_bf16_scale
            || !options.w_q4 || options.w_sse42 || !crate::jit::int8::gemm(64, 32)
            || options.q4_packed_shapes.iter().any(|&(n, k, group)| {
                group != 0 && (n < 64 || k == 0 || !matches!(group, 16 | 32 | 64)
                    || !k.is_multiple_of(32) || !k.is_multiple_of(u32::from(group)))
            }))
    {
        return Err(HerbertError::ModelLoad(
            "packed group overrides require dense Qwen3.5 Q4 with BF16 scales on AArch64 or AVX2/VNNI".into(),
        ));
    }
    let used_shapes = Mutex::new(std::collections::BTreeSet::new());
    if (head_rows.is_some() || head_errors.is_some())
        && (!options.w4_sim || options.w_int8 || options.q4_head_int8
            || options.q4_sim_layout != crate::jit::emit::Q4SimLayout::Uniform
            || !matches!(config.model_type.as_str(), "qwen3_5" | "qwen3_5_text")
            || config.qwen_moe.is_some()
            || !config.hidden_size.is_multiple_of(crate::jit::int8::GROUP)
            || crate::jit::int8::q4_sim_group_for_shape(options, config.vocab_size, config.hidden_size) == 8)
    {
        return Err(HerbertError::ModelLoad(
            "head row diagnostics require the uniform dense Qwen3.5 W4 simulator".into(),
        ));
    }
    use super::projection_rule::{Precision, Rule};
    let rules = projection_rules.map(Rule::parse).transpose()?.unwrap_or_default();
    if !rules.is_empty()
        && (!options.w4_sim || options.w_int8
            || !matches!(config.model_type.as_str(), "qwen3_5" | "qwen3_5_text")
            || config.qwen_moe.is_some()
            || (rules.iter().any(Rule::is_head)
                && (options.q4_head_int8 || head_rows.is_some() || head_errors.is_some())))
    {
        return Err(HerbertError::ModelLoad(
            "W4 projection rules require dense Qwen3.5 simulation and one override per head".into(),
        ));
    }
    let packed_rules = int8_projections.map(Rule::parse).transpose()?.unwrap_or_default();
    if !packed_rules.is_empty()
        && (!options.w_q4 || !options.w_int8 || options.w4_sim
            || !matches!(config.model_type.as_str(), "qwen3_5" | "qwen3_5_text")
            || config.qwen_moe.is_some()
            || packed_rules.iter().any(|rule| rule.precision() != Precision::Int8))
    {
        return Err(HerbertError::ModelLoad(
            "packed projection overrides require dense Qwen3.5 Q4 and INT8 selectors".into(),
        ));
    }
    if options.w4_sim_reference_bits != 0
        && (!matches!(options.w4_sim_reference_bits, 6 | 8)
            || !options.w4_sim || options.w_int8 || options.w_f16 || options.q4_head_int8
            || options.q4_norm_importance != 0 || external.is_some()
            || options.q4_search != 0 || options.q4_robust_loss != 0
            || options.q4_sim_layout != crate::jit::emit::Q4SimLayout::Uniform
            || !matches!(options.q4_sim_group, 0 | 32)
            || options.q4_sim_shapes.iter().any(|entry| entry.2 != 0)
            || head_rows.is_some() || head_errors.is_some() || !rules.is_empty()
            || simulation_overlay.is_some())
    {
        return Err(HerbertError::ModelLoad(
            "W6/W8 reference requires uniform g32 simulation with its own symmetric grid".into(),
        ));
    }
    let overlay = simulation_overlay.map(|path| {
        if !options.w4_sim || options.w_int8 || options.w_f16 || !options.q4_grid8
            || options.q4_head_int8 || options.q4_norm_importance != 0 || external.is_some()
            || head_rows.is_some() || head_errors.is_some() || !rules.is_empty()
            || options.q4_robust_loss != 0
            || options.q4_sim_layout != crate::jit::emit::Q4SimLayout::Uniform
            || !matches!(options.q4_sim_group, 0 | 32)
            || options.q4_sim_shapes.iter().any(|entry| entry.2 != 0)
            || !matches!(config.model_type.as_str(), "qwen3_5" | "qwen3_5_text")
            || config.qwen_moe.is_some()
        {
            return Err(HerbertError::ModelLoad(
                "W4 overlay requires uniform signed-grid g32 dense Qwen3.5 simulation".into(),
            ));
        }
        super::simulation_overlay::Overlay::load(path, &config.model_type, options.q4_scale_fmt)
    }).transpose()?;
    #[cfg(target_arch = "x86_64")]
    let mixed_head_backend = crate::jit::arch::x86::gemm_int8::zmm();
    #[cfg(target_arch = "aarch64")]
    let mixed_head_backend = crate::jit::gemm::is_supported() && crate::jit::int8::available();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let mixed_head_backend = false;
    let native_rows = native_head_rows.map(|path| {
        if !mixed_head_backend || !options.w_q4 || !options.w_int8 || options.w4_sim
            || options.w_sse42 || !options.q4_grid8 || !options.q4_packed_bf16_scale
            || options.q4_head_int8 || options.q4_affine || options.q4_super8 || options.q4_table || grouped
            || int8_projections.is_some() || !rules.is_empty()
            || !matches!(config.model_type.as_str(), "qwen3_5" | "qwen3_5_text")
            || config.qwen_moe.is_some()
        {
            return Err(HerbertError::ModelLoad(
                "native mixed head requires compact g32 Q4 on dense Qwen3.5 with AVX-512 VNNI or AArch64 BF16 and DotProd".into(),
            ));
        }
        let bytes = std::fs::read(path).map_err(|error| {
            HerbertError::ModelLoad(format!("native head rows {}: {error}", path.display()))
        })?;
        serde_json::from_slice::<Vec<usize>>(&bytes).map_err(|error| {
            HerbertError::ModelLoad(format!("native head rows {}: {error}", path.display()))
        })
    }).transpose()?;
    let mixed_head = Mutex::new(None);
    let selected = head_rows.map(|(bits, path)| {
        if !matches!(*bits, 5 | 6 | 8) {
            return Err(HerbertError::ModelLoad("head row precision must be 5, 6 or 8 bits".into()));
        }
        let manifest = std::fs::read(path).map_err(|error| {
            HerbertError::ModelLoad(format!("head rows {}: {error}", path.display()))
        })?;
        let rows: Vec<usize> = serde_json::from_slice(&manifest).map_err(|error| {
            HerbertError::ModelLoad(format!("head rows {}: {error}", path.display()))
        })?;
        if rows.is_empty() || !rows.len().is_multiple_of(16)
            || rows[rows.len() - 1] >= config.vocab_size
            || rows.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(HerbertError::ModelLoad(
                "head rows must be sorted unique vocabulary IDs, in a multiple of 16".into(),
            ));
        }
        Ok((*bits, rows))
    }).transpose()?;
    let (config, mut model) = loader::load_model(
        model_dir,
        |bf16_data, out_f, in_f, name| {
            let substituted = overlay.as_ref().map(|overlay| overlay.read(name, out_f, in_f))
                .transpose()?.flatten();
            let bf16_data = substituted.as_deref().unwrap_or(bf16_data);
            let permuted;
            let data = if permute_wq && name.contains(".layers.") && name.ends_with("q_proj.weight")
            {
                permuted = crate::jit::schedule::permute_wq_rows(bf16_data, n_heads, head_dim, in_f)
                    .ok_or_else(|| {
                        HerbertError::ModelLoad(format!(
                            "{name}: {out_f}×{in_f} is not the 2·{n_heads}·{head_dim} rows of a gated q_proj"
                        ))
                    })?;
                census.lock().unwrap().permuted_wq += 1;
                permuted.as_slice()
            } else {
                bf16_data
            };
            {
                let mut c = census.lock().unwrap();
                c.tensors += 1;
                c.bytes += 2 * data.len();
                *c.kinds.entry(Census::kind(name)).or_default() += 1;
            }
            if substituted.is_some() {
                eprintln!("[w4-overlay] {name:?} {out_f}x{in_f} scale_fmt={}", options.q4_scale_fmt);
                return PackedBf16R16Weight::pack_bf16(data, out_f, in_f);
            }
            // Qwen4's QSA indexer: bf16 whatever `--int8` / `--q4` say (`schedule::lowering::projection_f32_bf16`).
            if name.ends_with("indexer.index_qk_proj.weight")
                && !crate::jit::knobs::knobs().qsa_quant
            {
                return PackedBf16R16Weight::pack_bf16(data, out_f, in_f);
            }
            // `Knobs::qwen4_inject_q4`: the 16 rows of an injection in the projections' int8 / Q4
            // form, to be put after the mixer's `down` (`model::loader::take_hyper`).
            if crate::jit::knobs::qwen4_inject_q4() && name.ends_with("block_inject_weight.weight")
            {
                return PackedBf16R16Weight::pack_int8_forced(data, out_f, in_f);
            }
            if out_f >= 64 && in_f.is_multiple_of(crate::jit::int8::GROUP) {
                if let Some(rule) = rules.iter().find(|rule| rule.matches(name, config.num_layers)) {
                    rule.record();
                    let precision = rule.precision();
                    eprintln!(
                        "[w4-projection] {name:?} {out_f}x{in_f} format={} scale_fmt={}",
                        precision.as_str(), options.q4_scale_fmt,
                    );
                    return if precision == Precision::Int8 {
                        let weights = crate::jit::int8::fake_int8_bf16(data, options.q4_scale_fmt);
                        PackedBf16R16Weight::pack_bf16(&weights, out_f, in_f)
                    } else {
                        PackedBf16R16Weight::pack_bf16(data, out_f, in_f)
                    };
                }
            }
            if let Some(rule) = packed_rules.iter().find(|rule| rule.matches(name, config.num_layers)) {
                let tensor = PackedBf16R16Weight::pack_selected_int8(data, out_f, in_f)?;
                rule.record();
                eprintln!("[q4-int8-projection] {name:?} {out_f}x{in_f} bytes={}", tensor.data_r16.len() * 2);
                return Ok(tensor);
            }
            let importance = external.as_ref().and_then(|table| table.for_projection(name))
                .or_else(|| importance.as_ref().and_then(|table| table.for_projection(name)));
            if let Some(rows) = native_rows.as_ref().filter(|_| {
                matches!(name, "lm_head.weight" | "lm_head.weight (tied)")
            }) {
                let head = crate::model::weight::MixedHeadR16::pack(data, out_f, in_f, rows, importance)?;
                let q4_bytes = head.q4.data_r16.len() * 2;
                let int8_bytes = head.int8.data_r16.len() * 2;
                let mut cost = precision_budget.lock().unwrap();
                cost.0 += q4_bytes as u128 + int8_bytes as u128;
                cost.1 += out_f as u128 * in_f as u128;
                eprintln!("[q4-native-head] q4_rows={} int8_rows={} width={in_f} q4_bytes={q4_bytes} int8_bytes={int8_bytes} remap_bytes={}",
                    head.q4.n, head.int8.n, head.token_to_packed.len() * 4);
                *mixed_head.lock().unwrap() = Some(head);
                return Ok(PackedBf16R16Weight::empty(out_f, in_f));
            }
            if matches!(name, "lm_head.weight" | "lm_head.weight (tied)")
                && (selected.is_some() || head_errors.is_some())
            {
                let group = crate::jit::int8::q4_sim_group_size(
                    crate::jit::int8::q4_sim_group_for_shape(options, out_f, in_f), in_f,
                );
                let higher = selected.as_ref().map(|(bits, rows)| (*bits, rows.as_slice()));
                let mut weights = crate::jit::int8::fake_q4_bf16_with_rows(
                    data, out_f, in_f, options, importance,
                    if head_errors.is_none() { higher } else { None },
                );
                if selected.is_none() {
                    let requested = crate::jit::int8::q4_sim_group_for_shape(options, out_f, in_f);
                    eprintln!(
                        "[w4-sim] {out_f}x{in_f} quantized to 4 bits and back to bf16 (group requested={requested} effective={group}, search={}, scale_fmt={})",
                        options.q4_search, options.q4_scale_fmt,
                    );
                }
                if let Some(path) = head_errors {
                    let errors: Vec<f64> = data.chunks_exact(in_f).zip(weights.chunks_exact(in_f))
                        .map(|(input, simulated)| input.iter().zip(simulated).map(|(&a, &b)| {
                            let delta = half::bf16::from_bits(a).to_f64() - half::bf16::from_bits(b).to_f64();
                            delta * delta
                        }).sum()).collect();
                    let write = || -> std::result::Result<(), Box<dyn std::error::Error>> {
                        use std::io::Write;
                        let mut file = std::io::BufWriter::new(std::fs::File::create_new(path)?);
                        serde_json::to_writer(&mut file, &errors)?;
                        file.flush()?;
                        Ok(())
                    };
                    write().map_err(|error| {
                        HerbertError::ModelLoad(format!("head errors {}: {error}", path.display()))
                    })?;
                }
                if let Some((bits, rows)) = &selected {
                    eprintln!(
                        "[w4-head-rows] {out_f}x{in_f} selected={} bits={bits} group={group} scale_fmt={} search={} weighted={}",
                        rows.len(), options.q4_scale_fmt, options.q4_search, importance.is_some(),
                    );
                    if head_errors.is_some() {
                        for &row in rows {
                            let range = row * in_f..(row + 1) * in_f;
                            let higher = crate::jit::int8::fake_symmetric_bf16(
                                &data[range.clone()], options.q4_scale_fmt, *bits,
                            );
                            weights[range].copy_from_slice(&higher);
                        }
                    }
                }
                return PackedBf16R16Weight::pack_bf16(&weights, out_f, in_f);
            }
            let layout = layout_rules.as_ref().and_then(|rules| rules.get(name)).copied();
            let tensor = if let Some(format) = layout {
                let tensor = PackedBf16R16Weight::pack_selected_q4(data, out_f, in_f, format, importance)?;
                if !layout_seen.lock().unwrap().insert(name.to_owned()) {
                    return Err(HerbertError::ModelLoad(format!("duplicate Q4 layout tensor {name:?}")));
                }
                tensor
            } else {
                PackedBf16R16Weight::pack_with_importance(data, out_f, in_f, importance)?
            };
            if (layout_rules.is_some() || native_rows.is_some()) && tensor.format.is_quantized() {
                let bytes = tensor.data_r16.len() * 2;
                let mut cost = precision_budget.lock().unwrap();
                cost.0 += bytes as u128;
                cost.1 += out_f as u128 * in_f as u128;
                if layout_rules.is_some() {
                    eprintln!("[q4-layout-projection] {name:?} {out_f}x{in_f} format={:?} bytes={bytes}", tensor.format);
                }
            }
            if tensor.format.is_q4() && importance.is_some() {
                eprintln!("[q4-packed-importance] {name:?} {out_f}x{in_f} search={}", options.q4_search);
            }
            if tensor.format == crate::model::weight::PackedWeightFormat::Q4Table {
                eprintln!("[q4-packed-table] {name:?} {out_f}x{in_f} bytes={}", tensor.data_r16.len() * 2);
            }
            if tensor.format == crate::model::weight::PackedWeightFormat::Q4Super8 {
                eprintln!("[q4-packed-super8] {name:?} {out_f}x{in_f} bytes={}", tensor.data_r16.len() * 2);
            }
            if tensor.format == crate::model::weight::PackedWeightFormat::Q4AffineBf16 {
                eprintln!("[q4-packed-affine-bf16] {name:?} {out_f}x{in_f} bytes={}", tensor.data_r16.len() * 2);
            }
            if tensor.format == crate::model::weight::PackedWeightFormat::Q4Affine {
                eprintln!("[q4-packed-affine] {name:?} {out_f}x{in_f} bytes={}", tensor.data_r16.len() * 2);
            }
            if (grouped || native_rows.is_some()) && tensor.format.is_q4() {
                let group = tensor.format.q4_group();
                if let (Ok(rows), Ok(columns)) = (u32::try_from(out_f), u32::try_from(in_f)) {
                    used_shapes.lock().unwrap().insert((rows, columns, group));
                }
                eprintln!("[q4-packed-group] {name:?} {out_f}x{in_f} group={group} bytes={}", tensor.data_r16.len() * 2);
            }
            Ok(tensor)
        },
        show_progress,
    )?;
    if let Some(rules) = &layout_rules {
        let seen = layout_seen.lock().unwrap();
        if let Some(name) = rules.keys().find(|&&name| !seen.contains(name)) {
            return Err(HerbertError::ModelLoad(format!("Q4 layout tensor {name:?} was not loaded")));
        }
        let (bytes, weights) = *precision_budget.lock().unwrap();
        if weights == 0 || bytes * 8 > weights * 5 {
            return Err(HerbertError::ModelLoad(format!(
                "mixed Q4 layouts exceed the 5-bit budget: {bytes} bytes for {weights} weights"
            )));
        }
        eprintln!("[q4-layout-budget] weights={weights} bytes={bytes}");
    }
    for rule in rules.iter().chain(&packed_rules) { rule.validate()?; }
    if let Some(overlay) = &overlay { overlay.validate()?; }
    if packed_shapes {
        let used_shapes = used_shapes.lock().unwrap();
        for &(n, k, group) in &options.q4_packed_shapes {
            if group != 0 && !used_shapes.contains(&(n, k, group)) {
                return Err(HerbertError::ModelLoad(format!("packed Q4 rule {n}x{k}={group} matched no tensor")));
            }
        }
    }
    if native_rows.is_some() {
        let (bytes, weights) = precision_budget.into_inner().unwrap();
        if weights == 0 || bytes * 8 > weights * 5 {
            return Err(HerbertError::ModelLoad(format!(
                "native mixed head exceeds 5 bits per weight: {bytes} bytes for {weights} weights"
            )));
        }
        model.mixed_head = Some(mixed_head.into_inner().unwrap().ok_or_else(|| {
            HerbertError::ModelLoad("native mixed-head selection matched no language head".into())
        })?);
        eprintln!("[q4-native-head-budget] weights={weights} bytes={bytes}");
    }
    census.lock().unwrap().report();
    Ok((config, model))
}
