//! Name and layer selectors for the dense-Qwen W4 sensitivity simulator.
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::core::error::{HerbertError, Result};

const FAMILIES: &[&str] = &[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "head",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layers {
    All,
    First,
    Last,
    Third,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Precision {
    Int8,
    Bf16,
}

impl Precision {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Int8 => "int8",
            Self::Bf16 => "bf16",
        }
    }
}

pub(super) struct Rule {
    family: &'static str,
    layers: Layers,
    precision: Precision,
    packed: AtomicUsize,
}

impl Rule {
    pub(super) fn parse(text: &str) -> Result<Vec<Self>> {
        let invalid = |rule| HerbertError::ModelLoad(format!("invalid W4 projection rule {rule}"));
        let mut rules = Vec::<Self>::new();
        for rule in text.split('+') {
            let (selector, precision) = rule.split_once('=').ok_or_else(|| invalid(rule))?;
            let (family, layers) = selector.split_once('@').unwrap_or((selector, "all"));
            let family = *FAMILIES
                .iter()
                .find(|&&candidate| candidate == family)
                .ok_or_else(|| invalid(rule))?;
            let layers = match layers {
                "all" => Layers::All,
                "first-eighth" => Layers::First,
                "last-eighth" => Layers::Last,
                "every-third" => Layers::Third,
                _ => return Err(invalid(rule)),
            };
            let precision = match precision {
                "int8" => Precision::Int8,
                "bf16" => Precision::Bf16,
                _ => return Err(invalid(rule)),
            };
            if (family == "head" && layers != Layers::All)
                || rules.iter().any(|previous| previous.family == family)
            {
                return Err(invalid(rule));
            }
            rules.push(Self {
                family,
                layers,
                precision,
                packed: AtomicUsize::new(0),
            });
        }
        Ok(rules)
    }

    pub(super) fn is_head(&self) -> bool {
        self.family == "head"
    }

    pub(super) fn matches(&self, name: &str, n_layers: usize) -> bool {
        let Some((layer, family)) = projection_identity(name) else {
            return false;
        };
        if family != self.family {
            return false;
        }
        let Some(layer) = layer else {
            return true;
        };
        if layer >= n_layers {
            return false;
        }
        let eighth = n_layers.div_ceil(8);
        match self.layers {
            Layers::All => true,
            Layers::First => layer < eighth,
            Layers::Last => layer >= n_layers - eighth,
            Layers::Third => layer.is_multiple_of(3),
        }
    }

    pub(super) fn precision(&self) -> Precision {
        self.precision
    }

    pub(super) fn record(&self) {
        self.packed.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn validate(&self) -> Result<()> {
        if self.packed.load(Ordering::Relaxed) == 0 {
            Err(HerbertError::ModelLoad(format!(
                "W4 projection rule {} matched no eligible tensors",
                self.family
            )))
        } else {
            Ok(())
        }
    }
}

pub(super) fn projection_identity(name: &str) -> Option<(Option<usize>, &str)> {
    if matches!(name, "lm_head.weight" | "lm_head.weight (tied)") {
        return Some((None, "head"));
    }
    let rest = name.split_once(".layers.").map(|(_, rest)| rest)
        .or_else(|| name.strip_prefix("layers."))?;
    let (layer, matrix) = rest.split_once('.')?;
    let field = matrix.strip_suffix(".weight")?.rsplit('.').next()?;
    Some((Some(layer.parse().ok()?), field))
}

pub(super) fn packed_layouts(
    recipe: &str,
) -> Result<std::collections::BTreeMap<&str, crate::model::weight::PackedWeightFormat>> {
    use crate::model::weight::PackedWeightFormat as Format;
    let mut layouts = std::collections::BTreeMap::new();
    for entry in recipe.split('+') {
        let invalid = || HerbertError::ModelLoad(format!("invalid packed Q4 layout entry {entry:?}"));
        let (name, value) = entry.split_once('=').ok_or_else(invalid)?;
        let name = name.trim();
        if projection_identity(name).is_none() {
            return Err(invalid());
        }
        let format = match value.trim() {
            "table" => Format::Q4Table,
            "affine-bf16" => Format::Q4AffineBf16,
            "affine-fp16" => Format::Q4Affine,
            "super8" => Format::Q4Super8,
            _ => return Err(invalid()),
        };
        if layouts.insert(name, format).is_some() {
            return Err(invalid());
        }
    }
    Ok(layouts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_layout_recipe_rejects_duplicate_and_unknown_formats() {
        let q = "model.language_model.layers.0.self_attn.q_proj.weight";
        let o = "model.language_model.layers.0.self_attn.o_proj.weight";
        let recipe = format!("{q}=table+{o}=affine-bf16");
        let layouts = packed_layouts(&recipe).unwrap();
        assert_ne!(layouts[q], layouts[o]);
        assert!(packed_layouts(&format!("{q}=table+{q}=super8")).is_err());
        assert!(packed_layouts(&format!("{q}=bf16")).is_err());
        assert!(packed_layouts("q_proj=table").is_err());
    }

    #[test]
    fn projection_rules_distinguish_equal_shapes_and_layer_ranges() {
        let rules =
            Rule::parse("q_proj@first-eighth=int8+o_proj@last-eighth=bf16+head=int8").unwrap();
        assert!(rules[0].matches("model.language_model.layers.2.self_attn.q_proj.weight", 24));
        assert!(!rules[0].matches("model.language_model.layers.3.self_attn.q_proj.weight", 24));
        assert!(!rules[0].matches("model.language_model.layers.2.self_attn.o_proj.weight", 24));
        assert!(rules[1].matches("model.language_model.layers.21.self_attn.o_proj.weight", 24));
        assert!(!rules[1].matches("model.language_model.layers.20.self_attn.o_proj.weight", 24));
        assert!(rules[2].matches("lm_head.weight (tied)", 24));
        assert!(Rule::parse("head@first-eighth=int8").is_err());
        assert!(Rule::parse("o_proj=int8+o_proj=bf16").is_err());
        assert!(Rule::parse("q_proj=4").is_err());
    }
}
