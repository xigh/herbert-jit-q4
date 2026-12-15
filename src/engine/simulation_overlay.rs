//! Import dequantized projections in their original checkpoint row order.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::core::error::{HerbertError, Result};

#[derive(Deserialize)]
struct Tensor {
    filename: String,
    shape: [usize; 2],
    #[serde(skip)]
    reads: AtomicUsize,
}

#[derive(Deserialize)]
struct Manifest {
    model_type: String,
    scale: String,
    group: usize,
    tensors: BTreeMap<String, Tensor>,
}

pub(super) struct Overlay {
    root: PathBuf,
    manifest: Manifest,
}

impl Overlay {
    pub(super) fn load(root: &Path, model_type: &str, scale_fmt: u8) -> Result<Self> {
        let path = root.join("manifest.json");
        let manifest: Manifest =
            serde_json::from_slice(&std::fs::read(&path).map_err(|error| invalid(&path, error))?)
                .map_err(|error| invalid(&path, error))?;
        let expected_scale = match scale_fmt {
            0 => "f32",
            1 => "f16",
            2 => "bf16",
            _ => return Err(invalid(&path, "unsupported scale format")),
        };
        let dense_qwen = |name: &str| matches!(name, "qwen3_5" | "qwen3_5_text");
        if !dense_qwen(&manifest.model_type)
            || !dense_qwen(model_type)
            || manifest.group != 32
            || manifest.scale != expected_scale
            || manifest.tensors.is_empty()
        {
            return Err(invalid(
                &path,
                "model, scale or group differs from W4 simulation",
            ));
        }
        for (key, tensor) in &manifest.tensors {
            let basename = key.replace(':', "-");
            if basename.is_empty()
                || !basename
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
                || tensor.filename != format!("{basename}.safetensors")
            {
                return Err(invalid(&path, format!("invalid filename for {key}")));
            }
        }
        Ok(Self {
            root: root.into(),
            manifest,
        })
    }

    pub(super) fn read(&self, name: &str, rows: usize, columns: usize) -> Result<Option<Vec<u16>>> {
        let Some((layer, family)) = super::projection_rule::projection_identity(name) else {
            return Ok(None);
        };
        let key = layer.map_or_else(
            || format!("final:{family}"),
            |layer| format!("{layer}:{family}"),
        );
        let Some(entry) = self.manifest.tensors.get(&key) else {
            return Ok(None);
        };
        let path = self.root.join(&entry.filename);
        if entry.shape != [rows, columns] || rows < 64 || !columns.is_multiple_of(32) {
            return Err(invalid(
                &path,
                format!("ineligible shape for {name}: {rows}×{columns}"),
            ));
        }
        let bytes = std::fs::read(&path).map_err(|error| invalid(&path, error))?;
        let tensors = SafeTensors::deserialize(&bytes).map_err(|error| invalid(&path, error))?;
        let weight = tensors
            .tensor("weight")
            .map_err(|error| invalid(&path, error))?;
        if weight.dtype() != Dtype::BF16 || weight.shape() != entry.shape {
            return Err(invalid(
                &path,
                "expected a BF16 weight of the declared shape",
            ));
        }
        let weights: Vec<u16> = weight
            .data()
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        if weights.iter().any(|bits| bits & 0x7f80 == 0x7f80) {
            return Err(invalid(&path, "weight contains non-finite BF16 values"));
        }
        entry.reads.fetch_add(1, Ordering::Relaxed);
        Ok(Some(weights))
    }

    pub(super) fn validate(&self) -> Result<()> {
        for (key, entry) in &self.manifest.tensors {
            let reads = entry.reads.load(Ordering::Relaxed);
            if reads != 1 {
                return Err(invalid(
                    &self.root,
                    format!("{key} matched {reads} projections, expected one"),
                ));
            }
        }
        Ok(())
    }
}

fn invalid(path: &Path, error: impl std::fmt::Display) -> HerbertError {
    HerbertError::ModelLoad(format!("W4 overlay {}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{serialize_to_file, TensorView};

    #[test]
    fn overlay_reads_selected_projection_exactly_once() {
        let root =
            std::env::temp_dir().join(format!("herbert-overlay-test-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let result = std::panic::catch_unwind(|| {
            let manifest = serde_json::json!({
                "model_type": "qwen3_5_text", "group": 32, "scale": "f16",
                "tensors": {"final:head": {"filename": "final-head.safetensors", "shape": [64, 32]}}
            });
            std::fs::write(
                root.join("manifest.json"),
                serde_json::to_vec(&manifest).unwrap(),
            )
            .unwrap();
            let bytes = 0x3f80u16.to_le_bytes().repeat(64 * 32);
            let weight = TensorView::new(Dtype::BF16, vec![64, 32], &bytes).unwrap();
            serialize_to_file(
                [("weight", weight)],
                &None,
                &root.join("final-head.safetensors"),
            )
            .unwrap();

            assert!(Overlay::load(&root, "qwen3_5", 0).is_err());
            let overlay = Overlay::load(&root, "qwen3_5", 1).unwrap();
            assert!(overlay
                .read("model.embed_tokens.weight", 64, 32)
                .unwrap()
                .is_none());
            assert!(overlay.read("lm_head.weight (tied)", 32, 64).is_err());
            assert!(overlay.validate().is_err());
            let bits = overlay
                .read("lm_head.weight (tied)", 64, 32)
                .unwrap()
                .unwrap();
            assert_eq!(bits, vec![0x3f80; 64 * 32]);
            overlay.validate().unwrap();
            overlay.read("lm_head.weight", 64, 32).unwrap();
            assert!(overlay.validate().is_err());
        });
        std::fs::remove_dir_all(&root).unwrap();
        if let Err(failure) = result {
            std::panic::resume_unwind(failure);
        }
    }
}
