//! The checkpoint in memory: the model structures, the packed weight layout
//! the emitted GEMM reads, and the loaders that fill them (the weights live in the huge-page
//! buffer of `core/hugepages.rs`).

pub mod gemma;
pub mod loader;
pub mod model;
pub mod weight;

pub use model::{
    Attention, DecoderLayer, GatedDeltaNet, Hyper, LayerBlock, Mlp, Model, Mtp, Qwen4Indexer,
    Qwen4Layer, Qwen4Ple, QwenMoe,
};
pub use weight::PackedBf16R16Weight;

pub mod gpt_oss;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod gpt_oss_cpu;
