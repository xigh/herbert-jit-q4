//! The target boundary. Every module that emits machine code lives under its
//! target — `x86` (`iced-x86`, AVX2/AVX-512), `aarch64` (the `a64` crate,
//! NEON with the BF16 extension) or `riscv64` (the `rv` crate, RVV 1.0 with
//! the bf16 extensions) — and exactly one is compiled in. The
//! specifications (`jit/emit*.rs`), the drivers, the plan, the lowering, the
//! options and the runtime stay above it and reach the target only through
//! `Target` and `KernelSet`, resolved statically on `Native`.

use crate::core::error::Result;
use crate::jit::emit::MicroKernelSpec;
use crate::jit::emit_conv::ConvSpec;
use crate::jit::emit_elem::ElemSpec;
use crate::jit::emit_gated_norm::GatedNormSpec;
use crate::jit::emit_recurrence::RecurrenceSpec;
use crate::jit::emit_sdpa::{Pass, SdpaKernelSpec, SdpaPrefillSpec};
use crate::jit::execution::abi::{AttentionSpec, KvSpec, Shape, TaskGrid};
use crate::jit::execution::{ExecutionError, ExecutionPlan, GeneratedKernel};
use crate::jit::ir::{Decline, GemmShape, TileShape};

#[cfg(target_arch = "aarch64")]
pub mod aarch64;
#[cfg(target_arch = "riscv64")]
pub mod riscv64;
#[cfg(target_arch = "x86_64")]
pub mod x86;

/// Declares a function with the calling convention of generated code on this target: SysV64
/// on x86-64, on every operating system (Windows included); C elsewhere.
#[cfg(target_arch = "x86_64")]
macro_rules! generated_abi {
    ($(#[$meta:meta])* $vis:vis unsafe fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        $(#[$meta])* $vis unsafe extern "sysv64" fn $name($($arg: $ty),*) $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! generated_abi {
    ($(#[$meta:meta])* $vis:vis unsafe fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        $(#[$meta])* $vis unsafe extern "C" fn $name($($arg: $ty),*) $body
    };
}
/// The pointer type of a function with the calling convention of generated code;
/// `generated_fn!(A, B => R)` returns `R`.
#[cfg(target_arch = "x86_64")]
macro_rules! generated_fn {
    ($($ty:ty),* => $ret:ty) => { unsafe extern "sysv64" fn($($ty),*) -> $ret };
    ($($ty:ty),* $(,)?) => { unsafe extern "sysv64" fn($($ty),*) };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! generated_fn {
    ($($ty:ty),* => $ret:ty) => { unsafe extern "C" fn($($ty),*) -> $ret };
    ($($ty:ty),* $(,)?) => { unsafe extern "C" fn($($ty),*) };
}
pub(crate) use generated_abi;
pub(crate) use generated_fn;

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod lfm_tests;
#[cfg(test)]
mod mamba_tests;
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod window_attn_tests;

/// The target compiled into this binary.
#[cfg(target_arch = "x86_64")]
pub(crate) type Native = x86::X86;
/// The target compiled into this binary.
#[cfg(target_arch = "aarch64")]
pub(crate) type Native = aarch64::Arm64;
/// The target compiled into this binary.
#[cfg(target_arch = "riscv64")]
pub(crate) type Native = riscv64::Rv64;

/// One assembled whole-call page, before it is mapped executable.
pub(crate) struct Assembled {
    pub code: Vec<u8>,
    /// Entries without and with the progress bridge.
    pub entry_offsets: [usize; 2],
    pub kernel_offsets: Vec<usize>,
    /// Offset of every runtime call and the `RunContext` field it calls through.
    pub runtime_calls: Vec<(usize, usize)>,
}

/// Rows interleaved per block of an R16-packed bf16 weight, as the target's GEMM reads them.
pub const R16_ROWS: usize = <Native as Target>::R16_ROWS;

/// The tile the target's bf16 GEMM uses for `shape`.
pub fn gemm_tile(shape: GemmShape) -> TileShape {
    <Native as Target>::gemm_tile(shape)
}
/// How the target runs a projection of `shape` in a regime of `rows` rows per
/// block: the vector tile of [`gemm_tile`], or its matrix engine.
pub fn gemm_plan(shape: GemmShape, rows: usize) -> crate::jit::emit::GemmPlan {
    <Native as Target>::gemm_plan(shape, rows)
}
/// Select the GEMM plan from the format recorded when the projection was packed.
pub(crate) fn gemm_plan_for_format(
    shape: GemmShape,
    rows: usize,
    format: crate::model::weight::PackedWeightFormat,
) -> crate::jit::emit::GemmPlan {
    <Native as Target>::gemm_plan_for_format(shape, rows, format)
}

/// [`gemm_plan`] for bf16 weights whatever `--int8` and `--q4` say: the vision tower's projections,
/// whose weights stay bf16.
pub fn gemm_plan_bf16(shape: GemmShape, rows: usize) -> crate::jit::emit::GemmPlan {
    <Native as Target>::gemm_plan_bf16(shape, rows)
}
/// Does `tile` fit the target's registers?
pub fn tile_fits(tile: TileShape) -> std::result::Result<(), Decline> {
    <Native as Target>::tile_fits(tile)
}
/// The widest legal tile width ≤ `max_cols` at `mr` rows, on the target.
pub fn widest_tile(mr: usize, max_cols: usize) -> Option<usize> {
    <Native as Target>::widest_tile(mr, max_cols)
}
/// The target side of [`MicroKernelSpec::check`].
pub(crate) fn check_gemm(spec: &MicroKernelSpec) -> std::result::Result<(), Decline> {
    <Native as Target>::check_gemm(spec)
}
/// The target side of [`RecurrenceSpec::check`].
pub(crate) fn check_recurrence(spec: &RecurrenceSpec) -> std::result::Result<(), Decline> {
    <Native as Target>::check_recurrence(spec)
}
pub(crate) fn emit_gemm(spec: &MicroKernelSpec) -> Result<Vec<u8>> {
    <Native as Target>::emit_gemm(spec)
}
pub(crate) fn emit_elem(spec: &ElemSpec) -> Result<Vec<u8>> {
    <Native as Target>::emit_elem(spec)
}
pub(crate) fn emit_sdpa(spec: &SdpaKernelSpec, pass: Option<Pass>) -> Result<Vec<u8>> {
    <Native as Target>::emit_sdpa(spec, pass)
}
pub(crate) fn emit_sdpa_prefill(spec: &SdpaPrefillSpec) -> Result<Vec<u8>> {
    <Native as Target>::emit_sdpa_prefill(spec)
}
pub(crate) fn emit_conv(spec: &ConvSpec) -> Result<Vec<u8>> {
    <Native as Target>::emit_conv(spec)
}
pub(crate) fn emit_recurrence(spec: &RecurrenceSpec) -> Result<Vec<u8>> {
    <Native as Target>::emit_recurrence(spec)
}
pub(crate) fn emit_gated_norm(spec: &GatedNormSpec) -> Result<Vec<u8>> {
    <Native as Target>::emit_gated_norm(spec)
}

/// Copy machine code into a fresh anonymous mapping and make it executable.
///
/// `fill` writes the code into the zeroed read-write buffer of `len` bytes.
/// On AArch64 and RISC-V the instruction cache does not see data writes: the
/// range is invalidated (on RISC-V, on every hart) before the mapping turns
/// read-execute, or a core could run stale words.
pub(crate) fn map_exec(len: usize, fill: impl FnOnce(&mut [u8])) -> std::io::Result<memmap2::Mmap> {
    let mut map = memmap2::MmapMut::map_anon(len.max(1))?;
    fill(&mut map[..]);
    #[cfg(target_arch = "aarch64")]
    aarch64::flush_icache(map.as_ptr(), map.len());
    #[cfg(target_arch = "riscv64")]
    riscv64::flush_icache(map.as_ptr(), map.len());
    map.make_exec()
}

/// What the plan needs from a target around its kernels.
pub(crate) trait Target {
    /// Weight packing chosen by the target: rows per R16 block.
    const R16_ROWS: usize;
    /// The bf16 GEMM tile for a shape on this machine.
    fn gemm_tile(shape: GemmShape) -> TileShape;
    /// The GEMM plan of a regime of `rows` rows per block.
    fn gemm_plan(shape: GemmShape, _rows: usize) -> crate::jit::emit::GemmPlan {
        crate::jit::emit::GemmPlan {
            tile: Self::gemm_tile(shape),
            opts: Default::default(),
        }
    }
    /// The GEMM plan for the format stored with a projection.
    fn gemm_plan_for_format(
        shape: GemmShape,
        rows: usize,
        _format: crate::model::weight::PackedWeightFormat,
    ) -> crate::jit::emit::GemmPlan {
        Self::gemm_plan_bf16(shape, rows)
    }
    /// The GEMM plan of bf16 weights, whatever `--int8` and `--q4` say.
    fn gemm_plan_bf16(shape: GemmShape, rows: usize) -> crate::jit::emit::GemmPlan {
        Self::gemm_plan(shape, rows)
    }
    /// Does the tile fit the registers of the GEMM micro-kernel?
    fn tile_fits(tile: TileShape) -> std::result::Result<(), Decline>;
    /// The widest legal width ≤ `max_cols` for `mr` rows, or `None`.
    fn widest_tile(mr: usize, max_cols: usize) -> Option<usize>;
    /// The register and addressing budget of one micro-kernel.
    fn check_gemm(spec: &MicroKernelSpec) -> std::result::Result<(), Decline>;
    /// The register budget of the recurrence kernel.
    fn check_recurrence(spec: &RecurrenceSpec) -> std::result::Result<(), Decline>;
    /// The GEMM micro-kernel.
    fn emit_gemm(spec: &MicroKernelSpec) -> Result<Vec<u8>>;
    /// An elementwise kernel.
    fn emit_elem(spec: &ElemSpec) -> Result<Vec<u8>>;
    /// The decode attention of one head, whole or one pass.
    fn emit_sdpa(spec: &SdpaKernelSpec, pass: Option<Pass>) -> Result<Vec<u8>>;
    /// The prefill attention block.
    fn emit_sdpa_prefill(spec: &SdpaPrefillSpec) -> Result<Vec<u8>>;
    /// The DeltaNet causal conv + SiLU of one position.
    fn emit_conv(spec: &ConvSpec) -> Result<Vec<u8>>;
    /// The DeltaNet recurrence of one head and one position.
    fn emit_recurrence(spec: &RecurrenceSpec) -> Result<Vec<u8>>;
    /// The DeltaNet gated RMS norm.
    fn emit_gated_norm(spec: &GatedNormSpec) -> Result<Vec<u8>>;
    /// Check the control-flow boundary of an emitted kernel.
    fn audit_kernel(bytes: &[u8]) -> std::result::Result<(), ExecutionError>;
    /// The machine code of a kernel that only returns.
    fn ret_kernel() -> std::result::Result<Vec<u8>, ExecutionError>;
    /// Emit both entries of `plan`, the shared barrier when requested, and its kernels.
    fn assemble(
        plan: &ExecutionPlan,
        hybrid_spin: Option<u32>,
        trace_sync: bool,
        trace_pmu: bool,
        shared_barrier: bool,
        fuse_serial: bool,
    ) -> std::result::Result<Assembled, ExecutionError>;
    /// Verify every call of an assembled page, runtime calls included.
    fn audit_calls(
        code: &[u8],
        runtime_calls: &[(usize, usize)],
    ) -> std::result::Result<(), ExecutionError>;
}

type Kernel = std::result::Result<GeneratedKernel, ExecutionError>;

/// One constructor per kernel specification the lowering uses.
pub(crate) trait KernelSet {
    // Block frame.
    fn begin_block(max_batch: usize, grids: &[TaskGrid]) -> Kernel;
    fn end_block() -> Kernel;
    // Embedding and output.
    fn embedding() -> Kernel;
    fn argmax_bf16() -> Kernel;
    /// The argmax in slices then a merge (`Knobs::argmax_tasks`); AArch64 and RISC-V.
    fn argmax_slices() -> Kernel;
    fn argmax_merge() -> Kernel;
    // Row transforms.
    fn elementary(kernel: &crate::jit::elem::CompiledElem) -> Kernel;
    fn offset(factor: usize, subtract: usize) -> Kernel;
    /// `norm` = `None`: the RoPE alone (a model without per-head norms, Qwen2.5).
    fn norm_rope(
        norm: Option<&crate::jit::elem::CompiledElem>,
        rope: &crate::jit::elem::CompiledElem,
        heads: usize,
        stride: usize,
    ) -> Kernel;
    // Projections.
    fn bf16_tile_selector(gemm: &crate::jit::compile::CompiledGemm) -> Kernel;
    /// Several projections of one input in one node (`Knobs::fuse_projections`); AArch64.
    fn bf16_multi_tile_selector(parts: &[&crate::jit::compile::CompiledGemm]) -> Kernel;
    /// `inner` with prefetching tasks after its `inner_tasks` (`(address, bytes, tasks)` ranges;
    /// x86-64, `Knobs::qwen4_prefetch_mixer`).
    fn with_prefetch(
        inner: GeneratedKernel,
        inner_tasks: usize,
        ranges: &[(u64, usize, usize)],
    ) -> Kernel {
        let _ = (inner, inner_tasks, ranges);
        Err(ExecutionError(
            "this target has no prefetching tasks".into(),
        ))
    }
    /// [`Self::bf16_multi_tile_selector`] with x86-64's options: `one_row` (the tiles' heights may
    /// differ: a block of one row has one row tile in every part) and `prefetch_tasks` tasks
    /// after the projections' that prefetch
    /// [`crate::jit::execution::abi::Bf16MultiCall::prefetch`].
    fn bf16_multi_tile_selector_with(
        parts: &[&crate::jit::compile::CompiledGemm],
        one_row: bool,
        prefetch_tasks: usize,
    ) -> Kernel {
        if one_row || prefetch_tasks > 0 {
            return Err(ExecutionError(
                "this target has no one-row or prefetching fused projection node".into(),
            ));
        }
        Self::bf16_multi_tile_selector(parts)
    }
    /// `(call: *const PackCall, block)`: sixteen rows of `A` packed by pairs of
    /// `K` for the matrix engine ([`crate::jit::emit::packed_a_bytes`]). Only
    /// asked when [`Target::gemm_plan`] chose the matrix engine.
    fn bf16_pack(k: usize) -> Kernel {
        let _ = k;
        Err(ExecutionError(
            "this target has no matrix engine to pack for".into(),
        ))
    }
    /// `(call: *const PackCall, block)`: thirty-two rows of `A` packed by
    /// single `K` for Apple's AMX ([`crate::jit::emit::packed_a_amx_bytes`]),
    /// bf16, or under the weights of `--f16` in the form of
    /// `neon.amx_a` ([`crate::jit::emit::AmxF16A`]). Only asked when
    /// [`Target::gemm_plan`] chose the AMX.
    fn bf16_pack_amx(k: usize, neon: crate::jit::emit::NeonOptions) -> Kernel {
        let _ = (k, neon);
        Err(ExecutionError("this target has no AMX to pack for".into()))
    }
    /// `(call: *const PackCall, row)`: one row of `A` quantized to int8 for the `sdot` GEMM
    /// (`jit/int8.rs`). Only asked when [`Target::gemm_plan`] chose the int8 kernel.
    fn int8_quantize(k: usize) -> Kernel {
        let _ = k;
        Err(ExecutionError("this target has no int8 GEMM".into()))
    }
    /// `(call: *const PackCall, task)`, task = row · chunks + chunk: [`Self::int8_quantize`] by
    /// chunks of a row's groups (x86-64, `Knobs::quant_chunk`).
    fn int8_quantize_chunks(k: usize, chunks: usize) -> Kernel {
        let _ = (k, chunks);
        Err(ExecutionError(
            "this target has no chunked int8 quantization".into(),
        ))
    }
    /// `(call: *const RouteCall)`: the router of a mixture-of-experts layer (AArch64 only).
    fn moe_route(experts: usize, top_k: usize) -> Kernel {
        let _ = (experts, top_k);
        Err(ExecutionError(
            "this target has no mixture-of-experts kernels".into(),
        ))
    }
    /// `(call: *const CombineCall)`: the weighted sum of the chosen experts (AArch64 only).
    fn moe_combine(dim: usize, top_k: usize) -> Kernel {
        let _ = (dim, top_k);
        Err(ExecutionError(
            "this target has no mixture-of-experts kernels".into(),
        ))
    }
    /// `(call: *const RouteRowsCall)`: the router of a block of rows, the rows gathered by expert
    /// (x86-64 and AArch64).
    fn moe_route_rows(spec: crate::jit::execution::abi::RouteRowsSpec) -> Kernel {
        let _ = spec;
        Err(ExecutionError(
            "this target has no mixture-of-experts kernels for a block of rows".into(),
        ))
    }
    /// One of the three nodes of the router of a block ([`crate::jit::execution::abi::RoutePart`],
    /// x86-64).
    fn moe_route_rows_part(
        spec: crate::jit::execution::abi::RouteRowsSpec,
        part: crate::jit::execution::abi::RoutePart,
    ) -> Kernel {
        let _ = (spec, part);
        Err(ExecutionError(
            "this target has no router of a block in parts".into(),
        ))
    }
    /// `(call: *const CombineRowsCall, row)`: the weighted sum of the experts of one row of a block
    /// (x86-64 and AArch64).
    fn moe_combine_rows(dim: usize, top_k: usize) -> Kernel {
        let _ = (dim, top_k);
        Err(ExecutionError(
            "this target has no mixture-of-experts kernels for a block of rows".into(),
        ))
    }
    /// `(call: *const RouteCall)`: the router of one row with the weights of `rule`
    /// ([`Self::moe_route`] is Gemma's).
    fn moe_route_rule(
        experts: usize,
        top_k: usize,
        rule: crate::jit::execution::abi::RouteRule,
    ) -> Kernel {
        let _ = (experts, top_k, rule);
        Err(ExecutionError(
            "this target has no router for this rule".into(),
        ))
    }
    /// `(call: *const QwenOutCall, row)`: the end of a sparse block of `qwen3_5_moe` and the
    /// residual, one row.
    fn moe_qwen_out(dim: usize, top_k: usize) -> Kernel {
        let _ = (dim, top_k);
        Err(ExecutionError(
            "this target has no kernels for the experts of qwen3_5_moe".into(),
        ))
    }
    /// [`Self::moe_qwen_out`] by `chunks` tasks a row (`Knobs::moe_out_chunks`, x86-64).
    fn moe_qwen_out_chunks(dim: usize, top_k: usize, chunks: usize) -> Kernel {
        let _ = (dim, top_k, chunks);
        Err(ExecutionError(
            "this target has no chunked expert output".into(),
        ))
    }
    // Attention and KV.
    fn attention_tile_selector(
        sdpa: &crate::jit::sdpa::CompiledSdpa,
        prefill: Option<&crate::jit::sdpa::CompiledSdpaPrefill>,
        spec: AttentionSpec,
    ) -> Kernel;
    fn kv_append(spec: KvSpec) -> Kernel;
    // DeltaNet.
    fn delta_convolution(
        shape: Shape,
        kernel: Option<&crate::jit::conv::CompiledConv>,
        fma: bool,
    ) -> Kernel;
    fn delta_recurrence(
        shape: Shape,
        kernel: Option<&crate::jit::recurrence::CompiledRecurrence>,
    ) -> Kernel;
    fn delta_normed_gate(
        dim: usize,
        kernel: Option<&crate::jit::gated_norm::CompiledGatedNorm>,
        fma: bool,
    ) -> Kernel;
    fn delta_interleave(nv: usize) -> Kernel;
    fn delta_l2_gates(shape: Shape, fma: bool) -> Kernel;
    // Mamba2 (Granite 4) in the DeltaNet's places.
    /// `(call: *const ConvCall, channel block)`: the causal conv with the channels' biases, then
    /// SiLU.
    fn mamba_convolution(shape: Shape, fma: bool) -> Kernel {
        let _ = (shape, fma);
        Err(ExecutionError("this target has no Mamba2 kernels".into()))
    }
    /// `(call: *const GateCall, row·nv + head)`: `dt = softplus(a + dt_bias)` into `beta`, its
    /// decay.
    fn mamba_gates(nv: usize, fma: bool) -> Kernel {
        let _ = (nv, fma);
        Err(ExecutionError("this target has no Mamba2 kernels".into()))
    }
    /// `(call: *const RecurrenceCall, head)`: Mamba2's recurrence over the block's rows.
    fn mamba_recurrence(
        shape: Shape,
        kernel: Option<&crate::jit::recurrence::CompiledRecurrence>,
    ) -> Kernel {
        let _ = (shape, kernel);
        Err(ExecutionError("this target has no Mamba2 kernels".into()))
    }
    /// `(call: *const NormCall, row)`: `w · rms(y · silu(z))` over the whole row, to bf16.
    fn mamba_normed_gate(dim: usize, fma: bool) -> Kernel {
        let _ = (dim, fma);
        Err(ExecutionError("this target has no Mamba2 kernels".into()))
    }
    /// `(call: *const ShortConvCall, channel block)`: LiquidAI's gated short convolution (LFM2)
    /// over the block's rows, sixteen of `width` channels, `taps` taps.
    fn short_conv(width: usize, taps: usize) -> Kernel {
        let _ = (width, taps);
        Err(ExecutionError(
            "this target has no short convolution (LFM2)".into(),
        ))
    }
    /// `(call: *const ShortConvBidirCall, channel block)`: LFM2's short convolution read as an
    /// encoder (not causal, bounded by each row's input), sixteen of `width` channels, `taps`
    /// taps.
    fn short_conv_bidir(width: usize, taps: usize) -> Kernel {
        let _ = (width, taps);
        Err(ExecutionError(
            "this target has no bidirectional short convolution (LFM2 encoder)".into(),
        ))
    }
    /// `(call: *const HeadGateCall, head)`: LFM3's gate on one head's output over the block's rows,
    /// `heads` heads of `head_dim`: `o = bf16(o · bf16(σ(g)))`.
    fn head_gate(heads: usize, head_dim: usize) -> Kernel {
        let _ = (heads, head_dim);
        Err(ExecutionError("this target has no head gate (LFM3)".into()))
    }
    // Qwen4 (`qwen4_moe`, `schedule/qwen4.rs`): x86-64 only for now.
    /// `(call: *const NormCall, row)`: the DeltaNet's gated norm with the gate `σ(z)`.
    fn delta_normed_gate_sigmoid(dim: usize) -> Kernel {
        let _ = dim;
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(x: *const f32, w, hn)`, `xmm0` eps: one stream's RMS norm, `(1 + w)`, to bf16.
    fn qwen4_hc_norm(h: usize) -> Kernel {
        let _ = h;
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(tables, dn: *const f32, u)`, `xmm0` 1/hc: `u = bf16(silu(dn / hc))`, `count` values.
    fn qwen4_hc_act(count: usize) -> Kernel {
        let _ = count;
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(tables, dn, u, codes, scales)`, `xmm0` 1/hc: [`Self::qwen4_hc_act`] then its `count`
    /// values quantized to int8 (`Knobs::qwen4_act_quant`, x86-64).
    fn qwen4_hc_act_quant(count: usize) -> Kernel {
        let _ = count;
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(tables, up: *const f32, hn, xn)`, `xmm0` 1/hc: `xn = bf16(Σ_s σ(up_s)·hn_s / hc)`, `count`
    /// columns.
    fn qwen4_hc_mix(hc: usize, h: usize, count: usize) -> Kernel {
        let _ = (hc, h, count);
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(x: *mut f32, y)`: a stream set to the embedding.
    fn qwen4_hc_init(h: usize) -> Kernel {
        let _ = h;
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(tables, x: *mut f32, y, gate: *const f32, zero)`, `xmm0` 1/hc: `x += 2σ(gate / hc)·y`,
    /// then `zero_len` bf16 of `zero` cleared when it is not null.
    fn qwen4_hc_inject(h: usize, zero_len: usize) -> Kernel {
        let _ = (h, zero_len);
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(call: *const Qwen4PleCall, stream)`: the PLE layer on one stream.
    fn qwen4_ple(hc: usize, h: usize, taps: usize, dilation: usize, eps: f32) -> Kernel {
        let _ = (hc, h, taps, dilation, eps);
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(call: *const Qwen4NgramCall, task)`: Qwen4's n-gram rows of a block gathered from the
    /// mapped table (`arch::x86::execution::ngram::gather`).
    fn qwen4_ngram_gather(spec: crate::jit::execution::abi::Qwen4NgramSpec) -> Kernel {
        let _ = spec;
        Err(ExecutionError(
            "this target has no emitted n-gram gather (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(call: *const Qwen4NgramCall)`: the block's tokens into the n-gram history.
    fn qwen4_ngram_advance(spec: crate::jit::execution::abi::Qwen4NgramSpec) -> Kernel {
        let _ = spec;
        Err(ExecutionError(
            "this target has no emitted n-gram gather (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(call: *const QsaCall, task)`: one of the QSA indexer's kernels
    /// (`arch::x86::execution::qsa`).
    fn qwen4_qsa(
        kind: crate::jit::execution::abi::QsaKernel,
        spec: crate::jit::execution::abi::QsaSpec,
    ) -> Kernel {
        let _ = (kind, spec);
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// Qwen4's `up` projection of a block with the mix of the streams in its epilogue
    /// ([`crate::jit::execution::abi::Qwen4UpMixCall`], x86-64).
    fn qwen4_up_mix(gemm: &crate::jit::compile::CompiledGemm, hc: usize, h: usize) -> Kernel {
        let _ = (gemm, hc, h);
        Err(ExecutionError(
            "this target has no fused up projection and mix".into(),
        ))
    }
    /// Qwen4's row kernels of a block of several rows ([`crate::jit::execution::abi::Qwen4Rows`]).
    fn qwen4_rows(kind: crate::jit::execution::abi::Qwen4Rows) -> Kernel {
        let _ = kind;
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// The QSA indexer over a block of rows ([`crate::jit::execution::abi::QsaRows`]).
    fn qwen4_qsa_rows(
        kind: crate::jit::execution::abi::QsaRows,
        spec: crate::jit::execution::abi::QsaSpec,
    ) -> Kernel {
        let _ = (kind, spec);
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
    /// `(call: *const QsaRowsAttention, task, scores, scratch)`: a block's attention row by row
    /// over each row's selection, on the decode's row kernel.
    fn qwen4_qsa_rows_attention(
        sdpa: &crate::jit::sdpa::CompiledSdpa,
        spec: crate::jit::execution::abi::QsaRowsAttentionSpec,
    ) -> Kernel {
        let _ = (sdpa, spec);
        Err(ExecutionError(
            "this target has no Qwen4 kernels (qwen4_moe: x86-64 only)".into(),
        ))
    }
}
