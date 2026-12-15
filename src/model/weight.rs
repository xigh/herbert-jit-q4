//! A weight matrix packed the way the emitted GEMM reads it: the R16 layout.
//!
//! What enters: a row-major bf16 matrix `[N, K]` straight from the checkpoint.
//! What comes out: the same values, reordered as
//! `[N/16 blocks, K_even/2 pairs, 16 rows, 2 values]`, so that one 64-byte load
//! brings a pair of K values for sixteen output rows and `vdpbf16ps` (or its
//! AVX2 emulation) multiplies it against a broadcast pair of activations.
//! Rows past N in the last block and the column past an odd K are zero.
//! In bf16 no value changes: bf16 in, the same bf16 out. The other forms share the struct: f16
//! (`w_f16`, AArch64 without BF16), and int8 or 4-bit groups with f32 scales (`w_int8`, `w_q4`;
//! [`crate::jit::int8::pack`], the bytes held in the `u16` vector) for the shapes
//! [`crate::jit::int8::gemm`] accepts.

use crate::core::error::{HerbertError, Result};
use crate::core::hugepages::HugeVec;
use crate::core::tensor::BF16;

pub const ROWS_INTERLEAVED: usize = crate::jit::arch::R16_ROWS;

/// Physical order and scalar encoding of one packed projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PackedWeightFormat {
    /// Interleaved pairs of BF16 weights.
    Bf16,
    /// F16 weights in two consecutive half-blocks per pair.
    F16,
    /// Signed INT8 with one F32 scale per 32 weights.
    Int8,
    /// Signed INT8 with one BF16 scale per 32 weights.
    Int8Compact,
    /// Signed Q4 with one F32 scale per 32 weights.
    Q4,
    /// A v0.2 scale16 encoding with its original layout.
    Q4Scale16Inline,
    Q4Scale16Separate,
    /// Signed Q4 with one BF16 scale per 32 weights.
    Q4Compact,
    /// Q4 with groups of 16 and BF16 scales.
    Q4CompactG16,
    /// Q4 with groups of 64 and BF16 scales.
    Q4CompactG64,
    /// Affine Q4 with a FP16 scale and a FP16 minimum per group of 32.
    Q4Affine,
    /// Affine Q4 with independent BF16 scale and minimum.
    Q4AffineBf16,
    /// Affine Q4 with FP16 bases and byte fields per super-block of 256.
    Q4Super8,
    /// Nonuniform IQ4_NL indices with FP16 scales in g32.
    Q4Table,
}

impl PackedWeightFormat {
    pub(crate) fn quantized_for(n: usize, k: usize) -> Self {
        if crate::jit::int8::q4_for(n) {
            if crate::jit::knobs::knobs().neon.q4_table {
                return Self::Q4Table;
            }
            if crate::jit::knobs::knobs().neon.q4_super8 {
                return Self::Q4Super8;
            }
            if crate::jit::knobs::knobs().neon.q4_affine_bf16 {
                return Self::Q4AffineBf16;
            }
            if crate::jit::knobs::knobs().neon.q4_affine {
                return Self::Q4Affine;
            }
            if crate::jit::knobs::knobs().neon.q4_packed_bf16_scale {
                match crate::jit::int8::packed_group_for_shape(n, k) {
                    16 => Self::Q4CompactG16,
                    64 => Self::Q4CompactG64,
                    _ => Self::Q4Compact,
                }
            } else {
                match crate::jit::int8::q4_s16(n, k) {
                    0 => Self::Q4,
                    1 => Self::Q4Scale16Inline,
                    2 => Self::Q4Scale16Separate,
                    _ => unreachable!("unsupported scale16 form"),
                }
            }
        } else {
            Self::selected_int8()
        }
    }

    fn selected_int8() -> Self {
        if crate::jit::knobs::knobs().neon.int8_packed_bf16_scale { Self::Int8Compact } else { Self::Int8 }
    }

    pub(crate) fn is_q4(self) -> bool {
        matches!(self, Self::Q4 | Self::Q4Scale16Inline | Self::Q4Scale16Separate | Self::Q4Compact | Self::Q4CompactG16 | Self::Q4CompactG64 | Self::Q4Affine | Self::Q4AffineBf16 | Self::Q4Super8 | Self::Q4Table)
    }

    pub(crate) fn is_quantized(self) -> bool {
        self.is_q4() || matches!(self, Self::Int8 | Self::Int8Compact)
    }

    pub(crate) fn q4_scale16(self) -> u8 {
        match self {
            Self::Q4Scale16Inline => 1,
            Self::Q4Scale16Separate => 2,
            _ => 0,
        }
    }

    pub(crate) fn q4_group(self) -> u8 {
        match self {
            Self::Q4CompactG16 => 16,
            Self::Q4CompactG64 => 64,
            _ => 32,
        }
    }

    pub(crate) fn q4_compact(self) -> bool {
        matches!(self, Self::Q4Compact | Self::Q4CompactG16 | Self::Q4CompactG64)
    }

    pub(crate) fn words(self, n: usize, k: usize) -> usize {
        let blocks = n.div_ceil(ROWS_INTERLEAVED);
        if self.q4_scale16() != 0 {
            blocks * crate::jit::int8::block_bytes_s16(k, true, self.q4_scale16()) / 2
        } else if self == Self::Q4Table {
            blocks * (k / crate::jit::int8::GROUP) * crate::jit::q4_layout::D4_GROUP_BYTES / 2
        } else if self == Self::Q4Super8 {
            blocks * crate::jit::q4_layout::super8_block_bytes(k) / 2
        } else if matches!(self, Self::Q4Affine | Self::Q4AffineBf16) {
            blocks * crate::jit::q4_layout::affine_block_bytes(k) / 2
        } else if self.is_q4() {
            blocks * crate::jit::int8::grouped_q4_block_bytes(k, self.q4_group().into(), self.q4_compact()) / 2
        } else if self.is_quantized() {
            blocks * crate::jit::int8::block_bytes_with_scale(k, false, self == Self::Int8Compact) / 2
        } else {
            blocks * k.div_ceil(2) * 2 * ROWS_INTERLEAVED
        }
    }

}

/// `R16` row-interleaved bf16 weight matrix: each pair is stored as
/// `[w(k0,row0), w(k1,row0), w(k0,row1), w(k1,row1), ...]`.
#[derive(Clone)]
pub struct PackedBf16R16Weight {
    /// Packed data in `[N/16 blocks, K_even/2 pairs, 16 rows, 2]` order.
    pub data_r16: HugeVec<BF16>,
    /// Encoding selected at pack time.
    pub format: PackedWeightFormat,
    /// Number of output features (rows).
    pub n: usize,
    /// Number of input features (columns).
    pub k: usize,
    /// K rounded up to even: the kernel consumes pairs.
    pub k_even: usize,
    /// Number of row blocks (= ceil(N / 16)).
    pub n_blocks: usize,
}

/// Native language head with two runs of whole R16 blocks.
pub(crate) struct MixedHeadR16 {
    pub(crate) q4: PackedBf16R16Weight,
    pub(crate) int8: PackedBf16R16Weight,
    /// For each vocabulary ID, the offset in the concatenated Q4 and INT8 logits.
    pub(crate) token_to_packed: Vec<u32>,
}

impl MixedHeadR16 {
    pub(crate) fn pack(
        data: &[BF16],
        n: usize,
        k: usize,
        selected: &[usize],
        importance: Option<&[f32]>,
    ) -> Result<Self> {
        if n.checked_mul(k) != Some(data.len())
            || n > u32::MAX as usize
            || !n.is_multiple_of(ROWS_INTERLEAVED)
            || k == 0
            || !k.is_multiple_of(crate::jit::int8::GROUP)
            || selected.is_empty()
            || selected.len() >= n
            || !selected.len().is_multiple_of(ROWS_INTERLEAVED)
            || selected.last().is_some_and(|&row| row >= n)
            || selected.windows(2).any(|p| p[0] >= p[1])
            || importance.is_some_and(|v| v.len() != k)
        {
            return Err(HerbertError::ModelLoad(
                "invalid native mixed-head geometry or row selection".into(),
            ));
        }
        let q4_rows = n - selected.len();
        let mut token_to_packed = vec![0; n];
        let mut ordered = vec![0; data.len()];
        let (mut q4_at, mut int8_at) = (0, q4_rows);
        let mut selected = selected.iter().copied().peekable();
        for (token, source) in data.chunks_exact(k).enumerate() {
            let at = if selected.peek() == Some(&token) {
                selected.next();
                let at = int8_at;
                int8_at += 1;
                at
            } else {
                let at = q4_at;
                q4_at += 1;
                at
            };
            token_to_packed[token] = at as u32;
            ordered[at * k..(at + 1) * k].copy_from_slice(source);
        }
        let (q4_data, int8_data) = ordered.split_at(q4_rows * k);
        Ok(Self {
            q4: PackedBf16R16Weight::pack_quantized_as(
                q4_data,
                q4_rows,
                k,
                PackedWeightFormat::Q4Compact,
                importance,
            ),
            int8: PackedBf16R16Weight::pack_quantized_as(
                int8_data,
                n - q4_rows,
                k,
                PackedWeightFormat::Int8Compact,
                None,
            ),
            token_to_packed,
        })
    }
}

impl PackedBf16R16Weight {
    /// A weight of shape `n×k` **without data** — only for a tensor the model
    /// declares and never reads (an absent optional projection).
    pub fn empty(n: usize, k: usize) -> Self {
        let k_even = (k + 1) & !1;
        Self {
            data_r16: HugeVec::from_vec(Vec::new()),
            format: PackedWeightFormat::Bf16,
            n,
            k,
            k_even,
            n_blocks: n.div_ceil(ROWS_INTERLEAVED),
        }
    }

    /// `[a; b]`: the rows of `a` then those of `b`, from their packed forms. Every form (bf16, f16,
    /// int8, Q4) is blocks of rows, one after the other, so the two block runs are put end to
    /// end: `a` must end on a whole block and both must have been packed in the same form (the
    /// same `k`, a form chosen alike for both widths).
    pub fn stack(a: &Self, b: &Self) -> Result<Self> {
        let n = a.n + b.n;
        let words = |w: &Self| {
            if crate::jit::int8::gemm(w.n, w.k) {
                crate::jit::int8::weight_len(w.n, w.k)
            } else {
                w.n_blocks * w.k_even * ROWS_INTERLEAVED
            }
        };
        if a.k != b.k
            || a.format != b.format
            || !a.n.is_multiple_of(ROWS_INTERLEAVED)
            || !a.n.is_multiple_of(16)
            || crate::jit::int8::gemm(a.n, a.k) != crate::jit::int8::gemm(n, a.k)
            || crate::jit::int8::gemm(b.n, b.k) != crate::jit::int8::gemm(n, a.k)
            || crate::jit::int8::q4_for(a.n) != crate::jit::int8::q4_for(n)
            || crate::jit::int8::q4_for(b.n) != crate::jit::int8::q4_for(n)
            || crate::jit::int8::q4_s16(a.n, a.k) != crate::jit::int8::q4_s16(n, a.k)
            || crate::jit::int8::q4_s16(b.n, b.k) != crate::jit::int8::q4_s16(n, a.k)
            || a.data_r16.len() != words(a)
            || b.data_r16.len() != words(b)
            || a.data_r16.len() != a.format.words(a.n, a.k)
            || b.data_r16.len() != b.format.words(b.n, b.k)
        {
            return Err(HerbertError::ModelLoad(format!(
                "R16 stack: [{}, {}] on [{}, {}] cannot be put end to end",
                a.n, a.k, b.n, b.k
            )));
        }
        let mut data = Vec::with_capacity(a.data_r16.len() + b.data_r16.len());
        data.extend_from_slice(&a.data_r16);
        data.extend_from_slice(&b.data_r16);
        Ok(Self {
            data_r16: HugeVec::from_vec(data),
            format: a.format,
            n,
            k: a.k,
            k_even: a.k_even,
            n_blocks: n.div_ceil(ROWS_INTERLEAVED),
        })
    }

    /// Pack from row-major into the R16 layout the emitted GEMM consumes.
    pub fn pack_from_row_major_r16_only(data: &[BF16], n: usize, k: usize) -> Result<Self> {
        Self::pack_with_importance(data, n, k, None)
    }

    pub(crate) fn pack_with_importance(
        data: &[BF16], n: usize, k: usize, importance: Option<&[f32]>,
    ) -> Result<Self> {
        let expected = n.checked_mul(k).ok_or_else(|| {
            HerbertError::ModelLoad(format!("R16 pack: N*K overflows for N={n} K={k}"))
        })?;
        if data.len() != expected {
            return Err(HerbertError::ModelLoad(format!(
                "R16 pack: {} elements for N={n} K={k}, expected {expected}",
                data.len()
            )));
        }
        if crate::jit::int8::gemm(n, k) {
            let format = PackedWeightFormat::quantized_for(n, k);
            if format.is_q4() && importance.is_some_and(|weights| weights.len() != k) {
                return Err(HerbertError::ModelLoad(format!("Q4 importance width differs from projection width {k}")));
            }
            return Ok(Self::pack_quantized_as(data, n, k, format, importance));
        }
        if crate::jit::knobs::knobs().neon.w4_sim
            && k.is_multiple_of(crate::jit::int8::GROUP)
            && n >= 64
            && crate::jit::int8::q4_for_sim(n)
        {
            // `--w4-sim`: the weights `--q4` would pack, dequantized to bf16 (measurement only).
            let options = &crate::jit::knobs::knobs().neon;
            if options.w4_sim_reference_bits != 0 {
                let bits = options.w4_sim_reference_bits;
                eprintln!("[w-reference] {n}x{k} bits={bits} group=32 scale_fmt={}", options.q4_scale_fmt);
                let weights = crate::jit::int8::fake_symmetric_bf16(data, options.q4_scale_fmt, bits);
                return Self::pack_bf16(&weights, n, k);
            }
            let layout = options.q4_sim_layout;
            if layout != crate::jit::emit::Q4SimLayout::Uniform {
                if let Some(weights) = importance {
                    if weights.len() != k {
                        return Err(HerbertError::ModelLoad(format!(
                            "W4 importance width {} does not match projection width {k}", weights.len()
                        )));
                    }
                }
                let row_bytes = crate::jit::q4_layout::row_bytes(layout, k);
                eprintln!("[w4-layout] {n}x{k} {layout:?} search={} weighted={} row_bytes={row_bytes}",
                          options.q4_search, importance.is_some());
                let weights = crate::jit::q4_layout::simulate(
                    layout, data, k, options.q4_search, importance, options.q4_sim_layout_threads,
                );
                return Self::pack_bf16(&weights, n, k);
            }
            let requested = crate::jit::int8::q4_sim_group_for_shape(options, n, k);
            if requested == 8 {
                eprintln!("[w8-sim] {n}x{k} quantized to 8 bits and back to bf16 (group requested=32 effective=32, search=0, scale_fmt={})", options.q4_scale_fmt);
                let weights = crate::jit::int8::fake_int8_bf16(data, options.q4_scale_fmt);
                return Self::pack_bf16(&weights, n, k);
            }
            if options.q4_robust_loss != 0 {
                eprintln!("[w4-robust] {n}x{k} loss={}", options.q4_robust_loss);
            }
            let effective = crate::jit::int8::q4_sim_group_size(requested, k);
            eprintln!(
                "[w4-sim] {n}x{k} quantized to 4 bits and back to bf16 (group requested={requested} effective={effective}, search={}, scale_fmt={})",
                options.q4_search, options.q4_scale_fmt,
            );
            let weights = if let Some(importance) = importance {
                if importance.len() != k {
                    return Err(HerbertError::ModelLoad(format!(
                        "W4 importance width {} does not match projection width {k}", importance.len()
                    )));
                }
                eprintln!("[w4-sim] {n}x{k} weighted by column importance");
                crate::jit::int8::fake_q4_bf16_with_importance(data, n, k, options, Some(importance))
            } else {
                crate::jit::int8::fake_q4_bf16(data, n, k)
            };
            return Self::pack_bf16(&weights, n, k);
        }
        Self::pack_bf16(data, n, k)
    }

    /// The int8 / Q4 form of `--int8` / `--q4` whatever the width (`jit::int8::pack`), for a matrix
    /// of a few rows that [`Self::stack_int8`] puts after another (Qwen4's injection,
    /// `Knobs::qwen4_inject_q4`).
    pub fn pack_int8_forced(data: &[BF16], n: usize, k: usize) -> Result<Self> {
        if n.checked_mul(k) != Some(data.len())
            || !k.is_multiple_of(crate::jit::int8::GROUP)
            || !n.is_multiple_of(ROWS_INTERLEAVED)
        {
            return Err(HerbertError::ModelLoad(format!(
                "int8 pack: {} elements for N={n} K={k}",
                data.len()
            )));
        }
        let format = match crate::jit::int8::q4_s16_enabled() {
            0 => PackedWeightFormat::quantized_for(n, k),
            1 if crate::jit::int8::q4_for(n) => PackedWeightFormat::Q4Scale16Inline,
            2 if crate::jit::int8::q4_for(n) => PackedWeightFormat::Q4Scale16Separate,
            _ => PackedWeightFormat::quantized_for(n, k),
        };
        Ok(Self::pack_quantized_as(data, n, k, format, None))
    }

    pub(crate) fn pack_selected_int8(data: &[BF16], n: usize, k: usize) -> Result<Self> {
        if n.checked_mul(k) != Some(data.len()) || !crate::jit::int8::gemm(n, k) {
            return Err(HerbertError::ModelLoad(format!("ineligible INT8 projection {n}×{k}")));
        }
        Ok(Self::pack_quantized_as(data, n, k, PackedWeightFormat::selected_int8(), None))
    }

    pub(crate) fn pack_selected_q4(
        data: &[BF16], n: usize, k: usize, format: PackedWeightFormat, importance: Option<&[f32]>,
    ) -> Result<Self> {
        if n.checked_mul(k) != Some(data.len()) || !crate::jit::int8::gemm(n, k)
            || !crate::jit::int8::q4_for(n) || !format.is_q4()
            || importance.is_some_and(|weights| weights.len() != k)
        {
            return Err(HerbertError::ModelLoad(format!("ineligible Q4 layout override {n}×{k}")));
        }
        Ok(Self::pack_quantized_as(data, n, k, format, importance))
    }

    fn pack_quantized_as(data: &[BF16], n: usize, k: usize, format: PackedWeightFormat, importance: Option<&[f32]>) -> Self {
        let bytes = match format {
            PackedWeightFormat::Int8 | PackedWeightFormat::Int8Compact => crate::jit::int8::pack_int8_with_scale(
                data, n, k, crate::jit::int8::int8_offset(), format == PackedWeightFormat::Int8Compact,
            ),
            PackedWeightFormat::Q4Scale16Inline | PackedWeightFormat::Q4Scale16Separate =>
                crate::jit::int8::pack_form(data, n, k, format.q4_scale16()),
            PackedWeightFormat::Q4Table => {
                let search = crate::jit::knobs::knobs().neon.q4_search;
                crate::jit::q4_layout::pack_table(data, k, search, importance)
            }
            PackedWeightFormat::Q4Super8 => {
                let search = crate::jit::knobs::knobs().neon.q4_search;
                crate::jit::q4_layout::pack_super8(data, k, search, importance)
            }
            PackedWeightFormat::Q4AffineBf16 => {
                let search = crate::jit::knobs::knobs().neon.q4_search;
                crate::jit::q4_layout::pack_affine_bf16(data, k, search, importance)
            }
            PackedWeightFormat::Q4Affine => {
                let search = crate::jit::knobs::knobs().neon.q4_search;
                crate::jit::q4_layout::pack_affine(data, k, search, importance)
            }
            format if format.is_q4() => {
                let opts = &crate::jit::knobs::knobs().neon;
                let workers = if n > 100_000 { opts.q4_pack_threads } else { 1 };
                crate::jit::int8::pack_q4_grouped_with_importance(
                    data, n, k, format.q4_group().into(), opts.q4_grid8, opts.q4_search, workers,
                    format.q4_compact(), importance,
                )
            }
            _ => unreachable!("pack_quantized_as requires a quantized format"),
        };
        let words = bytes.as_chunks::<2>().0.iter().map(|&pair| u16::from_le_bytes(pair)).collect();
        Self {
            data_r16: HugeVec::from_vec(words),
            format,
            n,
            k,
            k_even: k,
            n_blocks: n.div_ceil(ROWS_INTERLEAVED),
        }
    }

    /// `[a; b]` of two matrices both in the int8 / Q4 form (`a` taking it at its width, `b` by
    /// [`Self::pack_int8_forced`]): their blocks of rows end to end.
    pub fn stack_int8(a: &Self, b: &Self) -> Result<Self> {
        let n = a.n + b.n;
        let words = |w: &Self| {
            w.format.words(w.n, w.k)
        };
        if a.k != b.k
            || a.format != b.format
            || !a.n.is_multiple_of(16)
            || !crate::jit::int8::gemm(a.n, a.k)
            || !crate::jit::int8::gemm(n, a.k)
            || a.data_r16.len() != words(a)
            || b.data_r16.len() != words(b)
            || a.data_r16.len() != a.format.words(a.n, a.k)
            || b.data_r16.len() != b.format.words(b.n, b.k)
        {
            return Err(HerbertError::ModelLoad(format!(
                "int8 stack: [{}, {}] on [{}, {}] cannot be put end to end",
                a.n, a.k, b.n, b.k
            )));
        }
        let mut data = Vec::with_capacity(a.data_r16.len() + b.data_r16.len());
        data.extend_from_slice(&a.data_r16);
        data.extend_from_slice(&b.data_r16);
        Ok(Self {
            data_r16: HugeVec::from_vec(data),
            format: a.format,
            n,
            k: a.k,
            k_even: a.k_even,
            n_blocks: n.div_ceil(ROWS_INTERLEAVED),
        })
    }

    /// [`Self::pack_from_row_major_r16_only`] in bf16 whatever `--int8` says (the f16 form under
    /// `--f16`, as the bf16 GEMM reads it): the vision tower's weights, which
    /// [`crate::jit::arch::gemm_plan_bf16`] multiplies.
    pub fn pack_bf16(data: &[BF16], n: usize, k: usize) -> Result<Self> {
        if n.checked_mul(k) != Some(data.len()) {
            return Err(HerbertError::ModelLoad(format!(
                "R16 pack: {} elements for N={n} K={k}",
                data.len()
            )));
        }
        let k_even = k
            .checked_add(1)
            .map(|value| value & !1)
            .ok_or_else(|| HerbertError::ModelLoad(format!("R16 pack: K={k} cannot be padded")))?;
        let n_blocks = n.div_ceil(ROWS_INTERLEAVED);
        let packed_len = n_blocks
            .checked_mul(k_even)
            .and_then(|length| length.checked_mul(ROWS_INTERLEAVED))
            .ok_or_else(|| {
                HerbertError::ModelLoad(format!(
                    "R16 pack: packed length overflows for N={n} K={k}"
                ))
            })?;
        let mut data_r16 = vec![0u16; packed_len];
        // `--f16` (AArch64 without BF16): f16 values, k-major inside each pair of a block.
        let f16 = cfg!(target_arch = "aarch64") && crate::jit::knobs::knobs().neon.w_f16;
        for block in 0..n_blocks {
            let nr = ROWS_INTERLEAVED.min(n - block * ROWS_INTERLEAVED);
            for kp in 0..(k_even / 2) {
                let k0 = kp * 2;
                let k1 = k0 + 1;
                let base = (block * (k_even / 2) + kp) * ROWS_INTERLEAVED * 2;
                for lane in 0..nr {
                    let row = block * ROWS_INTERLEAVED + lane;
                    let (v0, v1) = (
                        if k0 < k { data[row * k + k0] } else { 0 },
                        if k1 < k { data[row * k + k1] } else { 0 },
                    );
                    if f16 {
                        data_r16[base + lane] = bf16_to_f16(v0)?;
                        data_r16[base + ROWS_INTERLEAVED + lane] = bf16_to_f16(v1)?;
                    } else {
                        data_r16[base + lane * 2] = v0;
                        data_r16[base + lane * 2 + 1] = v1;
                    }
                }
            }
        }
        Ok(Self {
            data_r16: HugeVec::from_vec(data_r16),
            format: if f16 { PackedWeightFormat::F16 } else { PackedWeightFormat::Bf16 },
            n,
            k,
            k_even,
            n_blocks,
        })
    }
}

/// A bf16 weight as f16 bits, rounded to nearest even. A finite value past the f16 range (65504) is
/// refused: it would become an infinity in every product it enters. Subnormal f16 values keep fewer
/// bits (below 6e-5), an absolute error under 3e-8.
fn bf16_to_f16(bits: u16) -> Result<u16> {
    let x = f32::from_bits(u32::from(bits) << 16);
    let h = half::f16::from_f32(x);
    if x.is_finite() && h.is_infinite() {
        return Err(HerbertError::ModelLoad(format!(
            "f16 weights: {x} is beyond the f16 range"
        )));
    }
    Ok(h.to_bits())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::knobs::{Knobs, install};

    #[test]
    fn w4_sim_r16_hook() {
        // Kernel flags are write-once. A fresh test process exercises each installed grid.
        const GRID: &str = "HERBERT_TEST_W4_SIM_GRID";
        let Ok(grid) = std::env::var(GRID) else {
            for grid in ["7", "8"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "model::weight::tests::w4_sim_r16_hook", "--nocapture"])
                    .env(GRID, grid)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                    "grid {grid}: {}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr),
                );
            }
            return;
        };

        // +8 is asymmetric: it lands on -8 in grid 8 and +7 in grid 7.
        let grid8 = grid == "8";
        let mut knobs = Knobs::default();
        knobs.neon.w_int8 = false;
        knobs.neon.w_f16 = false;
        knobs.neon.w4_sim = true;
        knobs.neon.q4_grid8 = grid8;
        install(knobs).unwrap();

        let (n, k) = (64, 32);
        let mut data = vec![half::bf16::from_f32(3.25).to_bits(); n * k];
        for row in data.chunks_exact_mut(k) {
            row[0] = half::bf16::from_f32(8.0).to_bits();
        }

        let actual = PackedBf16R16Weight::pack_from_row_major_r16_only(&data, n, k).unwrap();
        let other = if grid8 { 3.0 } else { 24.0 / 7.0 };
        let mut simulated = vec![half::bf16::from_f32(other).to_bits(); n * k];
        for row in simulated.chunks_exact_mut(k) {
            row[0] = half::bf16::from_f32(8.0).to_bits();
        }
        let expected = PackedBf16R16Weight::pack_bf16(&simulated, n, k).unwrap();
        assert_eq!(&actual.data_r16[..], &expected.data_r16[..]);

        let small = &data[..(n - 1) * k];
        let actual = PackedBf16R16Weight::pack_from_row_major_r16_only(small, n - 1, k).unwrap();
        let expected = PackedBf16R16Weight::pack_bf16(small, n - 1, k).unwrap();
        assert_eq!(&actual.data_r16[..], &expected.data_r16[..]);
    }
}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod format_tests {
    use super::*;
    use crate::jit::ir::GemmShape;

    #[test]
    fn equal_projection_shapes_can_select_different_quantized_formats() {
        let shape = GemmShape { n: 64, k: 32 };
        let row: Vec<_> = (0..shape.k)
            .map(|column| half::bf16::from_f32((column as f32 - 12.0) / 17.0).to_bits())
            .collect();
        let data = row.repeat(shape.n);
        let q4 = PackedBf16R16Weight::pack_quantized_as(&data, shape.n, shape.k, PackedWeightFormat::Q4, None);
        let int8 = PackedBf16R16Weight::pack_quantized_as(&data, shape.n, shape.k, PackedWeightFormat::Int8, None);
        for weight in [&q4, &int8] {
            assert_eq!(weight.data_r16.len(), weight.format.words(shape.n, shape.k));
            for rows in [1, 16] {
                let plan = crate::jit::arch::gemm_plan_for_format(shape, rows, weight.format);
                assert!(plan.opts.neon.w_int8);
                assert_eq!(plan.opts.neon.w_q4, weight.format == PackedWeightFormat::Q4);
            }
        }
        assert!(q4.data_r16.len() < int8.data_r16.len());
        assert!(PackedBf16R16Weight::stack(&q4, &int8).is_err());
    }
}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod mixed_head_tests {
    use super::*;

    #[test]
    fn native_mixed_head_packs_exact_rows_and_inverts_vocabulary_order() {
        let (n, k) = (64, 32);
        let input: Vec<_> = (0..n * k)
            .map(|i| half::bf16::from_f32(((i * 13 % 97) as f32 - 51.0) / 17.0).to_bits())
            .collect();
        let selected: Vec<_> = (1..n).step_by(4).collect();
        let head = MixedHeadR16::pack(&input, n, k, &selected, None).unwrap();
        let mut expected = [Vec::new(), Vec::new()];
        for (id, row) in input.chunks_exact(k).enumerate() {
            let q8 = selected.binary_search(&id).is_ok();
            let at = head.token_to_packed[id] as usize;
            assert_eq!(
                at,
                expected[usize::from(q8)].len() / k + if q8 { 48 } else { 0 }
            );
            expected[usize::from(q8)].extend_from_slice(row);
        }
        for (weight, rows) in [&head.q4, &head.int8].into_iter().zip(expected) {
            let reference = PackedBf16R16Weight::pack_quantized_as(
                &rows,
                rows.len() / k,
                k,
                weight.format,
                None,
            );
            assert_eq!(&weight.data_r16[..], &reference.data_r16[..]);
        }
        assert_eq!(head.q4.data_r16.len() * 2, 3 * 288);
        assert_eq!(head.int8.data_r16.len() * 2, 544);
        assert!(MixedHeadR16::pack(&input, n, k, &[1; 16], None).is_err());
    }
}
