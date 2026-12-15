//! Simulated Q4 layouts with FP16 parameters, dequantized to BF16 at load.
use crate::jit::emit::Q4SimLayout;
use crate::jit::int8::{GROUP, q4_search_weights};

const SUPER: usize = 8 * GROUP;
// IQ4_NL reconstruction levels, in ascending code order.
pub(crate) const TABLE_LEVELS: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

const LEVELS: [f32; 16] = {
    let mut levels = [0.0; 16];
    let mut i = 0;
    while i < levels.len() {
        levels[i] = TABLE_LEVELS[i] as f32;
        i += 1;
    }
    levels
};

#[derive(Clone, Copy, Default)]
struct Affine {
    scale: f32,
    minimum: f32,
}

impl Affine {
    fn code(self, x: f32) -> f32 {
        if self.scale > 0.0 {
            ((x - self.minimum) / self.scale)
                .round_ties_even()
                .clamp(0.0, 15.0)
        } else {
            0.0
        }
    }
}

#[derive(Clone, Copy)]
enum AffinePrecision {
    Wide,
    Fp16,
    Bf16,
}

impl AffinePrecision {
    fn round(self, value: f32) -> f32 {
        match self {
            Self::Wide => value,
            Self::Fp16 => fp16(value),
            Self::Bf16 => half::bf16::from_f32(value).to_f32(),
        }
    }

    fn bits(self, value: f32) -> u16 {
        match self {
            Self::Fp16 => half::f16::from_f32(value).to_bits(),
            Self::Bf16 => half::bf16::from_f32(value).to_bits(),
            Self::Wide => unreachable!("wide affine parameters are used only during fitting"),
        }
    }
}

fn fp16(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

fn error(x: &[f32; GROUP], weight: &[f32; GROUP], reconstructed: impl Fn(f32) -> f32) -> f32 {
    x.iter()
        .zip(weight)
        .map(|(&x, &w)| w * (x - reconstructed(x)).powi(2))
        .sum()
}

fn refit_affine(x: &[f32; GROUP], weight: &[f32; GROUP], previous: Affine) -> Affine {
    let (mut w, mut wx, mut wq, mut wqq, mut wxq) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut code_min = 15.0f32;
    let mut code_max = 0.0f32;
    for (&x, &p) in x.iter().zip(weight) {
        let q = previous.code(x);
        if p > 0.0 {
            code_min = code_min.min(q);
            code_max = code_max.max(q);
        }
        w += p;
        wx += p * x;
        wq += p * q;
        wqq += p * q * q;
        wxq += p * x * q;
    }
    if w == 0.0 {
        return previous;
    }
    let mean = wx / w;
    let determinant = w * wqq - wq * wq;
    if code_min == code_max || determinant <= 0.0 {
        let scale = if code_max > 0.0 {
            mean.max(0.0) / code_max
        } else {
            0.0
        };
        return Affine {
            scale,
            minimum: mean.min(0.0),
        };
    }
    let scale = (w * wxq - wq * wx) / determinant;
    if scale <= 0.0 {
        return Affine {
            scale: 0.0,
            minimum: mean.min(0.0),
        };
    }
    let minimum = (wx - scale * wq) / w;
    if minimum > 0.0 {
        Affine {
            scale: (wxq / wqq).max(0.0),
            minimum: 0.0,
        }
    } else {
        Affine { scale, minimum }
    }
}

fn fit_affine(
    x: &[f32; GROUP],
    weight: &[f32; GROUP],
    mode: u8,
    precision: AffinePrecision,
) -> Affine {
    let minimum = x.iter().fold(0.0f32, |acc, &value| acc.min(value));
    let maximum = x.iter().fold(0.0f32, |acc, &value| acc.max(value));
    let span = maximum - minimum;
    let initial = Affine {
        scale: span / 15.0,
        minimum,
    };
    let stored = |params: Affine| Affine {
        scale: precision.round(params.scale),
        minimum: precision.round(params.minimum),
    };
    if mode == 0 || span == 0.0 {
        return stored(initial);
    }
    let score = |p: Affine| error(x, weight, |x| p.scale * p.code(x) + p.minimum);
    let mut best = stored(initial);
    let mut best_error = score(best);
    for step in -10..=10 {
        let start = Affine {
            scale: span / (15.0 + 0.1 * step as f32),
            minimum,
        };
        let first = refit_affine(x, weight, start);
        let second = refit_affine(x, weight, first);
        for candidate in [first, second].map(stored) {
            let cost = score(candidate);
            if cost < best_error {
                best = candidate;
                best_error = cost;
            }
        }
    }
    best
}

const D2_CODES_BYTES: usize = 8 * GROUP;
pub(crate) const D2_GROUP_BYTES: usize = D2_CODES_BYTES + 2 * 16 * 2;

pub(crate) fn affine_block_bytes(k: usize) -> usize {
    k / GROUP * D2_GROUP_BYTES
}

fn affine_input(
    bits: &[u16],
    mode: u8,
    importance: Option<&[f32]>,
) -> ([f32; GROUP], [f32; GROUP]) {
    let x = std::array::from_fn(|i| half::bf16::from_bits(bits[i]).to_f32());
    let mut weight = q4_search_weights(&x, mode);
    if let Some(importance) = importance {
        for (w, &factor) in weight.iter_mut().zip(importance) {
            *w *= factor;
        }
    }
    (x, weight)
}

/// Pack R16 × 32 blocks as quartets, sixteen FP16 scales and sixteen FP16 minima.
pub(crate) fn pack_affine(data: &[u16], k: usize, mode: u8, importance: Option<&[f32]>) -> Vec<u8> {
    pack_affine_with(data, k, mode, importance, AffinePrecision::Fp16)
}

/// Pack R16 × 32 with independently rounded BF16 scales and minima.
pub(crate) fn pack_affine_bf16(
    data: &[u16],
    k: usize,
    mode: u8,
    importance: Option<&[f32]>,
) -> Vec<u8> {
    pack_affine_with(data, k, mode, importance, AffinePrecision::Bf16)
}

fn pack_affine_with(
    data: &[u16],
    k: usize,
    mode: u8,
    importance: Option<&[f32]>,
    precision: AffinePrecision,
) -> Vec<u8> {
    assert!(k > 0 && k.is_multiple_of(GROUP) && data.len().is_multiple_of(k));
    assert!(importance.is_none_or(|weights| weights.len() == k));
    let rows = data.len() / k;
    let groups = k / GROUP;
    let mut output = vec![0; rows.div_ceil(16) * groups * D2_GROUP_BYTES];
    for (row, input) in data.chunks_exact(k).enumerate() {
        let lane = row % 16;
        for (group, bits) in input.chunks_exact(GROUP).enumerate() {
            let column = group * GROUP;
            let importance = importance.map(|weights| &weights[column..column + GROUP]);
            let (x, weight) = affine_input(bits, mode, importance);
            let params = fit_affine(&x, &weight, mode, precision);
            let base = (row / 16 * groups + group) * D2_GROUP_BYTES;
            write_affine_group(
                &mut output[base..base + D2_GROUP_BYTES],
                lane,
                x,
                params,
                precision,
            );
        }
    }
    output
}

fn write_q4_codes(block: &mut [u8], lane: usize, x: [f32; GROUP], params: Affine) {
    for (i, value) in x.into_iter().enumerate() {
        let unsigned = params.code(value) as u8;
        let code = if cfg!(target_arch = "aarch64") {
            unsigned ^ 8
        } else {
            unsigned
        };
        let byte = (i / 8) * 64 + lane * 4 + i % 4;
        block[byte] |= if i % 8 >= 4 { code << 4 } else { code };
    }
}

fn write_fp16(block: &mut [u8], at: usize, value: f32) {
    block[at..at + 2].copy_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
}

fn write_affine_group(
    block: &mut [u8],
    lane: usize,
    x: [f32; GROUP],
    params: Affine,
    precision: AffinePrecision,
) {
    write_q4_codes(block, lane, x, params);
    for (offset, value) in [(0, params.scale), (32, params.minimum)] {
        let at = D2_CODES_BYTES + offset + lane * 2;
        block[at..at + 2].copy_from_slice(&precision.bits(value).to_le_bytes());
    }
}

pub(crate) const D3_GROUP_BYTES: usize = D2_CODES_BYTES + 32;
pub(crate) const D3_SUPER_BYTES: usize = 8 * D3_GROUP_BYTES + 64;

pub(crate) fn super8_block_bytes(k: usize) -> usize {
    k / SUPER * D3_SUPER_BYTES + k % SUPER / GROUP * D2_GROUP_BYTES
}

/// Pack Q4 super-blocks of 256 columns with FP16 bases and unsigned eight-bit fields.
/// Remaining groups of 32 use the affine FP16 representation.
pub(crate) fn pack_super8(data: &[u16], k: usize, mode: u8, importance: Option<&[f32]>) -> Vec<u8> {
    assert!(k > 0 && k.is_multiple_of(GROUP) && data.len().is_multiple_of(k));
    assert!(importance.is_none_or(|weights| weights.len() == k));
    let stride = super8_block_bytes(k);
    let mut output = vec![0; (data.len() / k).div_ceil(16) * stride];
    for (row, input) in data.chunks_exact(k).enumerate() {
        let lane = row % 16;
        let row_base = row / 16 * stride;
        let mut start = 0;
        for (index, block) in input.chunks_exact(SUPER).enumerate() {
            let input_groups: [([f32; GROUP], [f32; GROUP]); 8] = std::array::from_fn(|group| {
                let column = group * GROUP;
                let weights = importance.map(|w| &w[start + column..start + column + GROUP]);
                affine_input(&block[column..column + GROUP], mode, weights)
            });
            let fitted = std::array::from_fn(|i| {
                fit_affine(
                    &input_groups[i].0,
                    &input_groups[i].1,
                    mode,
                    AffinePrecision::Wide,
                )
            });
            let base = SuperAffine::new(&fitted, 255.0);
            let block_base = row_base + index * D3_SUPER_BYTES;
            for (group, params) in fitted.into_iter().enumerate() {
                let fields = base.fields(params);
                let at = block_base + group * D3_GROUP_BYTES;
                write_q4_codes(
                    &mut output[at..at + D3_GROUP_BYTES],
                    lane,
                    input_groups[group].0,
                    base.decode(fields),
                );
                output[at + D2_CODES_BYTES + lane] = fields[0];
                output[at + D2_CODES_BYTES + 16 + lane] = fields[1];
            }
            let at = block_base + 8 * D3_GROUP_BYTES;
            write_fp16(&mut output, at + lane * 2, base.scale);
            write_fp16(&mut output, at + 32 + lane * 2, base.minimum_magnitude);
            start += SUPER;
        }
        let tail = row_base + start / SUPER * D3_SUPER_BYTES;
        for (group, bits) in input[start..].chunks_exact(GROUP).enumerate() {
            let column = start + group * GROUP;
            let importance = importance.map(|w| &w[column..column + GROUP]);
            let (x, weights) = affine_input(bits, mode, importance);
            let at = tail + group * D2_GROUP_BYTES;
            write_affine_group(
                &mut output[at..at + D2_GROUP_BYTES],
                lane,
                x,
                fit_affine(&x, &weights, mode, AffinePrecision::Fp16),
                AffinePrecision::Fp16,
            );
        }
    }
    output
}

fn table_code(x: f32) -> u8 {
    // All decision boundaries are multiples of half a unit. Equal distances choose
    // the upper code; either adjacent code attains the same squared error.
    const CODES: [u8; 481] = {
        let mut codes = [0; 481];
        let mut i = 0;
        let mut code = 0;
        while i < codes.len() {
            let value = i as f32 * 0.5 - 127.0;
            while code + 1 < LEVELS.len() && value >= (LEVELS[code] + LEVELS[code + 1]) * 0.5 {
                code += 1;
            }
            codes[i] = code as u8;
            i += 1;
        }
        codes
    };
    CODES[((x + 127.0) * 2.0).clamp(0.0, 480.0) as usize]
}

fn table_level(x: f32) -> f32 {
    LEVELS[table_code(x) as usize]
}

pub(crate) const D4_GROUP_BYTES: usize = D2_CODES_BYTES + 32;

/// Pack table indices in R16 quartets with one FP16 scale per row and group.
pub(crate) fn pack_table(data: &[u16], k: usize, mode: u8, importance: Option<&[f32]>) -> Vec<u8> {
    assert!(k > 0 && k.is_multiple_of(GROUP) && data.len().is_multiple_of(k));
    assert!(importance.is_none_or(|weights| weights.len() == k));
    let groups = k / GROUP;
    let mut output = vec![0; (data.len() / k).div_ceil(16) * groups * D4_GROUP_BYTES];
    for (row, input) in data.chunks_exact(k).enumerate() {
        let lane = row % 16;
        for (group, bits) in input.chunks_exact(GROUP).enumerate() {
            let column = group * GROUP;
            let importance = importance.map(|weights| &weights[column..column + GROUP]);
            let (values, weights) = affine_input(bits, mode, importance);
            let scale = fit_table(&values, &weights, mode);
            let start = (row / 16 * groups + group) * D4_GROUP_BYTES;
            let block = &mut output[start..start + D4_GROUP_BYTES];
            if scale != 0.0 {
                for (i, value) in values.into_iter().enumerate() {
                    let code = table_code(value / scale);
                    let byte = (i / 8) * 64 + lane * 4 + i % 4;
                    block[byte] |= if i % 8 >= 4 { code << 4 } else { code };
                }
            }
            write_fp16(block, D2_CODES_BYTES + lane * 2, scale);
        }
    }
    output
}

fn fit_table(x: &[f32; GROUP], weight: &[f32; GROUP], mode: u8) -> f32 {
    let peak = x.iter().fold(
        0.0f32,
        |acc, &value| if value.abs() > acc.abs() { value } else { acc },
    );
    if peak == 0.0 {
        return 0.0;
    }
    let mut best = fp16(peak / LEVELS[0]);
    if mode == 0 {
        return best;
    }
    let reconstruction = |value: f32, scale: f32| {
        if scale == 0.0 {
            0.0
        } else {
            scale * table_level(value / scale)
        }
    };
    let mut best_error = error(x, weight, |x| reconstruction(x, best));
    // At most 84 refit candidates plus the initial scale. Zero marks an empty
    // slot; offset the FP16 bit patterns so that both signed zeros fit.
    let mut seen = [0u32; 128];
    let mut first_evaluation = |bits: u16| {
        let key = u32::from(bits) + 1;
        let mut slot = (key.wrapping_mul(0x9e37_79b9) >> 25) as usize;
        while seen[slot] != 0 && seen[slot] != key {
            slot = (slot + 1) % seen.len();
        }
        let first = seen[slot] == 0;
        seen[slot] = key;
        first
    };
    first_evaluation(half::f16::from_f32(best).to_bits());
    for level in [LEVELS[0], LEVELS[15]] {
        for step in -10..=10 {
            let mut scale = peak / (level * (1.0 + 0.02 * step as f32));
            for _ in 0..2 {
                let (mut numerator, mut denominator) = (0.0f32, 0.0f32);
                for (&value, &weight) in x.iter().zip(weight) {
                    let q = table_level(value / scale);
                    numerator += weight * value * q;
                    denominator += weight * q * q;
                }
                if denominator == 0.0 || numerator == 0.0 {
                    break;
                }
                scale = numerator / denominator;
                let rounded = half::f16::from_f32(scale);
                if !first_evaluation(rounded.to_bits()) {
                    continue;
                }
                let candidate = rounded.to_f32();
                let cost = error(x, weight, |x| reconstruction(x, candidate));
                if cost < best_error {
                    best = candidate;
                    best_error = cost;
                }
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
struct SuperAffine {
    scale: f32,
    minimum_magnitude: f32,
    levels: f32,
}

impl SuperAffine {
    fn new(group: &[Affine; 8], levels: f32) -> Self {
        Self {
            scale: fp16(group.iter().map(|p| p.scale).fold(0.0f32, f32::max) / levels),
            minimum_magnitude: fp16(
                group.iter().map(|p| -p.minimum).fold(0.0f32, f32::max) / levels,
            ),
            levels,
        }
    }

    fn fields(self, params: Affine) -> [u8; 2] {
        let field = |value: f32, step: f32| {
            if step == 0.0 {
                0
            } else {
                (value / step).round_ties_even().clamp(0.0, self.levels) as u8
            }
        };
        [
            field(params.scale, self.scale),
            field(-params.minimum, self.minimum_magnitude),
        ]
    }

    fn decode(self, [scale, minimum]: [u8; 2]) -> Affine {
        Affine {
            scale: f32::from(scale) * self.scale,
            minimum: -(f32::from(minimum) * self.minimum_magnitude),
        }
    }
}

fn super_parameters(group: &[Affine; 8], levels: f32) -> [Affine; 8] {
    let base = SuperAffine::new(group, levels);
    group.map(|p| base.decode(base.fields(p)))
}

fn table_super_parameters(scales: [f32; 8]) -> [f32; 8] {
    let peak = scales.into_iter().fold(
        0.0f32,
        |acc, value| {
            if value.abs() > acc.abs() { value } else { acc }
        },
    );
    let base = fp16(peak / -32.0);
    if base == 0.0 {
        [0.0; 8]
    } else {
        scales.map(|scale| (scale / base).round_ties_even().clamp(-32.0, 31.0) * base)
    }
}

fn reconstruct_table(out: &mut [u16], values: [f32; GROUP], scale: f32) {
    for (dst, x) in out.iter_mut().zip(values) {
        let v = if scale == 0.0 {
            0.0
        } else {
            scale * table_level(x / scale)
        };
        *dst = half::bf16::from_f32(v).to_bits();
    }
}

/// Estimate bytes per complete row, using an affine g32 tail after complete super-blocks.
pub(crate) fn row_bytes(layout: Q4SimLayout, k: usize) -> usize {
    match layout {
        Q4SimLayout::Affine => k / GROUP * 20,
        Q4SimLayout::NonUniform => k / GROUP * 18,
        Q4SimLayout::NonUniformSuperBlock => k / SUPER * 136 + k % SUPER / GROUP * 18,
        Q4SimLayout::SuperBlock6 => k / SUPER * 144 + k % SUPER / GROUP * 20,
        Q4SimLayout::SuperBlock8 => k / SUPER * 148 + k % SUPER / GROUP * 20,
        Q4SimLayout::Uniform => unreachable!(),
    }
}

pub(crate) fn simulate(
    layout: Q4SimLayout,
    data: &[u16],
    k: usize,
    mode: u8,
    importance: Option<&[f32]>,
    workers: usize,
) -> Vec<u16> {
    let mut output = vec![0; data.len()];
    if data.is_empty() {
        return output;
    }
    let rows = data.len() / k;
    let chunk = k * rows.max(1).div_ceil(workers.clamp(1, rows.max(1)));
    if chunk >= data.len() {
        simulate_rows(layout, data, &mut output, k, mode, importance);
    } else {
        std::thread::scope(|scope| {
            for (input, output) in data.chunks(chunk).zip(output.chunks_mut(chunk)) {
                scope.spawn(move || simulate_rows(layout, input, output, k, mode, importance));
            }
        });
    }
    output
}

fn simulate_rows(
    layout: Q4SimLayout,
    data: &[u16],
    output: &mut [u16],
    k: usize,
    mode: u8,
    importance: Option<&[f32]>,
) {
    let group = |bits: &[u16], column: usize| {
        affine_input(
            bits,
            mode,
            importance.map(|weights| &weights[column..column + GROUP]),
        )
    };
    let to_bits = |v| half::bf16::from_f32(v).to_bits();
    for (input, output) in data.chunks_exact(k).zip(output.chunks_exact_mut(k)) {
        let mut column = 0;
        while column < k {
            let levels = match layout {
                Q4SimLayout::SuperBlock6 if k - column >= SUPER => Some(63.0),
                Q4SimLayout::SuperBlock8 if k - column >= SUPER => Some(255.0),
                _ => None,
            };
            if let Some(levels) = levels {
                let groups: [([f32; GROUP], [f32; GROUP]); 8] = std::array::from_fn(|i| {
                    let start = column + i * GROUP;
                    group(&input[start..start + GROUP], start)
                });
                let fitted = std::array::from_fn(|i| {
                    fit_affine(&groups[i].0, &groups[i].1, mode, AffinePrecision::Wide)
                });
                let params = super_parameters(&fitted, levels);
                for (i, p) in params.into_iter().enumerate() {
                    let start = column + i * GROUP;
                    for (dst, x) in output[start..start + GROUP].iter_mut().zip(groups[i].0) {
                        *dst = to_bits(p.scale * p.code(x) + p.minimum);
                    }
                }
                column += SUPER;
            } else if layout == Q4SimLayout::NonUniformSuperBlock && k - column >= SUPER {
                let groups: [([f32; GROUP], [f32; GROUP]); 8] = std::array::from_fn(|i| {
                    let start = column + i * GROUP;
                    group(&input[start..start + GROUP], start)
                });
                let scales = table_super_parameters(std::array::from_fn(|i| {
                    fit_table(&groups[i].0, &groups[i].1, mode)
                }));
                for (i, scale) in scales.into_iter().enumerate() {
                    let start = column + i * GROUP;
                    reconstruct_table(&mut output[start..start + GROUP], groups[i].0, scale);
                }
                column += SUPER;
            } else {
                let (x, weight) = group(&input[column..column + GROUP], column);
                let out = &mut output[column..column + GROUP];
                if matches!(
                    layout,
                    Q4SimLayout::NonUniform | Q4SimLayout::NonUniformSuperBlock
                ) {
                    reconstruct_table(out, x, fit_table(&x, &weight, mode));
                } else {
                    let p = fit_affine(&x, &weight, mode, AffinePrecision::Fp16);
                    for (dst, x) in out.iter_mut().zip(x) {
                        *dst = to_bits(p.scale * p.code(x) + p.minimum);
                    }
                }
                column += GROUP;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_bytes_and_zero_groups() {
        for (layout, full, tail) in [
            (Q4SimLayout::Affine, 160, 20),
            (Q4SimLayout::SuperBlock6, 144, 20),
            (Q4SimLayout::SuperBlock8, 148, 20),
            (Q4SimLayout::NonUniform, 144, 18),
            (Q4SimLayout::NonUniformSuperBlock, 136, 18),
        ] {
            assert_eq!(row_bytes(layout, SUPER + GROUP), full + tail);
            assert!(
                simulate(layout, &[0; SUPER + GROUP], SUPER + GROUP, 1, None, 2)
                    .iter()
                    .all(|&bits| bits & 0x7fff == 0)
            );
        }
    }

    #[test]
    fn d3_super8_packed_matches_bf16_reconstruction() {
        for k in [32, 256, 288, 544] {
            let n = 19;
            let input: Vec<_> = (0..n * k)
                .map(|index| {
                    let x = if index < k {
                        0.0
                    } else {
                        ((index * 17 % 97) as f32 - 40.0) / 12.0
                    };
                    half::bf16::from_f32(x).to_bits()
                })
                .collect();
            let importance: Vec<_> = (0..k).map(|i| (i % 7 + 1) as f32 / 4.0).collect();
            for mode in [0, 3] {
                let bytes = pack_super8(&input, k, mode, Some(&importance));
                let expected = simulate(
                    Q4SimLayout::SuperBlock8,
                    &input,
                    k,
                    mode,
                    Some(&importance),
                    1,
                );
                let pitch = k / 256 * 2368 + k % 256 / 32 * 320;
                assert_eq!(bytes.len(), 2 * pitch);
                let fp16 = |at| {
                    half::f16::from_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]])).to_f32()
                };
                for row in 0..n {
                    let block_row = row / 16 * pitch;
                    let lane = row % 16;
                    for column in 0..k {
                        let group = column / 32;
                        let (base, d, m) = if group / 8 < k / 256 {
                            let super_base = block_row + group / 8 * 2368;
                            let base = super_base + group % 8 * 288;
                            let scale = fp16(super_base + 2304 + lane * 2);
                            let minimum = fp16(super_base + 2336 + lane * 2);
                            (
                                base,
                                scale * f32::from(bytes[base + 256 + lane]),
                                -(minimum * f32::from(bytes[base + 272 + lane])),
                            )
                        } else {
                            let base = block_row + k / 256 * 2368 + group % 8 * 320;
                            (
                                base,
                                fp16(base + 256 + lane * 2),
                                fp16(base + 288 + lane * 2),
                            )
                        };
                        let i = column % 32;
                        let byte = bytes[base + (i / 8) * 64 + lane * 4 + i % 4];
                        let u = (byte >> (4 * (i / 4 % 2)) & 15)
                            ^ if cfg!(target_arch = "aarch64") { 8 } else { 0 };
                        assert_eq!(
                            half::bf16::from_f32(d * f32::from(u) + m).to_bits(),
                            expected[row * k + column]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn d2_packed_affine_matches_bf16_reconstruction() {
        let (n, k) = (19, 64);
        let input: Vec<_> = (0..n * k)
            .map(|index| {
                let value = if index < GROUP {
                    -0.75
                } else {
                    ((index * 17 % 97) as f32 - 40.0) / 12.0
                };
                half::bf16::from_f32(value).to_bits()
            })
            .collect();
        let importance: Vec<_> = (0..k).map(|i| (i % 7 + 1) as f32 / 4.0).collect();
        for mode in [0, 3] {
            let bytes = pack_affine(&input, k, mode, Some(&importance));
            let expected = simulate(Q4SimLayout::Affine, &input, k, mode, Some(&importance), 1);
            assert_eq!(bytes.len(), 4 * D2_GROUP_BYTES);
            for row in 0..n {
                for column in 0..k {
                    let lane = row % 16;
                    let group = column / 32;
                    let base = (row / 16 * 2 + group) * D2_GROUP_BYTES;
                    let i = column % 32;
                    let encoded = bytes[base + (i / 8) * 64 + lane * 4 + i % 4];
                    let code = ((encoded >> (4 * ((i / 4) % 2))) & 15)
                        ^ if cfg!(target_arch = "aarch64") { 8 } else { 0 };
                    let fp16 = |at| {
                        half::f16::from_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
                            .to_f32()
                    };
                    let d = fp16(base + 256 + lane * 2);
                    let m = fp16(base + 288 + lane * 2);
                    let value = half::bf16::from_f32(d * f32::from(code) + m).to_bits();
                    assert_eq!(value, expected[row * k + column]);
                }
            }
        }
    }

    #[test]
    fn affine_grid_matches_reconstruction() {
        let input: Vec<u16> = (0..GROUP)
            .map(|i| half::bf16::from_f32((i % 16) as f32 * 0.25 - 1.0).to_bits())
            .collect();
        assert_eq!(
            simulate(Q4SimLayout::Affine, &input, GROUP, 0, None, 1),
            input
        );
        assert_eq!(
            simulate(Q4SimLayout::Affine, &input, GROUP, 1, None, 1),
            input
        );
    }
    #[test]
    fn affine_degenerate_refit_uses_weighted_mean() {
        let values = std::array::from_fn(|i| if i % 2 == 0 { -1.0 } else { -0.75 });
        let previous = Affine {
            scale: 1.0,
            minimum: -1.0,
        };
        let fitted = refit_affine(&values, &[1.0; GROUP], previous);
        assert_eq!(fitted.minimum, -0.875);
        assert_eq!(fitted.scale, 0.0);
    }

    #[test]
    fn layouts_are_deterministic_with_multiple_workers() {
        let width = SUPER + GROUP;
        let input: Vec<u16> = (0..5 * width)
            .map(|i| half::bf16::from_f32(((i * 13 % 97) as f32 - 40.0) / 113.0).to_bits())
            .collect();
        let importance: Vec<f32> = (0..width).map(|i| 1.0 + (i % 7) as f32 / 10.0).collect();
        for layout in [
            Q4SimLayout::Affine,
            Q4SimLayout::SuperBlock6,
            Q4SimLayout::SuperBlock8,
            Q4SimLayout::NonUniform,
            Q4SimLayout::NonUniformSuperBlock,
        ] {
            let one = simulate(layout, &input, width, 1, Some(&importance), 1);
            let several = simulate(layout, &input, width, 1, Some(&importance), 3);
            assert_eq!(one, several, "{layout:?}");
            assert_ne!(one, input, "{layout:?}");
        }
    }
}

#[cfg(test)]
mod d4_tests {
    use super::*;

    #[test]
    fn d4_table_pack_reconstructs_simulation() {
        let rows = 19;
        let k = 96;
        let inputs: Vec<_> = (0..rows * k)
            .map(|i| {
                let x = if i < k {
                    0.0
                } else {
                    ((i * 41 % 173) as f32 - 86.0) / 37.0
                };
                (x.to_bits() >> 16) as u16
            })
            .collect();
        let importance: Vec<_> = (0..k).map(|i| 1.0 + (i % 7) as f32).collect();
        for mode in [0, 3] {
            let packed = pack_table(&inputs, k, mode, Some(&importance));
            assert_eq!(packed.len(), 2 * 3 * D4_GROUP_BYTES);
            for (row, values) in inputs.chunks_exact(k).enumerate() {
                let lane = row % 16;
                for (group, bits) in values.chunks_exact(GROUP).enumerate() {
                    let col = group * GROUP;
                    let (x, weights) =
                        affine_input(bits, mode, Some(&importance[col..col + GROUP]));
                    let mut expected = [0; GROUP];
                    reconstruct_table(&mut expected, x, fit_table(&x, &weights, mode));
                    let start = (row / 16 * 3 + group) * D4_GROUP_BYTES;
                    let at = start + D2_CODES_BYTES + lane * 2;
                    let scale = half::f16::from_le_bytes([packed[at], packed[at + 1]]).to_f32();
                    for (i, expected) in expected.into_iter().enumerate() {
                        let byte = packed[start + (i / 8) * 64 + lane * 4 + i % 4];
                        let code = if i % 8 >= 4 { byte >> 4 } else { byte & 15 };
                        let value = if scale == 0.0 {
                            0.0
                        } else {
                            scale * LEVELS[code as usize]
                        };
                        assert_eq!(
                            half::bf16::from_f32(value).to_bits(),
                            expected,
                            "row {row}, column {}",
                            col + i
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn table_gemm_oracle(
    mr: usize,
    n: usize,
    emit: impl Fn(&crate::jit::emit::MicroKernelSpec) -> crate::core::error::Result<Vec<u8>>,
) {
    use crate::jit::emit::{AFormat, KernelOptions, MicroKernelSpec, NeonOptions};
    use crate::jit::int8::{A_META, a_row_bytes};

    let k = 96;
    let pitch = k / GROUP * D4_GROUP_BYTES;
    let padded_n = n.div_ceil(16) * 16;
    let weights: Vec<_> = (0..n * k)
        .map(|i| half::bf16::from_f32(((i * 43 % 173) as f32 - 86.0) / 37.0).to_bits())
        .collect();
    let mut packed = pack_table(&weights, k, 3, None);
    packed[256..258].copy_from_slice(&0u16.to_le_bytes());
    let mut qa = vec![0u8; mr * a_row_bytes(k)];
    for (i, row) in qa.chunks_exact_mut(a_row_bytes(k)).enumerate() {
        for g in 0..k / GROUP {
            let at = k + g * A_META;
            let scale = 0.0078125f32 * (g + 1) as f32;
            row[at..at + 4].copy_from_slice(&scale.to_le_bytes());
            let mut sum = 0i32;
            for j in 0..GROUP {
                let code = ((i * 37 + g * 71 + j * 41) % 255) as i32 - 127;
                row[g * GROUP + j] = code as i8 as u8;
                sum += code;
            }
            if A_META == 8 {
                row[at + 4..at + 8].copy_from_slice(&sum.to_le_bytes());
            }
        }
    }

    let sentinel = f32::INFINITY;
    let bf16_sentinel = 0xffff;
    let mut output = vec![sentinel; mr * padded_n];
    let mut output_bf16 = vec![bf16_sentinel; mr * padded_n];
    for (out_bf16, element_bytes, destination) in [
        (false, size_of::<f32>(), output.as_mut_ptr().cast::<u8>()),
        (true, size_of::<u16>(), output_bf16.as_mut_ptr().cast::<u8>()),
    ] {
        for block in 0..n.div_ceil(16) {
            let spec = MicroKernelSpec {
                mr,
                nr: 16,
                k_pairs: k / 2,
                k_odd: false,
                lda_bytes: a_row_bytes(k),
                a_fmt: AFormat::Bf16,
                ldc_bytes: padded_n * element_bytes,
                n_tail: (n - block * 16).min(16),
                out_bf16,
                opts: KernelOptions {
                    neon: NeonOptions {
                        w_int8: true,
                        w_q4: true,
                        q4_table: true,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                k_dynamic: false,
            };
            let bytes = emit(&spec).unwrap();
            let executable =
                crate::jit::arch::map_exec(bytes.len(), |out| out.copy_from_slice(&bytes)).unwrap();
            #[cfg(target_arch = "x86_64")]
            let run: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(executable.as_ptr()) };
            #[cfg(not(target_arch = "x86_64"))]
            let run: unsafe extern "C" fn(*const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(executable.as_ptr()) };
            unsafe {
                run(
                    qa.as_ptr(),
                    packed.as_ptr().add(block * pitch),
                    destination.add(block * 16 * element_bytes),
                );
            }
        }
    }
    for (i, row) in qa.chunks_exact(a_row_bytes(k)).enumerate() {
        for j in 0..n {
            let lane = j % 16;
            let mut expected = 0.0f64;
            for g in 0..k / GROUP {
                let base = j / 16 * pitch + g * D4_GROUP_BYTES;
                let at = base + 256 + lane * 2;
                let sw = f64::from(half::f16::from_le_bytes([packed[at], packed[at + 1]]).to_f32());
                let at = k + A_META * g;
                let sa = f64::from(f32::from_le_bytes(row[at..at + 4].try_into().unwrap()));
                let mut dot = 0i32;
                for t in 0..GROUP {
                    let byte = packed[base + (t / 8) * 64 + lane * 4 + t % 4];
                    let code = (byte >> (4 * (t / 4 % 2))) & 15;
                    dot += i32::from(TABLE_LEVELS[code as usize])
                        * i32::from(row[g * GROUP + t] as i8);
                }
                expected += sw * sa * f64::from(dot);
            }
            let actual = f64::from(output[i * padded_n + j]);
            assert!(
                (actual - expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                "tile {mr}, row {i}, column {j}: {actual} vs {expected}"
            );
            assert_eq!(
                output_bf16[i * padded_n + j],
                half::bf16::from_f32(output[i * padded_n + j]).to_bits(),
                "tile {mr}, row {i}, column {j}: BF16 store differs"
            );
        }
        let tail = i * padded_n + n..(i + 1) * padded_n;
        assert!(output[tail.clone()].iter().all(|&x| x == sentinel));
        assert!(output_bf16[tail].iter().all(|&x| x == bf16_sentinel));
    }
}
