//! int8 weights and activations (AArch64, FEAT_DotProd): the layouts and the shape rule shared by
//! the packer (`model/weight.rs`), the plan, the lowering and the kernels
//! (`arch/aarch64/gemm_int8.rs`, the quantizer of `arch/aarch64/execution/int8.rs`).
//!
//! * **Weights.** The R16 blocks of sixteen rows, each cut in groups of [`GROUP`] = 32 values of
//!   `k`. A group of a block is [`GROUP_BYTES`] = 576 bytes: eight steps of `k` by four, each step
//!   four quads of sixteen bytes (quad `c` = rows `4c..4c+3`, the four `k` of the step for each
//!   row, so that one `sdot` by element gives four rows), then the sixteen f32 scales of the rows
//!   (`absmax / 127` of the 32 values of the row). A block is `K/32` groups.
//! * **Q4 weights** (`--q4`, `NeonOptions::w_q4`): the same blocks and groups with 4-bit codes. A
//!   group of a block is [`Q4_GROUP_BYTES`] = 320 bytes: four steps of eight `k`, each step four
//!   quads of sixteen bytes (quad `c` = rows `4c..4c+3`, four bytes per row; byte `j` holds the
//!   code of `k = 8t+j` in its low nibble and that of `k = 8t+4+j` in its high nibble, two's
//!   complement), then the sixteen f32 scales of the rows. The kernel (`gemm_q4.rs`) gets `16·code`
//!   as a signed byte by `shl 4` (low) or `and 0xf0` (high), so the stored scale is `scale / 16`.
//!   By default the grid of `Q4_0` (`q4_grid8`): `scale = signed_max / -8`, codes `round(w /
//!   scale)` in `[-8, 7]`; under `--q4-grid7`, `scale = absmax / 7`, codes in `[-7, 7]`.
//! * **Activations.** Per row, `K` int8 then `K/32` f32 scales (`absmax / 127` of each group of
//!   32): a row is [`a_row_bytes`] bytes, the layout the quantizing node writes and the kernels
//!   read.
//! * **Product.** `C[i][j] = Σ_g  scale_a[i][g] · scale_w[j][g] · Σ_{k in g} qa[i][k] · qw[j][k]`,
//!   the inner sum in int32 by `sdot`, the rest in f32.

/// Values of `k` per scale.
pub const GROUP: usize = 32;
/// x86-64 (`vpdpbusd`: unsigned weights × signed activations): the weight codes are offset to
/// unsigned (int8: `q + 128`, Q4: `q + 8`, scale not divided by 16), and a group of an activation
/// row carries, after its f32 scale, the int32 sum of its codes, from which the kernel removes the
/// offset (`offset · sum`). int8 except where [`int8_offset`] says otherwise.
pub const X86: bool = cfg!(target_arch = "x86_64");

/// Are the int8 weight codes stored offset (`q + 128`) rather than signed (`q`)? On x86-64, offset
/// for every kernel that reads them so (`vpdpbusd`, `ymm` or `zmm`; `--int8-sse42`; the saturating
/// control `HERBERT_INT8_AVX2_SAT=1`), signed for the AVX2 step without VNNI, which then skips a
/// `vpxor` per load (`arch/x86/gemm_int8.rs::int8_signed_codes`, the same question the emitter
/// asks). Signed elsewhere (`sdot`). Weights are packed at every start, never cached on disk: the
/// layout is the one of the running process.
pub fn int8_offset() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::jit::knobs::knobs().neon.w_sse42
            || !crate::jit::arch::x86::gemm_int8::int8_signed_codes()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
/// Bytes of metadata per group of a row of quantized activations: the f32 scale, and on x86-64 the
/// int32 sum.
pub const A_META: usize = if X86 { 8 } else { 4 };
/// Bytes of one group of one R16 block: 512 of int8 and sixteen f32 scales.
pub const GROUP_BYTES: usize = 16 * GROUP + 16 * 4;
pub(crate) const fn grouped_q4_block_bytes(k: usize, group: usize, compact: bool) -> usize {
    (k / group) * (8 * group + if compact { 32 } else { 64 })
}

pub(crate) fn packed_block_bytes(k: usize, options: &crate::jit::emit::NeonOptions) -> usize {
    if options.w_q4 && options.q4_table {
        return k / GROUP * crate::jit::q4_layout::D4_GROUP_BYTES;
    }
    if options.w_q4 && options.q4_super8 {
        return crate::jit::q4_layout::super8_block_bytes(k);
    }
    if options.w_q4 && options.q4_affine {
        return crate::jit::q4_layout::affine_block_bytes(k);
    }
    if options.w_q4 && options.q4_s16 != 0 {
        return block_bytes_s16(k, true, options.q4_s16);
    }
    let compact = options.packed_scale_bf16();
    if options.w_q4 {
        grouped_q4_block_bytes(k, options.q4_packed_group.into(), compact)
    } else {
        block_bytes_with_scale(k, false, compact)
    }
}

pub(crate) fn packed_group_for_shape(n: usize, k: usize) -> usize {
    let opts = &crate::jit::knobs::knobs().neon;
    let group = opts.q4_packed_shapes.iter()
        .find(|&&(rows, columns, group)| group != 0 && rows as usize == n && columns as usize == k)
        .map_or(opts.q4_packed_group, |&(_, _, group)| group);
    q4_sim_group_size(group, k)
}

/// Bytes of an INT8 group with sixteen BF16 weight scales.
pub const INT8_BF16_GROUP_BYTES: usize = 16 * GROUP + 16 * 2;
/// The same with 4-bit codes: 256 bytes and sixteen f32 scales.
pub const Q4_GROUP_BYTES: usize = 16 * GROUP / 2 + 16 * 4;
/// Bytes per packed Q4 group with sixteen BF16 scales.
pub const Q4_BF16_GROUP_BYTES: usize = 16 * GROUP / 2 + 16 * 2;

/// Bytes per packed Q4 group for the chosen scale format.
pub const fn q4_group_bytes(bf16_scale: bool) -> usize {
    if bf16_scale { Q4_BF16_GROUP_BYTES } else { Q4_GROUP_BYTES }
}

/// x86-64, `--tune q4.scale16=1|2` (`Knobs::q4_scale16`, 1 by default): the sixteen scales of a Q4
/// group on 16 bits (a group of [`Q4_S16_GROUP_BYTES`] = 288 bytes instead of 320). Under the grid
/// of `Q4_0` (`q4_grid8`, the default) a scale is `signed_max / -8`, `signed_max` a bf16 weight:
/// the group stores that bf16 (−0 for a group of zeros, so that the kernel's product is +0 as the
/// stored scale), and the kernel widens it (`vpmovzxwd`, `vpslld 16`) and multiplies it by −1/8
/// (`vmulps`): the same correctly rounded quotient as the packer's division, sub-normal ones
/// included (no FTZ / DAZ in this engine), so the same f32 scale and the same bits, whatever the
/// weights. (Storing the high half of the f32 scale instead loses the low bits of a sub-normal
/// quotient: Qwen3.6-35B-A3B has such a group in an expert's gate-up.) Form 1: a group is its 256
/// bytes of codes then its 32 bytes of scales, one after the other; form 2: an R16 block is the
/// codes of all its groups (`groups × 256`, each group's codes on 64 bytes), then the scales of all
/// its groups (`groups × 32`). Both have the block stride `groups × 288`.
pub const Q4_S16_GROUP_BYTES: usize = 16 * GROUP / 2 + 16 * 2;

/// Q4 matrices narrowed to 16-bit scales since [`q4_s16_count_reset`] (the load's log).
static S16_NARROWED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `q4.scale16` asked and possible on this process: x86-64, Q4 weights on the grid of `Q4_0`, not
/// the SSE4.2 kernel. An engine whose Q4 scales are searched instead of taken on the grid
/// (`pack_q4_weighted`: XLM-R with an importance file, the bidirectional LFM2 under
/// `HERBERT_LFM2_Q4_SEARCH=1`) installs its knobs with `q4_scale16 = 0`.
pub fn q4_s16_enabled() -> u8 {
    let k = crate::jit::knobs::knobs();
    if X86 && k.neon.w_q4 && k.neon.q4_grid8 && !k.neon.w_sse42 && k.q4_scale16 <= 2 {
        k.q4_scale16
    } else {
        0
    }
}

/// The form of the Q4 scales of an `n × k` projection (0: f32, 1 or 2: 16 bits, module
/// [`Q4_S16_GROUP_BYTES`]): the knob for every projection that takes Q4, a function of the knobs
/// and the shape only (the packer and the plan agree whatever the order the weights are packed in).
pub fn q4_s16(n: usize, k: usize) -> u8 {
    if gemm(n, k) && q4_for(n) {
        q4_s16_enabled()
    } else {
        0
    }
}

/// Starts the count of [`q4_s16_report`] (`Engine::load`, before the weights).
pub fn q4_s16_count_reset() {
    S16_NARROWED.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// The load's log line under `q4.scale16`.
pub fn q4_s16_report() -> Option<String> {
    let form = q4_s16_enabled();
    (form != 0).then(|| {
        format!(
            "q4.scale16={form}: {} Q4 matrices with 16-bit scales",
            S16_NARROWED.load(std::sync::atomic::Ordering::Relaxed)
        )
    })
}

/// The 16-bit scale of a group of 32 bf16 weights under the grid (module [`Q4_S16_GROUP_BYTES`]):
/// its `signed_max` as bf16 bits, −0 (0x8000) for a group of zeros.
pub fn q4_s16_scale(w: &[u16]) -> u16 {
    let f = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let signed_max = w
        .iter()
        .map(|&x| f(x))
        .fold(0.0f32, |m, v| if v.abs() > m.abs() { v } else { m });
    if signed_max == 0.0 {
        0x8000
    } else {
        (signed_max.to_bits() >> 16) as u16
    }
}

/// [`pack`]'s Q4 bytes (`pack_q4`'s layout, f32 scales) of the row-major bf16 matrix `data` (`n ×
/// k`) narrowed to the form `form` (1 or 2): the codes moved, each scale replaced by
/// [`q4_s16_scale`] of its group's weights; `None` when a scale is not that one's eighth, negated
/// (a scale off the grid: `--q4-grid7`, a searched one), the caller keeping the f32 form.
pub fn q4_narrow(bytes: &[u8], data: &[u16], n: usize, k: usize, form: u8) -> Option<Vec<u8>> {
    let groups = k / GROUP;
    let blocks = n.div_ceil(16);
    let (from, to) = (groups * Q4_GROUP_BYTES, groups * Q4_S16_GROUP_BYTES);
    if bytes.len() != blocks * from || data.len() != n * k || !(1..=2).contains(&form) {
        return None;
    }
    let mut out = vec![0u8; blocks * to];
    for b in 0..blocks {
        for g in 0..groups {
            let src = b * from + g * Q4_GROUP_BYTES;
            let (codes, scales) = if form == 1 {
                (
                    b * to + g * Q4_S16_GROUP_BYTES,
                    b * to + g * Q4_S16_GROUP_BYTES + 256,
                )
            } else {
                (b * to + g * 256, b * to + groups * 256 + g * 32)
            };
            out[codes..codes + 256].copy_from_slice(&bytes[src..src + 256]);
            for lane in 0..16 {
                let row = b * 16 + lane;
                let stored = f32::from_le_bytes(
                    bytes[src + 256 + 4 * lane..src + 260 + 4 * lane]
                        .try_into()
                        .unwrap(),
                );
                // Rows past `n`: zero codes and a zero scale, as the packer leaves them.
                let half = if row < n {
                    q4_s16_scale(&data[row * k + g * GROUP..row * k + (g + 1) * GROUP])
                } else {
                    0x8000
                };
                // What the kernel computes from it, against what the packer stored.
                if (f32::from_bits(u32::from(half) << 16) * -0.125).to_bits() != stored.to_bits() {
                    return None;
                }
                out[scales + 2 * lane..scales + 2 * lane + 2].copy_from_slice(&half.to_le_bytes());
            }
        }
    }
    Some(out)
}

/// [`pack`]'s bytes of the row-major bf16 matrix `data` (`n × k`) in the form the kernels of its
/// shape read: narrowed by [`q4_narrow`] to the form `form` when not 0 ([`q4_s16`] of the shape, or
/// of the shape it will be stacked into). On the grid every scale narrows (`signed_max · (−1/8)` is
/// the packer's quotient); a scale off it cannot reach here (the knob is off for the searched
/// scales), and would keep the matrix f32 and its kernel then refuse its length.
pub fn pack_form(data: &[u16], n: usize, k: usize, form: u8) -> Vec<u8> {
    let bytes = pack(data, n, k);
    if form == 0 || !q4_for(n) {
        return bytes;
    }
    match q4_narrow(&bytes, data, n, k, form) {
        Some(out) => {
            S16_NARROWED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            out
        }
        None => bytes,
    }
}

/// Are the weights of a projection of `n` rows 4-bit (`--q4`; the head stays int8 with
/// `--q4-head-int8`)?
pub fn q4_for(n: usize) -> bool {
    let k = crate::jit::knobs::knobs();
    let neon = k.neon;
    // `Knobs::int8_n`: the projections of that width stay int8 under `--q4` (Qwen4's QSA indexer,
    // `qsa.quant=8`).
    neon.w_q4 && !(neon.q4_head_int8 && n > 100_000) && !(k.int8_n != 0 && n == k.int8_n)
}

/// `--w4-sim`: the rule of [`q4_for`] without `--q4` (head and `int8_n` exceptions included).
pub fn q4_for_sim(n: usize) -> bool {
    let k = crate::jit::knobs::knobs();
    let neon = k.neon;
    !(neon.q4_head_int8 && n > 100_000) && !(k.int8_n != 0 && n == k.int8_n)
}

/// Bytes of one group of one R16 block.
pub const fn group_bytes(q4: bool) -> usize {
    if q4 {
        Q4_GROUP_BYTES
    } else {
        GROUP_BYTES
    }
}

/// Does a projection of `n` rows and `k` columns take the int8 path? Only when `--int8` asks, `k`
/// is a multiple of [`GROUP`] and `n` is not one of the tiny gate matrices (`in_proj_a`,
/// `in_proj_b`: a few tens of rows).
pub fn gemm(n: usize, k: usize) -> bool {
    let neon = crate::jit::knobs::knobs().neon;
    isa_ok(neon.w_sse42) && neon.w_int8 && k.is_multiple_of(GROUP) && n >= 64
}

/// x86-64: can this machine run `gemm_int8.rs` (AVX-512 VNNI, AVX-VNNI or AVX2 + FMA)? `false`
/// elsewhere.
pub fn x86_kernel_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::jit::arch::x86::gemm_int8::available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Does this machine have an int8 / Q4 kernel (the default kernel, not `--q4-sse42`)?
pub fn available() -> bool {
    isa_ok(false)
}

/// AArch64 (`sdot`, FEAT_DotProd), or x86-64 with AVX-512 VNNI, AVX-VNNI or AVX2 + FMA
/// (`gemm_int8.rs`) — or, when `sse42` is forced, x86-64 with SSE4.2.
fn isa_ok(sse42: bool) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = sse42;
        crate::core::isa::feature("dotprod")
    }
    #[cfg(target_arch = "x86_64")]
    {
        if sse42 {
            crate::core::isa::feature("sse4.2")
        } else {
            x86_kernel_available()
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = sse42;
        false
    }
}

/// Bytes of one row of quantized activations of `k` values.
pub const fn a_row_bytes(k: usize) -> usize {
    k + k / GROUP * A_META
}

/// Bytes of `rows` rows of quantized activations.
pub const fn a_bytes(rows: usize, k: usize) -> usize {
    rows * a_row_bytes(k)
}

/// Bytes of one R16 block of `k` values per row.
pub const fn block_bytes(k: usize, q4: bool) -> usize {
    k / GROUP * group_bytes(q4)
}

/// Bytes of one R16 block of `k` values per row, with the form `s16` of the Q4 scales ([`q4_s16`];
/// ignored for int8).
pub const fn block_bytes_s16(k: usize, q4: bool, s16: u8) -> usize {
    if q4 && s16 != 0 {
        k / GROUP * Q4_S16_GROUP_BYTES
    } else {
        block_bytes(k, q4)
    }
}

/// Packed byte stride for a block of sixteen weights with an explicit scale format.
pub const fn block_bytes_with_scale(k: usize, q4: bool, bf16_scale: bool) -> usize {
    let group = if q4 { q4_group_bytes(bf16_scale) } else if bf16_scale { INT8_BF16_GROUP_BYTES } else { GROUP_BYTES };
    (k / GROUP) * group
}

/// Runtime stride of a packed block of sixteen weights.
pub fn active_block_bytes(k: usize, q4: bool) -> usize {
    let options = &crate::jit::knobs::knobs().neon;
    block_bytes_with_scale(k, q4, if q4 { options.q4_packed_bf16_scale } else { options.int8_packed_bf16_scale })
}

/// Elements (u16) the packed weights of an `n × k` projection hold, in the int8 form or the
/// bf16/f16 one.
pub fn weight_len(n: usize, k: usize) -> usize {
    let blocks = n.div_ceil(16);
    if gemm(n, k) {
        crate::model::weight::PackedWeightFormat::quantized_for(n, k).words(n, k)
    } else {
        blocks * k.div_ceil(2) * 32
    }
}

/// Quantize a row-major bf16 matrix `[n, k]` (`k` a multiple of 32) into the weight layout above,
/// as bytes.
pub fn pack(data: &[u16], n: usize, k: usize) -> Vec<u8> {
    if q4_for(n) {
        return pack_q4(data, n, k);
    }
    pack_int8(data, n, k)
}

/// The 4-bit form of [`pack`].
pub fn pack_q4(data: &[u16], n: usize, k: usize) -> Vec<u8> {
    let options = &crate::jit::knobs::knobs().neon;
    let workers = if n > 100_000 { options.q4_pack_threads } else { 1 };
    pack_q4_with_options(data, n, k, options.q4_grid8, options.q4_search, workers, options.q4_packed_bf16_scale)
}

fn pack_q4_with_options(
    data: &[u16],
    n: usize,
    k: usize,
    grid8: bool,
    search: u8,
    workers: usize,
    bf16_scale: bool,
) -> Vec<u8> {
    pack_q4_grouped(data, n, k, GROUP, grid8, search, workers, bf16_scale)
}

pub(crate) fn pack_q4_grouped(
    data: &[u16],
    n: usize,
    k: usize,
    group: usize,
    grid8: bool,
    search: u8,
    workers: usize,
    bf16_scale: bool,
) -> Vec<u8> {
    pack_q4_grouped_with_importance(data, n, k, group, grid8, search, workers, bf16_scale, None)
}

pub(crate) fn pack_q4_grouped_with_importance(
    data: &[u16],
    n: usize,
    k: usize,
    group: usize,
    grid8: bool,
    search: u8,
    workers: usize,
    bf16_scale: bool,
    importance: Option<&[f32]>,
) -> Vec<u8> {
    debug_assert!(importance.is_none_or(|weights| weights.len() == k && matches!(search, 1..=3)));
    let blocks = n.div_ceil(16);
    let block_bytes = grouped_q4_block_bytes(k, group, bf16_scale);
    let mut out = vec![0u8; blocks * block_bytes];
    if out.is_empty() {
        return out;
    }
    let blocks_per_worker = blocks.div_ceil(workers.clamp(1, blocks));
    if blocks_per_worker == blocks {
        pack_q4_into(&data[..n * k], k, group, grid8, search, bf16_scale, importance, &mut out);
    } else {
        // Each worker owns complete R16 blocks in both the input and packed output.
        std::thread::scope(|scope| {
            let inputs = data[..n * k].chunks(blocks_per_worker * 16 * k);
            let outputs = out.chunks_mut(blocks_per_worker * block_bytes);
            for (input, output) in inputs.zip(outputs) {
                scope.spawn(move || pack_q4_into(input, k, group, grid8, search, bf16_scale, importance, output));
            }
        });
    }
    out
}

fn pack_q4_into(data: &[u16], k: usize, group: usize, grid8: bool, search: u8, bf16_scale: bool, importance: Option<&[f32]>, out: &mut [u8]) {
    let n = data.len() / k;
    let blocks = n.div_ceil(16);
    let groups = k / group;
    let group_bytes = grouped_q4_block_bytes(group, group, bf16_scale);
    let block = groups * group_bytes;
    let f = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    for b in 0..blocks {
        for g in 0..groups {
            let base = b * block + g * group_bytes;
            let group_importance = importance.map(|weights| &weights[g * group..(g + 1) * group]);
            for lane in 0..16 {
                let row = b * 16 + lane;
                if row >= n {
                    continue;
                }
                let w = &data[row * k + g * group..row * k + (g + 1) * group];
                // `absmax / 7` (codes in ±7), or the `Q4_0` rule: `signed_max / -8`, the value of
                // largest magnitude on −8.
                let signed_max =
                    w.iter()
                        .map(|&x| f(x))
                        .fold(0.0f32, |m, v| if v.abs() > m.abs() { v } else { m });
                let (mut scale, inv) = match (signed_max != 0.0, grid8) {
                    (false, _) => (0.0, 0.0),
                    (true, false) => (signed_max.abs() / 7.0, 7.0 / signed_max.abs()),
                    (true, true) => (signed_max / -8.0, -8.0 / signed_max),
                };
                // Plan M1: the scale and the codes by search, same storage.
                let searched = (search != 0).then(|| {
                    match group {
                        16 => simulate_q4_search::<16>(w, search, inv, f, group_importance, 0),
                        64 => simulate_q4_search::<64>(w, search, inv, f, group_importance, 0),
                        _ => simulate_q4_search::<GROUP>(w, search, inv, f, group_importance, 0),
                    }
                });
                if let Some((d, _)) = &searched {
                    scale = *d;
                }
                for (i, &x) in w.iter().enumerate() {
                    let signed = match &searched {
                        Some((_, q)) => q[i] as i8,
                        None => (f(x) * inv).round_ties_even().clamp(-8.0, 7.0) as i8,
                    };
                    // Two's complement for `sdot` (AArch64), offset binary `q + 8` for `vpdpbusd`
                    // (x86-64).
                    let code = if X86 {
                        (signed + 8) as u8
                    } else {
                        signed as u8 & 0xf
                    };
                    // step t = i / 8, byte j = i % 4, high nibble when (i % 8) >= 4.
                    let at = base + (i / 8) * 64 + (lane / 4) * 16 + (lane % 4) * 4 + i % 4;
                    out[at] |= if i % 8 >= 4 { code << 4 } else { code };
                }
                let scale = if X86 { scale } else { scale / 16.0 };
                if bf16_scale {
                    let at = base + 8 * group + lane * 2;
                    out[at..at + 2].copy_from_slice(&half::bf16::from_f32(scale).to_bits().to_le_bytes());
                } else {
                    let at = base + 8 * group + lane * 4;
                    out[at..at + 4].copy_from_slice(&scale.to_le_bytes());
                }
            }
        }
    }
}

fn sim_scale(scale: f32, format: u8) -> f32 {
    match format {
        1 => half::f16::from_f32(scale).to_f32(),
        2 => half::bf16::from_f32(scale).to_f32(),
        _ => scale,
    }
}

/// INT8 per row and group, dequantized to bf16 for a mixed W4/W8 simulation.
pub(crate) fn fake_int8_bf16(data: &[u16], scale_fmt: u8) -> Vec<u16> {
    fake_symmetric_bf16(data, scale_fmt, 8)
}

/// Simulate symmetric groups with 5, 6 or 8-bit codes for precision references.
pub(crate) fn fake_symmetric_bf16(data: &[u16], scale_fmt: u8, bits: u8) -> Vec<u16> {
    let limit = f32::from((1u8 << (bits - 1)) - 1);
    let f = |bits| half::bf16::from_bits(bits).to_f32();
    data.chunks_exact(GROUP).flat_map(|group| {
        let max = group.iter().map(|&bits| f(bits).abs()).fold(0.0, f32::max);
        let inv = if max > 0.0 { limit / max } else { 0.0 };
        let scale = sim_scale(max / limit, scale_fmt);
        group.iter().map(move |&bits| {
            let code = (f(bits) * inv).round_ties_even().clamp(-limit, limit);
            half::bf16::from_f32(code * scale).to_bits()
        })
    }).collect()
}

/// Measurement only (`NeonOptions::w4_sim`): the weights `pack_q4` would store, **dequantized back
/// to bf16** (`code × scale`, rounded to nearest even in bf16). Supports groups of 16, 32,
/// or 64 along k, with the same grid rule (`q4_grid8`), same clamp to [−8, 7]. The bf16 rounding of `code × scale` is an extra
/// error of at most 2⁻⁸ relative (about 3 % of a step at code 7), not in the real Q4 (f32
/// scale). On grid 8 the scale `signed_max / −8` is exact in bf16; only the codes ±3, ±5, ±6 and
/// 7 round. Its sign on the KLD is unknown (it moves the weights both nearer and farther).
/// Faithful to `pack_q4` for finite values only: a NaN stays NaN here, code 0 in `pack_q4`.
pub fn fake_q4_bf16(data: &[u16], n: usize, k: usize) -> Vec<u16> {
    fake_q4_bf16_with_options(data, n, k, &crate::jit::knobs::knobs().neon)
}

/// Requested group size for this projection shape, with the global option as its default.
pub(crate) fn q4_sim_group_for_shape(options: &crate::jit::emit::NeonOptions, n: usize, k: usize) -> u8 {
    options.q4_sim_shapes.iter()
        .find(|&&(rows, cols, group)| group != 0 && rows as usize == n && cols as usize == k)
        .map_or(options.q4_sim_group, |&(_, _, group)| group)
}

/// Effective group size for a matrix already eligible for Q4 simulation.
pub(crate) fn q4_sim_group_size(requested: u8, k: usize) -> usize {
    match requested {
        16 | 64 if k.is_multiple_of(usize::from(requested)) => usize::from(requested),
        _ => GROUP,
    }
}

fn fake_q4_bf16_with_options(
    data: &[u16],
    n: usize,
    k: usize,
    options: &crate::jit::emit::NeonOptions,
) -> Vec<u16> {
    fake_q4_bf16_with_importance(data, n, k, options, None)
}

pub(crate) fn fake_q4_bf16_with_importance(
    data: &[u16],
    n: usize,
    k: usize,
    options: &crate::jit::emit::NeonOptions,
    importance: Option<&[f32]>,
) -> Vec<u16> {
    fake_q4_bf16_with_rows(data, n, k, options, importance, None)
}

/// Simulate selected higher-precision rows without changing their order.
pub(crate) fn fake_q4_bf16_with_rows(
    data: &[u16],
    n: usize,
    k: usize,
    options: &crate::jit::emit::NeonOptions,
    importance: Option<&[f32]>,
    more_bits: Option<(u8, &[usize])>,
) -> Vec<u16> {
    if let Some(importance) = importance {
        assert_eq!(importance.len(), k);
        assert!(matches!(options.q4_search, 1..=3));
    }
    let f = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let to_bf16 = |v: f32| -> u16 {
        let b = v.to_bits();
        if v.is_nan() {
            return (b >> 16) as u16 | 0x40;
        }
        (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    let grid8 = options.q4_grid8;
    let scale_fmt = options.q4_scale_fmt;
    let search = options.q4_search;
    let robust = options.q4_robust_loss;
    let gs = q4_sim_group_size(q4_sim_group_for_shape(options, n, k), k);
    let mut out = data.to_vec();
    let (bits, rows) = more_bits.unwrap_or((8, &[]));
    let mut selected = rows.iter().copied().peekable();
    for row in 0..n {
        if selected.next_if_eq(&row).is_some() {
            let at = row * k;
            let higher = fake_symmetric_bf16(&data[at..at + k], scale_fmt, bits);
            out[at..at + k].copy_from_slice(&higher);
            continue;
        }
        for g in 0..k / gs {
            let w = &data[row * k + g * gs..row * k + (g + 1) * gs];
            let signed_max =
                w.iter()
                    .map(|&x| f(x))
                    .fold(0.0f32, |m, v| if v.abs() > m.abs() { v } else { m });
            let (mut scale, inv) = match (signed_max != 0.0, grid8) {
                (false, _) => (0.0, 0.0),
                (true, false) => (signed_max.abs() / 7.0, 7.0 / signed_max.abs()),
                (true, true) => (signed_max / -8.0, -8.0 / signed_max),
            };
            // Plan M1: as `pack_q4`, the scale and the codes by search.
            let importance = importance.map(|weights| &weights[g * gs..(g + 1) * gs]);
            let searched = (search != 0).then(|| match gs {
                16 => simulate_q4_search::<16>(w, search, inv, f, importance, robust),
                64 => simulate_q4_search::<64>(w, search, inv, f, importance, robust),
                _ => simulate_q4_search::<GROUP>(w, search, inv, f, importance, robust),
            });
            if let Some((d, _)) = &searched {
                scale = *d;
            }
            let scale = sim_scale(scale, scale_fmt);
            for (i, &x) in w.iter().enumerate() {
                let q = match &searched {
                    Some((_, q)) => q[i],
                    None => (f(x) * inv).round_ties_even().clamp(-8.0, 7.0),
                };
                out[row * k + g * gs + i] = to_bf16(q * scale);
            }
        }
    }
    out
}

fn simulate_q4_search<const N: usize>(
    weights: &[u16],
    search: u8,
    inv: f32,
    to_f32: impl Fn(u16) -> f32,
    importance: Option<&[f32]>,
    robust: u8,
) -> (f32, [f32; 64]) {
    let weights: [f32; N] = std::array::from_fn(|i| to_f32(weights[i]));
    let (scale, codes, _) = if robust != 0 {
        let local = q4_search_weights(&weights, search);
        match robust {
            1 => q4_weighted_scale_by(&weights, &local, |e| e.abs().sqrt()),
            2 => q4_weighted_scale_by(&weights, &local, |e| {
                let root = e.abs().sqrt();
                root * root.sqrt()
            }),
            _ => unreachable!("invalid W4 robust loss"),
        }
    } else if let Some(importance) = importance {
        let local = q4_search_weights(&weights, search);
        let combined = std::array::from_fn(|i| local[i] * importance[i]);
        q4_weighted_scale(&weights, &combined)
    } else {
        q4_search_group(&weights, search, inv)
    };
    let mut output = [0.0; 64];
    output[..N].copy_from_slice(&codes);
    (scale, output)
}

/// The int8 form of [`pack`], codes offset or not as [`int8_offset`] says.
pub fn pack_int8(data: &[u16], n: usize, k: usize) -> Vec<u8> {
    pack_int8_with_scale(data, n, k, int8_offset(), crate::jit::knobs::knobs().neon.int8_packed_bf16_scale)
}

/// [`pack_int8`] with the codes offset (`q + 128`) or signed (`q`), whatever this machine runs.
pub fn pack_int8_as(data: &[u16], n: usize, k: usize, offset: bool) -> Vec<u8> {
    pack_int8_with_scale(data, n, k, offset, false)
}

pub(crate) fn pack_int8_with_scale(data: &[u16], n: usize, k: usize, offset: bool, compact: bool) -> Vec<u8> {
    let group_bytes = if compact { INT8_BF16_GROUP_BYTES } else { GROUP_BYTES };
    let blocks = n.div_ceil(16);
    let groups = k / GROUP;
    let mut out = vec![0u8; blocks * groups * group_bytes];
    let f = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    for block in 0..blocks {
        for g in 0..groups {
            let base = block * groups * group_bytes + g * group_bytes;
            for lane in 0..16 {
                let row = block * 16 + lane;
                if row >= n {
                    continue;
                }
                let w = &data[row * k + g * GROUP..row * k + (g + 1) * GROUP];
                let max = w.iter().map(|&b| f(b).abs()).fold(0.0f32, f32::max);
                let (scale, inv) = if max > 0.0 {
                    (max / 127.0, 127.0 / max)
                } else {
                    (0.0, 0.0)
                };
                for (i, &b) in w.iter().enumerate() {
                    let q = (f(b) * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                    // step = i / 4, quad = lane / 4, row in quad = lane % 4, byte in step = i % 4.
                    out[base + (i / 4) * 64 + (lane / 4) * 16 + (lane % 4) * 4 + i % 4] =
                        if offset { (q as u8) ^ 0x80 } else { q as u8 };
                }
                if compact {
                    let at = base + 512 + lane * 2;
                    out[at..at + 2].copy_from_slice(&half::bf16::from_f32(scale).to_bits().to_le_bytes());
                } else {
                    let at = base + 512 + lane * 4;
                    out[at..at + 4].copy_from_slice(&scale.to_le_bytes());
                }
            }
        }
    }
    out
}

/// The scale and the codes of one group for the plan-M1 modes. Modes 1 to 3: the 38-try weighted
/// search ([`q4_weighted_scale`]). Mode 4 (`refit`): the codes of the grid (`inv` is its factor),
/// then the scale of least squares `Σ w·q / Σ q²`, the codes kept. Mode 5 (`refit2`): as 4, then
/// the codes again as `round(w / d)` clamped to [−8, 7] and the scale of least squares once more.
/// No candidates to try: the cost of a few passes over the 32 weights.
fn q4_search_group<const N: usize>(w: &[f32; N], mode: u8, inv: f32) -> (f32, [f32; N], usize) {
    if mode < 4 {
        return q4_weighted_scale(w, &q4_search_weights(w, mode));
    }
    let mut q: [f32; N] = std::array::from_fn(|j| (w[j] * inv).round_ties_even().clamp(-8.0, 7.0));
    let lsq = |q: &[f32; N]| {
        let num = sum_group::<N>(|j| w[j] * q[j]);
        let den = sum_group::<N>(|j| q[j] * q[j]);
        if den > 0.0 { num / den } else { 0.0 }
    };
    let mut d = lsq(&q);
    if mode >= 5 && d != 0.0 {
        q = std::array::from_fn(|j| (w[j] / d).round_ties_even().clamp(-8.0, 7.0));
        d = lsq(&q);
    }
    (d, q, 0)
}

/// The error weights of the data-free scale search (plan M1) for one group: `mode` 1
/// all equal, 2 `w²`, 3 `σ + |w|` with `σ = √(Σw² / N)` (the weights of `make_qkx2_quants`).
pub(crate) fn q4_search_weights<const N: usize>(w: &[f32; N], mode: u8) -> [f32; N] {
    match mode {
        2 => std::array::from_fn(|j| w[j] * w[j]),
        3 => {
            let sigma = (w.iter().map(|v| v * v).sum::<f32>() / N as f32).sqrt();
            std::array::from_fn(|j| sigma + w[j].abs())
        }
        _ => [1.0; N],
    }
}

/// Tries of [`q4_weighted_scale`]: nineteen starting scales, two refits each.
pub const Q4_WEIGHTED_TRIES: usize = 38;

/// The Σ of N terms, by eight partial sums (the lanes `j % 8`) then a pairwise reduction: a fixed
/// order, which the compiler keeps in vectors.
#[inline(always)]
fn sum_group<const N: usize>(f: impl Fn(usize) -> f32) -> f32 {
    let mut s = [0.0f32; 8];
    for j in 0..N {
        s[j % 8] += f(j);
    }
    ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
}

/// `rne(w · inv)` clamped to `[−8, 7]`. The rounding by `(x + 1.5·2²³) − 1.5·2²³` is
/// `round_ties_even` for `|x| < 2²²` (but for the sign of a zero) and lands past the clamp beyond:
/// the same codes, in vectors, where the x86-64 baseline (SSE2, no `roundps`) would call
/// `roundevenf` per value.
#[inline(always)]
fn q4_codes<const N: usize>(w: &[f32; N], inv: f32) -> [f32; N] {
    const MAGIC: f32 = 12_582_912.0;
    std::array::from_fn(|j| ((w[j] * inv + MAGIC) - MAGIC).clamp(-8.0, 7.0))
}

/// The least-squares scale of codes `q` under the weights `imp`: `Σ imp·w·q / Σ imp·q²` (0 when the
/// denominator is).
#[inline(always)]
fn q4_refit<const N: usize>(w: &[f32; N], imp: &[f32; N], q: &[f32; N]) -> f32 {
    let sq = sum_group::<N>(|j| imp[j] * q[j] * q[j]);
    if sq > 0.0 {
        sum_group::<N>(|j| imp[j] * w[j] * q[j]) / sq.max(1e-30)
    } else {
        0.0
    }
}

/// The `Q4_0` scale and codes of N weights `w` that minimize `Σ imp_k · (w_k − d·q_k)²`, by the
/// search of the quantization simulator of the 2026-11-12 measurement (`q4_search`, `wmode` `imp`,
/// refit on): for `s` in −9..=9, codes `q = rne(w · (1/m) · −(8 + 0.1 s))` clamped to `[−8, 7]`
/// (`m` the value of largest magnitude, signed, the first one on a tie), their least-squares scale
/// `d`, then `q2 = rne(w / d)` and its scale `d2`; of the 38 pairs the first of smallest weighted
/// error (strictly smaller to replace). Also returns which try won (`2·(s + 9) + refit`, refit 0 or
/// 1). Same storage as the grid: one f32 scale, codes in `[−8, 7]`.
pub fn q4_weighted_scale<const N: usize>(w: &[f32; N], imp: &[f32; N]) -> (f32, [f32; N], usize) {
    q4_scale_candidates(w, imp, |e, weight| weight * e * e)
}

#[inline]
fn q4_weighted_scale_by<const N: usize>(
    w: &[f32; N],
    imp: &[f32; N],
    loss: impl Fn(f32) -> f32,
) -> (f32, [f32; N], usize) {
    q4_scale_candidates(w, imp, |e, weight| weight * loss(e))
}

fn q4_scale_candidates<const N: usize>(
    w: &[f32; N],
    imp: &[f32; N],
    weighted_loss: impl Fn(f32, f32) -> f32,
) -> (f32, [f32; N], usize) {
    let m = w
        .iter()
        .fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
    // torch's `den / m` is `reciprocal(m) · den`.
    let rm = if m != 0.0 { 1.0 / m } else { 0.0 };
    let err = |q: &[f32; N], d: f32| {
        sum_group::<N>(|j| {
            let e = w[j] - q[j] * d;
            weighted_loss(e, imp[j])
        })
    };
    let (mut best_e, mut best_d, mut best_q, mut won) =
        (f32::INFINITY, 0.0f32, [0.0f32; N], 0usize);
    for si in 0..19 {
        let den = -(8.0f64 + 0.1 * (si as f64 - 9.0)) as f32;
        let q = q4_codes(w, rm * den);
        let d = q4_refit(w, imp, &q);
        let q2 = q4_codes(w, if d != 0.0 { 1.0 / d } else { 0.0 });
        let d2 = q4_refit(w, imp, &q2);
        for (c, (qq, dd)) in [(q, d), (q2, d2)].into_iter().enumerate() {
            let e = err(&qq, dd);
            if e < best_e {
                (best_e, best_d, best_q, won) = (e, dd, qq, 2 * si + c);
            }
        }
    }
    (best_d, best_q, won)
}

/// [`pack_q4`]'s layout with the scale of each group of each row chosen by [`q4_weighted_scale`]
/// under `imp`, the importance of each input column (`k` values: `E[x²]` of the projection's input
/// on calibration texts, `engine::xlmr`), instead of the grid. The kernels read it as they read
/// [`pack_q4`]'s. The R16 blocks are spread over `workers` threads of the global pool (1: the
/// calling thread). Also returns how often each of the [`Q4_WEIGHTED_TRIES`] won.
pub fn pack_q4_weighted(
    data: &[u16],
    n: usize,
    k: usize,
    imp: &[f32],
    workers: usize,
) -> (Vec<u8>, [u64; Q4_WEIGHTED_TRIES]) {
    assert!(k.is_multiple_of(GROUP) && imp.len() == k && data.len() == n * k);
    let blocks = n.div_ceil(16);
    let groups = k / GROUP;
    let block = groups * Q4_GROUP_BYTES;
    let mut out = vec![0u8; blocks * block];
    let f = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let one = |b: usize, dst: &mut [u8], hist: &mut [u64; Q4_WEIGHTED_TRIES]| {
        for g in 0..groups {
            let base = g * Q4_GROUP_BYTES;
            let ig: &[f32; GROUP] = imp[g * GROUP..(g + 1) * GROUP].try_into().unwrap();
            for lane in 0..16 {
                let row = b * 16 + lane;
                if row >= n {
                    continue;
                }
                let w: [f32; GROUP] = std::array::from_fn(|i| f(data[row * k + g * GROUP + i]));
                let (scale, q, won) = q4_weighted_scale(&w, ig);
                hist[won] += 1;
                for (i, &c) in q.iter().enumerate() {
                    let signed = c as i8;
                    // As `pack_q4`: two's complement (AArch64), `q + 8` (x86-64).
                    let code = if X86 {
                        (signed + 8) as u8
                    } else {
                        signed as u8 & 0xf
                    };
                    let at = base + (i / 8) * 64 + (lane / 4) * 16 + (lane % 4) * 4 + i % 4;
                    dst[at] |= if i % 8 >= 4 { code << 4 } else { code };
                }
                dst[base + 256 + lane * 4..base + 256 + lane * 4 + 4]
                    .copy_from_slice(&(if X86 { scale } else { scale / 16.0 }).to_le_bytes());
            }
        }
    };
    let mut total = [0u64; Q4_WEIGHTED_TRIES];
    if workers <= 1 || blocks <= 1 {
        for (b, dst) in out.chunks_mut(block).enumerate() {
            one(b, dst, &mut total);
        }
        return (out, total);
    }
    {
        // One R16 block per claim: disjoint byte ranges, each locked once.
        let slots: Vec<std::sync::Mutex<&mut [u8]>> =
            out.chunks_mut(block).map(std::sync::Mutex::new).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let sums = std::sync::Mutex::new([0u64; Q4_WEIGHTED_TRIES]);
        let run = |_: usize| {
            let mut hist = [0u64; Q4_WEIGHTED_TRIES];
            loop {
                let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(slot) = slots.get(b) else { break };
                one(b, &mut slot.lock().unwrap(), &mut hist);
            }
            let mut s = sums.lock().unwrap();
            for (t, h) in s.iter_mut().zip(hist) {
                *t += h;
            }
        };
        let pool = crate::pool::thread_pool::global_pool();
        if pool
            .collective(workers.min(pool.num_workers()).max(1), run, || {})
            .is_err()
        {
            // No collective (inside one already): the calling thread does what is left.
            run(0);
        }
        total = *sums.lock().unwrap();
    }
    (out, total)
}

#[cfg(test)]
mod weighted_tests {
    use super::*;

    /// The values a layout of [`pack_q4`] holds: `[n][k]` codes and `[n][k/32]` scales (the stored
    /// f32, ×16 on AArch64).
    fn unpack(bytes: &[u8], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
        let groups = k / GROUP;
        let (mut q, mut s) = (vec![0i8; n * k], vec![0f32; n * groups]);
        for row in 0..n {
            let (b, lane) = (row / 16, row % 16);
            for g in 0..groups {
                let base = (b * groups + g) * Q4_GROUP_BYTES;
                for i in 0..GROUP {
                    let byte =
                        bytes[base + (i / 8) * 64 + (lane / 4) * 16 + (lane % 4) * 4 + i % 4];
                    let nib = if i % 8 >= 4 { byte >> 4 } else { byte & 0xf };
                    q[row * k + g * GROUP + i] = if X86 {
                        nib as i8 - 8
                    } else {
                        ((nib << 4) as i8) >> 4
                    };
                }
                let at = base + 256 + lane * 4;
                let v = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                s[row * groups + g] = if X86 { v } else { v * 16.0 };
            }
        }
        (q, s)
    }

    fn weights(n: usize, k: usize) -> Vec<u16> {
        let mut x = 0x9e3779b97f4a7c15u64;
        (0..n * k)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                // A few outliers, as in trained weights.
                let v = if i % 97 == 0 { u * 8.0 } else { u };
                crate::engine::tensors::to_bf16(v * 0.05)
            })
            .collect()
    }

    fn bf(b: u16) -> f32 {
        f32::from_bits(u32::from(b) << 16)
    }

    /// Σ imp·(w − d·q)² of each group, in f64.
    fn werr(data: &[u16], q: &[i8], s: &[f32], imp: &[f32], k: usize) -> Vec<f64> {
        (0..data.len() / GROUP)
            .map(|rg| {
                (0..GROUP)
                    .map(|i| {
                        let at = rg * GROUP + i;
                        let e = bf(data[at]) as f64 - q[at] as f64 * s[rg] as f64;
                        imp[(rg % (k / GROUP)) * GROUP + i] as f64 * e * e
                    })
                    .sum()
            })
            .collect()
    }

    /// Valid layout (codes in [−8, 7], one try counted per group); the weighted error of every
    /// group no larger than the grid's (`Q4_0`, `signed_max / −8`, whose codes the search
    /// refits); the importance scaled by a power of two gives the same bytes; the pool gives
    /// the bytes of one thread; importance 1 gives the unweighted search (the same tries, error
    /// Σ (w − d·q)², recomputed in f64).
    #[test]
    fn weighted_q4_packer() {
        let (n, k) = (40, 96);
        let data = weights(n, k);
        let mut x = 7u64;
        let imp: Vec<f32> = (0..k)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((x >> 33) as f32 / (1u64 << 31) as f32).powi(3) * 4.0
                    + if x.is_multiple_of(5) { 0.0 } else { 1e-3 }
            })
            .collect();
        // The rounding of `q4_codes` is `round_ties_even` (ties, both signs, large values,
        // infinities).
        let xs: Vec<f32> = (-40_000..40_000)
            .map(|i| i as f32 / 4096.0)
            .chain([
                -0.5,
                0.5,
                1.5,
                2.5,
                -2.5,
                7.5,
                -8.5,
                4.0e6,
                -4.0e6,
                1.0e30,
                -1.0e30,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ])
            .collect();
        for c in xs.chunks(GROUP) {
            let mut w = [0.0f32; GROUP];
            w[..c.len()].copy_from_slice(c);
            let q = q4_codes(&w, 1.0);
            for j in 0..GROUP {
                assert_eq!(q[j], w[j].round_ties_even().clamp(-8.0, 7.0), "{}", w[j]);
            }
        }
        let (bytes, hist) = pack_q4_weighted(&data, n, k, &imp, 1);
        assert_eq!(bytes.len(), n.div_ceil(16) * block_bytes(k, true));
        assert_eq!(hist.iter().sum::<u64>(), (n * k / GROUP) as u64);
        let (q, s) = unpack(&bytes, n, k);
        assert!(q.iter().all(|&c| (-8..=7).contains(&c)) && s.iter().all(|v| v.is_finite()));
        // The grid of `pack_q4` under `q4_grid8`, recomputed (`pack_q4` reads the knob).
        let (mut gq, mut gs) = (vec![0i8; n * k], vec![0f32; n * k / GROUP]);
        for rg in 0..n * k / GROUP {
            let w = &data[rg * GROUP..(rg + 1) * GROUP];
            let m = w
                .iter()
                .map(|&x| bf(x))
                .fold(0.0f32, |m, v| if v.abs() > m.abs() { v } else { m });
            let inv = if m != 0.0 { -8.0 / m } else { 0.0 };
            gs[rg] = m / -8.0;
            for i in 0..GROUP {
                gq[rg * GROUP + i] = (bf(w[i]) * inv).round_ties_even().clamp(-8.0, 7.0) as i8;
            }
        }
        let (e, ge) = (werr(&data, &q, &s, &imp, k), werr(&data, &gq, &gs, &imp, k));
        for (a, b) in e.iter().zip(&ge) {
            assert!(*a <= b * (1.0 + 1e-5) + 1e-12, "weighted {a} > grid {b}");
        }
        assert!(e.iter().sum::<f64>() < 0.9 * ge.iter().sum::<f64>());
        let imp4: Vec<f32> = imp.iter().map(|v| v * 4.0).collect();
        assert_eq!(pack_q4_weighted(&data, n, k, &imp4, 1).0, bytes);
        assert_eq!(pack_q4_weighted(&data, n, k, &imp, 4).0, bytes);
        let ones = vec![1.0f32; k];
        let (ub, _) = pack_q4_weighted(&data, n, k, &ones, 1);
        let (uq, us) = unpack(&ub, n, k);
        let ue = werr(&data, &uq, &us, &ones, k);
        for rg in 0..n * k / GROUP {
            let w: [f32; GROUP] = std::array::from_fn(|i| bf(data[rg * GROUP + i]));
            let m = w
                .iter()
                .fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
            let mut best = f64::INFINITY;
            for si in 0..19 {
                let inv = (1.0 / m) * (-(8.0f64 + 0.1 * (si as f64 - 9.0)) as f32);
                let mut q: Vec<f64> = w
                    .iter()
                    .map(|&v| (v * inv).round_ties_even().clamp(-8.0, 7.0) as f64)
                    .collect();
                for _ in 0..2 {
                    let d = w.iter().zip(&q).map(|(&v, &c)| v as f64 * c).sum::<f64>()
                        / q.iter().map(|c| c * c).sum::<f64>();
                    best = best.min(
                        w.iter()
                            .zip(&q)
                            .map(|(&v, &c)| (v as f64 - c * d).powi(2))
                            .sum(),
                    );
                    q = w
                        .iter()
                        .map(|&v| (v * (1.0 / d as f32)).round_ties_even().clamp(-8.0, 7.0) as f64)
                        .collect();
                }
            }
            assert!(
                (ue[rg] - best).abs() <= 1e-4 * best + 1e-14,
                "group {rg}: {} vs {best}",
                ue[rg]
            );
        }
    }
    #[test]
    fn q4_refit_keeps_grid_codes_then_reassigns_them() {
        let mut weights = [1.625; GROUP];
        weights[0] = 8.0;
        weights[GROUP - 1] = 1.375;
        let (scale, codes, _) = q4_search_group(&weights, 4, -1.0);
        assert_eq!(scale, -162.875 / 185.0);
        assert_eq!(codes[0], -8.0);
        assert_eq!(codes[1..GROUP - 1], [-2.0; GROUP - 2]);
        assert_eq!(codes[GROUP - 1], -1.0);
        let (scale, codes, _) = q4_search_group(&weights, 5, -1.0);
        assert_eq!(scale, -164.25 / 188.0);
        assert_eq!(codes[0], -8.0);
        assert_eq!(codes[1..], [-2.0; GROUP - 1]);
        for mode in [4, 5] {
            let (scale, codes, _) = q4_search_group(&[0.0; GROUP], mode, 0.0);
            assert_eq!(scale, 0.0);
            assert_eq!(codes, [0.0; GROUP]);
        }
    }

    /// The simulated weights reconstruct the actual packed codes and scales on both grids.
    #[test]
    fn fake_q4_equals_the_dequantized_pack() {
        let (n, k) = (70, 96);
        let mut data = weights(n, k);
        data[..GROUP].fill(0);
        data[k..k + GROUP].fill(half::bf16::from_f32(0.75).to_bits());
        for grid8 in [false, true] {
            for mode in 0..=5 {
                let opts = crate::jit::emit::NeonOptions {
                    q4_grid8: grid8,
                    q4_search: mode,
                    ..Default::default()
                };
                let simulated = fake_q4_bf16_with_options(&data, n, k, &opts);
                let packed = pack_q4_with_options(&data, n, k, grid8, mode, 1, false);
                let (codes, scales) = unpack(&packed, n, k);
                for row in 0..n {
                    for i in 0..k {
                        let decoded = f32::from(codes[row * k + i]) * scales[row * (k / GROUP) + i / GROUP];
                        let expected = half::bf16::from_f32(decoded).to_bits();
                        let value = simulated[row * k + i];
                        assert!(
                            value == expected || (value | expected) & 0x7fff == 0,
                            "grid8={grid8} mode={mode} row={row} i={i}: {value:#06x} vs {expected:#06x}",
                        );
                    }
                }
            }
        }
    }

    /// `fake_q4_bf16`: every value is `code × scale` of its group (at most 16 distinct values, the
    /// extreme one on −8), and the error stays within one step (half a step, but the value opposite the extreme is clamped).
    #[test]
    fn fake_q4_stays_on_the_grid() {
        let (n, k) = (64usize, 128usize);
        let f = |b: u16| f32::from_bits(u32::from(b) << 16);
        let bf = |v: f32| (v.to_bits() >> 16) as u16;
        let mut seed = 12345u32;
        let data: Vec<u16> = (0..n * k)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                bf(((seed >> 8) as f32 / 16777216.0 - 0.5) * 2.0)
            })
            .collect();
        let sim = fake_q4_bf16(&data, n, k);
        for row in 0..n {
            for g in 0..k / GROUP {
                let r = row * k + g * GROUP..row * k + (g + 1) * GROUP;
                let max = data[r.clone()]
                    .iter()
                    .map(|&x| f(x))
                    .fold(0.0f32, |m, v| if v.abs() > m.abs() { v } else { m });
                let scale = max / -8.0;
                // +0 and −0 are the same value (code 0 times a scale of either sign).
                let mut distinct: Vec<u16> =
                    sim[r.clone()].iter().map(|&b| if b == 0x8000 { 0 } else { b }).collect();
                distinct.sort_unstable();
                distinct.dedup();
                assert!(distinct.len() <= 16, "row {row} group {g}: {} values", distinct.len());
                for (&a, &b) in data[r.clone()].iter().zip(&sim[r]) {
                    let err = (f(a) - f(b)).abs();
                    // Half a step, but a value on the side opposite the extreme goes to +8 and
                    // is clamped to +7 (the `Q4_0` rule): up to one step, plus the bf16 rounding of `code × scale` (up to about 3 % of a step at code 7).
                    assert!(err <= scale.abs() * 1.05, "err {err} scale {scale}");
                }
            }
        }
    }
}

#[cfg(test)]
mod m1_group_tests {
    use super::*;

    fn check_search<const N: usize>() {
        for mode in 1..=5 {
            let (scale, codes, _) = q4_search_group(&[0.0; N], mode, 0.0);
            assert_eq!(scale, 0.0);
            assert_eq!(codes, [0.0; N]);
        }
        let weights: [f32; N] = std::array::from_fn(|i| (i as f32 - 7.0) / N as f32);
        let max = weights.iter().copied().max_by(|a, b| a.abs().total_cmp(&b.abs())).unwrap();
        let inv = -8.0 / max;
        let error = |scale: f32, codes: [f32; N]| {
            weights.iter().zip(codes).map(|(w, q)| (w - scale * q).powi(2)).sum::<f32>()
        };
        let grid_error = error(-max / 8.0, q4_codes(&weights, inv));
        for mode in [1, 4, 5] {
            let (scale, codes, _) = q4_search_group(&weights, mode, inv);
            assert!(scale.is_finite());
            assert!(codes.iter().all(|q| (-8.0..=7.0).contains(q) && *q == q.trunc()));
            assert!(error(scale, codes) <= grid_error);
        }
    }

    #[test]
    fn search_supports_all_simulation_group_sizes() {
        check_search::<16>();
        check_search::<32>();
        check_search::<64>();
    }

    #[test]
    fn simulation_respects_group_boundaries_and_scale_format() {
        let data: Vec<u16> = (0..128).map(|i| {
            let group = i / 16;
            let v = ((i * 43 % 29) as f32 - 11.0) * (1 << group) as f32 / 77.0;
            half::bf16::from_f32(v).to_bits()
        }).collect();

        for size in [16, 32, 64] {
            for format in [0, 1, 2] {
                let options = crate::jit::emit::NeonOptions {
                    q4_sim_group: size,
                    q4_scale_fmt: format,
                    q4_search: 1,
                    ..Default::default()
                };
                let expected: Vec<u16> = data.chunks_exact(usize::from(size)).flat_map(|group| {
                    let weights: Vec<f32> = group.iter()
                        .map(|&bits| half::bf16::from_bits(bits).to_f32()).collect();
                    let (scale, codes): (f32, Vec<f32>) = match size {
                        16 => {
                            let (d, q, _) = q4_weighted_scale(weights.as_slice().try_into().unwrap(), &[1.0; 16]);
                            (d, q.to_vec())
                        }
                        32 => {
                            let (d, q, _) = q4_weighted_scale(weights.as_slice().try_into().unwrap(), &[1.0; 32]);
                            (d, q.to_vec())
                        }
                        _ => {
                            let (d, q, _) = q4_weighted_scale(weights.as_slice().try_into().unwrap(), &[1.0; 64]);
                            (d, q.to_vec())
                        }
                    };
                    let scale = match format {
                        1 => half::f16::from_f32(scale).to_f32(),
                        2 => half::bf16::from_f32(scale).to_f32(),
                        _ => scale,
                    };
                    codes.into_iter().map(move |code| half::bf16::from_f32(code * scale).to_bits())
                }).collect();
                let actual = fake_q4_bf16_with_options(&data, 1, 128, &options);
                assert_eq!(actual, expected, "group size {size}, scale format {format}");
                let grid = crate::jit::emit::NeonOptions { q4_search: 0, ..options };
                assert_ne!(actual, fake_q4_bf16_with_options(&data, 1, 128, &grid),
                           "M1 must change the sim output for group size {size}, scale format {format}");
            }
        }
        let options = crate::jit::emit::NeonOptions {
            q4_sim_group: 64,
            q4_search: 5,
            ..Default::default()
        };
        let fallback = crate::jit::emit::NeonOptions { q4_sim_group: 32, ..options.clone() };
        assert_eq!(
            fake_q4_bf16_with_options(&data[..96], 1, 96, &options),
            fake_q4_bf16_with_options(&data[..96], 1, 96, &fallback),
        );
    }

    #[test]
    fn simulation_changes_only_the_selected_projection_shape() {
        let options = crate::jit::emit::NeonOptions {
            q4_sim_group: 32,
            q4_sim_shapes: [(1, 128, 16), (2, 128, 64), (0, 0, 0), (0, 0, 0),
                            (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
            q4_search: 1,
            ..Default::default()
        };
        let data: Vec<u16> = (0..384)
            .map(|i| half::bf16::from_f32(((i * 43 % 29) as f32 - 11.0) / 77.0).to_bits())
            .collect();
        for (n, group) in [(1, 16), (2, 64), (3, 32)] {
            let input = &data[..n * 128];
            let flat = crate::jit::emit::NeonOptions {
                q4_sim_group: group,
                q4_sim_shapes: [(0, 0, 0); 8],
                ..options
            };
            assert_eq!(fake_q4_bf16_with_options(input, n, 128, &options),
                       fake_q4_bf16_with_options(input, n, 128, &flat));
        }
    }

    #[test]
    fn int8_simulation_matches_dequantized_pack() {
        let k = 64;
        let data: Vec<u16> = (0..k).map(|i| {
            let x = if i < 32 { 0.0 } else { (i as f32 - 40.0) / 23.0 };
            half::bf16::from_f32(x).to_bits()
        }).collect();
        let packed = pack_int8_as(&data, 1, k, false);
        for format in [0, 1, 2] {
            let actual = fake_int8_bf16(&data, format);
            for (g, values) in actual.chunks_exact(GROUP).enumerate() {
                let slab = &packed[g * GROUP_BYTES..][..GROUP_BYTES];
                let scale = f32::from_le_bytes(slab[512..516].try_into().unwrap());
                let scale = sim_scale(scale, format);
                for (i, &value) in values.iter().enumerate() {
                    let code = slab[(i / 4) * 64 + i % 4] as i8;
                    assert_eq!(value, half::bf16::from_f32(f32::from(code) * scale).to_bits());
                }
            }
        }
    }

    #[test]
    fn parallel_q4_pack_preserves_bytes() {
        let n = 67;
        let k = 96;
        let data: Vec<u16> = (0..n * k)
            .map(|i| half::bf16::from_f32(((i * 43 % 29) as f32 - 11.0) / 77.0).to_bits())
            .collect();
        for grid8 in [false, true] {
            for mode in 0..=5 {
                let serial = pack_q4_with_options(&data, n, k, grid8, mode, 1, false);
                for workers in [2, 3, 16] {
                    assert_eq!(serial, pack_q4_with_options(&data, n, k, grid8, mode, workers, false));
                }
            }
        }
    }

    #[test]
    fn simulated_importance_is_neutral_at_one_and_changes_a_weighted_group() {
        let data: Vec<u16> = (0..64)
            .map(|i| half::bf16::from_f32(((i * 43 % 29) as f32 - 11.0) / 77.0).to_bits())
            .collect();
        let options = crate::jit::emit::NeonOptions { q4_search: 1, ..Default::default() };
        let plain = fake_q4_bf16_with_options(&data, 1, 64, &options);
        assert_eq!(plain, fake_q4_bf16_with_importance(&data, 1, 64, &options, Some(&[1.0; 64])));
        let weights = std::array::from_fn::<_, 64, _>(|i| if i % 3 == 0 { 20.0 } else { 0.1 });
        let simulated = fake_q4_bf16_with_importance(&data, 1, 64, &options, Some(&weights));
        assert_ne!(plain, simulated);
    }

    #[test]
    fn native_grouped_q4_pack_matches_bf16_simulator() {
        let n = 33;
        let k = 128;
        let weights: Vec<u16> = (0..n * k).map(|i| {
            half::bf16::from_f32(((i * 13 + i / k) % 97) as f32 / 27.0 - 1.0).to_bits()
        }).collect();
        let importance: Vec<f32> = (0..k).map(|i| (1 + (i * 13) % 31) as f32).collect();
        let weighted = Some(importance.as_slice());
        for group in [16, 32, 64] {
            for (search, weights_by_column) in [(0, None), (1, None), (3, None), (1, weighted), (3, weighted)] {
                let sim = crate::jit::emit::NeonOptions {
                    q4_sim_group: group as u8,
                    q4_scale_fmt: 2,
                    q4_search: search,
                    ..Default::default()
                };
                let expected = fake_q4_bf16_with_importance(&weights, n, k, &sim, weights_by_column);
                let packed = pack_q4_grouped_with_importance(
                    &weights, n, k, group, true, search, 2, true, weights_by_column,
                );
                if weights_by_column.is_some() {
                    assert_ne!(packed, pack_q4_grouped(&weights, n, k, group, true, search, 2, true));
                }
                let block_bytes = grouped_q4_block_bytes(k, group, true);
                let group_bytes = block_bytes / (k / group);
                assert_eq!(packed.len(), n.div_ceil(16) * block_bytes);
                for (row, want) in expected.chunks_exact(k).enumerate() {
                    let lane = row % 16;
                    for (g, values) in want.chunks_exact(group).enumerate() {
                        let j = row / 16 * block_bytes + g * group_bytes;
                        let at = j + 8 * group + lane * 2;
                        let bits = u16::from_le_bytes([packed[at], packed[at + 1]]);
                        let scale = half::bf16::from_bits(bits).to_f32() * if X86 { 1.0 } else { 16.0 };
                        for (column, &want) in values.iter().enumerate() {
                            let byte = packed[j + column / 8 * 64 + lane * 4 + column % 4];
                            let nibble = if column % 8 >= 4 { byte >> 4 } else { byte & 15 };
                            let code = if X86 { nibble as i8 - 8 } else { ((nibble << 4) as i8) >> 4 };
                            let got = half::bf16::from_f32(scale * f32::from(code)).to_bits();
                            assert!(got == want || got & 0x7fff == 0 && want & 0x7fff == 0,
                                    "g{group} mode {search} row {row} group {g} column {column}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q4_compact_scale_layout_preserves_codes() {
        let n = 19;
        let k = 64;
        let data: Vec<u16> = (0..n * k).map(|i| {
            half::bf16::from_f32(((i * 43 % 29) as f32 - 11.0) / 77.0).to_bits()
        }).collect();
        let wide = pack_q4_with_options(&data, n, k, true, 1, 1, false);
        let compact = pack_q4_with_options(&data, n, k, true, 1, 1, true);
        assert_eq!(compact.len(), n.div_ceil(16) * (k / GROUP) * Q4_BF16_GROUP_BYTES);
        for (f32_group, bf16_group) in wide.chunks_exact(Q4_GROUP_BYTES)
            .zip(compact.chunks_exact(Q4_BF16_GROUP_BYTES)) {
            assert_eq!(f32_group[..256], bf16_group[..256]);
            for (f32, bf16) in f32_group[256..].chunks_exact(4).zip(bf16_group[256..].chunks_exact(2)) {
                let scale = f32::from_le_bytes(f32.try_into().unwrap());
                assert_eq!(half::bf16::from_f32(scale).to_bits(), u16::from_le_bytes(bf16.try_into().unwrap()));
            }
        }
    }

    #[test]
    fn w6_reference_uses_its_own_symmetric_grid_and_group_scale() {
        let bf = |x: f32| half::bf16::from_f32(x).to_bits();
        let data = std::array::from_fn::<_, { 2 * GROUP }, _>(|i| {
            let group_scale = if i < GROUP { 1.0 } else { 2.0 };
            bf(group_scale * match i % GROUP {
                0 => -31.0,
                1 => 30.0,
                2 => 0.5,
                3 => 1.5,
                _ => 0.0,
            })
        });
        let result = fake_symmetric_bf16(&data, 1, 6);
        assert_eq!(&result[..4], &[bf(-31.0), bf(30.0), bf(0.0), bf(2.0)]);
        assert_eq!(&result[GROUP..GROUP + 4], &[bf(-62.0), bf(60.0), bf(0.0), bf(4.0)]);
        assert_ne!(result, fake_int8_bf16(&data, 1));
    }

    #[test]
    fn head_precision_changes_only_selected_rows() {
        let n = 3;
        let k = 64;
        let data: Vec<u16> = (0..n * k)
            .map(|i| half::bf16::from_f32(((i * 13 % 97) as f32 - 40.0) / 113.0).to_bits())
            .collect();
        let options = crate::jit::emit::NeonOptions { q4_scale_fmt: 1, ..Default::default() };
        let q4 = fake_q4_bf16_with_options(&data, n, k, &options);
        for bits in [5, 6, 8] {
            let mixed = fake_q4_bf16_with_rows(&data, n, k, &options, None, Some((bits, &[1])));
            let higher = fake_symmetric_bf16(&data[k..2 * k], 1, bits);
            assert_eq!(mixed[..k], q4[..k]);
            assert_eq!(mixed[k..2 * k], higher);
            assert_eq!(mixed[2 * k..], q4[2 * k..]);
            assert_ne!(mixed[k..2 * k], q4[k..2 * k]);
        }
    }

    #[test]
    fn robust_loss_selects_from_the_same_candidates() {
        let loss = |error: f32| error.abs().sqrt();
        let mut changed = false;
        for seed in 1..=64 {
            let input: [f32; GROUP] = std::array::from_fn(|i| {
                let v = ((i * 13 + seed * 5 + i * seed) % 97) as f32 - 40.0;
                if i == 0 { 0.9 } else { v / 113.0 }
            });
            let weights = [1.0; GROUP];
            let mse = q4_weighted_scale(&input, &weights);
            let robust = q4_weighted_scale_by(&input, &weights, loss);
            let score = |result: (f32, [f32; GROUP], usize)| {
                sum_group::<GROUP>(|i| loss(input[i] - result.0 * result.1[i]))
            };
            assert!(score(robust) <= score(mse));
            changed |= robust.2 != mse.2;
        }
        assert!(changed);
    }

}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod int8_compact_scale_tests {
    use super::*;
    use crate::jit::emit::{AFormat, KernelOptions, MicroKernelSpec, NeonOptions};

    #[test]
    fn int8_emitted_compact_scales_match_rounded_wide_scales() {
        for sse42 in [false, true] {
            if !isa_ok(sse42) || (sse42 && !X86) {
                continue;
            }
            let n = 48;
            let k = 96;
            let mr = if sse42 { 1 } else { 2 };
            let offset = sse42 || int8_offset();
            let weights: Vec<u16> = (0..n * k).map(|i| {
                half::bf16::from_f32(((i * 13 + i / k) % 97) as f32 / 27.0 - 1.0).to_bits()
            }).collect();
            let compact = pack_int8_with_scale(&weights, n, k, offset, true);
            let mut wide = pack_int8_with_scale(&weights, n, k, offset, false);
            for (packed, wide) in compact.chunks_exact(INT8_BF16_GROUP_BYTES)
                .zip(wide.chunks_exact_mut(GROUP_BYTES))
            {
                assert_eq!(packed[..512], wide[..512]);
                for lane in 0..16 {
                    let source = 512 + lane * 4;
                    let original = f32::from_le_bytes(wide[source..source + 4].try_into().unwrap());
                    let rounded = half::bf16::from_f32(original);
                    assert_eq!(&packed[512 + lane * 2..514 + lane * 2], &rounded.to_bits().to_le_bytes());
                    wide[source..source + 4].copy_from_slice(&rounded.to_f32().to_le_bytes());
                }
            }
            let mut activations = vec![0u8; a_bytes(mr, k)];
            for (row, a) in activations.chunks_exact_mut(a_row_bytes(k)).enumerate() {
                for (column, code) in a[..k].iter_mut().enumerate() {
                    *code = (((column * 7 + row * 11) % 29) as i8 - 13) as u8;
                }
                for group in 0..k / GROUP {
                    let meta = k + group * A_META;
                    let scale = (0.025 + 0.001 * (row + group) as f32).to_le_bytes();
                    a[meta..meta + 4].copy_from_slice(&scale);
                    if X86 {
                        let sum: i32 = a[group * GROUP..(group + 1) * GROUP]
                            .iter().map(|&code| i32::from(code as i8)).sum();
                        a[meta + 4..meta + 8].copy_from_slice(&sum.to_le_bytes());
                    }
                }
            }
            let run = |weights: &[u8], compact: bool| {
                let spec = MicroKernelSpec {
                    mr,
                    nr: 16,
                    k_pairs: k / 2,
                    k_odd: false,
                    k_dynamic: false,
                    lda_bytes: a_row_bytes(k),
                    a_fmt: AFormat::Bf16,
                    ldc_bytes: n * 4,
                    n_tail: 16,
                    out_bf16: false,
                    opts: KernelOptions {
                        neon: NeonOptions {
                            w_int8: true,
                            w_q4: false,
                            w_sse42: sse42,
                            int8_packed_bf16_scale: compact,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                };
                #[cfg(target_arch = "aarch64")]
                let code = crate::jit::arch::aarch64::gemm_int8::emit(&spec).unwrap();
                #[cfg(target_arch = "x86_64")]
                let code = if sse42 {
                    crate::jit::arch::x86::gemm_int8_sse42::emit(&spec)
                } else {
                    crate::jit::arch::x86::gemm_int8::emit(&spec)
                }.unwrap();
                let page = crate::jit::arch::map_exec(code.len(), |dst| dst.copy_from_slice(&code)).unwrap();
                #[cfg(target_arch = "aarch64")]
                type Tile = unsafe extern "C" fn(*const u8, *const u8, *mut u8);
                #[cfg(target_arch = "x86_64")]
                type Tile = unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8);
                let run: Tile = unsafe { std::mem::transmute(page.as_ptr()) };
                let block = block_bytes_with_scale(k, false, compact);
                assert_eq!(weights.len(), (n / 16) * block);
                let mut output = vec![f32::NAN; n * mr];
                for tile in 0..n / 16 {
                    // SAFETY: the three buffers are sized for the emitted spec and the chosen tile.
                    unsafe {
                        run(activations.as_ptr(), weights.as_ptr().add(tile * block),
                            output.as_mut_ptr().add(tile * 16).cast());
                    }
                }
                assert!(output.iter().all(|value| value.is_finite()));
                assert!(output.iter().any(|&value| value != 0.0));
                output.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            assert_eq!(run(&compact, true), run(&wide, false), "SSE4.2={sse42}");
        }
    }
}
