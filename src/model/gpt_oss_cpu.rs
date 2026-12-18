//! GPT-OSS-20B forward on x86-64 System V with emitted AVX-512 projections.
use std::{path::Path, ptr::NonNull};

use iced_x86::code_asm::*;
use rayon::prelude::*;

use super::gpt_oss::{Checkpoint, Expert, Projection, EXPERTS, LAYERS, WIDTH};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const HEADS: usize = 64;
const KV_HEADS: usize = 8;
const DIM: usize = 64;
const QUERY: usize = HEADS * DIM;
const KV: usize = KV_HEADS * DIM;
const VOCAB: usize = 201088;
const LUT: [f32; 16] = [
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
];

type Dot = unsafe extern "C" fn(*const u8, *const u8, *const f32, *const f32) -> f32;

struct Emitted {
    code: NonNull<libc::c_void>,
    len: usize,
}

impl Emitted {
    fn new(mut a: CodeAssembler) -> Result<Self> {
        let bytes = a.assemble(0)?;
        let len = bytes.len();
        let code = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if code == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error().into());
        }
        let code = NonNull::new(code).ok_or("null JIT mapping")?;
        let mapping = Self { code, len };
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), code.as_ptr().cast::<u8>(), len);
            if libc::mprotect(code.as_ptr(), len, libc::PROT_READ | libc::PROT_EXEC) != 0 {
                return Err(std::io::Error::last_os_error().into());
            }
        }
        Ok(mapping)
    }

    fn call(&self) -> Dot {
        unsafe { std::mem::transmute(self.code.as_ptr()) }
    }
}
impl Drop for Emitted {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.code.as_ptr(), self.len);
        }
    }
}

fn reduce(a: &mut CodeAssembler) -> Result<()> {
    a.vextractf32x8(ymm1, zmm0, 1)?;
    a.vaddps(ymm0, ymm0, ymm1)?;
    a.vextractf128(xmm1, ymm0, 1)?;
    a.vaddps(xmm0, xmm0, xmm1)?;
    a.vhaddps(xmm0, xmm0, xmm0)?;
    a.vhaddps(xmm0, xmm0, xmm0)?;
    a.vzeroupper()?;
    a.ret()?;
    Ok(())
}

fn emit_dense(columns: usize) -> Result<Emitted> {
    assert_eq!(columns % 16, 0);
    let mut a = CodeAssembler::new(64)?;
    a.vxorps(zmm0, zmm0, zmm0)?;
    a.vxorps(zmm3, zmm3, zmm3)?;
    for (i, col) in (0..columns as i32).step_by(16).enumerate() {
        a.vpmovzxwd(zmm1, ymmword_ptr(rdi + 2 * col))?;
        a.vpslld(zmm1, zmm1, 16)?;
        a.vfmadd231ps(
            if i % 2 == 0 { zmm0 } else { zmm3 },
            zmm1,
            zmmword_ptr(rdx + 4 * col),
        )?;
    }
    a.vaddps(zmm0, zmm0, zmm3)?;
    reduce(&mut a)?;
    Emitted::new(a)
}

fn emit_mxfp4() -> Result<Emitted> {
    emit_mxfp4_columns(WIDTH)
}

fn emit_mxfp4_columns(columns: usize) -> Result<Emitted> {
    let mut a = CodeAssembler::new(64)?;
    a.vmovups(zmm5, zmmword_ptr(rcx))?;
    a.vxorps(zmm0, zmm0, zmm0)?;
    a.vxorps(zmm6, zmm6, zmm6)?;
    a.mov(r9d, 0x0040_0000u32)?;
    for i in 0..(columns / 32) as i32 {
        a.movzx(eax, byte_ptr(rsi + i))?;
        a.shl(eax, 23)?;
        a.cmove(eax, r9d)?;
        a.vpbroadcastd(zmm4, eax)?;
        a.vpmovzxbd(zmm1, xmmword_ptr(rdi + 16 * i))?;
        a.vpsrld(zmm2, zmm1, 4)?;
        a.vpermd(zmm3, zmm1, zmm5)?;
        a.vpermd(zmm7, zmm2, zmm5)?;
        a.vmulps(zmm3, zmm3, zmm4)?;
        a.vmulps(zmm7, zmm7, zmm4)?;
        a.vfmadd231ps(zmm0, zmm3, zmmword_ptr(rdx + 128 * i))?;
        a.vfmadd231ps(zmm6, zmm7, zmmword_ptr(rdx + 128 * i + 64))?;
    }
    a.vaddps(zmm0, zmm0, zmm6)?;
    reduce(&mut a)?;
    Emitted::new(a)
}

/// Bias-free projections for the native NemoChonk FFN. Keep the emitted
/// code alive until every parallel row has returned.
pub struct NanoJit {
    dense: [(usize, Emitted); 4],
    experts: [(usize, Emitted); 2],
}

impl NanoJit {
    pub fn new() -> Result<Self> {
        if !(is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq"))
        {
            return Err("NanoJit requires AVX-512F/BW/DQ".into());
        }
        Ok(Self {
            dense: [
                (768, emit_dense(768)?),
                (3072, emit_dense(3072)?),
                (4096, emit_dense(4096)?),
                (12288, emit_dense(12288)?),
            ],
            experts: [(768, emit_mxfp4_columns(768)?), (4096, emit_mxfp4_columns(4096)?)],
        })
    }

    pub fn project(&self, weights: &[u8], scales: Option<&[u8]>, x: &[f32]) -> Result<Vec<f32>> {
        let n = x.len();
        let kernels = if scales.is_some() { &self.experts[..] } else { &self.dense[..] };
        let dot = kernels.iter().find(|(size, _)| *size == n)
            .ok_or("unsupported NanoJit width")?.1.call();
        let stride = if scales.is_some() { n / 2 } else { n * 2 };
        if weights.is_empty() || weights.len() % stride != 0 {
            return Err("invalid NanoJit matrix size".into());
        }
        let packed;
        let x = if let Some(s) = scales {
            if s.len() != weights.len() / 16 || s.contains(&255) {
                return Err("invalid NanoJit MXFP4 scales".into());
            }
            packed = x.chunks_exact(32).flat_map(|b| {
                b.iter().step_by(2).chain(b.iter().skip(1).step_by(2)).copied()
            }).collect::<Vec<_>>();
            &packed[..]
        } else { x };
        Ok(weights.par_chunks_exact(stride).enumerate().map(|(i, row)| {
            let s = scales.map_or(std::ptr::null(), |s| s[i * (n / 32)..].as_ptr());
            // Both emitters read exactly n inputs. Only the MXFP4 emitter uses s.
            unsafe { dot(row.as_ptr(), s, x.as_ptr(), LUT.as_ptr()) }
        }).collect())
    }
}

const TILE: usize = 4;
type TileDot = unsafe extern "C" fn(*const u8, *const u8, *const f32, *const f32, *mut f32);

fn horizontal_store(a: &mut CodeAssembler, slot: usize) -> Result<()> {
    let even = [zmm8, zmm9, zmm10, zmm11][slot];
    let odd = [zmm16, zmm17, zmm18, zmm19][slot];
    let low = [ymm8, ymm9, ymm10, ymm11][slot];
    a.vaddps(even, even, odd)?;
    a.vextractf32x8(ymm0, even, 1)?;
    a.vaddps(ymm0, ymm0, low)?;
    a.vextractf128(xmm1, ymm0, 1)?;
    a.vaddps(xmm0, xmm0, xmm1)?;
    a.vhaddps(xmm0, xmm0, xmm0)?;
    a.vhaddps(xmm0, xmm0, xmm0)?;
    a.vmovss(dword_ptr(r8 + slot as i32 * 4), xmm0)?;
    Ok(())
}

fn emit_tile(columns: usize, packed: bool) -> Result<Emitted> {
    let mut a = CodeAssembler::new(64)?;
    let even = [zmm8, zmm9, zmm10, zmm11];
    let odd = [zmm16, zmm17, zmm18, zmm19];
    for (&e, &o) in even.iter().zip(&odd) {
        a.vxorps(e, e, e)?;
        a.vxorps(o, o, o)?;
    }
    if packed {
        a.vmovups(zmm5, zmmword_ptr(rcx))?;
        a.mov(r9d, 0x0040_0000u32)?;
    }
    for block in 0..(columns / 32) as i32 {
        if packed {
            a.movzx(eax, byte_ptr(rsi + block))?;
            a.shl(eax, 23)?;
            a.cmove(eax, r9d)?;
            a.vpbroadcastd(zmm4, eax)?;
            a.vpmovzxbd(zmm1, xmmword_ptr(rdi + 16 * block))?;
            a.vpsrld(zmm2, zmm1, 4)?;
            a.vpermd(zmm3, zmm1, zmm5)?;
            a.vpermd(zmm7, zmm2, zmm5)?;
            a.vmulps(zmm3, zmm3, zmm4)?;
            a.vmulps(zmm7, zmm7, zmm4)?;
        } else {
            a.vpmovzxwd(zmm3, ymmword_ptr(rdi + 64 * block))?;
            a.vpmovzxwd(zmm7, ymmword_ptr(rdi + 64 * block + 32))?;
            a.vpslld(zmm3, zmm3, 16)?;
            a.vpslld(zmm7, zmm7, 16)?;
        }
        for j in 0..TILE {
            let at = j as i32 * columns as i32 * 4 + 128 * block;
            a.vfmadd231ps(even[j], zmm3, zmmword_ptr(rdx + at))?;
            a.vfmadd231ps(odd[j], zmm7, zmmword_ptr(rdx + at + 64))?;
        }
    }
    for j in 0..TILE {
        horizontal_store(&mut a, j)?;
    }
    a.vzeroupper()?;
    a.ret()?;
    Emitted::new(a)
}

fn transpose_tile(rows: Vec<[f32; TILE]>, outputs: &mut Vec<Vec<f32>>) {
    let start = outputs.len();
    outputs.extend((0..TILE).map(|_| Vec::with_capacity(rows.len())));
    for row in rows {
        for (i, value) in row.into_iter().enumerate() {
            outputs[start + i].push(value);
        }
    }
}

fn dense_batch(
    dot: Dot,
    tile: TileDot,
    weights: &[u8],
    bias: &[u8],
    inputs: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let cols = inputs[0].len();
    let mut output = Vec::with_capacity(inputs.len());
    for block in inputs.chunks(TILE) {
        if block.len() != TILE {
            output.extend(block.iter().map(|x| dense(dot, weights, Some(bias), x)));
            break;
        }
        let x: Vec<_> = block.iter().flatten().copied().collect();
        let values = weights
            .par_chunks_exact(cols * 2)
            .enumerate()
            .map(|(row, w)| {
                let mut out = [0.; TILE];
                unsafe {
                    tile(
                        w.as_ptr(),
                        std::ptr::null(),
                        x.as_ptr(),
                        std::ptr::null(),
                        out.as_mut_ptr(),
                    );
                }
                let b = bf16(bias, row);
                out.map(|v| v + b)
            })
            .collect();
        transpose_tile(values, &mut output);
    }
    output
}

fn experts_batch(
    dot: Dot,
    tile: TileDot,
    weights: Expert<'_>,
    inputs: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let mut output = Vec::with_capacity(inputs.len());
    for block in inputs.chunks(TILE) {
        if block.len() != TILE {
            output.extend(block.iter().map(|x| expert(dot, &weights, x)));
            break;
        }
        let mut packed = Vec::with_capacity(WIDTH * TILE);
        for x in block {
            for b in x.chunks_exact(32) {
                packed.extend(
                    b.iter()
                        .step_by(2)
                        .chain(b.iter().skip(1).step_by(2))
                        .copied(),
                );
            }
        }
        let values = (0..weights.rows)
            .into_par_iter()
            .map(|row| {
                let w = &weights.blocks[row * WIDTH / 2..];
                let s = &weights.scales[row * WIDTH / 32..];
                let mut out = [0.; TILE];
                unsafe {
                    tile(
                        w.as_ptr(),
                        s.as_ptr(),
                        packed.as_ptr(),
                        LUT.as_ptr(),
                        out.as_mut_ptr(),
                    );
                }
                let b = bf16(weights.bias_bf16, row);
                out.map(|v| v + b)
            })
            .collect();
        transpose_tile(values, &mut output);
    }
    output
}

fn bf16(bytes: &[u8], index: usize) -> f32 {
    let i = 2 * index;
    f32::from_bits(u32::from(u16::from_le_bytes([bytes[i], bytes[i + 1]])) << 16)
}

fn dense(dot: Dot, weights: &[u8], bias: Option<&[u8]>, input: &[f32]) -> Vec<f32> {
    let stride = input.len() * 2;
    weights
        .par_chunks_exact(stride)
        .enumerate()
        .map(|(row, w)| {
            let value = unsafe {
                dot(
                    w.as_ptr(),
                    std::ptr::null(),
                    input.as_ptr(),
                    std::ptr::null(),
                )
            };
            value + bias.map_or(0., |b| bf16(b, row))
        })
        .collect()
}

fn expert(dot: Dot, weights: &Expert<'_>, input: &[f32]) -> Vec<f32> {
    let mut packed = Vec::with_capacity(WIDTH);
    for block in input.chunks_exact(32) {
        packed.extend(
            block
                .iter()
                .step_by(2)
                .chain(block.iter().skip(1).step_by(2))
                .copied(),
        );
    }
    (0..weights.rows)
        .into_par_iter()
        .map(|row| {
            let w = &weights.blocks[row * WIDTH / 2..];
            let s = &weights.scales[row * WIDTH / 32..];
            (unsafe { dot(w.as_ptr(), s.as_ptr(), packed.as_ptr(), LUT.as_ptr()) })
                + bf16(weights.bias_bf16, row)
        })
        .collect()
}

fn norm(x: &[f32], weights: &[u8]) -> Vec<f32> {
    let mean = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = (mean + 1e-5).sqrt().recip();
    x.iter()
        .enumerate()
        .map(|(i, &v)| v * inv * bf16(weights, i))
        .collect()
}

fn yarn() -> [f32; 32] {
    let theta = 150_000f64;
    let edge = |beta: f64| 32. * (4096. / (beta * std::f64::consts::TAU)).ln() / theta.ln();
    let (low, high) = (edge(32.), edge(1.));
    std::array::from_fn(|i| {
        let ramp = ((i as f64 - low) / (high - low)).clamp(0., 1.);
        (theta.powf(-(i as f64) / 32.) * (1. - ramp + ramp / 32.)) as f32
    })
}

fn rotate(x: &mut [f32], pos: usize, frequency: &[f32; 32]) {
    let gain = (1. + 0.1 * 32f64.ln()) as f32;
    for head in x.chunks_exact_mut(DIM) {
        for (i, &freq) in frequency.iter().enumerate() {
            let (sin, cos) = (pos as f32 * freq).sin_cos();
            let (sin, cos) = (sin * gain, cos * gain);
            let (a, b) = (head[i], head[i + 32]);
            head[i] = a * cos - b * sin;
            head[i + 32] = b * cos + a * sin;
        }
    }
}

#[derive(Default)]
struct Cache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

fn attention(q: &[f32], cache: &Cache, sinks: &[u8], sliding: bool) -> Vec<f32> {
    let end = cache.keys.len() / KV;
    let first = if sliding { end.saturating_sub(128) } else { 0 };
    let mut output = vec![0f32; QUERY];
    output
        .par_chunks_mut(DIM)
        .enumerate()
        .for_each(|(head, dst)| {
            let q = &q[head * DIM..(head + 1) * DIM];
            let kv_head = head / (HEADS / KV_HEADS);
            let mut max = bf16(sinks, head);
            let mut denom = 1.;
            for token in first..end {
                let index = token * KV + kv_head * DIM;
                let key = &cache.keys[index..index + DIM];
                let value = &cache.values[index..index + DIM];
                let dot = q.iter().zip(key).map(|(&a, &b)| a * b).sum::<f32>() * 0.125;
                let next = max.max(dot);
                let keep = (max - next).exp();
                let add = (dot - next).exp();
                denom = denom * keep + add;
                max = next;
                for (dst, &v) in dst.iter_mut().zip(value) {
                    *dst = (*dst).mul_add(keep, v * add);
                }
            }
            for y in dst {
                *y /= denom;
            }
        });
    output
}

pub struct Engine {
    checkpoint: Checkpoint,
    matvec: Emitted,
    matvec_query: Emitted,
    mxfp4: Emitted,
    tile_dense: Emitted,
    tile_query: Emitted,
    tile_mxfp4: Emitted,
    cache: Vec<Cache>,
    capacity: usize,
    position: usize,
    frequency: [f32; 32],
    pool: rayon::ThreadPool,
}

impl Engine {
    pub fn load(path: &Path, capacity: usize, threads: usize) -> Result<Self> {
        if !(1..=131072).contains(&capacity) || threads == 0 {
            return Err("invalid GPT-OSS CPU context or thread count".into());
        }
        if !(is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq"))
        {
            return Err("GPT-OSS JIT requires AVX-512F/BW/DQ on x86-64 Linux".into());
        }
        let checkpoint = Checkpoint::open(path)?;
        for layer in 0..LAYERS {
            for projection in [Projection::GateUp, Projection::Down] {
                if checkpoint
                    .expert_stack(layer, projection)?
                    .scales
                    .contains(&255)
                {
                    return Err(format!("invalid GPT-OSS MXFP4 exponent in layer {layer}").into());
                }
            }
        }
        Ok(Self {
            checkpoint,
            matvec: emit_dense(WIDTH)?,
            matvec_query: emit_dense(QUERY)?,
            mxfp4: emit_mxfp4()?,
            tile_dense: emit_tile(WIDTH, false)?,
            tile_query: emit_tile(QUERY, false)?,
            tile_mxfp4: emit_tile(WIDTH, true)?,
            cache: (0..LAYERS).map(|_| Cache::default()).collect(),
            capacity,
            position: 0,
            frequency: yarn(),
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?,
        })
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let checkpoint = &self.checkpoint;
        let dense_dot = self.matvec.call();
        let query_dot = self.matvec_query.call();
        let mx_dot = self.mxfp4.call();
        let tile =
            |kernel: &Emitted| -> TileDot { unsafe { std::mem::transmute(kernel.code.as_ptr()) } };
        let dense_tile = tile(&self.tile_dense);
        let query_tile = tile(&self.tile_query);
        let mx_tile = tile(&self.tile_mxfp4);
        let pos = self.position;
        let frequency = self.frequency;
        let caches = &mut self.cache;
        let output = self.pool.install(|| -> Result<_> {
            let embed = checkpoint.bf16("model.embed_tokens.weight", &[VOCAB, WIDTH])?;
            let mut xs: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&id| {
                    (0..WIDTH)
                        .map(|i| bf16(embed, id as usize * WIDTH + i))
                        .collect()
                })
                .collect();
            for (layer, cache) in caches.iter_mut().enumerate() {
                let prefix = format!("model.layers.{layer}");
                let bf = |suffix, shape| checkpoint.bf16(&format!("{prefix}.{suffix}"), shape);
                let weights = bf("input_layernorm.weight", &[WIDTH])?;
                let n: Vec<_> = xs.par_iter().map(|x| norm(x, weights)).collect();
                let linear =
                    |name: &str, rows: usize, inputs: &[Vec<f32>], dot, tile| -> Result<_> {
                        let width = inputs[0].len();
                        let weights =
                            checkpoint.bf16(&format!("{prefix}.{name}.weight"), &[rows, width])?;
                        let bias = checkpoint.bf16(&format!("{prefix}.{name}.bias"), &[rows])?;
                        Ok(dense_batch(dot, tile, weights, bias, inputs))
                    };
                let q = linear("self_attn.q_proj", QUERY, &n, dense_dot, dense_tile)?;
                let k = linear("self_attn.k_proj", KV, &n, dense_dot, dense_tile)?;
                let v = linear("self_attn.v_proj", KV, &n, dense_dot, dense_tile)?;
                let sinks = bf("self_attn.sinks", &[HEADS])?;
                let mut att = Vec::with_capacity(tokens.len());
                for (offset, ((mut q, mut k), v)) in q.into_iter().zip(k).zip(v).enumerate() {
                    rotate(&mut q, pos + offset, &frequency);
                    rotate(&mut k, pos + offset, &frequency);
                    cache.keys.extend(k);
                    cache.values.extend(v);
                    att.push(attention(&q, cache, sinks, layer % 2 == 0));
                }
                let o = linear("self_attn.o_proj", WIDTH, &att, query_dot, query_tile)?;
                for (x, y) in xs.iter_mut().zip(o) {
                    for (a, b) in x.iter_mut().zip(y) {
                        *a += b;
                    }
                }
                let weights = bf("post_attention_layernorm.weight", &[WIDTH])?;
                let n: Vec<_> = xs.par_iter().map(|x| norm(x, weights)).collect();
                let scores = linear("mlp.router", EXPERTS, &n, dense_dot, dense_tile)?;
                let mut groups: [Vec<(usize, usize, f32)>; EXPERTS] =
                    std::array::from_fn(|_| Vec::new());
                for (row, scores) in scores.iter().enumerate() {
                    let mut order: Vec<_> = (0..EXPERTS).collect();
                    order
                        .sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                    let top = &order[..4];
                    let denom = top
                        .iter()
                        .map(|&id| (scores[id] - scores[top[0]]).exp())
                        .sum::<f32>();
                    for (slot, &id) in top.iter().enumerate() {
                        groups[id].push((row, slot, (scores[id] - scores[top[0]]).exp() / denom));
                    }
                }
                let mut outputs: Vec<[(Vec<f32>, f32); 4]> = (0..tokens.len())
                    .map(|_| std::array::from_fn(|_| (Vec::new(), 0.)))
                    .collect();
                for (id, group) in groups
                    .iter()
                    .enumerate()
                    .filter(|(_, group)| !group.is_empty())
                {
                    let input: Vec<_> = group.iter().map(|&(row, _, _)| n[row].clone()).collect();
                    let gate = experts_batch(
                        mx_dot,
                        mx_tile,
                        checkpoint.expert(layer, id, Projection::GateUp)?,
                        &input,
                    );
                    let hidden: Vec<_> = gate
                        .iter()
                        .map(|row| {
                            row.chunks_exact(2)
                                .map(|v| {
                                    let g = v[0].min(7.);
                                    g / (1. + (-1.702 * g).exp()) * (1. + v[1].clamp(-7., 7.))
                                })
                                .collect()
                        })
                        .collect();
                    let down = experts_batch(
                        mx_dot,
                        mx_tile,
                        checkpoint.expert(layer, id, Projection::Down)?,
                        &hidden,
                    );
                    for (&(row, slot, prob), value) in group.iter().zip(down) {
                        outputs[row][slot] = (value, prob);
                    }
                }
                for (x, slots) in xs.iter_mut().zip(outputs) {
                    for (i, x) in x.iter_mut().enumerate() {
                        let y = slots
                            .iter()
                            .fold(0., |acc, (value, weight)| value[i].mul_add(*weight, acc));
                        *x += y;
                    }
                }
            }
            let x = norm(
                xs.last().unwrap(),
                checkpoint.bf16("model.norm.weight", &[WIDTH])?,
            );
            Ok(dense(
                dense_dot,
                checkpoint.bf16("lm_head.weight", &[VOCAB, WIDTH])?,
                None,
                &x,
            ))
        })?;
        self.position += tokens.len();
        Ok(output)
    }

    pub fn reset(&mut self) {
        self.position = 0;
        for cache in &mut self.cache {
            cache.keys.clear();
            cache.values.clear();
        }
    }

    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty()
            || tokens.len() > self.capacity - self.position
            || tokens.iter().any(|&t| t as usize >= VOCAB)
        {
            return Err("empty or out-of-range GPT-OSS input".into());
        }
        if tokens.len() > 1 && std::env::var_os("GPT_OSS_JIT_PREFILL_SCALAR").is_none() {
            return self.prefill(tokens);
        }
        let dense_dot = self.matvec.call();
        let out_dot = self.matvec_query.call();
        let mx_dot = self.mxfp4.call();
        let checkpoint = &self.checkpoint;
        let caches = &mut self.cache;
        let frequency = &self.frequency;
        let pos = self.position;
        // The closure keeps generated code mapped throughout the synchronous pool call.
        let result = self.pool.install(|| -> Result<Vec<f32>> {
            let embeddings = checkpoint.bf16("model.embed_tokens.weight", &[VOCAB, WIDTH])?;
            let mut last = Vec::new();
            for (offset, &token) in tokens.iter().enumerate() {
                let position = pos + offset;
                let mut x = (0..WIDTH)
                    .map(|i| bf16(embeddings, token as usize * WIDTH + i))
                    .collect::<Vec<_>>();
                for (layer, cache) in caches.iter_mut().enumerate() {
                    let prefix = format!("model.layers.{layer}");
                    let bf = |suffix, shape| checkpoint.bf16(&format!("{prefix}.{suffix}"), shape);
                    let n = norm(&x, bf("input_layernorm.weight", &[WIDTH])?);
                    let linear = |name: &str, rows: usize, x: &[f32], dot| -> Result<_> {
                        let w = checkpoint
                            .bf16(&format!("{prefix}.{name}.weight"), &[rows, x.len()])?;
                        let b = checkpoint.bf16(&format!("{prefix}.{name}.bias"), &[rows])?;
                        Ok(dense(dot, w, Some(b), x))
                    };
                    let mut q = linear("self_attn.q_proj", QUERY, &n, dense_dot)?;
                    let mut k = linear("self_attn.k_proj", KV, &n, dense_dot)?;
                    let v = linear("self_attn.v_proj", KV, &n, dense_dot)?;
                    rotate(&mut q, position, frequency);
                    rotate(&mut k, position, frequency);
                    cache.keys.extend(k);
                    cache.values.extend(v);
                    let att =
                        attention(&q, cache, bf("self_attn.sinks", &[HEADS])?, layer % 2 == 0);
                    let out = linear("self_attn.o_proj", WIDTH, &att, out_dot)?;
                    for (x, y) in x.iter_mut().zip(out) {
                        *x += y;
                    }
                    let n = norm(&x, bf("post_attention_layernorm.weight", &[WIDTH])?);
                    let scores = linear("mlp.router", EXPERTS, &n, dense_dot)?;
                    let mut order: Vec<_> = (0..EXPERTS).collect();
                    order
                        .sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                    let top = &order[..4];
                    let denom = top
                        .iter()
                        .map(|&e| (scores[e] - scores[top[0]]).exp())
                        .sum::<f32>();
                    let mut moe = vec![0.; WIDTH];
                    for &id in top {
                        let gate = expert(
                            mx_dot,
                            &checkpoint.expert(layer, id, Projection::GateUp)?,
                            &n,
                        );
                        let hidden: Vec<_> = gate
                            .chunks_exact(2)
                            .map(|v| {
                                let g = v[0].min(7.);
                                g / (1. + (-1.702 * g).exp()) * (1. + v[1].clamp(-7., 7.))
                            })
                            .collect();
                        let down = expert(
                            mx_dot,
                            &checkpoint.expert(layer, id, Projection::Down)?,
                            &hidden,
                        );
                        let p = (scores[id] - scores[top[0]]).exp() / denom;
                        for (dst, value) in moe.iter_mut().zip(down) {
                            *dst = value.mul_add(p, *dst);
                        }
                    }
                    for (x, y) in x.iter_mut().zip(moe) {
                        *x += y;
                    }
                }
                last = x;
            }
            let x = norm(&last, checkpoint.bf16("model.norm.weight", &[WIDTH])?);
            Ok(dense(
                dense_dot,
                checkpoint.bf16("lm_head.weight", &[VOCAB, WIDTH])?,
                None,
                &x,
            ))
        })?;
        self.position += tokens.len();
        Ok(result)
    }
}
