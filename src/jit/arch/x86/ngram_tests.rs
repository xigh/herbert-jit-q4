//! Qwen4's emitted n-gram gather (`execution/ngram.rs`) against the host's (`jit::qwen4::Ngram`,
//! `jit::ngramq`): the rows hashed (`Ngram::rows`) on random token streams and histories, the
//! records dequantised (`Table::dequant_bf16`) bit for bit (zero blocks, subnormal and negative f16
//! scales), and the whole PLE input of blocks of several sizes (`Ngram::feed_rows`), the history
//! after each block (`Ngram::context`).
use super::execution::ngram;
use crate::jit::execution::abi::{Qwen4NgramCall, Qwen4NgramCodec, Qwen4NgramSpec};
use crate::jit::ngramq::{Codec, Table};
use crate::jit::qwen4::{layer_multipliers, Ngram};
use std::sync::Arc;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn exec(bytes: &[u8]) -> memmap2::Mmap {
    crate::jit::arch::map_exec(bytes.len(), |m| m.copy_from_slice(bytes)).unwrap()
}

fn have_isa() -> bool {
    crate::core::isa::feature("avx2") && crate::core::isa::feature("f16c")
}

type Gather = unsafe extern "sysv64" fn(*const Qwen4NgramCall, usize);
type Advance = unsafe extern "sysv64" fn(*const Qwen4NgramCall);

/// A read-only anonymous mapping holding `bytes`.
fn mapping(bytes: &[u8]) -> Arc<memmap2::Mmap> {
    let mut m = memmap2::MmapMut::map_anon(bytes.len().max(1)).unwrap();
    m[..bytes.len()].copy_from_slice(bytes);
    Arc::new(m.make_read_only().unwrap())
}

/// Random records of `codec`; the f16 scales drawn among zero, subnormal, negative, small and
/// ordinary ones.
fn records(codec: Codec, dim: usize, rows: usize, g: &mut Lcg) -> Vec<u8> {
    let rb = codec.record_bytes(dim);
    let scales = match codec {
        Codec::Q4 { block } => dim / block,
        Codec::Int8 => 1,
        _ => unreachable!(),
    };
    let mut out = vec![0u8; rows * rb];
    for rec in out.chunks_exact_mut(rb) {
        for b in rec.iter_mut() {
            *b = g.next() as u8;
        }
        for k in 0..scales {
            let h: u16 = match g.next() % 8 {
                0 => 0,
                1 => 0x8000,
                2 => (g.next() % 0x3ff) as u16 + 1,
                3 => 0x8000 | ((g.next() % 0x3ff) as u16 + 1),
                4 => 0x0400 | (g.next() % 0x3ff) as u16,
                5 => 0x7bff,
                _ => (g.next() % 0x7c00) as u16 | ((g.next() % 2) as u16) << 15,
            };
            // A finite scale (the encoder writes no inf/NaN).
            let h = if h & 0x7c00 == 0x7c00 { h & 0x83ff } else { h };
            rec[2 * k..2 * k + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    out
}

struct Case {
    spec: Qwen4NgramSpec,
    tables: Vec<Table>,
    map: Arc<memmap2::Mmap>,
}

/// `layers` tables of `rows` records each (one after the other in one mapping), heads of the
/// checkpoint's kind.
fn case(
    codec: Codec,
    dim: usize,
    ngram: usize,
    hpn: usize,
    layers: usize,
    eos: u32,
    sizes: &[i64],
    g: &mut Lcg,
) -> Case {
    case_with(codec, dim, ngram, hpn, layers, eos, sizes, g, true)
}

/// [`case`], the records written only when `fill` (the hash alone reads none).
#[allow(clippy::too_many_arguments)]
fn case_with(
    codec: Codec,
    dim: usize,
    ngram: usize,
    hpn: usize,
    layers: usize,
    eos: u32,
    sizes: &[i64],
    g: &mut Lcg,
    fill: bool,
) -> Case {
    let heads = (ngram - 1) * hpn;
    assert_eq!(sizes.len(), heads);
    let offsets: Vec<i64> = sizes
        .iter()
        .scan(0i64, |a, &s| {
            let o = *a;
            *a += s;
            Some(o)
        })
        .collect();
    let rows = sizes.iter().sum::<i64>() as usize;
    let rb = codec.record_bytes(dim);
    let mut bytes = Vec::new();
    let mut tables = Vec::new();
    for l in 0..layers {
        // Pad between tables (the file's alignment), the table's records at `offset`.
        bytes.extend(std::iter::repeat_n(0xAAu8, 64 + 8 * l));
        let offset = bytes.len();
        if fill {
            bytes.extend(records(codec, dim, rows, g));
        }
        let mult = layer_multipliers(248_320, ngram, l as u64, 1234);
        tables.push(Table {
            layer: l,
            ple_index: l,
            rows,
            dim,
            offset,
            fingerprint: String::new(),
            mult,
            sizes: sizes.to_vec(),
            offsets: offsets.clone(),
            codec,
            book: Vec::new(),
        });
    }
    let _ = rb;
    let c = match codec {
        Codec::Q4 { block } => Qwen4NgramCodec::Q4 { block },
        Codec::Int8 => Qwen4NgramCodec::Int8,
        _ => unreachable!(),
    };
    Case {
        spec: Qwen4NgramSpec {
            ngram,
            heads_per_ngram: hpn,
            layers,
            dim,
            codec: c,
            eos,
            rows_only: false,
        },
        tables,
        map: mapping(&bytes),
    }
}

impl Case {
    fn descriptors(&self, outs: &[u64]) -> Vec<u64> {
        let mut d = Vec::new();
        for (t, &o) in self.tables.iter().zip(outs) {
            d.push(self.map.as_ptr() as u64 + t.offset as u64);
            d.push(o);
            d.extend(t.mult.iter().map(|&v| v as u64));
            d.extend(t.sizes.iter().map(|&v| v as u64));
            d.extend(t.offsets.iter().map(|&v| v as u64));
        }
        assert_eq!(d.len(), self.spec.layer_words() * self.spec.layers);
        d
    }
}

/// A token stream: ordinary ids, some eos, some repeated.
fn stream(len: usize, eos: u32, g: &mut Lcg) -> Vec<u32> {
    (0..len)
        .map(|_| match g.next() % 10 {
            0 | 1 => eos,
            2 => (g.next() % 8) as u32,
            _ => (g.next() % 248_320) as u32,
        })
        .collect()
}

/// The block sizes a stream is cut into.
fn blocks(total: usize, g: &mut Lcg) -> Vec<usize> {
    let mut v = Vec::new();
    let mut left = total;
    for b in [1usize, 2, 3, 5, 9, 1, 1, 17]
        .into_iter()
        .chain(std::iter::repeat_with(|| 1 + (g.next() % 40) as usize))
    {
        if left == 0 {
            break;
        }
        let b = b.min(left);
        v.push(b);
        left -= b;
    }
    v
}

/// Runs the gather of a block then the advance, as the program does.
unsafe fn run_block(
    gather: Gather,
    advance: Advance,
    spec: &Qwen4NgramSpec,
    block: &[u32],
    hist: &mut [u64],
    layers: &[u64],
) {
    let cursor: *const u32 = block.as_ptr();
    let rows = block.len();
    let call = Qwen4NgramCall {
        cursor: &cursor,
        rows: &rows,
        hist: hist.as_mut_ptr(),
        layers: layers.as_ptr(),
    };
    let tasks = rows * spec.layers * spec.heads();
    // Out of order, as several participants would take them.
    let mut order: Vec<usize> = (0..tasks).collect();
    order.reverse();
    for t in order {
        unsafe { gather(&call, t) };
    }
    unsafe { advance(&call) };
}

/// The emitted hash gives `Ngram::rows`' rows on random histories (consistent or not) and streams
/// with eos, across blocks of 1 to 40 rows; the history after each block is `Ngram::context`'s.
#[test]
fn emitted_hash_matches_rows() {
    if !have_isa() {
        eprintln!("skipped: no AVX2/F16C");
        return;
    }
    let mut g = Lcg(7);
    for (ngram, hpn) in [(3usize, 8usize), (2, 4), (4, 2)] {
        let heads = (ngram - 1) * hpn;
        let sizes: Vec<i64> = (0..heads)
            .map(|_| 1 + (g.next() % 2_000_000) as i64)
            .collect();
        let c = case_with(
            Codec::Int8,
            16,
            ngram,
            hpn,
            2,
            2,
            &sizes,
            &mut Lcg(1),
            false,
        );
        let mut spec = c.spec;
        spec.rows_only = true;
        let gk = exec(&ngram::gather(spec).unwrap().bytes);
        let ak = exec(&ngram::advance(spec).unwrap().bytes);
        let gather: Gather = unsafe { std::mem::transmute(gk.as_ptr()) };
        let advance: Advance = unsafe { std::mem::transmute(ak.as_ptr()) };
        for trial in 0..40 {
            let mut hosts: Vec<Ngram> = c
                .tables
                .iter()
                .map(|t| Ngram::for_test(c.map.clone(), t.clone(), ngram, hpn, 2))
                .collect();
            // A random starting history (seg possibly inconsistent with prev: the kernel reads it
            // as the host does).
            let prev: Vec<u32> = (0..ngram - 1)
                .map(|_| {
                    if g.next() % 3 == 0 {
                        2
                    } else {
                        (g.next() % 248_320) as u32
                    }
                })
                .collect();
            let seg = (g.next() % 6) as usize;
            let mut hist: Vec<u64> = prev.iter().map(|&p| p as u64).chain([seg as u64]).collect();
            if trial > 0 {
                for h in &mut hosts {
                    h.set_context(&prev, seg);
                }
            } else {
                hist = vec![2; ngram - 1].into_iter().chain([0]).collect();
            }
            let tokens = stream(60 + (g.next() % 80) as usize, 2, &mut g);
            let mut at = 0;
            for b in blocks(tokens.len(), &mut g) {
                let block = &tokens[at..at + b];
                let mut outs: Vec<Vec<u64>> = (0..spec.layers)
                    .map(|_| vec![u64::MAX; b * heads])
                    .collect();
                let layers = c.descriptors(
                    &outs
                        .iter_mut()
                        .map(|o| o.as_mut_ptr() as u64)
                        .collect::<Vec<_>>(),
                );
                unsafe { run_block(gather, advance, &spec, block, &mut hist, &layers) };
                for (l, h) in hosts.iter_mut().enumerate() {
                    let mut want = Vec::new();
                    for &t in block {
                        want.extend(h.rows(t).into_iter().map(|r| r as u64));
                        h.advance(t);
                    }
                    assert_eq!(
                        outs[l], want,
                        "ngram {ngram} trial {trial} block at {at} layer {l}"
                    );
                    let (p, s) = h.context();
                    let got: Vec<u64> = p.iter().map(|&x| x as u64).chain([s as u64]).collect();
                    assert_eq!(hist, got, "history after the block at {at}");
                }
                at += b;
            }
        }
    }
}

/// Every record of the table read through the gather (sizes of 1, offsets on the record) is
/// `Table::dequant_bf16`'s, bit for bit: q4b32, q4b16 and int8, with zero, negative and subnormal
/// f16 scales.
#[test]
fn emitted_dequant_is_bit_exact() {
    if !have_isa() {
        eprintln!("skipped: no AVX2/F16C");
        return;
    }
    let mut g = Lcg(11);
    for (codec, dim) in [
        (Codec::Q4 { block: 32 }, 128usize),
        (Codec::Q4 { block: 16 }, 128),
        (Codec::Q4 { block: 128 }, 128),
        (Codec::Int8, 128),
        (Codec::Int8, 64),
        (Codec::Q4 { block: 32 }, 64),
    ] {
        let (ngram, hpn) = (3usize, 8usize);
        let heads = (ngram - 1) * hpn;
        let records_n = 4096usize;
        let mut c = case(
            codec,
            dim,
            ngram,
            hpn,
            1,
            2,
            &vec![records_n as i64 / heads as i64; heads],
            &mut g,
        );
        let gk = exec(&ngram::gather(c.spec).unwrap().bytes);
        let ak = exec(&ngram::advance(c.spec).unwrap().bytes);
        let gather: Gather = unsafe { std::mem::transmute(gk.as_ptr()) };
        let advance: Advance = unsafe { std::mem::transmute(ak.as_ptr()) };
        let t0 = c.tables[0].clone();
        let file: &[u8] = &c.map[..];
        for first in (0..records_n).step_by(heads) {
            // Head h reads record first + h whatever the token.
            c.tables[0].sizes = vec![1; heads];
            c.tables[0].offsets = (0..heads as i64).map(|h| first as i64 + h).collect();
            let mut out = vec![0xDEADu16; heads * dim];
            let layers = c.descriptors(&[out.as_mut_ptr() as u64]);
            let mut hist = vec![2u64, 2, 0];
            unsafe {
                run_block(
                    gather,
                    advance,
                    &c.spec,
                    &[(g.next() % 1000) as u32],
                    &mut hist,
                    &layers,
                )
            };
            for h in 0..heads {
                let mut want = vec![0u16; dim];
                t0.dequant_bf16(t0.record(file, first + h), &mut want);
                assert_eq!(
                    &out[h * dim..(h + 1) * dim],
                    &want[..],
                    "{codec:?} dim {dim} record {}",
                    first + h
                );
            }
        }
    }
}

/// The whole PLE input of each block (two layers) is `Ngram::feed_rows`' of the same tokens, the
/// history after it `Ngram::context`'s: q4b32 and int8 rows of 128, the checkpoint's 16 heads.
#[test]
fn emitted_block_matches_feed_rows() {
    if !have_isa() {
        eprintln!("skipped: no AVX2/F16C");
        return;
    }
    let mut g = Lcg(23);
    for codec in [Codec::Q4 { block: 32 }, Codec::Int8] {
        let (ngram, hpn, dim) = (3usize, 8usize, 128usize);
        let heads = (ngram - 1) * hpn;
        let sizes: Vec<i64> = (0..heads).map(|_| 200 + (g.next() % 900) as i64).collect();
        let c = case(codec, dim, ngram, hpn, 2, 248_044, &sizes, &mut g);
        let gk = exec(&ngram::gather(c.spec).unwrap().bytes);
        let ak = exec(&ngram::advance(c.spec).unwrap().bytes);
        let gather: Gather = unsafe { std::mem::transmute(gk.as_ptr()) };
        let advance: Advance = unsafe { std::mem::transmute(ak.as_ptr()) };
        let mut hosts: Vec<Ngram> = c
            .tables
            .iter()
            .map(|t| Ngram::for_test(c.map.clone(), t.clone(), ngram, hpn, 248_044))
            .collect();
        let mut hist = vec![248_044u64, 248_044, 0];
        let tokens = stream(700, 248_044, &mut g);
        let mut at = 0;
        for b in blocks(tokens.len(), &mut g) {
            let block = &tokens[at..at + b];
            let mut outs: Vec<Vec<u16>> =
                (0..2).map(|_| vec![0x5555u16; b * heads * dim]).collect();
            let layers = c.descriptors(
                &outs
                    .iter_mut()
                    .map(|o| o.as_mut_ptr() as u64)
                    .collect::<Vec<_>>(),
            );
            unsafe { run_block(gather, advance, &c.spec, block, &mut hist, &layers) };
            for (l, h) in hosts.iter_mut().enumerate() {
                let mut want = vec![0u16; b * heads * dim];
                h.feed_rows(block, &mut want, 3);
                assert_eq!(outs[l], want, "{codec:?} block at {at} layer {l}");
                let (p, s) = h.context();
                let got: Vec<u64> = p.iter().map(|&x| x as u64).chain([s as u64]).collect();
                assert_eq!(hist, got);
            }
            at += b;
        }
    }
}
