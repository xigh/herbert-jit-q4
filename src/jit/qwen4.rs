//! Qwen4's n-gram embedding on the host (`Qwen4MoeTextNGramEmbedding`): per token, the rows its
//! n-grams hash to, gathered from the checkpoint's shards in place (mapped: 41 GB, of which a token
//! reads `heads` rows of `dim` bf16) into the buffer the PLE projection reads
//! (`schedule/qwen4.rs`). Integer hashing and a copy of a few rows: the rest of the PLE is emitted.
//!
//! The hashes are transformers': for the order `n` (2..=ngram) and its `heads_per_ngram` heads,
//! `(t₀·m₀ ⊕ t₁·m₁ [⊕ t₂·m₂]) mod size_head + offset_head`, `tₖ` the token `k` steps back in the
//! current segment, else `eos` (a segment starts after each `eos`, and the history before the first
//! token is `eos`); `m`, the sizes and the offsets are the checkpoint's (`layer_multipliers`,
//! `ngram_heads_vocab_sizes`, `ngram_heads_offsets`, int64).
//!
//! The rows come from the checkpoint's bf16 shards, or from its int8 table (`ngram_int8.bin`,
//! `jit/ngram8.rs`, written by `herbert-qwen4-ngram8`: 20.8 GB instead of 41) or a table below int8
//! (`jit/ngramq.rs`, written by `herbert-qwen4-ngramq`: 4 bits per value, or vector-quantised),
//! turned back into bf16 on the host as they are copied ([`open_tables`], `--tune ple.ngram`; a
//! path is read as either kind of file, by its first bytes).

use crate::core::config::Qwen4Config;
use crate::core::error::{HerbertError, Result};
use crate::jit::{ngram8, ngramq};
use memmap2::Mmap;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(SPLITMIX_GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

/// transformers' `_build_layer_multipliers`: checked against the checkpoint's.
pub fn layer_multipliers(vocab: u64, ngram: usize, ple_index: u64, seed: u64) -> Vec<i64> {
    let max_long = (1u64 << 63) - 1;
    let half = (max_long / vocab.max(1) / 2).max(1);
    let base = seed.wrapping_add(10007u64.wrapping_mul(ple_index));
    (0..ngram as u64)
        .map(|i| {
            (2 * (splitmix64(base.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i + 1))) % half) + 1)
                as i64
        })
        .collect()
}

/// The n-gram rows of one PLE layer, read from the checkpoint's shards in place, and the token
/// history they hash.
pub struct Ngram {
    maps: Vec<Mmap>,
    /// Per shard: (mapping, byte offset of its first row), in row order.
    shards: Vec<(usize, usize)>,
    starts: Vec<usize>,
    dim: usize,
    mult: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
    heads_per_ngram: usize,
    ngram: usize,
    eos: u32,
    /// The last tokens fed (`prev[0]` the latest) and how many of the current segment precede the
    /// next token.
    prev: Vec<u32>,
    seg: usize,
    /// The int8 table's mapping and this layer's table in it, the rows read from there (`maps`,
    /// `shards` and `starts` then empty).
    int8: Option<(Arc<Mmap>, ngramq::Table)>,
    /// The int8 file, read by `pread` instead of the mapping under `Knobs::ple_pread` (no page
    /// fault on the mapping).
    int8_file: Option<Arc<std::fs::File>>,
}

/// The n-gram tables of `q`'s PLE layers, from where `setting` (`--tune ple.ngram`) says:
/// `""`/`auto`, the Q4 file of the model's directory (`ngram_q4b32.bin`), else its int8 file
/// (`ngram_int8.bin`), the first that is there and was written from this checkpoint, else the bf16
/// shards (a file that does not match is said and left aside); `bf16`, the shards; `int8` or a
/// path, that file, an error when it is missing or does not match. The file's rows open no shard of
/// n-gram rows. The file used is said.
pub fn open_tables(dir: &Path, q: &Qwen4Config, vocab: usize, setting: &str) -> Result<Vec<Ngram>> {
    let bf16 = || {
        q.ple_layers
            .iter()
            .enumerate()
            .map(|(i, &l)| Ngram::open(dir, q, l, i, vocab))
            .collect::<Result<Vec<_>>>()
    };
    let files = ngram8::Want::parse(setting, dir).files(dir);
    if files.is_empty() {
        eprintln!(
            "[qwen4] n-gram rows: bf16, from the checkpoint's shards (ple.ngram={setting}{})",
            if setting.is_empty() || setting == "auto" {
                ", no ngram_q4b32.bin nor ngram_int8.bin in the model's directory"
            } else {
                ""
            }
        );
        return bf16();
    }
    for (path, demanded) in files {
        let tried = (|| -> std::result::Result<Vec<Ngram>, String> {
            let f = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            // SAFETY: read-only mapping of a file written once, by rename.
            let map =
                Arc::new(unsafe { Mmap::map(&f) }.map_err(|e| format!("{}: {e}", path.display()))?);
            let file = Arc::new(
                f.try_clone()
                    .map_err(|e| format!("{}: {e}", path.display()))?,
            );
            let tables = ngramq::parse_any(&map).map_err(|e| format!("{}: {e}", path.display()))?;
            q.ple_layers
                .iter()
                .enumerate()
                .map(|(i, &l)| {
                    let src = ngram8::Source::read(dir, l, i)?;
                    let t = ngramq::table_for(&tables, &src)
                        .map_err(|e| format!("{}: {e}", path.display()))?
                        .clone();
                    let mut n = Ngram::from_int8(q, src, map.clone(), t, vocab)?;
                    n.int8_file = Some(file.clone());
                    Ok(n)
                })
                .collect()
        })();
        match tried {
            Ok(tables) => {
                let real = std::fs::canonicalize(&path).ok().filter(|r| r != &path).map_or(String::new(), |r| format!(" → {}", r.display()));
                eprintln!("[qwen4] n-gram rows: {}, from {}{real} ({} bytes mapped, ple.ngram={})", tables.first().and_then(|t| t.int8.as_ref()).map_or("?".to_string(), |m| m.1.codec.name()), path.display(), tables.first().and_then(|t| t.int8.as_ref()).map_or(0, |m| m.0.len()), if setting.is_empty() { "auto" } else { setting });
                return Ok(tables);
            }
            Err(e) if demanded => return Err(HerbertError::ModelLoad(format!("ple.ngram: {e}"))),
            Err(e) => eprintln!("[qwen4] n-gram rows: {e}; left aside (rewrite the table with herbert-qwen4-ngramq or herbert-qwen4-ngram8)"),
        }
    }
    eprintln!("[qwen4] n-gram rows: bf16, from the checkpoint's shards (no table of the model's directory matches)");
    bf16()
}

impl Ngram {
    /// The rows of `src`'s layer from table `t` of the int8 file `map`.
    fn from_int8(
        q: &Qwen4Config,
        src: ngram8::Source,
        map: Arc<Mmap>,
        t: ngramq::Table,
        vocab: usize,
    ) -> std::result::Result<Ngram, String> {
        let heads = (q.ngram - 1) * q.heads_per_ngram;
        let layer = src.layer;
        if src.mult.len() != q.ngram
            || src.sizes.len() != heads
            || src.offsets.len() != heads
            || src.sizes.iter().any(|&s| s <= 0)
            || src.offsets.iter().any(|&o| o < 0)
        {
            return Err(format!("PLE of layer {layer}: {} multipliers, {} sizes, {} offsets (expected {}, {heads}, {heads})", src.mult.len(), src.sizes.len(), src.offsets.len(), q.ngram));
        }
        if t.dim * heads != q.ple_dim {
            return Err(format!(
                "PLE of layer {layer}: rows of {} × {heads} heads ≠ ple_embed_dim {}",
                t.dim, q.ple_dim
            ));
        }
        let ours = layer_multipliers(vocab as u64, q.ngram, src.ple_index as u64, 1234);
        if ours != src.mult {
            eprintln!("[qwen4] PLE of layer {layer}: the checkpoint's multipliers {:?} differ from the seed 1234's {ours:?}: the checkpoint's are used", src.mult);
        }
        eprintln!("[qwen4] PLE of layer {layer}: {} table ({} bytes a row), {} rows of {}, {heads} heads, multipliers {:?}", t.codec.name(), t.record_bytes(), t.rows, t.dim, src.mult);
        Ok(Ngram {
            maps: Vec::new(),
            shards: Vec::new(),
            starts: Vec::new(),
            dim: t.dim,
            mult: src.mult,
            sizes: src.sizes,
            offsets: src.offsets,
            heads_per_ngram: q.heads_per_ngram,
            ngram: q.ngram,
            eos: q.eos,
            prev: vec![q.eos; q.ngram - 1],
            seg: 0,
            int8: Some((map, t)),
            int8_file: None,
        })
    }

    /// The tables of layer `layer` (its `ple_index`-th PLE layer).
    pub fn open(
        dir: &Path,
        q: &Qwen4Config,
        layer: usize,
        ple_index: usize,
        vocab: usize,
    ) -> Result<Ngram> {
        #[derive(serde::Deserialize)]
        struct Index {
            weight_map: HashMap<String, String>,
        }
        let index: Index =
            serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
        let infix = format!("layers.{layer}.ple.ple_embedding.");
        let find = |suffix: &str| -> Result<(String, String)> {
            index
                .weight_map
                .iter()
                .find(|(k, _)| k.contains(&infix) && k.ends_with(&format!("{infix}{suffix}")))
                .map(|(k, f)| (k.clone(), f.clone()))
                .ok_or_else(|| {
                    HerbertError::ModelLoad(format!(
                        "PLE of layer {layer}: no {infix}{suffix} in the index"
                    ))
                })
        };
        let mut maps: Vec<Mmap> = Vec::new();
        let mut file_map: HashMap<String, usize> = HashMap::new();
        let mut map_of = |file: &str, maps: &mut Vec<Mmap>| -> Result<usize> {
            if let Some(&m) = file_map.get(file) {
                return Ok(m);
            }
            let f = std::fs::File::open(dir.join(file))
                .map_err(|e| HerbertError::ModelLoad(format!("{file}: {e}")))?;
            // SAFETY: read-only mapping of a checkpoint file nobody modifies meanwhile.
            let map = unsafe { Mmap::map(&f) }
                .map_err(|e| HerbertError::ModelLoad(format!("{file}: {e}")))?;
            maps.push(map);
            file_map.insert(file.to_string(), maps.len() - 1);
            Ok(maps.len() - 1)
        };
        let mut i64s = |suffix: &str, maps: &mut Vec<Mmap>| -> Result<Vec<i64>> {
            let (name, file) = find(suffix)?;
            let m = map_of(&file, maps)?;
            let st = safetensors::SafeTensors::deserialize(&maps[m][..])
                .map_err(|e| HerbertError::ModelLoad(format!("{file}: {e}")))?;
            let view = st
                .tensor(&name)
                .map_err(|e| HerbertError::ModelLoad(format!("{name}: {e}")))?;
            if view.dtype() != safetensors::Dtype::I64 {
                return Err(HerbertError::ModelLoad(format!(
                    "{name}: {:?}, int64 expected",
                    view.dtype()
                )));
            }
            Ok(view
                .data()
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().expect("8 bytes")))
                .collect())
        };
        let mult = i64s("layer_multipliers", &mut maps)?;
        let sizes = i64s("ngram_heads_vocab_sizes", &mut maps)?;
        let offsets = i64s("ngram_heads_offsets", &mut maps)?;
        let heads = (q.ngram - 1) * q.heads_per_ngram;
        if mult.len() != q.ngram
            || sizes.len() != heads
            || offsets.len() != heads
            || sizes.iter().any(|&s| s <= 0)
        {
            return Err(HerbertError::ModelLoad(format!("PLE of layer {layer}: {} multipliers, {} sizes, {} offsets (expected {}, {heads}, {heads})", mult.len(), sizes.len(), offsets.len(), q.ngram)));
        }
        let ours = layer_multipliers(vocab as u64, q.ngram, ple_index as u64, 1234);
        if ours != mult {
            eprintln!("[qwen4] PLE of layer {layer}: the checkpoint's multipliers {mult:?} differ from the seed 1234's {ours:?}: the checkpoint's are used");
        }
        // The shards: `…{infix}ngram_embedding.shard_{i}.weight`, numbered from 0.
        let prefix = format!("{infix}ngram_embedding.shard_");
        let mut names: Vec<(usize, String, String)> = index
            .weight_map
            .iter()
            .filter_map(|(k, f)| {
                let at = k.find(&prefix)?;
                Some((
                    k[at + prefix.len()..]
                        .strip_suffix(".weight")?
                        .parse()
                        .ok()?,
                    k.clone(),
                    f.clone(),
                ))
            })
            .collect();
        names.sort();
        if names.is_empty() || names.iter().enumerate().any(|(i, n)| n.0 != i) {
            return Err(HerbertError::ModelLoad(format!(
                "PLE of layer {layer}: the n-gram shards are missing or not numbered 0.."
            )));
        }
        let (mut shards, mut starts, mut dim, mut total) = (Vec::new(), Vec::new(), 0usize, 0usize);
        for (_, name, file) in &names {
            let m = map_of(file, &mut maps)?;
            let st = safetensors::SafeTensors::deserialize(&maps[m][..])
                .map_err(|e| HerbertError::ModelLoad(format!("{file}: {e}")))?;
            let view = st
                .tensor(name)
                .map_err(|e| HerbertError::ModelLoad(format!("{name}: {e}")))?;
            let shape = view.shape().to_vec();
            if view.dtype() != safetensors::Dtype::BF16
                || shape.len() != 2
                || (dim != 0 && shape[1] != dim)
            {
                return Err(HerbertError::ModelLoad(format!(
                    "{name}: {:?} {shape:?}, bf16 rows of one width expected",
                    view.dtype()
                )));
            }
            dim = shape[1];
            let off = view.data().as_ptr() as usize - maps[m].as_ptr() as usize;
            starts.push(total);
            shards.push((m, off));
            total += shape[0];
        }
        if dim * heads != q.ple_dim {
            return Err(HerbertError::ModelLoad(format!(
                "PLE of layer {layer}: rows of {dim} × {heads} heads ≠ ple_embed_dim {}",
                q.ple_dim
            )));
        }
        let last = offsets[heads - 1] + sizes[heads - 1];
        if last < 0 || last as usize > total || offsets.iter().any(|&o| o < 0) {
            return Err(HerbertError::ModelLoad(format!(
                "PLE of layer {layer}: the heads reach row {last}, the shards hold {total}"
            )));
        }
        eprintln!("[qwen4] PLE of layer {layer}: {} shards, {total} rows of {dim}, {heads} heads, multipliers {mult:?}", shards.len());
        Ok(Ngram {
            maps,
            shards,
            starts,
            dim,
            mult,
            sizes,
            offsets,
            heads_per_ngram: q.heads_per_ngram,
            ngram: q.ngram,
            eos: q.eos,
            prev: vec![q.eos; q.ngram - 1],
            seg: 0,
            int8: None,
            int8_file: None,
        })
    }

    /// The bf16 values a token writes: `heads × dim`.
    pub fn width(&self) -> usize {
        self.sizes.len() * self.dim
    }

    /// A new conversation: the history is `eos`.
    pub fn reset(&mut self) {
        self.prev.iter_mut().for_each(|p| *p = self.eos);
        self.seg = 0;
    }

    /// The history, for a snapshot of the state: `(prev, seg)`.
    pub fn context(&self) -> (Vec<u32>, usize) {
        (self.prev.clone(), self.seg)
    }

    /// The history of [`Self::context`] put back (no allocation once `prev` has its length).
    pub fn set_context(&mut self, prev: &[u32], seg: usize) {
        self.prev.copy_from_slice(prev);
        self.seg = seg;
    }

    /// The global rows of `token` given the history, in the order transformers concatenates them
    /// (order 2's heads, then 3's).
    pub fn rows(&self, token: u32) -> Vec<usize> {
        let t: Vec<i64> = (0..self.ngram).map(|k| if k == 0 { token } else if self.seg >= k { self.prev[k - 1] } else { self.eos } as i64).collect();
        let mut rows = Vec::with_capacity(self.sizes.len());
        for n in 2..=self.ngram {
            let mut mixed = t[0].wrapping_mul(self.mult[0]);
            for (p, tp) in t.iter().enumerate().take(n).skip(1) {
                mixed ^= tp.wrapping_mul(self.mult[p]);
            }
            for hh in 0..self.heads_per_ngram {
                let head = (n - 2) * self.heads_per_ngram + hh;
                rows.push((mixed.rem_euclid(self.sizes[head]) + self.offsets[head]) as usize);
            }
        }
        rows
    }

    /// What the emitted gather reads of this layer (`arch::x86::execution::ngram`,
    /// `Knobs::ple_jit`): the mapping of a table file and its table, when the rows come from
    /// one (`None` on the bf16 shards).
    pub(crate) fn jit_table(&self) -> Option<(&Arc<Mmap>, &ngramq::Table)> {
        self.int8.as_ref().map(|(m, t)| (m, t))
    }

    /// The table file, opened (`ple.read=ram` reads it whole at load).
    pub(crate) fn table_file(&self) -> Option<&Arc<std::fs::File>> {
        self.int8_file.as_ref()
    }

    /// The checkpoint's hashing constants: `(multipliers, sizes, offsets)`.
    pub(crate) fn hash_constants(&self) -> (&[i64], &[i64], &[i64]) {
        (&self.mult, &self.sizes, &self.offsets)
    }

    /// `(ngram, heads_per_ngram, eos)`.
    pub(crate) fn geometry(&self) -> (usize, usize, u32) {
        (self.ngram, self.heads_per_ngram, self.eos)
    }

    /// The embeddings of `tokens` in order (`width()` bf16 each, row `i` at `out[i · width()..]`),
    /// the history taken along: the rows hashed in order on this thread, then copied by
    /// `threads` threads. The rows are read from the mapped shards, mostly not resident on the
    /// full model (41 GB): page faults on a disk, which several threads overlap. Same bytes as
    /// [`Self::feed`] token after token.
    pub fn feed_rows(&mut self, tokens: &[u32], out: &mut [u16], threads: usize) {
        let width = self.width();
        assert!(
            out.len() >= tokens.len() * width,
            "qwen4_moe: PLE input shorter than the block"
        );
        let mut all: Vec<usize> = Vec::with_capacity(tokens.len() * self.sizes.len());
        for &token in tokens {
            all.extend(self.rows(token));
            self.advance(token);
        }
        let threads = threads.clamp(1, all.len().max(1));
        let per = all.len().div_ceil(threads);
        let this = &*self;
        let dim = this.dim;
        std::thread::scope(|scope| {
            for (rows, out) in all
                .chunks(per)
                .zip(out[..all.len() * dim].chunks_mut(per * dim))
            {
                scope.spawn(move || {
                    for (i, &r) in rows.iter().enumerate() {
                        this.copy_row(r, &mut out[i * dim..(i + 1) * dim]);
                    }
                });
            }
        });
    }

    /// The rows `tokens` will read once the history has taken the tokens before them (those fed
    /// until now): asked of the kernel ahead (`MADV_WILLNEED`, asynchronous), so that the next
    /// block's copy finds them in memory. The history is not changed. Nothing off Unix.
    pub fn will_need(&self, tokens: &[u32]) {
        #[cfg(unix)]
        {
            let mut ahead = Ngram {
                maps: Vec::new(),
                shards: Vec::new(),
                starts: Vec::new(),
                dim: self.dim,
                mult: self.mult.clone(),
                sizes: self.sizes.clone(),
                offsets: self.offsets.clone(),
                heads_per_ngram: self.heads_per_ngram,
                ngram: self.ngram,
                eos: self.eos,
                prev: self.prev.clone(),
                seg: self.seg,
                int8: None,
                int8_file: None,
            };
            // The int8 table: the rows hashed here, the hints (one `madvise` each) on a thread of
            // their own, so that the block after the next does not wait for them (they
            // cost ≈ 5 ms a block of 256 rows on a Ryzen 9 9900X).
            if let Some((map, t)) = &self.int8 {
                let mut at = Vec::with_capacity(tokens.len() * self.sizes.len());
                for &token in tokens {
                    at.extend(
                        ahead
                            .rows(token)
                            .into_iter()
                            .map(|r| t.offset + r * t.record_bytes()),
                    );
                    ahead.advance(token);
                }
                let (map, bytes) = (Arc::clone(map), t.record_bytes());
                std::thread::spawn(move || {
                    for a in at {
                        let _ = map.advise_range(memmap2::Advice::WillNeed, a, bytes);
                    }
                });
                return;
            }
            for &token in tokens {
                for r in ahead.rows(token) {
                    if let Some((map, t)) = &self.int8 {
                        let _ = map.advise_range(
                            memmap2::Advice::WillNeed,
                            t.offset + r * t.record_bytes(),
                            t.record_bytes(),
                        );
                        continue;
                    }
                    let s = self.starts.partition_point(|&st| st <= r) - 1;
                    let (m, off) = self.shards[s];
                    let at = off + (r - self.starts[s]) * self.dim * 2;
                    // A hint: its failure changes nothing but the time.
                    let _ = self.maps[m].advise_range(memmap2::Advice::WillNeed, at, self.dim * 2);
                }
                ahead.advance(token);
            }
        }
        #[cfg(not(unix))]
        let _ = tokens;
    }

    /// Global row `r` into `out` (`dim` bf16).
    fn copy_row(&self, r: usize, out: &mut [u16]) {
        if let Some((map, t)) = &self.int8 {
            // `Knobs::ple_pread`: the record read into a buffer, the same bytes as the mapping's.
            #[cfg(unix)]
            if let (true, Some(file)) = (crate::jit::knobs::knobs().ple_pread, &self.int8_file) {
                use std::os::unix::fs::FileExt;
                let mut buf = [0u8; 1024];
                let n = t.record_bytes();
                if n <= buf.len()
                    && file
                        .read_exact_at(&mut buf[..n], (t.offset + r * n) as u64)
                        .is_ok()
                {
                    t.dequant_bf16(&buf[..n], out);
                    return;
                }
            }
            t.dequant_bf16(t.record(map, r), out);
            return;
        }
        let s = self.starts.partition_point(|&st| st <= r) - 1;
        let (m, off) = self.shards[s];
        let at = off + (r - self.starts[s]) * self.dim * 2;
        let src = &self.maps[m][at..at + self.dim * 2];
        for (j, b) in src.chunks_exact(2).enumerate() {
            out[j] = u16::from_le_bytes([b[0], b[1]]);
        }
    }

    /// A layer over the records of `t` in `map` (tests: no checkpoint).
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) fn for_test(
        map: Arc<Mmap>,
        t: ngramq::Table,
        ngram: usize,
        heads_per_ngram: usize,
        eos: u32,
    ) -> Ngram {
        Ngram {
            maps: Vec::new(),
            shards: Vec::new(),
            starts: Vec::new(),
            dim: t.dim,
            mult: t.mult.clone(),
            sizes: t.sizes.clone(),
            offsets: t.offsets.clone(),
            heads_per_ngram,
            ngram,
            eos,
            prev: vec![eos; ngram - 1],
            seg: 0,
            int8: Some((map, t)),
            int8_file: None,
        }
    }

    /// `token` into the history.
    pub(crate) fn advance(&mut self, token: u32) {
        for k in (1..self.prev.len()).rev() {
            self.prev[k] = self.prev[k - 1];
        }
        self.prev[0] = token;
        self.seg = if token == self.eos { 0 } else { self.seg + 1 };
    }

    /// Writes `token`'s embedding (`width()` bf16) into `out`, then takes `token` into the history.
    pub fn feed(&mut self, token: u32, out: &mut [u16]) {
        for (i, r) in self.rows(token).into_iter().enumerate() {
            if self.int8.is_some() {
                self.copy_row(r, &mut out[i * self.dim..(i + 1) * self.dim]);
                continue;
            }
            let s = self.starts.partition_point(|&st| st <= r) - 1;
            let (m, off) = self.shards[s];
            let at = off + (r - self.starts[s]) * self.dim * 2;
            let src = &self.maps[m][at..at + self.dim * 2];
            for (j, b) in src.chunks_exact(2).enumerate() {
                out[i * self.dim + j] = u16::from_le_bytes([b[0], b[1]]);
            }
        }
        for k in (1..self.prev.len()).rev() {
            self.prev[k] = self.prev[k - 1];
        }
        self.prev[0] = token;
        self.seg = if token == self.eos { 0 } else { self.seg + 1 };
    }
}

/// The bytes of the tensors the engine reads from a Qwen4 checkpoint (every tensor of its index but
/// the n-gram tables, the multi-token-prediction layer and the vision tower), from the shards'
/// headers: what the memory check weighs (the shards also hold the n-gram tables, 41 GB, and a
/// truncated checkpoint points at the whole model's shards).
pub fn loaded_bytes(dir: &Path) -> Result<u64> {
    #[derive(serde::Deserialize)]
    struct Index {
        weight_map: HashMap<String, String>,
    }
    let index: Index =
        serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
    let mut by_file: HashMap<&str, Vec<&str>> = HashMap::new();
    for (k, f) in &index.weight_map {
        if k.contains(".ngram_embedding.") || k.starts_with("mtp") || k.contains("visual") {
            continue;
        }
        by_file.entry(f.as_str()).or_default().push(k.as_str());
    }
    let mut total = 0u64;
    for (file, names) in by_file {
        let f = std::fs::File::open(dir.join(file))
            .map_err(|e| HerbertError::ModelLoad(format!("{file}: {e}")))?;
        // SAFETY: read-only mapping; only the header is read.
        let map = unsafe { Mmap::map(&f) }
            .map_err(|e| HerbertError::ModelLoad(format!("{file}: {e}")))?;
        let (_, meta) = safetensors::SafeTensors::read_metadata(&map[..])
            .map_err(|e| HerbertError::ModelLoad(format!("{file}: {e}")))?;
        let tensors = meta.tensors();
        for n in names {
            if let Some(info) = tensors.get(n) {
                total += (info.data_offsets.1 - info.data_offsets.0) as u64;
            }
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ngram8::tests::{checkpoint, temp};

    /// The model of `ngram8`'s test checkpoint: layer 1, n-grams of 3 with a head each (two heads
    /// of rows of 8).
    fn config() -> Qwen4Config {
        Qwen4Config {
            hc: 0,
            lowrank: 0,
            ple_layers: vec![1],
            ple_dim: 16,
            ple_conv: 0,
            ngram: 3,
            heads_per_ngram: 1,
            eos: 2,
            dn_gate_sigmoid: false,
            budget: 0,
            compress: 0,
            idx_heads: 0,
            idx_kv_heads: 0,
            idx_dim: 0,
        }
    }

    /// The int8 table gives each row as the quantised bf16 row reads back, by `feed` and by
    /// `feed_rows` alike; `auto` takes it when it is there, `bf16` gives the shards' rows as
    /// `Ngram::open`; once converted, the shards of rows alone may be gone.
    #[test]
    fn int8_rows_are_the_shards_rows_quantised() {
        let dir = temp("qwen4-jit");
        checkpoint(&dir, &[7, 5]);
        let q = config();
        let tokens = [5u32, 9, 2, 7, 7, 1, 30];
        let feed_all = |n: &mut Ngram| -> Vec<u16> {
            let mut out = vec![0u16; tokens.len() * 16];
            for (i, &t) in tokens.iter().enumerate() {
                n.feed(t, &mut out[i * 16..(i + 1) * 16]);
            }
            out
        };
        let mut bf = Ngram::open(&dir, &q, 1, 0, 50).unwrap();
        let want_bf16 = feed_all(&mut bf);
        let mut auto = open_tables(&dir, &q, 50, "").unwrap();
        assert!(auto[0].int8.is_none());
        assert_eq!(feed_all(&mut auto[0]), want_bf16);
        assert!(open_tables(&dir, &q, 50, "int8").is_err());
        let src = ngram8::Source::read(&dir, 1, 0).unwrap();
        ngram8::write(
            &dir,
            std::slice::from_ref(&src),
            &dir.join(ngram8::FILE_NAME),
            2,
            |_| {},
        )
        .unwrap();
        let mut forced = open_tables(&dir, &q, 50, "bf16").unwrap();
        assert_eq!(feed_all(&mut forced[0]), want_bf16);
        let want_int8: Vec<u16> = want_bf16
            .chunks(8)
            .flat_map(|row| {
                let mut rec = vec![0u8; 10];
                ngram8::quantize_row(row, &mut rec).unwrap();
                let mut back = vec![0u16; 8];
                ngram8::dequant_bf16(&rec, &mut back);
                back
            })
            .collect();
        assert_ne!(want_int8, want_bf16);
        // The shards of rows alone (`a.safetensors`) gone: the int8 table does without them.
        std::fs::rename(dir.join("a.safetensors"), dir.join("a.gone")).unwrap();
        let mut int8 = open_tables(&dir, &q, 50, "").unwrap();
        assert!(int8[0].int8.is_some());
        assert_eq!(feed_all(&mut int8[0]), want_int8);
        let mut rows = open_tables(&dir, &q, 50, "int8").unwrap();
        let mut out = vec![0u16; tokens.len() * 16];
        rows[0].feed_rows(&tokens, &mut out, 3);
        assert_eq!(out, want_int8);
        rows[0].will_need(&tokens);
        // Another checkpoint's table: auto falls back to the shards, a demand fails.
        std::fs::rename(dir.join("a.gone"), dir.join("a.safetensors")).unwrap();
        let other = temp("qwen4-jit-other");
        checkpoint(&other, &[6, 6]);
        std::fs::copy(dir.join(ngram8::FILE_NAME), other.join(ngram8::FILE_NAME)).unwrap();
        assert!(open_tables(&other, &q, 50, "").unwrap()[0].int8.is_none());
        assert!(open_tables(&other, &q, 50, "int8").is_err());
        assert!(open_tables(&dir, &q, 50, other.join("nowhere").to_str().unwrap()).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&other).unwrap();
    }
    /// A table below int8 named by its path: each row as `ngramq` reads its record back, by `feed`
    /// and `feed_rows`.
    #[test]
    fn quantised_rows_are_the_records_read_back() {
        let dir = temp("qwen4-jit-q");
        let rows = checkpoint(&dir, &[7, 5]);
        let q = config();
        let tokens = [5u32, 9, 2, 7, 7, 1, 30];
        let src = ngram8::Source::read(&dir, 1, 0).unwrap();
        for name in ["q4b4", "q4b8m", "l4b4", "vq2x2"] {
            let path = dir.join(format!("{name}.bin"));
            ngramq::write(
                &dir,
                std::slice::from_ref(&src),
                &path,
                name,
                2,
                ngramq::Train {
                    sample: 12,
                    slices: 2,
                    iters: 3,
                    seed: 1,
                },
                |_| {},
            )
            .unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let t = ngramq::parse(&bytes).unwrap().remove(0);
            let mut n = open_tables(&dir, &q, 50, path.to_str().unwrap()).unwrap();
            assert_eq!(n[0].int8.as_ref().unwrap().1.codec, t.codec);
            let mut want = vec![0u16; tokens.len() * 16];
            let mut probe = Ngram::open(&dir, &q, 1, 0, 50).unwrap();
            for (i, &tok) in tokens.iter().enumerate() {
                for (h, r) in probe.rows(tok).into_iter().enumerate() {
                    assert!(r < rows.len());
                    t.dequant_bf16(
                        t.record(&bytes, r),
                        &mut want[i * 16 + h * 8..i * 16 + (h + 1) * 8],
                    );
                }
                probe.advance(tok);
            }
            let mut got = vec![0u16; tokens.len() * 16];
            for (i, &tok) in tokens.iter().enumerate() {
                n[0].feed(tok, &mut got[i * 16..(i + 1) * 16]);
            }
            assert_eq!(got, want, "{name}");
            let mut m = open_tables(&dir, &q, 50, path.to_str().unwrap()).unwrap();
            let mut out = vec![0u16; tokens.len() * 16];
            m[0].feed_rows(&tokens, &mut out, 3);
            assert_eq!(out, want, "{name}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
