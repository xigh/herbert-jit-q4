//! Qwen4 (`qwen4_moe`, Qwen4-35B-A3B): the residual streams and their gated mixers, the n-gram
//! embedding's layer (PLE), lowered around the common GEMM (transformers' `modeling_qwen4_moe.py`).
//!
//! The residual is `hc` streams of `hidden` in f32 ([`Qwen4Buffers::streams`]), the embedding
//! copied into each. Where a Qwen3.5 layer norms `x` into `xn`, a Qwen4 layer runs a gated mixer of
//! the streams ([`Scheduler::qwen4_hyper`]):
//! - `hn_s = bf16((1 + w_s)·rms(x_s))` per stream (one task each);
//! - `dn = [down; inject] · hn` (two projections, f32: `lowrank` rows, then `hc` zero-padded to
//!   sixteen);
//! - `u = bf16(silu(dn[..lowrank] / hc))`, `up = W_up · u` (f32, `hc·hidden`);
//! - `xn = bf16(Σ_s σ(up_s)·hn_s / hc)`, the block's input.
//!
//! Where a Qwen3.5 layer adds the block's output `y` to `x`, a Qwen4 layer injects it into every
//! stream ([`Scheduler::qwen4_inject`]): `x_s += 2·σ(dn[lowrank + s] / hc)·y`, `dn` still the one
//! of the mixer before the block. The mixer's output is `proj_out`; the MLP's is `x` (the bf16
//! residual of Qwen3.5, unused otherwise), into which the expert block adds: the mixer's injection
//! clears it first.
//!
//! On a PLE layer, before the layer's mixer of the streams ([`Scheduler::qwen4_ple`]): the token's
//! n-gram rows (gathered on the host into [`Qwen4Buffers::ple_e`] before the block runs,
//! `jit::qwen4`), `[key; value]` projected (f32), then the PLE kernel per stream, its conv history
//! in [`Qwen4Buffers::ple_state`].
//!
//! The model ends on a mixer without injection whose `xn` feeds the head (no final norm).
//!
//! A block of one row (the decode, and the prefill under `--prefill-pass 1`) runs the one-row
//! kernels on row 0 of each buffer. A block of several rows (the prefill) runs the row kernels
//! ([`Qwen4Rows`]: the same kernels behind a prologue that picks the task's row), the buffers
//! `[max_batch][…]`, the projections on the block GEMM; the injection logits in
//! [`Qwen4Buffers::dinj`], the PLE's `key` and `value` in two parts of [`Qwen4Buffers::ple_kv`]
//! (each projection writes its own `[rows][n]`); the PLE's conv over the rows in order; the QSA
//! indexer with one call per row ([`Scheduler::qwen4_qsa_rows`]).

use super::lowering::{
    binding, projections_f32, quantized_input, Buffer, F32Buffer, Pack, ProjectionF32,
};
use super::*;
use crate::jit::arch::{KernelSet, Native};
use crate::jit::execution::{
    self as ex,
    abi::{QsaRows, Qwen4Rows, TaskGrid},
    build::Builder,
    ExecutionError,
};

/// Columns of the block's input per task of the mix.
const MIX_COLUMNS: usize = 128;

/// PLE channels per task of the conv over a block's rows.
const PLE_CHUNK: usize = 128;

/// The buffers of the streams and of the PLE, `max_batch` rows (the decode uses row 0).
pub struct Qwen4Buffers {
    /// Rows reserved (the prefill's block).
    pub rows: usize,
    /// A block of several rows: the injection logits, `[rows][16]` f32 (one row: after `down` in
    /// `dn`).
    pub dinj: crate::core::avec::AVec<f32>,
    /// A block of several rows: `σ(g)` and `1 / rms(gv)` of the PLE per (row, stream),
    /// `[rows][hc][2]` f32.
    pub ple_gates: crate::core::avec::AVec<f32>,
    /// A block of several rows: the QSA positions of the block's rows, `[rows]`.
    pub qsa_positions: crate::core::avec::AVec<usize>,
    /// A block of several rows: the selections' `[sparse selections, boundary ties]` per row,
    /// `[rows][2]`.
    pub qsa_row_stats: crate::core::avec::AVec<u64>,
    /// A block of several rows: each participant's gathered K/V rows of one KV head,
    /// `[workers][2][selected][head_dim]` bf16, reserved at the lowering.
    pub qsa_gather: crate::core::avec::AVec<u16>,
    /// The residual streams, `[hc][hidden]` f32.
    pub streams: crate::core::avec::AVec<f32>,
    /// The normed streams, `[hc][hidden]` bf16: the input of `down` and `inject`, and of the mix.
    pub hn: crate::core::avec::AVec<u16>,
    /// `[down · hn; inject · hn]`, `lowrank + 16` f32.
    pub dn: crate::core::avec::AVec<f32>,
    /// `silu(dn / hc)`, `lowrank` bf16: the input of `up`.
    pub u: crate::core::avec::AVec<u16>,
    /// `up · u`, `[hc][hidden]` f32.
    pub up: crate::core::avec::AVec<f32>,
    /// Per PLE layer: the token's n-gram rows, `ple_dim` bf16, written by the host before each
    /// block.
    pub ple_e: Vec<crate::core::avec::AVec<u16>>,
    /// `[key; value]`, `hc·hidden + hidden` f32.
    pub ple_kv: crate::core::avec::AVec<f32>,
    /// Per PLE layer: the conv's history, `[hc·hidden][(taps − 1)·dilation]` f32 (reset with the
    /// conversation).
    pub ple_state: Vec<crate::core::avec::AVec<f32>>,
    /// The QSA indexer, shared by the attention layers in turn: `index_qk_proj · x`, `[heads +
    /// 1][dim]` f32.
    pub qsa_qk: crate::core::avec::AVec<f32>,
    /// Its query heads normed and turned, `[heads][dim]` f32.
    pub qsa_q: crate::core::avec::AVec<f32>,
    /// The scores of the complete groups, `[capacity / compress]` f32.
    pub qsa_scores: crate::core::avec::AVec<f32>,
    /// The positions the attention sees beyond the dense part, `[budget + compress − 1]`.
    pub qsa_index: crate::core::avec::AVec<u32>,
    /// `[count, count − 1]` of the last selection (count 0: every position visible).
    pub qsa_count: crate::core::avec::AVec<usize>,
    /// The selected K/V rows, `[kv_heads][budget + compress − 1][head_dim]` bf16 each.
    pub qsa_keys: crate::core::avec::AVec<u16>,
    pub qsa_values: crate::core::avec::AVec<u16>,
    /// `[sparse selections, boundary ties]` since the mount, always counted
    /// (`Runner::qsa_last_selection`).
    pub qsa_stats: crate::core::avec::AVec<u64>,
    /// At the lowering of a block of several rows (`Knobs::qwen4_fuse`): an injection not emitted
    /// yet, `(y, clear)`, which the next mixer of the streams runs with its norm
    /// ([`Scheduler::qwen4_flush`] emits it alone otherwise).
    pub pending_inject: Option<(*const u16, bool)>,
    /// `Knobs::qwen4_upmix`: per participant, `mr` rows of the `up` projection's output (only the
    /// lines of 16 columns of each stream are touched).
    pub upmix_scratch: crate::core::avec::AVec<u8>,
    /// `Knobs::qwen4_inject_q4`, a block of several rows: `[down; inject] · hn`, `[rows][lowrank +
    /// 16]` f32.
    pub dn_stacked: crate::core::avec::AVec<f32>,
    /// `Knobs::qwen4_band`, a block of several rows: `u`'s int8 activations,
    /// `[rows][a_row_bytes(lowrank)]` (the shared `packed` buffer still holds `down`'s for the
    /// bands other participants have not finished).
    pub u_quant: crate::core::avec::AVec<u8>,
    /// A block of a few rows with its experts by slot (`Knobs::moe_slot_rows`, the MTP's
    /// verification): 1 for each row the launch holds, 0 beyond (written by the host before
    /// the launch; the row's expert calls read it as their row count). `[SLOT_ROWS]`.
    pub slot_active: crate::core::avec::AVec<usize>,
    /// Set while the MTP's narrow regime and the verification are lowered: only they run their
    /// experts by slot (the host writes [`Self::slot_active`] before their launches, never
    /// before another regime's).
    pub slot_lowering: bool,
    /// `Knobs::ple_jit`: the n-gram rows gathered by emitted kernels from the mapped table
    /// ([`Scheduler::qwen4_ngram`]), the token history in [`NgramJit::hist`]; `None`: the host
    /// writes [`Self::ple_e`] before every block.
    pub ngram: Option<NgramJit>,
}

/// Qwen4's emitted n-gram gather: its geometry, the layers' descriptors
/// (`abi::Qwen4NgramCall::layers`), the token history the kernels read and advance, and the
/// mappings the descriptors point into.
pub struct NgramJit {
    /// The gather's geometry.
    pub spec: ex::abi::Qwen4NgramSpec,
    /// Per PLE layer, `spec.layer_words()` u64 (the PLE input's address filled at the lowering).
    pub layers: Vec<u64>,
    /// `[ngram − 1 last tokens, seg]`, as `jit::qwen4::Ngram`'s `(prev, seg)`.
    pub hist: crate::core::avec::AVec<u64>,
    /// The mappings of the tables (kept alive as long as the descriptors).
    pub maps: Vec<std::sync::Arc<memmap2::Mmap>>,
}

impl NgramJit {
    /// The history as `Ngram::context`: `(prev, seg)`.
    pub fn context(&self) -> (Vec<u32>, usize) {
        let n = self.spec.ngram;
        (
            self.hist[..n - 1].iter().map(|&t| t as u32).collect(),
            self.hist[n - 1] as usize,
        )
    }
    /// The history put back.
    pub fn set_context(&mut self, prev: &[u32], seg: usize) {
        let n = self.spec.ngram;
        for (h, &p) in self.hist[..n - 1].iter_mut().zip(prev) {
            *h = p as u64;
        }
        self.hist[n - 1] = seg as u64;
    }
    /// A new conversation: the history is `eos`.
    pub fn reset(&mut self) {
        let n = self.spec.ngram;
        let eos = self.spec.eos as u64;
        self.hist[..n - 1].fill(eos);
        self.hist[n - 1] = 0;
    }
}

/// The widest block whose experts run by slot (`Knobs::moe_slot_rows`).
pub const SLOT_ROWS: usize = 8;

impl Qwen4Buffers {
    pub fn new(
        q: Qwen4Shape,
        hidden: usize,
        capacity: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
    ) -> Self {
        let hh = q.hc * hidden;
        let m = rows.max(1);
        let many = |n: usize| if m > 1 { n } else { 0 };
        let zeroed_u16 = |n: usize| crate::core::avec::AVec::<u16>::zeroed(n);
        let zeroed_f32 = |n: usize| crate::core::avec::AVec::<f32>::zeroed(n);
        Self {
            rows: m,
            dinj: zeroed_f32(many(m * 16)),
            ple_gates: zeroed_f32(if q.ple_layers > 0 {
                many(m * q.hc * 2)
            } else {
                0
            }),
            qsa_positions: crate::core::avec::AVec::<usize>::zeroed(many(m)),
            qsa_row_stats: crate::core::avec::AVec::<u64>::zeroed(many(m * 2)),
            qsa_gather: crate::core::avec::AVec::new(),
            streams: zeroed_f32(m * hh),
            hn: zeroed_u16(m * hh),
            dn: zeroed_f32((q.lowrank + 16).max(m * q.lowrank)),
            u: zeroed_u16(m * q.lowrank),
            up: zeroed_f32(m * hh),
            ple_e: (0..q.ple_layers)
                .map(|_| zeroed_u16(m * q.ple_dim))
                .collect(),
            ple_kv: zeroed_f32(if q.ple_layers > 0 {
                m * (hh + hidden)
            } else {
                0
            }),
            ple_state: (0..q.ple_layers)
                .map(|_| zeroed_f32(q.ple_history(hidden)))
                .collect(),
            qsa_qk: zeroed_f32(m * (q.qsa.heads + 1) * q.qsa.dim),
            qsa_q: zeroed_f32(m * q.qsa.heads * q.qsa.dim),
            // At least the top-k's groups + 1 (the kernel's check), even when the cache is shorter
            // than the budget.
            qsa_scores: zeroed_f32(m * (capacity.max(q.qsa.budget) / q.qsa.compress.max(1) + 1)),
            qsa_index: crate::core::avec::AVec::<u32>::zeroed(m * q.qsa.selected_max()),
            qsa_count: crate::core::avec::AVec::<usize>::zeroed(m * 2),
            qsa_keys: zeroed_u16(kv_heads * q.qsa.selected_max() * head_dim),
            qsa_values: zeroed_u16(kv_heads * q.qsa.selected_max() * head_dim),
            qsa_stats: crate::core::avec::AVec::<u64>::zeroed(2),
            pending_inject: None,
            upmix_scratch: crate::core::avec::AVec::new(),
            dn_stacked: zeroed_f32(if crate::jit::knobs::qwen4_inject_q4() {
                many(m * (q.lowrank + 16))
            } else {
                0
            }),
            u_quant: crate::core::avec::AVec::<u8>::zeroed(
                if crate::jit::knobs::knobs().qwen4_band > 0 {
                    many(m * crate::jit::int8::a_row_bytes(q.lowrank))
                } else {
                    0
                },
            ),
            slot_active: crate::core::avec::AVec::<usize>::zeroed(SLOT_ROWS),
            slot_lowering: false,
            ngram: None,
        }
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        4 * (self.streams.len()
            + self.dn.len()
            + self.up.len()
            + self.ple_kv.len()
            + self.ple_state.iter().map(|v| v.len()).sum::<usize>())
            + 2 * (self.hn.len() + self.u.len() + self.ple_e.iter().map(|v| v.len()).sum::<usize>())
            + 4 * (self.qsa_qk.len()
                + self.qsa_q.len()
                + self.qsa_scores.len()
                + self.qsa_index.len())
            + 2 * (self.qsa_keys.len() + self.qsa_values.len())
            + 4 * (self.dinj.len() + self.ple_gates.len())
            + 8 * (self.qsa_positions.len() + self.qsa_row_stats.len() + self.qsa_count.len())
            + 2 * self.qsa_gather.len()
    }

    /// A new conversation: the conv histories cleared (the streams are rewritten by the embedding
    /// of the first block).
    pub fn reset(&mut self) {
        for s in &mut self.ple_state {
            s.fill(0.0);
        }
        if let Some(n) = self.ngram.as_mut() {
            n.reset();
        }
    }
}

impl Scheduler {
    fn qwen4_parts(
        &mut self,
    ) -> std::result::Result<(Qwen4Shape, &mut Qwen4Buffers), ExecutionError> {
        let q = self
            .shape
            .qwen4
            .ok_or_else(|| ExecutionError("not a qwen4_moe model".into()))?;
        let b = self
            .qwen4
            .as_mut()
            .ok_or_else(|| ExecutionError("Qwen4 buffers not reserved".into()))?;
        Ok((q, b))
    }

    /// The streams of the block's row set to its embedding (`x`), one task per stream.
    pub(crate) fn qwen4_input(
        &mut self,
        builder: &mut Builder,
        workers: usize,
    ) -> std::result::Result<(), ExecutionError> {
        let h = self.shape.hidden;
        let x = self.buffers.x.as_ptr();
        let (q, b) = self.qwen4_parts()?;
        if builder.batch > 1 {
            if builder.batch > b.rows {
                return Err(ExecutionError(
                    "qwen4_moe: a block longer than the rows reserved".into(),
                ));
            }
            builder.label("qwen4-streams-init-rows");
            return builder.grid(
                Native::qwen4_rows(Qwen4Rows::Init { hc: q.hc, h })?,
                binding(
                    &[(b.streams.as_mut_ptr() as u64, 0), (x as u64, 0), (0, 1)],
                    &[],
                ),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: q.hc,
                    last_block_only: false,
                },
                workers,
                workers,
            );
        }
        builder.label("qwen4-streams-init");
        builder.grid(
            Native::qwen4_hc_init(h)?,
            binding(
                &[(b.streams.as_mut_ptr() as u64, h * 4), (x as u64, 0)],
                &[],
            ),
            TaskGrid {
                rows_per_task: 1,
                tasks_per_tile: q.hc,
                last_block_only: false,
            },
            workers,
            workers,
        )
    }

    /// A gated mixer of the streams: the block's input into `x_norm`; with `inject`, `dn` keeps the
    /// injection's logits for [`Self::qwen4_inject`].
    pub(crate) fn qwen4_hyper(
        &mut self,
        builder: &mut Builder,
        w: &HyperWeights<'_>,
        inject: bool,
        workers: usize,
    ) -> std::result::Result<(), ExecutionError> {
        if builder.batch > 1 {
            return self.qwen4_hyper_rows(builder, w, inject, workers);
        }
        let (h, eps) = (self.shape.hidden, self.shape.eps);
        let packed = Buffer {
            ptr: self.buffers.packed.as_mut_ptr(),
            len: self.buffers.packed.len(),
        };
        let xn = self.buffers.x_norm.as_mut_ptr();
        if self.buffers.x_norm.len() < h {
            return Err(ExecutionError("mounted x_norm too short".into()));
        }
        let par_m1 = crate::jit::options::decode().pool_m1;
        let tables = builder.keep(ex::math_data::TABLES) as u64;
        let (q, b) = self.qwen4_parts()?;
        let (hc, lr) = (q.hc, q.lowrank);
        let hh = hc * h;
        if w.norm.len() < hh
            || (inject && w.inject.is_empty())
            || !h.is_multiple_of(MIX_COLUMNS)
            || !lr.is_multiple_of(4)
        {
            return Err(ExecutionError(
                "qwen4_moe: a mixer of the streams of unexpected geometry".into(),
            ));
        }
        let (streams, hn, dn, u, up) = (
            b.streams.as_mut_ptr(),
            b.hn.as_mut_ptr(),
            b.dn.as_mut_ptr(),
            b.u.as_mut_ptr(),
            b.up.as_mut_ptr(),
        );
        let mut quantized = false;
        if let Some((y, clear)) = b.pending_inject.take() {
            // `Knobs::qwen4_dec_fuse`: the injection left by `qwen4_inject` with this norm, one
            // task per stream.
            let zero = if clear {
                self.buffers.x.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            // `Knobs::qwen4_norm_quant`: the norm also writes `down`'s int8 activations.
            let quant = if crate::jit::knobs::knobs().qwen4_norm_quant
                && crate::jit::int8::gemm(lr, hh)
                && crate::jit::int8::a_bytes(1, hh) <= packed.len * 2
                && h.is_multiple_of(32)
            {
                quantized = true;
                packed.ptr.cast::<u8>()
            } else {
                std::ptr::null_mut()
            };
            let call = builder.keep(ex::abi::Qwen4InjectNormCall {
                tables: tables as *const u8,
                streams,
                y,
                gate: unsafe { dn.add(lr) },
                zero,
                w: w.norm.as_ptr(),
                hn,
                eps,
                inv: 1.0 / hc as f32,
                quant,
            });
            builder.label("qwen4-inject-norm");
            builder.grid(
                Native::qwen4_rows(Qwen4Rows::InjectNormStream { hc, h })?,
                binding(&[(call as u64, 0), (0, 1)], &[]),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: hc,
                    last_block_only: false,
                },
                workers,
                workers,
            )?;
        } else {
            builder.label("qwen4-stream-norm");
            builder.grid(
                Native::qwen4_hc_norm(h)?,
                binding(
                    &[
                        (streams as u64, h * 4),
                        (w.norm.as_ptr() as u64, h * 2),
                        (hn as u64, h * 2),
                    ],
                    &[eps],
                ),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: hc,
                    last_block_only: false,
                },
                workers,
                workers,
            )?;
        }
        // `Knobs::qwen4_inject_q4`: `down` holds `[down; inject]`, whose output is `dn` as it is
        // laid out.
        let stacked = inject && crate::jit::knobs::qwen4_inject_q4();
        let mut outputs = if stacked {
            vec![ProjectionF32 {
                weights: w.down,
                output: F32Buffer {
                    ptr: dn,
                    len: lr + 16,
                },
                n: lr + 16,
            }]
        } else {
            vec![ProjectionF32 {
                weights: w.down,
                output: F32Buffer { ptr: dn, len: lr },
                n: lr,
            }]
        };
        if inject && !stacked {
            outputs.push(ProjectionF32 {
                weights: w.inject,
                output: F32Buffer {
                    ptr: unsafe { dn.add(lr) },
                    len: 16,
                },
                n: 16,
            });
        }
        builder.f32_labels = Some(if stacked {
            &[
                "bf16-projection-f32-hc-down-inject",
                "bf16-projection-f32-hc-down-inject-fused",
            ]
        } else {
            &[
                "bf16-projection-f32-hc-down",
                "bf16-projection-f32-hc-inject",
                "bf16-projection-f32-hc-down-inject-fused",
            ]
        });
        if quantized {
            builder.int8_ready = true;
        }
        // `Knobs::qwen4_prefetch`: the `up` weights brought into the caches by tasks of the `down`
        // node.
        let ahead = crate::jit::knobs::knobs().qwen4_prefetch;
        if ahead > 0 && crate::jit::int8::gemm(hh, lr) {
            builder.prefetch_next = Some((
                w.up.as_ptr().cast(),
                crate::jit::int8::weight_len(hh, lr) * std::mem::size_of_val(&w.up[0]),
                ahead,
            ));
        }
        projections_f32(
            builder,
            Buffer { ptr: hn, len: hh },
            &outputs,
            hh,
            workers,
            par_m1,
            if quantized {
                Pack::Already(packed)
            } else {
                Pack::Into(packed)
            },
        )?;
        let parts = 4;
        let chunk = lr / parts;
        // `Knobs::qwen4_act_quant`: the activation also writes `up`'s int8 activations (one task's
        // `chunk` values).
        let act_quant = crate::jit::knobs::knobs().qwen4_act_quant
            && crate::jit::int8::gemm(hh, lr)
            && chunk.is_multiple_of(crate::jit::int8::GROUP)
            && crate::jit::int8::a_bytes(1, lr) <= packed.len * 2;
        builder.label("qwen4-mixer-activation");
        if act_quant {
            let codes = packed.ptr.cast::<u8>();
            let scales = unsafe { codes.add(lr) };
            builder.grid(
                Native::qwen4_hc_act_quant(chunk)?,
                binding(
                    &[
                        (tables, 0),
                        (dn as u64, chunk * 4),
                        (u as u64, chunk * 2),
                        (codes as u64, chunk),
                        (scales as u64, chunk / crate::jit::int8::GROUP * 8),
                    ],
                    &[1.0 / hc as f32],
                ),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: parts,
                    last_block_only: false,
                },
                workers,
                workers,
            )?;
            builder.int8_ready = true;
        } else {
            builder.grid(
                Native::qwen4_hc_act(chunk)?,
                binding(
                    &[(tables, 0), (dn as u64, chunk * 4), (u as u64, chunk * 2)],
                    &[1.0 / hc as f32],
                ),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: parts,
                    last_block_only: false,
                },
                workers,
                workers,
            )?;
        }
        let u_pack = if act_quant {
            Pack::Already(packed)
        } else {
            Pack::Into(packed)
        };
        // `Knobs::qwen4_dec_upmix`: `up` with the mix in its epilogue, as a block's
        // (`qwen4-up-mix-rows`).
        if crate::jit::knobs::knobs().qwen4_dec_upmix
            && crate::jit::knobs::qwen4_simd()
            && crate::jit::int8::gemm(hh, lr)
            && h.is_multiple_of(16)
            && w.up.len() >= crate::jit::int8::weight_len(hh, lr)
        {
            let shape = crate::jit::ir::GemmShape { k: lr, n: hh };
            let plan = crate::jit::arch::gemm_plan(shape, 1);
            let gemm = crate::jit::gemm::get_or_compile(
                shape,
                plan.tile,
                plan.opts,
                false,
                crate::jit::emit::AFormat::Bf16,
            )
            .map_err(|e| ExecutionError(e.to_string()))?
            .ok_or_else(|| ExecutionError("qwen4_moe: up projection kernel refused".into()))?;
            if let Ok(kernel) = Native::qwen4_up_mix(&gemm, hc, h) {
                let activations = quantized_input(
                    builder,
                    Buffer { ptr: u, len: lr },
                    lr,
                    u_pack,
                    workers,
                    par_m1,
                )?;
                let mr = gemm.tile().mr;
                let ldc = hh * 4;
                let scratch = {
                    let (_, b) = self.qwen4_parts()?;
                    if b.upmix_scratch.len() < workers * mr * ldc {
                        b.upmix_scratch = crate::core::avec::AVec::<u8>::zeroed(workers * mr * ldc);
                    }
                    b.upmix_scratch.as_mut_ptr()
                };
                let call = builder.keep(ex::abi::Qwen4UpMixCall {
                    activations,
                    weights: w.up.as_ptr().cast(),
                    rows: &raw const builder.frame.rows,
                    hn,
                    xn,
                    tables: tables as *const u8,
                    inv: 1.0 / hc as f32,
                });
                let mut args = binding(&[(call as u64, 0), (0, 1), (scratch as u64, 0)], &[]);
                args.participant_strides[2] = (mr * ldc) as u64;
                builder.label("qwen4-up-mix");
                builder.grid(
                    kernel,
                    args,
                    TaskGrid {
                        rows_per_task: mr,
                        tasks_per_tile: h / 16,
                        last_block_only: false,
                    },
                    workers,
                    if par_m1 { workers } else { 1 },
                )?;
                builder.int8_ready = false;
                return Ok(());
            }
        }
        builder.f32_labels = Some(&["bf16-projection-f32-hc-up"]);
        projections_f32(
            builder,
            Buffer { ptr: u, len: lr },
            &[ProjectionF32 {
                weights: w.up,
                output: F32Buffer { ptr: up, len: hh },
                n: hh,
            }],
            lr,
            workers,
            par_m1,
            u_pack,
        )?;
        builder.label("qwen4-mix");
        builder.grid(
            Native::qwen4_hc_mix(hc, h, MIX_COLUMNS)?,
            binding(
                &[
                    (tables, 0),
                    (up as u64, MIX_COLUMNS * 4),
                    (hn as u64, MIX_COLUMNS * 2),
                    (xn as u64, MIX_COLUMNS * 2),
                ],
                &[1.0 / hc as f32],
            ),
            TaskGrid {
                rows_per_task: 1,
                tasks_per_tile: h / MIX_COLUMNS,
                last_block_only: false,
            },
            workers,
            workers,
        )?;
        builder.int8_ready = false;
        Ok(())
    }

    /// `Knobs::qwen4_band` (x86-64): [`Self::qwen4_hyper_rows`]'s nodes (the injection and norm
    /// with the quantization, `down` and the injection logits, the activation, the quantization
    /// of `u`, `up` and the mix) in one node whose task is a band of `qwen4_band` rows, each
    /// step on the band's rows only: the same kernels, the same bits.
    #[cfg(target_arch = "x86_64")]
    fn qwen4_mixer_band(
        &mut self,
        builder: &mut Builder,
        w: &HyperWeights<'_>,
        inject: bool,
        workers: usize,
        pending: (*const u16, bool),
        u_quant: *mut u8,
    ) -> std::result::Result<(), ExecutionError> {
        use crate::jit::arch::x86::execution::qwen4::{mixer_band, MixerBand};
        let (h, eps) = (self.shape.hidden, self.shape.eps);
        let rows = builder.batch;
        let packed = Buffer {
            ptr: self.buffers.packed.as_mut_ptr(),
            len: self.buffers.packed.len(),
        };
        let xn = self.buffers.x_norm.as_mut_ptr();
        let tables = builder.keep(ex::math_data::TABLES) as u64;
        let (q, b) = self.qwen4_parts()?;
        let (hc, lr) = (q.hc, q.lowrank);
        let hh = hc * h;
        let (streams, hn, dn, dinj, u) = (
            b.streams.as_mut_ptr(),
            b.hn.as_mut_ptr(),
            b.dn.as_mut_ptr(),
            b.dinj.as_mut_ptr(),
            b.u.as_mut_ptr(),
        );
        let (y, clear) = pending;
        let zero = if clear {
            self.buffers.x.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let band = crate::jit::knobs::knobs().qwen4_band;
        let e = |e: crate::core::error::HerbertError| ExecutionError(e.to_string());
        let compile = |k: usize,
                       n: usize|
         -> std::result::Result<
            std::sync::Arc<crate::jit::compile::CompiledGemm>,
            ExecutionError,
        > {
            let shape = crate::jit::ir::GemmShape { k, n };
            let plan = crate::jit::arch::gemm_plan(shape, rows);
            crate::jit::gemm::get_or_compile(
                shape,
                plan.tile,
                plan.opts,
                false,
                crate::jit::emit::AFormat::Bf16,
            )
            .map_err(e)?
            .ok_or_else(|| ExecutionError("qwen4_moe band: a projection kernel refused".into()))
        };
        if w.down.len() < crate::jit::int8::weight_len(lr, hh)
            || w.up.len() < crate::jit::int8::weight_len(hh, lr)
            || (inject && w.inject.len() < crate::jit::int8::weight_len(16, hh))
        {
            return Err(ExecutionError(
                "qwen4_moe band: mixer weights of unexpected geometry".into(),
            ));
        }
        let g_down = compile(hh, lr)?;
        let g_inj = if inject { Some(compile(hh, 16)?) } else { None };
        let g_up = compile(lr, hh)?;
        let k_in = Native::qwen4_rows(Qwen4Rows::InjectNorm { hc, h })?;
        let k_down = Native::bf16_tile_selector(&g_down)?;
        let k_inj = match &g_inj {
            Some(g) => Some(Native::bf16_tile_selector(g)?),
            None => None,
        };
        let (parts, chunk) = (4, lr / 4);
        let k_act = Native::qwen4_hc_act(chunk)?;
        let k_q = Native::int8_quantize(lr)?;
        let k_up = Native::qwen4_up_mix(&g_up, hc, h)?;
        let mr_up = g_up.tile().mr;
        let ldc = hh * 4;
        let scratch = {
            let (_, b) = self.qwen4_parts()?;
            if b.upmix_scratch.len() < workers * mr_up * ldc {
                b.upmix_scratch = crate::core::avec::AVec::<u8>::zeroed(workers * mr_up * ldc);
            }
            b.upmix_scratch.as_mut_ptr()
        };
        let in_call = builder.keep(ex::abi::Qwen4InjectNormCall {
            tables: tables as *const u8,
            streams,
            y,
            gate: dinj,
            zero,
            w: w.norm.as_ptr(),
            hn,
            eps,
            inv: 1.0 / hc as f32,
            quant: packed.ptr.cast::<u8>(),
        });
        let q_call = builder.keep(ex::abi::PackCall {
            source: u,
            dest: u_quant.cast(),
            rows: &raw const builder.frame.rows,
        });
        let none = ex::abi::Bf16Call {
            activations: std::ptr::null(),
            weights: std::ptr::null(),
            output: std::ptr::null_mut(),
            rows: 0,
            row_count: std::ptr::null(),
        };
        let call = builder.keep(ex::abi::Qwen4MixerBandCall {
            rows: &raw const builder.frame.rows,
            inject_norm: in_call,
            down: ex::abi::Bf16Call {
                activations: packed.ptr.cast(),
                weights: w.down.as_ptr(),
                output: dn.cast(),
                rows: 0,
                row_count: std::ptr::null(),
            },
            inject: if inject {
                ex::abi::Bf16Call {
                    activations: hn.cast(),
                    weights: w.inject.as_ptr(),
                    output: dinj.cast(),
                    rows: 0,
                    row_count: std::ptr::null(),
                }
            } else {
                none
            },
            tables: tables as *const u8,
            dn,
            u,
            quant: q_call,
            up: ex::abi::Qwen4UpMixCall {
                activations: u_quant,
                weights: w.up.as_ptr().cast(),
                rows: std::ptr::null(),
                hn,
                xn,
                tables: tables as *const u8,
                inv: 1.0 / hc as f32,
            },
            inv: 1.0 / hc as f32,
        });
        let kernel = mixer_band(&MixerBand {
            band,
            inject_norm: &k_in,
            down: (
                &k_down,
                g_down.tile().mr,
                g_down.n_tile_count(),
                crate::jit::int8::a_row_bytes(hh),
                lr * 4,
            ),
            inject: match (&k_inj, &g_inj) {
                (Some(k), Some(g)) => Some((k, g.tile().mr, g.n_tile_count(), hh * 2, 16 * 4)),
                _ => None,
            },
            act: (&k_act, chunk, parts),
            quant: &k_q,
            up: (
                &k_up,
                mr_up,
                h / 16,
                crate::jit::int8::a_row_bytes(lr),
                hh * 2,
                h * 2,
            ),
        })?;
        let mut args = binding(&[(call as u64, 0), (0, 1), (scratch as u64, 0)], &[]);
        args.participant_strides[2] = (mr_up * ldc) as u64;
        builder.label("qwen4-mixer-band");
        builder.grid(
            kernel,
            args,
            TaskGrid {
                rows_per_task: band,
                tasks_per_tile: 1,
                last_block_only: false,
            },
            workers,
            workers,
        )?;
        builder.int8_ready = false;
        Ok(())
    }

    /// [`Self::qwen4_hyper`] on a block of several rows: the same kernels behind the row prologue,
    /// the projections on the block GEMM (`[rows][n]` each: the injection logits in `dinj`).
    fn qwen4_hyper_rows(
        &mut self,
        builder: &mut Builder,
        w: &HyperWeights<'_>,
        inject: bool,
        workers: usize,
    ) -> std::result::Result<(), ExecutionError> {
        let (h, eps) = (self.shape.hidden, self.shape.eps);
        let rows = builder.batch;
        let packed = Buffer {
            ptr: self.buffers.packed.as_mut_ptr(),
            len: self.buffers.packed.len(),
        };
        let xn = self.buffers.x_norm.as_mut_ptr();
        if self.buffers.x_norm.len() < rows * h {
            return Err(ExecutionError("mounted x_norm too short".into()));
        }
        let par_m1 = crate::jit::options::decode().pool_m1;
        let tables = builder.keep(ex::math_data::TABLES) as u64;
        let (q, b) = self.qwen4_parts()?;
        let (hc, lr) = (q.hc, q.lowrank);
        let hh = hc * h;
        if rows > b.rows
            || w.norm.len() < hh
            || (inject && w.inject.is_empty())
            || !h.is_multiple_of(MIX_COLUMNS)
            || !lr.is_multiple_of(4)
            || b.dinj.len() < rows * 16
        {
            return Err(ExecutionError(
                "qwen4_moe: a mixer of the streams of unexpected geometry".into(),
            ));
        }
        let (streams, hn, dn, dinj, u, up) = (
            b.streams.as_mut_ptr(),
            b.hn.as_mut_ptr(),
            b.dn.as_mut_ptr(),
            b.dinj.as_mut_ptr(),
            b.u.as_mut_ptr(),
            b.up.as_mut_ptr(),
        );
        // `Knobs::qwen4_band`: the whole mixer in one node, by bands of rows
        // (`x86::execution::qwen4::mixer_band`).
        #[cfg(target_arch = "x86_64")]
        {
            let kn = crate::jit::knobs::knobs();
            let u_quant = b.u_quant.as_mut_ptr();
            let band_ok = kn.qwen4_band > 0
                && b.pending_inject.is_some()
                && kn.qwen4_norm_quant
                && kn.qwen4_upmix
                && crate::jit::knobs::qwen4_simd()
                && !(inject && crate::jit::knobs::qwen4_inject_q4())
                && crate::jit::int8::gemm(lr, hh)
                && crate::jit::int8::gemm(hh, lr)
                && !crate::jit::int8::gemm(16, hh)
                && h.is_multiple_of(32)
                && (lr / 4).is_multiple_of(8)
                && crate::jit::int8::a_bytes(rows, hh) <= packed.len * 2
                && b.u_quant.len() >= rows * crate::jit::int8::a_row_bytes(lr);
            if band_ok {
                let (y, clear) = b.pending_inject.take().unwrap();
                return self.qwen4_mixer_band(builder, w, inject, workers, (y, clear), u_quant);
            }
        }
        let mut quantized = false;
        if let Some((y, clear)) = b.pending_inject.take() {
            let zero = if clear {
                self.buffers.x.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            // `Knobs::qwen4_norm_quant`: the norm also writes `down`'s int8 activations (not under
            // `inject_q4`, whose stacked projection quantizes for itself the same way:
            // left as it is).
            let quant = if crate::jit::knobs::knobs().qwen4_norm_quant
                && crate::jit::int8::gemm(lr, hh)
                && crate::jit::int8::a_bytes(rows, hh) <= packed.len * 2
                && h.is_multiple_of(32)
            {
                quantized = true;
                packed.ptr.cast::<u8>()
            } else {
                std::ptr::null_mut()
            };
            let (_, b) = self.qwen4_parts()?;
            let call = builder.keep(ex::abi::Qwen4InjectNormCall {
                tables: tables as *const u8,
                streams,
                y,
                gate: b.dinj.as_ptr(),
                zero,
                w: w.norm.as_ptr(),
                hn,
                eps,
                inv: 1.0 / hc as f32,
                quant,
            });
            builder.label("qwen4-inject-norm-rows");
            builder.grid(
                Native::qwen4_rows(Qwen4Rows::InjectNorm { hc, h })?,
                binding(&[(call as u64, 0), (0, 1)], &[]),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: 1,
                    last_block_only: false,
                },
                workers,
                workers,
            )?;
        } else {
            builder.label("qwen4-stream-norm-rows");
            // `Knobs::qwen4_simd`: one task per row, its streams' sums interleaved (the same bits).
            let (norm, per_row) =
                if crate::jit::knobs::qwen4_simd() && hc <= 4 && h.is_multiple_of(8) {
                    (Qwen4Rows::NormStreams { hc, h }, 1)
                } else {
                    (Qwen4Rows::Norm { hc, h }, hc)
                };
            builder.grid(
                Native::qwen4_rows(norm)?,
                binding(
                    &[
                        (streams as u64, 0),
                        (w.norm.as_ptr() as u64, 0),
                        (hn as u64, 0),
                        (0, 1),
                    ],
                    &[eps],
                ),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: per_row,
                    last_block_only: false,
                },
                workers,
                workers,
            )?;
        }
        if quantized {
            builder.int8_ready = true;
        }
        // `Knobs::qwen4_inject_q4`: `down` holds `[down; inject]`; its rows then split into `dn`
        // and `dinj`.
        let stacked = inject && crate::jit::knobs::qwen4_inject_q4();
        if stacked {
            let ds = {
                let (_, b) = self.qwen4_parts()?;
                if b.dn_stacked.len() < rows * (lr + 16) {
                    return Err(ExecutionError(
                        "qwen4_moe: stacked down buffer too short".into(),
                    ));
                }
                b.dn_stacked.as_mut_ptr()
            };
            builder.f32_labels = Some(&["bf16-projection-f32-hc-down-inject"]);
            projections_f32(
                builder,
                Buffer {
                    ptr: hn,
                    len: rows * hh,
                },
                &[ProjectionF32 {
                    weights: w.down,
                    output: F32Buffer {
                        ptr: ds,
                        len: rows * (lr + 16),
                    },
                    n: lr + 16,
                }],
                hh,
                workers,
                par_m1,
                if quantized {
                    Pack::Already(packed)
                } else {
                    Pack::Into(packed)
                },
            )?;
            builder.label("qwen4-split-rows");
            builder.grid(
                Native::qwen4_rows(Qwen4Rows::Split { lowrank: lr })?,
                binding(
                    &[(ds as u64, 0), (dn as u64, 0), (dinj as u64, 0), (0, 1)],
                    &[],
                ),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: 1,
                    last_block_only: false,
                },
                workers,
                workers,
            )?;
        } else {
            let mut outputs = vec![ProjectionF32 {
                weights: w.down,
                output: F32Buffer {
                    ptr: dn,
                    len: rows * lr,
                },
                n: lr,
            }];
            if inject {
                outputs.push(ProjectionF32 {
                    weights: w.inject,
                    output: F32Buffer {
                        ptr: dinj,
                        len: rows * 16,
                    },
                    n: 16,
                });
            }
            builder.f32_labels = Some(&[
                "bf16-projection-f32-hc-down",
                "bf16-projection-f32-hc-inject",
                "bf16-projection-f32-hc-down-inject-fused",
            ]);
            projections_f32(
                builder,
                Buffer {
                    ptr: hn,
                    len: rows * hh,
                },
                &outputs,
                hh,
                workers,
                par_m1,
                if quantized {
                    Pack::Already(packed)
                } else {
                    Pack::Into(packed)
                },
            )?;
        }
        let parts = 4;
        let chunk = lr / parts;
        builder.label("qwen4-mixer-activation");
        builder.grid(
            Native::qwen4_hc_act(chunk)?,
            binding(
                &[(tables, 0), (dn as u64, chunk * 4), (u as u64, chunk * 2)],
                &[1.0 / hc as f32],
            ),
            TaskGrid {
                rows_per_task: 1,
                tasks_per_tile: parts,
                last_block_only: false,
            },
            workers,
            workers,
        )?;
        // `Knobs::qwen4_upmix`: `up` with the mix in its epilogue (one node, `up` never written
        // out).
        if crate::jit::knobs::knobs().qwen4_upmix
            && crate::jit::knobs::qwen4_simd()
            && crate::jit::int8::gemm(hh, lr)
            && h.is_multiple_of(16)
        {
            let shape = crate::jit::ir::GemmShape { k: lr, n: hh };
            let plan = crate::jit::arch::gemm_plan(shape, rows);
            let gemm = crate::jit::gemm::get_or_compile(
                shape,
                plan.tile,
                plan.opts,
                false,
                crate::jit::emit::AFormat::Bf16,
            )
            .map_err(|e| ExecutionError(e.to_string()))?
            .ok_or_else(|| ExecutionError("qwen4_moe: up projection kernel refused".into()))?;
            if w.up.len() < crate::jit::int8::weight_len(hh, lr) {
                return Err(ExecutionError(
                    "qwen4_moe: up weights of unexpected geometry".into(),
                ));
            }
            let kernel = Native::qwen4_up_mix(&gemm, hc, h)?;
            let activations = quantized_input(
                builder,
                Buffer {
                    ptr: u,
                    len: rows * lr,
                },
                lr,
                Pack::Into(packed),
                workers,
                par_m1,
            )?;
            let mr = gemm.tile().mr;
            let ldc = hh * 4;
            let scratch = {
                let (_, b) = self.qwen4_parts()?;
                if b.upmix_scratch.len() < workers * mr * ldc {
                    b.upmix_scratch = crate::core::avec::AVec::<u8>::zeroed(workers * mr * ldc);
                }
                b.upmix_scratch.as_mut_ptr()
            };
            let call = builder.keep(ex::abi::Qwen4UpMixCall {
                activations,
                weights: w.up.as_ptr().cast(),
                rows: &raw const builder.frame.rows,
                hn,
                xn,
                tables: tables as *const u8,
                inv: 1.0 / hc as f32,
            });
            let mut args = binding(&[(call as u64, 0), (0, 1), (scratch as u64, 0)], &[]);
            args.participant_strides[2] = (mr * ldc) as u64;
            builder.label("qwen4-up-mix-rows");
            builder.grid(
                kernel,
                args,
                TaskGrid {
                    rows_per_task: mr,
                    tasks_per_tile: h / 16,
                    last_block_only: false,
                },
                workers,
                if par_m1 { workers } else { 1 },
            )?;
            builder.int8_ready = false;
            return Ok(());
        }
        builder.f32_labels = Some(&["bf16-projection-f32-hc-up"]);
        projections_f32(
            builder,
            Buffer {
                ptr: u,
                len: rows * lr,
            },
            &[ProjectionF32 {
                weights: w.up,
                output: F32Buffer {
                    ptr: up,
                    len: rows * hh,
                },
                n: hh,
            }],
            lr,
            workers,
            par_m1,
            Pack::Into(packed),
        )?;
        builder.label("qwen4-mix-rows");
        builder.grid(
            Native::qwen4_rows(Qwen4Rows::Mix {
                hc,
                h,
                count: MIX_COLUMNS,
            })?,
            binding(
                &[
                    (tables, 0),
                    (up as u64, 0),
                    (hn as u64, 0),
                    (xn as u64, 0),
                    (0, 1),
                ],
                &[1.0 / hc as f32],
            ),
            TaskGrid {
                rows_per_task: 1,
                tasks_per_tile: h / MIX_COLUMNS,
                last_block_only: false,
            },
            workers,
            workers,
        )?;
        builder.int8_ready = false;
        Ok(())
    }

    /// The block's output `y` (`hidden` bf16) injected into every stream; with `clear`, `x` set to
    /// zero after (the buffer the next block, the expert block, adds into).
    pub(crate) fn qwen4_inject(
        &mut self,
        builder: &mut Builder,
        y: *const u16,
        clear: bool,
        workers: usize,
    ) -> std::result::Result<(), ExecutionError> {
        self.qwen4_inject_with(builder, y, clear, workers, true)
    }

    /// [`Self::qwen4_inject`]; `defer` lets `Knobs::qwen4_fuse` leave it to the next mixer of the
    /// streams.
    fn qwen4_inject_with(
        &mut self,
        builder: &mut Builder,
        y: *const u16,
        clear: bool,
        workers: usize,
        defer: bool,
    ) -> std::result::Result<(), ExecutionError> {
        let h = self.shape.hidden;
        let x = self.buffers.x.as_mut_ptr();
        let tables = builder.keep(ex::math_data::TABLES) as u64;
        let rows = builder.batch;
        let (q, b) = self.qwen4_parts()?;
        let hc = q.hc;
        let part = h / hc;
        if rows > 1 {
            if rows > b.rows || b.dinj.len() < rows * 16 {
                return Err(ExecutionError(
                    "qwen4_moe: an injection of unexpected geometry".into(),
                ));
            }
            if b.pending_inject.is_some() {
                return Err(ExecutionError(
                    "qwen4_moe: an injection while another is pending".into(),
                ));
            }
            // `Knobs::qwen4_fuse`: left for the next mixer of the streams, which runs it with its
            // norm.
            if defer
                && crate::jit::knobs::knobs().qwen4_fuse
                && crate::jit::knobs::qwen4_simd()
                && hc <= 4
                && h.is_multiple_of(16)
            {
                b.pending_inject = Some((y, clear));
                return Ok(());
            }
            let zero_len = if clear { part } else { 0 };
            builder.label("qwen4-inject-rows");
            return builder.grid(
                Native::qwen4_rows(Qwen4Rows::Inject { hc, h, zero_len })?,
                binding(
                    &[
                        (tables, 0),
                        (b.streams.as_mut_ptr() as u64, 0),
                        (y as u64, 0),
                        (b.dinj.as_ptr() as u64, 0),
                        (if clear { x as u64 } else { 0 }, 0),
                        (0, 1),
                    ],
                    &[1.0 / hc as f32],
                ),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: hc,
                    last_block_only: false,
                },
                workers,
                workers,
            );
        }
        // `Knobs::qwen4_dec_fuse`: left for the next mixer of the streams, which runs it with its
        // norm per stream.
        if defer
            && crate::jit::knobs::knobs().qwen4_dec_fuse
            && crate::jit::knobs::qwen4_simd()
            && h.is_multiple_of(16)
            && part.is_multiple_of(16)
            && h.is_multiple_of(hc)
        {
            if b.pending_inject.is_some() {
                return Err(ExecutionError(
                    "qwen4_moe: an injection while another is pending".into(),
                ));
            }
            b.pending_inject = Some((y, clear));
            return Ok(());
        }
        let (zero, zero_stride, zero_len) = if clear {
            (x as u64, part * 2, part)
        } else {
            (0, 0, 0)
        };
        builder.label("qwen4-inject");
        builder.grid(
            Native::qwen4_hc_inject(h, zero_len)?,
            binding(
                &[
                    (tables, 0),
                    (b.streams.as_mut_ptr() as u64, h * 4),
                    (y as u64, 0),
                    (unsafe { b.dn.as_ptr().add(q.lowrank) } as u64, 4),
                    (zero, zero_stride),
                ],
                &[1.0 / hc as f32],
            ),
            TaskGrid {
                rows_per_task: 1,
                tasks_per_tile: hc,
                last_block_only: false,
            },
            workers,
            workers,
        )
    }

    /// The injection left pending by [`Self::qwen4_inject`] (`Knobs::qwen4_fuse`), emitted alone:
    /// before a node that is not a mixer of the streams reads them (the PLE, the head's
    /// `final_only` part).
    pub(crate) fn qwen4_flush(
        &mut self,
        builder: &mut Builder,
        workers: usize,
    ) -> std::result::Result<(), ExecutionError> {
        let Some(b) = self.qwen4.as_mut() else {
            return Ok(());
        };
        match b.pending_inject.take() {
            Some((y, clear)) => self.qwen4_inject_with(builder, y, clear, workers, false),
            None => Ok(()),
        }
    }

    /// `Knobs::ple_jit`: the block's n-gram rows of every PLE layer gathered from the mapped tables
    /// into their PLE inputs (one task per row, layer and head), then the block's tokens into
    /// the history (one task): emitted, nothing on the host between two blocks. Nothing without
    /// [`Qwen4Buffers::ngram`].
    pub(crate) fn qwen4_ngram(
        &mut self,
        builder: &mut Builder,
        workers: usize,
    ) -> std::result::Result<(), ExecutionError> {
        let rows = builder.batch;
        let (q, b) = self.qwen4_parts()?;
        let ple_dim = q.ple_dim;
        let reserved = b.rows;
        let outs: Vec<u64> = b.ple_e.iter_mut().map(|e| e.as_mut_ptr() as u64).collect();
        let lens: Vec<usize> = b.ple_e.iter().map(|e| e.len()).collect();
        let Some(n) = b.ngram.as_mut() else {
            return Ok(());
        };
        let spec = n.spec;
        let words = spec.layer_words();
        if rows > reserved
            || outs.len() != spec.layers
            || spec.heads() * spec.dim != ple_dim
            || lens.iter().any(|&l| l < rows * ple_dim)
            || n.layers.len() != words * spec.layers
        {
            return Err(ExecutionError(
                "qwen4_moe: an n-gram gather of unexpected geometry".into(),
            ));
        }
        for (l, &o) in outs.iter().enumerate() {
            n.layers[l * words + 1] = o;
        }
        let call = builder.keep(ex::abi::Qwen4NgramCall {
            cursor: &raw const builder.frame.token_cursor,
            rows: &raw const builder.frame.rows,
            hist: n.hist.as_mut_ptr(),
            layers: n.layers.as_ptr(),
        }) as u64;
        builder.label("qwen4-ngram-gather");
        builder.grid(
            Native::qwen4_ngram_gather(spec)?,
            binding(&[(call, 0), (0, 1)], &[]),
            TaskGrid {
                rows_per_task: 1,
                tasks_per_tile: spec.layers * spec.heads(),
                last_block_only: false,
            },
            workers,
            workers,
        )?;
        builder.label("qwen4-ngram-advance");
        builder.once(
            Native::qwen4_ngram_advance(spec)?,
            binding(&[(call, 0)], &[]),
        )
    }

    /// The PLE of `layer` on the streams, before its mixer of the streams.
    pub(crate) fn qwen4_ple(
        &mut self,
        builder: &mut Builder,
        p: &Qwen4PleWeights<'_>,
        layer: usize,
        workers: usize,
    ) -> std::result::Result<(), ExecutionError> {
        self.qwen4_flush(builder, workers)?;
        let (h, eps) = (self.shape.hidden, self.shape.eps);
        let packed = Buffer {
            ptr: self.buffers.packed.as_mut_ptr(),
            len: self.buffers.packed.len(),
        };
        let par_m1 = crate::jit::options::decode().pool_m1;
        let tables = builder.keep(ex::math_data::TABLES);
        let (q, b) = self.qwen4_parts()?;
        let index = q.ple_index(layer).ok_or_else(|| {
            ExecutionError(format!("layer {layer}: a PLE the shape does not count"))
        })?;
        let (hc, hh) = (q.hc, q.hc * h);
        if p.norm_key.len() < hh
            || p.norm_query.len() < hh
            || p.norm_conv.len() < hh
            || p.conv.len() < hh * q.ple_taps
        {
            return Err(ExecutionError(format!(
                "layer {layer}: PLE weights too short"
            )));
        }
        let rows = builder.batch;
        if rows > 1 {
            if rows > b.rows || !h.is_multiple_of(PLE_CHUNK) || b.ple_gates.len() < rows * hc * 2 {
                return Err(ExecutionError(format!(
                    "layer {layer}: a PLE of unexpected geometry"
                )));
            }
            let e = Buffer {
                ptr: b.ple_e[index].as_mut_ptr(),
                len: b.ple_e[index].len(),
            };
            let keys = b.ple_kv.as_mut_ptr();
            let values = unsafe { keys.add(b.rows * hh) };
            projections_f32(
                builder,
                e,
                &[
                    ProjectionF32 {
                        weights: p.key,
                        output: F32Buffer {
                            ptr: keys,
                            len: rows * hh,
                        },
                        n: hh,
                    },
                    ProjectionF32 {
                        weights: p.value,
                        output: F32Buffer {
                            ptr: values,
                            len: rows * h,
                        },
                        n: h,
                    },
                ],
                q.ple_dim,
                workers,
                par_m1,
                Pack::Into(packed),
            )?;
            let call = builder.keep(ex::abi::Qwen4PleRowsCall {
                streams: b.streams.as_mut_ptr(),
                keys,
                values,
                wk: p.norm_key.as_ptr(),
                wq: p.norm_query.as_ptr(),
                wc: p.norm_conv.as_ptr(),
                conv: p.conv.as_ptr(),
                state: b.ple_state[index].as_mut_ptr(),
                tables: tables.cast::<u8>(),
                gates: b.ple_gates.as_mut_ptr(),
                rows: &raw const builder.frame.rows,
            }) as u64;
            builder.label("qwen4-ple-gate-rows");
            builder.grid(
                Native::qwen4_rows(Qwen4Rows::PleGate { hc, h, eps })?,
                binding(&[(call, 0), (0, 1)], &[]),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: hc,
                    last_block_only: false,
                },
                workers,
                workers,
            )?;
            builder.label("qwen4-ple-conv-rows");
            builder.grid(
                Native::qwen4_rows(Qwen4Rows::PleConv {
                    hc,
                    h,
                    taps: q.ple_taps,
                    dilation: q.ple_dilation,
                    chunk: PLE_CHUNK,
                })?,
                binding(&[(call, 0), (0, 1)], &[]),
                TaskGrid {
                    rows_per_task: rows,
                    tasks_per_tile: hh / PLE_CHUNK,
                    last_block_only: false,
                },
                workers,
                workers,
            )?;
            builder.int8_ready = false;
            return Ok(());
        }
        let e = Buffer {
            ptr: b.ple_e[index].as_mut_ptr(),
            len: q.ple_dim,
        };
        let kv = b.ple_kv.as_mut_ptr();
        projections_f32(
            builder,
            e,
            &[
                ProjectionF32 {
                    weights: p.key,
                    output: F32Buffer { ptr: kv, len: hh },
                    n: hh,
                },
                ProjectionF32 {
                    weights: p.value,
                    output: F32Buffer {
                        ptr: unsafe { kv.add(hh) },
                        len: h,
                    },
                    n: h,
                },
            ],
            q.ple_dim,
            workers,
            par_m1,
            Pack::Into(packed),
        )?;
        let call = builder.keep(ex::abi::Qwen4PleCall {
            streams: b.streams.as_mut_ptr(),
            kv,
            wk: p.norm_key.as_ptr(),
            wq: p.norm_query.as_ptr(),
            wc: p.norm_conv.as_ptr(),
            conv: p.conv.as_ptr(),
            state: b.ple_state[index].as_mut_ptr(),
            tables: tables.cast::<u8>(),
        });
        builder.label("qwen4-ple");
        builder.grid(
            Native::qwen4_ple(hc, h, q.ple_taps, q.ple_dilation, eps)?,
            binding(&[(call as u64, 0), (0, 1)], &[]),
            TaskGrid {
                rows_per_task: 1,
                tasks_per_tile: hc,
                last_block_only: false,
            },
            workers,
            workers,
        )?;
        builder.int8_ready = false;
        Ok(())
    }

    /// Before a Qwen4 layer's mixer: its PLE, then its mixer of the streams (the block's input into
    /// `x_norm`).
    pub(crate) fn qwen4_before_mixer(
        &mut self,
        builder: &mut Builder,
        w: &LayerWeights<'_>,
        layer: usize,
        workers: usize,
    ) -> std::result::Result<(), ExecutionError> {
        let q4 = w
            .qwen4
            .as_ref()
            .ok_or_else(|| ExecutionError(format!("layer {layer}: no mixers of the streams")))?;
        if let Some(p) = &q4.ple {
            self.qwen4_ple(builder, p, layer, workers)?;
        }
        self.qwen4_hyper(builder, &q4.attn, true, workers)
    }

    /// The QSA indexer of an attention layer (`Qwen4MoeTextQSAIndexer`), after its K/V append and
    /// before its attention: `qk = index_qk_proj · x` (f32), the query heads, the raw key into
    /// the group's tail (the group's compressed key at its last token), the scores, the
    /// selection, which points `call` (the layer's attention) at the cache or at the
    /// gathered rows, then the gather (`arch::x86::execution::qsa`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen4_qsa(
        b: &mut Qwen4Buffers,
        q: Qwen4Shape,
        (h, eps): (usize, f32),
        (xn, packed): (Buffer, Buffer),
        builder: &mut Builder,
        w: &Qwen4IndexerWeights<'_>,
        mount: &super::lowering::LayerMount,
        call: *mut ex::abi::AttentionCall,
        rotary_ndims: usize,
        kv_heads: usize,
        head_dim: usize,
        workers: usize,
    ) -> std::result::Result<(), ExecutionError> {
        if builder.batch != 1 {
            return Err(ExecutionError("qwen4_moe: one row per block".into()));
        }
        let par_m1 = crate::jit::options::decode().pool_m1;
        let x = q.qsa;
        let width = (x.heads + 1) * x.dim;
        if mount.qsa_keys.is_null()
            || mount.qsa_tail.is_null()
            || mount.cos_f32.is_null()
            || w.q_norm.len() < x.dim
            || w.k_norm.len() < x.dim
            || b.qsa_qk.len() < width
            || rotary_ndims > x.dim
        {
            return Err(ExecutionError(
                "qwen4_moe: a QSA indexer of unexpected geometry".into(),
            ));
        }
        let selected = x.selected_max();
        if b.qsa_keys.len() < kv_heads * selected * head_dim || b.qsa_index.len() < selected {
            return Err(ExecutionError("qwen4_moe: QSA scratch too short".into()));
        }
        let qk = b.qsa_qk.as_mut_ptr();
        let qsa_call = ex::abi::QsaCall {
            position: &raw const builder.frame.position,
            qk,
            q: b.qsa_q.as_mut_ptr(),
            wq: w.q_norm.as_ptr(),
            wk: w.k_norm.as_ptr(),
            cos: mount.cos_f32,
            sin: mount.sin_f32,
            tail: mount.qsa_tail,
            keys: mount.qsa_keys,
            scores: b.qsa_scores.as_mut_ptr(),
            index: b.qsa_index.as_mut_ptr(),
            count: b.qsa_count.as_mut_ptr(),
            past: unsafe { b.qsa_count.as_mut_ptr().add(1) },
            attention: call,
            cache_keys: mount.keys,
            cache_values: mount.values,
            cache_stride: mount.stride,
            scratch_keys: b.qsa_keys.as_mut_ptr(),
            scratch_values: b.qsa_values.as_mut_ptr(),
            scratch_stride: selected * head_dim,
            stats: b.qsa_stats.as_mut_ptr(),
        };
        let spec = ex::abi::QsaSpec {
            heads: x.heads,
            dim: x.dim,
            half: rotary_ndims / 2,
            compress: x.compress,
            groups: x.groups(),
            eps,
            kv_heads,
            head_dim,
            tasks: workers,
        };
        if crate::jit::knobs::knobs().qsa_quant {
            // `Knobs::qsa_quant`: the indexer's projection in the projections' int8 / Q4 form.
            builder.f32_labels = Some(&["bf16-projection-f32-qsa"]);
            projections_f32(
                builder,
                xn,
                &[ProjectionF32 {
                    weights: w.qk,
                    output: F32Buffer {
                        ptr: qk,
                        len: width,
                    },
                    n: width,
                }],
                h,
                workers,
                par_m1,
                Pack::Already(packed),
            )?;
        } else {
            super::lowering::projection_f32_bf16(
                builder,
                xn,
                w.qk,
                F32Buffer {
                    ptr: qk,
                    len: width,
                },
                width,
                h,
                workers,
                par_m1,
                packed,
            )?;
        }
        let qsa_call = builder.keep(qsa_call) as u64;
        use ex::abi::QsaKernel as K;
        let grid = |tasks: usize| TaskGrid {
            rows_per_task: 1,
            tasks_per_tile: tasks,
            last_block_only: false,
        };
        builder.label("qsa-query");
        builder.grid(
            Native::qwen4_qsa(K::Query, spec)?,
            binding(&[(qsa_call, 0), (0, 1)], &[]),
            grid(x.heads),
            workers,
            workers,
        )?;
        builder.label("qsa-key");
        builder.once(
            Native::qwen4_qsa(K::Key, spec)?,
            binding(&[(qsa_call, 0)], &[]),
        )?;
        builder.label("qsa-score");
        builder.grid(
            Native::qwen4_qsa(K::Score, spec)?,
            binding(&[(qsa_call, 0), (0, 1)], &[]),
            grid(workers),
            workers,
            workers,
        )?;
        builder.label("qsa-select");
        builder.once(
            Native::qwen4_qsa(K::Select, spec)?,
            binding(&[(qsa_call, 0)], &[]),
        )?;
        builder.label("qsa-gather");
        builder.grid(
            Native::qwen4_qsa(K::Gather, spec)?,
            binding(&[(qsa_call, 0), (0, 1)], &[]),
            grid(workers),
            workers,
            workers,
        )?;
        builder.int8_ready = false;
        Ok(())
    }

    /// [`Self::qwen4_qsa`] on a block of several rows: the projection on the block GEMM, then the
    /// one-row kernels on one [`ex::abi::QsaCall`] per row (the row's position `position +
    /// row`): the queries, the keys of the rows in order (the groups they complete), each row's
    /// scores and selection. Then the block's attention mode: returns the cells of the rows the
    /// block kernel runs (every row sees every position: the block's rows, else 0) and of the rows
    /// [`ex::abi::QsaRowsAttention`] runs (the other case).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen4_qsa_rows(
        b: &mut Qwen4Buffers,
        q: Qwen4Shape,
        (h, eps): (usize, f32),
        (xn, packed): (Buffer, Buffer),
        builder: &mut Builder,
        w: &Qwen4IndexerWeights<'_>,
        mount: &super::lowering::LayerMount,
        rotary_ndims: usize,
        kv_heads: usize,
        head_dim: usize,
        workers: usize,
    ) -> std::result::Result<(*const usize, *const usize), ExecutionError> {
        let rows = builder.batch;
        let par_m1 = crate::jit::options::decode().pool_m1;
        let x = q.qsa;
        let width = (x.heads + 1) * x.dim;
        let selected = x.selected_max();
        let groups_stride = b.qsa_scores.len() / b.rows;
        if rows > b.rows
            || rows < 2
            || mount.qsa_keys.is_null()
            || mount.qsa_tail.is_null()
            || mount.cos_f32.is_null()
            || w.q_norm.len() < x.dim
            || w.k_norm.len() < x.dim
            || b.qsa_qk.len() < rows * width
            || rotary_ndims > x.dim
            || b.qsa_positions.len() < rows
            || b.qsa_row_stats.len() < 2 * rows
        {
            return Err(ExecutionError(
                "qwen4_moe: a QSA indexer of unexpected geometry".into(),
            ));
        }
        let gather = workers * 2 * selected * head_dim;
        if b.qsa_gather.len() < gather {
            b.qsa_gather = crate::core::avec::AVec::zeroed(gather);
        }
        let qk = b.qsa_qk.as_mut_ptr();
        // One dummy attention call per row: the one-row selection writes where it would point the
        // decode's attention.
        let dummies: Vec<ex::abi::AttentionCall> = (0..rows)
            .map(|_| ex::abi::AttentionCall {
                q: std::ptr::null(),
                keys: std::ptr::null(),
                values: std::ptr::null(),
                output: std::ptr::null_mut(),
                rows: std::ptr::null(),
                past: std::ptr::null(),
                kv_stride: 0,
                scale: 0.0,
                sink: 0.0,
                keys_r16: std::ptr::null(),
                values_r16: std::ptr::null(),
                segments: std::ptr::null(),
            })
            .collect();
        let dummies = keep_array(builder, &dummies)
            .cast::<ex::abi::AttentionCall>()
            .cast_mut();
        let calls: Vec<ex::abi::QsaCall> = (0..rows)
            .map(|r| unsafe {
                ex::abi::QsaCall {
                    position: b.qsa_positions.as_ptr().add(r),
                    qk: qk.add(r * width),
                    q: b.qsa_q.as_mut_ptr().add(r * x.heads * x.dim),
                    wq: w.q_norm.as_ptr(),
                    wk: w.k_norm.as_ptr(),
                    cos: mount.cos_f32,
                    sin: mount.sin_f32,
                    tail: mount.qsa_tail,
                    keys: mount.qsa_keys,
                    scores: b.qsa_scores.as_mut_ptr().add(r * groups_stride),
                    index: b.qsa_index.as_mut_ptr().add(r * selected),
                    count: b.qsa_count.as_mut_ptr().add(2 * r),
                    past: b.qsa_count.as_mut_ptr().add(2 * r + 1),
                    attention: dummies.add(r),
                    cache_keys: mount.keys,
                    cache_values: mount.values,
                    cache_stride: mount.stride,
                    scratch_keys: std::ptr::null_mut(),
                    scratch_values: std::ptr::null_mut(),
                    scratch_stride: 0,
                    stats: b.qsa_row_stats.as_mut_ptr().add(2 * r),
                }
            })
            .collect();
        if (x.groups() + 1) > groups_stride {
            return Err(ExecutionError("qwen4_moe: QSA scores too short".into()));
        }
        let calls = keep_array(builder, &calls) as u64;
        let spec = ex::abi::QsaSpec {
            heads: x.heads,
            dim: x.dim,
            half: rotary_ndims / 2,
            compress: x.compress,
            groups: x.groups(),
            eps,
            kv_heads,
            head_dim,
            tasks: workers,
        };
        if crate::jit::knobs::knobs().qsa_quant {
            builder.f32_labels = Some(&["bf16-projection-f32-qsa"]);
            projections_f32(
                builder,
                xn,
                &[ProjectionF32 {
                    weights: w.qk,
                    output: F32Buffer {
                        ptr: qk,
                        len: rows * width,
                    },
                    n: width,
                }],
                h,
                workers,
                par_m1,
                Pack::Already(packed),
            )?;
        } else {
            super::lowering::projection_f32_bf16(
                builder,
                xn,
                w.qk,
                F32Buffer {
                    ptr: qk,
                    len: rows * width,
                },
                width,
                h,
                workers,
                par_m1,
                packed,
            )?;
        }
        let grid = |tasks: usize| TaskGrid {
            rows_per_task: 1,
            tasks_per_tile: tasks,
            last_block_only: false,
        };
        builder.label("qsa-positions");
        builder.once(
            Native::qwen4_qsa_rows(QsaRows::Positions { rows }, spec)?,
            binding(
                &[
                    (&raw const builder.frame.position as u64, 0),
                    (b.qsa_positions.as_mut_ptr() as u64, 0),
                ],
                &[],
            ),
        )?;
        builder.label("qsa-query-rows");
        builder.grid(
            Native::qwen4_qsa_rows(QsaRows::Query, spec)?,
            binding(&[(calls, 0), (0, 1)], &[]),
            grid(x.heads),
            workers,
            workers,
        )?;
        builder.label("qsa-key-rows");
        builder.once(
            Native::qwen4_qsa_rows(QsaRows::Key, spec)?,
            binding(
                &[(calls, 0), (&raw const builder.frame.rows as u64, 0)],
                &[],
            ),
        )?;
        builder.label("qsa-score-rows");
        builder.grid(
            Native::qwen4_qsa_rows(QsaRows::Score, spec)?,
            binding(&[(calls, 0), (0, 1)], &[]),
            grid(workers),
            workers,
            workers,
        )?;
        builder.label("qsa-select-rows");
        builder.grid(
            Native::qwen4_qsa_rows(QsaRows::Select, spec)?,
            binding(&[(calls, 0), (0, 1)], &[]),
            grid(1),
            workers,
            workers,
        )?;
        let dense = builder.keep(0usize);
        let sparse = builder.keep(0usize);
        builder.label("qsa-mode");
        builder.once(
            Native::qwen4_qsa_rows(QsaRows::Mode, spec)?,
            binding(
                &[
                    (&raw const builder.frame.position as u64, 0),
                    (&raw const builder.frame.rows as u64, 0),
                    (dense as u64, 0),
                    (sparse as u64, 0),
                ],
                &[],
            ),
        )?;
        builder.int8_ready = false;
        Ok((dense, sparse))
    }

    /// Qwen4: the buffers, to read (the PLE's conv histories into a snapshot).
    pub fn qwen4_buffers(&self) -> Option<&Qwen4Buffers> {
        self.qwen4.as_ref()
    }

    /// Qwen4: the PLE e-buffers and conv histories (the host writes the former before every block).
    pub fn qwen4_buffers_mut(&mut self) -> Option<&mut Qwen4Buffers> {
        self.qwen4.as_mut()
    }
}

/// `values` copied into storage that lives as long as the program (eight-byte aligned).
fn keep_array<T: Copy>(builder: &mut Builder, values: &[T]) -> *const T {
    assert!(align_of::<T>() <= 8);
    let bytes = std::mem::size_of_val(values);
    let mut words = vec![0u64; bytes.div_ceil(8).max(1)];
    // SAFETY: `words` holds at least `bytes` bytes; `T: Copy`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr().cast::<u8>(),
            words.as_mut_ptr().cast::<u8>(),
            bytes,
        )
    };
    builder.keep_slice(&words).cast::<T>()
}

/// Qwen4's MTP: where its input stage reads and writes besides the scheduler's buffers.
#[derive(Clone, Copy)]
pub(crate) struct MtpInputMount {
    /// Zeros, `[max_batch][16]` f32: the logits of a unit injection (`2·σ(0) = 1`).
    pub zeros: *const f32,
    /// The rows of `fc_hidden`'s call, `hc` times the block's rows, written by the host before
    /// each launch.
    pub stream_rows: *const usize,
}

impl Scheduler {
    /// Qwen4's MTP input (vLLM `Qwen4ExpMultiTokenPredictor.forward`), on the block's rows: the
    /// streams hold `H` (the main model's after its last injection, or the previous draft
    /// step's); the call's tokens are the next tokens.
    /// - `hn = bf16((1 + w_h)·rms(H))` over the `hc · hidden` values of a row (one norm);
    /// - `streams = fc_hidden · hn` as `hc` rows per row (f32, written over `H`);
    /// - `x = embed(t)`, `x_norm = (1 + w_e)·rms(x)`, `x = fc_embedding · x_norm` (bf16);
    /// - `streams_s += x` (the injection kernel with zero logits: `2·σ(0) = 1`).
    pub(crate) fn qwen4_mtp_input(
        &mut self,
        builder: &mut Builder,
        w: &crate::jit::MtpWeights<'_>,
        embed: &[u16],
        mount: MtpInputMount,
        workers: usize,
    ) -> std::result::Result<(), ExecutionError> {
        let (h, eps) = (self.shape.hidden, self.shape.eps);
        let rows = builder.batch;
        let par_m1 = crate::jit::options::decode().pool_m1;
        let packed = Buffer {
            ptr: self.buffers.packed.as_mut_ptr(),
            len: self.buffers.packed.len(),
        };
        let x = self.buffers.x.as_mut_ptr();
        let xn = self.buffers.x_norm.as_mut_ptr();
        if embed.is_empty()
            || !embed.len().is_multiple_of(h)
            || self.buffers.x.len() < rows * h
            || self.buffers.x_norm.len() < rows * h
        {
            return Err(ExecutionError(
                "mtp: embedding or buffers of unexpected geometry".into(),
            ));
        }
        let tables = builder.keep(ex::math_data::TABLES) as u64;
        let (q, b) = self.qwen4_parts()?;
        let hc = q.hc;
        let hh = hc * h;
        if rows > b.rows || w.norm_hidden.len() != hh || w.norm_embedding.len() != h {
            return Err(ExecutionError("mtp: input of unexpected geometry".into()));
        }
        let (streams, hn) = (b.streams.as_mut_ptr(), b.hn.as_mut_ptr());
        // `pre_fc_norm_hidden`: one norm over the row's `hc · hidden` values.
        builder.label("mtp-hidden-norm");
        builder.grid(
            Native::qwen4_rows(Qwen4Rows::Norm { hc: 1, h: hh })?,
            binding(
                &[
                    (streams as u64, 0),
                    (w.norm_hidden.as_ptr() as u64, 0),
                    (hn as u64, 0),
                    (0, 1),
                ],
                &[eps],
            ),
            TaskGrid {
                rows_per_task: 1,
                tasks_per_tile: 1,
                last_block_only: false,
            },
            workers,
            workers,
        )?;
        // `fc_hidden` on each stream: the `hc · rows` rows of `hn` as `[hc · rows][hidden]`, into
        // the streams.
        {
            let shape = GemmShape { k: h, n: h };
            shape.check().map_err(|e| ExecutionError(e.to_string()))?;
            if w.fc_hidden.len() < crate::jit::int8::weight_len(h, h) {
                return Err(ExecutionError(
                    "mtp: fc_hidden of unexpected geometry".into(),
                ));
            }
            let plan = crate::jit::arch::gemm_plan(shape, hc * rows);
            if plan.opts.matrix {
                return Err(ExecutionError(
                    "mtp: no matrix-engine plan for fc_hidden".into(),
                ));
            }
            let kernel = crate::jit::gemm::get_or_compile(
                shape,
                plan.tile,
                plan.opts,
                false,
                crate::jit::emit::AFormat::Bf16,
            )
            .map_err(|e| ExecutionError(e.to_string()))?
            .ok_or_else(|| ExecutionError("mtp: fc_hidden kernel refused".into()))?;
            let activations: *const u8 = if crate::jit::int8::gemm(h, h) {
                if crate::jit::int8::a_bytes(hc * rows, h) > packed.len * 2 {
                    return Err(ExecutionError(
                        "mtp: int8 activation buffer too short".into(),
                    ));
                }
                let call = builder.keep(ex::abi::PackCall {
                    source: hn,
                    dest: packed.ptr,
                    rows: mount.stream_rows,
                });
                builder.label("mtp-quantize-streams");
                builder.grid(
                    Native::int8_quantize(h)?,
                    binding(&[(call as u64, 0), (0, 1)], &[]),
                    TaskGrid {
                        rows_per_task: 1,
                        tasks_per_tile: hc,
                        last_block_only: false,
                    },
                    workers,
                    if par_m1 { workers } else { 1 },
                )?;
                packed.ptr.cast()
            } else {
                hn.cast()
            };
            let call = builder.keep(ex::abi::Bf16Call {
                activations,
                weights: w.fc_hidden.as_ptr(),
                output: streams.cast(),
                rows: 0,
                row_count: mount.stream_rows,
            });
            // `rows · hc · tiles` tasks cover the `⌈hc · rows / mr⌉ · tiles` of the call; the
            // others find no tile.
            builder.label("mtp-fc-hidden");
            builder.grid(
                Native::bf16_tile_selector(&kernel)?,
                binding(&[(call as u64, 0), (0, 1)], &[]),
                TaskGrid {
                    rows_per_task: 1,
                    tasks_per_tile: hc * kernel.n_tile_count(),
                    last_block_only: false,
                },
                workers,
                if par_m1 { workers } else { 1 },
            )?;
            builder.int8_ready = false;
        }
        // The next tokens' embedding, normed, through `fc_embedding`.
        let mut args = binding(
            &[
                (0, 4),
                (embed.as_ptr() as u64, 0),
                (x as u64, h * 2),
                (h as u64, 0),
            ],
            &[],
        );
        args.argument_bases[0] = (&raw const builder.frame.token_cursor).cast();
        builder.label("mtp-token-embedding");
        builder.rows(Native::embedding()?, args, 1, 1)?;
        super::lowering::norm(
            builder,
            &self.norm_hidden,
            Buffer {
                ptr: x,
                len: rows * h,
            },
            w.norm_embedding,
            Buffer {
                ptr: xn,
                len: rows * h,
            },
            h,
            eps,
            super::lowering::elem_team(workers),
        )?;
        super::lowering::projections(
            builder,
            Buffer {
                ptr: xn,
                len: rows * h,
            },
            &[super::lowering::Projection {
                weights: w.fc_embedding,
                output: Buffer {
                    ptr: x,
                    len: rows * h,
                },
                n: h,
            }],
            h,
            workers,
            par_m1,
            Pack::Into(packed),
        )?;
        builder.int8_ready = false;
        // `streams_s += x`, unit weight.
        builder.label("mtp-embedding-into-streams");
        builder.grid(
            Native::qwen4_rows(Qwen4Rows::Inject { hc, h, zero_len: 0 })?,
            binding(
                &[
                    (tables, 0),
                    (streams as u64, 0),
                    (x as u64, 0),
                    (mount.zeros as u64, 0),
                    (0, 0),
                    (0, 1),
                ],
                &[1.0 / hc as f32],
            ),
            TaskGrid {
                rows_per_task: 1,
                tasks_per_tile: hc,
                last_block_only: false,
            },
            workers,
            workers,
        )
    }
}
