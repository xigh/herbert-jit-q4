//! Qwen4's MTP (multi-token prediction) on the runner: the draft layer's own K/V and QSA tail, its
//! two regimes, the verification regime (the model on a few rows, the head on each), and the copy
//! of the recurrent states a rejected draft is rolled back from.
//!
//! Positions as vLLM's (`target_dependent_ar/speculator.py`): the MTP row `(H_i, x_{i+1})` is at
//! position `i`, `H_i` the main model's streams after its last injection at position `i`.

use super::*;
use crate::jit::execution::build::{Builder, Mounted};
use crate::jit::execution::Executor;
use crate::jit::schedule::lowering::LayerMount;
use crate::jit::schedule::qwen4::MtpInputMount;
use crate::pool::thread_pool::global_pool;

fn error(e: impl std::fmt::Display) -> HerbertError {
    HerbertError::Backend(e.to_string())
}

/// What the MTP adds to a [`Runner`].
pub(crate) struct MtpState {
    /// Drafts per verification.
    pub draft: usize,
    /// Rows of the verification regime and of the narrow MTP regime.
    pub width: usize,
    /// The MTP layer's keys, values and compressed QSA keys, as one attention layer of
    /// [`Runner::kv`].
    kv: crate::core::avec::AVec<u16>,
    /// Its incomplete QSA group's raw keys, `[compress][dim]` f32.
    tail: crate::core::avec::AVec<f32>,
    /// The MTP's logits (last row) and greedy token.
    logits: crate::core::avec::AVec<u16>,
    argmax: Box<u32>,
    /// `[max_batch][16]` zeros: the logits of the unit injection of the embedding into the
    /// streams.
    zeros: crate::core::avec::AVec<f32>,
    /// `hc` times the rows of the launch (`fc_hidden`'s call).
    stream_rows: Box<usize>,
    /// The verification's logits `[width][padded]` and greedy tokens `[width]`.
    verify_logits: crate::core::avec::AVec<u16>,
    verify_argmax: crate::core::avec::AVec<u32>,
    /// The state before a verification: the DeltaNet states, the PLE's histories, the QSA tails,
    /// the position.
    snap_conv: Vec<f32>,
    snap_rec: Vec<f32>,
    snap_ple: Vec<f32>,
    snap_ngram: Vec<(Vec<u32>, usize)>,
    snap_tail: Vec<f32>,
    snap_pos: usize,
}

impl MtpState {
    /// The verification's head: `(logits, padded vocabulary, argmax)`.
    pub(super) fn verify_head(&mut self) -> (*mut u16, usize, *mut u32) {
        let padded = self.verify_logits.len() / self.width;
        (
            self.verify_logits.as_mut_ptr(),
            padded,
            self.verify_argmax.as_mut_ptr(),
        )
    }
}

/// The counts of a generation with drafts.
#[derive(Clone, Debug, Default)]
pub struct MtpStats {
    /// Verifications run.
    pub cycles: usize,
    /// Per draft position `k` (0-based): drafts proposed at `k` (those before all accepted).
    pub proposed: Vec<usize>,
    /// Per draft position: drafts accepted.
    pub accepted: Vec<usize>,
    /// Rows already known fed again in a verification (after a rollback).
    pub reverified: usize,
    /// Of those, the rows whose greedy token differed from the known one (0 when the block's rows
    /// keep their bits).
    pub reverify_mismatch: usize,
    /// Rollbacks (a draft rejected).
    pub rollbacks: usize,
    /// Known rows fed alone, outside a verification (too many for a block with the drafts).
    pub commits: usize,
    /// Seconds in the verifications.
    pub verify_s: f64,
    /// Seconds in the MTP layer.
    pub mtp_s: f64,
    /// Seconds in the state copies (take and restore).
    pub copy_s: f64,
    /// `Knobs::mtp_adapt`: the pauses of the drafts (16 tokens each) the low acceptance started.
    pub rests: usize,
    /// `Knobs::mtp_inline`: the tokens emitted with the drafts before they stopped (`None`: drafts
    /// throughout).
    pub inline_off: Option<usize>,
}

impl Runner {
    /// Qwen4: reserve the MTP's state (`draft` drafts per verification); before
    /// [`Self::mount_execution`], which then mounts its regimes when the weights carry an MTP.
    pub fn enable_mtp(&mut self, draft: usize) -> Result<()> {
        let q = self.shape.qwen4.ok_or_else(|| error("mtp: Qwen4 only"))?;
        if draft == 0 {
            self.mtp = None;
            return Ok(());
        }
        let width = (2 * draft + 2).min(self.sched.max_batch());
        if width < draft + 1 {
            return Err(error(format!(
                "mtp: {draft} drafts need blocks of {} rows, the runner holds {}",
                draft + 1,
                self.sched.max_batch()
            )));
        }
        let head_dim = self.shape.head_dim;
        let stride = self.kv_reserve_tokens * head_dim;
        let kv = 2 * self.shape.n_kv_heads * stride + self.qsa_words * self.kv_reserve_tokens;
        let padded = self.logits.len();
        let ple: usize = self
            .sched
            .qwen4_buffers()
            .map_or(0, |b| b.ple_state.iter().map(|v| v.len()).sum());
        self.mtp = Some(Box::new(MtpState {
            draft,
            width,
            kv: crate::core::avec::AVec::zeroed(kv),
            tail: crate::core::avec::AVec::zeroed(q.qsa.compress * q.qsa.dim),
            logits: crate::core::avec::AVec::zeroed(padded),
            argmax: Box::new(0),
            zeros: crate::core::avec::AVec::zeroed(self.sched.max_batch() * 16),
            stream_rows: Box::new(0),
            verify_logits: crate::core::avec::AVec::zeroed(width * padded),
            verify_argmax: crate::core::avec::AVec::zeroed(width),
            snap_conv: vec![0.0; self.dn_conv.len()],
            snap_rec: vec![0.0; self.dn_recurrent.len()],
            snap_ple: vec![0.0; ple],
            snap_ngram: self.ngram_context(),
            snap_tail: vec![0.0; self.qsa_tail.len()],
            snap_pos: 0,
        }));
        eprintln!(
            "[mtp] {draft} draft(s) per verification, blocks of {width} rows, {:.1} MiB of MTP K/V",
            (2 * kv) as f64 / (1u64 << 20) as f64
        );
        Ok(())
    }

    /// Drafts per verification, 0 without the MTP mounted.
    pub fn mtp_draft(&self) -> usize {
        match (
            &self.mtp,
            self.execution.as_ref().and_then(|e| e.verify.as_ref()),
        ) {
            (Some(m), Some(_)) => m.draft,
            _ => 0,
        }
    }

    /// Rows of the verification regime.
    pub fn mtp_width(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.width)
    }

    /// The MTP layer lowered at `width` rows: its input, its layer, its last mixer, the head, the
    /// greedy token.
    pub(super) fn lower_mtp_regime(
        &mut self,
        w: &ModelWeights<'_>,
        m: &crate::jit::MtpWeights<'_>,
        mode: Executor,
        width: usize,
    ) -> Result<Option<Mounted>> {
        let workers = global_pool().num_workers();
        let mut builder = Builder::new(width).map_err(error)?;
        let st = self.mtp.as_mut().ok_or_else(|| error("mtp: no state"))?;
        let input = MtpInputMount {
            zeros: st.zeros.as_ptr(),
            stream_rows: &raw const *st.stream_rows,
        };
        self.sched
            .qwen4_mtp_input(&mut builder, m, w.embed, input, workers)
            .map_err(error)?;
        let l = m.layer;
        if !matches!(l.mixer, Mixer::Attention) || l.head_dim != self.shape.head_dim {
            return Err(error(
                "mtp: its layer is not an attention layer of the model's geometry",
            ));
        }
        let stride = self.kv_reserve_tokens * l.head_dim;
        let nkv = self.shape.n_kv_heads;
        let (_, cos, sin) = self
            .ropes
            .iter()
            .find(|(rn, _, _)| *rn == l.rotary_ndims)
            .ok_or_else(|| error("mtp: no RoPE table"))?;
        let keys = st.kv.as_mut_ptr();
        let mount = LayerMount {
            keys,
            values: unsafe { keys.add(nkv * stride) },
            keys_r16: std::ptr::null_mut(),
            values_r16: std::ptr::null_mut(),
            stride,
            capacity: self.kv_reserve_tokens,
            cos: cos.as_ptr(),
            sin: sin.as_ptr(),
            write: true,
            qsa_keys: if self.qsa_words > 0 {
                unsafe { keys.add(2 * nkv * stride).cast::<f32>() }
            } else {
                std::ptr::null_mut()
            },
            qsa_tail: if self.qsa_words > 0 {
                st.tail.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            },
            cos_f32: self.qsa_rope.0.as_ptr(),
            sin_f32: self.qsa_rope.1.as_ptr(),
        };
        self.sched
            .lower_attention_layer(&mut builder, l, mount, self.n_layers, workers)
            .map_err(error)?;
        let argmax: *mut u32 = &raw mut *st.argmax;
        // `--tune mtp.vocab=N`: the draft among the first N tokens (the head's first rows: its
        // blocks of 16 rows in order).
        let cap = crate::jit::knobs::knobs().mtp_vocab;
        let (head, logits, true_vocab) = if cap > 0 && cap < self.vocab {
            let n = cap.next_multiple_of(crate::jit::ir::ROWS_INTERLEAVED);
            if crate::jit::int8::q4_for(n) != crate::jit::int8::q4_for(st.logits.len())
                || crate::jit::int8::q4_s16(n, self.shape.hidden)
                    != crate::jit::int8::q4_s16(st.logits.len(), self.shape.hidden)
                || crate::jit::int8::gemm(n, self.shape.hidden)
                    != crate::jit::int8::gemm(st.logits.len(), self.shape.hidden)
            {
                return Err(error("mtp.vocab: the head's first rows are not of the head's format (--q4-head-int8?)"));
            }
            (
                &w.lm_head[..crate::jit::int8::weight_len(n, self.shape.hidden)],
                &mut st.logits[..n],
                cap,
            )
        } else {
            (w.lm_head, &mut st.logits[..], self.vocab)
        };
        self.sched
            .lower_output(
                &mut builder,
                w.final_norm,
                (head, w.lm_head_format),
                None,
                logits,
                true_vocab,
                argmax,
                workers,
                Some(&m.mixer),
            )
            .map_err(error)?;
        self.sched
            .qwen4_flush(&mut builder, workers)
            .map_err(error)?;
        let spin = (mode == Executor::SpmdHybrid).then_some(self.execution_options.hybrid_spin);
        Ok(Some(
            builder
                .finish_with_instrumentation(
                    self.kv_reserve_tokens.div_ceil(width),
                    spin,
                    false,
                    false,
                    false,
                    false,
                )
                .map_err(error)?,
        ))
    }

    /// Run the MTP layer on `tokens.len()` rows from `position`: row `r` reads the streams' row `r`
    /// and the embedding of `tokens[r]`. `wide`: the prefill's regime. The last row's draft.
    pub fn mtp_run(&mut self, tokens: &[u32], position: usize, wide: bool) -> Result<u32> {
        let hc = self.shape.qwen4.map_or(0, |q| q.hc);
        let team = self
            .execution_options
            .participants(wide, global_pool().num_workers())
            .map_err(error)?;
        if self.execution_session.needs_reset() {
            return Err(error("SPMD state needs reset or restoration"));
        }
        if position + tokens.len() > self.kv_reserve_tokens {
            return Err(error("mtp: beyond the reserved positions"));
        }
        self.mtp_slots(tokens.len());
        let st = self.mtp.as_mut().ok_or_else(|| error("mtp: not enabled"))?;
        *st.stream_rows = hc * tokens.len();
        let execution = self
            .execution
            .as_mut()
            .ok_or_else(|| error("not mounted"))?;
        let mounted = if wide {
            execution.mtp_wide.as_mut()
        } else {
            execution.mtp_narrow.as_mut()
        }
        .ok_or_else(|| error("mtp: regime not mounted"))?;
        if tokens.is_empty() || tokens.len() > mounted.frame_batch() {
            return Err(error(format!(
                "mtp: {} rows for a regime of {}",
                tokens.len(),
                mounted.frame_batch()
            )));
        }
        mounted.frame.tokens = tokens.as_ptr();
        mounted.frame.total_tokens = tokens.len();
        mounted.frame.position = position;
        mounted.frame.processed = 0;
        mounted.frame.head = 1;
        unsafe {
            mounted.program.run_spmd(
                global_pool(),
                &mut self.execution_session,
                &mounted.bindings,
                1,
                team,
                None,
            )
        }
        .map_err(error)?;
        Ok(*st.argmax)
    }

    /// The verification: `tokens` (at most the regime's rows) through the model from the current
    /// position, the head on every row; the greedy token of each row. The position advances by
    /// `tokens.len()`.
    pub fn mtp_verify(&mut self, tokens: &[u32]) -> Result<&[u32]> {
        let team = self
            .execution_options
            .participants(false, global_pool().num_workers())
            .map_err(error)?;
        if self.execution_session.needs_reset() {
            return Err(error("SPMD state needs reset or restoration"));
        }
        if self.pos + tokens.len() > self.kv_reserve_tokens {
            return Err(error("mtp: verification beyond the reserved positions"));
        }
        let ple_inputs = self.qwen4_inputs();
        let emitted = self.ngram_emitted();
        self.mtp_slots(tokens.len());
        let execution = self
            .execution
            .as_mut()
            .ok_or_else(|| error("not mounted"))?;
        let mounted = execution
            .verify
            .as_mut()
            .ok_or_else(|| error("mtp: verification not mounted"))?;
        if tokens.is_empty() || tokens.len() > mounted.frame_batch() {
            return Err(error(format!(
                "mtp: {} rows for a verification of {}",
                tokens.len(),
                mounted.frame_batch()
            )));
        }
        if !emitted {
            super::mounted::qwen4_feed_rows(&mut self.qwen4_ngram, &ple_inputs, tokens);
        }
        mounted.frame.tokens = tokens.as_ptr();
        mounted.frame.total_tokens = tokens.len();
        mounted.frame.position = self.pos;
        mounted.frame.processed = 0;
        mounted.frame.head = 1;
        let result = unsafe {
            mounted.program.run_spmd(
                global_pool(),
                &mut self.execution_session,
                &mounted.bindings,
                1,
                team,
                None,
            )
        };
        self.pos = mounted.frame.position;
        result.map_err(error)?;
        self.argmax_valid = false;
        let st = self.mtp.as_ref().ok_or_else(|| error("mtp: not enabled"))?;
        Ok(&st.verify_argmax[..tokens.len()])
    }

    /// The experts by slot of a block of a few rows: the rows `0..n` of the launch flagged.
    fn mtp_slots(&mut self, n: usize) {
        if let Some(b) = self.sched.qwen4_buffers_mut() {
            for (r, a) in b.slot_active.iter_mut().enumerate() {
                *a = usize::from(r < n);
            }
        }
    }

    /// The verification's logits of row `r`, `vocab` long.
    pub fn mtp_verify_logits(&self, r: usize) -> &[u16] {
        let st = self.mtp.as_ref().expect("mtp enabled");
        let padded = st.verify_logits.len() / st.width;
        &st.verify_logits[r * padded..r * padded + self.vocab]
    }

    /// The MTP's logits (its last row), `vocab` long.
    pub fn mtp_logits(&self) -> &[u16] {
        let st = self.mtp.as_ref().expect("mtp enabled");
        &st.logits[..self.vocab]
    }

    /// The streams' rows `from..from + n` moved to rows `0..n` (`[hc · hidden]` f32 each).
    pub fn mtp_streams_shift(&mut self, from: usize, n: usize) {
        if from == 0 || n == 0 {
            return;
        }
        let hh = self.shape.qwen4.map_or(0, |q| q.hc) * self.shape.hidden;
        if let Some(b) = self.sched.qwen4_buffers_mut() {
            b.streams.copy_within(from * hh..(from + n) * hh, 0);
        }
    }

    /// The streams' row `r` (`[hc · hidden]` f32), copied out: the main model's streams of a row
    /// whose MTP row waits for the token after it (the server's prompt, its last row).
    pub fn mtp_streams_row(&self, r: usize) -> Vec<f32> {
        let hh = self.shape.qwen4.map_or(0, |q| q.hc) * self.shape.hidden;
        self.sched
            .qwen4_buffers()
            .map_or(Vec::new(), |b| b.streams[r * hh..(r + 1) * hh].to_vec())
    }

    /// `row` ([`Self::mtp_streams_row`]) written back as the streams' row 0.
    pub fn mtp_streams_put(&mut self, row: &[f32]) {
        if let Some(b) = self.sched.qwen4_buffers_mut() {
            b.streams[..row.len()].copy_from_slice(row);
        }
    }

    /// The MTP's K/V rows of the first `n` positions, range by range (as `Runner::kv_rows`: each
    /// head's keys, its values, then the compressed QSA keys), in [`MtpState::kv`].
    fn mtp_kv_rows(&self, n: usize, mut f: impl FnMut(std::ops::Range<usize>)) {
        if self.mtp.is_none() {
            return;
        }
        let (nkv, hd) = (self.shape.n_kv_heads, self.shape.head_dim);
        let stride = self.kv_reserve_tokens * hd;
        for half in 0..2 {
            for h in 0..nkv {
                let at = (half * nkv + h) * stride;
                f(at..at + n * hd);
            }
        }
        if self.qsa_words > 0 {
            let at = 2 * nkv * stride;
            f(at..at + n * self.qsa_words);
        }
    }

    /// Words of the MTP's K/V a lane holds (the whole reservation), 0 without the MTP.
    pub fn mtp_lane_len(&self) -> usize {
        let mut len = 0;
        self.mtp_kv_rows(self.kv_reserve_tokens, |r| len += r.len());
        len
    }

    /// The MTP's K/V and `lane`'s exchanged over the first `n` positions (with
    /// [`Runner::lane_swap`]: a conversation's drafts read its own rows).
    pub fn mtp_lane_swap(&mut self, lane: &mut [u16], n: usize) {
        let n = n.min(self.kv_reserve_tokens);
        let cap = self.kv_reserve_tokens;
        let mut ranges = Vec::new();
        self.mtp_kv_rows(cap, |r| ranges.push(r));
        let Some(st) = self.mtp.as_mut() else { return };
        let mut at = 0;
        for r in ranges {
            let rows = r.len() / cap * n;
            st.kv[r.start..r.start + rows].swap_with_slice(&mut lane[at..at + rows]);
            at += r.len();
        }
    }

    /// The MTP's K/V of the first `n` positions, copied out (a pin of the server); empty without
    /// the MTP.
    pub fn mtp_kv_save(&self, n: usize) -> Vec<u16> {
        let n = n.min(self.kv_reserve_tokens);
        let mut out = Vec::new();
        let Some(st) = self.mtp.as_ref() else {
            return out;
        };
        self.mtp_kv_rows(n, |r| out.extend_from_slice(&st.kv[r]));
        out
    }

    /// [`Self::mtp_kv_save`]`(n)`'s words written back over the first `n` positions of the MTP's
    /// K/V.
    pub fn mtp_kv_put(&mut self, n: usize, words: &[u16]) {
        let n = n.min(self.kv_reserve_tokens);
        let mut ranges = Vec::new();
        self.mtp_kv_rows(n, |r| ranges.push(r));
        let Some(st) = self.mtp.as_mut() else { return };
        if ranges.iter().map(|r| r.len()).sum::<usize>() != words.len() {
            return;
        }
        let mut at = 0;
        for r in ranges {
            let len = r.len();
            st.kv[r].copy_from_slice(&words[at..at + len]);
            at += len;
        }
    }

    /// The MTP's incomplete QSA group (its raw keys), as a [`Recurrence`] keeps it; empty without
    /// the MTP.
    pub(super) fn mtp_tail(&self) -> &[f32] {
        self.mtp.as_ref().map_or(&[], |st| &st.tail[..])
    }

    /// [`Self::mtp_tail`] written back.
    pub(super) fn mtp_tail_put(&mut self, tail: &[f32]) {
        if let Some(st) = self.mtp.as_mut() {
            if st.tail.len() == tail.len() {
                st.tail.copy_from_slice(tail);
            }
        }
    }

    /// The state a rejected draft is rolled back to, taken: the DeltaNet states, the PLE's
    /// histories, the main QSA tails and the position (the K/V rows beyond it are rewritten
    /// before they are read).
    pub fn mtp_take(&mut self) -> Result<()> {
        let st = self.mtp.as_mut().ok_or_else(|| error("mtp: not enabled"))?;
        par_copy(&mut st.snap_rec, &self.dn_recurrent);
        st.snap_conv.copy_from_slice(&self.dn_conv);
        if let Some(b) = self.sched.qwen4_buffers() {
            let mut at = 0;
            for v in &b.ple_state {
                st.snap_ple[at..at + v.len()].copy_from_slice(v);
                at += v.len();
            }
        }
        let mut snap = std::mem::take(&mut st.snap_ngram);
        self.ngram_context_into(&mut snap);
        let st = self.mtp.as_mut().ok_or_else(|| error("mtp: not enabled"))?;
        st.snap_ngram = snap;
        st.snap_tail.copy_from_slice(&self.qsa_tail);
        st.snap_pos = self.pos;
        Ok(())
    }

    /// Back to the state [`Self::mtp_take`] took.
    pub fn mtp_restore(&mut self) -> Result<()> {
        let st = self.mtp.as_ref().ok_or_else(|| error("mtp: not enabled"))?;
        par_copy(&mut self.dn_recurrent, &st.snap_rec);
        self.dn_conv.copy_from_slice(&st.snap_conv);
        if let Some(b) = self.sched.qwen4_buffers_mut() {
            let mut at = 0;
            for v in &mut b.ple_state {
                let n = v.len();
                v.copy_from_slice(&st.snap_ple[at..at + n]);
                at += n;
            }
        }
        let snap = std::mem::take(&mut self.mtp.as_mut().expect("mtp enabled").snap_ngram);
        self.ngram_set_context(&snap);
        let st = self.mtp.as_mut().expect("mtp enabled");
        st.snap_ngram = snap;
        self.qsa_tail.copy_from_slice(&st.snap_tail);
        self.pos = st.snap_pos;
        self.argmax_valid = false;
        Ok(())
    }

    /// A new conversation: the MTP's QSA tail cleared (its K/V is rewritten before it is read).
    pub(super) fn mtp_reset(&mut self) {
        if let Some(st) = self.mtp.as_mut() {
            st.tail.fill(0.0);
        }
    }
}

/// `dst = src` on a few threads (the 60 MB of the DeltaNet states).
fn par_copy(dst: &mut [f32], src: &[f32]) {
    let threads = 8usize;
    let chunk = dst.len().div_ceil(threads).max(1 << 16);
    std::thread::scope(|s| {
        for (d, c) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
            s.spawn(move || d.copy_from_slice(c));
        }
    });
}
