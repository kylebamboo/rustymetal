//! Cache-transaction boundaries for the decoder logits forward.

use super::{KvCache, LlamaModel};
use crate::linear::Call;
use crate::nanbeige::NanbeigeLoop;
use crate::{Array, Result};

impl LlamaModel {
    /// Logits for `tokens` appended after the cached ones: [T, vocab], or [1, vocab] for
    /// the last position only. Builds a lazy graph and extends `cache` with it (the cache's
    /// arrays are evaluated together with the logits). An attached [`LlamaModel::adapter`]
    /// is applied (docs/FP_CONTRACT.md "LoRA").
    ///
    /// When the cache's mode bounds the tokens per call ([`KvCacheConfig::chunk`](crate::kvcache::KvCacheConfig::chunk)), longer
    /// inputs run as consecutive chunks, each evaluated before the next (bounded activation
    /// memory); the rows equal one call's rows (docs/FP_CONTRACT.md "KV cache modes", chunked
    /// prefill). Such a chunked call is atomic: if any chunk fails, the cache is rolled back
    /// to its state before the call (docs/inference.md; `KvEstimate::checkpoint_bytes`).
    ///
    /// A call that runs as one chunk (decode steps, and every call when the mode has no
    /// chunk) is not atomic: it extends `cache` as it builds the lazy graph and the caller's
    /// evaluation computes the new rows. If that evaluation fails, the cache holds the call's
    /// pending rows: evaluate them again or discard the cache. (A hybrid's multi-token call
    /// evaluates here, with its linear states, and is atomic.)
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool) -> Result<Array> {
        if !cache.mtp_capture_enabled() {
            return self.forward_in(tokens, cache, last_only, Call::Own, None);
        }
        let previous = cache.take_mtp_hidden();
        let out = self.forward_in(tokens, cache, last_only, Call::Own, None);
        if out.is_err() {
            let _ = cache.take_mtp_hidden();
            if let Some(previous) = previous {
                cache.set_mtp_hidden(previous);
            }
        }
        out
    }

    pub(crate) fn forward_nanbeige_request(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        last_only: bool,
        schedule: NanbeigeLoop,
    ) -> Result<Array> {
        self.forward_in(tokens, cache, last_only, Call::Own, Some(schedule))
    }

    /// Embedding rows `[tokens.len(), hidden]` for `tokens`, splicing attached vision/audio
    /// projector rows for any media token IDs.
    pub(crate) fn embed_with_media(&self, tokens: &[u32], dev: crate::Device) -> Result<Array> {
        crate::vision::mm_splice::embed(self, tokens, dev)
    }
}
