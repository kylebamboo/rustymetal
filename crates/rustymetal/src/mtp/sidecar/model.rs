use super::super::{PrunedDraftHead, PrunedDraftHeadMode, pruned_head_tokenizer_sha256};
use crate::kvcache::KvCache;
pub use crate::nn::draft_checkpoint::DRAFT_HEAD_ARCH;
use crate::nn::draft_checkpoint::DraftArtifact;
use crate::nn::{Linear, LlamaModel};
use crate::sha256::format_hex;
use crate::tokenizer::Tokenizer;
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const WINDOW: u32 = 1024;
const EPS: f32 = 1e-5;
pub(super) const NAMES: [&str; 10] = [
    "fc_fuse.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_o.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "draft_norm.weight",
    "proj_out.weight",
];

pub(super) struct Layout {
    pub target_width: usize,
    pub width: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub geglu: bool,
}

impl Layout {
    fn head_dim(&self) -> usize {
        self.width / self.heads
    }

    pub(super) fn shapes(&self) -> Result<Vec<Vec<usize>>> {
        let d = self.width;
        let f = self.ffn;
        let h = self.target_width;
        if d == 0
            || f == 0
            || h == 0
            || self.heads == 0
            || self.kv_heads == 0
            || !d.is_multiple_of(self.heads)
            || !self.heads.is_multiple_of(self.kv_heads)
            || self.head_dim() * self.kv_heads >= 1024
        {
            return Err(Error::Format(
                "draft head: invalid mixer dimensions or KV exceeds 4 MiB per slot".into(),
            ));
        }
        let kv = self.head_dim() * self.kv_heads;
        let fusion = h
            .checked_mul(2)
            .ok_or_else(|| Error::Format("draft head: fusion width overflows".into()))?;
        let mut shapes = vec![
            vec![d, fusion],
            vec![d, d],
            vec![kv, d],
            vec![kv, d],
            vec![d, d],
            vec![f, d],
            vec![f, d],
            vec![d, f],
            vec![d],
        ];
        if d != h {
            shapes.push(vec![h, d]);
        }
        Ok(shapes)
    }
}

pub(super) fn vocabulary(target: &LlamaModel) -> usize {
    target
        .head_post()
        .vocab_slice
        .unwrap_or(target.config.vocab_size)
}

pub(super) fn target_arch(target: &LlamaModel) -> String {
    target.effective_sampling_arch().map_or_else(
        || format!("{:?}", target.arch_id()).to_ascii_lowercase(),
        |arch| arch.as_str().to_owned(),
    )
}

/// A validated sidecar using the target's embeddings and output projection.
pub struct SidecarDraftHead {
    pub(super) layout: Layout,
    pub(super) weights: Vec<Linear>,
    pub(super) shortlist: Option<PrunedDraftHead>,
    adapter_saved_digest: Option<String>,
    adapter_digest: Option<String>,
    warned_adapter: AtomicBool,
}

pub(crate) fn hidden_rows(h: &Array, target_width: usize) -> Result<Array> {
    match h.shape() {
        [rows, width] if *rows > 0 && *width == target_width => Ok(h.clone()),
        [1, rows, width] if *rows > 0 && *width == target_width => h.try_reshape(&[*rows, *width]),
        shape => Err(Error::InvalidArgument(format!(
            "draft head: expected hidden rows [T, {target_width}] or [1, T, {target_width}], got {shape:?}"
        ))),
    }
}

impl SidecarDraftHead {
    pub fn weight_bytes(&self) -> usize {
        let mut arrays = Vec::new();
        for weight in &self.weights {
            crate::mtp::lin_arrays(weight, &mut arrays);
        }
        if let Some(shortlist) = &self.shortlist {
            shortlist.weight_arrays(&mut arrays);
        }
        arrays
            .iter()
            .map(|a| a.size().saturating_mul(a.dtype().size()))
            .sum()
    }

    pub fn kv_bytes_per_slot(&self) -> usize {
        WINDOW as usize * self.layout.kv_heads * self.layout.head_dim() * 2 * Dtype::BF16.size()
    }

    pub fn recognizes(path: &Path) -> Result<bool> {
        DraftArtifact::recognizes(path)
    }

    pub fn artifact_bytes(path: &Path) -> Result<u64> {
        DraftArtifact::artifact_bytes(path)
    }

    pub fn load(
        path: &Path,
        target: &LlamaModel,
        tok: &Tokenizer,
        mode: Option<PrunedDraftHeadMode>,
        table: Option<&Path>,
    ) -> Result<Self> {
        Self::load_with_wsp_digest(path, target, tok, mode, table, target.wsp_patch_digest())
    }

    #[doc(hidden)]
    pub fn load_with_wsp_digest(
        path: &Path,
        target: &LlamaModel,
        tok: &Tokenizer,
        mode: Option<PrunedDraftHeadMode>,
        table: Option<&Path>,
        wsp_digest: Option<[u8; 32]>,
    ) -> Result<Self> {
        if !Self::recognizes(path)? {
            return Err(Error::InvalidArgument(
                "--draft-head requires a rustymetal.draft_head sidecar".into(),
            ));
        }
        let artifact = DraftArtifact::open(path, target.device)?;
        let tok_sha = pruned_head_tokenizer_sha256(tok);
        let vocab = vocabulary(target);
        let width = target.config.hidden_size;
        for (key, matches) in [
            (
                "target_arch",
                artifact.string("target_arch") == Some(target_arch(target).as_str()),
            ),
            (
                "target_hidden_size",
                artifact.int("target_hidden_size") == Some(width),
            ),
            (
                "vocab_size_unpadded",
                artifact.int("vocab_size_unpadded") == Some(vocab),
            ),
            (
                "tokenizer_sha256",
                artifact.string("tokenizer_sha256") == Some(format_hex(&tok_sha).as_str()),
            ),
        ] {
            if !matches {
                return Err(Error::InvalidArgument(format!(
                    "draft head: {key} mismatch"
                )));
            }
        }
        let number = |name: &str| {
            artifact
                .int(name)
                .ok_or_else(|| Error::Format(format!("draft head: missing or invalid {name}")))
        };
        let layout = Layout {
            target_width: width,
            width: number("draft_hidden_size")?,
            ffn: number("intermediate_size")?,
            heads: number("num_attention_heads")?,
            kv_heads: number("num_key_value_heads")?,
            geglu: match artifact.string("activation") {
                Some("geglu") => true,
                Some("swiglu") => false,
                _ => {
                    return Err(Error::Format(
                        "draft head: activation must be geglu or swiglu".into(),
                    ));
                }
            },
        };
        let weights = NAMES
            .iter()
            .zip(layout.shapes()?)
            .map(|(name, shape)| artifact.weight(name, &shape))
            .collect::<Result<_>>()?;
        let mut sidecar = Self {
            layout,
            weights,
            shortlist: None,
            adapter_saved_digest: artifact.string("adapter_saved_digest").map(str::to_owned),
            adapter_digest: artifact.string("adapter_digest").map(str::to_owned),
            warned_adapter: AtomicBool::new(false),
        };
        sidecar.check_saved_adapter(target)?;
        let wsp = wsp_digest.as_ref().map(format_hex);
        if artifact.string("wsp_patch_digest") != wsp.as_deref() {
            eprintln!("draft head: wsp_patch_digest differs from training provenance");
        }
        let default_table = crate::mtp::default_pruned_head_table_path(Some(path));
        if mode.is_some() || table.is_some() || default_table.is_file() {
            let (shortlist, warning) = PrunedDraftHead::load_for_linear(
                mode.unwrap_or(PrunedDraftHeadMode::Blocks256),
                table,
                Some(path),
                target.try_head_linear()?,
                vocab,
                &tok_sha,
            )?;
            sidecar.shortlist = shortlist;
            if let Some(warning) = warning {
                eprintln!("{warning}");
            }
        }
        Ok(sidecar)
    }

    pub(super) fn from_training(layout: Layout, params: &[Array]) -> Self {
        Self {
            layout,
            weights: params
                .iter()
                .map(|w| Linear::Dense {
                    w: w.clone(),
                    bias: None,
                })
                .collect(),
            shortlist: None,
            adapter_saved_digest: None,
            adapter_digest: None,
            warned_adapter: AtomicBool::new(false),
        }
    }

    fn check_saved_adapter(&self, target: &LlamaModel) -> Result<()> {
        if let Some(digest) = target.sidecar_adapter_digest(true)?
            && self.adapter_saved_digest.as_deref() != Some(digest.as_str())
        {
            return Err(Error::InvalidArgument(
                "draft head: adapter_saved_digest mismatch".into(),
            ));
        }
        Ok(())
    }

    pub fn check_adapter(&self, target: &LlamaModel) -> Result<()> {
        self.check_saved_adapter(target)?;
        if !self.warned_adapter.load(Ordering::Relaxed) {
            let info = match target.sidecar_adapter_digest(false) {
                Ok(digest) if digest == self.adapter_digest => None,
                Ok(_) => {
                    Some("draft head: adapter_digest differs from training provenance".to_owned())
                }
                Err(e) => Some(format!(
                    "draft head: could not read adapter provenance: {e}"
                )),
            };
            if let Some(info) = info
                && !self.warned_adapter.swap(true, Ordering::Relaxed)
            {
                eprintln!("{info}");
            }
        }
        Ok(())
    }

    /// Refuse target/cache combinations lacking rewindable speculative verification.
    pub fn validate_target(model: &LlamaModel, kv: &crate::nn::KvCacheConfig) -> Result<()> {
        if model.qwen4.is_some()
            || model.nemochonk.is_some()
            || model.glm5.as_ref().and_then(|g5| g5.mtp.as_deref())
                .is_some_and(crate::glm5::Glm5MtpHead::uses_multi_stream_hnorm)
            || !model.arch_caps().spec.supports_spec_verify
            || kv.window.is_some()
            || matches!(
                model.config.rope_scaling,
                crate::rope::Scaling::Dynamic { .. }
            )
        {
            return Err(Error::Unsupported(
                "--draft-head target does not support sidecar verification in this KV mode".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn new_cache() -> KvCache {
        KvCache::new_draft_ring(WINDOW)
    }

    pub(super) fn embedding(target: &LlamaModel, ids: &[u32]) -> Result<Array> {
        let emb = target.embed.forward(ids, target.device)?;
        let out = emb.try_astype(Dtype::F32)?;
        if target.gemma4.is_some() {
            let scale = reference::ops::sqrt(target.config.hidden_size as f32);
            out.try_binary(&Array::scalar(scale, target.device)?, BinaryOp::Mul)?
                .try_astype(emb.dtype())?
                .try_astype(Dtype::F32)
        } else {
            Ok(out)
        }
    }

    pub(super) fn forward(
        &self,
        prev: &Array,
        embed: &Array,
        cache: Option<&mut KvCache>,
    ) -> Result<Array> {
        let l = &self.layout;
        let rows = embed.shape()[0];
        let norm = |x: &Array| -> Result<Array> {
            let unit = Array::scalar(1.0, x.device())?.try_broadcast_to(&[x.shape()[1]])?;
            x.try_rms_norm(&unit, EPS)
        };
        let project = |i: usize, x: &Array| self.weights[i].forward_with(x, MatmulImpl::Exact);
        let mut x = project(
            0,
            &Array::try_concatenate(&[&norm(&prev.try_astype(Dtype::F32)?)?, &norm(embed)?], -1)?,
        )?;
        let h = norm(&x)?;
        let dh = l.head_dim();
        let heads = |i, n| {
            project(i, &h)?
                .try_reshape(&[1, rows, n, dh])?
                .try_transpose(&[0, 2, 1, 3])
        };
        let (q, k, v) = (
            heads(1, l.heads)?,
            heads(2, l.kv_heads)?,
            heads(3, l.kv_heads)?,
        );
        let scale = reference::ops::div(1.0, reference::ops::sqrt(dh as f32));
        let (attended, kv) = if let Some(ca) = cache.as_deref() {
            let (a, kv) = ca.attend_draft_ring(&q, &k, &v, scale)?;
            (a, Some(kv))
        } else {
            let k = k.try_astype(Dtype::BF16)?.try_astype(q.dtype())?;
            let v = v.try_astype(Dtype::BF16)?.try_astype(q.dtype())?;
            (
                crate::nn::activations::causal_window_attention(&q, &k, &v, scale, WINDOW)?,
                None,
            )
        };
        let mixed = attended
            .try_transpose(&[0, 2, 1, 3])?
            .try_reshape(&[rows, l.width])?;
        x = x.try_binary(&project(4, &mixed)?, BinaryOp::Add)?;
        let h = norm(&x)?;
        let (gate, up) = (project(5, &h)?, project(6, &h)?);
        let ff = if l.geglu {
            crate::nn::activations::apply_gelu_variant(
                &gate,
                crate::nn::activations::GeluVariant::Tanh,
            )?
            .try_binary(&up, BinaryOp::Mul)?
        } else {
            Array::try_swiglu(&gate, &up)?
        };
        x = x.try_binary(&project(7, &ff)?, BinaryOp::Add)?;
        let Linear::Dense { w, .. } = &self.weights[8] else {
            return Err(Error::Internal(
                "draft head: draft_norm must be dense".into(),
            ));
        };
        let h = x.try_rms_norm(&w.try_astype(x.dtype())?, EPS)?;
        let h = if l.width == l.target_width {
            h
        } else {
            project(9, &h)?
        };
        if let (Some(ca), Some(kv)) = (cache, kv) {
            ca.commit(vec![Some(kv)], vec![None], rows);
        }
        Ok(h)
    }
}
