use crate::gguf::HeaderArch;

/// KV storage modes available to the tuner for a checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvQuantCap {
    #[default]
    None,
    Q8Only,
    LegacyTq4,
    SealedTq4 {
        supports_spec_verify: bool,
    },
}

impl KvQuantCap {
    pub const fn supports_tq4(self) -> bool {
        matches!(self, Self::LegacyTq4 | Self::SealedTq4 { .. })
    }
}

/// Header-derived counterpart of the architecture overrides in `KvCache::for_model`.
/// The two conditional architecture checks mirror `LlamaModel::arch_caps`.
pub(super) fn model_kv_quant_cap(
    arch: HeaderArch,
    per_layer_swa: bool,
    uniform_swa: bool,
    llama4_chunked: bool,
    head_dim: usize,
) -> KvQuantCap {
    if !arch.supports_kv_window_and_quant()
        || (arch == HeaderArch::MUSE && per_layer_swa)
        || (arch == HeaderArch::LLAMA4 && llama4_chunked)
        || uniform_swa
    {
        KvQuantCap::None
    } else if reference::kvcache::Quant::Tq4.check(head_dim).is_ok() {
        KvQuantCap::LegacyTq4
    } else if head_dim > 0 && reference::kvcache::Quant::Q8.check(head_dim).is_ok() {
        KvQuantCap::Q8Only
    } else {
        KvQuantCap::None
    }
}

/// Tune-relevant topology and capabilities derived solely from checkpoint headers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArchTuneCaps {
    pub min_kv_heads: usize,
    pub max_head_dim: usize,
    pub swa_window: Option<usize>,
    pub global_layer_count: usize,
    pub swa_layer_count: usize,
    pub swa_storage_is_ring: bool,
    pub kv_quant_cap: KvQuantCap,
    pub supports_batched_decode: bool,
    pub default_mtp_k: usize,
    pub pre_attn_moe: bool,
    pub is_gguf: bool,
    pub is_moe: bool,
    pub topology_key: String,
    pub full_attention_interval: Option<usize>,
    pub index_kpool: Option<usize>,
    pub index_topk: Option<usize>,
    pub hc_mult: Option<usize>,
}

impl ArchTuneCaps {
    pub(super) fn for_arch(arch: HeaderArch, is_gguf: bool) -> Self {
        Self {
            is_gguf,
            supports_batched_decode: arch.supports_batched_decode(),
            pre_attn_moe: arch == HeaderArch::NEMO_CHONK,
            ..Self::default()
        }
    }
}
