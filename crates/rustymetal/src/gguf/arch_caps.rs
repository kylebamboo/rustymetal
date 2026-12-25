//! Architecture facts available from a checkpoint tag before loading tensors.

use crate::nn::arch::{ArchId, NativeBatchKind};

/// Architecture identity for consumers of checkpoint metadata.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeaderArch(ArchId);

impl HeaderArch {
    pub(crate) const QWEN4: Self = Self(ArchId::Qwen4);
    pub(crate) const LLAMA4: Self = Self(ArchId::Llama4);
    pub(crate) const INKLING2: Self = Self(ArchId::Inkling2);
    pub(crate) const MUSE: Self = Self(ArchId::MuseGlimmer);
    pub(crate) const GEMMA4: Self = Self(ArchId::Gemma4);
    pub(crate) const GLM5: Self = Self(ArchId::Glm5);
    pub(crate) const GPT_OSS: Self = Self(ArchId::GptOss);
    pub(crate) const NEMO_CHONK: Self = Self(ArchId::NemoChonk);

    pub(crate) fn from_tag(tag: &str) -> Self {
        let id = match tag {
            "glm5" => ArchId::Glm5,
            "qwen4" => ArchId::Qwen4,
            _ => ArchId::from_tag(tag).unwrap_or(ArchId::Standard),
        };
        Self(id)
    }

    pub(crate) fn supports_kv_window_and_quant(self) -> bool {
        self.0.base_caps().kv.supports_kv_window_and_quant
    }

    pub(crate) fn supports_sealed_kv(self) -> bool {
        matches!(self.0, ArchId::Standard | ArchId::Qwen35Hybrid | ArchId::MiniCpm5 | ArchId::Gemma4 | ArchId::MuseGlimmer | ArchId::Inkling2)
    }

    pub(crate) fn supports_batched_decode(self) -> bool {
        matches!(
            self.0.base_caps().depth.native_batch_decode,
            NativeBatchKind::GenericGqa | NativeBatchKind::Specialized
        )
    }
}
