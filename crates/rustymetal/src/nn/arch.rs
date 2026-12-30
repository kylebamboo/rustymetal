//! Exhaustive compile-time architecture identifier ([`ArchId`]) and 5-axis capability descriptor
//! ([`ArchCapabilities`]) for [`super::LlamaModel`]. Pure `std`-only leaf (zero `crate::*` imports).
//!
//! `KimiLinear` (`kimi-linear`) shares [`ArchId::Glm5`] because it executes on the same
//! `Glm5Extra` decoder (`mla_nope = true`) with identical capability axes.

/// Exhaustive 16-family architecture discriminator matching all 11 specialized `LlamaModel` extras
/// plus the 3 generic-stack families (`Standard`, `Qwen35Hybrid`, `MiniCpm5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ArchId {
    Standard, Qwen35Hybrid, MiniCpm5, Qwen4, Llama4, Inkling2, MuseGlimmer,
    Gemma4, DeepSeek2, Glm5, GptOss, NemotronH, Lfm2, NemoChonk, Nanbeige, DeepSeek41,
}

/// Logical KV / recurrent state layout of an architecture.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KvCacheKind {
    StandardGqa, HybridRecurrent, MlaLatent, HybridMlaRecurrent,
    HeterogeneousSwa, SparseMqaRecurrent, LoopedGqa,
}

/// Feed-forward / MoE block layout of an architecture.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FfnLayout {
    DenseOrMoe, AlwaysMoe, ParallelDensePlusMoe, SingleMixerBlocks, ShortcutMoe,
}

/// Resident GGUF dtype rule for dense float 3-D expert tensors (`moe_store::format_ops`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DenseExpertDtypePolicy {
    ActivationUnlessF32Residual, AlwaysActivation, KeepNativeFileDtype,
}

/// Residual stream / depth execution topology.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DepthKind {
    UniformStack, MultiStreamHc, LoopedFullStack, LoopedCore, FlatSingleMixer,
}

/// Native `B > 1` batched decode capability (`nn/batch_decode.rs` & `serve`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum NativeBatchKind { GenericGqa, Specialized, FallbackPerSlot, SingleSlotOnly }

/// Two-tier LoRA / IA³ adapter support contract (`lora/active.rs`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum LoraSupport { Full, RefusedAtForward, RefusedAtBuild }

/// Axis 1: KV cache, recurrent state, quantisation, shifting, and residual dtype rules.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KvAxis {
    pub cache_kind: KvCacheKind,
    pub has_recurrent_state: bool,
    pub supports_kv_window_and_quant: bool,
    pub bypass_tq4_to_latent: bool,
    pub honors_kv_reserve: bool,
    pub supports_shared_kv_trunk: bool,
    pub supports_context_shift: bool,
    pub supports_paged_kv: bool,
    pub forces_f32_residual: bool,
}

/// Axis 2: Feed-forward / MoE layout, routing geometry, and offload arena policies.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FfnAxis {
    pub ffn_layout: FfnLayout,
    pub has_moe: bool,
    pub moe_geometry: (usize, usize),
    pub supports_fused_gate_up_arena: bool,
    pub dense_expert_dtype_policy: DenseExpertDtypePolicy,
}

/// Axis 3: Depth topology, batched decode tier, flash low-mem, and raw-embed forward.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DepthAxis {
    pub depth_kind: DepthKind,
    pub native_batch_decode: NativeBatchKind,
    pub low_mem_flash: bool,
    pub supports_hidden_from_embeds: bool,
}

/// Axis 4: Speculative decoding, draft verification, step capture, and MTP heads.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SpecAxis {
    pub supports_draft_model: bool,
    pub supports_spec_step_capture: bool,
    pub supports_spec_verify: bool,
    pub supports_mtp_head: bool,
}

/// Axis 5: Training, adapters, activation checkpointing, WSP, steering, tapping, excision, imatrix.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SurgeryAxis {
    pub lora_support: LoraSupport,
    pub supports_grad_checkpoint: bool,
    pub supports_wsp: bool,
    pub supports_steer: bool,
    pub supports_tap: bool,
    pub supports_excise: bool,
    pub supports_imatrix: bool,
}

/// Five orthogonal capability axes describing a decoder architecture (refined per instance in
/// `LlamaModel::arch_caps`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ArchCapabilities {
    pub kv: KvAxis, pub ffn: FfnAxis, pub depth: DepthAxis, pub spec: SpecAxis, pub surgery: SurgeryAxis,
}

impl ArchId {
    /// All 16 architecture variants in canonical order.
    pub const ALL: [ArchId; 16] = [
        Self::Standard, Self::Qwen35Hybrid, Self::MiniCpm5, Self::Qwen4, Self::Llama4,
        Self::Inkling2, Self::MuseGlimmer, Self::Gemma4, Self::DeepSeek2, Self::Glm5,
        Self::GptOss, Self::NemotronH, Self::Lfm2, Self::NemoChonk, Self::Nanbeige, Self::DeepSeek41,
    ];

    /// Canonical display label for diagnostics and tables.
    pub const fn canonical_label(self) -> &'static str {
        match self {
            Self::Standard => "Standard", Self::Qwen35Hybrid => "Qwen3.5", Self::MiniCpm5 => "MiniCPM5",
            Self::Qwen4 => "Qwen4", Self::Llama4 => "Llama 4", Self::Inkling2 => "Inkling 2",
            Self::MuseGlimmer => "Muse-Glimmer", Self::Gemma4 => "Gemma 4", Self::DeepSeek2 => "DeepSeek2",
            Self::Glm5 => "GLM-5", Self::GptOss => "gpt-oss", Self::NemotronH => "Nemotron-H",
            Self::DeepSeek41 => "DeepSeek-V4.1",
            Self::Lfm2 => "LFM2", Self::NemoChonk => "NemoChonk", Self::Nanbeige => "Nanbeige",
        }
    }

    /// Map a GGUF `general.architecture` or Hugging Face `model_type` tag to its [`ArchId`].
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "llama" | "mistral" | "mistral3" | "ministral3" | "mixtral" | "phi3" | "qwen2"
            | "qwen2_moe" | "qwen2moe" | "qwen3" | "qwen3_moe" | "qwen3moe" | "qwen3_vl"
            | "qwen3_vl_text" | "qwen3_vl_moe" | "qwen3_vl_moe_text" | "gemma3_text" => Some(Self::Standard),
            "qwen35" | "qwen35moe" | "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text" => Some(Self::Qwen35Hybrid),
            "minicpm5_moe" => Some(Self::MiniCpm5),
            "qwen4exp" => Some(Self::Qwen4),
            "llama4" => Some(Self::Llama4),
            "inkling2" | "inkling2_text" | "inkling2_loop" | "inkling2_loop_text" => Some(Self::Inkling2),
            "muse-glimmer" | "muse_glimmer" => Some(Self::MuseGlimmer),
            "gemma4" | "gemma4_text" => Some(Self::Gemma4),
            "deepseek2" | "kimi_k2" | "mistral4" | "glm_moe_dsa" | "glm4_moe_lite" => Some(Self::DeepSeek2),
            "glm5next" | "glm5-next" | "glm_loop" | "glm_loop_text" | "kimi-linear" => Some(Self::Glm5),
            "gpt-oss" => Some(Self::GptOss),
            "nemotron_h" | "nemotron_h_moe" => Some(Self::NemotronH),
            "lfm2" | "lfm2moe" => Some(Self::Lfm2),
            "nemochonk" | "nemotron_shortcut" => Some(Self::NemoChonk),
            "deepseek41" => Some(Self::DeepSeek41),
            "nanbeige" => Some(Self::Nanbeige),
            _ => None,
        }
    }

    /// Static architecture-level capability descriptor (refined per instance in `LlamaModel::arch_caps`).
    pub const fn base_caps(self) -> ArchCapabilities {
        use {DenseExpertDtypePolicy as Dp, DepthKind as Dk, FfnLayout as Fl, KvCacheKind as Kk, LoraSupport as Ls, NativeBatchKind as Nb};
        let rec = matches!(self, Self::Qwen35Hybrid | Self::Qwen4 | Self::Inkling2 | Self::Glm5 | Self::NemotronH | Self::Lfm2 | Self::NemoChonk | Self::DeepSeek41);
        let mla = matches!(self, Self::DeepSeek2 | Self::Glm5);
        let nh = matches!(self, Self::NemotronH | Self::Lfm2);
        let kv = KvAxis {
            cache_kind: match self {
                Self::Standard | Self::MiniCpm5 | Self::Llama4 => Kk::StandardGqa,
                Self::Qwen35Hybrid | Self::Qwen4 | Self::Inkling2 | Self::NemotronH | Self::Lfm2 => Kk::HybridRecurrent,
                Self::DeepSeek2 => Kk::MlaLatent, Self::Glm5 => Kk::HybridMlaRecurrent,
                Self::MuseGlimmer | Self::Gemma4 | Self::GptOss => Kk::HeterogeneousSwa,
                Self::NemoChonk | Self::DeepSeek41 => Kk::SparseMqaRecurrent, Self::Nanbeige => Kk::LoopedGqa,
            },
            has_recurrent_state: rec,
            supports_kv_window_and_quant: !matches!(self, Self::Qwen4 | Self::Inkling2 | Self::Gemma4 | Self::DeepSeek2 | Self::Glm5 | Self::GptOss | Self::NemoChonk | Self::DeepSeek41),
            bypass_tq4_to_latent: mla,
            honors_kv_reserve: !matches!(self, Self::Qwen4 | Self::NemoChonk | Self::DeepSeek41),
            supports_shared_kv_trunk: matches!(self, Self::Standard | Self::MiniCpm5),
            supports_context_shift: matches!(self, Self::Standard | Self::MiniCpm5 | Self::Nanbeige),
            supports_paged_kv: matches!(self, Self::Standard | Self::MiniCpm5 | Self::Llama4 | Self::Qwen35Hybrid | Self::Lfm2 | Self::Gemma4 | Self::NemotronH | Self::MuseGlimmer),
            forces_f32_residual: nh,
        };
        let ffn = FfnAxis {
            ffn_layout: match self {
                Self::Inkling2 | Self::GptOss | Self::DeepSeek41 => Fl::AlwaysMoe, Self::Gemma4 => Fl::ParallelDensePlusMoe,
                Self::NemotronH | Self::Lfm2 => Fl::SingleMixerBlocks, Self::NemoChonk => Fl::ShortcutMoe,
                _ => Fl::DenseOrMoe,
            },
            has_moe: matches!(self, Self::MiniCpm5 | Self::Inkling2 | Self::GptOss | Self::DeepSeek41),
            moe_geometry: (1, 1),
            supports_fused_gate_up_arena: matches!(self, Self::Inkling2 | Self::Gemma4 | Self::DeepSeek2 | Self::Glm5),
            dense_expert_dtype_policy: match self {
                Self::NemotronH | Self::Lfm2 => Dp::KeepNativeFileDtype,
                Self::DeepSeek2 | Self::Glm5 | Self::GptOss => Dp::AlwaysActivation,
                _ => Dp::ActivationUnlessF32Residual,
            },
        };
        let depth = DepthAxis {
            depth_kind: match self {
                Self::Qwen4 | Self::Glm5 | Self::NemoChonk | Self::DeepSeek41 => Dk::MultiStreamHc,
                Self::Inkling2 => Dk::LoopedCore, Self::Nanbeige => Dk::LoopedFullStack,
                Self::NemotronH | Self::Lfm2 => Dk::FlatSingleMixer, _ => Dk::UniformStack,
            },
            native_batch_decode: match self {
                Self::Standard | Self::MiniCpm5 => Nb::GenericGqa,
                Self::Qwen4 | Self::Gemma4 | Self::DeepSeek2 | Self::Glm5 => Nb::Specialized,
                _ => Nb::FallbackPerSlot,
            },
            low_mem_flash: !matches!(self, Self::Qwen4 | Self::Inkling2 | Self::Llama4 | Self::Gemma4 | Self::DeepSeek41),
            supports_hidden_from_embeds: matches!(self, Self::Standard | Self::Qwen35Hybrid | Self::MiniCpm5 | Self::Nanbeige),
        };
        let spec = SpecAxis {
            supports_draft_model: !rec,
            supports_spec_step_capture: !nh && !matches!(self, Self::Inkling2 | Self::DeepSeek41),
            supports_spec_verify: !nh && !matches!(self, Self::DeepSeek41),
            supports_mtp_head: matches!(self, Self::Qwen4 | Self::DeepSeek2 | Self::Glm5 | Self::NemoChonk),
        };
        let surgery = SurgeryAxis {
            lora_support: match self {
                Self::Standard | Self::Qwen35Hybrid | Self::MiniCpm5 | Self::Qwen4 | Self::Llama4
                | Self::Inkling2 | Self::MuseGlimmer | Self::Gemma4 | Self::GptOss | Self::Nanbeige
                | Self::Glm5 => Ls::Full,
                Self::DeepSeek2 => Ls::RefusedAtForward,
                Self::NemotronH | Self::Lfm2 | Self::NemoChonk | Self::DeepSeek41 => Ls::RefusedAtBuild,
            },
            supports_grad_checkpoint: matches!(
                self,
                Self::Standard
                    | Self::Qwen35Hybrid
                    | Self::MiniCpm5
                    | Self::Qwen4
                    | Self::Llama4
                    | Self::Inkling2
                    | Self::MuseGlimmer
                    | Self::Gemma4
                    | Self::GptOss
                    | Self::NemotronH
                    | Self::Lfm2
                    | Self::Nanbeige
            ),
            supports_wsp: matches!(self, Self::Standard | Self::Qwen35Hybrid | Self::MiniCpm5 | Self::Qwen4 | Self::Inkling2 | Self::Gemma4 | Self::DeepSeek2 | Self::Glm5),
            supports_steer: matches!(self, Self::Standard | Self::Qwen35Hybrid | Self::MiniCpm5 | Self::Llama4 | Self::MuseGlimmer | Self::Gemma4 | Self::DeepSeek2 | Self::GptOss),
            supports_tap: matches!(self, Self::Standard | Self::Qwen35Hybrid | Self::MiniCpm5 | Self::Llama4 | Self::MuseGlimmer | Self::Gemma4 | Self::GptOss),
            supports_excise: matches!(self, Self::Standard | Self::Qwen35Hybrid | Self::MiniCpm5 | Self::Llama4 | Self::MuseGlimmer | Self::GptOss),
            supports_imatrix: matches!(self, Self::Standard | Self::Qwen35Hybrid | Self::MiniCpm5 | Self::Llama4 | Self::Inkling2 | Self::Gemma4),
        };
        ArchCapabilities { kv, ffn, depth, spec, surgery }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_table_invariants_hold_for_all_16_families() {
        assert_eq!(ArchId::ALL.len(), 16);
        for &id in &ArchId::ALL {
            let c = id.base_caps();
            assert!(!id.canonical_label().is_empty(), "{id:?} empty label");
            if c.kv.has_recurrent_state {
                assert!(!c.spec.supports_draft_model && !c.kv.supports_shared_kv_trunk && !c.kv.supports_context_shift, "{id:?}: recurrent invariant");
                assert_eq!(c.kv.supports_paged_kv, matches!(id, ArchId::Qwen35Hybrid | ArchId::Lfm2 | ArchId::NemotronH), "{id:?}: recurrent paged_kv invariant");
            }
            if c.kv.bypass_tq4_to_latent {
                assert!(!c.kv.supports_kv_window_and_quant && matches!(c.kv.cache_kind, KvCacheKind::MlaLatent | KvCacheKind::HybridMlaRecurrent), "{id:?}: MLA invariant");
            }
            if c.surgery.supports_tap {
                assert!(c.surgery.supports_steer, "{id:?}: tap implies steer");
            }
            assert_eq!(c.depth.native_batch_decode == NativeBatchKind::GenericGqa, c.kv.supports_shared_kv_trunk, "{id:?}: GenericGqa <-> shared trunk");
        }
        for (tag, want) in [
            ("llama", Some(ArchId::Standard)), ("qwen35moe", Some(ArchId::Qwen35Hybrid)),
            ("minicpm5_moe", Some(ArchId::MiniCpm5)), ("glm_loop", Some(ArchId::Glm5)),
            ("kimi-linear", Some(ArchId::Glm5)), ("lfm2moe", Some(ArchId::Lfm2)),
            ("unknown_arch", None),
        ] {
            assert_eq!(ArchId::from_tag(tag), want, "tag {tag}");
        }
    }
}
