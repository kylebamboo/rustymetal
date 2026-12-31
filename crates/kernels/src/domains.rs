//! Modular Metal library domains so each kernel family compiles lazily into its own
//! `MTLLibrary` and owns an independent `MTLBinaryArchive` digest.
//!
//! Editing `qsa_attention.metal` or `rel_sink_attention.metal` leaves the `MTLLibrary` AIR module
//! and disk `MTLBinaryArchive` shards of `GgufBase`, `MoeAndGgufMoe`, `GgufIq`, `FlashAttn`, etc.
//! byte-for-byte unchanged, avoiding workspace-wide PSO recompilation.

pub const PRELUDE: &str = include_str!("msl/prelude.metal");
#[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) const FAST_PRELUDE: &str = include_str!("msl/fast/prelude_t1.metal");
#[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) const FAST_M5_PRELUDE: &str = include_str!("msl/fast/prelude_m5_tensor_t1.metal");
pub(crate) const SEALED_TQ4_PREFIX: &str = "t1_tq4_sealed_";

/// Isolated Tier T1 fast shader sources (`msl/fast/*.metal`). Never included in `SOURCES`,
/// `full_source()`, or `generated_source()`.
#[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) const FAST_SOURCES: &[(&str, &str)] = &[
    ("dense_matmul_t1.metal", include_str!("msl/fast/dense_matmul_t1.metal")),
    ("dense_mv_t1.metal", include_str!("msl/fast/dense_mv_t1.metal")),
    ("gguf_policies_t1.metal", include_str!("msl/fast/gguf_policies_t1.metal")),
    ("gguf_iq3_t1.metal", include_str!("msl/fast/gguf_iq3_t1.metal")),
    ("gguf_iq2_t1.metal", include_str!("msl/fast/gguf_iq2_t1.metal")),
    ("gguf_iq2s_t1.metal", include_str!("msl/fast/gguf_iq2s_t1.metal")),
    ("gguf_iq1_t1.metal", include_str!("msl/fast/gguf_iq1_t1.metal")),
    ("gguf_fp4_t1.metal", include_str!("msl/fast/gguf_fp4_t1.metal")),
    ("gguf_lowbit_t1.metal", include_str!("msl/fast/gguf_lowbit_t1.metal")),
    ("gguf_tq_t1.metal", include_str!("msl/fast/gguf_tq_t1.metal")),
    ("gguf_deq_tile_t1.metal", include_str!("msl/fast/gguf_deq_tile_t1.metal")),
    ("gguf_deq_t_t1.metal", include_str!("msl/fast/gguf_deq_t_t1.metal")),
    ("gguf_mm_t1.metal", include_str!("msl/fast/gguf_mm_t1.metal")),
    ("gguf_mm_t_t1.metal", include_str!("msl/fast/gguf_mm_t_t1.metal")),
    ("gguf_mm64_t1.metal", include_str!("msl/fast/gguf_mm64_t1.metal")),
    ("gguf_qmv_t1.metal", include_str!("msl/fast/gguf_qmv_t1.metal")),
    ("gguf_q4k_t1.metal", include_str!("msl/fast/gguf_q4k_t1.metal")),
    ("gguf_q5k_t1.metal", include_str!("msl/fast/gguf_q5k_t1.metal")),
    ("gguf_q6k_t1.metal", include_str!("msl/fast/gguf_q6k_t1.metal")),
    ("gguf_q40_t1.metal", include_str!("msl/fast/gguf_q40_t1.metal")),
    ("gguf_q80_t1.metal", include_str!("msl/fast/gguf_q80_t1.metal")),
    ("gguf_nvfp4_t1.metal", include_str!("msl/fast/gguf_nvfp4_t1.metal")),
    ("moe_mm_t1.metal", include_str!("msl/fast/moe_mm_t1.metal")),
    ("moe_mm_t_t1.metal", include_str!("msl/fast/moe_mm_t_t1.metal")),
    ("moe_mm16_t1.metal", include_str!("msl/fast/moe_mm16_t1.metal")),
    ("moe_perm_t1.metal", include_str!("msl/fast/moe_perm_t1.metal")),
    ("moe_qmv_t1.metal", include_str!("msl/fast/moe_qmv_t1.metal")),
    ("moe_bucket_qmv_t1.metal", include_str!("msl/fast/moe_bucket_qmv_t1.metal")),
    ("moe_bucket_act_spec_t1.metal", include_str!("msl/fast/moe_bucket_act_spec_t1.metal")),
    ("moe_q40_t1.metal", include_str!("msl/fast/moe_q40_t1.metal")),
    ("moe_q4k_t1.metal", include_str!("msl/fast/moe_q4k_t1.metal")),
    ("moe_route_t1.metal", include_str!("msl/fast/moe_route_t1.metal")),
    ("moe_route_partition_t1.metal", include_str!("msl/fast/moe_route_partition_t1.metal")),
    ("flash_attn_t1.metal", include_str!("msl/fast/flash_attn_t1.metal")),
    ("flash_attn_wide_t1.metal", include_str!("msl/fast/flash_attn_wide_t1.metal")),
    ("flash_attn_mla_t1.metal", include_str!("msl/fast/flash_attn_mla_t1.metal")),
    ("flash_decode_q8_affine_t1.metal", include_str!("msl/fast/flash_decode_q8_affine_t1.metal")),
    ("flash_decode_t1.metal", include_str!("msl/fast/flash_decode_t1.metal")),
    ("flash_decode_batch_t1.metal", include_str!("msl/fast/flash_decode_batch_t1.metal")),
    ("flash_decode_paged_t1.metal", include_str!("msl/fast/flash_decode_paged_t1.metal")),
    ("flash_attn_paged_t1.metal", include_str!("msl/fast/flash_attn_paged_t1.metal")),
    ("flash_attn_paged_wide_t1.metal", include_str!("msl/fast/flash_attn_paged_wide_t1.metal")),
    ("flash_decode_mq_t1.metal", include_str!("msl/fast/flash_decode_mq_t1.metal")),
    ("radix_trunk_t1.metal", include_str!("msl/fast/radix_trunk_t1.metal")),
    ("flash_decode_sealed_tq4_t1.metal", include_str!("msl/fast/flash_decode_sealed_tq4_t1.metal")),
    ("flash_prefill_tq4_t1.metal", include_str!("msl/fast/flash_prefill_tq4_t1.metal")),
    ("flash_decode_dyadic_tq4_t1.metal", include_str!("msl/fast/flash_decode_dyadic_tq4_t1.metal")),
    ("dyadic_sub16_t1.metal", include_str!("msl/fast/dyadic_sub16_t1.metal")),
    ("paged_dyadic_route_t1.metal", include_str!("msl/fast/paged_dyadic_route_t1.metal")),
    ("flash_decode_paged_sealed_tq4_t1.metal", include_str!("msl/fast/flash_decode_paged_sealed_tq4_t1.metal")),
    ("flash_decode_tq4_t1.metal", include_str!("msl/fast/flash_decode_tq4_t1.metal")),
    ("decode_pv_splitk_t1.metal", include_str!("msl/fast/decode_pv_splitk_t1.metal")),
    ("qsa_attn_t1.metal", include_str!("msl/fast/qsa_attn_t1.metal")),
    ("rel_sink_attn_t1.metal", include_str!("msl/fast/rel_sink_attn_t1.metal")),
    ("rel_sink_decode_row_t1.metal", include_str!("msl/fast/rel_sink_decode_row_t1.metal")),
    ("shortconv_t1.metal", include_str!("msl/fast/shortconv_t1.metal")),
    ("norm_t1.metal", include_str!("msl/fast/norm_t1.metal")),
    ("qkv_norm_rope_t1.metal", include_str!("msl/fast/qkv_norm_rope_t1.metal")),
    ("mla_attn_t1.metal", include_str!("msl/fast/mla_attn_t1.metal")),
    ("mla_dyadic_route_t1.metal", include_str!("msl/fast/mla_dyadic_route_t1.metal")),
    ("mla_dyadic_attn_t1.metal", include_str!("msl/fast/mla_dyadic_attn_t1.metal")),
    ("mla_dyadic_mm_t1.metal", include_str!("msl/fast/mla_dyadic_mm_t1.metal")),
    ("mla_prefill_t1.metal", include_str!("msl/fast/mla_prefill_t1.metal")),
    ("mla_decode_mm_t1.metal", include_str!("msl/fast/mla_decode_mm_t1.metal")),
    ("csa2_attn_t1.metal", include_str!("msl/fast/csa2_attn_t1.metal")),
    ("mhc_t1.metal", include_str!("msl/fast/mhc_t1.metal")),
    ("kda_t1.metal", include_str!("msl/fast/kda_t1.metal")),
    ("gdp_t1.metal", include_str!("msl/fast/gdp_t1.metal")),
    ("m5_dense_matmul_t1.metal", include_str!("msl/fast/m5_dense_matmul_t1.metal")),
    ("m5_gguf_mm_t1.metal", include_str!("msl/fast/m5_gguf_mm_t1.metal")),
    ("m5_fp4_mm_t1.metal", include_str!("msl/fast/m5_fp4_mm_t1.metal")),
];

/// Op library sources (concatenated after the prelude into one MTLLibrary).
pub const SOURCES: &[(&str, &str)] = &[
    ("dtype.metal", include_str!("msl/dtype.metal")),
    ("math.metal", include_str!("msl/math.metal")),
    ("reduce.metal", include_str!("msl/reduce.metal")),
    ("norm.metal", include_str!("msl/norm.metal")),
    ("matmul.metal", include_str!("msl/matmul.metal")),
    ("matvec.metal", include_str!("msl/matvec.metal")),
    ("rope.metal", include_str!("msl/rope.metal")),
    ("attention.metal", include_str!("msl/attention.metal")),
    ("flash_attention.metal", include_str!("msl/flash_attention.metal")),
    ("flash_attention_prefill.metal", include_str!("msl/flash_attention_prefill.metal")),
    ("flash_attention_paged.metal", include_str!("msl/flash_attention_paged.metal")),
    ("quant.metal", include_str!("msl/quant.metal")),
    ("gguf.metal", include_str!("msl/gguf.metal")),
    ("gguf_qmv.metal", include_str!("msl/gguf_qmv.metal")),
    ("elementwise.metal", include_str!("msl/elementwise.metal")),
    ("random.metal", include_str!("msl/random.metal")),
    ("sort.metal", include_str!("msl/sort.metal")),
    ("moe.metal", include_str!("msl/moe.metal")),
    ("moe_bucket.metal", include_str!("msl/moe_bucket.metal")),
    ("moe_grad.metal", include_str!("msl/moe_grad.metal")),
    ("gguf_moe.metal", include_str!("msl/gguf_moe.metal")),
    ("gguf_iq3.metal", include_str!("msl/gguf_iq3.metal")),
    ("gguf_iq2.metal", include_str!("msl/gguf_iq2.metal")),
    ("gguf_iq2s.metal", include_str!("msl/gguf_iq2s.metal")),
    ("gguf_fp4.metal", include_str!("msl/gguf_fp4.metal")),
    ("gguf_iq1.metal", include_str!("msl/gguf_iq1.metal")),
    ("linear_attention.metal", include_str!("msl/linear_attention.metal")),
    ("gdp.metal", include_str!("msl/gdp.metal")),
    ("gdn_decode.metal", include_str!("msl/gdn_decode.metal")),
    ("linear_attention_grad.metal", include_str!("msl/linear_attention_grad.metal")),
    ("mamba2.metal", include_str!("msl/mamba2.metal")),
    ("kvcache.metal", include_str!("msl/kvcache.metal")),
    ("kv_tq4.metal", include_str!("msl/kv_tq4.metal")),
    ("kv_sealed_tq4.metal", include_str!("msl/kv_sealed_tq4.metal")),
    ("qsa_select.metal", include_str!("msl/qsa_select.metal")),
    ("qsa_attention.metal", include_str!("msl/qsa_attention.metal")),
    ("rel_sink_attention.metal", include_str!("msl/rel_sink_attention.metal")),
    ("mla_attention.metal", include_str!("msl/mla_attention.metal")),
    ("probe.metal", include_str!("msl/probe.metal")),
];

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Domain {
    Core = 0,
    AttnKv = 1,
    FlashAttn = 2,
    RelSinkAttn = 3,
    QsaAttn = 4,
    LinearAttn = 5,
    QuantAffine = 6,
    GgufBase = 7,
    MoeAndGgufMoe = 8,
    GgufIq = 9,
    Probe = 10,
    FastDense = 11,
    FastGguf = 12,
    FastMoe = 13,
    FastAttn = 14,
    MlaAttn = 15,
    FastGlm5 = 16,
    Tq4Kv = 17,
    FastTq4 = 18,
    FastGdp = 19,
    SealedTq4Fast = 20,
    FastM5Tensor = 21,
    FlashPaged = 22,
    LoraMoe = 23,
}

pub(crate) const NUM_DOMAINS: usize = 24;

impl Domain {
    pub(crate) const fn is_fast(self) -> bool {
        matches!(
            self,
            Domain::FastDense
                | Domain::FastGguf
                | Domain::FastMoe
                | Domain::FastAttn
                | Domain::FastGlm5
                | Domain::FastTq4
                | Domain::SealedTq4Fast
                | Domain::FastGdp
                | Domain::FastM5Tensor
        )
    }

    #[cfg(any(test, not(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))))]
    pub(crate) const fn is_metal4(self) -> bool {
        matches!(self, Domain::FastM5Tensor)
    }

    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    pub(crate) const fn tag(self) -> &'static str {
        match self {
            Domain::Core => "core",
            Domain::AttnKv => "attn_kv",
            Domain::FlashAttn => "flash",
            Domain::RelSinkAttn => "rel_sink",
            Domain::QsaAttn => "qsa",
            Domain::LinearAttn => "linear",
            Domain::QuantAffine => "quant",
            Domain::GgufBase => "gguf",
            Domain::MoeAndGgufMoe => "moe_gguf",
            Domain::GgufIq => "gguf_iq",
            Domain::Probe => "probe",
            Domain::FastDense => "t1_dense",
            Domain::FastGguf => "t1_gguf",
            Domain::FastMoe => "t1_moe",
            Domain::FastAttn => "t1_attn",
            Domain::MlaAttn => "mla",
            Domain::FastGlm5 => "t1_glm5",
            Domain::Tq4Kv => "tq4_kv",
            Domain::FastTq4 => "t1_tq4",
            Domain::FastGdp => "t1_gdp",
            Domain::SealedTq4Fast => "t1_sealed_tq4",
            Domain::FastM5Tensor => "t1_m5_tensor",
            Domain::FlashPaged => "flash_paged",
            Domain::LoraMoe => "t1_lora_moe",
        }
    }

    pub(crate) fn for_kernel(name: &str) -> Self {
        if name.starts_with("t1_lora_moe_") {
            return Domain::LoraMoe;
        } else if name.starts_with("t1_m5_") {
            return Domain::FastM5Tensor;
        } else if name.starts_with("t1_dense_") {
            return Domain::FastDense;
        } else if name.starts_with("t1_gguf_") {
            return Domain::FastGguf;
        } else if name.starts_with(SEALED_TQ4_PREFIX)
            || name.starts_with("t1_tq4_dyadic_")
            || name.starts_with("t1_tq4_paged_dyadic_")
            || name.starts_with("t1_tq4_paged_sealed_")
        {
            return Domain::SealedTq4Fast;
        } else if name.starts_with("t1_tq4_") {
            return Domain::FastTq4;
        } else if name.starts_with("t1_attn_")
            || name.starts_with("t1_moe_combine_rms_norm_")
            || name.starts_with("t1_gemma4_")
            || name.starts_with("t1_lfm2_")
            || name.starts_with("t1_mla_")
            || name.starts_with("t1_qkv_")
        {
            return Domain::FastAttn;
        } else if name.starts_with("t1_moe_") {
            return Domain::FastMoe;
        } else if name.starts_with("t1_mhc_") || name.starts_with("t1_kda_") {
            return Domain::FastGlm5;
        } else if name.starts_with("t1_gdp_") {
            return Domain::FastGdp;
        }
        let is_iq23 = ["_iq2_xxs", "_iq2_xs", "_iq2_s", "_iq3_xxs", "_iq3_s", "_mxfp4", "_iq1_s", "_iq1_m", "_tq1_0", "_tq2_0", "_nvfp4", "_q1_0", "_q2_0", "_ptq1_0"]
            .iter()
            .any(|s| name.contains(s));
        if is_iq23 && (name.starts_with("gguf_") || name.starts_with("gather_gguf_")) {
            Domain::GgufIq
        } else if name.starts_with("moe_") || (name.starts_with("gather_") && !name.starts_with("gather_last_")) {
            Domain::MoeAndGgufMoe
        } else if name.starts_with("gguf_") {
            Domain::GgufBase
        } else if name.starts_with("qmatmul") || name.starts_with("qmatvec") || name.starts_with("dequantize_") {
            Domain::QuantAffine
        } else if name.starts_with("qsa_") {
            Domain::QsaAttn
        } else if name.starts_with("rel_sink_") {
            Domain::RelSinkAttn
        } else if name.starts_with("mla_") {
            Domain::MlaAttn
        } else if name.starts_with("flash_paged_") {
            Domain::FlashPaged
        } else if name.starts_with("flash_") {
            Domain::FlashAttn
        } else if name.starts_with("gdr_") || name.starts_with("gdp_") || name.starts_with("mamba2_") || name.starts_with("gdn_") || name.starts_with("hc_") {
            Domain::LinearAttn
        } else if name.starts_with("kv_tq4_") {
            Domain::Tq4Kv
        } else if name.starts_with("attention_") || name.starts_with("attn_") || name.starts_with("kv_") {
            Domain::AttnKv
        } else if name.starts_with("probe_") {
            Domain::Probe
        } else {
            Domain::Core
        }
    }

    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    pub(crate) fn files(self) -> (&'static [&'static str], &'static [&'static str]) {
        match self {
            Domain::Core => (
                &[],
                &[
                    "dtype.metal",
                    "math.metal",
                    "reduce.metal",
                    "norm.metal",
                    "matmul.metal",
                    "matvec.metal",
                    "rope.metal",
                    "elementwise.metal",
                    "random.metal",
                    "sort.metal",
                ],
            ),
            Domain::AttnKv => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal"],
                &["attention.metal", "kvcache.metal"],
            ),
            Domain::FlashAttn => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal", "attention.metal"],
                &["flash_attention.metal", "flash_attention_prefill.metal"],
            ),
            Domain::RelSinkAttn => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal", "attention.metal"],
                &["rel_sink_attention.metal"],
            ),
            Domain::QsaAttn => (
                &[
                    "dtype.metal",
                    "math.metal",
                    "reduce.metal",
                    "matmul.metal",
                    "matvec.metal",
                    "attention.metal",
                    "quant.metal",
                    "elementwise.metal",
                    "sort.metal",
                    "moe.metal",
                ],
                &["qsa_select.metal", "qsa_attention.metal"],
            ),
            Domain::LinearAttn => (
                &["dtype.metal", "math.metal", "reduce.metal"],
                &["linear_attention.metal", "gdp.metal", "gdn_decode.metal", "linear_attention_grad.metal", "mamba2.metal"],
            ),
            Domain::QuantAffine => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal", "matvec.metal"],
                &["quant.metal"],
            ),
            Domain::GgufBase => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal", "matvec.metal", "quant.metal"],
                &["gguf.metal", "gguf_qmv.metal"],
            ),
            Domain::MoeAndGgufMoe => (
                &[
                    "dtype.metal",
                    "math.metal",
                    "reduce.metal",
                    "matmul.metal",
                    "matvec.metal",
                    "quant.metal",
                    "gguf.metal",
                    "gguf_qmv.metal",
                    "elementwise.metal",
                    "sort.metal",
                ],
                &["moe.metal", "moe_bucket.metal", "moe_grad.metal", "gguf_moe.metal"],
            ),
            Domain::GgufIq => (
                &[
                    "dtype.metal",
                    "math.metal",
                    "reduce.metal",
                    "matmul.metal",
                    "matvec.metal",
                    "quant.metal",
                    "gguf.metal",
                    "gguf_qmv.metal",
                    "elementwise.metal",
                    "sort.metal",
                    "moe.metal",
                    "gguf_moe.metal",
                ],
                &["gguf_iq3.metal", "gguf_iq2.metal", "gguf_iq2s.metal", "gguf_fp4.metal", "gguf_iq1.metal"],
            ),
            Domain::Probe => (
                &["dtype.metal", "math.metal", "reduce.metal"],
                &["probe.metal"],
            ),
            Domain::FastDense => (&[], &["dense_matmul_t1.metal", "dense_mv_t1.metal"]),
            Domain::FastGguf => (
                &["gguf_policies_t1.metal", "gguf_iq3_t1.metal", "gguf_iq2_t1.metal", "gguf_iq2s_t1.metal", "gguf_iq1_t1.metal", "gguf_fp4_t1.metal", "gguf_lowbit_t1.metal", "gguf_tq_t1.metal", "gguf_deq_tile_t1.metal", "gguf_deq_t_t1.metal"],
                &["gguf_mm_t1.metal", "gguf_mm_t_t1.metal", "gguf_mm64_t1.metal", "gguf_qmv_t1.metal", "gguf_q4k_t1.metal", "gguf_q5k_t1.metal", "gguf_q6k_t1.metal", "gguf_q40_t1.metal", "gguf_q80_t1.metal", "gguf_nvfp4_t1.metal"],
            ),
            Domain::FastMoe => (
                &["gguf_policies_t1.metal", "gguf_iq3_t1.metal", "gguf_iq2_t1.metal", "gguf_iq2s_t1.metal", "gguf_iq1_t1.metal", "gguf_fp4_t1.metal", "gguf_lowbit_t1.metal", "gguf_tq_t1.metal", "gguf_deq_tile_t1.metal", "gguf_deq_t_t1.metal"],
                &["moe_mm_t1.metal", "moe_mm_t_t1.metal", "moe_mm16_t1.metal", "moe_perm_t1.metal", "moe_qmv_t1.metal", "moe_bucket_qmv_t1.metal", "moe_bucket_act_spec_t1.metal", "moe_q40_t1.metal", "moe_q4k_t1.metal", "moe_route_t1.metal", "moe_route_partition_t1.metal"],
            ),
            Domain::FastAttn => (
                &[],
                &["flash_attn_t1.metal", "flash_attn_wide_t1.metal", "flash_attn_mla_t1.metal", "flash_decode_q8_affine_t1.metal", "flash_decode_t1.metal", "flash_decode_batch_t1.metal", "flash_decode_paged_t1.metal", "flash_attn_paged_t1.metal", "flash_attn_paged_wide_t1.metal", "flash_decode_mq_t1.metal", "radix_trunk_t1.metal", "decode_pv_splitk_t1.metal", "qsa_attn_t1.metal", "rel_sink_attn_t1.metal", "rel_sink_decode_row_t1.metal", "shortconv_t1.metal", "norm_t1.metal", "qkv_norm_rope_t1.metal", "mla_attn_t1.metal", "mla_dyadic_route_t1.metal", "mla_dyadic_attn_t1.metal", "mla_dyadic_mm_t1.metal", "mla_prefill_t1.metal", "mla_decode_mm_t1.metal", "csa2_attn_t1.metal"],
            ),
            Domain::MlaAttn => (
                &["dtype.metal", "math.metal", "reduce.metal"],
                &["mla_attention.metal"],
            ),
            Domain::FastGlm5 => (&[], &["mhc_t1.metal", "kda_t1.metal"]),
            Domain::Tq4Kv => (
                &["dtype.metal", "math.metal", "reduce.metal"],
                &["kv_tq4.metal", "kv_sealed_tq4.metal"],
            ),
            Domain::FastTq4 => (&[], &["flash_decode_tq4_t1.metal"]),
            Domain::SealedTq4Fast => (
                &[],
                &["flash_decode_sealed_tq4_t1.metal", "flash_prefill_tq4_t1.metal", "flash_decode_dyadic_tq4_t1.metal", "dyadic_sub16_t1.metal", "paged_dyadic_route_t1.metal", "flash_decode_paged_sealed_tq4_t1.metal"],
            ),
            Domain::FastGdp => (&[], &["gdp_t1.metal"]),
            Domain::FastM5Tensor => (
                &["gguf_policies_t1.metal", "gguf_fp4_t1.metal", "gguf_lowbit_t1.metal", "gguf_tq_t1.metal", "gguf_deq_tile_t1.metal"],
                &["m5_dense_matmul_t1.metal", "m5_gguf_mm_t1.metal", "m5_fp4_mm_t1.metal"],
            ),
            Domain::LoraMoe => (&[], &[]),
            Domain::FlashPaged => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal", "attention.metal", "flash_attention.metal"],
                &["flash_attention_paged.metal"],
            ),
        }
    }

    /// Build the self-contained MSL translation unit for this domain: prerequisite templates
    /// under `RX_GENERATED` (no duplicate template instantiations), followed by active files
    /// with `RX_INSTANTIATE` re-enabled. T1 fast domains use `FAST_PRELUDE` (or `FAST_M5_PRELUDE`
    /// for Metal 4.0 tensor-ops domains) and `FAST_SOURCES` exclusively so T1 and T2 shader sets
    /// never mix.
    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    pub(crate) fn source(self, simdgroup_bf16: bool) -> String {
        if self == Self::LoraMoe {
            return concat!(
                include_str!("msl/prelude.metal"), "\n",
                include_str!("msl/dtype.metal"), "\n",
                include_str!("msl/fast/step_control.h"), "\n",
                include_str!("msl/fast/lora_moe_t1.metal"),
            ).into();
        }
        let (prereqs, active) = self.files();
        if self.is_metal4() {
            let mut s = String::from(FAST_M5_PRELUDE);
            for (name, src) in FAST_SOURCES.iter().filter(|(n, _)| prereqs.contains(n)) {
                s.push_str(&format!("\n// ===== {name} (fast m5 prereq) =====\n"));
                s.push_str(src);
            }
            for (name, src) in FAST_SOURCES.iter().filter(|(n, _)| active.contains(n)) {
                s.push_str(&format!("\n// ===== {name} =====\n"));
                s.push_str(src);
            }
            return s;
        }
        if self.is_fast() {
            let mut s = String::new();
            if simdgroup_bf16 {
                s.push_str("#define RX_T1_BF16_SIMDGROUP 1\n");
            }
            s.push_str(FAST_PRELUDE);
            for (name, src) in FAST_SOURCES.iter().filter(|(n, _)| prereqs.contains(n)) {
                s.push_str(&format!("\n// ===== {name} (fast prereq) =====\n"));
                s.push_str(src);
            }
            for (name, src) in FAST_SOURCES.iter().filter(|(n, _)| active.contains(n)) {
                s.push_str(&format!("\n// ===== {name} =====\n"));
                s.push_str(src);
            }
            return s;
        }
        let mut s = String::from(PRELUDE);
        if !prereqs.is_empty() {
            s.push_str("\n#define RX_GENERATED 1\n");
            for (name, src) in SOURCES.iter().filter(|(n, _)| prereqs.contains(n)) {
                s.push_str(&format!("\n// ===== {name} (prereq) =====\n"));
                s.push_str(src);
            }
            s.push_str(
                "\n#undef RX_GENERATED\n#undef RX_INSTANTIATE\n\
                 #define RX_INSTANTIATE(NAME, FUNC, ...) \\\n    \
                 template [[host_name(NAME)]] [[kernel]] decltype(FUNC<__VA_ARGS__>) FUNC<__VA_ARGS__>;\n",
            );
        }
        for (name, src) in SOURCES.iter().filter(|(n, _)| active.contains(n)) {
            s.push_str(&format!("\n// ===== {name} =====\n"));
            s.push_str(src);
        }
        s
    }
}
