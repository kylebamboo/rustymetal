use kernels::GpuCaps;
use kernels::metal::{Error, Result};

pub(super) fn kernel_names(caps: GpuCaps, include_gemm: bool, paged_only: bool) -> Result<Vec<String>> {
    if paged_only {
        return Ok(paged_sealed_kernel_names().collect());
    }
    let mut names = decode_kernel_names(caps.simdgroup_bf16);
    for name in &names {
        if !is_decode_kernel(name) {
            return Err(Error::Internal(format!("generated decode kernel `{name}` is outside the memo §4 filter")));
        }
    }
    names.extend([
        "t1_lora_moe_shrink_f32", "t1_lora_moe_shrink_bf16",
        "t1_lora_moe_expand_add_f32", "t1_lora_moe_expand_add_bf16",
    ].map(str::to_owned));
    names.extend(d72_prefill_kernel_names());
    names.extend(paged_sealed_kernel_names());
    names.extend(contiguous_dyadic_kernel_names());
    names.extend(contiguous_sealed_decode_kernel_names());
    if caps.simdgroup_f16_f32 {
        names.extend(["t1_attn_csa2_f32", "t1_attn_csa2_f16"].map(str::to_owned));
        names.extend(["f32", "f16", "bf16"].map(|dt| format!("t1_attn_csa2_reduce_{dt}")));
        if caps.simdgroup_bf16 {
            names.push("t1_attn_csa2_bf16".into());
        }
    }
    names.extend(["f32", "f16", "bf16"].map(|dt| format!("t1_mhc_dsv4_{dt}")));
    names.extend(["t1_moe_route_partition_sram", "t1_moe_route_partition"].map(str::to_owned));
    if caps.metal4_tensor {
        names.extend(m5_fp4_kernel_names());
    }
    if include_gemm {
        let gemm = gemm_kernel_names();
        for name in &gemm {
            if !is_gemm_kernel(name) {
                return Err(Error::Internal(format!("generated GEMM kernel `{name}` is outside the T1 GEMM filter")));
            }
        }
        names.extend(gemm);
    }
    Ok(names)
}

/// Memo §4 decode-kernel host-name filter (T1 decode only; §5 families excluded).
fn is_decode_kernel(name: &str) -> bool {
    const PREFIXES: [&str; 27] = [
        "t1_dense_mv_",
        "t1_gguf_qmv_m1_",
        "t1_gguf_qmv_act_",
        "t1_moe_gguf_qmv_",
        "t1_moe_gguf_bucket_qmv_",
        "t1_moe_route_v3_topk_",
        "t1_moe_route_softmax_",
        "t1_moe_combine_sigmoid_",
        "t1_attn_flash_decode_",
        "t1_tq4_flash_decode_",
        "t1_attn_radix_trunk_",
        "t1_attn_pv_splitk_",
        "t1_attn_pv_reduce_",
        "t1_attn_mla_decode_mm_",
        "t1_attn_rel_sink_decode_",
        "t1_attn_norm_add_norm_",
        "t1_attn_add_rms_norm_",
        "t1_moe_combine_rms_norm_",
        "t1_gemma4_post_attn_norms_",
        "t1_gemma4_post_ffn_norms_",
        "t1_lfm2_shortconv_decode",
        "t1_lfm2_shortconv_prefill",
        "t1_mla_kv_prep_",
        "t1_mla_dyadic_",
        "t1_mla_page_moments_",
        "t1_qkv_rms_norm_rope_",
        "t1_gdp_",
    ];
    if PREFIXES.iter().any(|p| name.starts_with(p)) {
        return true;
    }
    // The q4k/q5k/q6k/q40/q80/nvfp4 (and MoE q40/q4k) files are decode for the `qmv` and `act` kinds only.
    const SCHED_PREFIXES: [&str; 8] = [
        "t1_gguf_q4k_",
        "t1_gguf_q5k_",
        "t1_gguf_q6k_",
        "t1_gguf_q40_",
        "t1_gguf_q80_",
        "t1_gguf_nvfp4_",
        "t1_moe_gguf_q40_",
        "t1_moe_gguf_q4k_",
    ];
    SCHED_PREFIXES.iter().any(|p| {
        name.strip_prefix(p)
            .is_some_and(|rest| rest.starts_with("qmv_") || rest.starts_with("act_"))
    })
}

/// T1 tiled GEMM host-name filter enabled by `--include-gemm` (`dense_matmul_t1.metal`,
/// `gguf_mm_t1.metal`, `gguf_mm64_t1.metal`, `moe_mm_t1.metal`, `moe_mm16_t1.metal`, and `moe_perm_t1.metal`).
fn is_gemm_kernel(name: &str) -> bool {
    const GEMM_PREFIXES: [&str; 19] = [
        "t1_dense_mm64_",
        "t1_dense_mm32_",
        "t1_dense_mm16_",
        "t1_dense_sk_reduce_",
        "t1_gguf_mm64_",
        "t1_gguf_mm64_act_",
        "t1_gguf_mm64x32_",
        "t1_gguf_mm32_",
        "t1_gguf_mm16_",
        "t1_gguf_sk_reduce_",
        "t1_moe_gguf_mm64_",
        "t1_moe_gguf_mm32_",
        "t1_moe_gguf_mm16_",
        "t1_moe_perm_gather_",
        "t1_moe_combine_perm_",
        "t1_moe_dense_mm64_",
        "t1_moe_dense_mm32_",
        "t1_dense_mm16_sk_",
        "t1_gguf_mm16_sk_",
    ];
    !is_decode_kernel(name) && GEMM_PREFIXES.iter().any(|p| name.starts_with(p))
}

const DTYPES: [&str; 3] = ["f32", "f16", "bf16"];
const KV_DTYPES: [&str; 5] = ["f32", "f16", "bf16", "f32_kvf16", "f32_kvbf16"];
const GGUF_FORMATS: [&str; 26] = [
    "q8_0", "q4_k", "q6_k", "q4_0", "q4_1", "q5_0", "q5_1", "q2_k", "q3_k", "q5_k", "iq4_nl", "iq4_xs",
    "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m", "mxfp4", "nvfp4", "q1_0", "q2_0", "ptq1_0", "tq1_0", "tq2_0",
];
const DENSE_MV_DTAGS: [&str; 5] = ["f32", "f16", "f16_f32", "bf16", "bf16_f32"];
const DENSE_MV_NC_DTAGS: [&str; 7] = ["f32", "f16", "f16_f32", "bf16", "bf16_f32", "f32_w16", "f32_wbf16"];
const FLASH_DECODE_D: [u32; 4] = [64, 128, 256, 512];
const REL_SINK_D: [u32; 3] = [64, 128, 256];

pub(super) fn is_paged_sealed_kernel(name: &str) -> bool {
    name.starts_with("t1_tq4_paged_dyadic_") || name.starts_with("t1_tq4_paged_sealed_")
}

pub(super) fn paged_sealed_kernel_names() -> impl Iterator<Item = String> {
    let paged = [64, 80, 128, 256, 512].into_iter().flat_map(|d| {
        ["f32", "f16", "bf16"].map(|dt| format!("t1_tq4_paged_dyadic_sign_d{d}_{dt}"))
    });
    let attend = [64, 128, 256, 512].into_iter().flat_map(|d| {
        ["attend", "sparse"].into_iter().flat_map(move |mode| {
            ["f16", "bf16", "f32_kvf16", "f32_kvbf16"].map(|dt| format!("t1_tq4_paged_sealed_{mode}_d{d}_{dt}"))
        })
    });
    paged.chain([
        "t1_tq4_paged_dyadic_score",
        "t1_tq4_paged_dyadic_route",
        "t1_tq4_paged_dyadic_fold",
        "t1_tq4_paged_dyadic_header",
    ].map(str::to_owned)).chain(attend)
}

pub(super) fn contiguous_dyadic_kernel_names() -> impl Iterator<Item = String> {
    FLASH_DECODE_D
        .into_iter()
        .flat_map(|d| {
            ["f32", "f16", "bf16"]
                .map(|dt| format!("t1_tq4_dyadic_route_d{d}_{dt}"))
                .into_iter()
                .chain(["f32", "f16", "bf16"].map(|dt| format!("t1_tq4_dyadic_score_sub16_kv_d{d}_{dt}")))
                .chain(["f16", "bf16"].map(|dt| format!("t1_tq4_dyadic_sync_range_d{d}_{dt}")))
                .chain(
                    ["f16", "bf16", "f32_kvf16", "f32_kvbf16"]
                        .map(|dt| format!("t1_tq4_dyadic_attend_d{d}_{dt}")),
                )
                .chain(
                    ["f16", "bf16", "f32_kvf16", "f32_kvbf16"]
                        .map(|dt| format!("t1_tq4_dyadic_res_lse_d{d}_{dt}")),
                )
        })
        .chain(["t1_tq4_dyadic_pool_lse".to_owned()])
}

pub(super) fn contiguous_sealed_decode_kernel_names() -> impl Iterator<Item = String> {
    let decode = FLASH_DECODE_D.into_iter().flat_map(|d| {
        ["f16", "bf16", "f32_kvf16", "f32_kvbf16"].map(|dt| format!("t1_tq4_sealed_decode_d{d}_{dt}"))
    });
    let merge = FLASH_DECODE_D.into_iter().flat_map(|d| {
        ["f16", "bf16", "f32"].map(|dt| format!("t1_tq4_sealed_merge_d{d}_{dt}"))
    });
    decode
        .chain(std::iter::once(
            "t1_tq4_sealed_decode_d128_f32_kvbf16_shared_dense".to_owned(),
        ))
        .chain(merge)
}

fn d72_prefill_kernel_names() -> impl Iterator<Item = String> {
    KV_DTYPES.into_iter().map(|dt| format!("t1_attn_flash_prefill_d72_{dt}"))
}

fn m5_fp4_kernel_names() -> Vec<String> {
    let mut names = Vec::with_capacity(45);
    for fmt in ["mxfp4", "nvfp4", "q2_0", "tq1_0", "tq2_0"] {
        for dt in DTYPES {
            names.push(format!("t1_m5_fp4_mm32_{fmt}_{dt}"));
            names.push(format!("t1_m5_moe_fp4_mm32_{fmt}_{dt}"));
            names.push(format!("t1_m5_moe_fp4_mm32_act_{fmt}_{dt}"));
        }
    }
    names
}

/// Every host name instantiated across `dense_matmul_t1.metal`, `gguf_mm_t1.metal`, and
/// `moe_mm_t1.metal`, audited when `--include-gemm` is supplied.
fn gemm_kernel_names() -> Vec<String> {
    let mut names = Vec::new();
    for tile in ["mm64", "mm32", "mm16"] {
        for tag in DENSE_MV_DTAGS {
            names.push(format!("t1_dense_{tile}_{tag}"));
        }
    }
    for dt in DTYPES {
        names.push(format!("t1_dense_mm16_sk_{dt}"));
        names.push(format!("t1_dense_sk_reduce_{dt}"));
    }
    for fmt in GGUF_FORMATS {
        for dt in DTYPES {
            for kind in ["mm64", "mm64_act", "mm64x32", "mm32", "mm16", "mm16_sk", "mm16_act"] {
                names.push(format!("t1_gguf_{kind}_{fmt}_{dt}"));
            }
        }
    }
    for dt in DTYPES {
        names.push(format!("t1_gguf_sk_reduce_{dt}"));
    }
    for fmt in GGUF_FORMATS {
        names.push(format!("t1_moe_gguf_mm16_act_perm_{fmt}"));
        for dt in DTYPES {
            names.push(format!("t1_moe_gguf_mm64_{fmt}_{dt}"));
            names.push(format!("t1_moe_gguf_mm32_{fmt}_{dt}"));
            names.push(format!("t1_moe_gguf_mm16_{fmt}_{dt}"));
            names.push(format!("t1_moe_gguf_mm16_act_{fmt}_{dt}"));
            names.push(format!("t1_moe_gguf_mm16_perm_{fmt}_{dt}"));
        }
    }
    for dt in DTYPES {
        names.push(format!("t1_moe_perm_gather_{dt}"));
        names.push(format!("t1_moe_combine_perm_{dt}"));
    }
    for (ltag, dtag) in [("f32", "f32"), ("f16", "f16"), ("bf16", "bf16"), ("f32", "f16"), ("f32", "bf16")] {
        names.push(format!("t1_moe_combine_perm_sigmoid_{ltag}_{dtag}"));
    }
    for tag in DENSE_MV_DTAGS {
        names.push(format!("t1_moe_dense_mm64_{tag}"));
        names.push(format!("t1_moe_dense_mm32_{tag}"));
    }
    names
}

/// Every host name instantiated for the memo §4 decode families, in source order.
fn decode_kernel_names(simdgroup_bf16: bool) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    // dense_mv_t1.metal: t1_dense_mv_nc_{7 tags} + t1_dense_mv_kc_{5 tags}
    for dt in DENSE_MV_NC_DTAGS {
        names.push(format!("t1_dense_mv_nc_{dt}"));
    }
    for dt in DENSE_MV_DTAGS {
        names.push(format!("t1_dense_mv_kc_{dt}"));
    }
    // gguf_qmv_t1.metal: m1 (token), m1_add (residual epilogue), and act (T=1 fused epilogue), 26 formats x 3 dtypes
    for fmt in GGUF_FORMATS {
        for dt in DTYPES {
            names.push(format!("t1_gguf_qmv_m1_{fmt}_{dt}"));
            names.push(format!("t1_gguf_qmv_m1_add_{fmt}_{dt}"));
            names.push(format!("t1_gguf_qmv_act_{fmt}_{dt}"));
        }
    }
    // gguf_{q4k,q5k,q6k,q40}_t1.metal: the schedules their host tables instantiate
    push_schedules(&mut names, "t1_gguf_q4k_", "qmv", &[(2, 2), (4, 2), (6, 1), (6, 2)]);
    push_schedules(&mut names, "t1_gguf_q4k_", "qmv_add", &[(2, 2), (4, 2), (6, 1), (6, 2)]);
    push_schedules(&mut names, "t1_gguf_q4k_", "act", &[(4, 2)]);
    push_schedules(&mut names, "t1_gguf_q5k_", "qmv", &[(2, 2)]);
    push_schedules(&mut names, "t1_gguf_q5k_", "qmv_add", &[(2, 2)]);
    push_schedules(&mut names, "t1_gguf_q5k_", "act", &[(2, 2)]);
    push_schedules(&mut names, "t1_gguf_q6k_", "qmv", &[(2, 2)]);
    push_schedules(&mut names, "t1_gguf_q6k_", "qmv_add", &[(2, 2)]);
    push_schedules(&mut names, "t1_gguf_q6k_", "act", &[(2, 4)]);
    push_schedules(&mut names, "t1_gguf_q40_", "qmv", &[(2, 2), (2, 4), (3, 2), (3, 4), (4, 2), (4, 4), (4, 1)]);
    push_schedules(&mut names, "t1_gguf_q40_", "qmv_add", &[(2, 2), (3, 4)]);
    push_schedules(&mut names, "t1_gguf_q40_", "act", &[(2, 4), (2, 2), (1, 4)]);
    push_schedules(&mut names, "t1_gguf_q80_", "qmv", &[(2, 2), (4, 2), (3, 4)]);
    push_schedules(&mut names, "t1_gguf_q80_", "qmv_add", &[(2, 2), (4, 2), (3, 4)]);
    push_schedules(&mut names, "t1_gguf_q80_", "act", &[(2, 4)]);
    push_schedules(&mut names, "t1_gguf_nvfp4_", "qmv", &[(2, 2), (4, 2), (3, 4)]);
    push_schedules(&mut names, "t1_gguf_nvfp4_", "qmv_add", &[(2, 2), (4, 2), (3, 4)]);
    push_schedules(&mut names, "t1_gguf_nvfp4_", "act", &[(2, 4)]);
    // moe_qmv_t1.metal, moe_bucket_qmv_t1.metal, and moe_q40_t1.metal
    for fmt in GGUF_FORMATS {
        for dt in DTYPES {
            names.push(format!("t1_moe_gguf_qmv_{fmt}_{dt}"));
            names.push(format!("t1_moe_gguf_qmv_act_{fmt}_{dt}"));
            names.push(format!("t1_moe_gguf_bucket_qmv_{fmt}_{dt}"));
            names.push(format!("t1_moe_gguf_bucket_qmv_act_{fmt}_{dt}"));
        }
    }
    push_schedules(&mut names, "t1_moe_gguf_q40_", "qmv", &[(2, 2), (2, 4), (4, 2)]);
    push_schedules(&mut names, "t1_moe_gguf_q40_", "act", &[(2, 4)]);
    push_schedules(&mut names, "t1_moe_gguf_q4k_", "qmv", &[(2, 2), (4, 2)]);
    push_schedules(&mut names, "t1_moe_gguf_q4k_", "act", &[(4, 2)]);
    // moe_route_t1.metal: v3 sigmoid top-k routing, weight-in-registers combine, and softmax top-k routing
    for dt in DTYPES {
        names.push(format!("t1_moe_route_v3_topk_{dt}"));
    }
    for (ltag, dtag) in [("f32", "f32"), ("f16", "f16"), ("bf16", "bf16"), ("f32", "f16"), ("f32", "bf16")] {
        names.push(format!("t1_moe_combine_sigmoid_{ltag}_{dtag}"));
        names.push(format!("t1_moe_combine_sigmoid_add_{ltag}_{dtag}"));
        names.push(format!("t1_moe_route_softmax_{ltag}_{dtag}"));
    }
    // flash_decode_t1.metal + flash_decode_paged_t1.metal + flash_decode_mq_t1.metal:
    // decode + paged + mq + batch (5 KV dtags x 4 D), q8 (3 x 4), reduce/gated (3), plus TQ4 paged (2 x 3 x 4)
    for dt in KV_DTYPES {
        for d in FLASH_DECODE_D {
            names.push(format!("t1_attn_flash_decode_d{d}_{dt}"));
            names.push(format!("t1_attn_flash_decode_paged_d{d}_{dt}"));
            names.push(format!("t1_attn_flash_decode_mq_d{d}_{dt}"));
            names.push(format!("t1_attn_flash_decode_batch_d{d}_{dt}"));
        }
    }
    for dt in DTYPES {
        for d in FLASH_DECODE_D {
            names.push(format!("t1_attn_flash_decode_q8_d{d}_{dt}"));
            names.push(format!("t1_tq4_flash_decode_paged_d{d}_{dt}"));
            names.push(format!("t1_tq4_flash_decode_k8v4_paged_d{d}_{dt}"));
        }
        names.push(format!("t1_attn_flash_decode_reduce_{dt}"));
        names.push(format!("t1_attn_flash_decode_reduce_gated_{dt}"));
    }
    // radix_trunk_t1.metal: Split-K MMA + segment + merge (native-F16 KV, D in {64, 128, 256})
    for dt in ["f16", "f32_kvf16"] {
        for d in REL_SINK_D {
            names.push(format!("t1_attn_radix_trunk_mm_d{d}_{dt}"));
            names.push(format!("t1_attn_radix_trunk_seg_d{d}_{dt}"));
        }
    }
    for dt in ["f16", "f32"] {
        names.push(format!("t1_attn_radix_trunk_merge_{dt}"));
    }
    // decode_pv_splitk_t1.metal: splitk (5 KV dtags) + reduce (3 dtypes)
    for dt in KV_DTYPES {
        names.push(format!("t1_attn_pv_splitk_{dt}"));
    }
    for dt in DTYPES {
        names.push(format!("t1_attn_pv_reduce_{dt}"));
    }
    // mla_decode_mm_t1.metal: the two bf16 tags exist only under RX_T1_BF16_SIMDGROUP
    for tag in ["f16", "f32_f16"] {
        names.push(format!("t1_attn_mla_decode_mm_{tag}"));
    }
    if simdgroup_bf16 {
        for tag in ["bf16", "f32_bf16"] {
            names.push(format!("t1_attn_mla_decode_mm_{tag}"));
        }
    }
    for dt in DTYPES {
        for tile in [8, 16] {
            names.push(format!("t1_mla_dyadic_route_{dt}_h{tile}"));
        }
        names.push(format!("t1_mla_page_moments_{dt}"));
        names.push(format!("t1_mla_dyadic_merge_{dt}"));
    }
    names.extend(["t1_mla_dyadic_moments", "t1_mla_dyadic_tree_copy", "t1_mla_dyadic_tree_merge"].map(str::to_owned));
    for pair in ["f32", "f16", "bf16", "f32_f16", "f32_bf16"] {
        names.push(format!("t1_mla_dyadic_attn_{pair}"));
    }
    names.extend(["t1_mla_dyadic_mm_f16", "t1_mla_dyadic_mm_f32_f16"].map(str::to_owned));
    if simdgroup_bf16 {
        names.extend(["t1_mla_dyadic_mm_bf16", "t1_mla_dyadic_mm_f32_bf16"].map(str::to_owned));
    }
    // rel_sink_attn_t1.metal + rel_sink_decode_row_t1.metal: decode + decode_row d{64,128,256} (5 KV dtags) + decode_reduce (3)
    for dt in KV_DTYPES {
        for d in REL_SINK_D {
            names.push(format!("t1_attn_rel_sink_decode_d{d}_{dt}"));
            names.push(format!("t1_attn_rel_sink_decode_row_d{d}_{dt}"));
        }
    }
    for dt in DTYPES {
        names.push(format!("t1_attn_rel_sink_decode_reduce_{dt}"));
    }
    // shortconv_t1.metal: LFM2 T=1 decode and T>=2 prefill shortconv
    names.push("t1_lfm2_shortconv_decode".to_string());
    names.push("t1_lfm2_shortconv_prefill".to_string());
    // norm_t1.metal: activation dtype + weight dtype pairs
    for (dtag, wtag) in [("f32", "f32"), ("f16", "f16"), ("bf16", "bf16"), ("f16", "f32"), ("bf16", "f32")] {
        names.push(format!("t1_attn_norm_add_norm_{dtag}_{wtag}"));
        names.push(format!("t1_attn_add_rms_norm_{dtag}_{wtag}"));
        names.push(format!("t1_moe_combine_rms_norm_{dtag}_{wtag}"));
        names.push(format!("t1_gemma4_post_attn_norms_{dtag}_{wtag}"));
        names.push(format!("t1_gemma4_post_ffn_norms_{dtag}_{wtag}"));
        names.push(format!("t1_mla_kv_prep_{dtag}_{wtag}"));
    }
    // qkv_norm_rope_t1.metal: all 9 (dt, wt) in {f32, f16, bf16}^2
    for dtag in DTYPES {
        for wtag in DTYPES {
            names.push(format!("t1_qkv_rms_norm_rope_{dtag}_{wtag}"));
        }
    }
    // gdp_t1.metal: vectorized float4 (c1/c2 x e1/e2) + scalar e1..e8
    for cps in [1u32, 2u32] {
        for ne4 in [1u32, 2u32] {
            names.push(format!("t1_gdp_f32_vec4_c{cps}_e{ne4}"));
        }
    }
    for ne in 1u32..=8u32 {
        names.push(format!("t1_gdp_f32_e{ne}"));
    }
    names
}

/// Push `{prefix}{kind}_nr{nr}_sg{sg}_{dt}` for every schedule x dtype tag.
fn push_schedules(names: &mut Vec<String>, prefix: &str, kind: &str, schedules: &[(u32, u32)]) {
    for &(nr, sg) in schedules {
        for dt in DTYPES {
            names.push(format!("{prefix}{kind}_nr{nr}_sg{sg}_{dt}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reflection::domain_group;
    use std::collections::HashSet;

    #[test]
    fn combined_inventory_is_unique_and_covers_each_hardware_family() -> Result<()> {
        for (f16, bf16, metal4, tensor, count) in [
            (false, false, false, false, 1133),
            (true, false, false, false, 1138),
            (true, false, true, false, 1138),
            (true, true, false, false, 1143),
            (true, true, true, false, 1143),
            (true, true, true, true, 1188),
        ] {
            let caps = GpuCaps {
                simdgroup_f16_f32: f16, simdgroup_bf16: bf16, metal4, metal4_tensor: tensor,
            };
            let names = kernel_names(caps, false, false)?;
            let with_gemm = kernel_names(caps, true, false)?;
            assert_eq!(names.len(), count, "{caps:?}");
            assert_eq!(&with_gemm[..count], names.as_slice());
            assert_eq!(with_gemm.len(), count + 1007);
            let mut seen = HashSet::new();
            for name in &with_gemm {
                assert!(seen.insert(name), "duplicate kernel {name} on {caps:?}");
                assert_ne!(domain_group(name), "other", "{name}");
            }
            let paged = kernel_names(caps, false, true)?;
            assert_eq!(paged.len(), 51);
            assert!(paged.iter().all(|name| seen.contains(name)));
            for (prefix, domain, expected) in [
                ("t1_attn_flash_prefill_d72_", "t1_attn", 5),
                ("t1_tq4_dyadic_", "t1_sealed_tq4", 65),
                ("t1_tq4_paged_", "t1_sealed_tq4", 51),
                ("t1_tq4_sealed_", "t1_sealed_tq4", 29),
                ("t1_attn_csa2_", "t1_attn", 5 * usize::from(f16) + usize::from(bf16)),
                ("t1_mhc_dsv4_", "t1_glm5", 3),
                ("t1_moe_route_partition", "t1_moe", 2),
                ("t1_m5_", "t1_m5_tensor", 45 * usize::from(tensor)),
            ] {
                let family = names.iter().filter(|name| name.starts_with(prefix));
                assert_eq!(family.clone().count(), expected, "{prefix} on {caps:?}");
                for name in family {
                    assert_eq!(domain_group(name), domain, "{name}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn contiguous_dyadic_audit_covers_65_kernels_in_the_sealed_domain() {
        let mut seen = HashSet::new();
        for name in contiguous_dyadic_kernel_names() {
            assert_eq!(domain_group(&name), "t1_sealed_tq4", "{name}");
            assert!(seen.insert(name));
        }
        assert_eq!(seen.len(), 65);
    }

    #[test]
    fn contiguous_sealed_decode_audit_covers_29_kernels_in_the_sealed_domain() {
        let mut seen = HashSet::new();
        for name in contiguous_sealed_decode_kernel_names() {
            assert_eq!(domain_group(&name), "t1_sealed_tq4", "{name}");
            assert!(seen.insert(name));
        }
        assert_eq!(seen.len(), 29);
        assert!(seen.contains("t1_tq4_sealed_decode_d128_f32_kvbf16_shared_dense"));
        assert_eq!(seen.iter().filter(|n| n.starts_with("t1_tq4_sealed_decode_")).count(), 17);
        assert_eq!(seen.iter().filter(|n| n.starts_with("t1_tq4_sealed_merge_")).count(), 12);
    }

    #[test]
    fn gemm_list_is_unique_disjoint_from_decode_and_covers_all_mm_families() {
        let gemm = gemm_kernel_names();
        let decode: HashSet<String> = decode_kernel_names(true).into_iter().collect();
        let mut seen = HashSet::new();
        for name in &gemm {
            assert!(seen.insert(name.as_str()), "duplicate GEMM kernel name {name}");
            assert!(is_gemm_kernel(name), "{name} rejected by is_gemm_kernel");
            assert!(!is_decode_kernel(name) && !decode.contains(name), "{name} overlaps decode list");
            assert_ne!(domain_group(name), "other", "{name} has no T1 fast domain");
        }
        let count = |p: &str| gemm.iter().filter(|n| n.starts_with(p)).count();
        assert_eq!(count("t1_dense_mm64_"), 5);
        assert_eq!(count("t1_dense_mm32_"), 5);
        assert_eq!(count("t1_dense_mm16_"), 8); // 5 mm16 + 3 mm16_sk
        assert_eq!(count("t1_dense_sk_reduce_"), 3);
        assert_eq!(count("t1_gguf_mm64_"), 156); // 78 mm64 + 78 mm64_act
        assert_eq!(count("t1_gguf_mm64_act_"), 78);
        assert_eq!(count("t1_gguf_mm64x32_"), 78);
        assert_eq!(count("t1_gguf_mm32_"), 78);
        assert_eq!(count("t1_gguf_mm16_"), 234); // 78 mm16 + 78 mm16_sk + 78 mm16_act
        assert_eq!(count("t1_gguf_sk_reduce_"), 3);
        assert_eq!(count("t1_moe_gguf_mm64_"), 78);
        assert_eq!(count("t1_moe_gguf_mm32_"), 78);
        assert_eq!(count("t1_moe_gguf_mm16_"), 260); // 78 mm16 + 78 mm16_act + 78 mm16_perm + 26 mm16_act_perm
        assert_eq!(count("t1_moe_perm_gather_"), 3);
        assert_eq!(count("t1_moe_combine_perm_"), 8); // 3 weighted + 5 sigmoid
        assert_eq!(count("t1_moe_dense_mm64_"), 5);
        assert_eq!(count("t1_moe_dense_mm32_"), 5);
        assert_eq!(gemm.len(), 1007);
    }

    #[test]
    fn audits_all_d72_flash_prefill_variants_separately_from_decode() {
        let names: Vec<_> = d72_prefill_kernel_names().collect();
        assert_eq!(names, [
            "t1_attn_flash_prefill_d72_f32",
            "t1_attn_flash_prefill_d72_f16",
            "t1_attn_flash_prefill_d72_bf16",
            "t1_attn_flash_prefill_d72_f32_kvf16",
            "t1_attn_flash_prefill_d72_f32_kvbf16",
        ]);
        for name in names {
            assert_eq!(domain_group(&name), "t1_attn");
            assert!(!is_decode_kernel(&name));
        }
    }

    #[test]
    fn decode_name_filter_accepts_memo_section_4_families() {
        let accepted = [
            "t1_dense_mv_nc_f32",
            "t1_dense_mv_nc_f32_w16",
            "t1_dense_mv_nc_f32_wbf16",
            "t1_dense_mv_kc_bf16_f32",
            "t1_gguf_qmv_m1_q8_0_bf16",
            "t1_gguf_qmv_m1_add_q8_0_bf16",
            "t1_gguf_qmv_act_ptq1_0_f32",
            "t1_gguf_q4k_qmv_nr2_sg2_f16",
            "t1_gguf_q4k_qmv_nr4_sg2_f32",
            "t1_gguf_q4k_qmv_add_nr4_sg2_bf16",
            "t1_gguf_q4k_qmv_add_nr6_sg2_bf16",
            "t1_gguf_q4k_act_nr4_sg2_f32",
            "t1_gguf_q5k_qmv_nr2_sg2_bf16",
            "t1_gguf_q5k_qmv_add_nr2_sg2_bf16",
            "t1_gguf_q6k_qmv_add_nr2_sg2_f16",
            "t1_gguf_q6k_act_nr2_sg4_f32",
            "t1_gguf_q40_qmv_nr4_sg1_f16",
            "t1_gguf_q40_qmv_nr3_sg4_f32",
            "t1_gguf_q40_qmv_nr4_sg4_bf16",
            "t1_gguf_q40_qmv_add_nr2_sg2_bf16",
            "t1_gguf_q40_qmv_add_nr3_sg4_bf16",
            "t1_gguf_q80_qmv_nr4_sg2_bf16",
            "t1_gguf_q80_qmv_add_nr3_sg4_f16",
            "t1_gguf_q80_act_nr2_sg4_f32",
            "t1_gguf_nvfp4_qmv_nr4_sg2_bf16",
            "t1_gguf_nvfp4_qmv_add_nr3_sg4_f16",
            "t1_gguf_nvfp4_act_nr2_sg4_f32",
            "t1_moe_gguf_qmv_q4_k_f16",
            "t1_moe_gguf_qmv_act_iq4_xs_bf16",
            "t1_moe_gguf_bucket_qmv_q6_k_f32",
            "t1_moe_gguf_bucket_qmv_act_mxfp4_bf16",
            "t1_attn_flash_decode_d64_f32",
            "t1_attn_flash_decode_paged_d128_bf16",
            "t1_tq4_flash_decode_paged_d128_f16",
            "t1_tq4_flash_decode_k8v4_paged_d256_f32",
            "t1_attn_flash_decode_mq_d128_f16",
            "t1_attn_flash_decode_q8_d512_bf16",
            "t1_attn_flash_decode_reduce_f32",
            "t1_attn_flash_decode_reduce_gated_bf16",
            "t1_attn_flash_decode_batch_d256_f32_kvbf16",
            "t1_attn_pv_splitk_f16",
            "t1_attn_pv_reduce_bf16",
            "t1_attn_mla_decode_mm_f16",
            "t1_attn_mla_decode_mm_f32_bf16",
            "t1_attn_rel_sink_decode_d128_f32_kvf16",
            "t1_attn_rel_sink_decode_row_d64_f32_kvbf16",
            "t1_attn_rel_sink_decode_reduce_bf16",
            "t1_attn_norm_add_norm_bf16_f32",
            "t1_moe_gguf_q40_qmv_nr2_sg2_bf16",
            "t1_moe_gguf_q40_qmv_nr2_sg4_bf16",
            "t1_moe_gguf_q40_qmv_nr4_sg2_bf16",
            "t1_moe_gguf_q40_act_nr2_sg4_f16",
            "t1_moe_gguf_q4k_qmv_nr2_sg2_bf16",
            "t1_moe_gguf_q4k_qmv_nr4_sg2_bf16",
            "t1_moe_gguf_q4k_act_nr4_sg2_f16",
            "t1_moe_combine_rms_norm_bf16_f32",
            "t1_gemma4_post_attn_norms_bf16_f32",
            "t1_gemma4_post_ffn_norms_bf16_f32",
            "t1_attn_add_rms_norm_f32_f32",
            "t1_lfm2_shortconv_decode",
            "t1_lfm2_shortconv_prefill",
            "t1_moe_route_v3_topk_f32",
            "t1_moe_route_softmax_f32_bf16",
            "t1_moe_combine_sigmoid_f32_f32",
            "t1_moe_combine_sigmoid_add_f32_bf16",
            "t1_mla_kv_prep_bf16_f32",
            "t1_qkv_rms_norm_rope_bf16_f32",
            "t1_qkv_rms_norm_rope_f32_f16",
        ];
        for name in accepted {
            assert!(is_decode_kernel(name), "{name} must be listed as a T1 decode kernel");
        }
    }

    #[test]
    fn decode_name_filter_rejects_memo_section_5_families() {
        let rejected = [
            // Prefill / GEMM
            "t1_dense_mm16_f32",
            "t1_dense_mm64_bf16",
            "t1_gguf_mm_nr4_sg2_f16",
            "t1_gguf_q4k_mm_nr2_sg2_f32",
            "t1_moe_gguf_q40_mm_nr2_sg2_f32",
            "t1_moe_gguf_q4k_mm_nr4_sg2_f32",
            "t1_moe_gguf_mm_q4_k_f32",
            "t1_moe_dense_mm32_f32",
            "t1_attn_flash_prefill_d128_f32",
            "t1_attn_mla_prefill_f16",
            "t1_attn_rel_sink_prefill_d128_f32",
            // Not decode-only (MTP / QSA / MLA splitk / shortconv / mhc / kda)
            "t1_gguf_qmv_m4_q8_0_f32",
            "t1_gguf_qmv_m7_q8_0_bf16",
            "t1_attn_qsa_select_f32",
            "t1_attn_qsa_attn_bf16",
            "t1_attn_mla_splitk_f16",
            "t1_attn_mla_reduce_bf16",
            "t1_attn_shortconv_f32",
            "t1_kda_f32",
            "t1_mhc_f32",
            // T2 kernels
            "matvec_f32",
            "qmatvec_q8_0_q8_0",
            "attention_decode_f32_kvcache",
            "gguf_matvec_q4_k",
            "probe_fp32",
            "matmul_f32",
            "rmsnorm_f32",
            "dequantize_q4_0",
        ];
        for name in rejected {
            assert!(!is_decode_kernel(name), "{name} must not be listed as a T1 decode kernel");
        }
    }

    #[test]
    fn decode_list_is_unique_filtered_and_fast_domain() {
        let names = decode_kernel_names(true);
        let mut seen = HashSet::new();
        for name in &names {
            assert!(seen.insert(name.as_str()), "duplicate decode kernel name {name}");
            assert!(is_decode_kernel(name), "{name} rejected by the decode filter");
            assert_ne!(domain_group(name), "other", "{name} has no T1 fast domain");
        }
        let count = |p: &str| names.iter().filter(|n| n.starts_with(p)).count();
        assert_eq!(count("t1_dense_mv_"), 12);
        assert_eq!(count("t1_gguf_qmv_m1_"), 156);
        assert_eq!(count("t1_gguf_qmv_act_"), 78);
        assert_eq!(count("t1_gguf_q4k_"), 27);
        assert_eq!(count("t1_gguf_q5k_"), 9);
        assert_eq!(count("t1_gguf_q6k_"), 9);
        assert_eq!(count("t1_gguf_q40_"), 36);
        assert_eq!(count("t1_gguf_q80_"), 21);
        assert_eq!(count("t1_gguf_nvfp4_"), 21);
        assert_eq!(count("t1_moe_gguf_qmv_"), 156);
        assert_eq!(count("t1_moe_gguf_bucket_qmv_"), 156);
        assert_eq!(count("t1_moe_gguf_q40_"), 12);
        assert_eq!(count("t1_moe_gguf_q4k_"), 9);
        assert_eq!(count("t1_attn_flash_decode_"), 98);
        assert_eq!(count("t1_tq4_flash_decode_"), 24);
        assert_eq!(count("t1_attn_radix_trunk_"), 14);
        assert_eq!(count("t1_attn_pv_"), 8);
        assert_eq!(count("t1_attn_mla_decode_mm_"), 4);
        assert_eq!(count("t1_attn_rel_sink_decode_"), 33);
        assert_eq!(count("t1_attn_norm_add_norm_"), 5);
        assert_eq!(count("t1_attn_add_rms_norm_"), 5);
        assert_eq!(count("t1_moe_combine_rms_norm_"), 5);
        assert_eq!(count("t1_gemma4_post_attn_norms_"), 5);
        assert_eq!(count("t1_gemma4_post_ffn_norms_"), 5);
        assert_eq!(count("t1_mla_kv_prep_"), 5);
        assert_eq!(count("t1_mla_dyadic_"), 21);
        assert_eq!(count("t1_mla_page_moments_"), 3);
        assert_eq!(count("t1_qkv_rms_norm_rope_"), 9);
        assert_eq!(count("t1_lfm2_shortconv_decode"), 1);
        assert_eq!(count("t1_lfm2_shortconv_prefill"), 1);
        assert_eq!(count("t1_moe_route_v3_topk_"), 3);
        assert_eq!(count("t1_moe_route_softmax_"), 5);
        assert_eq!(count("t1_moe_combine_sigmoid_"), 10);
        assert_eq!(count("t1_gdp_"), 12);
        assert_eq!(names.len(), 978);

        let no_bf16 = decode_kernel_names(false);
        assert_eq!(no_bf16.len(), 974);
        assert!(no_bf16.iter().any(|n| n == "t1_mla_dyadic_mm_f32_f16"));
        assert!(!no_bf16.iter().any(|n| n == "t1_mla_dyadic_mm_f32_bf16"));
        assert!(!no_bf16.iter().any(|n| n == "t1_attn_mla_decode_mm_bf16" || n == "t1_attn_mla_decode_mm_f32_bf16"));
        assert!(names.iter().any(|n| n == "t1_attn_mla_decode_mm_bf16"));
        assert!(names.iter().any(|n| n == "t1_attn_mla_decode_mm_f32_bf16"));
        assert!(no_bf16.iter().any(|n| n == "t1_attn_mla_decode_mm_f16"));
    }

    #[test]
    fn m5_fp4_list_is_unique_45_and_m5_domain() {
        let names = m5_fp4_kernel_names();
        assert_eq!(names.len(), 45);
        let mut seen = HashSet::new();
        for name in &names {
            assert!(seen.insert(name.as_str()), "duplicate M5 FP4 kernel name {name}");
            assert_eq!(domain_group(name), "t1_m5_tensor", "{name} must map to t1_m5_tensor");
        }
    }
}
