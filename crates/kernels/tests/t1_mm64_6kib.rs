#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Locks static SRAM budgets for tiled T1 kernels and zero register spills across
//! all 198 t1_gguf_mm64, t1_gguf_mm64_act, and t1_gguf_mm64x32 pipelines.

use kernels::{Context, MatmulParams};

const GGUF_FORMATS: [&str; 22] = [
    "q8_0", "q4_k", "q6_k", "q4_0", "q4_1", "q5_0", "q5_1", "q2_k", "q3_k", "q5_k", "iq4_nl", "iq4_xs",
    "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "mxfp4", "nvfp4", "q1_0", "q2_0", "ptq1_0",
];
const DTYPES: [&str; 3] = ["f32", "f16", "bf16"];

#[test]
fn t1_mm64_6kib_static_threadgroup_memory_and_zero_register_spill() {
    assert_eq!(MatmulParams::T1_MM64_BN, 64);
    assert_eq!(MatmulParams::T1_MM64_THREADS, 256);
    assert_eq!(MatmulParams::T1_GGUF_MM64_THREADS, 128);
    assert_eq!(MatmulParams::T1_GGUF_MM64_ACT_BN, 32);
    let ctx = Context::new().unwrap();
    for (name, exact_bytes) in [
        ("t1_gguf_mm64_q4_k_f16", 10240usize),
        ("t1_gguf_mm64_q4_0_f16", 10240),
        ("t1_gguf_mm64_q6_k_f16", 10240),
        ("t1_gguf_mm64_q8_0_f16", 10240),
        ("t1_gguf_mm64_q2_k_f16", 10240),
        ("t1_gguf_mm64_act_q4_k_f16", 10240),
        ("t1_gguf_mm64_act_q4_0_f16", 10240),
        ("t1_gguf_mm64_act_q6_k_f16", 10240),
        ("t1_gguf_mm64_act_q8_0_f16", 10240),
        ("t1_gguf_mm64_act_q2_k_f16", 10240),
        ("t1_dense_mm64_f16", 9728),
        ("t1_dense_mm64_f32", 19456),
        ("t1_moe_gguf_mm64_q6_k_f16", 18944),
        ("t1_moe_gguf_mm64_q8_0_f16", 18944),
        ("t1_moe_dense_mm64_f16", 10752),
        ("t1_moe_dense_mm64_f32", 10752),
        ("t1_gguf_mm32_q4_k_f16", 7680),
        ("t1_gguf_mm32_q6_k_f16", 7680),
        ("t1_gguf_mm32_q8_0_f16", 7680),
        ("t1_gguf_mm16_q8_0_f16", 6912),
        ("t1_gguf_mm16_sk_q8_0_f16", 6912),
        ("t1_dense_mm32_f16", 7168),
        ("t1_moe_gguf_mm32_q8_0_f16", 7936),
        ("t1_moe_dense_mm32_f16", 7936),
    ] {
        let pso = ctx.pipeline(name).unwrap();
        let got = pso.static_threadgroup_memory_length();
        assert_eq!(got, exact_bytes, "{name} SRAM bytes");
        let lib = ctx.compile_domain_for(name).unwrap();
        let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(name).unwrap()).unwrap();
        assert!(!flags.register_spill, "{name} must have kernelRegisterSpill=0");
    }
}

#[test]
fn t1_gguf_mm64_and_mm64_act_all_132_pipelines_zero_spill_and_10kib_sram() {
    assert_eq!(check_gguf_pipeline_layout("t1_gguf_mm64", 10240), 66);
    assert_eq!(check_gguf_pipeline_layout("t1_gguf_mm64_act", 10240), 66);
}

#[test]
fn t1_gguf_mm64x32_all_66_pipelines_zero_spill_and_13824_bytes_sram() {
    assert_eq!(check_gguf_pipeline_layout("t1_gguf_mm64x32", 13824), 66);
}

fn check_gguf_pipeline_layout(kind: &str, sram_bytes: usize) -> usize {
    let ctx = Context::new().unwrap();
    let lib = ctx.compile_domain_for(&format!("{kind}_q4_k_f16")).unwrap();
    let mut checked = 0usize;
    for fmt in GGUF_FORMATS {
        for dt in DTYPES {
            let name = format!("{kind}_{fmt}_{dt}");
            let func = lib.function(&name).unwrap();
            let pso = ctx.device.new_compute_pipeline(&func).unwrap();
            assert_eq!(pso.thread_execution_width(), 32, "{name} SIMD width");
            assert!(
                pso.max_total_threads_per_threadgroup() >= MatmulParams::T1_GGUF_MM64_THREADS,
                "{name} must accept a 128-thread launch"
            );
            assert_eq!(pso.static_threadgroup_memory_length(), sram_bytes, "{name} SRAM bytes");
            let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
            assert!(!flags.register_spill, "{name} must have kernelRegisterSpill=0");
            checked += 1;
        }
    }
    checked
}
