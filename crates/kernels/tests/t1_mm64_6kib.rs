#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Locks Sprint A (`gguf-mm-6kib-tile`) static threadgroup SRAM byte budgets (`6.0 KiB` dense GGUF
//! & f16 dense, `6.5 KiB` MoE GGUF & dense, `12.0 KiB` f32 dense) and `kernelRegisterSpill == 0`.

use kernels::{Context, MatmulParams};

#[test]
fn t1_mm64_6kib_static_threadgroup_memory_and_zero_register_spill() {
    assert_eq!(MatmulParams::T1_MM64_BN, 32);
    assert_eq!(MatmulParams::T1_MM64_THREADS, 128);
    let ctx = Context::new().unwrap();
    for (name, exact_bytes) in [
        ("t1_gguf_mm64_q6_k_f16", 6144usize),
        ("t1_gguf_mm64_q8_0_f16", 6144),
        ("t1_gguf_mm64_q2_k_f16", 6144),
        ("t1_dense_mm64_f16", 6144),
        ("t1_dense_mm64_f32", 12288),
        ("t1_moe_gguf_mm64_q6_k_f16", 6656),
        ("t1_moe_gguf_mm64_q8_0_f16", 6656),
        ("t1_moe_dense_mm64_f16", 6656),
    ] {
        let pso = ctx.pipeline(name).unwrap();
        assert_eq!(pso.static_threadgroup_memory_length(), exact_bytes, "{name} SRAM bytes");
        let lib = ctx.compile_domain_for(name).unwrap();
        let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(name).unwrap()).unwrap();
        assert!(!flags.register_spill, "{name} must have kernelRegisterSpill=0");
    }
}
