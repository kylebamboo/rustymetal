#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Locks flat bank-conflict-free (`STRIDE = BK + 8u`) unioned static threadgroup SRAM byte
//! budgets across `mm64` (`64x64 NSG=8`, `256T`; `t1_gguf_mm64` stays at `BK=64` with `18,432 B`
//! SRAM and coalesced `Cs` epilogue), `mm32` (`8,192 B` SRAM), and `mm16` (`6,912 B` SRAM),
//! plus `kernelRegisterSpill == 0`.

use kernels::{Context, MatmulParams};

#[test]
fn t1_mm64_6kib_static_threadgroup_memory_and_zero_register_spill() {
    assert_eq!(MatmulParams::T1_MM64_BN, 64);
    assert_eq!(MatmulParams::T1_MM64_THREADS, 256);
    let ctx = Context::new().unwrap();
    for (name, exact_bytes) in [
        ("t1_gguf_mm64_q4_k_f16", 18432usize),
        ("t1_gguf_mm64_q4_0_f16", 18432),
        ("t1_gguf_mm64_q6_k_f16", 18432),
        ("t1_gguf_mm64_q8_0_f16", 18432),
        ("t1_gguf_mm64_q2_k_f16", 18432),
        ("t1_dense_mm64_f16", 9728),
        ("t1_dense_mm64_f32", 19456),
        ("t1_moe_gguf_mm64_q6_k_f16", 18944),
        ("t1_moe_gguf_mm64_q8_0_f16", 18944),
        ("t1_moe_dense_mm64_f16", 10752),
        ("t1_moe_dense_mm64_f32", 10752),
        ("t1_gguf_mm32_q4_k_f16", 8192),
        ("t1_gguf_mm32_q6_k_f16", 8192),
        ("t1_gguf_mm32_q8_0_f16", 8192),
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
