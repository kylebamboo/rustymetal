#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Locks Sprint A (`gguf-mm-6kib-tile`) `8x8`-unioned static threadgroup SRAM byte budgets:
//! `mm64` (`64x64 NSG=8`, `256T`: `16,384 B` GGUF & f32 dense = 2 TGs/core, `8,192 B` f16 dense,
//! `16,896 B` MoE GGUF, `8,704 B` MoE dense) + `mm32`/`mm16` (`6,144 B` / `6,400 B`), and
//! `kernelRegisterSpill == 0`.

use kernels::{Context, MatmulParams};

#[test]
fn t1_mm64_6kib_static_threadgroup_memory_and_zero_register_spill() {
    assert_eq!(MatmulParams::T1_MM64_BN, 64);
    assert_eq!(MatmulParams::T1_MM64_THREADS, 256);
    let ctx = Context::new().unwrap();
    for (name, exact_bytes, max_bytes) in [
        ("t1_gguf_mm64_q6_k_f16", 16384usize, 16384usize),
        ("t1_gguf_mm64_q8_0_f16", 16384, 16384),
        ("t1_gguf_mm64_q2_k_f16", 16384, 16384),
        ("t1_dense_mm64_f16", 8192, 8192),
        ("t1_dense_mm64_f32", 16384, 16384),
        ("t1_moe_gguf_mm64_q6_k_f16", 16896, 16896),
        ("t1_moe_gguf_mm64_q8_0_f16", 16896, 16896),
        ("t1_moe_dense_mm64_f16", 8704, 8704),
        ("t1_moe_dense_mm64_f32", 8704, 16896),
        ("t1_gguf_mm32_q6_k_f16", 6144, 6144),
        ("t1_gguf_mm32_q8_0_f16", 6144, 6144),
        ("t1_gguf_mm16_q8_0_f16", 6144, 6144),
        ("t1_dense_mm32_f16", 6144, 6144),
        ("t1_moe_gguf_mm32_q8_0_f16", 6400, 6400),
        ("t1_moe_dense_mm32_f16", 6400, 6400),
    ] {
        let pso = ctx.pipeline(name).unwrap();
        let got = pso.static_threadgroup_memory_length();
        assert!(got <= max_bytes, "{name} SRAM {got} > cap {max_bytes}");
        assert_eq!(got, exact_bytes, "{name} SRAM bytes");
        let lib = ctx.compile_domain_for(name).unwrap();
        let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(name).unwrap()).unwrap();
        assert!(!flags.register_spill, "{name} must have kernelRegisterSpill=0");
    }
}
