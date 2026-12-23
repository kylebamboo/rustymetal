#![allow(clippy::unwrap_used, clippy::expect_used)]

use kernels::Context;

#[test]
fn t1_attn_mla_splitk_and_reduce_zero_register_spill() {
    let ctx = Context::new().unwrap();
    let lib = ctx.compile_domain_for("t1_attn_mla_splitk_f32").unwrap();
    for name in [
        "t1_attn_mla_splitk_f32",
        "t1_attn_mla_splitk_f16",
        "t1_attn_mla_splitk_bf16",
        "t1_attn_mla_splitk_f32_f16",
        "t1_attn_mla_splitk_f32_bf16",
        "t1_attn_mla_reduce_f32",
        "t1_attn_mla_reduce_f16",
        "t1_attn_mla_reduce_bf16",
    ] {
        let flags = ctx
            .device
            .compute_pipeline_spill_flags(&lib.function(name).unwrap())
            .unwrap();
        eprintln!(
            "{name} kernelRegisterSpill={} kernelThreadInvariantRegisterSpill={}",
            u8::from(flags.register_spill),
            u8::from(flags.thread_invariant_register_spill),
        );
        assert!(
            !flags.register_spill,
            "{name} must have kernelRegisterSpill=0 (got register_spill=1)"
        );
    }
}
