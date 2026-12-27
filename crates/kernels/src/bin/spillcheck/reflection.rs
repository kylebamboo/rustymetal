use super::is_paged_sealed_kernel;
use kernels::metal::{Error, Library, SpillFlags};
use kernels::Context;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::process::ExitCode;

fn is_contiguous_dyadic_kernel(name: &str) -> bool {
    name.starts_with("t1_tq4_dyadic_")
}

pub(super) fn reflect(ctx: &Context, names: &[String]) -> kernels::metal::Result<ExitCode> {
    // One fresh library per T1 fast domain (no binary archive, no cache).
    let mut libs: HashMap<&'static str, Library> = HashMap::new();
    for name in names {
        let key = domain_group(name);
        if !libs.contains_key(key) {
            libs.insert(key, ctx.compile_domain_for(name)?);
        }
    }

    let mut out = String::new();
    let mut spilling = 0usize;
    for name in names {
        let Some(lib) = libs.get(domain_group(name)) else {
            return Err(Error::Internal(format!("no library compiled for kernel `{name}`")));
        };
        let func = lib.function(name)?;
        let flags: SpillFlags = ctx.device.compute_pipeline_spill_flags(&func)?;
        let rs = u8::from(flags.register_spill);
        let tis = u8::from(flags.thread_invariant_register_spill);
        let sram = if name.starts_with("t1_mla_dyadic_") || name.starts_with("t1_mla_page_moments_") || is_contiguous_dyadic_kernel(name) {
            let bytes = ctx.device.new_compute_pipeline(&func)?.static_threadgroup_memory_length();
            spilling += usize::from(bytes > 16 * 1024);
            format!(" staticThreadgroupMemoryLength={bytes}")
        } else {
            String::new()
        };
        spilling += usize::from(rs != 0 || tis != 0);
        if is_paged_sealed_kernel(name) {
            let sram = ctx.pipeline(name)?.static_threadgroup_memory_length();
            spilling += usize::from(sram > 16 * 1024);
        }
        let _ = writeln!(out, "{name} kernelRegisterSpill={rs} kernelThreadInvariantRegisterSpill={tis}{sram}");
    }
    print!("{out}");
    Ok(if spilling == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

/// The T1 fast domain that owns `name` (matches `domains::Domain::for_kernel`).
pub(super) fn domain_group(name: &str) -> &'static str {
    if name.starts_with("t1_m5_") {
        "t1_m5_tensor"
    } else if name.starts_with("t1_dense_") {
        "t1_dense"
    } else if name.starts_with("t1_gguf_") {
        "t1_gguf"
    } else if name.starts_with("t1_tq4_sealed_") || is_paged_sealed_kernel(name) || is_contiguous_dyadic_kernel(name) {
        "t1_sealed_tq4"
    } else if name.starts_with("t1_tq4_") {
        "t1_tq4"
    } else if name.starts_with("t1_attn_")
        || name.starts_with("t1_moe_combine_rms_norm_")
        || name.starts_with("t1_gemma4_")
        || name.starts_with("t1_lfm2_")
        || name.starts_with("t1_mla_")
        || name.starts_with("t1_qkv_")
    {
        "t1_attn"
    } else if name.starts_with("t1_moe_") {
        "t1_moe"
    } else if name.starts_with("t1_mhc_") {
        "t1_glm5"
    } else if name.starts_with("t1_gdp_") {
        "t1_gdp"
    } else {
        "other"
    }
}
