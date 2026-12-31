use super::{Check, Result};
use crate::cuda_runtime::Route;
use crate::{Context, Layout1, Layout3, MTLSize, THREADGROUP};
use metal::Error;

pub struct CudaEnvironment {
    pub sm: String,
    pub gpu: String,
    pub driver: i32,
    pub artifact: String,
    pub compiler: String,
    pub flags: String,
    pub flags_digest: String,
    pub image_digest: String,
    pub source_digest: String,
    pub exact_sm_cubin: bool,
}

pub fn cuda_context(image: &str) -> Result<Context> {
    let route = match image {
        "embedded" => Route::Embedded,
        "ptx-jit" => Route::PtxJit,
        "nvrtc" => Route::Nvrtc,
        _ => {
            return Err(Error::InvalidArgument(format!(
                "invalid --cuda-image {image:?}"
            )));
        }
    };
    Context::new_cuda(route, 0, "")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaSymbolProvenance {
    pub compiler: String,
    pub flags: String,
    pub image_digest: String,
    pub source_digest: String,
    pub native_sms: &'static [&'static str],
}

pub fn cuda_symbol_provenance(ctx: &Context, symbol: &str) -> Result<CudaSymbolProvenance> {
    let p = ctx.cuda.provenance(&ctx.device, symbol)?;
    Ok(CudaSymbolProvenance {
        compiler: p.compiler.clone(),
        flags: p.flags.clone(),
        image_digest: p.image_digest.clone(),
        source_digest: p.source_digest.clone(),
        native_sms: p.native_sms,
    })
}

pub fn cuda_provenance(ctx: &Context, image: &str) -> Result<CudaEnvironment> {
    let props = ctx.device.props();
    let (major, minor) = ctx.device.compute_capability();
    let probe = ctx.cuda.provenance(&ctx.device, "probe_add")?;
    let bitcopy = ctx.cuda.provenance(&ctx.device, "copy_strided_b32")?;
    let native_sm = format!("sm_{major}{minor}");
    Ok(CudaEnvironment {
        sm: format!("{major}{minor}"),
        gpu: props.name.clone(),
        driver: props.driver_version,
        artifact: image.into(),
        compiler: probe.compiler.clone(),
        flags: probe.flags.clone(),
        flags_digest: crate::cuda_runtime::digest(probe.flags.as_bytes()),
        image_digest: format!(
            "probe={} elementwise={}",
            probe.image_digest, bitcopy.image_digest
        ),
        source_digest: format!(
            "probe={} elementwise={}",
            probe.source_digest, bitcopy.source_digest
        ),
        exact_sm_cubin: [probe, bitcopy]
            .iter()
            .all(|domain| domain.native_sms.contains(&native_sm.as_str())),
    })
}

fn raw_bits(ctx: &Context) -> Result<Vec<Check>> {
    let original = [
        0x7fff_ffffu32,
        0x8000_0000,
        0xff80_0001,
        0x7fc1_2345,
        1,
        0x8000_0001,
        0x7f80_0000,
        0,
    ];
    let src = ctx.buffer(&original)?;
    let out = ctx.empty::<u32>(original.len())?;
    let condition = [0u32, 2, 0, 1, 0, 0xffff_ffff, 0, 1];
    let mask = ctx.buffer(&condition)?;
    let layout = Layout1 {
        a_off: 7,
        ndim: 1,
        n: 8,
        a_strides: [-1, 0, 0, 0, 0, 0, 0, 0],
        shape: [8, 1, 1, 1, 1, 1, 1, 1],
    };
    let select = Layout3 {
        ndim: layout.ndim,
        n: layout.n,
        shape: layout.shape,
        a_strides: [1, 0, 0, 0, 0, 0, 0, 0],
        b_strides: layout.a_strides,
        b_off: layout.a_off,
        c_strides: [1, 0, 0, 0, 0, 0, 0, 0],
        ..Layout3::default()
    };
    let reversed = std::array::from_fn(|i| original[original.len() - 1 - i]);
    let chosen = std::array::from_fn(|i| {
        if condition[i] == 0 {
            original[i]
        } else {
            reversed[i]
        }
    });
    let do_check = |name,
                    symbol,
                    buffers: &[&metal::Buffer],
                    bytes: Vec<u8>,
                    want: [u32; 8]|
     -> Result<Check> {
        let pipeline = ctx.pipeline(symbol)?;
        ctx.run(|enc| {
            enc.set_pipeline(&pipeline);
            for (slot, buffer) in buffers.iter().enumerate() {
                enc.set_buffer(slot, buffer, 0);
            }
            enc.set_bytes(buffers.len(), &bytes);
            enc.dispatch_threads(MTLSize::x(original.len()), MTLSize::x(THREADGROUP));
            Ok(())
        })?;
        let values: Vec<u32> = out.to_vec(0, original.len())?;
        let mut result = Check {
            name,
            checked: original.len() as u64,
            mismatches: 0,
            example: None,
        };
        for (&got, want) in values.iter().zip(want) {
            if got != want {
                result.mismatches += 1;
                result
                    .example
                    .get_or_insert_with(|| format!("gpu={got:#010x} ref={want:#010x}"));
            }
        }
        Ok(result)
    };
    Ok(vec![
        do_check(
            "CUDA raw strided copy bits".into(),
            "copy_strided_b32",
            &[&src, &out],
            layout.to_bytes(),
            reversed,
        )?,
        do_check(
            "CUDA raw select bits".into(),
            "where_strided_b32",
            &[&mask, &src, &src, &out],
            select.to_bytes(),
            chosen,
        )?,
    ])
}

pub fn cuda_fast(ctx: &Context) -> Result<Vec<Check>> {
    let mut checks = super::underflow_boundary(ctx)?;
    checks.extend(super::arithmetic(ctx)?);
    checks.push(super::contraction(ctx)?);
    checks.push(super::compare_daz(ctx)?);
    checks.extend(super::conversions(ctx)?);
    checks.extend(super::owned_half_exhaustive(ctx)?);
    checks.extend(raw_bits(ctx)?);
    Ok(checks)
}
