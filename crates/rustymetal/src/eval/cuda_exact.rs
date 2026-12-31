use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{Error, Result};
use std::sync::Arc;

// The existing Fast GGUF nodes have a defined Exact fallback. Choose it before
// sizing scratch or building expert buckets so the same Prim drives all stages.
pub(super) fn exact_prim(prim: Prim) -> Result<Prim> {
    let format = match prim {
        Prim::GgufDequantize(fmt)
        | Prim::GgufMatmul(fmt)
        | Prim::GgufMatmulT(fmt)
        | Prim::GatherGgufMatmul(fmt)
        | Prim::GatherGgufMatmulT(fmt)
        | Prim::GatherGgufSwiGlu(fmt)
        | Prim::GatherGgufGeglu(fmt)
        | Prim::FastGgufMatmul(fmt)
        | Prim::FastGgufMatmulT(fmt)
        | Prim::FastGgufAct { fmt, .. }
        | Prim::FastGgufMatmulAdd(fmt)
        | Prim::FastGatherGgufMatmul(fmt)
        | Prim::FastGatherGgufMatmulT(fmt)
        | Prim::FastGatherGgufAct { fmt, .. }
        | Prim::FastGatherGgufClampedRelu2 { fmt, .. }
        | Prim::FastGatherGgufSwiGluOai { fmt, .. }
        | Prim::FastGatherGgufMatmulBias(fmt) => Some(fmt),
        _ => None,
    };
    if let Some(fmt) = format {
        super::quant::require_cuda_exact_format(fmt)?;
    }
    Ok(match prim {
        Prim::FastGgufMatmul(fmt) => Prim::GgufMatmul(fmt),
        Prim::FastGgufMatmulT(fmt) => Prim::GgufMatmulT(fmt),
        Prim::FastGatherGgufMatmul(fmt) => Prim::GatherGgufMatmul(fmt),
        Prim::FastGatherGgufMatmulT(fmt) => Prim::GatherGgufMatmulT(fmt),
        Prim::FastGatherGgufAct {
            fmt,
            is_geglu: true,
        } => Prim::GatherGgufGeglu(fmt),
        Prim::FastGatherGgufAct {
            fmt,
            is_geglu: false,
        } => Prim::GatherGgufSwiGlu(fmt),
        other => other,
    })
}

pub(crate) fn layout_error(symbol: &str) -> Error {
    Error::Unsupported(format!("CUDA Exact kernel layout is unsupported: {symbol}"))
}

// Bound both signs of each contribution independently. This also bounds every
// intermediate offset in the device's signed index calculation.
fn view_fits(shape: &[usize], strides: &[isize], offset: usize, capacity: usize) -> bool {
    if shape.contains(&0) {
        return offset <= capacity;
    }
    let Ok(offset) = i64::try_from(offset) else {
        return false;
    };
    let mut low = offset;
    let mut high = offset;
    for (&dim, &stride) in shape.iter().zip(strides) {
        let Some(delta) = i64::try_from(dim - 1)
            .ok()
            .and_then(|d| d.checked_mul(stride as i64))
        else {
            return false;
        };
        let (Some(lo), Some(hi)) = (
            low.checked_add(delta.min(0)),
            high.checked_add(delta.max(0)),
        ) else {
            return false;
        };
        low = lo;
        high = hi;
    }
    low >= 0 && usize::try_from(high).is_ok_and(|i| i < capacity)
}

pub(super) fn check_views(
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<()> {
    let valid = inputs.iter().zip(ins).all(|(input, storage)| {
        view_fits(
            input.shape(),
            input.strides(),
            input.offset(),
            storage.buffer().len() / input.dtype().size(),
        )
    });
    // copy_into writes independent indices in a newly allocated result on CUDA.
    let copy = matches!(
        prim,
        Prim::Concat { .. } | Prim::WriteSlice { .. } | Prim::Copy
    );
    if valid
        && (!copy
            || ins
                .iter()
                .all(|storage| !std::ptr::eq(out, storage.as_ref())))
    {
        return Ok(());
    }
    let symbol = match prim {
        Prim::Binary(op) => super::params::binary_kernel(op, node.dtype()),
        Prim::Copy | Prim::Unary(_) | Prim::Cast => {
            super::params::unary_kernel(prim, inputs[0].dtype(), node.dtype())?
        }
        Prim::WriteSlice { .. } | Prim::Concat { .. } => {
            format!("copy_into_b{}", node.dtype().size() * 8)
        }
        _ => format!("{prim:?}"),
    };
    Err(layout_error(&symbol))
}

#[cfg(test)]
mod tests {
    use super::{layout_error, view_fits};
    use crate::Error;

    #[test]
    fn signed_views_and_dispatch_refusals() {
        assert!(view_fits(&[2, 3], &[0, -2], 4, 5));
        assert!(!view_fits(&[2, 3], &[0, -2], 3, 5));
        assert!(!view_fits(&[2, 3], &[4, 2], 0, 8));
        assert!(!view_fits(&[3], &[isize::MAX], 0, usize::MAX));
        assert!(view_fits(&[0], &[isize::MAX], 5, 5));
        assert!(
            matches!(layout_error("cuda_flash_f32"), Error::Unsupported(message)
            if message == "CUDA Exact kernel layout is unsupported: cuda_flash_f32")
        );
    }
}
