//! Plan companion scales and stream two passes over each NVFP4 tensor.

use super::{QuantSource, TensorReport, to_f32};
use crate::gguf::{GgmlType, TensorInfo, Value};
use crate::gguf_write::{GgufWriter, TensorSpec, check_interrupt, slab_rows_for_budget};
use crate::{Error, Result};
use reference::gguf_quant::{encode_nvfp4_scaled, nvfp4_slice_scale};
use std::collections::BTreeSet;
use std::io::Write;

pub(super) struct Companion {
    pub spec: TensorSpec,
    rows_per_scale: usize,
    slab_rows: usize,
    total_rows: usize,
}

fn loader_refuses(name: &str, arch: &str) -> bool {
    let Some((layer, suffix)) = name.strip_prefix("blk.").and_then(|s| s.split_once('.')) else {
        return false;
    };
    if layer.parse::<usize>().is_err() {
        return false;
    }
    let split_expert = suffix
        .strip_suffix(".weight")
        .and_then(|s| s.split_once('.'))
        .is_some_and(|(part, expert)| {
            matches!(part, "ffn_gate" | "ffn_up" | "ffn_down") && expert.parse::<usize>().is_ok()
        });
    split_expert
        || (arch == "minicpm5_moe" && matches!(suffix, "attn_q.weight" | "attn_gate.weight"))
        || (suffix == "ffn_gate_up_exps.weight"
            && matches!(
                arch,
                "gemma4" | "deepseek2" | "kimi_k2" | "glm4_moe_lite" | "glm_moe_dsa"
            ))
        || (arch == "gemma4" && suffix == "ffn_down_exps.weight")
}

pub(super) fn validate_nvfp4_plan(
    src: &(impl QuantSource + ?Sized),
    order: &[usize],
    types: &[GgmlType],
) -> Result<Vec<Option<Companion>>> {
    let tensors = src.tensors();
    let names: BTreeSet<_> = tensors.iter().map(|t| t.name.as_str()).collect();
    let arch = src
        .get("general.architecture")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let mut plan = Vec::with_capacity(order.len());
    for &i in order {
        let t = &tensors[i];
        let companion = if types[i] == GgmlType::NVFP4 && t.ty != GgmlType::NVFP4 {
            Some(Companion::new(t, arch, &names, src.min_slab_rows(i))?)
        } else {
            None
        };
        plan.push(companion);
    }
    Ok(plan)
}

pub(super) fn validate_inner_dim(name: &str, k: usize) -> Result<()> {
    if k == 0 || !k.is_multiple_of(64) {
        return Err(Error::InvalidArgument(format!(
            "quantize NVFP4: tensor {name:?} inner dimension K={k} is not a positive multiple of 64"
        )));
    }
    Ok(())
}

impl Companion {
    fn new(t: &TensorInfo, arch: &str, names: &BTreeSet<&str>, min_rows: usize) -> Result<Self> {
        let (name, dims) = (&t.name, &t.dims);
        let base = name.strip_suffix(".weight").ok_or_else(|| Error::Unsupported(format!(
            "quantize NVFP4: tensor {name:?} must end with \".weight\" to emit companion \".scale\""
        )))?;
        if !matches!(dims.len(), 2 | 3) || dims.contains(&0) {
            return Err(Error::Unsupported(format!(
                "quantize NVFP4: tensor {name:?} has unsupported shape {dims:?} (expected 2-D or 3-D with non-zero dims)"
            )));
        }
        let k = dims[0];
        validate_inner_dim(name, k)?;
        let scale_name = format!("{base}.scale");
        if names.contains(scale_name.as_str()) {
            return Err(Error::Unsupported(format!(
                "quantize NVFP4: tensor {name:?} collides with existing {scale_name:?} (override with --tensor-type {name}=q8_0)"
            )));
        }
        if loader_refuses(name, arch) {
            return Err(Error::Unsupported(format!(
                "quantize NVFP4: tensor {name:?} on arch {arch:?} is refused by loader (refuse_tensor_scale; override with --tensor-type {name}=q8_0)"
            )));
        }
        let rows_per_scale = dims[1];
        let n_scales = dims.get(2).copied().unwrap_or(1);
        let total_rows = rows_per_scale
            .checked_mul(n_scales)
            .filter(|&rows| rows.checked_mul(k).is_some())
            .ok_or_else(|| {
                Error::Format(format!("quantize: invalid row size for tensor {name:?}"))
            })?;
        let in_row = t.row_bytes().max(1) as u128;
        let f32_row = (k as u128) * 4;
        let out_row = ((k / 64) as u128) * 36;
        let row_budget = in_row.saturating_add(f32_row).saturating_add(out_row);
        let slab_rows = slab_rows_for_budget(name, row_budget, min_rows, total_rows)?;
        Ok(Self {
            spec: TensorSpec {
                name: scale_name,
                ty: GgmlType::F32,
                dims: vec![n_scales],
            },
            rows_per_scale,
            slab_rows,
            total_rows,
        })
    }

    fn visit(
        &self,
        src: &(impl QuantSource + ?Sized),
        i: usize,
        mut consume: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        let t = &src.tensors()[i];
        let row_bytes = t.row_bytes();
        let bad_slab = || {
            Error::Format(format!(
                "quantize: invalid slab size for tensor {:?}",
                t.name
            ))
        };
        let mut first_row = 0;
        src.visit_tensor_slabs(i, self.slab_rows, &mut |raw| {
            check_interrupt()?;
            let rows = raw.len() / row_bytes;
            if !raw.len().is_multiple_of(row_bytes) || rows > self.total_rows - first_row {
                return Err(bad_slab());
            }
            // Whole-tensor visitors, including Standard HF's 2-D conversion, still use
            // bounded widening/encoding buffers here.
            for chunk in raw.chunks(self.slab_rows * row_bytes) {
                check_interrupt()?;
                consume(first_row, &to_f32(t.ty, chunk)?)?;
                first_row += chunk.len() / row_bytes;
            }
            Ok(())
        })?;
        check_interrupt()?;
        if first_row != self.total_rows {
            return Err(bad_slab());
        }
        Ok(())
    }

    pub(super) fn write(
        &self,
        src: &(impl QuantSource + ?Sized),
        i: usize,
        threads: usize,
        w: &mut GgufWriter<impl Write>,
        report: &mut Vec<TensorReport>,
    ) -> Result<()> {
        let t = &src.tensors()[i];
        let k = t.dims[0];
        let mut scales = vec![0.0f32; self.spec.dims[0]];
        self.visit(src, i, |first_row, values| {
            for (offset, row) in values.chunks_exact(k).enumerate() {
                let row_index = first_row + offset;
                let amax = &mut scales[row_index / self.rows_per_scale];
                for (j, &v) in row.iter().enumerate() {
                    if !v.is_finite() {
                        let idx = row_index * k + j;
                        return Err(Error::Format(format!(
                            "quantize NVFP4: tensor {:?} has non-finite value {v} at element {idx}",
                            t.name
                        )));
                    }
                    *amax = amax.max(v.abs());
                }
            }
            Ok(())
        })?;
        for scale in &mut scales {
            *scale = nvfp4_slice_scale(*scale);
        }

        let nbytes = w.begin_tensor()?;
        let bytes: Vec<_> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        w.write_tensor_chunk(&bytes)?;
        w.end_tensor()?;
        report.push(TensorReport {
            name: self.spec.name.clone(),
            dims: self.spec.dims.clone(),
            from: GgmlType::F32,
            to: GgmlType::F32,
            nbytes,
            imatrix: false,
        });

        let nbytes = w.begin_tensor()?;
        self.visit(src, i, |first_row, values| {
            let row_bytes = k / 64 * 36;
            let rows = values.len() / k;
            let per_worker = rows.div_ceil(threads.max(1)).max(1);
            let mut encoded = vec![0; rows * row_bytes];
            std::thread::scope(|scope| {
                let workers: Vec<_> = values
                    .chunks(per_worker * k)
                    .zip(encoded.chunks_mut(per_worker * row_bytes))
                    .enumerate()
                    .map(|(worker, (input, output))| {
                        let scales = &scales;
                        scope.spawn(move || {
                            for (r, (row, bytes)) in input
                                .chunks(k)
                                .zip(output.chunks_mut(row_bytes))
                                .enumerate()
                            {
                                let index = first_row + worker * per_worker + r;
                                encode_nvfp4_scaled(
                                    row,
                                    scales[index / self.rows_per_scale],
                                    bytes,
                                )
                                .map_err(Error::InvalidArgument)?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                workers.into_iter().try_for_each(|worker| {
                    worker
                        .join()
                        .unwrap_or_else(|_| Err(Error::Internal("encoder thread panicked".into())))
                })
            })?;
            check_interrupt()?;
            w.write_tensor_chunk(&encoded)
        })?;
        w.end_tensor()?;
        report.push(TensorReport {
            name: t.name.clone(),
            dims: t.dims.clone(),
            from: t.ty,
            to: GgmlType::NVFP4,
            nbytes,
            imatrix: false,
        });
        Ok(())
    }
}
