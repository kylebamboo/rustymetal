//! Single-layer Pass-1 T0 diagonal saliency, Pass-2 strip-triangular T2 `matmul_f32` Gram/RHS
//! accumulation, T0 `PackedTileCholesky` Delta-Ridge solve (`E3.10–E3.12`), and single-RNE
//! write-back for `prune width-ridge`.

use super::width_ridge::{
    MICROBATCH_TOKENS, WidthRidgeOptions, map_cholesky_damping_err, map_cholesky_factorize_err,
    non_finite_err, select_saliency_columns_t0,
};
use super::width_ridge_arch::{
    ActKind, build_pruned_mlp, check_f32_slice_finite, dense_linear_array, eval_dense_z_and_weighted,
    slice_linear_rows, verify_mlp_weights_finite,
};
use super::width_ridge_inspect::DenseLayerFileInfo;
use super::width_ridge_io::PrunedLayerPayload;
use crate::gguf_write::check_interrupt;
use crate::nn::{Linear, Mlp};
use crate::prune_ridge::{NB, PackedTileCholesky};
use crate::{Array, Device, Dtype, Error, Result};

#[allow(clippy::too_many_arguments)]
fn encode_writeback_down(
    w_old_down_f32: &[f32],
    delta_w_s: &[f64],
    keep_s: &[usize],
    d_model: usize,
    old_d_ff: usize,
    file_dt: Dtype,
    model_dt: Dtype,
    dev: Device,
    layer: usize,
    tensor_name: &str,
    mean_z_for_bias: Option<&[f64]>,
) -> Result<(Vec<u8>, Array, Option<Vec<f64>>)> {
    let keep_dim = keep_s.len();
    let total = d_model * keep_dim;
    let mut down_bytes = Vec::with_capacity(total * file_dt.size());
    let mut bits16 = if file_dt.size() == 2 { Vec::with_capacity(total) } else { Vec::new() };
    let mut vals32 = if file_dt == Dtype::F32 { Vec::with_capacity(total) } else { Vec::new() };
    let mut delta_dot_mean_z = mean_z_for_bias.map(|_| vec![0.0_f64; d_model]);

    for m in 0..d_model {
        let old_row = &w_old_down_f32[m * old_d_ff..(m + 1) * old_d_ff];
        let delta_row = &delta_w_s[m * keep_dim..(m + 1) * keep_dim];
        let mut dot_m = 0.0_f64;
        for (s_idx, &orig_col) in keep_s.iter().enumerate() {
            let delta = delta_row[s_idx];
            if !delta.is_finite() {
                return Err(non_finite_err(delta, "delta_ridge_solve", layer, tensor_name));
            }
            let w_new_f64 = f64::from(old_row[orig_col]) + delta;
            if !w_new_f64.is_finite() {
                return Err(non_finite_err(w_new_f64, "weight_writeback", layer, tensor_name));
            }
            let w_f32 = w_new_f64 as f32;
            if !w_f32.is_finite() {
                return Err(non_finite_err(
                    f64::from(w_f32),
                    "weight_writeback",
                    layer,
                    tensor_name,
                ));
            }
            let stored = file_dt.store(w_f32);
            let reloaded = file_dt.load(stored);
            if !reloaded.is_finite() {
                return Err(non_finite_err(
                    f64::from(reloaded),
                    "weight_writeback",
                    layer,
                    tensor_name,
                ));
            }
            if let Some(mz) = mean_z_for_bias {
                dot_m += (f64::from(reloaded) - f64::from(old_row[orig_col])) * mz[s_idx];
            }
            match file_dt {
                Dtype::BF16 | Dtype::F16 => {
                    let u = stored as u16;
                    down_bytes.extend_from_slice(&u.to_le_bytes());
                    bits16.push(u);
                }
                Dtype::F32 => {
                    down_bytes.extend_from_slice(&stored.to_le_bytes());
                    vals32.push(f32::from_bits(stored));
                }
                Dtype::U32 => {
                    return Err(Error::Internal("unexpected U32 down_proj dtype".into()));
                }
            }
        }
        if let Some(ref mut dots) = delta_dot_mean_z {
            dots[m] = dot_m;
        }
    }

    let file_arr = match file_dt {
        Dtype::BF16 | Dtype::F16 => {
            Array::from_bits16(&bits16, &[d_model, keep_dim], file_dt, dev)?
        }
        Dtype::F32 => Array::from_slice(&vals32, &[d_model, keep_dim], dev)?,
        Dtype::U32 => return Err(Error::Internal("unexpected U32 down_proj dtype".into())),
    };
    let model_arr = file_arr.try_astype(model_dt)?;
    crate::eval(&[&model_arr])?;
    Ok((down_bytes, model_arr, delta_dot_mean_z))
}

#[allow(clippy::too_many_arguments)]
fn encode_writeback_bias(
    b_old_f32: &[f32],
    delta_b: &[f64],
    d_model: usize,
    file_dt: Dtype,
    model_dt: Dtype,
    dev: Device,
    layer: usize,
    tensor_name: &str,
) -> Result<(Vec<u8>, Array)> {
    let mut bias_bytes = Vec::with_capacity(d_model * file_dt.size());
    let mut bits16 = if file_dt.size() == 2 { Vec::with_capacity(d_model) } else { Vec::new() };
    let mut vals32 = if file_dt == Dtype::F32 { Vec::with_capacity(d_model) } else { Vec::new() };

    for m in 0..d_model {
        let delta = delta_b[m];
        if !delta.is_finite() {
            return Err(non_finite_err(delta, "delta_bias_solve", layer, tensor_name));
        }
        let b_new_f64 = f64::from(b_old_f32[m]) + delta;
        if !b_new_f64.is_finite() {
            return Err(non_finite_err(b_new_f64, "bias_writeback", layer, tensor_name));
        }
        let b_f32 = b_new_f64 as f32;
        if !b_f32.is_finite() {
            return Err(non_finite_err(f64::from(b_f32), "bias_writeback", layer, tensor_name));
        }
        let stored = file_dt.store(b_f32);
        let reloaded = file_dt.load(stored);
        if !reloaded.is_finite() {
            return Err(non_finite_err(f64::from(reloaded), "bias_writeback", layer, tensor_name));
        }
        match file_dt {
            Dtype::BF16 | Dtype::F16 => {
                let u = stored as u16;
                bias_bytes.extend_from_slice(&u.to_le_bytes());
                bits16.push(u);
            }
            Dtype::F32 => {
                bias_bytes.extend_from_slice(&stored.to_le_bytes());
                vals32.push(f32::from_bits(stored));
            }
            Dtype::U32 => {
                return Err(Error::Internal("unexpected U32 down_proj bias dtype".into()));
            }
        }
    }

    let file_arr = match file_dt {
        Dtype::BF16 | Dtype::F16 => Array::from_bits16(&bits16, &[d_model], file_dt, dev)?,
        Dtype::F32 => Array::from_slice(&vals32, &[d_model], dev)?,
        Dtype::U32 => return Err(Error::Internal("unexpected U32 down_proj bias dtype".into())),
    };
    let model_arr = file_arr.try_astype(model_dt)?;
    crate::eval(&[&model_arr])?;
    Ok((bias_bytes, model_arr))
}

pub(super) type SolvedDenseLayer = (PrunedLayerPayload, Option<Mlp>, Option<(Linear, Linear)>);

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_and_prune_one_dense_layer<F>(
    act_kind: ActKind,
    mlp: Option<&Mlp>,
    nh_up_down: Option<(&Linear, &Linear)>,
    file_info: &DenseLayerFileInfo,
    layer_idx: usize,
    d_model: usize,
    old_d_ff: usize,
    keep_dim: usize,
    n_eff: usize,
    strip_rows: usize,
    dev: Device,
    opts: &WidthRidgeOptions,
    post_norm_gain: Option<&[f64]>,
    scratch_f32: &mut Vec<f32>,
    scratch_aux: &mut Vec<f32>,
    scratch_u16: &mut Vec<u16>,
    mut h_mlp_for_batch: F,
) -> Result<SolvedDenseLayer>
where
    F: FnMut(usize, usize) -> Result<Array>,
{
    let down_name = &file_info.down_tensor_name;
    let (w_down_f32, model_down_dt) = verify_mlp_weights_finite(
        act_kind,
        mlp,
        nh_up_down,
        layer_idx,
        down_name,
        scratch_f32,
        scratch_u16,
    )?;
    let down_lin = if act_kind == ActKind::ReluSq {
        nh_up_down.ok_or_else(|| Error::Internal("missing ReluSq Mlp".into()))?.1
    } else {
        &mlp.ok_or_else(|| Error::Internal("missing Mlp".into()))?.down
    };
    let (_, orig_down_bias) = dense_linear_array(down_lin, layer_idx, "down")?;
    let down_bias_old = match &orig_down_bias {
        Some(b_arr) => {
            let mut b_f32 = Vec::new();
            b_arr.read_f32_with_scratch(&mut b_f32, scratch_u16)?;
            if b_f32.len() != d_model {
                return Err(Error::Format(format!(
                    "width-ridge: down_proj.bias len {} != d_model {d_model} at layer {layer_idx}",
                    b_f32.len()
                )));
            }
            Some((b_f32, b_arr.dtype()))
        }
        None => None,
    };

    // Pass 1: T0 host `f64` diagonal saliency over unpadded B=512 microbatches.
    let mut energy_sum = vec![0.0_f64; old_d_ff];
    let mut t0 = 0usize;
    while t0 < n_eff {
        check_interrupt()?;
        let t1 = (t0 + MICROBATCH_TOKENS).min(n_eff);
        let b_len = t1 - t0;
        let h_mlp = h_mlp_for_batch(t0, t1)?;
        let (z_w, y_opt, _) =
            eval_dense_z_and_weighted(act_kind, mlp, nh_up_down, &h_mlp, opts.token_weight)?;
        if let Some(ref y_t) = y_opt {
            crate::eval(&[&z_w, y_t])?;
            y_t.read_f32_with_scratch(scratch_aux, scratch_u16)?;
            check_f32_slice_finite(scratch_aux, "pass1_post_norm", layer_idx, down_name)?;
        }
        z_w.read_f32_with_scratch(scratch_f32, scratch_u16)?;
        check_f32_slice_finite(scratch_f32, "pass1_activation", layer_idx, down_name)?;
        for t in 0..b_len {
            let row = &scratch_f32[t * old_d_ff..(t + 1) * old_d_ff];
            for k in 0..old_d_ff {
                let zf = f64::from(row[k]);
                let next = energy_sum[k] + zf * zf;
                if !next.is_finite() {
                    return Err(non_finite_err(next, "pass1_energy", layer_idx, down_name));
                }
                energy_sum[k] = next;
            }
        }
        t0 = t1;
    }

    let (keep_s, pruned_p, _) = select_saliency_columns_t0(
        &energy_sum,
        &w_down_f32,
        d_model,
        old_d_ff,
        n_eff,
        keep_dim,
        layer_idx,
        down_name,
        post_norm_gain,
    )?;
    drop(energy_sum);

    let keep_s_u32: Vec<u32> = keep_s
        .iter()
        .map(|&k| u32::try_from(k).map_err(|_| Error::InvalidArgument("d_ff exceeds u32".into())))
        .collect::<Result<Vec<_>>>()?;
    let idx_s_arr = Array::from_indices(&keep_s_u32, &[keep_dim], dev)?;
    let n_p = pruned_p.len();
    let pruned_pair = if n_p > 0 {
        let p_u32: Vec<u32> = pruned_p
            .iter()
            .map(|&k| {
                u32::try_from(k).map_err(|_| Error::InvalidArgument("d_ff exceeds u32".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let idx_p = Array::from_indices(&p_u32, &[n_p], dev)?;
        let mut w_old_p_host = Vec::with_capacity(d_model * n_p);
        for m in 0..d_model {
            let row = &w_down_f32[m * old_d_ff..(m + 1) * old_d_ff];
            for &p_col in &pruned_p {
                w_old_p_host.push(row[p_col]);
            }
        }
        let w_old_p_arr = Array::from_slice(&w_old_p_host, &[d_model, n_p], dev)?;
        Some((idx_p, w_old_p_arr))
    } else {
        None
    };

    // Pass 2: Strip-triangular T2 `matmul_f32` Gram + RHS -> T0 host `f64`.
    let mut gram = PackedTileCholesky::new_zeroed(keep_dim);
    let mut rhs_host = vec![0.0_f64; d_model * keep_dim];
    let track_bias_means = down_bias_old.is_some() && pruned_pair.is_some();
    let mut sum_w = 0.0_f64;
    let mut sum_wz = if track_bias_means { vec![0.0_f64; keep_dim] } else { Vec::new() };
    let mut sum_wr = if track_bias_means { vec![0.0_f64; d_model] } else { Vec::new() };
    let mut scale_host = Vec::new();

    let mut t0 = 0usize;
    while t0 < n_eff {
        check_interrupt()?;
        let t1 = (t0 + MICROBATCH_TOKENS).min(n_eff);
        let b_len = t1 - t0;
        let h_mlp = h_mlp_for_batch(t0, t1)?;
        let (z_w, _, scale_opt) =
            eval_dense_z_and_weighted(act_kind, mlp, nh_up_down, &h_mlp, opts.token_weight)?;
        let z_wt = z_w.try_t()?.try_contiguous()?;
        let z_st = z_wt.try_take_rows(&idx_s_arr)?;
        let r_target = match &pruned_pair {
            Some((idx_p, w_old_p_arr)) => {
                let z_pt = z_wt.try_take_rows(idx_p)?;
                let rt = z_pt.try_t()?.try_matmul_f32(&w_old_p_arr.try_t()?)?;
                if track_bias_means && let Some(ref sc) = scale_opt {
                    crate::eval(&[&z_st, &rt, sc])?;
                } else {
                    crate::eval(&[&z_st, &rt])?;
                }
                Some(rt)
            }
            None => {
                crate::eval(&[&z_st])?;
                None
            }
        };
        if track_bias_means && let Some(ref rt) = r_target {
            if let Some(ref sc) = scale_opt {
                sc.read_f32_with_scratch(&mut scale_host, scratch_u16)?;
                check_f32_slice_finite(&scale_host, "pass2_token_weight", layer_idx, down_name)?;
            } else {
                scale_host.clear();
            }
            z_st.read_f32_with_scratch(scratch_f32, scratch_u16)?;
            check_f32_slice_finite(scratch_f32, "pass2_bias_z", layer_idx, down_name)?;
            rt.read_f32_with_scratch(scratch_aux, scratch_u16)?;
            check_f32_slice_finite(scratch_aux, "pass2_bias_r", layer_idx, down_name)?;
            for t in 0..b_len {
                let alpha = if scale_opt.is_some() { f64::from(scale_host[t]) } else { 1.0_f64 };
                let wt = alpha * alpha;
                let next_w = sum_w + wt;
                if !next_w.is_finite() {
                    return Err(non_finite_err(next_w, "pass2_bias_weight_sum", layer_idx, down_name));
                }
                sum_w = next_w;
                for s in 0..keep_dim {
                    let next = sum_wz[s] + alpha * f64::from(scratch_f32[s * b_len + t]);
                    if !next.is_finite() {
                        return Err(non_finite_err(next, "pass2_bias_z_sum", layer_idx, down_name));
                    }
                    sum_wz[s] = next;
                }
                let rt_row = &scratch_aux[t * d_model..(t + 1) * d_model];
                for m in 0..d_model {
                    let next = sum_wr[m] + alpha * f64::from(rt_row[m]);
                    if !next.is_finite() {
                        return Err(non_finite_err(next, "pass2_bias_r_sum", layer_idx, down_name));
                    }
                    sum_wr[m] = next;
                }
            }
        }

        let mut r0 = 0usize;
        while r0 < keep_dim {
            let r1 = (r0 + strip_rows).min(keep_dim);
            let a_strip = z_st.try_slice(0, r0, r1)?;
            let b_cols = z_st.try_slice(0, 0, r1)?.try_t()?;
            let g_strip = a_strip.try_matmul_f32(&b_cols)?;
            let rhs_strip = match &r_target {
                Some(rt) => {
                    let rs = a_strip.try_matmul_f32(rt)?;
                    crate::eval(&[&g_strip, &rs])?;
                    Some(rs)
                }
                None => {
                    crate::eval(&[&g_strip])?;
                    None
                }
            };

            g_strip.read_f32_with_scratch(scratch_f32, scratch_u16)?;
            check_f32_slice_finite(scratch_f32, "pass2_gram", layer_idx, down_name)?;
            let bi_start = r0 / NB;
            let bi_end = r1.div_ceil(NB);
            for bi in bi_start..bi_end {
                let ib = (keep_dim - bi * NB).min(NB);
                for bj in 0..=bi {
                    let jb = (keep_dim - bj * NB).min(NB);
                    let tile = gram.tile_mut(bi, bj);
                    for r in 0..ib {
                        let i_global = bi * NB + r;
                        if i_global < r0 || i_global >= r1 {
                            continue;
                        }
                        let i_loc = i_global - r0;
                        let c_lim = if bi == bj { r + 1 } else { jb };
                        let g_row = &scratch_f32[i_loc * r1..(i_loc + 1) * r1];
                        for c in 0..c_lim {
                            let j = bj * NB + c;
                            let next = tile[r * NB + c] + f64::from(g_row[j]);
                            if !next.is_finite() {
                                return Err(non_finite_err(
                                    next,
                                    "pass2_gram_acc",
                                    layer_idx,
                                    down_name,
                                ));
                            }
                            tile[r * NB + c] = next;
                        }
                    }
                }
            }

            if let Some(rs) = rhs_strip {
                rs.read_f32_with_scratch(scratch_aux, scratch_u16)?;
                check_f32_slice_finite(scratch_aux, "pass2_rhs", layer_idx, down_name)?;
                let rows_in_strip = r1 - r0;
                for i_loc in 0..rows_in_strip {
                    let s_col = r0 + i_loc;
                    let rs_row = &scratch_aux[i_loc * d_model..(i_loc + 1) * d_model];
                    for m in 0..d_model {
                        let next = rhs_host[m * keep_dim + s_col] + f64::from(rs_row[m]);
                        if !next.is_finite() {
                            return Err(non_finite_err(
                                next,
                                "pass2_rhs_acc",
                                layer_idx,
                                down_name,
                            ));
                        }
                        rhs_host[m * keep_dim + s_col] = next;
                    }
                }
            }
            r0 = r1;
        }
        t0 = t1;
    }

    if let Err(e) = gram.apply_relative_damping_t0(opts.lambda_0) {
        return Err(map_cholesky_damping_err(e, layer_idx, down_name));
    }
    if let Err(e) = gram.factorize_t0(opts.threads, reference::ops::sqrt_f64) {
        return Err(map_cholesky_factorize_err(e, layer_idx));
    }
    gram.solve_rhs_rows_in_place_with_rblk_t0(&mut rhs_host, d_model, opts.threads, opts.r_blk)
        .map_err(|e| Error::Internal(format!("width-ridge: TRSM failed: {e}")))?;
    drop(gram);

    let mean_z_opt: Option<Vec<f64>> = (track_bias_means && sum_w > 0.0)
        .then(|| sum_wz.iter().map(|&v| v / sum_w).collect());
    let (down_bytes, down_new_arr, delta_dot_mean_z) = encode_writeback_down(
        &w_down_f32,
        &rhs_host,
        &keep_s,
        d_model,
        old_d_ff,
        file_info.down_dtype,
        model_down_dt,
        dev,
        layer_idx,
        down_name,
        mean_z_opt.as_deref(),
    )?;

    let (down_bias_bytes, down_bias_new_arr) = match down_bias_old {
        Some((b_old_f32, model_bias_dt)) => {
            let bias_name = file_info.down_bias_tensor_name.as_deref().unwrap_or("down_proj.bias");
            let file_bias_dt = file_info.down_bias_dtype.unwrap_or(model_bias_dt);
            let mut delta_b = vec![0.0_f64; d_model];
            if let Some(ref dots) = delta_dot_mean_z {
                for m in 0..d_model {
                    let mean_r = sum_wr[m] / sum_w;
                    let db = mean_r - dots[m];
                    if !db.is_finite() {
                        return Err(non_finite_err(db, "delta_bias_solve", layer_idx, bias_name));
                    }
                    delta_b[m] = db;
                }
            }
            let (bb, ba) = encode_writeback_bias(
                &b_old_f32,
                &delta_b,
                d_model,
                file_bias_dt,
                model_bias_dt,
                dev,
                layer_idx,
                bias_name,
            )?;
            (Some(bb), Some(ba))
        }
        None => (None, None),
    };
    drop(rhs_host);
    drop(w_down_f32);

    let (pruned_mlp, pruned_nh) = if act_kind == ActKind::ReluSq {
        let (up, _) =
            nh_up_down.ok_or_else(|| Error::Internal("missing ReluSq Mlp".into()))?;
        let up_s = slice_linear_rows(up, &idx_s_arr)?;
        (None, Some((up_s, Linear::Dense { w: down_new_arr, bias: down_bias_new_arr.or(orig_down_bias) })))
    } else {
        let m = mlp.ok_or_else(|| Error::Internal("missing Mlp".into()))?;
        (Some(build_pruned_mlp(m, &keep_s_u32, down_new_arr, down_bias_new_arr, dev)?), None)
    };

    let payload = PrunedLayerPayload {
        keep_s,
        old_d_ff,
        new_d_ff: keep_dim,
        down_bytes,
        down_bias_bytes,
    };
    Ok((payload, pruned_mlp, pruned_nh))
}
