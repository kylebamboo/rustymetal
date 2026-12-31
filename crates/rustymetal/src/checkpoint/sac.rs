//! Op-level Selective Activation Checkpointing (`--sac` / `LlamaModel::sac_enabled`):
//! captures native frozen base-projection roots during forward and replays cheap layer ops
//! with `sac_linear_base` primal-override custom VJPs (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.6).

use super::{GenericEnv, register_chunk};
use crate::array::train_trace::{self, Role};
use crate::lora::{LoraLayer, Module as M, adapt_all, scale_input};
use crate::nn::{ERR_SAC_UNSUPPORTED_MODEL, FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm};
use crate::{Array, AttnImpl, BinaryOp, Dtype, Error, MatmulImpl, Result};

/// Captured native pre-adapter base-projection roots for one physical dense decoder layer.
/// Kept inside the layer's custom-VJP closure (never placed in outer `register_chunk` inputs).
struct SacLayerCapture {
    qkv_roots: Vec<Array>,
    yo_b: Array,
    gate_up_roots: Vec<Array>,
    yd_b: Array,
}

#[derive(Default)]
struct SacCaptureBuilder {
    qkv_roots: Vec<Array>,
    yo_b: Option<Array>,
    gate_up_roots: Vec<Array>,
    yd_b: Option<Array>,
}

impl SacCaptureBuilder {
    fn finish(self) -> Result<SacLayerCapture> {
        Ok(SacLayerCapture {
            qkv_roots: self.qkv_roots,
            yo_b: self.yo_b.ok_or_else(|| Error::Internal("sac: missing captured o_proj root".into()))?,
            gate_up_roots: self.gate_up_roots,
            yd_b: self.yd_b.ok_or_else(|| Error::Internal("sac: missing captured down_proj root".into()))?,
        })
    }
}

#[derive(Copy, Clone)]
enum ProjSlot {
    Qkv,
    GateUp,
}

#[derive(Copy, Clone)]
enum LinearSlot {
    O,
    Down,
}

enum SacMode<'a> {
    Forward(&'a mut SacCaptureBuilder),
    Replay(&'a SacLayerCapture),
}

/// Dispatch the exact Tier-T2 input gradient `dX = dy @ W_base` for any admitted frozen
/// [`Linear`] weight format (dense incl. mixed F32/16-bit cast round-trip, MLX affine quantized,
/// or GGUF packed planes), reusing tensor-only helpers in `grad::matmul_input`.
pub(crate) fn sac_linear_vjp_input(
    lin: &Linear,
    x_shape: &[usize],
    x_dtype: Dtype,
    dy: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    if mm != MatmulImpl::Exact {
        return Err(Error::Unsupported(
            "autodiff is not defined for non-Exact matmul (train with MatmulImpl::Exact)".into(),
        ));
    }
    match lin {
        Linear::Dense { w, .. } => {
            crate::grad::matmul_input::dense_matmul_vjp_input(x_shape, x_dtype, w, dy)
        }
        Linear::Quantized { wq, scales, biases, group, bits, .. } => {
            crate::grad::matmul_input::qmatmul_vjp_input(x_shape, wq, scales, biases, *group, *bits, dy)
        }
        Linear::Gguf { w, .. } => {
            let (qs, meta) = w.try_planes()?;
            crate::grad::matmul_input::gguf_matmul_vjp_input(x_shape, w.format(), qs, meta, dy)
        }
    }
}

/// Primal-override replay node for one native frozen base projection:
/// returns a fresh `y = y_b.try_copy()?` node (unique `ptr_id()`, zero `custom.by_out` collision,
/// zero base-forward recompute) and registers a custom VJP over `[h_replay]` that computes exact
/// `dX = lin.vjp_input(dy, mm)` whenever `h_replay` is active.
pub(crate) fn sac_linear_base(
    lin: &Linear,
    h_replay: &Array,
    y_b: &Array,
    mm: MatmulImpl,
    layer_idx: usize,
) -> Result<Array> {
    let y = {
        let _role = train_trace::role(Role::Decoder(layer_idx));
        y_b.try_copy()?
    };
    let lin_c = lin.clone();
    let h_shape = h_replay.shape().to_vec();
    let h_dtype = h_replay.dtype();
    let h_id = h_replay.ptr_id();
    crate::grad::register_custom_vjp(&y, vec![h_replay.clone()], move |dy, active| {
        if !active.contains(&h_id) {
            return Ok(vec![None]);
        }
        let _role = train_trace::role(Role::Decoder(layer_idx));
        let dx = sac_linear_vjp_input(&lin_c, &h_shape, h_dtype, dy, mm)?;
        Ok(vec![Some(dx)])
    });
    Ok(y)
}

fn slice_fused(y: &Array, sizes: &[usize]) -> Result<Vec<Array>> {
    let mut out = Vec::with_capacity(sizes.len());
    let mut start = 0usize;
    for &n in sizes {
        out.push(y.try_slice(-1, start, start + n)?);
        start += n;
    }
    Ok(out)
}

fn projections_forward(
    proj: &Projections,
    h: &Array,
    mm: MatmulImpl,
    layer_idx: usize,
) -> Result<(Vec<Array>, Vec<Array>)> {
    let _role = train_trace::role(Role::Decoder(layer_idx));
    match proj {
        Projections::Separate(ls) => {
            let roots: Vec<Array> = ls
                .iter()
                .map(|l| l.forward_with(h, mm))
                .collect::<Result<_>>()?;
            Ok((roots.clone(), roots))
        }
        Projections::Fused { layer, sizes } => {
            let y = layer.forward_with(h, mm)?;
            let outs = slice_fused(&y, sizes)?;
            Ok((outs, vec![y]))
        }
        Projections::Grouped { groups, count } => {
            let mut roots = Vec::with_capacity(groups.len());
            let mut slots: Vec<Option<Array>> = vec![None; *count];
            for (layer, meta) in groups {
                let y = layer.forward_with(h, mm)?;
                let mut start = 0usize;
                for &(idx, sz) in meta {
                    slots[idx] = Some(y.try_slice(-1, start, start + sz)?);
                    start += sz;
                }
                roots.push(y);
            }
            let outs = slots
                .into_iter()
                .map(|o| o.ok_or_else(|| Error::Internal("grouped projection missing output slot".into())))
                .collect::<Result<Vec<_>>>()?;
            Ok((outs, roots))
        }
    }
}

fn projections_replay(
    proj: &Projections,
    h_replay: &Array,
    roots: &[Array],
    mm: MatmulImpl,
    layer_idx: usize,
) -> Result<Vec<Array>> {
    match proj {
        Projections::Separate(ls) => {
            if roots.len() != ls.len() {
                return Err(Error::Internal("sac: separate projection root count mismatch".into()));
            }
            ls.iter()
                .zip(roots)
                .map(|(l, y_b)| sac_linear_base(l, h_replay, y_b, mm, layer_idx))
                .collect()
        }
        Projections::Fused { layer, sizes } => {
            let [y_b] = roots else {
                return Err(Error::Internal("sac: fused projection expects one root".into()));
            };
            let y = sac_linear_base(layer, h_replay, y_b, mm, layer_idx)?;
            slice_fused(&y, sizes)
        }
        Projections::Grouped { groups, count } => {
            if roots.len() != groups.len() {
                return Err(Error::Internal("sac: grouped projection root count mismatch".into()));
            }
            let mut slots: Vec<Option<Array>> = vec![None; *count];
            for ((layer, meta), y_b) in groups.iter().zip(roots) {
                let y = sac_linear_base(layer, h_replay, y_b, mm, layer_idx)?;
                let mut start = 0usize;
                for &(idx, sz) in meta {
                    slots[idx] = Some(y.try_slice(-1, start, start + sz)?);
                    start += sz;
                }
            }
            slots
                .into_iter()
                .map(|o| o.ok_or_else(|| Error::Internal("grouped projection missing output slot".into())))
                .collect()
        }
    }
}

impl SacMode<'_> {
    fn projections(
        &mut self,
        proj: &Projections,
        h: &Array,
        mm: MatmulImpl,
        layer_idx: usize,
        slot: ProjSlot,
    ) -> Result<Vec<Array>> {
        match self {
            SacMode::Forward(cap) => {
                let (outs, roots) = projections_forward(proj, h, mm, layer_idx)?;
                match slot {
                    ProjSlot::Qkv => cap.qkv_roots = roots,
                    ProjSlot::GateUp => cap.gate_up_roots = roots,
                }
                Ok(outs)
            }
            SacMode::Replay(cap) => {
                let roots = match slot {
                    ProjSlot::Qkv => cap.qkv_roots.as_slice(),
                    ProjSlot::GateUp => cap.gate_up_roots.as_slice(),
                };
                projections_replay(proj, h, roots, mm, layer_idx)
            }
        }
    }

    fn linear_adapted(
        &mut self,
        lin: &Linear,
        x: &Array,
        lora: Option<&LoraLayer>,
        mm: MatmulImpl,
        layer_idx: usize,
        slot: LinearSlot,
    ) -> Result<Array> {
        let x_in = match lora {
            Some(l) => scale_input(x, Some(l))?,
            None => x.clone(),
        };
        let y_base = match self {
            SacMode::Forward(cap) => {
                let y_b = {
                    let _role = train_trace::role(Role::Decoder(layer_idx));
                    lin.forward_with(&x_in, mm)?
                };
                match slot {
                    LinearSlot::O => cap.yo_b = Some(y_b.clone()),
                    LinearSlot::Down => cap.yd_b = Some(y_b.clone()),
                }
                y_b
            }
            SacMode::Replay(cap) => {
                let saved = match slot {
                    LinearSlot::O => &cap.yo_b,
                    LinearSlot::Down => &cap.yd_b,
                };
                sac_linear_base(lin, &x_in, saved, mm, layer_idx)?
            }
        };
        match lora {
            Some(l) => l.apply(&x_in.try_astype(Dtype::F32)?, &y_base),
            None => Ok(y_base),
        }
    }
}

/// Shared Exact layer body executed identically in SAC forward capture and SAC backward replay.
fn sac_layer_body(
    model: &LlamaModel,
    env: &GenericEnv,
    x: &Array,
    i: usize,
    mut mode: SacMode<'_>,
) -> Result<Array> {
    let c = &model.config;
    let phys_i = i % model.layers.len();
    let layer = &model.layers[phys_i];
    let lora_ad = model.active_adapter();
    let lora = |m: M| lora_ad.get(phys_i, m);
    let mm = model.effective_matmul();

    let h = layer.input_norm.forward(x)?;
    let Mixer::Attention(a) = &layer.mixer else {
        return Err(Error::Unsupported(ERR_SAC_UNSUPPORTED_MODEL.into()));
    };
    if a.output_gate {
        return Err(Error::Unsupported(ERR_SAC_UNSUPPORTED_MODEL.into()));
    }
    let FeedForward::Dense(mlp) = &layer.mlp else {
        return Err(Error::Unsupported(ERR_SAC_UNSUPPORTED_MODEL.into()));
    };

    let qkv_base = mode.projections(&a.qkv, &h, mm, phys_i, ProjSlot::Qkv)?;
    let qkv = adapt_all(qkv_base, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
    let [yq, yk, yv] = qkv.as_slice() else {
        return Err(Error::Internal("qkv yields three outputs".into()));
    };
    let heads = |y: &Array, n: usize, norm: &Option<RmsNorm>| -> Result<Array> {
        let y = y
            .try_reshape(&[env.b, env.t, n, c.head_dim])?
            .try_transpose(&[0, 2, 1, 3])?;
        match norm {
            Some(nm) => nm.forward(&y),
            None => Ok(y),
        }
    };
    let q = heads(yq, c.num_heads, &a.q_norm)?.try_rope(&env.cos, &env.sin, false)?;
    let q = match &env.q_temp {
        Some(ts) => q.try_binary(ts, BinaryOp::Mul)?,
        None => q,
    };
    let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&env.cos, &env.sin, false)?;
    let v = heads(yv, c.num_kv_heads, &None)?;
    let o = AttnImpl::Exact.attend(&q, &k, &v, env.scale, env.mask)?;
    let o = o
        .try_transpose(&[0, 2, 1, 3])?
        .try_reshape(&[env.b, env.t, c.num_heads * c.head_dim])?;

    let yo = mode.linear_adapted(&a.o, &o, lora(M::O), mm, phys_i, LinearSlot::O)?;
    let x_next = x.try_binary(&yo, BinaryOp::Add)?;
    let hn = layer.post_attn_norm.forward(&x_next)?;
    let gu_base = mode.projections(&mlp.gate_up, &hn, mm, phys_i, ProjSlot::GateUp)?;
    let gu = adapt_all(gu_base, &hn, &[lora(M::Gate), lora(M::Up)])?;
    let [g, u] = gu.as_slice() else {
        return Err(Error::Internal("gate_up yields two outputs".into()));
    };
    let s = Array::try_swiglu(g, u)?;
    let yd = mode.linear_adapted(&mlp.down, &s, lora(M::Down), mm, phys_i, LinearSlot::Down)?;
    let x_out = x_next.try_binary(&yd, BinaryOp::Add)?;
    crate::steer::hook(&model.steer, i, x_out, env.offset, env.end)
}

/// Op-level SAC generic decoder forward loop: traverses physical layers `0..n` in ascending
/// order, captures native base-projection roots per layer, and registers one custom VJP per layer
/// that replays cheap ops over `sac_linear_base` overrides.
pub(crate) fn hidden_generic_sac(
    model: &LlamaModel,
    mut x: Array,
    env: &GenericEnv,
    n: usize,
) -> Result<Array> {
    model.validate_checkpoint_schedule()?;
    model.check_sac_supported(None)?;
    for i in 0..n {
        let x_in = x;
        let mut cap_builder = SacCaptureBuilder::default();
        let xc = sac_layer_body(model, env, &x_in, i, SacMode::Forward(&mut cap_builder))?;
        let cap = cap_builder.finish()?;
        let env_c = env.clone();
        register_chunk(model, i, i + 1, &x_in, &xc, move |snap, xin| {
            sac_layer_body(snap, &env_c, xin, i, SacMode::Replay(&cap))
        })?;
        x = xc;
    }
    x.try_reshape(&[env.b * env.t, model.config.hidden_size])
}

#[cfg(test)]
mod tests {
    use super::sac_linear_base;
    use crate::grad::vjp;
    use crate::nn::{
        Config, Linear, LlamaModel, SacDecoderFamily, TrainingCheckpointSchedule, Weights,
    };
    use crate::{Array, Device, Dtype, MatmulImpl, json};
    use std::collections::HashMap;

    fn tiny_dense_model() -> LlamaModel {
        let dev = Device::Cpu;
        let cfg_s = r#"{"model_type":"qwen3","hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"vocab_size":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}"#;
        let cfg = Config::from_json(&json::parse(cfg_s).expect("json")).expect("cfg");
        let mut map = HashMap::new();
        let mut put = |name: &str, shape: &[usize], val: f32| {
            let n: usize = shape.iter().product();
            map.insert(
                name.to_string(),
                Array::from_slice(&vec![val; n], shape, dev)
                    .expect("arr")
                    .try_astype(Dtype::BF16)
                    .expect("bf16"),
            );
        };
        put("model.embed_tokens.weight", &[32, 16], 0.1);
        for i in 0..2 {
            let p = format!("model.layers.{i}");
            for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                put(&format!("{p}.self_attn.{n}.weight"), &[16, 16], 0.05);
            }
            put(&format!("{p}.self_attn.q_norm.weight"), &[8], 1.0);
            put(&format!("{p}.self_attn.k_norm.weight"), &[8], 1.0);
            put(&format!("{p}.input_layernorm.weight"), &[16], 1.0);
            put(&format!("{p}.post_attention_layernorm.weight"), &[16], 1.0);
            put(&format!("{p}.mlp.gate_proj.weight"), &[32, 16], 0.05);
            put(&format!("{p}.mlp.up_proj.weight"), &[32, 16], 0.05);
            put(&format!("{p}.mlp.down_proj.weight"), &[16, 32], 0.05);
        }
        put("model.norm.weight", &[16], 1.0);
        LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev)
            .expect("model")
            .with_sac_family(SacDecoderFamily::Qwen3)
    }

    #[test]
    fn sac_snapshot_disables_all_schedules() {
        let mut m = tiny_dense_model();
        m.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac)
            .expect("apply SAC");
        assert!(m.sac_enabled());
        assert_eq!(m.checkpoint_every, 0);
        assert!(m.checkpoint_mask().is_none());

        let snap = m.replay_snapshot().expect("replay snapshot");
        assert!(!snap.sac_enabled(), "replay_snapshot must clear sac_enabled");
        assert_eq!(snap.checkpoint_every, 0, "replay_snapshot must clear checkpoint_every");
        assert!(snap.checkpoint_mask().is_none(), "replay_snapshot must clear checkpoint_mask");

        // Owning model retains SAC schedule untouched.
        assert!(m.sac_enabled());
        assert_eq!(m.training_checkpoint_schedule(), TrainingCheckpointSchedule::Sac);
    }

    /// Direct stock-vs-SAC input VJP bit proof for mixed F32 input + 16-bit frozen weight
    /// (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.6, `src/grad/matmul_input.rs:25-29`):
    /// with unit frozen weight W=[[1.0]] and F32 cotangent `1 + 2^-8` (BF16) or `1 + 2^-11` (F16),
    /// RNE narrowing rounds to `1.0` (`0x3f80_0000`), distinguishing it from returning raw F32.
    #[test]
    fn sac_mixed_f32_narrowing_cast_matches_stock_vjp() {
        for dev in [Device::Cpu, Device::Gpu] {
            for (w_dt, dy_val) in [
                (Dtype::BF16, 1.0f32 + 2.0f32.powi(-8)),
                (Dtype::F16, 1.0f32 + 2.0f32.powi(-11)),
            ] {
                let w = Array::from_slice(&[1.0f32], &[1, 1], dev)
                    .expect("w")
                    .try_astype(w_dt)
                    .expect("cast w");
                let lin = Linear::Dense { w, bias: None };
                let x = Array::from_slice(&[1.0f32], &[1, 1], dev).expect("x");
                let dy = Array::from_slice(&[dy_val], &[1, 1], dev).expect("dy");
                let y_b = lin.forward_with(&x, MatmulImpl::Exact).expect("fwd");
                crate::eval(&[&y_b]).expect("eval y_b");

                let (_, g_stock) = vjp(
                    |ins| Ok(vec![lin.forward_with(&ins[0], MatmulImpl::Exact)?]),
                    std::slice::from_ref(&x),
                    std::slice::from_ref(&dy),
                )
                .expect("stock vjp");
                let (_, g_sac) = vjp(
                    |ins| Ok(vec![sac_linear_base(&lin, &ins[0], &y_b, MatmulImpl::Exact, 0)?]),
                    std::slice::from_ref(&x),
                    std::slice::from_ref(&dy),
                )
                .expect("sac vjp");
                crate::eval(&[&g_stock[0], &g_sac[0]]).expect("eval grads");

                let stock_bits = g_stock[0].to_bits().expect("stock bits");
                let sac_bits = g_sac[0].to_bits().expect("sac bits");
                let dy_bits = dy.to_bits().expect("dy bits");
                assert_eq!(
                    sac_bits, stock_bits,
                    "{dev:?} {w_dt:?}: SAC mixed input VJP must match stock 0-ULP"
                );
                assert_eq!(
                    sac_bits[0],
                    1.0f32.to_bits(),
                    "{dev:?} {w_dt:?}: RNE narrowing of {dy_val} must yield 1.0 (0x3f800000)"
                );
                assert_ne!(
                    sac_bits[0], dy_bits[0],
                    "{dev:?} {w_dt:?}: narrowing cast must alter raw F32 cotangent bits"
                );
            }
        }
    }
}
