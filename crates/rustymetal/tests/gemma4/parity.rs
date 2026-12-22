use super::*;
use rustymetal::gemma4::Gemma4Ple;
use rustymetal::gguf::GgufLoadOptions;
use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections};

#[derive(Copy, Clone, Default)]
struct Gemma4Mutation {
    skip_embed_scale: bool,
    inv_sqrt_attn_scale: bool,
    skip_v_norm: bool,
    traditional_rope: bool,
    ignore_rope_freqs: bool,
    wrong_router_input: bool,
    skip_layer_or_logit_post: bool,
    drop_intermediate_dt_cast: bool,
    drop_layer_output_scale: bool,
    scale_before_stage_b: bool,
    drop_s_comb: bool,
    oob_gather_mod_instead_of_zero: bool,
    wrong_donor_slot: bool,
    advance_donor_cursor_on_shared: bool,
    double_rope_on_shared_k: bool,
}

#[inline]
fn round_dt(dt: reference::dtype::Dtype, v: f32) -> f32 {
    dt.load(dt.store(v))
}

fn round_vec(dt: reference::dtype::Dtype, v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(|x| round_dt(dt, x)).collect()
}

fn to_ref_dt(dt: Dtype) -> reference::dtype::Dtype {
    match dt {
        Dtype::F32 => reference::dtype::Dtype::F32,
        Dtype::F16 => reference::dtype::Dtype::F16,
        Dtype::BF16 => reference::dtype::Dtype::BF16,
        Dtype::U32 => panic!("unexpected U32 activation dtype"),
    }
}

fn linear_rows_f32(lin: &Linear) -> (Vec<f32>, usize, usize) {
    let (out, inp) = (lin.out_features(), lin.in_features());
    let w = match lin {
        Linear::Dense { w, .. } => w.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        Linear::Gguf { w, .. } => w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap(),
        Linear::Quantized { .. } => panic!("unexpected MLX quantized linear"),
    };
    (w, out, inp)
}

fn linear_apply_ref(lin: &Linear, x: &[f32], t: usize, dt: reference::dtype::Dtype) -> Vec<f32> {
    let (w, out, inp) = linear_rows_f32(lin);
    match lin {
        Linear::Dense { w: wa, .. } => {
            if dt == reference::dtype::Dtype::F32 && matches!(wa.dtype(), Dtype::F16 | Dtype::BF16) {
                let wdt = to_ref_dt(wa.dtype());
                let xw: Vec<f32> = x.iter().map(|&v| round_dt(wdt, v)).collect();
                matmul_lin_ref(&xw, t, &w, out, inp)
            } else {
                round_vec(dt, matmul_lin_ref(x, t, &w, out, inp))
            }
        }
        Linear::Gguf { .. } => reference::linalg::seg_matmul_wt_store(x, &w, t, out, inp, dt)
            .into_iter()
            .map(|b| dt.load(b))
            .collect(),
        Linear::Quantized { .. } => panic!("unexpected MLX quantized linear"),
    }
}

fn proj_apply_ref(p: &Projections, x: &[f32], t: usize, dt: reference::dtype::Dtype) -> Vec<Vec<f32>> {
    match p {
        Projections::Separate(ls) => ls.iter().map(|l| linear_apply_ref(l, x, t, dt)).collect(),
        _ => proj_parts_f32(p)
            .into_iter()
            .map(|(w, out, inp)| round_vec(dt, matmul_lin_ref(x, t, &w, out, inp)))
            .collect(),
    }
}

fn proj_parts_f32(p: &Projections) -> Vec<(Vec<f32>, usize, usize)> {
    match p {
        Projections::Separate(ls) => ls.iter().map(linear_rows_f32).collect(),
        Projections::Fused { layer, sizes } => {
            let (all, _, inp) = linear_rows_f32(layer);
            let mut off = 0usize;
            sizes
                .iter()
                .map(|&sz| {
                    let sub = all[off * inp..(off + sz) * inp].to_vec();
                    off += sz;
                    (sub, sz, inp)
                })
                .collect()
        }
        Projections::Grouped { groups, count } => {
            let mut slots = vec![None; *count];
            for (layer, meta) in groups {
                let (all, _, inp) = linear_rows_f32(layer);
                let mut off = 0usize;
                for &(idx, sz) in meta {
                    let sub = all[off * inp..(off + sz) * inp].to_vec();
                    off += sz;
                    slots[idx] = Some((sub, sz, inp));
                }
            }
            slots.into_iter().map(Option::unwrap).collect()
        }
    }
}

fn experts_3d_f32(ex: &Experts) -> (Vec<f32>, usize, usize, usize) {
    match ex {
        Experts::Dense { w } => {
            let s = w.shape();
            (w.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), s[0], s[1], s[2])
        }
        _ => panic!("expected dense experts in reference test"),
    }
}

fn matmul_lin_ref(x: &[f32], t: usize, w_out_in: &[f32], out: usize, inp: usize) -> Vec<f32> {
    let mut wt = vec![0.0f32; inp * out];
    for r in 0..out {
        for c in 0..inp {
            wt[c * out + r] = w_out_in[r * inp + c];
        }
    }
    reference::linalg::matmul(x, &wt, t, inp, out)
}

fn rms_rows_dt(x: &[f32], t: usize, d: usize, w: &[f32], eps: f32, dt: reference::dtype::Dtype) -> Vec<f32> {
    let mut out = Vec::with_capacity(t * d);
    for r in 0..t {
        out.extend(
            reference::norm::rms_norm_row(&x[r * d..(r + 1) * d], w, eps)
                .into_iter()
                .map(|v| round_dt(dt, v)),
        );
    }
    out
}

fn run_gemma4_scalar_reference(m: &LlamaModel, tokens: &[u32], mc: Gemma4Mutation) -> Vec<f32> {
    run_gemma4_scalar_reference_dt(m, tokens, to_ref_dt(m.activation_dtype()), mc)
}

fn run_gemma4_scalar_reference_dt(
    m: &LlamaModel,
    tokens: &[u32],
    dt: reference::dtype::Dtype,
    mc: Gemma4Mutation,
) -> Vec<f32> {
    let c = &m.config;
    let g4 = m.gemma4.as_ref().unwrap();
    let t = tokens.len();
    let n_layers = m.layers.len();
    let (d, h, v) = (c.hidden_size, c.num_heads, c.vocab_size);

    let (emb_w, _, _) = linear_rows_f32(m.embed.linear());
    let emb_dt = match m.embed.linear() {
        Linear::Dense { w, .. } if !m.is_f32_residual() => to_ref_dt(w.dtype()),
        _ => dt,
    };
    let mut x = Vec::with_capacity(t * d);
    for &tok in tokens {
        let idx = if (tok as usize) < v { tok as usize } else { 0 };
        let row: Vec<f32> = emb_w[idx * d..(idx + 1) * d].iter().map(|&val| round_dt(emb_dt, val)).collect();
        if mc.skip_embed_scale {
            x.extend(row.into_iter().map(|val| round_dt(dt, val)));
        } else {
            x.extend(reference::gemma4::embed_scale_row(&row, dt));
        }
    }

    // Stage A PLE precomputation once before layer 0 (docs/FP_CONTRACT_GEMMA4.md §3.5.1)
    let ple_stage_a = g4.ple.as_ref().map(|ple| {
        let dp = ple.dim;
        let v_ple = ple.table.rows();
        let mut t_all = vec![0.0f32; t * n_layers * dp];
        for (ti, &tok) in tokens.iter().enumerate() {
            let valid = (tok as i32) >= 0 && !rustymetal::vision::media::is_media(tok) && (tok as usize) < v_ple;
            let gather_tok = if valid {
                Some(tok)
            } else if mc.oob_gather_mod_instead_of_zero {
                Some(tok % (v_ple as u32))
            } else {
                None
            };
            if let Some(gt) = gather_tok {
                let row = ple
                    .table
                    .gather_tokens(&[gt], 1, n_layers, dp, Some(ple.s_p), m.activation_dtype(), Device::Cpu)
                    .unwrap()
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                t_all[ti * n_layers * dp..(ti + 1) * n_layers * dp].copy_from_slice(&row);
            }
        }
        let proj = linear_apply_ref(&ple.model_projection, &x, t, dt);
        let proj_scaled: Vec<f32> = proj.into_iter().map(|val| round_dt(dt, reference::ops::mul(val, ple.s_ctx))).collect();
        let pnw = ple.projection_norm.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let ctx = rms_rows_dt(&proj_scaled, t * n_layers, dp, &pnw, c.rms_norm_eps, dt);
        ctx.into_iter()
            .zip(t_all)
            .map(|(cv, tv)| {
                let sum = reference::ops::add(cv, tv);
                let out = if mc.drop_s_comb { sum } else { reference::ops::mul(sum, ple.s_comb) };
                round_dt(dt, out)
            })
            .collect::<Vec<f32>>()
    });

    let (cos_swa, sin_swa) = reference::rope::scaled_tables(0, t, g4.config.head_dim_swa, g4.config.rope_freq_base_swa, &c.rope_scaling, t as u64);
    let mut inv_glo = reference::rope::inv_freq(g4.config.head_dim_global, g4.config.rope_freq_base_global, &c.rope_scaling, t as u64);
    if !mc.ignore_rope_freqs
        && let Some(ff) = &g4.rope_freqs_global
    {
        for (iv, &f) in inv_glo.iter_mut().zip(ff) {
            let fd = f64::from(f);
            if fd.is_infinite() {
                *iv = 0.0;
            } else {
                *iv /= fd;
            }
        }
    }
    let (cos_glo, sin_glo) = reference::rope::tables_from_inv_freq(0, t, &inv_glo, 1.0, 1.0);

    let mut donor_kv: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; g4.topology.cache_layers];
    for (i, (blk, gl)) in m.layers.iter().zip(&g4.layers).enumerate() {
        let (hd, hkv, swa) = (gl.head_dim, gl.num_kv_heads, g4.config.is_swa[i]);
        let qd = h * hd;
        let h_in = rms_rows_dt(&x, t, d, &blk.input_norm.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);

        let Mixer::Attention(a) = &blk.mixer else { panic!("expected attention") };
        let (cos_tab, sin_tab) = if swa { (&cos_swa, &sin_swa) } else { (&cos_glo, &sin_glo) };
        let half = hd / 2;
        let is_shared = i >= g4.topology.cache_layers;
        let (mut q, k, v_proj) = if is_shared {
            let q_only = proj_apply_ref(&a.qkv, &h_in, t, dt);
            let qn = rms_rows_dt(&q_only[0], t * h, hd, &a.q_norm.as_ref().unwrap().weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);
            let mut donor = g4.topology.kv_slot[i];
            if mc.wrong_donor_slot {
                donor = (0..g4.topology.cache_layers).find(|&r| r != donor && g4.layers[r].head_dim == hd && g4.layers[r].num_kv_heads == hkv)
                    .unwrap_or(donor);
            }
            let (mut dk, dv) = donor_kv[donor].clone().expect("missing donor KV");
            if mc.double_rope_on_shared_k {
                for pos in 0..t {
                    let cs = &cos_tab[pos * half..(pos + 1) * half];
                    let sn = &sin_tab[pos * half..(pos + 1) * half];
                    for hh in 0..hkv {
                        let base = (pos * hkv + hh) * hd;
                        let rot: Vec<f32> = reference::rope::rotate(&dk[base..base + hd], cs, sn, hd, false).into_iter().map(|val| round_dt(dt, val)).collect();
                        dk[base..base + hd].copy_from_slice(&rot);
                    }
                }
            }
            (qn, dk, dv)
        } else {
            let qkv_outs = proj_apply_ref(&a.qkv, &h_in, t, dt);
            let qn = rms_rows_dt(&qkv_outs[0], t * h, hd, &a.q_norm.as_ref().unwrap().weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);
            let mut kn = rms_rows_dt(&qkv_outs[1], t * hkv, hd, &a.k_norm.as_ref().unwrap().weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);
            let mut vn = if gl.has_v_proj { qkv_outs[2].clone() } else { qkv_outs[1].clone() };
            if !mc.skip_v_norm {
                vn = rms_rows_dt(&vn, t * hkv, hd, &vec![1.0f32; hd], c.rms_norm_eps, dt);
            }
            for pos in 0..t {
                let cs = &cos_tab[pos * half..(pos + 1) * half];
                let sn = &sin_tab[pos * half..(pos + 1) * half];
                for hh in 0..hkv {
                    let base = (pos * hkv + hh) * hd;
                    let rot: Vec<f32> = reference::rope::rotate(&kn[base..base + hd], cs, sn, hd, mc.traditional_rope).into_iter().map(|val| round_dt(dt, val)).collect();
                    kn[base..base + hd].copy_from_slice(&rot);
                }
            }
            donor_kv[i] = Some((kn.clone(), vn.clone()));
            (qn, kn, vn)
        };

        for pos in 0..t {
            let cs = &cos_tab[pos * half..(pos + 1) * half];
            let sn = &sin_tab[pos * half..(pos + 1) * half];
            for hh in 0..h {
                let base = (pos * h + hh) * hd;
                let rot: Vec<f32> = reference::rope::rotate(&q[base..base + hd], cs, sn, hd, mc.traditional_rope).into_iter().map(|val| round_dt(dt, val)).collect();
                q[base..base + hd].copy_from_slice(&rot);
            }
        }

        let window = if swa { g4.config.sliding_window as u32 } else { 0 };
        let scale = if mc.inv_sqrt_attn_scale { round_dt(dt, 1.0 / (hd as f32).sqrt()) } else { 1.0 };
        let mask_offset = if is_shared && mc.advance_donor_cursor_on_shared { 1 } else { 0 };
        let gq = h / hkv;
        let mut attn_out = vec![0.0f32; t * qd];
        for hh in 0..h {
            let h_kv = hh / gq;
            let mut k_head = Vec::with_capacity(t * hd);
            let mut v_head = Vec::with_capacity(t * hd);
            for pos in 0..t {
                let kb = (pos * hkv + h_kv) * hd;
                k_head.extend_from_slice(&k[kb..kb + hd]);
                v_head.extend_from_slice(&v_proj[kb..kb + hd]);
            }
            let spec = reference::attention::AttnSpec {
                tk: t.saturating_sub(mask_offset as usize).max(1),
                d: hd,
                scale_t: scale,
                mask: reference::attention::Mask::Causal { offset: 0, window },
                dt,
            };
            for pos in 0..t {
                let qb = (pos * h + hh) * hd;
                let q_pos = pos.min(spec.tk - 1);
                let row: Vec<f32> = reference::attention::attention_row(&spec, &q[qb..qb + hd], &k_head[..spec.tk * hd], &v_head[..spec.tk * hd], q_pos)
                    .into_iter()
                    .map(|val| round_dt(dt, val))
                    .collect();
                attn_out[qb..qb + hd].copy_from_slice(&row);
            }
        }

        let yo = linear_apply_ref(&a.o, &attn_out, t, dt);
        let yo_n = rms_rows_dt(&yo, t, d, &gl.post_attn_norm.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);
        let u: Vec<f32> = x.iter().zip(&yo_n).map(|(&xi, &dy)| round_dt(dt, reference::ops::add(xi, dy))).collect();

        let FeedForward::Dense(mlp) = &blk.mlp else { panic!("expected dense FFN") };
        let h_mlp = rms_rows_dt(&u, t, d, &blk.post_attn_norm.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);
        let gu_outs = proj_apply_ref(&mlp.gate_up, &h_mlp, t, dt);
        let act_mlp: Vec<f32> = gu_outs[0].iter().zip(&gu_outs[1]).map(|(&g, &up)| reference::gemma4::geglu_f32(g, up, dt)).collect();
        let yd_mlp = linear_apply_ref(&mlp.down, &act_mlp, t, dt);

        let y_ffn = match &gl.moe {
            None => rms_rows_dt(&yd_mlp, t, d, &gl.post_ffn_norm.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt),
            Some(moe) => {
                let y1 = rms_rows_dt(&yd_mlp, t, d, &moe.post_ffw_norm_1.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);
                let h2 = rms_rows_dt(&u, t, d, &moe.pre_ffw_norm_2.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);
                let rs = moe.router_scale.to_vec().unwrap();
                let mut r_in = Vec::with_capacity(t * d);
                for pos in 0..t {
                    if mc.wrong_router_input {
                        r_in.extend_from_slice(&h2[pos * d..(pos + 1) * d]);
                    } else {
                        r_in.extend(reference::gemma4::router_input_row(&u[pos * d..(pos + 1) * d], &rs, c.rms_norm_eps, dt));
                    }
                }
                let (rw, n_exp, _) = linear_rows_f32(&moe.router);
                let r_logits = matmul_lin_ref(&r_in, t, &rw, n_exp, d);
                let (gw, _, eff, _) = experts_3d_f32(&moe.gate_exps);
                let (uw, _, _, _) = experts_3d_f32(&moe.up_exps);
                let (dnw, _, _, _) = experts_3d_f32(&moe.down_exps);
                let ds = moe.down_exps_scale.as_ref().map(|a| a.to_vec().unwrap());
                let top_k = g4.config.num_experts_per_tok;

                let mut moe_rows = Vec::with_capacity(t * d);
                for pos in 0..t {
                    let probs = reference::norm::softmax_row(&r_logits[pos * n_exp..(pos + 1) * n_exp]);
                    let idx = reference::moe::top_k_row(&probs, top_k);
                    let picked: Vec<f32> = idx.iter().map(|&e| probs[e as usize]).collect();
                    let w_sum = reference::reduce::tree(&picked, 0.0, reference::ops::add);
                    let w_slot: Vec<f32> = picked.into_iter().map(|p| round_dt(dt, reference::ops::div(p, w_sum))).collect();
                    let x2 = &h2[pos * d..(pos + 1) * d];
                    let mut slot_outs = Vec::with_capacity(top_k * d);
                    for &eid in &idx {
                        let e = eid as usize;
                        let ge = round_vec(dt, matmul_lin_ref(x2, 1, &gw[e * eff * d..(e + 1) * eff * d], eff, d));
                        let ue = round_vec(dt, matmul_lin_ref(x2, 1, &uw[e * eff * d..(e + 1) * eff * d], eff, d));
                        let ae: Vec<f32> = ge.iter().zip(&ue).map(|(&g, &up)| reference::gemma4::geglu_f32(g, up, dt)).collect();
                        let mut de = round_vec(dt, matmul_lin_ref(&ae, 1, &dnw[e * d * eff..(e + 1) * d * eff], d, eff));
                        if let Some(ref dsv) = ds {
                            for val in &mut de {
                                *val = round_dt(dt, reference::ops::mul(*val, dsv[e]));
                            }
                        }
                        slot_outs.extend(de);
                    }
                    moe_rows.extend(round_vec(dt, reference::linalg::matmul(&w_slot, &slot_outs, 1, top_k, d)));
                }
                let y2 = rms_rows_dt(&moe_rows, t, d, &moe.post_ffw_norm_2.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);
                let y12: Vec<f32> = y1.iter().zip(&y2).map(|(&a, &b)| round_dt(dt, reference::ops::add(a, b))).collect();
                rms_rows_dt(&y12, t, d, &gl.post_ffn_norm.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt)
            }
        };

        let mut z: Vec<f32> = u.iter().zip(&y_ffn).map(|(&ui, &dy)| round_dt(dt, reference::ops::add(ui, dy))).collect();
        let ls_val = if mc.skip_layer_or_logit_post || mc.drop_layer_output_scale {
            None
        } else {
            gl.layer_output_scale.as_ref().map(|ls| ls.to_vec().unwrap()[0])
        };
        if mc.scale_before_stage_b
            && let Some(sv) = ls_val
        {
            z = z.into_iter().map(|zi| round_dt(dt, reference::ops::mul(zi, sv))).collect();
        }
        if let Some(lple) = &gl.ple {
            let dp = lple.input_gate.out_features();
            let ple_all = ple_stage_a.as_ref().unwrap();
            let mut ple_i = Vec::with_capacity(t * dp);
            for pos in 0..t {
                let off = (pos * n_layers + i) * dp;
                ple_i.extend_from_slice(&ple_all[off..off + dp]);
            }
            let gate_z = linear_apply_ref(&lple.input_gate, &z, t, dt);
            let gated: Vec<f32> = gate_z.iter().zip(&ple_i).map(|(&g, &p)| reference::gemma4::geglu_f32(g, p, dt)).collect();
            let proj = linear_apply_ref(&lple.projection, &gated, t, dt);
            let normed = rms_rows_dt(&proj, t, d, &lple.post_norm.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);
            if mc.drop_intermediate_dt_cast && !mc.scale_before_stage_b {
                let sv = ls_val.unwrap_or(1.0);
                x = z.into_iter().zip(normed).map(|(zi, ni)| round_dt(dt, reference::ops::mul(reference::ops::add(zi, ni), sv))).collect();
                continue;
            }
            z = z.into_iter().zip(normed).map(|(zi, ni)| round_dt(dt, reference::ops::add(zi, ni))).collect();
        }
        if !mc.scale_before_stage_b
            && let Some(sv) = ls_val
        {
            z = z.into_iter().map(|zi| round_dt(dt, reference::ops::mul(zi, sv))).collect();
        }
        x = z;
    }

    let h_out = rms_rows_dt(&x, t, d, &m.norm.weight.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), c.rms_norm_eps, dt);
    let raw = linear_apply_ref(m.embed.linear(), &h_out, t, dt);
    if mc.skip_layer_or_logit_post {
        raw
    } else {
        reference::muse::post_logits_row(&raw, None, g4.config.final_logit_softcapping, dt)
    }
}

#[test]
fn gemma4_dense_and_moe_gpu_eq_cpu_eq_reference_and_mutations() {
    let tmp = TmpPath::dir("rustymetal_gemma4", "test");
    let tokens = [5u32, 18, 31, 9, 44, 22]; // 6 > sliding_window (3)

    for has_moe in [true, false] {
        let f32_path = tmp.join(format!("g4_f32_moe_{has_moe}.gguf"));
        write_synth_gemma4_gguf(&f32_path, &SynthGemma4Opts { quant_q8: false, has_moe, ..Default::default() });
        let mf_g = Gguf::open(&f32_path, Device::Gpu).unwrap().load_model().unwrap();
        let mf_c = Gguf::open(&f32_path, Device::Cpu).unwrap().load_model().unwrap();
        let lf_g = mf_g.logits_from_hidden(&mf_g.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
        let lf_c = mf_c.logits_from_hidden(&mf_c.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
        let lf_r = run_gemma4_scalar_reference(&mf_c, &tokens, Gemma4Mutation::default());
        assert_eq!(bits(&lf_g), bits(&lf_c), "Gemma 4 F32 (moe={has_moe}) GPU != CPU");
        assert_eq!(bits(&lf_g), bits(&lf_r), "Gemma 4 F32 (moe={has_moe}) != pure scalar reference");

        if has_moe {
            let mutations = [
                ("skip_embed_scale", Gemma4Mutation { skip_embed_scale: true, ..Default::default() }),
                ("inv_sqrt_attn_scale", Gemma4Mutation { inv_sqrt_attn_scale: true, ..Default::default() }),
                ("skip_v_norm", Gemma4Mutation { skip_v_norm: true, ..Default::default() }),
                ("traditional_rope", Gemma4Mutation { traditional_rope: true, ..Default::default() }),
                ("ignore_rope_freqs", Gemma4Mutation { ignore_rope_freqs: true, ..Default::default() }),
                ("wrong_router_input", Gemma4Mutation { wrong_router_input: true, ..Default::default() }),
                ("skip_layer_or_logit_post", Gemma4Mutation { skip_layer_or_logit_post: true, ..Default::default() }),
            ];
            for (name, mut_cfg) in mutations {
                let mutated = run_gemma4_scalar_reference(&mf_c, &tokens, mut_cfg);
                assert_ne!(bits(&mutated), bits(&lf_g), "mutation {name} was not caught!");
            }
        }
    }

    // Q8_0 parallel Dense + MoE: cacheless == one-shot == chunked (chunk = 2) == 1-by-1 decode (F32 KV),
    // plus bf16 KV GPU == CPU. Flash GPU == CPU on this same Q8_0 model (prefill + decode) is
    // `flash::gemma4_flash_reaches_the_wide_global_layer`.
    let q8_path = tmp.join("g4_q8.gguf");
    write_synth_gemma4_gguf(&q8_path, &SynthGemma4Opts::default());
    let mg = Gguf::open(&q8_path, Device::Gpu).unwrap().load_model().unwrap();
    let mc = Gguf::open(&q8_path, Device::Cpu).unwrap().load_model().unwrap();
    let log_g = mg.logits_from_hidden(&mg.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    let log_c = mc.logits_from_hidden(&mc.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    assert_eq!(bits(&log_g), bits(&log_c), "Gemma 4 Q8_0 GPU != CPU");

    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let log_one = mg.forward(&tokens, &mut mg.new_cache_with(f32_kv).unwrap(), false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&log_one), bits(&log_g), "one-shot cached != cacheless");

    let log_chunk = mg
        .forward(
            &tokens,
            &mut mg.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: Some(2), ..Default::default() }).unwrap(),
            false,
        )
        .unwrap()
        .to_vec()
        .unwrap();
    assert_eq!(bits(&log_chunk), bits(&log_g), "chunked prefill != cacheless");

    let mut ca_dec = mg.new_cache_with(f32_kv).unwrap();
    let mut dec_all = Vec::new();
    for &tk in &tokens {
        dec_all.extend(mg.forward(&[tk], &mut ca_dec, false).unwrap().to_vec().unwrap());
    }
    assert_eq!(bits(&dec_all), bits(&log_g), "decode != cacheless");

    let bf_g = mg.forward(&tokens, &mut mg.new_cache(), true).unwrap().to_vec().unwrap();
    let bf_c = mc.forward(&tokens, &mut mc.new_cache(), true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&bf_g), bits(&bf_c), "bf16 KV GPU != CPU");

    // BF16 weights + --f32-residual
    let bf16_path = tmp.join("g4_bf16.gguf");
    write_synth_gemma4_gguf(&bf16_path, &SynthGemma4Opts { quant_q8: false, weight_bf16: true, ..Default::default() });
    for f32_res in [false, true] {
        let opts = GgufLoadOptions { f32_residual: f32_res, ..Default::default() };
        let bg = Gguf::open(&bf16_path, Device::Gpu).unwrap().load_model_with(opts).unwrap();
        let bc = Gguf::open(&bf16_path, Device::Cpu).unwrap().load_model_with(opts).unwrap();
        let yg = bg.forward(&tokens, &mut bg.new_cache(), false).unwrap().astype(Dtype::F32).to_vec().unwrap();
        let yc = bc.forward(&tokens, &mut bc.new_cache(), false).unwrap().astype(Dtype::F32).to_vec().unwrap();
        assert_eq!(bits(&yg), bits(&yc), "BF16 (f32_residual={f32_res}) GPU != CPU");
    }
}

#[test]
fn gemma4_ple_scale_constants_pin_and_f32_div_sqrt_mutation() {
    let (s_p_e2b, s_ctx_e2b, s_comb_e2b) = Gemma4Ple::scales(256, 1536);
    assert_eq!(s_p_e2b.to_bits(), 0x4180_0000);
    assert_eq!(s_ctx_e2b.to_bits(), 0x3cd1_05ec);
    assert_eq!(s_comb_e2b.to_bits(), 0x3f35_04f3);

    let (s_p_e4b, s_ctx_e4b, s_comb_e4b) = Gemma4Ple::scales(256, 2560);
    assert_eq!(s_p_e4b.to_bits(), 0x4180_0000);
    assert_eq!(s_ctx_e4b.to_bits(), 0x3ca1_e89b);
    assert_eq!(s_comb_e4b.to_bits(), 0x3f35_04f3);

    // Mutant `f32_route_inv_sqrt_d`: 1.0_f32 / sqrt_f32(1536.0) has a 1-ULP error (0x3cd105eb).
    let f32_route_inv_sqrt_d = reference::ops::div(1.0_f32, reference::ops::sqrt(1536.0_f32));
    assert_eq!(f32_route_inv_sqrt_d.to_bits(), 0x3cd1_05eb);
    assert_ne!(f32_route_inv_sqrt_d.to_bits(), s_ctx_e2b.to_bits());
}

#[test]
fn gemma4_stage_b_three_rounding_boundary_witness() {
    // Explicit BF16 boundary witness:
    // z = 1.0 (0x3f80), normed = 2^-8 = 1/256 (0x3b80), alpha = 1.5 (0x3fc0_0000).
    // f32(z) + f32(normed) = 257/256 (halfway between BF16 1.0 [even] and 129/128 [odd]).
    // Three-rounding: R_bf16(257/256) = 1.0 -> R_bf16(1.0 * 1.5) = 1.5 (0x3fc0_0000).
    // One-rounding mutant: R_bf16((257/256) * 1.5) = R_bf16(771/512) = 193/128 (0x3fc1_0000).
    let dt = reference::dtype::Dtype::BF16;
    let (z_s, n_s, alpha) = (1.0_f32, 1.0_f32 / 256.0_f32, 1.5_f32);
    let three_round = round_dt(dt, reference::ops::mul(round_dt(dt, reference::ops::add(z_s, n_s)), alpha));
    let one_round = round_dt(dt, reference::ops::mul(reference::ops::add(z_s, n_s), alpha));
    assert_eq!(three_round.to_bits(), 0x3fc0_0000);
    assert_eq!(one_round.to_bits(), 0x3fc1_0000);
    assert_ne!(three_round.to_bits(), one_round.to_bits());

    for dev in [Device::Gpu, Device::Cpu] {
        let z = Array::from_slice(&[z_s; 4], &[1, 4], dev).unwrap().try_astype(Dtype::BF16).unwrap();
        let proj = Array::from_slice(&[n_s; 4], &[1, 4], dev).unwrap().try_astype(Dtype::BF16).unwrap();
        let w_f32 = Array::from_slice(&[n_s; 4], &[4], dev).unwrap();
        let ls = Array::from_slice(&[alpha], &[1], dev).unwrap();
        let normed = proj.try_astype(Dtype::F32).unwrap().try_rms_norm(&w_f32, 0.0).unwrap().try_astype(Dtype::BF16).unwrap();
        let z_prime = z.try_binary(&normed, BinaryOp::Add).unwrap();
        let x = z_prime.try_astype(Dtype::F32).unwrap().try_binary(&ls, BinaryOp::Mul).unwrap().try_astype(Dtype::BF16).unwrap();
        let got = bits(&x.try_astype(Dtype::F32).unwrap().to_vec().unwrap());
        assert_eq!(got, vec![0x3fc0_0000; 4], "{dev:?} violated Stage B three-rounding contract");
    }
}

fn write_synth_bf16_ple_kvshare_gguf(path: &Path) {
    let (d, im, h, hd_swa, hd_glo, nl, shared, d_ple, vocab, v_ple) = (32usize, 32, 2, 8, 16, 5, 2, 16, 32, 16);
    let is_swa = vec![true, true, false, true, false];
    let hkv = vec![2u32, 2, 2, 0, 0];
    let ffn = vec![im as i32, im as i32, im as i32, (2 * im) as i32, (2 * im) as i32];
    let toks: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("gemma4.block_count".into(), Value::U32(nl as u32)), ("gemma4.context_length".into(), Value::U32(128)),
        ("gemma4.embedding_length".into(), Value::U32(d as u32)),
        ("gemma4.feed_forward_length".into(), Value::Array(ArrayValue::I32(ffn))),
        ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
        ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(hkv.clone()))),
        ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.value_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.attention.value_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)), ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)), ("gemma4.attention.sliding_window".into(), Value::U32(3)),
        ("gemma4.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        ("gemma4.attention.shared_kv_layers".into(), Value::U32(shared as u32)),
        ("gemma4.embedding_length_per_layer_input".into(), Value::U32(d_ple as u32)),
        ("gemma4.final_logit_softcapping".into(), Value::F32(30.0)), ("gemma4.vocab_size".into(), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; vocab]))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 3100u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32, center: f32| {
        seed += 1;
        let vals: Vec<f32> = synth_vals(dims.iter().product(), seed, scale).into_iter().map(|v| center + v).collect();
        entries.push((TensorSpec { name, ty, dims }, encode_tensor_bytes(&vals, ty)));
    };
    add("token_embd.weight".into(), GgmlType::BF16, vec![d, vocab], 0.35, 0.0);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 0.2, 1.0);
    add("per_layer_token_embd.weight".into(), GgmlType::BF16, vec![nl * d_ple, v_ple], 0.4, 0.0);
    add("per_layer_model_proj.weight".into(), GgmlType::BF16, vec![d, nl * d_ple], 0.35, 0.0);
    add("per_layer_proj_norm.weight".into(), GgmlType::F32, vec![d_ple], 0.2, 1.0);
    for i in 0..nl {
        let p = |s: &str| format!("blk.{i}.{s}");
        let (hd, fi) = (if is_swa[i] { hd_swa } else { hd_glo }, if i < 3 { im } else { 2 * im });
        add(p("attn_norm.weight"), GgmlType::F32, vec![d], 0.2, 1.0);
        add(p("attn_q.weight"), GgmlType::BF16, vec![d, h * hd], 0.35, 0.0);
        if i < 3 {
            let hk = hkv[i] as usize;
            add(p("attn_k.weight"), GgmlType::BF16, vec![d, hk * hd], 0.35, 0.0);
            add(p("attn_v.weight"), GgmlType::BF16, vec![d, hk * hd], 0.35, 0.0);
            add(p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 0.2, 1.0);
        }
        add(p("attn_output.weight"), GgmlType::BF16, vec![h * hd, d], 0.35, 0.0);
        add(p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 0.2, 1.0);
        add(p("post_attention_norm.weight"), GgmlType::F32, vec![d], 0.2, 1.0);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 0.2, 1.0);
        add(p("ffn_gate.weight"), GgmlType::BF16, vec![d, fi], 0.35, 0.0);
        add(p("ffn_up.weight"), GgmlType::BF16, vec![d, fi], 0.35, 0.0);
        add(p("ffn_down.weight"), GgmlType::BF16, vec![fi, d], 0.35, 0.0);
        add(p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 0.2, 1.0);
        add(p("inp_gate.weight"), GgmlType::BF16, vec![d, d_ple], 0.45, 0.0);
        add(p("proj.weight"), GgmlType::BF16, vec![d_ple, d], 0.45, 0.0);
        add(p("post_norm.weight"), GgmlType::F32, vec![d], 0.25, 1.0);
        add(p("layer_output_scale.weight"), GgmlType::F32, vec![1], 0.0, 1.37 + 0.09 * i as f32);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries { w.write_tensor(b).unwrap(); }
    w.finish().unwrap();
}

#[test]
fn gemma4_bf16_ple_kvshare_gpu_eq_cpu_eq_scalar_reference_and_mutations() {
    let tmp = TmpPath::dir("rustymetal_gemma4", "ple_parity");
    let path = tmp.join("g4_bf16_ple_kvshare.gguf");
    write_synth_bf16_ple_kvshare_gguf(&path);
    // Token 21 is in-vocab (< 32) for `token_embd` but OOB (>= v_ple = 16) for `PleTable`!
    let tokens = [2u32, 7, 21, 5, 14, 9];

    for f32_res in [false, true] {
        let opts = GgufLoadOptions { f32_residual: f32_res, ..Default::default() };
        let mg = Gguf::open(&path, Device::Gpu).unwrap().load_model_with(opts).unwrap();
        let mc = Gguf::open(&path, Device::Cpu).unwrap().load_model_with(opts).unwrap();
        let lf_g = mg.logits_from_hidden(&mg.hidden_states(&tokens).unwrap()).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let lf_c = mc.logits_from_hidden(&mc.hidden_states(&tokens).unwrap()).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let lf_r = run_gemma4_scalar_reference(&mc, &tokens, Gemma4Mutation::default());
        assert_eq!(bits(&lf_g), bits(&lf_c), "BF16 PLE+KV-share (f32_res={f32_res}) GPU != CPU");
        assert_eq!(bits(&lf_g), bits(&lf_r), "BF16 PLE+KV-share (f32_res={f32_res}) != scalar reference");

        if !f32_res {
            let mutations = [
                ("drop_intermediate_dt_cast", Gemma4Mutation { drop_intermediate_dt_cast: true, ..Default::default() }),
                ("drop_layer_output_scale", Gemma4Mutation { drop_layer_output_scale: true, ..Default::default() }),
                ("scale_before_stage_b", Gemma4Mutation { scale_before_stage_b: true, ..Default::default() }),
                ("drop_s_comb", Gemma4Mutation { drop_s_comb: true, ..Default::default() }),
                ("oob_gather_mod_instead_of_zero", Gemma4Mutation { oob_gather_mod_instead_of_zero: true, ..Default::default() }),
                ("wrong_donor_slot", Gemma4Mutation { wrong_donor_slot: true, ..Default::default() }),
                ("advance_donor_cursor_on_shared", Gemma4Mutation { advance_donor_cursor_on_shared: true, ..Default::default() }),
                ("double_rope_on_shared_k", Gemma4Mutation { double_rope_on_shared_k: true, ..Default::default() }),
            ];
            for (name, mut_cfg) in mutations {
                let mutated = run_gemma4_scalar_reference(&mc, &tokens, mut_cfg);
                assert_ne!(bits(&mutated), bits(&lf_g), "PLE/KV-share mutation {name} was not caught!");
            }
        }
    }
}
