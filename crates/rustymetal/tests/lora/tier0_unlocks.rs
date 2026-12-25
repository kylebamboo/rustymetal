//! Zero-VJP PEFT (LoRA / DoRA / IA³ / DPO) and `--grad-checkpoint` locking tests for
//! MiniCPM 5, Nanbeige, Llama 4, and gpt-oss (`< 256 MiB` synthetic fixtures):
//! - 0-ULP (`max_diff == 0.0` / `to_bits()`) checkpoint vs uncheckpointed gradient parity,
//! - central finite-difference gradient verification (doubled `Module::Q`, weight-tied looped
//!   Nanbeige leaves without 2× double-counting, gpt-oss `attn_sinks` + SWA + `swiglu_oai`),
//! - VJP-backed `Prim::RelSinkAttention` / T2 `swiglu_oai` lowering verification on gpt-oss,
//! - fail-closed checks for `Experts::Offloaded` in `replay_snapshot()`, MiniCPM 5 GGUF
//!   `merge_into`, and wrong `Module::Q` widths in `LoraAdapter::check_model`.

use super::*;
use rustymetal::dpo::{DpoConfig, DpoTrainer, PreferencePair};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lora::{Batch, Ia3Config, completion_mask};
use rustymetal::moe::Experts;
use rustymetal::nn::{ArchId, LoraSupport, Mixer};
use rustymetal::offload::{OffloadMode, OffloadOptions};
use std::path::Path;

pub(super) fn gguf_f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) fn write_gguf_file(path: &Path, md: &[(String, Value)], ts: &[(String, GgmlType, Vec<usize>, Vec<u8>)]) {
    let specs: Vec<TensorSpec> = ts
        .iter()
        .map(|(name, ty, shape, _)| TensorSpec { name: name.clone(), ty: *ty, dims: shape.iter().rev().copied().collect() })
        .collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), md, specs).unwrap();
    for (_, _, _, data) in ts {
        w.write_tensor(data).unwrap();
    }
    w.finish().unwrap();
}

pub(super) fn rand_vec(rng: &mut Rng, n: usize, scale: f32, center: f32) -> Vec<f32> {
    (0..n).map(|_| center + rng.uniform(-scale, scale)).collect()
}

/// Perturb trainable adapter parameters (non-zero B / non-unit IA³ / perturbed DoRA m) so every
/// adapted projection contributes non-trivially to forward activations and backward gradients.
pub(super) fn perturb_adapter(m: &mut LlamaModel, seed: u64, scale: f32) {
    let mut ad = m.adapter.take().unwrap();
    let mut r = Rng::new(seed);
    let is_ia3 = ad.is_ia3();
    let is_dora = ad.config.use_dora;
    let n_lora = ad.params().len() - ad.saved_kinds().len();
    let stride = if is_ia3 { 1 } else if is_dora { 3 } else { 2 };
    let new_p: Vec<Array> = ad
        .params()
        .into_iter()
        .enumerate()
        .map(|(i, p)| {
            if i >= n_lora {
                return p;
            }
            if is_ia3 {
                let v: Vec<f32> = (0..p.size()).map(|_| 1.0 + r.uniform(-scale, scale)).collect();
                Array::from_slice(&v, p.shape(), p.device()).unwrap()
            } else if i % stride == 1 {
                let v: Vec<f32> = (0..p.size()).map(|_| r.uniform(-scale, scale)).collect();
                Array::from_slice(&v, p.shape(), p.device()).unwrap()
            } else {
                p
            }
        })
        .collect();
    if ad.saved_kinds().is_empty() {
        ad.set_params(new_p).unwrap();
    } else {
        ad.set_params_into(new_p, m).unwrap();
    }
    m.adapter = Some(ad);
}

/// Compute `(loss_bits, grad_bits_per_param)` for `m` at `checkpoint_every = ck`, preserving
/// active dropout `(step, micro_batch)` when `dropout > 0`.
fn eval_loss_and_grads(
    m: &mut LlamaModel,
    tokens: &[u32],
    mask: &[bool],
    ck: usize,
    step: u32,
) -> (u32, Vec<Vec<u32>>) {
    m.checkpoint_every = ck;
    let ad = m.adapter.as_ref().unwrap().clone();
    let params = m.adapter.as_ref().unwrap().params();
    let saved_ws: Vec<Array> = {
        let mut out = Vec::new();
        for kind in ad.saved_kinds() {
            out.push(kind.model_weight(m).unwrap().clone());
        }
        out
    };
    let n_lora = params.len() - saved_ws.len();
    let mut leaves = params[..n_lora].to_vec();
    leaves.extend(saved_ws);
    let run = || {
        let (l, gs) = value_and_grad(|_| lora::loss(m, tokens, mask), &leaves).unwrap();
        let l_bits = l.to_bits().unwrap()[0];
        let g_bits: Vec<Vec<u32>> = gs.iter().map(bits).collect();
        Ok((l_bits, g_bits))
    };
    if m.adapter.as_ref().unwrap().config.dropout > 0.0 {
        m.adapter.as_ref().unwrap().with_active_dropout(step, 0, run).unwrap()
    } else {
        run().unwrap()
    }
}

/// Assert 0-ULP (`to_bits()` identical, `max_diff == 0.0`) loss and gradient parity across
/// `ck_values` against `ck = 0`.
pub(super) fn assert_checkpoint_parity(
    m: &mut LlamaModel,
    tokens: &[u32],
    mask: &[bool],
    ck_values: &[usize],
    label: &str,
) {
    let (l0, g0) = eval_loss_and_grads(m, tokens, mask, 0, 7);
    assert!(f32::from_bits(l0).is_finite(), "{label}: non-finite loss");
    assert!(g0.iter().any(|g| g.iter().any(|&b| f32::from_bits(b) != 0.0)), "{label}: all-zero grads");
    for &ck in ck_values {
        let (lk, gk) = eval_loss_and_grads(m, tokens, mask, ck, 7);
        assert_eq!(lk, l0, "{label}: ck={ck} loss differs from ck=0");
        assert_eq!(gk.len(), g0.len(), "{label}: ck={ck} grad count mismatch");
        for (idx, (a, b)) in gk.iter().zip(&g0).enumerate() {
            assert_eq!(a, b, "{label}: ck={ck} param {idx} gradient differs from ck=0");
        }
    }
    m.checkpoint_every = 0;
}

/// Central finite-difference check on selected `(param_index, element_index)` entries of
/// `m.adapter` (`eps = 1e-3`, F32 exact loss).
pub(super) fn assert_fd_matches_analytic(
    m: &mut LlamaModel,
    tokens: &[u32],
    mask: &[bool],
    probes: &[(usize, usize)],
    eps: f32,
    tol: f32,
    label: &str,
) {
    m.checkpoint_every = 0;
    let base_params = m.adapter.as_ref().unwrap().params();
    let (_, analytic) = value_and_grad(|_| lora::loss(m, tokens, mask), &base_params).unwrap();
    let base_vecs: Vec<Vec<f32>> = base_params.iter().map(|a| a.to_vec().unwrap()).collect();
    for &(pi, ei) in probes {
        let g_an = analytic[pi].to_vec().unwrap()[ei];
        assert!(g_an.is_finite(), "{label}: analytic grad[{pi}][{ei}] is non-finite");
        let mut eval_at = |delta: f32| -> f32 {
            let mut ps = base_params.clone();
            let mut v = base_vecs[pi].clone();
            v[ei] += delta;
            ps[pi] = Array::from_slice(&v, ps[pi].shape(), ps[pi].device()).unwrap();
            m.adapter.as_mut().unwrap().set_params(ps).unwrap();
            lora::loss(m, tokens, mask).unwrap().to_vec().unwrap()[0]
        };
        let lp = eval_at(eps);
        let lm = eval_at(-eps);
        let g_fd = (lp - lm) / (2.0 * eps);
        let err = (g_an - g_fd).abs();
        let scale = g_an.abs().max(g_fd.abs()).max(1e-2);
        assert!(
            err <= tol * scale,
            "{label}: FD mismatch at param {pi}[{ei}]: analytic={g_an}, fd={g_fd}, err={err}, scale={scale}"
        );
    }
    m.adapter.as_mut().unwrap().set_params(base_params).unwrap();
}

/// Slice a gated MiniCPM 5 layer's `q_proj` (`[2*H*hd, D]`) down to the query half (`[H*hd, D]`)
/// and flip `a.output_gate = false`, simulating a partially gate-folded checkpoint.
fn fold_minicpm5_layer(m: &mut LlamaModel, layer_idx: usize) {
    let (h, hd, d) = (m.config.num_heads, m.config.head_dim, m.config.hidden_size);
    let Mixer::Attention(a) = &mut m.layers[layer_idx].mixer else {
        panic!("expected attention mixer");
    };
    assert!(a.output_gate);
    let fold_lin = |lin: &Linear| -> Linear {
        let Linear::Dense { w, bias } = lin else { panic!("expected dense linear") };
        let q_only = w
            .try_reshape(&[h, 2 * hd, d])
            .unwrap()
            .try_slice(1, 0, hd)
            .unwrap()
            .try_reshape(&[h * hd, d])
            .unwrap()
            .try_contiguous()
            .unwrap();
        let b_only = bias.as_ref().map(|b| {
            b.try_reshape(&[h, 2 * hd])
                .unwrap()
                .try_slice(1, 0, hd)
                .unwrap()
                .try_reshape(&[h * hd])
                .unwrap()
                .try_contiguous()
                .unwrap()
        });
        Linear::Dense { w: q_only, bias: b_only }
    };
    let old = std::mem::replace(&mut a.qkv, Projections::Separate(Vec::new()));
    let new_qkv = match old {
        Projections::Separate(mut ls) => {
            ls[0] = fold_lin(&ls[0]);
            Projections::Separate(ls)
        }
        Projections::Fused { layer, sizes } => {
            let Linear::Dense { w, bias } = layer else { panic!("expected dense fused qkv") };
            let q_w = w.try_slice(0, 0, sizes[0]).unwrap().try_contiguous().unwrap();
            let k_w = w.try_slice(0, sizes[0], sizes[0] + sizes[1]).unwrap().try_contiguous().unwrap();
            let v_w = w.try_slice(0, sizes[0] + sizes[1], sizes[0] + sizes[1] + sizes[2]).unwrap().try_contiguous().unwrap();
            let q_lin = fold_lin(&Linear::Dense { w: q_w, bias: bias.as_ref().map(|b| b.try_slice(0, 0, sizes[0]).unwrap().try_contiguous().unwrap()) });
            let k_lin = Linear::Dense { w: k_w, bias: bias.as_ref().map(|b| b.try_slice(0, sizes[0], sizes[0] + sizes[1]).unwrap().try_contiguous().unwrap()) };
            let v_lin = Linear::Dense { w: v_w, bias: bias.as_ref().map(|b| b.try_slice(0, sizes[0] + sizes[1], sizes[0] + sizes[1] + sizes[2]).unwrap().try_contiguous().unwrap()) };
            Projections::Separate(vec![q_lin, k_lin, v_lin])
        }
        Projections::Grouped { .. } => panic!("unexpected grouped qkv"),
    };
    a.qkv = new_qkv;
    a.output_gate = false;
}

// ================================================================================================
// 1. MiniCPM 5: LoRA / DoRA / IA³ / DPO + `--grad-checkpoint` + partial gate-folding + FD + guards
// ================================================================================================

#[test]
fn minicpm5_peft_checkpoint_parity_partial_fold_fd_and_fail_closed() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/minicpm5_tiny/model.gguf");
    let tokens = [3u32, 11, 27, 42, 7, 19, 55, 12];
    let mask = completion_mask(2, tokens.len());
    let dir = TmpPath::dir("rmx_tier0_mcpm5", "roundtrip");

    for dev in [Device::Cpu, Device::Gpu] {
        let mut m = Gguf::open(&fixture, dev).unwrap().load_model().unwrap();
        assert_eq!(m.arch_id(), ArchId::MiniCpm5);
        assert_eq!(m.arch_caps().surgery.lora_support, LoraSupport::Full);
        assert!(m.arch_caps().surgery.supports_grad_checkpoint);

        let q_full = m.config.num_heads * m.config.head_dim;
        let base_logits = bits(&m.logits_from_hidden(&m.hidden_states(&tokens).unwrap()).unwrap());

        // LoRA (all-linear + dropout) 0-ULP identity & checkpoint parity (ck=1, 2 vs ck=0)
        let lcfg = LoraConfig { r: 4, alpha: 8.0, dropout: 0.25, seed: 31, ..LoraConfig::all_linear() };
        let ad = LoraAdapter::new(&m, lcfg.clone()).unwrap();
        assert_eq!(ad.get(0, Module::Q).unwrap().b.shape(), &[2 * q_full, 4]);
        m.adapter = Some(ad);
        assert_eq!(bits(&m.logits_from_hidden(&m.hidden_states(&tokens).unwrap()).unwrap()), base_logits);
        perturb_adapter(&mut m, 101, 0.15);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1, 2], &format!("MiniCPM5 LoRA {dev:?}"));

        // Fail-closed GGUF merge_into
        let err = m.adapter.as_ref().unwrap().clone().merge_into(&mut m, None).unwrap_err();
        assert!(matches!(err, Error::Unsupported(ref msg) if msg.contains("MiniCPM 5")), "merge err: {err:?}");

        // DoRA (use_dora: true) identity, norm width == 2*H*hd, and checkpoint parity
        let dcfg = LoraConfig { r: 2, alpha: 4.0, use_dora: true, seed: 37, ..LoraConfig::default() };
        let dad = LoraAdapter::new(&m, dcfg).unwrap();
        assert_eq!(dad.get(0, Module::Q).unwrap().magnitude().unwrap().shape(), &[2 * q_full]);
        m.adapter = Some(dad);
        assert_eq!(bits(&m.logits_from_hidden(&m.hidden_states(&tokens).unwrap()).unwrap()), base_logits);
        perturb_adapter(&mut m, 102, 0.1);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1], &format!("MiniCPM5 DoRA {dev:?}"));

        // IA³ identity & checkpoint parity
        let iad = LoraAdapter::new_ia3(&m, Ia3Config::for_model(&m.config)).unwrap();
        m.adapter = Some(iad);
        assert_eq!(bits(&m.logits_from_hidden(&m.hidden_states(&tokens).unwrap()).unwrap()), base_logits);
        perturb_adapter(&mut m, 103, 0.15);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1], &format!("MiniCPM5 IA3 {dev:?}"));

        // DPO step with checkpoint_every = 1 vs 0 (0-ULP)
        let pair = PreferencePair::new(2, tokens.to_vec(), vec![3, 11, 5, 8, 21, 33, 44, 17]).unwrap();
        let dpo_cfg = DpoConfig::dpo(0.1);
        let mut m_d0 = Gguf::open(&fixture, dev).unwrap().load_model().unwrap();
        let mut m_d1 = Gguf::open(&fixture, dev).unwrap().load_model().unwrap();
        m_d0.adapter = Some(LoraAdapter::new(&m_d0, LoraConfig { r: 2, alpha: 4.0, seed: 41, ..LoraConfig::default() }).unwrap());
        m_d1.adapter = Some(LoraAdapter::new(&m_d1, LoraConfig { r: 2, alpha: 4.0, seed: 41, ..LoraConfig::default() }).unwrap());
        m_d0.checkpoint_every = 0;
        m_d1.checkpoint_every = 1;
        let mut tr0 = DpoTrainer::new(&m_d0, dpo_cfg, 1e-2, 0.0).unwrap();
        let mut tr1 = DpoTrainer::new(&m_d1, dpo_cfg, 1e-2, 0.0).unwrap();
        let s0 = tr0.step_pair(&mut m_d0, pair.clone()).unwrap();
        let s1 = tr1.step_pair(&mut m_d1, pair).unwrap();
        assert_eq!(s1.loss.to_bits(), s0.loss.to_bits(), "MiniCPM5 DPO ck=1 != ck=0 loss ({dev:?})");
        assert_eq!(s1.grad_norm.to_bits(), s0.grad_norm.to_bits(), "MiniCPM5 DPO ck=1 != ck=0 grad_norm ({dev:?})");
        assert_eq!(
            m_d1.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(),
            m_d0.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(),
            "MiniCPM5 DPO ck=1 != ck=0 updated params ({dev:?})"
        );
    }

    // Partially gate-folded MiniCPM 5 (layer 0 gated [2*H*hd, D], layer 1 folded [H*hd, D]):
    let full_m = Gguf::open(&fixture, Device::Cpu).unwrap().load_model().unwrap();
    let mut mixed_m = Gguf::open(&fixture, Device::Cpu).unwrap().load_model().unwrap();
    fold_minicpm5_layer(&mut mixed_m, 1);
    assert_eq!(mixed_m.arch_id(), ArchId::MiniCpm5);
    let q_full = mixed_m.config.num_heads * mixed_m.config.head_dim;

    let q_only_cfg = LoraConfig { r: 2, alpha: 4.0, seed: 53, target_modules: Targets::Modules(vec!["q_proj".into()]), ..LoraConfig::default() };
    let mixed_ad = LoraAdapter::new(&mixed_m, q_only_cfg.clone()).unwrap();
    assert_eq!(mixed_ad.get(0, Module::Q).unwrap().b.shape(), &[2 * q_full, 2]);
    assert_eq!(mixed_ad.get(1, Module::Q).unwrap().b.shape(), &[q_full, 2]);
    mixed_ad.check_model(&mixed_m).unwrap();

    // Wrong Module::Q width rejected fail-closed in both directions!
    let full_ad = LoraAdapter::new(&full_m, q_only_cfg.clone()).unwrap();
    assert!(matches!(full_ad.check_model(&mixed_m), Err(Error::InvalidArgument(_))), "all-gated adapter must fail on partially folded model");
    assert!(matches!(mixed_ad.check_model(&full_m), Err(Error::InvalidArgument(_))), "partially folded adapter must fail on all-gated model");

    // DoRA + IA³ widths on mixed folded/gated layers
    let mixed_dora = LoraAdapter::new(&mixed_m, LoraConfig { use_dora: true, ..q_only_cfg.clone() }).unwrap();
    assert_eq!(mixed_dora.get(0, Module::Q).unwrap().magnitude().unwrap().shape(), &[2 * q_full]);
    assert_eq!(mixed_dora.get(1, Module::Q).unwrap().magnitude().unwrap().shape(), &[q_full]);
    let mixed_ia3 = LoraAdapter::new_ia3(
        &mixed_m,
        Ia3Config { target_modules: Targets::Modules(vec!["q_proj".into()]), feedforward_modules: vec![], ..Ia3Config::default() },
    )
    .unwrap();
    assert_eq!(mixed_ia3.get(0, Module::Q).unwrap().ia3_vector().unwrap().shape(), &[2 * q_full, 1]);
    assert_eq!(mixed_ia3.get(1, Module::Q).unwrap().ia3_vector().unwrap().shape(), &[q_full, 1]);

    // PEFT save/load round-trip + reinstall-and-forward + checkpoint parity + finite-difference on mixed folded/gated Q!
    mixed_m.adapter = Some(mixed_ad);
    perturb_adapter(&mut mixed_m, 105, 0.15);
    assert_checkpoint_parity(&mut mixed_m, &tokens, &mask, &[1], "MiniCPM5 partial-fold LoRA");
    let orig_mixed_logits = bits(&mixed_m.logits_from_hidden(&mixed_m.hidden_states(&tokens).unwrap()).unwrap());
    let ad_dir = dir.join("mixed_peft");
    mixed_m.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
    let reloaded = LoraAdapter::load(&ad_dir, &mixed_m).unwrap();
    assert_eq!(reloaded.params().iter().map(bits).collect::<Vec<_>>(), mixed_m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>());
    mixed_m.adapter = Some(reloaded);
    assert_eq!(
        bits(&mixed_m.logits_from_hidden(&mixed_m.hidden_states(&tokens).unwrap()).unwrap()),
        orig_mixed_logits,
        "MiniCPM5 reloaded adapter forward mismatch"
    );
    // Probes: layer 0 gated Q A[0], B[0], B[q_full] (gate half!), layer 1 folded Q A[0], B[0]
    assert_fd_matches_analytic(&mut mixed_m, &tokens, &mask, &[(0, 0), (1, 0), (1, q_full * 2), (2, 0), (3, 0)], 5e-3, 2e-2, "MiniCPM5 mixed Q FD");
}

// ================================================================================================
// 2. Nanbeige: 2 passes x 4 phys layers, pass-clamped checkpoint, DropoutCtx(pass), FD (no 2x!)
// ================================================================================================

fn build_synth_nanbeige(path: &Path, phys: usize, loops: usize, skip_loop_final_norm: bool) {
    let (d, h, hkv, hd, f, v) = (32usize, 4, 2, 8, 48, 40);
    let mut rng = Rng::new(0x4e41_4e42);
    let u = |x: usize| Value::U32(x as u32);
    let md = vec![
        ("general.architecture".into(), Value::String("nanbeige".into())),
        ("nanbeige.block_count".into(), u(phys)),
        ("nanbeige.num_loops".into(), u(loops)),
        ("nanbeige.skip_loop_final_norm".into(), Value::Bool(skip_loop_final_norm)),
        ("nanbeige.context_length".into(), u(128)),
        ("nanbeige.embedding_length".into(), u(d)),
        ("nanbeige.feed_forward_length".into(), u(f)),
        ("nanbeige.attention.head_count".into(), u(h)),
        ("nanbeige.attention.head_count_kv".into(), u(hkv)),
        ("nanbeige.attention.key_length".into(), u(hd)),
        ("nanbeige.attention.value_length".into(), u(hd)),
        ("nanbeige.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("nanbeige.rope.freq_base".into(), Value::F32(10_000.0)),
        ("nanbeige.vocab_size".into(), u(v)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut ts = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n = shape.iter().product();
        ts.push((name, GgmlType::F32, shape, gguf_f32_bytes(&rand_vec(&mut rng, n, scale, center))));
    };
    push("token_embd.weight".into(), vec![v, d], 0.5, 0.0);
    push("output_norm.weight".into(), vec![d], 0.2, 1.0);
    push("output.weight".into(), vec![v, d], 0.3, 0.0);
    for i in 0..phys {
        let p = |s: &str| format!("blk.{i}.{s}");
        push(p("attn_norm.weight"), vec![d], 0.2, 1.0);
        push(p("attn_q.weight"), vec![h * hd, d], 0.25, 0.0);
        push(p("attn_k.weight"), vec![hkv * hd, d], 0.25, 0.0);
        push(p("attn_v.weight"), vec![hkv * hd, d], 0.25, 0.0);
        push(p("attn_output.weight"), vec![d, h * hd], 0.25, 0.0);
        push(p("ffn_norm.weight"), vec![d], 0.2, 1.0);
        push(p("ffn_gate.weight"), vec![f, d], 0.25, 0.0);
        push(p("ffn_up.weight"), vec![f, d], 0.25, 0.0);
        push(p("ffn_down.weight"), vec![d, f], 0.25, 0.0);
    }
    write_gguf_file(path, &md, &ts);
}

#[test]
fn nanbeige_looped_peft_checkpoint_parity_dropout_pass_and_fd() {
    let dir = TmpPath::dir("rmx_tier0_nanbeige", "2x4");
    let gguf_path = dir.join("nanbeige_2x4.gguf");
    build_synth_nanbeige(&gguf_path, 4, 2, false);
    let tokens = [2u32, 9, 17, 25, 4, 31, 13, 22];
    let mask = completion_mask(2, tokens.len());

    for dev in [Device::Cpu, Device::Gpu] {
        let mut m = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        assert_eq!(m.arch_id(), ArchId::Nanbeige);
        assert_eq!(m.arch_caps().surgery.lora_support, LoraSupport::Full);
        assert!(m.arch_caps().surgery.supports_grad_checkpoint);
        assert_eq!((m.layers.len(), m.config.num_layers), (4, 8));

        // LoRA + dropout=0.3 + modules_to_save=["model.norm"] (tests pass-clamping, DropoutCtx(pass),
        // and inter-pass model.norm gradient outside register_chunk!)
        let lcfg = LoraConfig {
            r: 2,
            alpha: 4.0,
            dropout: 0.3,
            seed: 73,
            modules_to_save: vec!["model.norm".into()],
            ..LoraConfig::all_linear()
        };
        LoraAdapter::new(&m, lcfg.clone()).unwrap().install_into(&mut m).unwrap();
        assert_eq!(m.adapter.as_ref().unwrap().num_layers(), 4);
        perturb_adapter(&mut m, 201, 0.15);

        // Cached inference vs cacheless uncached forward with active LoRA adapter (proves ActiveAdapter wraps i % phys)
        let mut kv = m.new_cache_with(rustymetal::kvcache::KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }).unwrap();
        let cached = bits(&m.forward(&tokens, &mut kv, false).unwrap());
        let uncached = bits(&m.logits_from_hidden(&m.hidden_states(&tokens).unwrap()).unwrap());
        assert_eq!(cached, uncached, "Nanbeige cached vs uncached LoRA forward mismatch ({dev:?})");

        // 0-ULP checkpoint parity across ck = 1, 2, 3, 4, 6 (ck=3, 6 > phys prove pass-boundary clamp!)
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1, 2, 3, 4, 6], &format!("Nanbeige LoRA+dropout+FinalNorm {dev:?}"));

        // Per-pass DropoutCtx(pass) independence: pass 0 vs pass 1 Philox masks must differ on the same layer.
        let ad_ref = m.adapter.as_ref().unwrap();
        let l0q = ad_ref.get(0, Module::Q).unwrap();
        let x32 = Array::from_slice(&vec![1.0f32; m.config.hidden_size * 4], &[4, m.config.hidden_size], dev).unwrap();
        let base_q = Array::from_slice(&vec![0.0f32; m.config.num_heads * m.config.head_dim * 4], &[4, m.config.num_heads * m.config.head_dim], dev).unwrap();
        let p0_bits = bits(&ad_ref.with_active_dropout_pass(7, 0, 0, || l0q.apply(&x32, &base_q)).unwrap());
        let p1_bits = bits(&ad_ref.with_active_dropout_pass(7, 0, 1, || l0q.apply(&x32, &base_q)).unwrap());
        assert_ne!(p0_bits, p1_bits, "Nanbeige dropout pass 0 vs pass 1 masks must be distinct ({dev:?})");

        // DoRA + IA³ checkpoint parity
        LoraAdapter::detach_from(&mut m).unwrap();
        let dcfg = LoraConfig { r: 2, alpha: 4.0, use_dora: true, seed: 79, ..LoraConfig::all_linear() };
        m.adapter = Some(LoraAdapter::new(&m, dcfg).unwrap());
        perturb_adapter(&mut m, 202, 0.12);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1, 2, 5], &format!("Nanbeige DoRA {dev:?}"));

        m.adapter = Some(LoraAdapter::new_ia3(&m, Ia3Config::default()).unwrap());
        perturb_adapter(&mut m, 203, 0.15);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1, 3], &format!("Nanbeige IA3 {dev:?}"));

        // SFT LoraTrainer step_batch ck=2 vs ck=0: 0-ULP on loss, grad_norm, AND updated adapter params
        let sft_batch = Batch::single(&tokens, &mask).unwrap();
        let mut sft0 = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        let mut sft2 = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        sft0.adapter = Some(LoraAdapter::new(&sft0, LoraConfig { r: 2, alpha: 4.0, seed: 81, ..LoraConfig::default() }).unwrap());
        sft2.adapter = Some(LoraAdapter::new(&sft2, LoraConfig { r: 2, alpha: 4.0, seed: 81, ..LoraConfig::default() }).unwrap());
        sft0.checkpoint_every = 0;
        sft2.checkpoint_every = 2;
        let mut ltr0 = LoraTrainer::new(&sft0, 1e-2, 0.0).unwrap();
        let mut ltr2 = LoraTrainer::new(&sft2, 1e-2, 0.0).unwrap();
        let ls0 = ltr0.step_batch(&mut sft0, &sft_batch).unwrap();
        let ls2 = ltr2.step_batch(&mut sft2, &sft_batch).unwrap();
        assert_eq!(ls2.loss.to_bits(), ls0.loss.to_bits(), "Nanbeige SFT ck=2 != ck=0 loss ({dev:?})");
        assert_eq!(ls2.grad_norm.to_bits(), ls0.grad_norm.to_bits(), "Nanbeige SFT ck=2 != ck=0 grad_norm ({dev:?})");
        assert_eq!(
            sft2.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(),
            sft0.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(),
            "Nanbeige SFT ck=2 != ck=0 updated params ({dev:?})"
        );

        // DPO checkpoint parity:
        // - ck=1 vs ck=2 (both sequential DPO backward): 0-ULP on loss, grad_norm, and every updated param.
        // - ck=2 vs ck=0 (sequential vs joint on 2-pass weight-tied leaves): 0-ULP on loss; joint folds
        //   `(((g_{l,1}+g_{l,0})+g_{w,1})+g_{w,0})` while sequential folds `(g_{l,1}+g_{l,0})+(g_{w,1}+g_{w,0})`,
        //   a pure FP addition reassociation bounded within <= 4 ULP on every updated param.
        let pair = PreferencePair::new(2, tokens.to_vec(), vec![2, 9, 3, 14, 28, 6, 19, 35]).unwrap();
        let mut m0 = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        let mut m1 = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        let mut m2 = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        for mx in [&mut m0, &mut m1, &mut m2] {
            mx.adapter = Some(LoraAdapter::new(mx, LoraConfig { r: 2, alpha: 4.0, seed: 83, ..LoraConfig::default() }).unwrap());
        }
        m0.checkpoint_every = 0;
        m1.checkpoint_every = 1;
        m2.checkpoint_every = 2;
        let mut tr0 = DpoTrainer::new(&m0, DpoConfig::dpo(0.1), 1e-2, 0.0).unwrap();
        let mut tr1 = DpoTrainer::new(&m1, DpoConfig::dpo(0.1), 1e-2, 0.0).unwrap();
        let mut tr2 = DpoTrainer::new(&m2, DpoConfig::dpo(0.1), 1e-2, 0.0).unwrap();
        let s0 = tr0.step_pair(&mut m0, pair.clone()).unwrap();
        let s1 = tr1.step_pair(&mut m1, pair.clone()).unwrap();
        let s2 = tr2.step_pair(&mut m2, pair).unwrap();
        assert_eq!(s1.loss.to_bits(), s0.loss.to_bits(), "Nanbeige DPO ck=1 != ck=0 loss ({dev:?})");
        assert_eq!(s2.loss.to_bits(), s0.loss.to_bits(), "Nanbeige DPO ck=2 != ck=0 loss ({dev:?})");
        assert_eq!(s2.grad_norm.to_bits(), s1.grad_norm.to_bits(), "Nanbeige DPO ck=2 != ck=1 grad_norm ({dev:?})");
        let p0: Vec<Vec<u32>> = m0.adapter.as_ref().unwrap().params().iter().map(bits).collect();
        let p1: Vec<Vec<u32>> = m1.adapter.as_ref().unwrap().params().iter().map(bits).collect();
        let p2: Vec<Vec<u32>> = m2.adapter.as_ref().unwrap().params().iter().map(bits).collect();
        assert_eq!(p2, p1, "Nanbeige DPO ck=2 != ck=1 updated params ({dev:?})");
        let ulp_diff = |a: u32, b: u32| -> u32 {
            let ord = |u: u32| if u & 0x8000_0000 != 0 { !u } else { u ^ 0x8000_0000 };
            ord(a).abs_diff(ord(b))
        };
        assert!(ulp_diff(s2.grad_norm.to_bits(), s0.grad_norm.to_bits()) <= 4, "Nanbeige DPO ck=2 vs ck=0 grad_norm ULP ({dev:?})");
        for (pi, (a, b)) in p2.iter().zip(&p0).enumerate() {
            for (ei, (&ua, &ub)) in a.iter().zip(b).enumerate() {
                assert!(
                    ulp_diff(ua, ub) <= 4,
                    "Nanbeige DPO ck=2 vs ck=0 param {pi}[{ei}] ULP diff {} > 4 ({dev:?})",
                    ulp_diff(ua, ub)
                );
            }
        }
    }

    // Finite-difference check on weight-tied shared leaves (verifies NO 2x double-counting & exact pass accumulation!)
    let mut m_fd = Gguf::open(&gguf_path, Device::Cpu).unwrap().load_model().unwrap();
    let fd_cfg = LoraConfig { r: 2, alpha: 4.0, seed: 89, ..LoraConfig::all_linear() };
    m_fd.adapter = Some(LoraAdapter::new(&m_fd, fd_cfg).unwrap());
    perturb_adapter(&mut m_fd, 204, 0.15);
    assert_fd_matches_analytic(&mut m_fd, &tokens, &mask, &[(0, 0), (1, 0), (6, 3), (7, 5), (14, 1), (15, 2)], 5e-3, 2e-2, "Nanbeige weight-tied FD");
    // Also verify checkpointed grads == analytic (and therefore == FD with no 2x double-count)
    assert_checkpoint_parity(&mut m_fd, &tokens, &mask, &[1, 2, 3, 6], "Nanbeige FD checkpoint parity");

    // PEFT save/load round-trip
    let ad_dir = dir.join("nanbeige_peft");
    m_fd.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
    let loaded = LoraAdapter::load(&ad_dir, &m_fd).unwrap();
    assert_eq!(loaded.num_layers(), 4);
    assert_eq!(loaded.params().iter().map(bits).collect::<Vec<_>>(), m_fd.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>());
}

#[test]
fn nanbeige_param_lr_mults_scales_reused_layers_and_inter_pass_norm() {
    let dir = TmpPath::dir("rmx_tier0_nanbeige", "lr_mults");
    let p_1 = dir.join("nb_1.gguf");
    let p_2_norm = dir.join("nb_2_norm.gguf");
    let p_2_skip = dir.join("nb_2_skip.gguf");
    build_synth_nanbeige(&p_1, 2, 1, false);
    build_synth_nanbeige(&p_2_norm, 2, 2, false);
    build_synth_nanbeige(&p_2_skip, 2, 2, true);

    let cfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        seed: 71,
        modules_to_save: vec!["model.layers.0.input_layernorm".into(), "model.norm".into(), "lm_head".into()],
        ..LoraConfig::default()
    };
    let ratio = 4.0f32;
    let half = reference::ops::div(1.0, 2.0);
    let half_b = reference::ops::mul(ratio, half);

    // loops = 1: unscaled (A = 1.0, B = ratio, all saved = 1.0)
    let m1 = Gguf::open(&p_1, Device::Cpu).unwrap().load_model().unwrap();
    let ad1 = LoraAdapter::new(&m1, cfg.clone()).unwrap();
    let mults1 = ad1.param_lr_mults_for_model(&m1, ratio).unwrap();
    let n_lora = ad1.params().len() - 3;
    assert_eq!(n_lora, 16); // 2 phys layers * 4 attn projections (q/k/v/o) * (A, B)
    let mut want1 = Vec::with_capacity(mults1.len());
    for _ in 0..8 {
        want1.extend([1.0f32, ratio]);
    }
    want1.extend([1.0f32, 1.0, 1.0]); // input_layernorm, FinalNorm, LmHead
    assert_eq!(
        mults1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        want1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "loops=1 must leave all LR mults unscaled"
    );

    // loops = 2, inter_pass_norm = true (skip_loop_final_norm = false):
    // reused physical layers + per-layer norm + FinalNorm scaled by 1/2; LmHead stays 1.0.
    let m2_norm = Gguf::open(&p_2_norm, Device::Cpu).unwrap().load_model().unwrap();
    let ad2_norm = LoraAdapter::new(&m2_norm, cfg.clone()).unwrap();
    let mults2_norm = ad2_norm.param_lr_mults_for_model(&m2_norm, ratio).unwrap();
    let mut want2_norm = Vec::with_capacity(mults2_norm.len());
    for _ in 0..8 {
        want2_norm.extend([half, half_b]);
    }
    want2_norm.extend([half, half, 1.0]); // input_layernorm, FinalNorm (scaled!), LmHead (1.0)
    assert_eq!(
        mults2_norm.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        want2_norm.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "loops=2 inter_pass_norm=true LR mults mismatch"
    );

    // loops = 2, inter_pass_norm = false (skip_loop_final_norm = true):
    // FinalNorm runs once so it stays 1.0 while layers + per-layer norm scale by 1/2.
    let m2_skip = Gguf::open(&p_2_skip, Device::Cpu).unwrap().load_model().unwrap();
    let ad2_skip = LoraAdapter::new(&m2_skip, cfg.clone()).unwrap();
    let mults2_skip = ad2_skip.param_lr_mults_for_model(&m2_skip, ratio).unwrap();
    let mut want2_skip = Vec::with_capacity(mults2_skip.len());
    for _ in 0..8 {
        want2_skip.extend([half, half_b]);
    }
    want2_skip.extend([half, 1.0, 1.0]); // input_layernorm (scaled), FinalNorm (1.0!), LmHead (1.0)
    assert_eq!(
        mults2_skip.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        want2_skip.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "loops=2 inter_pass_norm=false LR mults mismatch"
    );

    // DoRA + IA³ on loops = 2 also scale physical adapter weights by 1/2
    let dora_ad = LoraAdapter::new(&m2_norm, LoraConfig { use_dora: true, ..cfg }).unwrap();
    let dora_mults = dora_ad.param_lr_mults_for_model(&m2_norm, ratio).unwrap();
    let mut want_dora = Vec::with_capacity(dora_mults.len());
    for _ in 0..8 {
        want_dora.extend([half, half_b, half]);
    }
    want_dora.extend([half, half, 1.0]);
    assert_eq!(dora_mults.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want_dora.iter().map(|x| x.to_bits()).collect::<Vec<_>>());

    let ia3_ad = LoraAdapter::new_ia3(&m2_norm, Ia3Config::default()).unwrap();
    let ia3_mults = ia3_ad.param_lr_mults_for_model(&m2_norm, 1.0).unwrap();
    assert!(ia3_mults.iter().all(|&m| m.to_bits() == half.to_bits()));
}

// ================================================================================================
// 3. Llama 4: `--grad-checkpoint` (dense + MoE) + `Experts::Offloaded` fail-closed
// ================================================================================================

fn build_synth_llama4_mixed(path: &Path) {
    // 4 layers: layers 0, 2 dense MLP + layers 1, 3 MoE (`interleave_moe_layer_step = 2`).
    let (d, h, hkv, hd, v) = (32usize, 4, 2, 8, 48);
    let (ne, top_e, exp_ff, dense_ff) = (4usize, 2, 32, 48);
    let mut rng = Rng::new(0x4c34_434b);
    let u = |x: usize| Value::U32(x as u32);
    let md = vec![
        ("general.architecture".into(), Value::String("llama4".into())),
        ("llama4.block_count".into(), u(4)),
        ("llama4.embedding_length".into(), u(d)),
        ("llama4.vocab_size".into(), u(v)),
        ("llama4.attention.head_count".into(), u(h)),
        ("llama4.attention.head_count_kv".into(), u(hkv)),
        ("llama4.attention.key_length".into(), u(hd)),
        ("llama4.attention.value_length".into(), u(hd)),
        ("llama4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("llama4.attention.sliding_window".into(), u(4)),
        ("llama4.attention.temperature_floor_scale".into(), u(4)),
        ("llama4.attention.temperature_scale".into(), Value::F32(0.1)),
        ("llama4.rope.dimension_count".into(), u(hd)),
        ("llama4.rope.freq_base".into(), Value::F32(500_000.0)),
        ("llama4.expert_count".into(), u(ne)),
        ("llama4.expert_used_count".into(), u(top_e)),
        ("llama4.expert_feed_forward_length".into(), u(exp_ff)),
        ("llama4.feed_forward_length".into(), u(dense_ff)),
        ("llama4.interleave_moe_layer_step".into(), u(2)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut ts = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n = shape.iter().product();
        ts.push((name, GgmlType::F32, shape, gguf_f32_bytes(&rand_vec(&mut rng, n, scale, center))));
    };
    push("token_embd.weight".into(), vec![v, d], 0.5, 0.0);
    push("output_norm.weight".into(), vec![d], 0.2, 1.0);
    push("output.weight".into(), vec![v, d], 0.3, 0.0);
    for i in 0..4 {
        let p = |s: &str| format!("blk.{i}.{s}");
        push(p("attn_norm.weight"), vec![d], 0.2, 1.0);
        push(p("attn_q.weight"), vec![h * hd, d], 0.25, 0.0);
        push(p("attn_k.weight"), vec![hkv * hd, d], 0.25, 0.0);
        push(p("attn_v.weight"), vec![hkv * hd, d], 0.25, 0.0);
        push(p("attn_output.weight"), vec![d, h * hd], 0.25, 0.0);
        push(p("ffn_norm.weight"), vec![d], 0.2, 1.0);
        if i % 2 == 1 {
            push(p("ffn_gate_inp.weight"), vec![ne, d], 0.3, 0.0);
            push(p("ffn_gate_exps.weight"), vec![ne, exp_ff, d], 0.25, 0.0);
            push(p("ffn_up_exps.weight"), vec![ne, exp_ff, d], 0.25, 0.0);
            push(p("ffn_down_exps.weight"), vec![ne, d, exp_ff], 0.25, 0.0);
            push(p("ffn_gate_shexp.weight"), vec![exp_ff, d], 0.25, 0.0);
            push(p("ffn_up_shexp.weight"), vec![exp_ff, d], 0.25, 0.0);
            push(p("ffn_down_shexp.weight"), vec![d, exp_ff], 0.25, 0.0);
        } else {
            push(p("ffn_gate.weight"), vec![dense_ff, d], 0.25, 0.0);
            push(p("ffn_up.weight"), vec![dense_ff, d], 0.25, 0.0);
            push(p("ffn_down.weight"), vec![d, dense_ff], 0.25, 0.0);
        }
    }
    write_gguf_file(path, &md, &ts);
}

#[test]
fn llama4_grad_checkpoint_dense_and_moe_parity_and_offload_fail_closed() {
    let dir = TmpPath::dir("rmx_tier0_llama4", "ck");
    let gguf_path = dir.join("llama4_mixed.gguf");
    build_synth_llama4_mixed(&gguf_path);
    // 10 tokens spans 3 disjoint iRoPE chunks ([0..4), [4..8), [8..10)) plus NoPE temperature scaling!
    let tokens = [1u32, 7, 13, 19, 25, 31, 37, 43, 5, 11];
    let mask = completion_mask(3, tokens.len());

    for dev in [Device::Cpu, Device::Gpu] {
        let mut m = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        assert_eq!(m.arch_id(), ArchId::Llama4);
        assert_eq!(m.arch_caps().surgery.lora_support, LoraSupport::Full);
        assert!(m.arch_caps().surgery.supports_grad_checkpoint);
        assert!(matches!(m.layers[0].mlp, FeedForward::Dense(_)));
        assert!(matches!(m.layers[1].mlp, FeedForward::Moe(_)));

        let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.25, seed: 61, ..LoraConfig::all_linear() };
        m.adapter = Some(LoraAdapter::new(&m, lcfg).unwrap());
        perturb_adapter(&mut m, 301, 0.15);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1, 2], &format!("Llama4 dense+MoE LoRA {dev:?}"));

        let dcfg = LoraConfig { r: 2, alpha: 4.0, use_dora: true, seed: 63, ..LoraConfig::default() };
        m.adapter = Some(LoraAdapter::new(&m, dcfg).unwrap());
        perturb_adapter(&mut m, 302, 0.12);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1, 2], &format!("Llama4 DoRA {dev:?}"));

        m.adapter = Some(LoraAdapter::new_ia3(&m, Ia3Config::for_model(&m.config)).unwrap());
        perturb_adapter(&mut m, 303, 0.15);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1], &format!("Llama4 IA3 {dev:?}"));
    }

    // Fail-closed `Experts::Offloaded` in `replay_snapshot()` on Llama 4
    let off_opts = OffloadOptions { mode: OffloadMode::Moe, moe_cache_mib: 4, ..OffloadOptions::default() };
    let mut m_off = Gguf::open_with_offload(&gguf_path, Device::Gpu, &off_opts)
        .unwrap()
        .load_model_with_offload(GgufLoadOptions::default(), &off_opts)
        .unwrap();
    assert!(
        m_off.layers.iter().any(|l| matches!(&l.mlp, FeedForward::Moe(m) if matches!(m.down, Experts::Offloaded(_)))),
        "expected Llama 4 MoE layer to be Experts::Offloaded"
    );
    m_off.adapter = Some(LoraAdapter::new(&m_off, LoraConfig { r: 2, alpha: 4.0, seed: 67, ..LoraConfig::default() }).unwrap());
    let batch = Batch::single(&tokens, &mask).unwrap();
    let mut tr = LoraTrainer::new(&m_off, 1e-2, 0.0).unwrap();
    for ck in [1usize, 2] {
        m_off.checkpoint_every = ck;
        let err = tr.step_batch(&mut m_off, &batch).unwrap_err();
        assert_eq!(
            err,
            Error::Unsupported("checkpoint: activation checkpointing is not supported with offloaded MoE experts".into())
        );
    }
}
