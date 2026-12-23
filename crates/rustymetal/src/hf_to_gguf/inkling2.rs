//! Streaming `hf-to-gguf` converter for Inkling 2 / Inkling 2 Loop (`inkling2` / `inkling2_loop`,
//! e.g. `Inkling-2-Mini`): zero `mmap`, zero `unsafe`, streams 1 expert / `<= 64 MiB` chunk at a
//! time disk-to-disk (`<= 4 GiB` RSS), dequantizing `NVFP4` and `MXFP8` experts with single RNE
//! rounding to `--outtype` (`docs/FP_CONTRACT_INKLING2.md` §8).

mod io;

use super::{
    ConvertOptions, HfArch, PlannedTensor, ferr, metadata, read_json, read_json_opt,
    sampling_metadata, shard_paths,
};
use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::inkling2::Inkling2Config;
use crate::inkling2::safetensors::{
    HfQuantSpec, check_mtp_confinement, parse_hf_quant_config, parse_inkling2_hf_config,
    validate_mxfp8_scale_shape,
};
use crate::json::Json;
use crate::nn::Config;
use crate::safetensors::parse_header_from_file;
use crate::{Error, Result};
use io::{InkSource, ShardEntry, write_source};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

/// Whether `root` (`config.json`) describes an Inkling 2 / Inkling 2 Loop model.
pub(super) fn is_inkling2(root: &Json) -> bool {
    let mt = |j: &Json| {
        matches!(
            j.get("model_type").and_then(Json::as_str),
            Some("inkling2" | "inkling2_loop" | "inkling2_text" | "inkling2_loop_text")
        )
    };
    let arch = root
        .get("architectures")
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(Json::as_str);
    mt(root)
        || root.get("text_config").is_some_and(mt)
        || matches!(
            arch,
            Some(
                "Inkling2ForCausalLM"
                    | "Inkling2ForConditionalGeneration"
                    | "Inkling2LoopForCausalLM"
                    | "Inkling2LoopForConditionalGeneration"
            )
        )
}

pub(super) fn is_inkling2_dir(dir: &Path) -> Result<bool> {
    let Some(cfg) = read_json_opt(&dir.join("config.json"))? else {
        return Ok(false);
    };
    Ok(is_inkling2(&cfg))
}

/// Stream an Inkling 2 HF safetensors directory directly to GGUF (`--outtype bf16|f16|f32`).
pub(super) fn convert_dir(dir: &Path, output: &Path, opts: &ConvertOptions) -> Result<Vec<PlannedTensor>> {
    if !matches!(opts.outtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
        return Err(Error::InvalidArgument(format!("outtype {} (F32, F16 or BF16)", opts.outtype.name())));
    }
    let out = crate::gguf_write::ReplacingFile::create(output)?;
    let paths: Vec<PathBuf> = shard_paths(dir)?;
    let mut inputs = super::input_files(dir)?;
    inputs.push(dir.join("hf_quant_config.json"));
    if inputs.iter().any(|p| std::fs::canonicalize(p).is_ok_and(|c| c == out.target())) {
        return Err(Error::InvalidArgument(format!("output {} is one of the input files", output.display())));
    }
    let raw_cfg = read_json(&dir.join("config.json"))?;
    let (cfg, ic, ctx_len) = parse_inkling2_hf_config(&raw_cfg)?;
    check_mtp_confinement(dir)?;
    let quant_map = parse_hf_quant_config(dir)?;

    let (planned, sources) = plan_tensors(&paths, &cfg, &ic, &quant_map, opts)?;
    let md = build_metadata(dir, &raw_cfg, &cfg, &ic, ctx_len, opts, &planned)?;
    let specs: Vec<TensorSpec> = planned
        .iter()
        .map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() })
        .collect();
    let files: Vec<File> = paths
        .iter()
        .map(|p| File::open(p).map_err(|e| Error::Io(format!("{}: {e}", p.display()))))
        .collect::<Result<_>>()?;

    out.finish(|file| {
        let mut w = GgufWriter::new(std::io::BufWriter::new(file), &md, specs)?;
        for (i, (pt, src)) in planned.iter().zip(&sources).enumerate() {
            crate::gguf_write::check_interrupt()?;
            if let Some(h) = &opts.on_tensor {
                (h.0)(i);
                crate::gguf_write::check_interrupt()?;
            }
            write_source(&mut w, &files, pt, src)?;
        }
        w.finish()?;
        Ok(())
    })?;
    Ok(planned)
}

fn plan_tensors(
    paths: &[PathBuf],
    cfg: &Config,
    ic: &Inkling2Config,
    quant_map: &HashMap<String, HfQuantSpec>,
    opts: &ConvertOptions,
) -> Result<(Vec<PlannedTensor>, Vec<InkSource>)> {
    let mut index: HashMap<String, ShardEntry> = HashMap::new();
    for (si, p) in paths.iter().enumerate() {
        let (data_start, infos, _) = parse_header_from_file(p)?;
        for t in infos {
            let file_offset = u64::try_from(
                data_start.checked_add(t.begin).ok_or_else(|| ferr("offset overflow"))?,
            )
            .map_err(|_| ferr("offset overflow"))?;
            let entry = ShardEntry {
                shard: si,
                file_offset,
                nbytes: t.end - t.begin,
                dtype: t.dtype,
                shape: t.shape,
            };
            if index.insert(t.name.clone(), entry).is_some() {
                return Err(ferr(format!("duplicate tensor {:?} across safetensors shards", t.name)));
            }
        }
    }

    let visual_count = index.keys().filter(|n| n.starts_with("model.visual.")).count();
    if visual_count > 0 {
        if !opts.text_only {
            return Err(Error::Unsupported(
                "hf-to-gguf: Inkling 2 checkpoint contains model.visual.* vision tower; pass --text-only".into(),
            ));
        }
        eprintln!("hf-to-gguf: note: skipping {visual_count} model.visual.* vision tower tensors");
    }

    let embed_name = index
        .keys()
        .filter(|n| !n.starts_with("model.visual.") && !n.starts_with("mtp.") && n.ends_with("embed.weight"))
        .min_by_key(|n| n.len())
        .ok_or_else(|| Error::Format("inkling2 hf: missing embed.weight tensor".into()))?
        .clone();
    let prefix = embed_name.trim_end_matches("embed.weight").to_string();

    let moe_cfg = cfg.moe.as_ref().ok_or_else(|| Error::Internal("missing MoE config".into()))?;
    let (d, h, hkv, hd) = (cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let (q_dim, kv_dim, rel_dim, k_conv) = (h * hd, hkv * hd, h * ic.relative_length, ic.shortconv_l_cache);
    let (n_exp, im) = (moe_cfg.num_experts, moe_cfg.moe_intermediate_size);

    let mut seen: HashSet<String> = HashSet::with_capacity(index.len());
    let mut planned = Vec::new();
    let mut sources = Vec::new();

    let need = |index: &HashMap<String, ShardEntry>, seen: &mut HashSet<String>, name: &str| -> Result<ShardEntry> {
        let e = index.get(name).ok_or_else(|| Error::Format(format!("inkling2 hf: missing tensor \"{name}\"")))?.clone();
        seen.insert(name.to_string());
        Ok(e)
    };
    let check_float_dtype = |e: &ShardEntry, name: &str| -> Result<()> {
        if !matches!(e.dtype.as_str(), "BF16" | "F16" | "F32") {
            return Err(Error::Format(format!("inkling2 hf: {name:?} expected float dtype, got {}", e.dtype)));
        }
        Ok(())
    };
    let check_float = |e: &ShardEntry, name: &str, want: &[usize]| -> Result<()> {
        check_float_dtype(e, name)?;
        if e.shape != want {
            return Err(Error::Format(format!("inkling2 hf: {name:?} has shape {:?}, expected {want:?}", e.shape)));
        }
        Ok(())
    };
    let check_query = |e: &ShardEntry, name: &str, q_cnt: usize| -> Result<()> {
        check_float_dtype(e, name)?;
        let ok = (q_cnt == 1 && (e.shape == [d] || e.shape == [1, d])) || e.shape == [q_cnt, d];
        if !ok {
            return Err(Error::Format(format!("inkling2 hf: query {name:?} has shape {:?}, expected [{q_cnt}, {d}]", e.shape)));
        }
        Ok(())
    };
    let check_sconv = |e: &ShardEntry, name: &str, ch: usize| -> Result<()> {
        check_float_dtype(e, name)?;
        if !(e.shape == [ch, 1, k_conv] || e.shape == [ch, k_conv]) {
            return Err(Error::Format(format!("inkling2 hf: shortconv {name:?} has shape {:?}, expected [{ch}, 1, {k_conv}] or [{ch}, {k_conv}]", e.shape)));
        }
        Ok(())
    };
    let mut push = |hf_name: String, name: String, dims: Vec<usize>, src_dtype: String, ty: GgmlType, src: InkSource| {
        planned.push(PlannedTensor { hf_name, name, dims, src_dtype, ty });
        sources.push(src);
    };

    let e_emb = need(&index, &mut seen, &embed_name)?;
    check_float(&e_emb, &embed_name, &[cfg.vocab_size, d])?;
    push(embed_name.clone(), "token_embd.weight".into(), vec![d, cfg.vocab_size], e_emb.dtype.clone(), opts.outtype, InkSource::Direct(e_emb));

    for (hf_s, gg_s) in [("embed_norm.weight", "token_embd_norm.weight"), ("norm.weight", "output_norm.weight")] {
        let nm = format!("{prefix}{hf_s}");
        let e = need(&index, &mut seen, &nm)?;
        check_float(&e, &nm, &[d])?;
        push(nm, gg_s.into(), vec![d], e.dtype.clone(), GgmlType::F32, InkSource::Direct(e));
    }

    let oq_name = format!("{prefix}attn_res.output_query");
    let e_oq = need(&index, &mut seen, &oq_name)?;
    check_query(&e_oq, &oq_name, 1)?;
    push(oq_name, "output_res_query.weight".into(), vec![d], e_oq.dtype.clone(), GgmlType::F32, InkSource::Direct(e_oq));

    let unembed_name = format!("{prefix}unembed.weight");
    if index.contains_key(&unembed_name) {
        let e_out = need(&index, &mut seen, &unembed_name)?;
        check_float(&e_out, &unembed_name, &[cfg.vocab_size, d])?;
        push(unembed_name, "output.weight".into(), vec![d, cfg.vocab_size], e_out.dtype.clone(), opts.outtype, InkSource::Direct(e_out));
    }

    for i in 0..cfg.num_layers {
        let lp = format!("{prefix}layers.{i}");
        let gp = |s: &str| format!("blk.{i}.{s}");
        let is_swa = ic.is_swa[i];
        let e_layer = if is_swa { ic.sliding_window } else { ic.relative_extent };

        for (hf_s, gg_s, out_f, in_f, ty) in [
            ("attn.wq_du.weight", "attn_q.weight", q_dim, d, opts.outtype),
            ("attn.wk_dv.weight", "attn_k.weight", kv_dim, d, opts.outtype),
            ("attn.wv_dv.weight", "attn_v.weight", kv_dim, d, opts.outtype),
            ("attn.wo_ud.weight", "attn_output.weight", d, q_dim, opts.outtype),
            ("attn.gate_attn.weight", "attn_gate.weight", q_dim, d, opts.outtype),
            ("attn.wr_du.weight", "attn_rel.weight", rel_dim, d, opts.outtype),
            ("attn.attn_sink_proj.weight", "attn_sink_proj.weight", h, d, opts.outtype),
            ("attn.q_l2_clip.scale", "attn_q_clip.weight", h, hd, GgmlType::F32),
            ("attn.rel_l2_clip.scale", "attn_rel_clip.weight", h, ic.relative_length, GgmlType::F32),
        ] {
            let hn = format!("{lp}.{hf_s}");
            let e = need(&index, &mut seen, &hn)?;
            check_float(&e, &hn, &[out_f, in_f])?;
            push(hn, gp(gg_s), vec![in_f, out_f], e.dtype.clone(), ty, InkSource::Direct(e));
        }

        let rel_n = format!("{lp}.attn.rel_logits_proj.proj");
        let e_rel = need(&index, &mut seen, &rel_n)?;
        check_float(&e_rel, &rel_n, &[ic.relative_length, e_layer])?;
        push(
            rel_n,
            gp("attn_rel_bias.weight"),
            vec![ic.relative_length, e_layer],
            e_rel.dtype.clone(),
            GgmlType::F32,
            InkSource::Transpose2D { entry: e_rel, rows: ic.relative_length, cols: e_layer },
        );

        if is_swa {
            let an = format!("{lp}.attn_norm.weight");
            let e_an = need(&index, &mut seen, &an)?;
            check_float(&e_an, &an, &[d])?;
            push(an, gp("attn_norm.weight"), vec![d], e_an.dtype.clone(), GgmlType::F32, InkSource::Direct(e_an));
            for (hf_s, gg_s) in [("attn.k_sconv.weight", "attn_k_conv.weight"), ("attn.v_sconv.weight", "attn_v_conv.weight")] {
                let cn = format!("{lp}.{hf_s}");
                let e_c = need(&index, &mut seen, &cn)?;
                check_sconv(&e_c, &cn, kv_dim)?;
                push(cn, gp(gg_s), vec![k_conv, kv_dim], e_c.dtype.clone(), GgmlType::F32, InkSource::Direct(e_c));
            }
        } else {
            for (hf_s, gg_s) in [
                ("q_input_norm.weight", "attn_q_inp_norm.weight"),
                ("k_input_norm.weight", "attn_k_inp_norm.weight"),
                ("v_input_norm.weight", "attn_v_inp_norm.weight"),
            ] {
                let nn = format!("{lp}.{hf_s}");
                let e_n = need(&index, &mut seen, &nn)?;
                check_float(&e_n, &nn, &[d])?;
                push(nn, gp(gg_s), vec![d], e_n.dtype.clone(), GgmlType::F32, InkSource::Direct(e_n));
            }
            for (hf_s, gg_s) in [("attn.k_sconv.weight_proj", "attn_k_conv_proj.weight"), ("attn.v_sconv.weight_proj", "attn_v_conv_proj.weight")] {
                let pn = format!("{lp}.{hf_s}");
                let e_p = need(&index, &mut seen, &pn)?;
                check_float(&e_p, &pn, &[k_conv * hkv, d])?;
                push(pn, gp(gg_s), vec![d, k_conv * hkv], e_p.dtype.clone(), opts.outtype, InkSource::Direct(e_p));
            }
            for (hf_s, gg_s) in [("attn.k_sconv.static_w", "attn_k_conv.weight"), ("attn.v_sconv.static_w", "attn_v_conv.weight")] {
                let sn = format!("{lp}.{hf_s}");
                let e_s = need(&index, &mut seen, &sn)?;
                check_float(&e_s, &sn, &[k_conv, kv_dim])?;
                push(
                    sn,
                    gp(gg_s),
                    vec![k_conv, kv_dim],
                    e_s.dtype.clone(),
                    GgmlType::F32,
                    InkSource::SconvStaticRev { entry: e_s, ch: kv_dim, k_conv },
                );
            }
        }

        for (hf_s, gg_s) in [("attn_sconv.weight", "attn_post_conv.weight"), ("mlp_sconv.weight", "ffn_post_conv.weight")] {
            let cn = format!("{lp}.{hf_s}");
            let e_c = need(&index, &mut seen, &cn)?;
            check_sconv(&e_c, &cn, d)?;
            push(cn, gp(gg_s), vec![k_conv, d], e_c.dtype.clone(), GgmlType::F32, InkSource::Direct(e_c));
        }

        if i > 0 {
            let q_cnt = if is_swa { 1 } else { 3 };
            let aq_n = format!("{prefix}attn_res.attn_queries.{}", i - 1);
            let e_aq = need(&index, &mut seen, &aq_n)?;
            check_query(&e_aq, &aq_n, q_cnt)?;
            let dims = if q_cnt == 1 { vec![d] } else { vec![d, q_cnt] };
            push(aq_n, gp("attn_res_query.weight"), dims, e_aq.dtype.clone(), GgmlType::F32, InkSource::Direct(e_aq));
        }
        let mq_n = format!("{prefix}attn_res.mlp_queries.{i}");
        let e_mq = need(&index, &mut seen, &mq_n)?;
        check_query(&e_mq, &mq_n, 1)?;
        push(mq_n, gp("ffn_res_query.weight"), vec![d], e_mq.dtype.clone(), GgmlType::F32, InkSource::Direct(e_mq));

        let fn_n = format!("{lp}.mlp_norm.weight");
        let e_fn = need(&index, &mut seen, &fn_n)?;
        check_float(&e_fn, &fn_n, &[d])?;
        push(fn_n, gp("ffn_norm.weight"), vec![d], e_fn.dtype.clone(), GgmlType::F32, InkSource::Direct(e_fn));

        let rg_n = format!("{lp}.mlp.gate.weight");
        let e_rg = need(&index, &mut seen, &rg_n)?;
        check_float(&e_rg, &rg_n, &[n_exp, d])?;
        push(rg_n, gp("ffn_gate_inp.weight"), vec![d, n_exp], e_rg.dtype.clone(), GgmlType::F32, InkSource::Direct(e_rg));

        let rb_n = format!("{lp}.mlp.gate.bias");
        if index.contains_key(&rb_n) {
            let e_rb = need(&index, &mut seen, &rb_n)?;
            check_float(&e_rb, &rb_n, &[n_exp])?;
            push(rb_n, gp("exp_probs_b.bias"), vec![n_exp], e_rb.dtype.clone(), GgmlType::F32, InkSource::Direct(e_rb));
        }

        for (hf_s, gg_s, n_rows, k_cols, is_w13) in [
            ("mlp.experts.w13_weight", "ffn_gate_up_exps.weight", 2 * im, d, true),
            ("mlp.experts.w2_weight", "ffn_down_exps.weight", d, im, false),
        ] {
            let wn = format!("{lp}.{hf_s}");
            let (src_dt, src) = plan_expert(&index, &mut seen, &wn, n_exp, n_rows, k_cols, is_w13, quant_map)?;
            push(wn, gp(gg_s), vec![k_cols, n_rows, n_exp], src_dt, opts.outtype, src);
        }
    }

    if let Some(lc) = &ic.loop_cfg {
        let core_len = lc.core_end - lc.core_start;
        let qm_n = format!("{prefix}middle_cycle_cross_pass_queries");
        let qkv_n = format!("{prefix}middle_cycle_cross_pass_kv_queries");
        let e_qm = need(&index, &mut seen, &qm_n)?;
        let e_qkv = need(&index, &mut seen, &qkv_n)?;
        check_float(&e_qm, &qm_n, &[2 * core_len, d])?;
        check_float(&e_qkv, &qkv_n, &[2 * core_len, d])?;
        for idx in 0..core_len {
            let ip = lc.core_start + idx;
            let gp = |s: &str| format!("blk.{ip}.{s}");
            push(
                qm_n.clone(),
                gp("loop_msg_query.weight"),
                vec![d, 4],
                e_qm.dtype.clone(),
                GgmlType::F32,
                InkSource::LoopMsgQuery { q_main: e_qm.clone(), q_kv: e_qkv.clone(), idx, d },
            );
            for (gnm, hnm) in [("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")] {
                let cp = format!("{prefix}layers.{ip}.controllers.{hnm}");
                for (hf_s, gg_s, out_f, in_f) in [
                    ("down_weight", format!("loop_{gnm}_ctrl_down.weight"), lc.gate_rank, 2 * d),
                    ("gain_weight", format!("loop_{gnm}_ctrl_gain.weight"), d, lc.gate_rank),
                    ("forget_weight", format!("loop_{gnm}_ctrl_forget.weight"), d, lc.gate_rank),
                ] {
                    let hn = format!("{cp}.{hf_s}");
                    let e = need(&index, &mut seen, &hn)?;
                    check_float(&e, &hn, &[out_f, in_f])?;
                    push(hn, gp(&gg_s), vec![in_f, out_f], e.dtype.clone(), opts.outtype, InkSource::Direct(e));
                }
            }
        }
    }

    let mut all_names: Vec<&String> = index.keys().collect();
    all_names.sort_unstable();
    for name in all_names {
        if !seen.contains(name.as_str()) && !name.starts_with("model.visual.") && !name.starts_with("mtp.") {
            let dtype = index[name].dtype.as_str();
            return Err(Error::Unsupported(format!("inkling2 hf: unexpected tensor \"{name}\" ({dtype:?})")));
        }
    }
    Ok((planned, sources))
}

#[allow(clippy::too_many_arguments)]
fn plan_expert(
    index: &HashMap<String, ShardEntry>,
    seen: &mut HashSet<String>,
    name: &str,
    e: usize,
    n: usize,
    k: usize,
    is_w13: bool,
    quant_map: &HashMap<String, HfQuantSpec>,
) -> Result<(String, InkSource)> {
    let w_ent = index
        .get(name)
        .ok_or_else(|| Error::Format(format!("inkling2 hf: missing tensor \"{name}\"")))?
        .clone();
    let spec = match quant_map.get(name).copied() {
        Some(s) => s,
        None => match w_ent.dtype.as_str() {
            "U8" => HfQuantSpec::Nvfp4,
            "F8_E4M3" => HfQuantSpec::Mxfp8,
            "BF16" | "F16" | "F32" => HfQuantSpec::Float,
            other => {
                return Err(Error::Unsupported(format!("inkling2 hf: unsupported quant \"{other}\" for \"{name}\"")));
            }
        },
    };
    seen.insert(name.to_string());
    match spec {
        HfQuantSpec::Nvfp4 => {
            let scale_name = format!("{name}_scale");
            let amax_name = format!("{name}_amax");
            let denom_name = format!("{name}_outer_scale_denominator");
            let scale = index.get(&scale_name).ok_or_else(|| Error::Format(format!("inkling2 hf: missing companion quant tensor \"{scale_name}\"")))?.clone();
            let amax = index.get(&amax_name).ok_or_else(|| Error::Format(format!("inkling2 hf: missing companion quant tensor \"{amax_name}\"")))?.clone();
            let denom = index.get(&denom_name).ok_or_else(|| Error::Format(format!("inkling2 hf: missing companion quant tensor \"{denom_name}\"")))?.clone();
            if k == 0 || !k.is_multiple_of(64) || w_ent.dtype != "U8" || w_ent.shape != [e, n, k / 2] {
                return Err(Error::Format(format!("inkling2 hf: NVFP4 {name:?} invalid shape {:?} or dtype {}", w_ent.shape, w_ent.dtype)));
            }
            if scale.dtype != "F8_E4M3" || scale.shape != [e, n, k / 16] {
                return Err(Error::Format(format!("inkling2 hf: NVFP4 scale {scale_name:?} invalid shape {:?} or dtype {}", scale.shape, scale.dtype)));
            }
            if amax.dtype != "F32" || !(amax.shape == [e] || amax.shape == [1]) {
                return Err(Error::Format(format!("inkling2 hf: NVFP4 scale {amax_name:?} non-finite or <=0 (bad shape {:?})", amax.shape)));
            }
            if denom.dtype != "F32" || !(denom.shape == [1] || denom.shape == [e]) {
                return Err(Error::Format(format!("inkling2 hf: NVFP4 scale {denom_name:?} non-finite or <=0 (bad shape {:?})", denom.shape)));
            }
            seen.insert(scale_name.clone());
            seen.insert(amax_name.clone());
            seen.insert(denom_name.clone());
            Ok((w_ent.dtype.clone(), InkSource::Nvfp4Experts {
                weight: w_ent, scale, amax, denom, e, n, k, is_w13, scale_name, amax_name, denom_name,
            }))
        }
        HfQuantSpec::Mxfp8 => {
            let scale_name = format!("{name}_scale");
            let scale = index.get(&scale_name).ok_or_else(|| Error::Format(format!("inkling2 hf: missing companion quant tensor \"{scale_name}\"")))?.clone();
            if w_ent.dtype != "F8_E4M3" || w_ent.shape != [e, n, k] {
                return Err(Error::Format(format!("inkling2 hf: MXFP8 {name:?} invalid shape {:?} or dtype {}", w_ent.shape, w_ent.dtype)));
            }
            let row_div = validate_mxfp8_scale_shape(name, &scale.dtype, &scale.shape, e, n, k)?;
            seen.insert(scale_name);
            Ok((w_ent.dtype.clone(), InkSource::Mxfp8Experts {
                weight: w_ent, scale, e, n, k, row_div, is_w13, weight_name: name.to_string(),
            }))
        }
        HfQuantSpec::Float => {
            if !matches!(w_ent.dtype.as_str(), "BF16" | "F16" | "F32") || w_ent.shape != [e, n, k] {
                return Err(Error::Format(format!("inkling2 hf: {name:?} invalid float expert shape {:?} or dtype {}", w_ent.shape, w_ent.dtype)));
            }
            Ok((w_ent.dtype.clone(), InkSource::FloatExperts { entry: w_ent, e, n, k, is_w13 }))
        }
    }
}

fn build_metadata(
    dir: &Path,
    raw_cfg: &Json,
    cfg: &Config,
    ic: &Inkling2Config,
    ctx_len: usize,
    opts: &ConvertOptions,
    planned: &[PlannedTensor],
) -> Result<Vec<(String, Value)>> {
    let arch = if ic.loop_cfg.is_some() { "inkling2_loop" } else { "inkling2" };
    let k = |s: &str| format!("{arch}.{s}");
    let moe = cfg.moe.as_ref().ok_or_else(|| Error::Internal("missing MoE config".into()))?;
    let total: u64 = planned.iter().map(|t| t.dims.iter().product::<usize>() as u64).sum();

    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.type".into(), Value::String("model".into())),
    ];
    md.extend(sampling_metadata(dir)?);
    md.extend(metadata::name_metadata(dir, raw_cfg, opts.name.as_deref(), total)?);

    md.push((k("block_count"), Value::U32(cfg.num_layers as u32)));
    md.push((k("context_length"), Value::U32(ctx_len as u32)));
    md.push((k("embedding_length"), Value::U32(cfg.hidden_size as u32)));
    md.push((k("feed_forward_length"), Value::U32(moe.moe_intermediate_size as u32)));
    md.push((k("attention.head_count"), Value::U32(cfg.num_heads as u32)));
    md.push((k("attention.head_count_kv"), Value::U32(cfg.num_kv_heads as u32)));
    md.push((k("attention.key_length"), Value::U32(cfg.head_dim as u32)));
    md.push((k("attention.value_length"), Value::U32(cfg.head_dim as u32)));
    md.push((k("attention.key_length_swa"), Value::U32(cfg.head_dim as u32)));
    md.push((k("attention.value_length_swa"), Value::U32(cfg.head_dim as u32)));
    md.push((k("attention.layer_norm_rms_epsilon"), Value::F32(cfg.rms_norm_eps)));
    md.push((k("rope.dimension_count"), Value::U32(0)));
    md.push((k("vocab_size"), Value::U32(cfg.vocab_size as u32)));
    md.push((k("vocab_size_unpadded"), Value::U32(ic.vocab_size_unpadded as u32)));
    md.push((k("attention.sliding_window"), Value::U32(ic.sliding_window as u32)));
    md.push((k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(ic.is_swa.clone()))));
    md.push((k("attention.relative_length"), Value::U32(ic.relative_length as u32)));
    md.push((k("attention.relative_extent"), Value::U32(ic.relative_extent as u32)));
    md.push((k("attention.qk_clip"), Value::F32(ic.qk_clip)));
    md.push((k("attention.relative_clip"), Value::F32(ic.relative_clip)));
    md.push((k("attention.log_scale_floor"), Value::U32(ic.log_scale_floor)));
    md.push((k("attention.log_scale_alpha"), Value::F32(ic.log_scale_alpha)));
    md.push((k("shortconv.l_cache"), Value::U32(ic.shortconv_l_cache as u32)));
    md.push((k("attn_res.block_size"), Value::U32(ic.attn_res_block_size as u32)));
    md.push((k("activation.situ_beta"), Value::F32(ic.situ_beta)));
    md.push((k("activation.situ_linear_beta"), Value::F32(ic.situ_linear_beta)));
    md.push((k("expert_count"), Value::U32(moe.num_experts as u32)));
    md.push((k("expert_used_count"), Value::U32(moe.num_experts_per_tok as u32)));
    md.push((k("expert_feed_forward_length"), Value::U32(moe.moe_intermediate_size as u32)));
    md.push((k("expert_weights_scale"), Value::F32(ic.route_scale)));
    md.push((k("final_logit_softcapping"), Value::F32(ic.final_logit_softcapping)));
    if let Some(lc) = &ic.loop_cfg {
        md.push((k("loop.start"), Value::U32(lc.core_start as u32)));
        md.push((k("loop.end"), Value::U32(lc.core_end as u32)));
        md.push((k("loop.count"), Value::U32(lc.num_passes as u32)));
        md.push((k("loop.gate_rank"), Value::U32(lc.gate_rank as u32)));
        md.push((k("loop.varying"), Value::Bool(false)));
    }
    md.push(("general.file_type".into(), Value::U32(match opts.outtype {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        _ => 32,
    })));
    md.push(("general.quantization_version".into(), Value::U32(2)));
    let pre = opts.pre_tokenizer.as_deref().or(Some("inkling2"));
    if dir.join("tokenizer.json").is_file() {
        md.extend(super::tokenizer::tokenizer_metadata(dir, HfArch::Inkling2, ic.vocab_size_unpadded, raw_cfg, pre)?);
    }
    Ok(md)
}
