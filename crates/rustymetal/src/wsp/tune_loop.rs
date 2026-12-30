//! Streaming Exact loop-scale selection and checkpoint publication.

use super::atomic_io::{check_write_destination, read_bounded_file, write_atomic_file};
use super::discover_format::DiscoverRegion;
use super::discover_pass::load_loop_gates_unmapped;
use super::edit_bundle::io::{
    check_distinct_dirs, config_weight_block_size, validate_publish_target,
};
use super::identity::MAX_W0_CONFIG_BYTES;
use super::lowrank_mount::transpose_in_by_r;
use super::prelude::{
    PreludeModelSpec, load_prelude_from_fd, open_prelude, validate_prelude_header,
};
use super::prelude_glm5::{is_glm_loop_config, parse_glm_loop_cfg};
use super::tune_loop_checkpoint::ScoredCheckpoint;
use super::tune_loop_inputs::{Target, plan, validate_edits, validate_mtp};
use super::tune_loop_pass::{Overlay, Pass};
use super::tune_loop_quant::Format;
use super::tune_loop_trace::TuneTrace;
use super::{
    EditBundle, EditRegionScale, PatchEditBundleOpts, ShardCatalog, StreamRing, StreamRingConfig,
    W0Identity, format_patch_report_json,
};
use crate::glm5::loop_core::{Glm5LoopConfig, exec_schedule};
use crate::json::{self, Json};
use crate::lora::LoraLayer;
use crate::nn::{Embedding, Linear, RmsNorm};
use crate::{Array, Device, Dtype, Error, Result};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const REPORT_NAME: &str = "tune_loop_report.json";
const NO_WINNER: &str = "wsp tune-loop: no candidate passed all acceptance guards";

#[derive(Clone, Debug)]
pub struct TuneLoopOpts {
    pub model_dir: PathBuf,
    pub x0_path: PathBuf,
    pub edits_path: PathBuf,
    pub out_dir: PathBuf,
    pub loop_scales: Vec<f32>,
    pub coda_scales: Vec<f32>,
    pub mtp_scales: Vec<f32>,
    pub max_kl: f64,
    pub max_router_d_js: f64,
    pub min_p05_snr_db: f64,
    pub export_shards: bool,
    pub copy_shards: bool,
    pub device: Device,
    pub skip_preflight: bool,
    pub trace_peak_mem: bool,
}

impl Default for TuneLoopOpts {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::new(),
            x0_path: PathBuf::new(),
            edits_path: PathBuf::new(),
            out_dir: PathBuf::new(),
            loop_scales: vec![0.25, 0.5, 0.75, 1.0],
            coda_scales: vec![0.5, 1.0],
            mtp_scales: vec![0.0, 0.5, 1.0],
            max_kl: 0.08,
            max_router_d_js: super::guards::DEFAULT_MAX_ROUTER_D_JS_NATS,
            min_p05_snr_db: 10.0,
            export_shards: false,
            copy_shards: false,
            device: Device::Gpu,
            skip_preflight: false,
            trace_peak_mem: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuneLoopCandidate {
    pub scales: [f32; 3],
    pub kl_nats: f64,
    pub router_d_js_nats: f64,
    pub min_p05_snr_db: f64,
    pub passed: bool,
}

impl TuneLoopCandidate {
    fn compare(&self, other: &Self) -> Ordering {
        let sum = |s: [f32; 3]| s.into_iter().map(f64::from).sum::<f64>();
        sum(self.scales)
            .total_cmp(&sum(other.scales))
            .then_with(|| other.kl_nats.total_cmp(&self.kl_nats))
            .then_with(|| other.router_d_js_nats.total_cmp(&self.router_d_js_nats))
            .then_with(|| self.min_p05_snr_db.total_cmp(&other.min_p05_snr_db))
            .then_with(|| {
                other
                    .scales
                    .iter()
                    .zip(&self.scales)
                    .map(|(a, b)| a.total_cmp(b))
                    .find(|o| *o != Ordering::Equal)
                    .unwrap_or(Ordering::Equal)
            })
    }

    fn json(&self) -> Json {
        let num = |v: f64| Json::from_f64(v).unwrap_or(Json::Null);
        Json::Object(vec![
            ("loop_scale".into(), num(f64::from(self.scales[0]))),
            ("coda_scale".into(), num(f64::from(self.scales[1]))),
            ("mtp_scale".into(), num(f64::from(self.scales[2]))),
            ("kl_nats".into(), num(self.kl_nats)),
            ("router_d_js_nats".into(), num(self.router_d_js_nats)),
            ("min_p05_snr_db".into(), num(self.min_p05_snr_db)),
            (
                "min_p05_snr_db_unbounded".into(),
                Json::Bool(self.min_p05_snr_db == f64::INFINITY),
            ),
            ("passed".into(), Json::Bool(self.passed)),
        ])
    }
}

#[derive(Debug)]
pub struct TuneLoopReport {
    pub winner: Option<TuneLoopCandidate>,
    pub candidates: Vec<TuneLoopCandidate>,
    pub peak_kv_banks: usize,
}

impl TuneLoopReport {
    fn serialize(&self, opts: &TuneLoopOpts, w0: &str) -> Vec<u8> {
        let mut out = Json::Object(vec![
            ("schema_version".into(), Json::from_u64(1)),
            ("exec_mode".into(), Json::String("exact".into())),
            ("w0_sha256".into(), Json::String(w0.into())),
            (
                "max_kl".into(),
                Json::from_f64(opts.max_kl).unwrap_or(Json::Null),
            ),
            (
                "max_router_d_js".into(),
                Json::from_f64(opts.max_router_d_js).unwrap_or(Json::Null),
            ),
            (
                "min_p05_snr_db".into(),
                Json::from_f64(opts.min_p05_snr_db).unwrap_or(Json::Null),
            ),
            (
                "peak_kv_banks".into(),
                Json::from_u64(self.peak_kv_banks as u64),
            ),
            (
                "winner".into(),
                self.winner.map_or(Json::Null, |w| w.json()),
            ),
            (
                "candidates".into(),
                Json::Array(
                    self.candidates
                        .iter()
                        .map(TuneLoopCandidate::json)
                        .collect(),
                ),
            ),
        ])
        .to_json();
        out.push('\n');
        out.into_bytes()
    }
}

fn grid(opts: &TuneLoopOpts) -> Result<[Vec<f32>; 3]> {
    let mut axes = [&opts.loop_scales, &opts.coda_scales, &opts.mtp_scales].map(|v| v.clone());
    for axis in &mut axes {
        if axis.is_empty() || axis.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidArgument(
                "wsp tune-loop: invalid scale grid".into(),
            ));
        }
        for x in axis.iter_mut() {
            if *x == 0.0 {
                *x = 0.0;
            }
        }
        axis.sort_by(f32::total_cmp);
        axis.dedup();
    }
    Ok(axes)
}

pub fn run_streaming_tune_loop(opts: &TuneLoopOpts) -> Result<TuneLoopReport> {
    run_streaming_tune_loop_observed(opts, |_, _, _| Ok(()))
}

/// Inspect aligned non-padding Exact logits after each streamed arm.
/// The first callback is the unedited baseline and has no scale tuple.
#[doc(hidden)]
pub fn run_streaming_tune_loop_observed(
    opts: &TuneLoopOpts,
    observe: impl FnMut(Option<[f32; 3]>, &[f32], &[f32]) -> Result<()>,
) -> Result<TuneLoopReport> {
    run_streaming_tune_loop_with_hooks(opts, observe, |_| Ok(()))
}

#[doc(hidden)]
pub fn run_streaming_tune_loop_with_hooks(
    opts: &TuneLoopOpts,
    mut observe: impl FnMut(Option<[f32; 3]>, &[f32], &[f32]) -> Result<()>,
    on_stage_event: impl FnMut(&str) -> Result<()>,
) -> Result<TuneLoopReport> {
    let axes = grid(opts)?;
    if [opts.max_kl, opts.max_router_d_js, opts.min_p05_snr_db]
        .iter()
        .any(|&x| !x.is_finite() || x < 0.0)
    {
        return Err(Error::InvalidArgument(
            "wsp tune-loop: invalid acceptance threshold".into(),
        ));
    }
    if opts.copy_shards && !opts.export_shards {
        return Err(Error::InvalidArgument(
            "wsp tune-loop: --copy-shards requires --export-shards".into(),
        ));
    }
    let (source, output) = check_distinct_dirs(&opts.model_dir, &opts.out_dir)?;
    if output.starts_with(&source) {
        return Err(Error::InvalidArgument(
            "wsp tune-loop: output directory is inside model directory".into(),
        ));
    }
    if opts.export_shards {
        validate_publish_target(&opts.out_dir, &opts.out_dir)?;
        if opts.out_dir.symlink_metadata().is_ok() {
            return Err(Error::InvalidArgument(format!(
                "refusing to overwrite existing out_dir: {}",
                opts.out_dir.display()
            )));
        }
    }
    let report_path = output.join(REPORT_NAME);
    let inputs = [&*opts.model_dir, &*opts.x0_path, &*opts.edits_path];
    check_write_destination(&report_path, &inputs)?;
    let tracer = opts.trace_peak_mem.then(|| {
        crate::alloc::clear_cache();
        TuneTrace::start()
    });
    let scored = evaluate(
        opts,
        axes,
        &source,
        tracer.as_ref().map(TuneTrace::sampler),
        &mut observe,
    );
    if opts.export_shards || tracer.is_some() {
        crate::alloc::clear_cache();
    }
    if let Some(tracer) = tracer {
        tracer.finish();
    }
    let (report, bundle, w0, loop_layers, stamp) = scored?;
    stamp.verify_descriptors(&source)?;
    stamp.verify_paths(&source)?;
    let report_bytes = report.serialize(opts, &w0);
    if opts.export_shards {
        let winner = report
            .winner
            .ok_or_else(|| Error::InvalidArgument(NO_WINNER.into()))?;
        let [loop_scale, coda_scale, mtp_scale] = winner.scales.map(f64::from);
        let patch = PatchEditBundleOpts {
            copy_shards: opts.copy_shards,
            region_scale: EditRegionScale {
                default_scale: 0.0,
                loop_layers: Some(loop_layers),
                loop_scale,
                coda_scale,
                mtp_scale,
            },
            ..Default::default()
        };
        patch.patch_checkpoint(
            &source,
            &bundle,
            &output,
            Some(&stamp),
            |patch_report| {
                Ok(vec![
                    (REPORT_NAME.into(), report_bytes),
                    (
                        "wsp_patch_report.json".into(),
                        format_patch_report_json(
                            &opts.model_dir,
                            &opts.edits_path,
                            &opts.out_dir,
                            patch_report,
                        )
                        .into_bytes(),
                    ),
                ])
            },
            on_stage_event,
        )?;
    } else {
        std::fs::create_dir_all(&output)
            .map_err(|e| Error::Io(format!("{}: {e}", output.display())))?;
        write_atomic_file(&report_path, "tune-loop", &report_bytes, &inputs)?;
    }
    if report.winner.is_none() {
        return Err(Error::InvalidArgument(NO_WINNER.into()));
    }
    Ok(report)
}

type Evaluation = (
    TuneLoopReport,
    EditBundle,
    String,
    std::ops::Range<usize>,
    ScoredCheckpoint,
);
type ArmObserver<'a> = dyn FnMut(Option<[f32; 3]>, &[f32], &[f32]) -> Result<()> + 'a;

fn evaluate(
    opts: &TuneLoopOpts,
    axes: [Vec<f32>; 3],
    source: &Path,
    tracer: Option<&crate::preflight::PeakMemTracer>,
    observe: &mut ArmObserver<'_>,
) -> Result<Evaluation> {
    let raw_config = read_bounded_file(&source.join("config.json"), MAX_W0_CONFIG_BYTES)?;
    let root = json::parse_bytes(&raw_config)?;
    if !is_glm_loop_config(&root) {
        return Err(Error::Unsupported(
            "wsp tune-loop: expected a glm_loop checkpoint".into(),
        ));
    }
    let stamp = ScoredCheckpoint::open(source, raw_config)?;
    let catalog = &stamp.catalog;
    let identity = W0Identity::from_catalog(&stamp.config, catalog)?;
    let text = root
        .get("text_config")
        .filter(|v| !v.is_null())
        .unwrap_or(&root);
    let vocab = text
        .get("vocab_size")
        .and_then(Json::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::Format("wsp tune-loop: invalid vocab_size".into()))?;
    let prefix = identity.decoder_prefix.clone();
    let spec = PreludeModelSpec::from_config(&root, identity);
    if spec.num_layers > catalog.names().count() {
        return Err(Error::Format(
            "wsp tune-loop: checkpoint has fewer tensors than layers".into(),
        ));
    }
    let cfg = parse_glm_loop_cfg(&root, spec.num_layers)?;
    let core = cfg.loop_start..cfg.loop_end;
    if cfg.loop_cycles != 2 || core.len() > 28 || cfg.mtp_layers > 1 {
        return Err(Error::Unsupported("wsp tune-loop: expected two loop cycles, at most 28 core layers and at most one MTP block".into()));
    }
    let (mut file, header, meta) = open_prelude(&opts.x0_path)?;
    if meta.w0_sha256 != spec.w0_sha256 {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: W0 digest mismatch (prelude {}, loaded model {})",
            meta.w0_sha256, spec.w0_sha256
        )));
    }
    if meta.slot != cfg.loop_start {
        return Err(Error::InvalidArgument(format!(
            "wsp tune-loop: prelude slot {} must equal loop_start {}",
            meta.slot, cfg.loop_start
        )));
    }
    if meta.seq_len > cfg.loop_swa_window {
        return Err(Error::InvalidArgument(format!(
            "wsp tune-loop: prelude seq_len {} exceeds loop_swa_window {}",
            meta.seq_len, cfg.loop_swa_window
        )));
    }
    validate_prelude_header(&meta, &header, &spec)?;
    let tokenizer = &stamp.tokenizer_digest;
    if &meta.tokenizer_sha256 != tokenizer {
        return Err(Error::InvalidArgument(
            "wsp tune-loop: tokenizer digest mismatch (--x0)".into(),
        ));
    }
    let mtp_prefix = format!("{prefix}layers.{}", spec.num_layers);
    let has_mtp = catalog.contains(&format!("{mtp_prefix}.enorm.weight"));
    if cfg.mtp_layers != 0 && !has_mtp {
        return Err(Error::Format(format!(
            "wsp tune-loop: missing configured MTP block {mtp_prefix}"
        )));
    }
    if has_mtp {
        validate_mtp(catalog, &cfg, &mtp_prefix)?;
    }
    let (targets, bundle) = validate_edits(
        catalog, &prefix, &root, &cfg, &spec, has_mtp, opts, tokenizer,
    )?;
    if meta.seq_len < 2 && targets.iter().any(|t| t.region == DiscoverRegion::Mtp78) {
        return Err(Error::InvalidArgument(
            "wsp tune-loop: MTP edit targets require a prelude seq_len of at least 2".into(),
        ));
    }
    let grid_len = axes[0]
        .len()
        .checked_mul(axes[1].len())
        .and_then(|n| n.checked_mul(axes[2].len()))
        .ok_or_else(|| {
            Error::InvalidArgument("wsp tune-loop: scale grid cardinality overflow".into())
        })?;
    let prelude_file_bytes = file
        .metadata()
        .map_err(|e| Error::Io(format!("{}: {e}", opts.x0_path.display())))?
        .len();
    let lc = Glm5LoopConfig {
        loop_start: cfg.loop_start,
        loop_end: cfg.loop_end,
        loop_cycles: cfg.loop_cycles,
        loop_swa_window: cfg.loop_swa_window,
        loop_gate_norm_cast_bf16: cfg.loop_gate_norm_cast_bf16,
    };
    let schedule = exec_schedule(spec.num_layers, Some(&lc));
    let steps = &schedule[cfg.loop_start..];
    let physical = (cfg.loop_start..spec.num_layers)
        .map(|i| plan(catalog, &cfg, &prefix, i, false))
        .collect::<Result<Vec<_>>>()?;
    let mut plans: Vec<_> = steps
        .iter()
        .map(|st| physical[st.phys_layer - cfg.loop_start].clone())
        .collect();
    let use_mtp = has_mtp && meta.seq_len > 1;
    if use_mtp {
        plans.push(plan(catalog, &cfg, &prefix, spec.num_layers, true)?);
    }
    let embed_name = format!("{prefix}embed_tokens.weight");
    let head_name = [
        String::from("lm_head.weight"),
        format!("{prefix}lm_head.weight"),
        embed_name.clone(),
    ]
    .into_iter()
    .find(|name| catalog.contains(name))
    .ok_or_else(|| Error::Format("wsp tune-loop: missing LM head".into()))?;
    let norm_name = format!("{prefix}norm.weight");
    for (name, shape) in [
        (head_name.as_str(), vec![vocab, cfg.hidden]),
        (norm_name.as_str(), vec![cfg.hidden]),
        (embed_name.as_str(), vec![vocab, cfg.hidden]),
    ] {
        if !catalog.get(name).is_some_and(|t| {
            t.info.shape == shape
                && matches!(t.info.rustymetal_dtype(), Some(Dtype::BF16 | Dtype::F16 | Dtype::F32))
        }) {
            return Err(Error::Format(format!(
                "wsp tune-loop: missing or incompatible tensor {name:?}"
            )));
        }
    }
    let mut ring_config = StreamRingConfig::new(
        opts.device,
        plans.iter().map(|p| p.total_bytes).max().unwrap_or(1),
    );
    ring_config.skip_preflight = opts.skip_preflight;
    let (resident, activation) = super::tune_loop_budget::estimate(
        &meta,
        &cfg,
        catalog,
        &plans,
        vocab,
        prelude_file_bytes,
        &bundle,
        use_mtp,
        grid_len,
        [&head_name, &embed_name, &norm_name],
    );
    ring_config.extra_resident_bytes = resident;
    ring_config.activation_bytes = activation;
    StreamRing::check_config(&ring_config)?;
    let mut candidates = Vec::new();
    candidates.try_reserve_exact(grid_len).map_err(|e| {
        Error::InvalidArgument(format!(
            "wsp tune-loop: cannot reserve {grid_len} scale grid candidates: {e}"
        ))
    })?;
    let prelude = load_prelude_from_fd(&opts.x0_path, &mut file, header, meta, &spec, opts.device)?;
    let token_ids = prelude.token_ids.to_bits()?;
    if token_ids.iter().any(|&id| id as usize >= vocab)
        || !prelude.seq_lens.to_bits()?.iter().any(|&n| n != 0)
    {
        return Err(Error::Format(
            "wsp prelude: invalid token_ids or no non-padding tokens".into(),
        ));
    }
    let gates = load_loop_gates_unmapped(catalog, cfg.loop_cycles, cfg.hidden, opts.device)?;
    let head_w = catalog.read_array_unmapped(&head_name, opts.device)?;
    let mtp_embed = if use_mtp {
        let embed = if head_name == embed_name {
            head_w.clone()
        } else {
            catalog.read_array_unmapped(&embed_name, opts.device)?
        };
        let s = prelude.meta.seq_len;
        let next: Vec<u32> = token_ids
            .chunks_exact(s)
            .flat_map(|row| &row[1..])
            .copied()
            .collect();
        let x = Embedding::device(
            Linear::Dense {
                w: embed,
                bias: None,
            },
            false,
        )
        .forward(&next, opts.device)?
        .try_reshape(&[prelude.meta.batch_size, s - 1, cfg.hidden])?;
        x.eval()?;
        Some(x)
    } else {
        None
    };
    let block = config_weight_block_size(&root, &source.join("config.json"))?;
    let mut spine = BTreeMap::new();
    for tensor in physical
        .iter()
        .chain(plans.last().filter(|_| use_mtp))
        .flat_map(|p| &p.tensors)
    {
        if tensor.info.dtype == "F8_E4M3"
            && (tensor.name.ends_with(".self_attn.o_proj.weight")
                || tensor
                    .name
                    .ends_with(".mlp.shared_experts.down_proj.weight"))
        {
            let &[m, n] = tensor.info.shape.as_slice() else {
                return Err(Error::Format(format!(
                    "wsp tune-loop: expected matrix {:?}",
                    tensor.name
                )));
            };
            spine.insert(
                tensor.name.clone(),
                Format::validate(catalog, &tensor.name, [m, n], block)?,
            );
        }
    }
    let pass = Pass {
        cfg: &cfg,
        prefix: &prefix,
        steps,
        plans: &plans,
        prelude: &prelude,
        gates: &gates,
        norm: RmsNorm {
            weight: catalog.read_array_unmapped(&norm_name, opts.device)?,
            eps: cfg.rms_eps,
            zc_raw: None,
        },
        head: Linear::Dense {
            w: head_w,
            bias: None,
        },
        mtp_embed,
        vocab,
        device: opts.device,
        spine: Arc::new(spine),
    };
    let mut ring = StreamRing::open_checked(Arc::clone(catalog), ring_config)?;
    let report = evaluate_grid(
        &pass, catalog, &mut ring, opts, axes, &targets, &bundle, candidates, tracer, observe,
    )?;
    drop(ring);
    Ok((report, bundle, spec.w0_sha256, core, stamp))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_grid(
    pass: &Pass<'_>,
    catalog: &ShardCatalog,
    ring: &mut StreamRing,
    opts: &TuneLoopOpts,
    [loops, codas, mtps]: [Vec<f32>; 3],
    targets: &[Target],
    bundle: &EditBundle,
    candidates: Vec<TuneLoopCandidate>,
    tracer: Option<&crate::preflight::PeakMemTracer>,
    observe: &mut ArmObserver<'_>,
) -> Result<TuneLoopReport> {
    let factors = targets
        .iter()
        .zip(&bundle.entries)
        .map(|(target, entry)| {
            if !target.active {
                return Ok(None);
            }
            let q: Vec<_> = entry.q_f64.iter().map(|&x| x as f32).collect();
            let p: Vec<_> = entry.p_f64.iter().map(|&x| x as f32).collect();
            let a = transpose_in_by_r(&q, entry.in_features, entry.rank);
            let a = Array::from_slice(&a, &[entry.rank, entry.in_features], opts.device)?;
            let b = Array::from_slice(&p, &[entry.out_features, entry.rank], opts.device)?;
            Ok(Some((a, b)))
        })
        .collect::<Result<Vec<_>>>()?;
    let baseline = pass.run(ring, &Overlay::new())?;
    observe(None, &baseline.trunk, &baseline.mtp)?;
    let mut report = TuneLoopReport {
        winner: None,
        candidates,
        peak_kv_banks: baseline.peak_kv_banks,
    };
    for loop_scale in loops {
        for &coda in &codas {
            for &mtp in &mtps {
                let scales = [loop_scale, coda, mtp];
                let mut overlay = Overlay::new();
                for ((target, entry), factor) in targets.iter().zip(&bundle.entries).zip(&factors) {
                    let gain = target.gain(scales);
                    if let Some((a, b)) = factor
                        && gain != 0.0
                    {
                        overlay.insert(
                            (entry.layer, entry.module),
                            LoraLayer::new(a.clone(), b.clone(), gain),
                        );
                    }
                }
                let candidate = pass.run(ring, &overlay)?;
                observe(Some(scales), &candidate.trunk, &candidate.mtp)?;
                let (kl, router_d_js, forward_ok) =
                    baseline.score(&candidate, pass.vocab, opts.max_kl, opts.max_router_d_js)?;
                report.peak_kv_banks = report.peak_kv_banks.max(candidate.peak_kv_banks);
                drop(candidate);
                drop(overlay);
                let mut snr = f64::INFINITY;
                for (target, entry) in targets.iter().zip(&bundle.entries) {
                    let p05 =
                        target
                            .format
                            .audit(catalog, &target.name, entry, target.gain(scales))?;
                    if p05.is_nan() || p05 < snr {
                        snr = p05;
                    }
                }
                let candidate = TuneLoopCandidate {
                    scales,
                    kl_nats: kl,
                    router_d_js_nats: router_d_js,
                    min_p05_snr_db: snr,
                    passed: forward_ok && snr >= opts.min_p05_snr_db,
                };
                if candidate.passed
                    && report
                        .winner
                        .is_none_or(|winner| candidate.compare(&winner).is_gt())
                {
                    report.winner = Some(candidate);
                }
                report.candidates.push(candidate);
                if let Some(tracer) = tracer {
                    tracer.sample_now();
                }
            }
        }
    }
    Ok(report)
}
