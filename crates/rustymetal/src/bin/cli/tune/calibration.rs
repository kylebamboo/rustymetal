//! Adapt the loaded decoder to the bounded checkpoint calibration protocol.

use super::runner::{LiveModelEvaluator, compute_roofline_seed};
use super::stats::EnvSnapshot;
use super::{TuneArgs, TuneConfig};
use reference::tq4::{SEAL_ROWS, SINK_ROWS, TAIL_ROWS};
use rustymetal::kvcache::topology::{KvModelTopology, KvSpanKind};
use rustymetal::kvcache::{DyadicDeltaMode, DyadicSparseConfig, KvCacheConfig, KvQuant};
use rustymetal::nn::{FeedForward, KvCache, Linear, LlamaModel, Projections};
use rustymetal::offload::cli::tq4_mode_for_model;
use rustymetal::preflight::Facts;
use rustymetal::preflight::autotune::calibrate::{
    CalibrationModel, KvProbeArm, REQUIRED_CONTEXT, SPARSE_TOP_K, ScheduleKind, ScheduleShape,
    probe_schedules,
};
use rustymetal::preflight::autotune::{
    CheckpointProfileIdentity, UnifiedProfileMode, UnifiedProfileStore, compute_checkpoint_fingerprint,
};
use rustymetal::{Array, Device, Error, ExecMode, MatmulImpl, Result, T1Thresholds};
use std::path::Path;

/// Resolve the checkpoint profile before loading model weights. Only a miss or
/// an explicit refresh constructs the live GPU evaluator.
pub(super) fn calibrate_profile(
    cfg: &TuneArgs,
    path: &Path,
    facts: &Facts,
) -> std::result::Result<(), String> {
    let mode = UnifiedProfileMode {
        exec_mode: if cfg.exact { ExecMode::Exact } else { ExecMode::Fast },
        device: if cfg.cpu { Device::Cpu } else { Device::Gpu },
        no_tune_profile: cfg.no_tune_profile,
        recalibrate: cfg.recalibrate,
    };
    let mut document_store = None;
    let resolved = UnifiedProfileStore::resolve(
        mode,
        || {
            let dir = UnifiedProfileStore::default_dir().ok_or_else(|| {
                Error::Io("tune: cannot determine profiles path (set XDG_CACHE_HOME or HOME)".into())
            })?;
            let identity = CheckpointProfileIdentity::current(facts);
            let fingerprint = compute_checkpoint_fingerprint(path, &identity)?;
            let store = UnifiedProfileStore::new(dir, fingerprint, identity);
            document_store = Some(store.clone());
            Ok(store)
        },
        || {
            EnvSnapshot::capture()
                .check_acceptable(cfg.allow_battery)
                .map_err(|reason| Error::InvalidArgument(format!("tune: aborted before start: {reason}")))?;
            let seed = compute_roofline_seed(path, facts, cfg.ctx_len, cfg.allow_battery)
                .map_err(Error::InvalidArgument)?;
            let mut initial = TuneConfig::default();
            let evaluator = LiveModelEvaluator::load(
                path,
                cfg.ctx_len,
                cfg.steps,
                cfg.profile,
                seed.watchdog_limits,
                &mut initial,
                cfg.long_ctx,
            )
            .map_err(Error::InvalidArgument)?;
            evaluator.calibrate_checkpoint(mode)?.ok_or_else(|| {
                Error::Unsupported("tune: checkpoint calibration requires Fast GPU execution".into())
            })
        },
    )
    .map_err(calibration_error)?;
    if let Some((profile, summary)) = resolved {
        eprintln!("{}", summary.format(&profile));
        if cfg.as_json && let Some(store) = document_store {
            println!("{}", store.document(&profile).map_err(calibration_error)?.to_json());
        }
    }
    Ok(())
}

pub(super) fn calibration_error(error: Error) -> String {
    match error {
        Error::Io(message) | Error::InvalidArgument(message) | Error::Unsupported(message)
            if message.starts_with("tune: ") =>
        {
            message
        }
        error => format!("tune: {error}"),
    }
}

pub(super) struct LiveCalibrationModel<'a> {
    model: &'a LlamaModel,
}

impl<'a> LiveCalibrationModel<'a> {
    pub(super) fn new(model: &'a LlamaModel) -> Self {
        Self { model }
    }
}

impl CalibrationModel for LiveCalibrationModel<'_> {
    type Cache = KvCache;

    fn is_fast_gpu(&self) -> bool {
        self.model.device == Device::Gpu && self.model.exec_mode == ExecMode::Fast
    }

    fn schedules(&self) -> Result<(T1Thresholds, Option<usize>)> {
        let mut shapes = Vec::new();
        for layer in &self.model.layers {
            if let Some(a) = layer.attn() {
                shapes.extend(projections(&a.qkv).chain([&a.o]).filter_map(linear_shape));
            }
            match &layer.mlp {
                FeedForward::Dense(mlp) => {
                    shapes.extend(
                        projections(&mlp.gate_up)
                            .chain([&mlp.down])
                            .filter_map(linear_shape),
                    );
                    if let Projections::Fused {
                        layer: Linear::Gguf { w, .. },
                        sizes,
                    } = &mlp.gate_up
                        && sizes.len() == 2
                        && sizes[0] == sizes[1]
                    {
                        shapes.push(ScheduleShape {
                            kind: ScheduleKind::FusedAct,
                            format: format!("{:?}", w.format()),
                            n: sizes[0],
                            k: w.cols(),
                            run: Box::new(|x, _| x.try_fast_gguf_act(w, false)),
                        });
                    }
                }
                FeedForward::Moe(moe) => {
                    for expert in [&moe.gate, &moe.up, &moe.down] {
                        let planes = expert.arrays();
                        if planes.is_empty() {
                            continue;
                        }
                        let layout: Vec<_> =
                            planes.iter().map(|p| (p.dtype(), p.shape())).collect();
                        let (n, k) = expert.dims();
                        shapes.push(ScheduleShape {
                            kind: ScheduleKind::Expert {
                                count: expert.num_experts(),
                            },
                            format: format!("{:?}:{layout:?}", std::mem::discriminant(expert)),
                            n,
                            k,
                            run: Box::new(|x, ids| expert.forward_with(x, ids, MatmulImpl::Fast)),
                        });
                    }
                }
            }
        }
        shapes.extend(self.model.lm_head.iter().filter_map(linear_shape));
        probe_schedules(&shapes, self.model.activation_dtype())
    }

    fn supports(&self, arm: KvProbeArm) -> bool {
        let topology = KvModelTopology::from_model(self.model);
        match arm {
            KvProbeArm::Unquantised => true,
            KvProbeArm::Sealed => {
                topology.budget.global_kv_layers > 0
                    && !topology.has_latent_mla()
                    && self
                        .model
                        .max_position_embeddings
                        .is_none_or(|limit| limit >= REQUIRED_CONTEXT)
                    && tq4_mode_for_model(self.model, &config(arm)) == KvQuant::SealedTq4
            }
            KvProbeArm::PhaseSmooth => sparse_probe_eligible(&topology),
        }
    }

    fn new_cache(&self, arm: KvProbeArm) -> Result<KvCache> {
        self.model.new_cache_with(config(arm))
    }

    fn forward(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Array> {
        self.model.forward(tokens, cache, true)
    }
}

fn config(arm: KvProbeArm) -> KvCacheConfig {
    let quant = match arm {
        KvProbeArm::Unquantised => None,
        KvProbeArm::Sealed | KvProbeArm::PhaseSmooth => Some(KvQuant::SealedTq4),
    };
    let dyadic_sparse = matches!(arm, KvProbeArm::PhaseSmooth).then(|| {
        DyadicSparseConfig::new(SPARSE_TOP_K).with_delta_mode(DyadicDeltaMode::PhaseSmooth)
    });
    KvCacheConfig {
        quant,
        dyadic_sparse,
        prefill_chunk: Some(SEAL_ROWS),
        ..Default::default()
    }
}

pub(super) fn sparse_probe_eligible(topology: &KvModelTopology) -> bool {
    let sinks = SINK_ROWS.div_ceil(SEAL_ROWS);
    let tail = TAIL_ROWS.div_ceil(SEAL_ROWS);
    // The quantised probe arms use four-bit V. Require independent full-global
    // donors for the sparse arm and leave local/state layers on their own paths.
    topology.budget.global_kv_layers > 0
        && topology.allows_unsupervised_sparse(SPARSE_TOP_K, sinks, tail)
        && topology
            .layers
            .iter()
            .filter(|layer| layer.span == KvSpanKind::FullGlobal)
            .all(|layer| {
                layer.allows_v2b() && !layer.bypasses_sparse_routing(SPARSE_TOP_K, sinks, tail)
            })
}

fn projections(p: &Projections) -> impl Iterator<Item = &Linear> {
    let (fused, grouped, separate) = match p {
        Projections::Fused { layer, .. } => (Some(layer), &[][..], &[][..]),
        Projections::Grouped { groups, .. } => (None, groups.as_slice(), &[][..]),
        Projections::Separate(parts) => (None, &[][..], parts.as_slice()),
    };
    fused
        .into_iter()
        .chain(grouped.iter().map(|(p, _)| p))
        .chain(separate)
}

fn linear_shape(linear: &Linear) -> Option<ScheduleShape<'_>> {
    let (kind, format) = match linear {
        Linear::Dense { w, .. } => (ScheduleKind::Dense, format!("{:?}", w.dtype())),
        Linear::Gguf { w, .. } => (ScheduleKind::Gguf, format!("{:?}", w.format())),
        Linear::Quantized { .. } => return None,
    };
    Some(ScheduleShape {
        kind,
        format,
        n: linear.out_features(),
        k: linear.in_features(),
        run: Box::new(|x, _| linear.forward_with(x, MatmulImpl::Fast)),
    })
}
