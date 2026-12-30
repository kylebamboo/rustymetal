//! Bidirectional encoder startup path and early `503 Loading model` listener helper for `rustymetal serve`.

use super::args::VisionFlags;
use rustymetal::serve::ServeConfig;
use rustymetal::serve::http::{read_request, write_error};
use rustymetal::serve::media::configure_vision;
use rustymetal::vision::media::VisionResidency;
use rustymetal::{AttnImpl, Device, Error, ExecMode, Result};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Early TCP listener responder serving `503 Loading model` until model loading completes.
pub struct LoadingResponder {
    local_addr: SocketAddr,
    done: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl LoadingResponder {
    pub fn spawn(listener: &TcpListener) -> Result<Self> {
        let local_addr = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
        let done = Arc::new(AtomicBool::new(false));
        let handle = listener.try_clone().ok().map(|clone_listener| {
            let done_ref = Arc::clone(&done);
            std::thread::spawn(move || {
                for incoming in clone_listener.incoming() {
                    if done_ref.load(Ordering::Acquire) {
                        break;
                    }
                    if let Ok(mut stream) = incoming {
                        let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                        let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
                        let _ = read_request(&stream);
                        let _ = write_error(&mut stream, 503, "unavailable_error", "Loading model");
                    }
                }
            })
        });
        Ok(Self { local_addr, done, handle })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn stop(mut self) {
        self.done.store(true, Ordering::Release);
        let wake_addr = if self.local_addr.ip().is_unspecified() {
            let lo = match self.local_addr.ip() {
                IpAddr::V4(_) => IpAddr::V4(Ipv4Addr::LOCALHOST),
                IpAddr::V6(_) => IpAddr::V6(Ipv6Addr::LOCALHOST),
            };
            SocketAddr::new(lo, self.local_addr.port())
        } else {
            self.local_addr
        };
        let _ = TcpStream::connect(wake_addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Decoder-only flags and multimodal projector options for the bidirectional encoder server.
pub struct EncoderFlags<'a> {
    pub has_draft: bool,
    pub mmproj: &'a [PathBuf],
    pub image_tokens: (Option<usize>, Option<usize>),
    pub(super) vision: VisionFlags,
    pub allow_mmproj_mismatch: bool,
    pub has_cvecs: bool,
    pub f32_residual: bool,
    pub attn: Option<AttnImpl>,
    pub offload_flag: Option<&'a str>,
    pub has_extents: bool,
}

/// Load and serve a bidirectional [`rustymetal::encoder::EncoderModel`] on `listener`.
#[allow(clippy::too_many_arguments)]
pub fn run_encoder_serve(
    path: &Path,
    device: Device,
    cpu: bool,
    exact_t2: bool,
    cfg: ServeConfig,
    flags: EncoderFlags<'_>,
    listener: TcpListener,
    loading: LoadingResponder,
    t0: Instant,
) -> Result<()> {
    if flags.has_extents {
        return Err(Error::Unsupported(
            "extent: REFUSED: --extent applies only to sparse MoE decoder models (arch=encoder)".into(),
        ));
    }
    for (set, flag) in [
        (flags.has_draft, "--draft-model"),
        (flags.has_cvecs, "--control-vector"),
        (flags.f32_residual, "--f32-residual"),
        (flags.attn == Some(AttnImpl::Flash), "--attn flash"),
        (flags.offload_flag.is_some(), flags.offload_flag.unwrap_or("--offload")),
    ] {
        if set {
            return Err(Error::InvalidArgument(format!(
                "{flag} does not apply to a bidirectional encoder model"
            )));
        }
    }
    rustymetal::serve::refuse_decoder_options(&cfg)?;
    let (mut enc_model, tok) = rustymetal::encoder::EncoderModel::load_with_tokenizer(path, device)?;
    let exec_mode = if cpu || exact_t2 { ExecMode::Exact } else { ExecMode::Fast };
    enc_model.set_exec_mode(exec_mode);
    let mut vision_store = None;
    if !flags.mmproj.is_empty() {
        let meta = rustymetal::mmproj::read_model_metadata(path, enc_model.hidden_size());
        let classified = rustymetal::mmproj::classify_and_validate_with_image_limits(
            flags.mmproj, &meta, flags.allow_mmproj_mismatch, flags.image_tokens,
        )?;
        if let Some(vis) = classified.vision {
            if !matches!(enc_model, rustymetal::encoder::EncoderModel::Bert(_)) {
                return Err(Error::Unsupported(format!(
                    "--mmproj vision input is not supported on {} encoder models",
                    enc_model.arch_name()
                )));
            }
            let tm = Instant::now();
            let store = rustymetal::vision::load_store_for_encoder(
                &vis.path,
                enc_model.device(),
                exec_mode,
                flags.image_tokens,
                enc_model.hidden_size(),
                &tok,
            )?;
            let bytes = if flags.vision.residency == VisionResidency::LazyUnreserved {
                projector_weight_bytes(&vis.path)?
            } else {
                0
            };
            configure_vision(&store, flags.vision.residency, flags.vision.idle_ttl, enc_model.device(), bytes)?;
            if let Some(vc) = store.config() {
                let action = if store.is_vision_loaded() { "loaded" } else { "attached lazy" };
                eprintln!(
                    "{action} vision projector {} ({:?}, {} layers) in {:.2?}",
                    vis.path.display(),
                    vc.kind,
                    vc.n_layer,
                    tm.elapsed()
                );
            }
            vision_store = Some(store);
        }
        if let Some(aud) = classified.audio {
            if !matches!(enc_model, rustymetal::encoder::EncoderModel::Bert(_)) {
                return Err(Error::Unsupported(format!(
                    "--mmproj audio input is not supported on {} encoder models",
                    enc_model.arch_name()
                )));
            }
            let tm = Instant::now();
            let store = rustymetal::audio::load_store_for_encoder(
                vision_store.as_ref(),
                &aud.path,
                enc_model.device(),
                exec_mode,
                enc_model.hidden_size(),
                &tok,
            )?;
            if let Some(nl) = store.audio_layers() {
                eprintln!(
                    "loaded audio projector {} (qwen2.5o, {} layers) in {:.2?}",
                    aud.path.display(),
                    nl,
                    tm.elapsed()
                );
            }
            vision_store = Some(store);
        }
    } else if flags.image_tokens.0.is_some() || flags.image_tokens.1.is_some() {
        return Err(Error::InvalidArgument("--image-min-tokens / --image-max-tokens need --mmproj".into()));
    }
    eprintln!(
        "loaded encoder {} in {:.2?} (arch={}, {:?}, dim={}, max_seq={}, kv 0.0 GiB (embeddings-only))",
        path.display(),
        t0.elapsed(),
        enc_model.arch_name(),
        device,
        enc_model.embedding_dim(),
        enc_model.max_seq_len(),
    );
    let local_addr = loading.local_addr();
    loading.stop();
    eprintln!(
        "rustymetal serve (encoder) listening on http://{local_addr} (alias={:?}, dim={}, max_seq={})",
        cfg.alias,
        enc_model.embedding_dim(),
        enc_model.max_seq_len(),
    );
    let shutdown = Arc::new(AtomicBool::new(false));
    rustymetal::serve::serve_encoder_with_vision(enc_model, tok, cfg, vision_store, listener, shutdown)
}

/// Classify and attach repeatable vision/audio `--mmproj` projectors onto a causal [`LlamaModel`],
/// returning the projector weight bytes and modality count reserved for startup admission.
pub(super) fn attach_causal_mmproj(
    model: &mut rustymetal::nn::LlamaModel,
    tok: &rustymetal::tokenizer::Tokenizer,
    path: &Path,
    mmproj: &[PathBuf],
    image_tokens: (Option<usize>, Option<usize>),
    allow_mmproj_mismatch: bool,
    vision: VisionFlags,
) -> Result<(u64, usize)> {
    let (img_min, img_max) = image_tokens;
    if mmproj.is_empty() {
        if img_min.is_some() || img_max.is_some() {
            return Err(Error::InvalidArgument("--image-min-tokens / --image-max-tokens need --mmproj".into()));
        }
        return Ok((0, 0));
    }
    let meta = rustymetal::mmproj::read_model_metadata(path, model.config.hidden_size);
    let classified = rustymetal::mmproj::classify_and_validate_with_image_limits(
        mmproj, &meta, allow_mmproj_mismatch, image_tokens,
    )?;
    let mut modalities = 0;
    let mut weight_bytes = 0u64;
    let exec = model.exec_mode;
    if let Some(vis) = classified.vision {
        let bytes = projector_weight_bytes(&vis.path)?;
        if vision.residency != VisionResidency::LazyUnreserved {
            modalities += 1;
            weight_bytes = bytes;
        }
        let tm = Instant::now();
        let store = rustymetal::vision::attach(model, tok, &vis.path, exec, (img_min, img_max))?;
        configure_vision(&store, vision.residency, vision.idle_ttl, model.device, bytes)?;
        if let Some(vc) = store.config() {
            let action = if store.is_vision_loaded() { "loaded" } else { "attached lazy" };
            eprintln!("{action} vision projector {} ({:?}, {} layers) in {:.2?}", vis.path.display(), vc.kind, vc.n_layer, tm.elapsed());
        }
    }
    if let Some(aud) = classified.audio {
        modalities += 1;
        weight_bytes = weight_bytes.saturating_add(projector_weight_bytes(&aud.path)?);
        let tm = Instant::now();
        let store = rustymetal::audio::attach(model, tok, &aud.path, exec)?;
        if let Some(nl) = store.audio_layers() {
            eprintln!("loaded audio projector {} (qwen2.5o, {} layers) in {:.2?}", aud.path.display(), nl, tm.elapsed());
        }
    }
    Ok((weight_bytes, modalities))
}

fn projector_weight_bytes(path: &Path) -> Result<u64> {
    rustymetal::preflight::estimate_weight_bytes_with(path, rustymetal::map_weight_files())
}
