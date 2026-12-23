//! Bidirectional encoder startup path and early `503 Loading model` listener helper for `rustymetal serve`.

use rustymetal::serve::ServeConfig;
use rustymetal::serve::http::{read_request, write_error};
use rustymetal::{AttnImpl, Device, Error, ExecMode, Result};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::Path;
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

/// Decoder-only flags checked before starting the bidirectional encoder server.
pub struct EncoderFlags<'a> {
    pub has_draft: bool,
    pub has_mmproj: bool,
    pub has_cvecs: bool,
    pub f32_residual: bool,
    pub attn: Option<AttnImpl>,
    pub offload_flag: Option<&'a str>,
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
    for (set, flag) in [
        (flags.has_draft, "--draft-model"),
        (flags.has_mmproj, "--mmproj"),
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
    enc_model.set_exec_mode(if cpu || exact_t2 { ExecMode::Exact } else { ExecMode::Fast });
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
    rustymetal::serve::serve_encoder_with_listener(enc_model, tok, cfg, listener, shutdown)
}
