//! Encoder server control endpoints.

use super::ConnCtx;
use crate::serve::chat::json_quote;
use crate::serve::http::{HttpRequest, write_error, write_json};
use crate::serve::{media, metrics};
use std::net::TcpStream;

pub(super) fn handle_encoder_control(stream: &mut TcpStream, req: &HttpRequest, ctx: &ConnCtx, metrics: bool) {
    let path = req.path.split('?').next().unwrap_or(&req.path);
    match (req.method.as_str(), path) {
        ("GET", "/health" | "/v1/health") => {
            let _ = write_json(stream, 200, "{\"status\":\"ok\"}");
        }
        ("GET", "/v1/models" | "/models") => {
            let m = json_quote(&ctx.alias);
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{m},\"object\":\"model\",\"owned_by\":\"rustymetal\"}}]}}"
            );
            let _ = write_json(stream, 200, &body);
        }
        ("GET", "/props") => {
            let vision = media::vision_props(ctx.vision.as_ref());
            let alias = json_quote(&ctx.alias);
            let _ = write_json(stream, 200, &format!("{{\"model_alias\":{alias},{vision}}}"));
        }
        ("GET", "/metrics") => {
            if !metrics {
                let _ = write_error(stream, 501, "not_supported_error", "metrics are disabled (start the server with --metrics)");
                return;
            }
            let mut body = String::new();
            metrics::write_vision_metrics(&mut body, media::vision_snapshot(ctx.vision.as_ref()));
            metrics::write_prometheus(stream, &body);
        }
        ("POST", "/v1/chat/completions" | "/v1/completions" | "/completion" | "/v1/messages") => {
            let _ = write_error(
                stream,
                400,
                "invalid_request_error",
                "loaded model is a bidirectional encoder (use POST /v1/embeddings)",
            );
        }
        _ => {
            let _ = write_error(stream, 404, "not_found", &format!("unknown endpoint {} {path}", req.method));
        }
    }
}
