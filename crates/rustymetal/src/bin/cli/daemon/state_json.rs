//! JSON representation of daemon state.

use super::DaemonState;
use rustymetal::json::{self, Json};

pub(super) fn state_json_fields(state: &DaemonState) -> Vec<(String, Json)> {
    vec![
        ("pid".into(), Json::from_u64(state.pid.max(0) as u64)),
        ("start_abstime".into(), Json::from_u64(state.start_abstime)),
        ("host".into(), Json::String(state.host.clone())),
        ("port".into(), Json::from_u64(u64::from(state.port))),
        ("model".into(), Json::String(state.model.clone())),
        ("api_key_set".into(), Json::Bool(state.api_key_set)),
    ]
}

pub fn format_state_json(state: &DaemonState) -> String {
    let fields = state_json_fields(state);
    let mut out = String::from("{\n");
    for (i, (k, v)) in fields.iter().enumerate() {
        out.push_str("  ");
        json::write_string(k, &mut out);
        out.push_str(": ");
        out.push_str(&v.to_json());
        if i + 1 < fields.len() { out.push(','); }
        out.push('\n');
    }
    out.push_str("}\n");
    out
}

pub fn parse_state_json(text: &str) -> Result<DaemonState, String> {
    let doc = json::parse(text).map_err(|e| format!("daemon: invalid serve.json: {e}"))?;
    let pid_u = doc.get("pid").and_then(Json::as_u64).ok_or_else(|| "daemon: missing pid".to_string())?;
    let pid = i32::try_from(pid_u).map_err(|_| "daemon: pid out of range".to_string())?;
    let start_abstime = doc.get("start_abstime").and_then(Json::as_u64).ok_or_else(|| "daemon: missing start_abstime".to_string())?;
    let host = doc.get("host").and_then(Json::as_str).ok_or_else(|| "daemon: missing host".to_string())?.to_string();
    let port_u = doc.get("port").and_then(Json::as_u64).ok_or_else(|| "daemon: missing port".to_string())?;
    let port = u16::try_from(port_u).map_err(|_| "daemon: port out of range".to_string())?;
    let model = doc.get("model").and_then(Json::as_str).ok_or_else(|| "daemon: missing model".to_string())?.to_string();
    let api_key_set = doc.get("api_key_set").and_then(Json::as_bool).ok_or_else(|| "daemon: missing api_key_set".to_string())?;
    Ok(DaemonState { pid, start_abstime, host, port, model, api_key_set })
}
