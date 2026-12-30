use super::*;

pub(super) fn print_dry_run_plan(opts: &StartOpts, spec: &ServeSpawnSpec, dir: &Path) {
    if opts.as_json {
        let doc = Json::Object(vec![
            ("dry_run".into(), Json::Bool(true)),
            ("host".into(), Json::String(spec.host.clone())),
            ("port".into(), Json::from_u64(u64::from(spec.port))),
            ("model".into(), Json::String(spec.model.clone())),
            ("api_key_set".into(), Json::Bool(spec.api_key_set)),
            ("state_dir".into(), Json::String(dir.display().to_string())),
            (
                "args".into(),
                Json::Array(spec.args.iter().cloned().map(Json::String).collect()),
            ),
        ]);
        println!("{}", doc.to_json());
    } else {
        println!(
            "daemon start (dry-run): http://{}:{} model={} api_key_set={} args={}",
            spec.host,
            spec.port,
            spec.model,
            spec.api_key_set,
            spec.args.join(" ")
        );
    }
}
