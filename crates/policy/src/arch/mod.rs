//! Architecture layer, choke-point, SCC, and downward-DAG path-budget gate (`std` only).
//!
//! Enforces zero-exception crate spine (`C0..C3`), 1:1 `MODULE_LAYERS` registration against
//! `crates/rustymetal/src/lib.rs`, `lib.rs` root facade firewall (`<= M1`), `M7 serve` / `M8 bin`
//! isolation, and a shrinking ratchet over legacy intra-`rustymetal` bridges, Tarjan SCC size, and
//! strictly-downward DAG root-to-sink path count.

pub mod scan;

use scan::{
    collect_rs_files, extract_paths_and_mods, is_gpu_kernels_dispatch_path, is_non_prod_file,
    parse_cargo_prod_path_deps,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PeerPolicy { Shared, Isolated }

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LayerDef {
    pub id: u8,
    pub code: &'static str,
    pub name: &'static str,
    pub peers: PeerPolicy,
    pub members: &'static [&'static str],
}

/// Workspace runtime crate spine (`C0..C3`). `policy` is meta-only and excluded.
pub const CRATE_LAYERS: &[LayerDef] = &[
    LayerDef { id: 0, code: "C0", name: "Core Substrate", peers: PeerPolicy::Isolated, members: &["metal", "reference"] },
    LayerDef { id: 1, code: "C1", name: "MSL Kernels", peers: PeerPolicy::Isolated, members: &["kernels"] },
    LayerDef { id: 2, code: "C2", name: "Runtime Engine", peers: PeerPolicy::Isolated, members: &["rustymetal"] },
    LayerDef { id: 3, code: "C3", name: "C11 ABI", peers: PeerPolicy::Isolated, members: &["capi"] },
];

const FIRST_RESTRICTED_LAYER: u8 = 7;

/// Intra-`rustymetal` module layers (`M0..M8`), verified 1:1 against `crates/rustymetal/src/lib.rs` + `bin`.
pub const MODULE_LAYERS: &[LayerDef] = &[
    LayerDef { id: 0, code: "M0", name: "Host & Memory Substrate", peers: PeerPolicy::Shared, members: &["alloc", "filemap", "json", "layout", "sha256", "transport"] },
    LayerDef { id: 1, code: "M1", name: "Tensor IR, GPU Ops & Scheduler", peers: PeerPolicy::Shared, members: &["array", "eval", "flash", "fuse", "gguf_quant", "linear", "mamba2", "mhc", "mla", "moe", "ple", "ple_ring", "random", "rope"] },
    LayerDef { id: 2, code: "M2", name: "Formats, Caches, Autodiff & Codecs", peers: PeerPolicy::Shared, members: &["gguf", "gguf_write", "grad", "grad_attention", "grammar", "image", "kvcache", "moe_store", "offload", "ple_store", "safetensors", "tokenizer", "video"] },
    LayerDef { id: 3, code: "M3", name: "Shared NN Blocks & Sub-Towers", peers: PeerPolicy::Shared, members: &["audio", "mmproj", "mtp", "nn", "nn_config_checks", "vision"] },
    LayerDef { id: 4, code: "M4", name: "Model Architectures", peers: PeerPolicy::Isolated, members: &["bert", "deepseek2", "deepseek41", "gemma4", "glm5", "gpt_oss", "inkling2", "lfm2", "llama4", "muse", "nanbeige", "nemochonk", "nemotron_h", "qwen4", "t5"] },
    LayerDef { id: 5, code: "M5", name: "Composite Runners, Checkpointing & Adapters", peers: PeerPolicy::Shared, members: &["checkpoint", "embed", "encoder", "extent", "gemma_embed", "lora", "optim", "preflight", "spec"] },
    LayerDef { id: 6, code: "M6", name: "Offline Training, Surgery & Conversion", peers: PeerPolicy::Isolated, members: &["abliterate", "dpo", "finetune", "gguf_quantize", "hf_to_gguf", "imatrix", "prune", "steer", "wsp"] },
    LayerDef { id: FIRST_RESTRICTED_LAYER, code: "M7", name: "HTTP Serving Engine", peers: PeerPolicy::Isolated, members: &["serve"] },
    LayerDef { id: 8, code: "M8", name: "CLI Binaries", peers: PeerPolicy::Isolated, members: &["bin"] },
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site { pub file: String, pub line: usize }

impl Site {
    pub fn display(&self) -> String { format!("{}:{}", self.file, self.line) }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RatchetKey {
    Upward(String, String),
    Peer(String, String),
    KernelsBypass(String),
}

impl RatchetKey {
    pub fn format_allow(&self) -> String {
        match self {
            Self::Upward(f, t) => format!("allow upward {f} -> {t}"),
            Self::Peer(f, t) => format!("allow peer {f} -> {t}"),
            Self::KernelsBypass(m) => format!("allow kernels_bypass {m}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ratchet {
    pub max_scc_size: usize,
    pub max_downward_dag_paths: u128,
    pub allowed: BTreeSet<RatchetKey>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shortcut {
    pub from: String,
    pub to: String,
    pub from_layer: u8,
    pub to_layer: u8,
    pub paths: u128,
    pub site: Site,
}

#[derive(Clone, Debug, Default)]
pub struct InMemoryWorkspace {
    pub cargo_tomls: BTreeMap<String, String>,
    pub rust_files: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
pub struct ArchReport {
    pub crate_edges: BTreeMap<(String, String), String>,
    pub module_edges: BTreeMap<(String, String), Site>,
    pub hard_violations: Vec<String>,
    pub ratcheted: BTreeMap<RatchetKey, Site>,
    pub sccs: Vec<Vec<String>>,
    pub max_scc_size: usize,
    pub downward_dag_paths: u128,
    pub downward_shortcut_count: usize,
    pub top_shortcuts: Vec<Shortcut>,
}

fn layer_map(defs: &'static [LayerDef]) -> BTreeMap<&'static str, &'static LayerDef> {
    let mut map = BTreeMap::new();
    for def in defs {
        for &m in def.members { map.insert(m, def); }
    }
    map
}

/// Load a workspace snapshot from disk and run [`analyze_in_memory`].
pub fn analyze_workspace(root: &Path) -> Result<ArchReport, String> {
    Ok(analyze_in_memory(&load_workspace_snapshot(root)?))
}

/// Read all runtime crate `Cargo.toml` and `src/**/*.rs` files into an [`InMemoryWorkspace`].
pub fn load_workspace_snapshot(root: &Path) -> Result<InMemoryWorkspace, String> {
    let mut ws = InMemoryWorkspace::default();
    for layer in CRATE_LAYERS {
        for &c in layer.members {
            let toml_rel = format!("crates/{c}/Cargo.toml");
            let toml_path = root.join(&toml_rel);
            let toml_text = fs::read_to_string(&toml_path).map_err(|e| format!("read {}: {e}", toml_path.display()))?;
            ws.cargo_tomls.insert(toml_rel, toml_text);

            let mut rs_files = Vec::new();
            collect_rs_files(&root.join("crates").join(c).join("src"), &mut rs_files)?;
            for p in rs_files {
                let rel = p.strip_prefix(root).map_err(|e| format!("strip_prefix {}: {e}", p.display()))?
                    .to_string_lossy().replace('\\', "/");
                let text = fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                ws.rust_files.insert(rel, text);
            }
        }
    }
    Ok(ws)
}

/// Analyze an [`InMemoryWorkspace`] for crate/module layer rules, SCCs, and downward-DAG paths.
pub fn analyze_in_memory(ws: &InMemoryWorkspace) -> ArchReport {
    let crate_layers = layer_map(CRATE_LAYERS);
    let mod_layers = layer_map(MODULE_LAYERS);

    let mut crate_edges: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut module_edges: BTreeMap<(String, String), Site> = BTreeMap::new();
    let mut hard_violations: Vec<String> = Vec::new();
    let mut ratcheted: BTreeMap<RatchetKey, Site> = BTreeMap::new();

    // 1. Crate-level Cargo.toml path dependencies.
    for (rel, text) in &ws.cargo_tomls {
        let (Some(from_crate), Some(&from_layer)) = (crate_from_rel(rel), crate_from_rel(rel).and_then(|c| crate_layers.get(c))) else { continue };
        for dep in parse_cargo_prod_path_deps(text) {
            if dep == from_crate { continue; }
            crate_edges.entry((from_crate.to_string(), dep.clone())).or_insert_with(|| rel.clone());
            check_crate_edge(from_crate, from_layer, &dep, rel, &crate_layers, &mut hard_violations);
        }
    }

    // 2. Pre-scan `crates/rustymetal/src/lib.rs` for 1:1 module registry, root facade firewall, and M0..M1 re-exports.
    let mut declared_lib_mods: Option<BTreeSet<String>> = None;
    let mut root_reexports: BTreeMap<String, String> = BTreeMap::new();
    if let Some(lib_text) = ws.rust_files.get("crates/rustymetal/src/lib.rs") {
        let rel = "crates/rustymetal/src/lib.rs";
        let scanned = extract_paths_and_mods(lib_text);
        declared_lib_mods = Some(scanned.declared_mods.into_iter().collect());
        if let Some(&rm_layer) = crate_layers.get("rustymetal") {
            for path in &scanned.paths {
                record_crate_path("rustymetal", rm_layer, rel, path.line, &path.segments, &crate_layers, &mut crate_edges, &mut hard_violations);
                let check_firewall = path.from_use && (path.top_level || path.is_pub);
                let check_inline = !path.from_use && matches!(path.segments.first().map(String::as_str), Some("crate" | "self"));
                if !check_firewall && !check_inline { continue; }
                let (target_mod, item_sym) = match path.segments.first().map(String::as_str) {
                    Some("crate" | "self" | "rustymetal") => (path.segments.get(1).map(String::as_str), path.segments.get(2).map(String::as_str)),
                    first => (first, path.segments.get(1).map(String::as_str)),
                };
                let Some(sym) = target_mod else { continue };
                let Some(&target_layer) = mod_layers.get(sym) else { continue };
                if target_layer.id > 1 {
                    let kind = if path.is_pub { "pub/pub(...) use" } else { "use" };
                    hard_violations.push(format!("lib.rs facade firewall ({rel}:{}): `{kind}` targets `{sym}` ({} > M1)", path.line, target_layer.code));
                } else if path.from_use
                    && path.is_pub
                    && let Some(item) = item_sym.filter(|&it| it != "*")
                {
                    root_reexports.insert(item.to_string(), sym.to_string());
                }
            }
        }
    }

    // 3. Scan all other production Rust files across runtime crates.
    for (rel, text) in &ws.rust_files {
        if is_non_prod_file(rel) || rel == "crates/rustymetal/src/lib.rs" { continue; }
        let Some(from_crate) = crate_from_rel(rel) else { continue };
        let Some(&from_crate_layer) = crate_layers.get(from_crate) else { continue };
        let scanned = extract_paths_and_mods(text);

        for path in &scanned.paths {
            record_crate_path(from_crate, from_crate_layer, rel, path.line, &path.segments, &crate_layers, &mut crate_edges, &mut hard_violations);
        }
        if from_crate != "rustymetal" { continue; }

        let Some(from_mod) = rustymetal_mod_from_rel(rel) else { continue };
        let Some(&from_layer) = mod_layers.get(from_mod) else { continue };
        for path in &scanned.paths {
            if from_layer.id >= 2 && is_gpu_kernels_dispatch_path(&path.segments) {
                ratcheted.entry(RatchetKey::KernelsBypass(from_mod.to_string()))
                    .or_insert_with(|| Site { file: rel.clone(), line: path.line });
            }
            // Resolve against `mod_layers.contains_key` (NOT `declared_lib_mods`) so `"bin"` (`M8`) is caught.
            let raw_sym = match (from_mod, path.segments.first().map(String::as_str)) {
                ("bin", Some("rustymetal")) => path.segments.get(1).map(String::as_str),
                ("bin", _) => None,
                (_, Some("crate" | "rustymetal")) => path.segments.get(1).map(String::as_str),
                _ => None,
            };
            let Some(sym) = raw_sym else { continue };
            let to_mod = if mod_layers.contains_key(sym) {
                sym
            } else if let Some(reexp) = root_reexports.get(sym) {
                reexp.as_str()
            } else {
                continue;
            };
            if to_mod == from_mod { continue; }
            let site = Site { file: rel.clone(), line: path.line };
            module_edges.entry((from_mod.to_string(), to_mod.to_string())).or_insert_with(|| site.clone());

            let Some(&to_layer) = mod_layers.get(to_mod) else { continue };
            if from_layer.id < to_layer.id && to_layer.id >= FIRST_RESTRICTED_LAYER {
                hard_violations.push(format!(
                    "M7/M8 isolation ({}:{}): `{from_mod}` ({}) must not import `{to_mod}` ({}): HTTP serving (M7) and CLI binaries (M8) may never be imported from lower layers",
                    site.file, site.line, from_layer.code, to_layer.code
                ));
            } else if from_layer.id < to_layer.id {
                ratcheted.entry(RatchetKey::Upward(from_mod.to_string(), to_mod.to_string())).or_insert(site);
            } else if from_layer.id == to_layer.id && from_layer.peers == PeerPolicy::Isolated {
                ratcheted.entry(RatchetKey::Peer(from_mod.to_string(), to_mod.to_string())).or_insert(site);
            }
        }
    }

    // 4. Exact 1:1 module registration check against `crates/rustymetal/src/lib.rs` (excluding `bin`).
    match declared_lib_mods {
        None => hard_violations.push("missing `crates/rustymetal/src/lib.rs` in workspace scan".to_string()),
        Some(declared) => {
            let registered: BTreeSet<String> = mod_layers.keys().copied().filter(|&m| m != "bin").map(str::to_string).collect();
            for m in declared.difference(&registered) {
                hard_violations.push(format!("unregistered module `{m}` declared in crates/rustymetal/src/lib.rs (add to MODULE_LAYERS)"));
            }
            for m in registered.difference(&declared) {
                hard_violations.push(format!("stale module `{m}` in MODULE_LAYERS not declared in crates/rustymetal/src/lib.rs"));
            }
        }
    }

    // 5. Tarjan SCCs + strictly-downward DAG path/shortcut DP.
    let all_mods: Vec<String> = mod_layers.keys().map(|s| (*s).to_string()).collect();
    let raw_sccs = tarjan_sccs(&all_mods, &module_edges);
    let max_scc_size = raw_sccs.iter().map(Vec::len).max().unwrap_or(0);
    let mut sccs: Vec<Vec<String>> = raw_sccs.into_iter().filter(|c| c.len() > 1).collect();
    sccs.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

    let (downward_dag_paths, downward_shortcut_count, top_shortcuts) =
        compute_downward_dag(&all_mods, &mod_layers, &module_edges);

    hard_violations.sort();
    hard_violations.dedup();
    ArchReport { crate_edges, module_edges, hard_violations, ratcheted, sccs, max_scc_size, downward_dag_paths, downward_shortcut_count, top_shortcuts }
}

#[allow(clippy::too_many_arguments)]
fn record_crate_path(
    from_crate: &str,
    from_layer: &LayerDef,
    rel: &str,
    line: usize,
    segments: &[String],
    crate_layers: &BTreeMap<&'static str, &'static LayerDef>,
    crate_edges: &mut BTreeMap<(String, String), String>,
    hard_violations: &mut Vec<String>,
) {
    let Some(root_seg) = segments.first().map(String::as_str) else { return };
    if root_seg != from_crate && crate_layers.contains_key(root_seg) {
        let via = format!("{rel}:{line}");
        crate_edges.entry((from_crate.to_string(), root_seg.to_string())).or_insert_with(|| via.clone());
        check_crate_edge(from_crate, from_layer, root_seg, &via, crate_layers, hard_violations);
    }
}

fn check_crate_edge(
    from: &str,
    from_layer: &LayerDef,
    to: &str,
    via: &str,
    crate_layers: &BTreeMap<&'static str, &'static LayerDef>,
    hard_violations: &mut Vec<String>,
) {
    let Some(&to_layer) = crate_layers.get(to) else {
        hard_violations.push(format!("crate spine ({via}): `{from}` depends on unregistered crate `{to}`"));
        return;
    };
    if from == "capi" && to != "rustymetal" {
        hard_violations.push(format!("capi choke-point ({via}): `capi` may depend only on `rustymetal`, found `{to}`"));
    } else if from == "rustymetal" && to == "metal" {
        hard_violations.push(format!("metal choke-point ({via}): `rustymetal` may not depend directly on `metal` (use `kernels::metal`)"));
    } else if from_layer.id <= to_layer.id {
        hard_violations.push(format!("crate spine ({via}): `{from}` ({}) may not depend on `{to}` ({})", from_layer.code, to_layer.code));
    }
}

fn crate_from_rel(rel: &str) -> Option<&str> {
    let rest = rel.strip_prefix("crates/")?;
    Some(&rest[..rest.find('/')?])
}

fn rustymetal_mod_from_rel(rel: &str) -> Option<&str> {
    let rest = rel.strip_prefix("crates/rustymetal/src/")?;
    rest.find('/').map(|s| &rest[..s]).or_else(|| rest.strip_suffix(".rs"))
}

/// Tarjan's strongly connected components over `nodes` and directed `edges`.
pub fn tarjan_sccs(nodes: &[String], edges: &BTreeMap<(String, String), Site>) -> Vec<Vec<String>> {
    let mut adj: BTreeMap<&str, Vec<&str>> = nodes.iter().map(|n| (n.as_str(), Vec::new())).collect();
    for (u, v) in edges.keys() {
        if let Some(list) = adj.get_mut(u.as_str()) { list.push(v.as_str()); }
    }
    struct St<'a> {
        index: usize,
        indices: BTreeMap<&'a str, usize>,
        lowlink: BTreeMap<&'a str, usize>,
        on_stack: BTreeSet<&'a str>,
        stack: Vec<&'a str>,
        sccs: Vec<Vec<String>>,
    }
    fn dfs<'a>(v: &'a str, adj: &BTreeMap<&'a str, Vec<&'a str>>, st: &mut St<'a>) {
        let idx = st.index;
        st.index += 1;
        st.indices.insert(v, idx);
        st.lowlink.insert(v, idx);
        st.stack.push(v);
        st.on_stack.insert(v);
        if let Some(ns) = adj.get(v) {
            for &w in ns {
                if !st.indices.contains_key(w) {
                    dfs(w, adj, st);
                    let lw = st.lowlink.get(w).copied().unwrap_or(usize::MAX);
                    if let Some(lv) = st.lowlink.get_mut(v) { *lv = (*lv).min(lw); }
                } else if st.on_stack.contains(w) {
                    let iw = st.indices.get(w).copied().unwrap_or(usize::MAX);
                    if let Some(lv) = st.lowlink.get_mut(v) { *lv = (*lv).min(iw); }
                }
            }
        }
        if st.lowlink.get(v) == st.indices.get(v) {
            let mut comp = Vec::new();
            while let Some(w) = st.stack.pop() {
                st.on_stack.remove(w);
                comp.push(w.to_string());
                if w == v { break; }
            }
            comp.sort();
            st.sccs.push(comp);
        }
    }
    let mut st = St { index: 0, indices: BTreeMap::new(), lowlink: BTreeMap::new(), on_stack: BTreeSet::new(), stack: Vec::new(), sccs: Vec::new() };
    for n in nodes {
        if !st.indices.contains_key(n.as_str()) { dfs(n.as_str(), &adj, &mut st); }
    }
    st.sccs
}

fn compute_downward_dag(
    nodes: &[String],
    mod_layers: &BTreeMap<&'static str, &'static LayerDef>,
    edges: &BTreeMap<(String, String), Site>,
) -> (u128, usize, Vec<Shortcut>) {
    let mut out_adj: BTreeMap<&str, Vec<&str>> = nodes.iter().map(|n| (n.as_str(), Vec::new())).collect();
    let mut in_adj: BTreeMap<&str, Vec<&str>> = nodes.iter().map(|n| (n.as_str(), Vec::new())).collect();
    for (u, v) in edges.keys() {
        if let (Some(&lu), Some(&lv)) = (mod_layers.get(u.as_str()), mod_layers.get(v.as_str()))
            && lu.id > lv.id
        {
            if let Some(l) = out_adj.get_mut(u.as_str()) { l.push(v.as_str()); }
            if let Some(l) = in_adj.get_mut(v.as_str()) { l.push(u.as_str()); }
        }
    }
    let mut topo: Vec<&str> = nodes.iter().map(String::as_str).collect();
    topo.sort_by(|a, b| mod_layers.get(b).map_or(0, |l| l.id).cmp(&mod_layers.get(a).map_or(0, |l| l.id)).then_with(|| a.cmp(b)));

    let mut up: BTreeMap<&str, u128> = BTreeMap::new();
    for &u in &topo {
        let preds = in_adj.get(u).map(Vec::as_slice).unwrap_or(&[]);
        let val = if preds.is_empty() { 1 } else { preds.iter().fold(0u128, |a, &p| a.saturating_add(up.get(p).copied().unwrap_or(0))) };
        up.insert(u, val);
    }

    let mut down: BTreeMap<&str, u128> = BTreeMap::new();
    let mut reach: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for &u in topo.iter().rev() {
        let succs = out_adj.get(u).map(Vec::as_slice).unwrap_or(&[]);
        let val = if succs.is_empty() { 1 } else { succs.iter().fold(0u128, |a, &v| a.saturating_add(down.get(v).copied().unwrap_or(0))) };
        down.insert(u, val);
        let mut r = BTreeSet::new();
        for &v in succs {
            r.insert(v);
            if let Some(rv) = reach.get(v) { r.extend(rv.iter().copied()); }
        }
        reach.insert(u, r);
    }

    let total_paths = topo.iter()
        .filter(|&&u| in_adj.get(u).is_some_and(Vec::is_empty))
        .fold(0u128, |acc, &u| acc.saturating_add(down.get(u).copied().unwrap_or(0)));

    let mut shortcuts = Vec::new();
    for &u in &topo {
        let succs = out_adj.get(u).map(Vec::as_slice).unwrap_or(&[]);
        for &w in succs {
            if !succs.iter().any(|&v| v != w && reach.get(v).is_some_and(|rv| rv.contains(w))) { continue; }
            let paths = up.get(u).copied().unwrap_or(0).saturating_mul(down.get(w).copied().unwrap_or(0));
            let site = edges.get(&(u.to_string(), w.to_string())).cloned().unwrap_or_else(|| Site { file: String::new(), line: 0 });
            shortcuts.push(Shortcut {
                from: u.to_string(),
                to: w.to_string(),
                from_layer: mod_layers.get(u).map_or(0, |l| l.id),
                to_layer: mod_layers.get(w).map_or(0, |l| l.id),
                paths,
                site,
            });
        }
    }
    shortcuts.sort_by(|a, b| b.paths.cmp(&a.paths).then_with(|| a.from.cmp(&b.from)).then_with(|| a.to.cmp(&b.to)));
    let shortcut_count = shortcuts.len();
    shortcuts.truncate(15);
    (total_paths, shortcut_count, shortcuts)
}

/// Parse `crates/policy/arch_ratchet.txt`.
pub fn load_ratchet(text: &str) -> Result<Ratchet, String> {
    let (mut max_scc, mut max_paths, mut allowed) = (None, None, BTreeSet::new());
    for (idx, raw) in text.lines().enumerate() {
        let n_line = idx + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["max_scc_size", n] => {
                if max_scc.is_some() { return Err(format!("arch_ratchet.txt:{n_line}: duplicate max_scc_size")); }
                max_scc = Some(n.parse::<usize>().map_err(|_| format!("arch_ratchet.txt:{n_line}: invalid max_scc_size `{n}`"))?);
            }
            ["max_downward_dag_paths", n] => {
                if max_paths.is_some() { return Err(format!("arch_ratchet.txt:{n_line}: duplicate max_downward_dag_paths")); }
                max_paths = Some(n.parse::<u128>().map_err(|_| format!("arch_ratchet.txt:{n_line}: invalid max_downward_dag_paths `{n}`"))?);
            }
            ["allow", "upward", f, "->", t] => {
                if !allowed.insert(RatchetKey::Upward((*f).to_string(), (*t).to_string())) {
                    return Err(format!("arch_ratchet.txt:{n_line}: duplicate entry `{line}`"));
                }
            }
            ["allow", "peer", f, "->", t] => {
                if !allowed.insert(RatchetKey::Peer((*f).to_string(), (*t).to_string())) {
                    return Err(format!("arch_ratchet.txt:{n_line}: duplicate entry `{line}`"));
                }
            }
            ["allow", "kernels_bypass", m] => {
                if !allowed.insert(RatchetKey::KernelsBypass((*m).to_string())) {
                    return Err(format!("arch_ratchet.txt:{n_line}: duplicate entry `{line}`"));
                }
            }
            _ => return Err(format!("arch_ratchet.txt:{n_line}: unrecognized line `{line}`")),
        }
    }
    Ok(Ratchet {
        max_scc_size: max_scc.ok_or_else(|| "arch_ratchet.txt: missing `max_scc_size`".to_string())?,
        max_downward_dag_paths: max_paths.ok_or_else(|| "arch_ratchet.txt: missing `max_downward_dag_paths`".to_string())?,
        allowed,
    })
}

/// Compute the downward-DAG path cap with `slack_pct`% headroom rounded up to a multiple of 50.
pub fn downward_path_cap(paths: u128, slack_pct: usize) -> u128 {
    let bumped = paths.saturating_mul(100u128.saturating_add(slack_pct as u128)).div_ceil(100);
    bumped.div_ceil(50).saturating_mul(50)
}

/// Format a blessed `crates/policy/arch_ratchet.txt` from an [`ArchReport`].
pub fn format_ratchet(rep: &ArchReport, slack_pct: usize) -> String {
    let mut out = String::new();
    out.push_str("# Architecture ratchet (managed by `cargo run -p policy --bin arch_graph -- --write --bless-ratchet`).\n");
    out.push_str("# Hard rules (crate spine C0..C3, lib.rs <= M1 facade, M7/M8 isolation, 1:1 module registry) are never ratcheted.\n");
    let _ = writeln!(out, "max_scc_size {}", rep.max_scc_size);
    let _ = writeln!(out, "max_downward_dag_paths {}", downward_path_cap(rep.downward_dag_paths, slack_pct));
    for key in rep.ratcheted.keys() {
        let _ = writeln!(out, "{}", key.format_allow());
    }
    out
}

/// Verify an [`ArchReport`] against a [`Ratchet`].
pub fn verify_against_ratchet(rep: &ArchReport, ratchet: &Ratchet, strict_stale: bool) -> Vec<String> {
    let mut v = rep.hard_violations.clone();
    for (key, site) in &rep.ratcheted {
        if !ratchet.allowed.contains(key) {
            v.push(format!("new unratcheted bridge ({}): `{}` is not allowed in crates/policy/arch_ratchet.txt", site.display(), key.format_allow()));
        }
    }
    if rep.max_scc_size > ratchet.max_scc_size {
        v.push(format!("max_scc_size grew from {} to {} (break the new cycle instead of raising the ratchet)", ratchet.max_scc_size, rep.max_scc_size));
    }
    if rep.downward_dag_paths > ratchet.max_downward_dag_paths {
        v.push(format!("downward_dag_paths {} exceeds budget {} (reduce cross-layer shortcuts or refresh via `arch_graph --write --bless-ratchet`)", rep.downward_dag_paths, ratchet.max_downward_dag_paths));
    }
    if strict_stale {
        for key in &ratchet.allowed {
            if !rep.ratcheted.contains_key(key) {
                v.push(format!("stale ratchet entry `{}`; tighten crates/policy/arch_ratchet.txt via `cargo run -p policy --bin arch_graph -- --write --bless-ratchet`", key.format_allow()));
            }
        }
        if rep.max_scc_size < ratchet.max_scc_size {
            v.push(format!("max_scc_size shrank from {} to {}; tighten crates/policy/arch_ratchet.txt via `cargo run -p policy --bin arch_graph -- --write --bless-ratchet`", ratchet.max_scc_size, rep.max_scc_size));
        }
    }
    v
}

/// Render `docs/ARCHITECTURE_GRAPH.md` with an `@generated` header in the first 3 lines.
pub fn render_markdown(rep: &ArchReport, ratchet: &Ratchet) -> String {
    let upward = rep.ratcheted.keys().filter(|k| matches!(k, RatchetKey::Upward(_, _))).count();
    let peer = rep.ratcheted.keys().filter(|k| matches!(k, RatchetKey::Peer(_, _))).count();
    let bypass = rep.ratcheted.keys().filter(|k| matches!(k, RatchetKey::KernelsBypass(_))).count();
    let total_mods: usize = MODULE_LAYERS.iter().map(|l| l.members.len()).sum();

    let mut out = String::new();
    out.push_str("<!-- @generated by `cargo run -p policy --bin arch_graph -- --write`; do not edit by hand. -->\n\n");
    out.push_str("# Architecture Layer & Dependency Graph\n\n");
    out.push_str("Generated by `crates/policy` (`make arch-graph`; checked by `make arch-graph-check` and `cargo test -p policy`).\n\n");
    out.push_str("## Summary\n\n| Metric | Measured | Ratchet Cap |\n| :--- | ---: | ---: |\n");
    let _ = writeln!(out, "| Runtime crates (`C0..C3`) | 5 | 5 |");
    let _ = writeln!(out, "| Registered `rustymetal` modules (`M0..M8`) | {total_mods} | {total_mods} |");
    let _ = writeln!(out, "| Production cross-module edges | {} | - |", rep.module_edges.len());
    let _ = writeln!(out, "| Largest Tarjan SCC (`max_scc_size`) | {} | {} |", rep.max_scc_size, ratchet.max_scc_size);
    let _ = writeln!(out, "| Downward-DAG root-to-sink paths (`fm.id > tm.id`) | {} | {} |", rep.downward_dag_paths, ratchet.max_downward_dag_paths);
    let _ = writeln!(out, "| Downward-DAG transitive shortcuts | {} | - |", rep.downward_shortcut_count);
    let _ = writeln!(out, "| Ratcheted bridges (upward / peer / GPU `kernels_bypass`) | {} ({upward} / {peer} / {bypass}) | {} |", rep.ratcheted.len(), ratchet.allowed.len());
    let _ = writeln!(out, "| Hard rule violations | {} | 0 |\n", rep.hard_violations.len());

    out.push_str("## Crate Spine (`C0..C3`)\n\n```mermaid\nflowchart TD\n");
    for layer in CRATE_LAYERS {
        for &m in layer.members { let _ = writeln!(out, "  {m}[\"{}: {m}\"]", layer.code); }
    }
    for (from, to) in rep.crate_edges.keys() { let _ = writeln!(out, "  {from} --> {to}"); }
    out.push_str("```\n\n## Module Layers (`M0..M8`)\n\n");
    out.push_str("| Layer | Peer Policy | Count | Modules |\n| :--- | :--- | ---: | :--- |\n");
    for layer in MODULE_LAYERS {
        let policy = match layer.peers { PeerPolicy::Shared => "Shared", PeerPolicy::Isolated => "Isolated" };
        let mods = layer.members.iter().map(|m| format!("`{m}`")).collect::<Vec<_>>().join(", ");
        let _ = writeln!(out, "| {} ({}) | {policy} | {} | {mods} |", layer.code, layer.name, layer.members.len());
    }
    out.push_str("\n## Strongly Connected Components (`size > 1`)\n\n");
    if rep.sccs.is_empty() {
        out.push_str("None (module graph is acyclic).\n\n");
    } else {
        for (idx, comp) in rep.sccs.iter().enumerate() {
            let listed = comp.iter().map(|m| format!("`{m}`")).collect::<Vec<_>>().join(", ");
            let _ = writeln!(out, "{}. **{} modules:** {listed}", idx + 1, comp.len());
        }
        out.push('\n');
    }
    out.push_str("## Top 15 Downward-DAG Transitive Shortcuts (`fm.id > tm.id`)\n\n");
    if rep.top_shortcuts.is_empty() {
        out.push_str("None.\n\n");
    } else {
        out.push_str("| Rank | Shortcut | Layers | Paths | First Site |\n| ---: | :--- | :--- | ---: | :--- |\n");
        for (idx, sc) in rep.top_shortcuts.iter().enumerate() {
            let _ = writeln!(out, "| {} | `{}` -> `{}` | `M{}` -> `M{}` | {} | `{}` |", idx + 1, sc.from, sc.to, sc.from_layer, sc.to_layer, sc.paths, sc.site.display());
        }
        out.push('\n');
    }
    out.push_str("## Ratcheted Bridges\n\n");
    if rep.ratcheted.is_empty() {
        out.push_str("None.\n");
    } else {
        out.push_str("| Kind | Bridge | First Site |\n| :--- | :--- | :--- |\n");
        for (key, site) in &rep.ratcheted {
            let (kind, desc) = match key {
                RatchetKey::Upward(f, t) => ("upward", format!("`{f}` -> `{t}`")),
                RatchetKey::Peer(f, t) => ("peer", format!("`{f}` -> `{t}`")),
                RatchetKey::KernelsBypass(m) => ("kernels_bypass", format!("`{m}`")),
            };
            let _ = writeln!(out, "| `{kind}` | {desc} | `{}` |", site.display());
        }
    }
    out
}
