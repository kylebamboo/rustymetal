//! Curated model catalog for Apple Silicon RAM tiers (`8-18` through `96-128+ GB`).
//!
//! All download URLs stay strictly inside the HTTPS Hugging Face allowlist enforced by
//! `cli::curl`. `sha256` is enforced automatically whenever pinned on a catalog entry or
//! provided via `--sha256`.

/// A curated model entry selectable by short slug in `rustymetal models pull <id>` and
/// recommended by `rustymetal doctor` / `rustymetal setup`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub family: &'static str,
    pub quant: &'static str,
    pub format: &'static str,
    pub ram_tier_gb: u64,
    pub size_bytes: u64,
    pub repo: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub sha256: Option<&'static str>,
    pub description: &'static str,
}

const GB: u64 = 1_000_000_000;

pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: "qwen3-4b",
        name: "Qwen3 4B",
        family: "qwen3",
        quant: "Q4_K_M",
        format: "gguf",
        ram_tier_gb: 8,
        size_bytes: 2_500_000_000,
        repo: "Qwen/Qwen3-4B-GGUF",
        filename: "Qwen3-4B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
        sha256: None,
        description: "Fast everyday dense model for 8-18 GB Macs",
    },
    CatalogEntry {
        id: "gemma4-e4b",
        name: "Gemma 4 E4B",
        family: "gemma4",
        quant: "Q4_K_M",
        format: "gguf",
        ram_tier_gb: 8,
        size_bytes: 3_600_000_000,
        repo: "unsloth/gemma-4-E4B-it-GGUF",
        filename: "gemma-4-E4B-it-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf",
        sha256: None,
        description: "Compact Gemma 4 with per-layer embeddings for 8-18 GB Macs",
    },
    CatalogEntry {
        id: "lfm2-8b-a1b",
        name: "LFM2 8B-A1B",
        family: "lfm2",
        quant: "Q4_K_M",
        format: "gguf",
        ram_tier_gb: 16,
        size_bytes: 5_000_000_000,
        repo: "LiquidAI/LFM2-8B-A1B-GGUF",
        filename: "LFM2-8B-A1B-Q4_K_M.gguf",
        url: "https://huggingface.co/LiquidAI/LFM2-8B-A1B-GGUF/resolve/main/LFM2-8B-A1B-Q4_K_M.gguf",
        sha256: None,
        description: "Hybrid ShortConv + sparse MoE with very fast decode on 16-18 GB Macs",
    },
    CatalogEntry {
        id: "qwen3-8b",
        name: "Qwen3 8B",
        family: "qwen3",
        quant: "Q4_K_M",
        format: "gguf",
        ram_tier_gb: 16,
        size_bytes: 5_030_000_000,
        repo: "Qwen/Qwen3-8B-GGUF",
        filename: "Qwen3-8B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
        sha256: None,
        description: "Balanced general coding and chat default for 16-24 GB Macs",
    },
    CatalogEntry {
        id: "qwen3-14b",
        name: "Qwen3 14B",
        family: "qwen3",
        quant: "Q4_K_M",
        format: "gguf",
        ram_tier_gb: 24,
        size_bytes: 9_000_000_000,
        repo: "Qwen/Qwen3-14B-GGUF",
        filename: "Qwen3-14B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf",
        sha256: None,
        description: "Strong dense reasoning and coding for 24 GB Macs",
    },
    CatalogEntry {
        id: "gemma4-26b-a4b",
        name: "Gemma 4 26B-A4B",
        family: "gemma4",
        quant: "Q4_K_M",
        format: "gguf",
        ram_tier_gb: 32,
        size_bytes: 16_500_000_000,
        repo: "unsloth/gemma-4-26B-A4B-it-GGUF",
        filename: "gemma-4-26B-A4B-it-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-Q4_K_M.gguf",
        sha256: None,
        description: "Sparse MoE Gemma 4 (4B active) for 32-36 GB Macs",
    },
    CatalogEntry {
        id: "muse-glimmer-1.5",
        name: "Muse Glimmer 1.5 30B",
        family: "muse",
        quant: "Q4_K_M",
        format: "gguf",
        ram_tier_gb: 32,
        size_bytes: 18_500_000_000,
        repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        filename: "Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        sha256: None,
        description: "Hybrid MoE coding and long-context model for 32-48 GB Macs",
    },
    CatalogEntry {
        id: "qwen3-32b",
        name: "Qwen3 32B",
        family: "qwen3",
        quant: "Q4_K_M",
        format: "gguf",
        ram_tier_gb: 36,
        size_bytes: 19_800_000_000,
        repo: "Qwen/Qwen3-32B-GGUF",
        filename: "Qwen3-32B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-32B-GGUF/resolve/main/Qwen3-32B-Q4_K_M.gguf",
        sha256: None,
        description: "Flagship dense 32B model for 36-48 GB Macs",
    },
    CatalogEntry {
        id: "deepseek-r1-70b",
        name: "DeepSeek-R1 Distill 70B",
        family: "llama",
        quant: "Q4_K_M",
        format: "gguf",
        ram_tier_gb: 64,
        size_bytes: 42_500_000_000,
        repo: "bartowski/DeepSeek-R1-Distill-Llama-70B-GGUF",
        filename: "DeepSeek-R1-Distill-Llama-70B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Llama-70B-GGUF/resolve/main/DeepSeek-R1-Distill-Llama-70B-Q4_K_M.gguf",
        sha256: None,
        description: "Large reasoning model for 64 GB+ Macs",
    },
    CatalogEntry {
        id: "qwen4-95b-a6b",
        name: "Qwen4 95B-A6B",
        family: "qwen4",
        quant: "Q4_K_M",
        format: "gguf",
        ram_tier_gb: 96,
        size_bytes: 58 * GB,
        repo: "Qwen/Qwen4-95B-A6B-GGUF",
        filename: "Qwen4-95B-A6B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen4-95B-A6B-GGUF/resolve/main/Qwen4-95B-A6B-Q4_K_M.gguf",
        sha256: None,
        description: "Frontier sparse MoE + QSA/PLE model for 96-128+ GB Macs",
    },
];

/// All curated catalog entries.
pub fn all() -> &'static [CatalogEntry] {
    CATALOG
}

/// Find a catalog entry by short slug (`id`) or exact `filename` (case-insensitive).
pub fn find(query: &str) -> Option<&'static CatalogEntry> {
    let q = query.trim();
    CATALOG
        .iter()
        .find(|e| e.id.eq_ignore_ascii_case(q) || e.filename.eq_ignore_ascii_case(q))
}

/// Human-readable RAM tier bucket matching `rustymetal setup` / `doctor`.
pub fn ram_tier_label(ram_gb: u64) -> &'static str {
    match ram_gb {
        0..=18 => "8-18 GB",
        19..=28 => "24 GB",
        29..=40 => "32-36 GB",
        41..=56 => "48 GB",
        57..=80 => "64 GB",
        _ => "96-128+ GB",
    }
}

/// Recommended catalog entries for a host with `ram_gb` unified memory, ordered largest-fitting first.
pub fn recommended_for_ram_gb(ram_gb: u64) -> Vec<&'static CatalogEntry> {
    let mut matching: Vec<&'static CatalogEntry> = CATALOG
        .iter()
        .filter(|e| e.ram_tier_gb <= ram_gb)
        .collect();
    if matching.is_empty() {
        return CATALOG.iter().take(2).collect();
    }
    matching.sort_by(|a, b| b.ram_tier_gb.cmp(&a.ram_tier_gb).then_with(|| b.size_bytes.cmp(&a.size_bytes)));
    matching.truncate(4);
    matching
}

/// Format byte size in decimal GB/MB for consumer CLI tables.
pub fn format_size(bytes: u64) -> String {
    if bytes >= GB {
        format!("{:.1} GB", bytes as f64 / GB as f64)
    } else if bytes >= 1_000_000 {
        format!("{:.1} MB", bytes as f64 / 1_000_000.0)
    } else if bytes >= 1_000 {
        format!("{:.1} KB", bytes as f64 / 1_000.0)
    } else {
        format!("{bytes} B")
    }
}
