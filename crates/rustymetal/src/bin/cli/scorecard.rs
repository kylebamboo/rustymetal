//! Pure zero-I/O Consumer ScoreCard (`PublicScoreCard` + `FeelTier`) with 1:1 parity to
//! live `rustymetal.org/js/leaderboard.js?v=0.4.2`.
//!
//! Strictly client-derived presentation: emitted FIRST in terminal & `--markdown` output and
//! as a sibling `"scorecard"` (`"scorecard_version": "scorecard-v1"`) object in local
//! `rustymetal bench --json`. NEVER included in `rustymetal-lb-v1` payloads or `payload_sha256`.

use rustymetal::json::Json;

pub const SCORECARD_VERSION: &str = "scorecard-v1";

/// Verbatim TUI stamina line in quick mode (no `--ctx 32768` long-context decode).
pub const QUICK_MODE_STAMINA_TUI: &str =
    "Long-Project Stamina: N/A (quick mode — run with --ctx 32768)";

const EVERYDAY_MAX_GB: f64 = 6.2;
const PRO_MAX_GB: f64 = 25.0;

/// Weight-class bracket determined by decimal `file_bytes / 1e9` (`<=` upper bounds).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WeightClass {
    Everyday,
    Pro,
    Ultra,
}

impl WeightClass {
    /// Classify a model strictly by decimal `file_bytes / 1e9` (not `active_bytes`).
    pub fn from_file_bytes(file_bytes: u64) -> Self {
        let gb = file_bytes as f64 / 1e9;
        if gb <= EVERYDAY_MAX_GB {
            Self::Everyday
        } else if gb <= PRO_MAX_GB {
            Self::Pro
        } else {
            Self::Ultra
        }
    }

    /// Reference `(ref_pp, ref_tg)` anchors for the 1,000-point baseline.
    pub const fn reference_anchors(self) -> (f64, f64) {
        match self {
            Self::Everyday => (450.0, 45.0),
            Self::Pro => (250.0, 22.0),
            Self::Ultra => (140.0, 12.0),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Everyday => "everyday",
            Self::Pro => "pro",
            Self::Ultra => "ultra",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Everyday => "Everyday",
            Self::Pro => "Pro",
            Self::Ultra => "Ultra",
        }
    }
}

/// Interactive feel tier derived from estimated 5-page turn time and writing speed.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FeelTier {
    Instant,
    Snappy,
    Conversational,
    Heavy,
}

impl FeelTier {
    /// Total cascade matching live `rustymetal.org/js/leaderboard.js?v=0.4.2`.
    pub fn classify(turn_sec: f64, write_words_per_s: f64) -> Self {
        if turn_sec < 2.5 && write_words_per_s >= 90.0 {
            Self::Instant
        } else if turn_sec <= 6.0 && write_words_per_s >= 35.0 {
            Self::Snappy
        } else if turn_sec <= 15.0 && write_words_per_s >= 15.0 {
            Self::Conversational
        } else {
            Self::Heavy
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Instant => "instant",
            Self::Snappy => "snappy",
            Self::Conversational => "conversational",
            Self::Heavy => "heavy",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Instant => "Instant",
            Self::Snappy => "Snappy",
            Self::Conversational => "Conversational",
            Self::Heavy => "Heavy",
        }
    }
}

/// Telemetry inputs to [`compute_scorecard`].
#[derive(Clone, Debug)]
pub struct ScoreCardInput<'a> {
    pub file_bytes: u64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub decode_long_tps: Option<f64>,
    pub ctx_len: usize,
    pub swap_mb: f64,
    pub kv_quant: &'a str,
    pub spec_mode: &'a str,
    /// True when local NVMe SSD offload streaming is active (stays local; never sent to lb-v1).
    pub ssd_overflow: bool,
}

/// Derived consumer-facing ScoreCard (`scorecard-v1`).
#[derive(Clone, Debug, PartialEq)]
pub struct PublicScoreCard {
    pub scorecard_version: &'static str,
    pub weight_class: WeightClass,
    pub score: u32,
    pub quick_mode: bool,
    pub feel_tier: FeelTier,
    pub read_pages_per_s: f64,
    pub pdf_20pg_sec: f64,
    pub write_words_per_s: f64,
    pub human_read_mult: f64,
    pub stamina_32k_pct: Option<f64>,
    pub turn_sec: f64,
    pub pills: Vec<String>,
}

/// Compute [`PublicScoreCard`] from local benchmark telemetry.
///
/// Fails closed if `prefill_tps` or `decode_tps` is non-finite or `<= 0.0`.
pub fn compute_scorecard(input: &ScoreCardInput<'_>) -> Result<PublicScoreCard, String> {
    let pp = input.prefill_tps;
    let tg = input.decode_tps;
    if !(pp.is_finite() && pp > 0.0 && tg.is_finite() && tg > 0.0) {
        return Err(format!(
            "bench: cannot compute scorecard: non-positive or non-finite throughput (pp={pp}, tg={tg})"
        ));
    }

    let weight_class = WeightClass::from_file_bytes(input.file_bytes);
    let (ref_pp, ref_tg) = weight_class.reference_anchors();
    let r = (pp / ref_pp).max(1e-6);
    let w = (tg / ref_tg).max(1e-6);

    let long_valid = input
        .decode_long_tps
        .filter(|l| input.ctx_len >= 32768 && l.is_finite() && *l > 0.0);

    let (score, quick_mode, stamina_32k_pct) = match long_valid {
        Some(l) => {
            let s = (l / (ref_tg * 0.85)).max(1e-6);
            let raw = 1000.0 * (0.30 * r.ln() + 0.50 * w.ln() + 0.20 * s.ln()).exp();
            (raw.round() as u32, false, Some(100.0 * (l / tg)))
        }
        None => {
            let raw = 1000.0 * (0.375 * r.ln() + 0.625 * w.ln()).exp();
            (raw.round() as u32, true, None)
        }
    };

    let read_pages_per_s = pp / 400.0;
    let pdf_20pg_sec = 20.0 / read_pages_per_s.max(0.01);
    let write_words_per_s = tg * 0.75;
    let human_read_mult = write_words_per_s / 4.2;
    let turn_sec = (2000.0 / pp) + (250.0 / tg);
    let feel_tier = FeelTier::classify(turn_sec, write_words_per_s);

    let mut pills = Vec::new();
    if input.spec_mode != "none" && !input.spec_mode.is_empty() {
        pills.push("Turbo".to_string());
    } else {
        pills.push("Standard".to_string());
    }
    if input.kv_quant.eq_ignore_ascii_case("tq4") {
        pills.push("4× Memory Saver".to_string());
    }
    if input.ssd_overflow {
        pills.push("SSD Overflow".to_string());
    }
    if input.swap_mb.is_finite() && input.swap_mb <= 1.0 {
        pills.push("0 MB SWAP".to_string());
    }

    Ok(PublicScoreCard {
        scorecard_version: SCORECARD_VERSION,
        weight_class,
        score,
        quick_mode,
        feel_tier,
        read_pages_per_s,
        pdf_20pg_sec,
        write_words_per_s,
        human_read_mult,
        stamina_32k_pct,
        turn_sec,
        pills,
    })
}

fn fmt_num_json(v: f64, decimals: usize) -> Json {
    let s = format!("{v:.decimals$}");
    let normalized = if s == "-0.0" || s == "-0.00" || s == "-0.000" {
        format!("{:.decimals$}", 0.0_f64)
    } else {
        s
    };
    rustymetal::json::parse(&normalized).unwrap_or(Json::Null)
}

/// Convert [`PublicScoreCard`] to a sibling JSON object for local `bench --json`.
pub fn to_json(card: &PublicScoreCard) -> Json {
    Json::Object(vec![
        ("scorecard_version".into(), Json::String(card.scorecard_version.into())),
        ("weight_class".into(), Json::String(card.weight_class.as_str().into())),
        ("score".into(), Json::from_u64(u64::from(card.score))),
        ("quick_mode".into(), Json::Bool(card.quick_mode)),
        ("feel_tier".into(), Json::String(card.feel_tier.as_str().into())),
        ("read_pages_per_s".into(), fmt_num_json(card.read_pages_per_s, 3)),
        ("pdf_20pg_sec".into(), fmt_num_json(card.pdf_20pg_sec, 3)),
        ("write_words_per_s".into(), fmt_num_json(card.write_words_per_s, 3)),
        ("human_read_mult".into(), fmt_num_json(card.human_read_mult, 3)),
        (
            "stamina_32k_pct".into(),
            card.stamina_32k_pct
                .map_or(Json::Null, |v| fmt_num_json(v, 3)),
        ),
        ("turn_sec".into(), fmt_num_json(card.turn_sec, 3)),
        (
            "pills".into(),
            Json::Array(card.pills.iter().cloned().map(Json::String).collect()),
        ),
    ])
}

/// Render [`PublicScoreCard`] for terminal display (honors `NO_COLOR` / non-TTY ASCII mode).
pub fn render_terminal(card: &PublicScoreCard, model_name: &str, color: bool, ascii: bool) -> String {
    let (bold, accent, dim, reset) = if color {
        ("\x1b[1m", "\x1b[33;1m", "\x1b[2m", "\x1b[0m")
    } else {
        ("", "", "", "")
    };
    let mult_sym = if ascii { "x" } else { "×" };
    let pills_display: Vec<String> = card
        .pills
        .iter()
        .map(|p| {
            let txt = if ascii { p.replace('×', "x") } else { p.clone() };
            format!("[{txt}]")
        })
        .collect();
    let mode_tag = if card.quick_mode { "quick" } else { "full 32K" };
    let sep = if ascii { "-" } else { "─" }.repeat(62);

    let mut out = String::new();
    out.push_str(&format!("{bold}RustyMetal ScoreCard{reset}  {dim}({model_name}){reset}\n"));
    out.push_str(&format!("{sep}\n"));
    out.push_str(&format!(
        "  Score:                  {accent}{}{reset}  ({} class, {mode_tag})\n",
        card.score,
        card.weight_class.label()
    ));
    out.push_str(&format!(
        "  Feel:                   {bold}{}{reset}  (est. 5-page turn: {:.2}s)\n",
        card.feel_tier.label(),
        card.turn_sec
    ));
    out.push_str(&format!(
        "  Reading Speed:          {:.1} pages/s  (20-pg PDF in {:.1}s)\n",
        card.read_pages_per_s, card.pdf_20pg_sec
    ));
    out.push_str(&format!(
        "  Writing Speed:          {:.1} words/s  ({:.1}{mult_sym} human reading)\n",
        card.write_words_per_s, card.human_read_mult
    ));
    match card.stamina_32k_pct {
        Some(pct) => {
            out.push_str(&format!(
                "  Long-Project Stamina:   {pct:.1}% speed kept at 32K\n"
            ));
        }
        None => {
            out.push_str(&format!("  {QUICK_MODE_STAMINA_TUI}\n"));
        }
    }
    out.push_str(&format!("  Badges:                 {}\n", pills_display.join(" ")));
    out.push_str(&format!("{sep}\n"));
    out
}

/// Render [`PublicScoreCard`] as a GitHub-flavored Markdown summary table (printed FIRST).
pub fn render_markdown(card: &PublicScoreCard, model_name: &str) -> String {
    let stamina = match card.stamina_32k_pct {
        Some(pct) => format!("{pct:.1}% speed kept at 32K"),
        None => "N/A (quick mode — run with `--ctx 32768`)".into(),
    };
    let mode_tag = if card.quick_mode { "quick" } else { "full 32K" };
    let pills = card
        .pills
        .iter()
        .map(|p| format!("`{p}`"))
        .collect::<Vec<_>>()
        .join(" ");
    format!(
        "### RustyMetal ScoreCard — `{model_name}`\n\n\
         | Metric | Value |\n\
         |---|---|\n\
         | **RustyMetal Score** | **{}** ({} class, {mode_tag}) |\n\
         | **Feel Tier** | **{}** (est. 5-page turn: {:.2}s) |\n\
         | **Reading Speed** | {:.1} pages/s (20-pg PDF in {:.1}s) |\n\
         | **Writing Speed** | {:.1} words/s ({:.1}× human reading) |\n\
         | **Long-Project Stamina** | {stamina} |\n\
         | **Badges** | {pills} |\n",
        card.score,
        card.weight_class.label(),
        card.feel_tier.label(),
        card.turn_sec,
        card.read_pages_per_s,
        card.pdf_20pg_sec,
        card.write_words_per_s,
        card.human_read_mult,
    )
}
