-- rustymetal-lb-v1 SQLite schema (WAL + NORMAL sync + foreign_keys=ON + busy_timeout=5000)
-- Pure SQLite 3 stdlib schema; zero external extensions or database dependencies.

PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS submissions (
    id                 TEXT PRIMARY KEY CHECK (length(id) = 16 AND id GLOB '[0-9a-f]*'),
    schema_version     TEXT NOT NULL DEFAULT 'rustymetal-lb-v1' CHECK (schema_version = 'rustymetal-lb-v1'),
    submitted_at       INTEGER NOT NULL CHECK (submitted_at >= 0),
    client_ts          INTEGER NOT NULL CHECK (client_ts >= 0),
    provenance_tier    TEXT NOT NULL CHECK (provenance_tier IN ('official_ci', 'verified_audit', 'community_cli')),
    dedup_key          TEXT NOT NULL,

    -- Hardware metadata
    chip               TEXT NOT NULL,
    model_id           TEXT NOT NULL,
    ram_gb             INTEGER NOT NULL CHECK (ram_gb IN (8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)),
    macos_version      TEXT NOT NULL,
    gpu_cores          INTEGER NOT NULL CHECK (gpu_cores > 0),

    -- Engine metadata
    rustymetal_version TEXT NOT NULL,
    git_sha            TEXT NOT NULL,
    exec_mode          TEXT NOT NULL CHECK (exec_mode IN ('fast', 'exact', 't2')),
    kv_quant           TEXT NOT NULL,
    spec_mode          TEXT NOT NULL,

    -- Model metadata (active_bytes <= file_bytes; equals file_bytes for dense models)
    model_name         TEXT NOT NULL,
    model_family       TEXT NOT NULL,
    quant              TEXT NOT NULL,
    format             TEXT NOT NULL CHECK (format IN ('gguf', 'safetensors')),
    file_bytes         INTEGER NOT NULL CHECK (file_bytes > 0),
    active_bytes       INTEGER NOT NULL CHECK (active_bytes > 0 AND active_bytes <= file_bytes),

    -- Canonical 3dp-rounded performance & memory telemetry
    decode_tps         REAL NOT NULL CHECK (decode_tps >= 0.0 AND decode_tps <= 1500.0),
    decode_long_tps    REAL CHECK (decode_long_tps IS NULL OR (decode_long_tps >= 0.0 AND decode_long_tps <= 1500.0)),
    prefill_tps        REAL NOT NULL CHECK (prefill_tps >= 0.0),
    ctx_len            INTEGER NOT NULL CHECK (ctx_len > 0),
    hot_ttft_ms        REAL CHECK (hot_ttft_ms IS NULL OR hot_ttft_ms >= 0.0),
    peak_rss_mb        REAL NOT NULL CHECK (peak_rss_mb >= 0.0),
    swap_mb            REAL NOT NULL CHECK (swap_mb >= 0.0),
    llama_cpp_ratio    REAL CHECK (llama_cpp_ratio IS NULL OR llama_cpp_ratio >= 0.0),

    -- Cryptographic evaluation & payload proofs
    eval_suite_version TEXT,
    eval_passed        INTEGER NOT NULL CHECK (eval_passed >= 0 AND eval_passed <= eval_total),
    eval_total         INTEGER NOT NULL CHECK (eval_total IN (0, 4)),
    eval_sha256        TEXT CHECK (eval_sha256 IS NULL OR (length(eval_sha256) = 64 AND eval_sha256 GLOB '[0-9a-f]*')),
    payload_sha256     TEXT NOT NULL UNIQUE CHECK (length(payload_sha256) = 64 AND payload_sha256 GLOB '[0-9a-f]*'),

    -- Moderation flag (0 = public, 1 = hidden)
    hidden             INTEGER NOT NULL DEFAULT 0 CHECK (hidden IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_submissions_decode_tps
    ON submissions (hidden, decode_tps DESC, submitted_at DESC);

CREATE INDEX IF NOT EXISTS idx_submissions_chip_model
    ON submissions (hidden, chip, ram_gb, model_name, quant);

CREATE INDEX IF NOT EXISTS idx_submissions_submitted_at
    ON submissions (hidden, submitted_at DESC);

CREATE INDEX IF NOT EXISTS idx_submissions_dedup_key
    ON submissions (dedup_key);

CREATE TABLE IF NOT EXISTS eval_proofs (
    submission_id    TEXT NOT NULL REFERENCES submissions(id) ON DELETE CASCADE,
    gate_id          TEXT NOT NULL CHECK (gate_id IN ('code', 'math', 'tool_call', 'niah')),
    suite_version    TEXT NOT NULL CHECK (suite_version = 'eval-v1'),
    passed           INTEGER NOT NULL CHECK (passed IN (0, 1)),
    tokens_generated INTEGER NOT NULL CHECK (tokens_generated >= 0),
    elapsed_ms       REAL NOT NULL CHECK (elapsed_ms >= 0.0),
    output_sha256    TEXT NOT NULL CHECK (length(output_sha256) = 64 AND output_sha256 GLOB '[0-9a-f]*'),
    PRIMARY KEY (submission_id, gate_id)
);

-- Privacy-preserving token bucket keyed solely by HMAC-SHA256(daily_ram_salt, ip_or_v6_64)[:32].
-- Rows from prior UTC days are purged on midnight salt rotation (`DELETE FROM rate_limits WHERE day != ?`).
CREATE TABLE IF NOT EXISTS rate_limits (
    bucket_hash TEXT PRIMARY KEY CHECK (length(bucket_hash) = 32 AND bucket_hash GLOB '[0-9a-f]*'),
    day         TEXT NOT NULL,
    tokens      REAL NOT NULL CHECK (tokens >= 0.0),
    updated_at  REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rate_limits_day
    ON rate_limits (day);

CREATE VIEW IF NOT EXISTS v_leaderboard_public AS
SELECT
    id,
    schema_version,
    submitted_at,
    client_ts,
    provenance_tier,
    dedup_key,
    chip,
    model_id,
    ram_gb,
    macos_version,
    gpu_cores,
    rustymetal_version,
    git_sha,
    exec_mode,
    kv_quant,
    spec_mode,
    model_name,
    model_family,
    quant,
    format,
    file_bytes,
    active_bytes,
    decode_tps,
    decode_long_tps,
    prefill_tps,
    ctx_len,
    hot_ttft_ms,
    peak_rss_mb,
    swap_mb,
    llama_cpp_ratio,
    eval_suite_version,
    eval_passed,
    eval_total,
    eval_sha256,
    payload_sha256,
    CASE
        WHEN eval_total = 4 AND eval_passed = 4 AND eval_sha256 IS NOT NULL THEN 1
        ELSE 0
    END AS eval_verified,
    CASE
        WHEN swap_mb <= 0.0 THEN 1
        ELSE 0
    END AS zero_swap,
    ROUND((decode_tps * active_bytes) / 1000000000.0, 3) AS active_bw_gbps
FROM submissions
WHERE hidden = 0;

CREATE VIEW IF NOT EXISTS v_best_per_chip_model AS
SELECT
    id,
    schema_version,
    submitted_at,
    client_ts,
    provenance_tier,
    dedup_key,
    chip,
    model_id,
    ram_gb,
    macos_version,
    gpu_cores,
    rustymetal_version,
    git_sha,
    exec_mode,
    kv_quant,
    spec_mode,
    model_name,
    model_family,
    quant,
    format,
    file_bytes,
    active_bytes,
    decode_tps,
    decode_long_tps,
    prefill_tps,
    ctx_len,
    hot_ttft_ms,
    peak_rss_mb,
    swap_mb,
    llama_cpp_ratio,
    eval_suite_version,
    eval_passed,
    eval_total,
    eval_sha256,
    payload_sha256,
    eval_verified,
    zero_swap,
    active_bw_gbps
FROM (
    SELECT
        p.*,
        ROW_NUMBER() OVER (
            PARTITION BY p.chip, p.ram_gb, p.model_name, p.quant, p.format
            ORDER BY p.eval_verified DESC, p.decode_tps DESC, p.submitted_at DESC, p.id ASC
        ) AS rn
    FROM v_leaderboard_public AS p
)
WHERE rn = 1;
