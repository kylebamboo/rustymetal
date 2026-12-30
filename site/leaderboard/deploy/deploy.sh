#!/usr/bin/env bash
# Deploy rustymetal.org static pages, leaderboard backend (`lb_server.py` + `sync_history.py`),
# and sync the latest `benchmarks/history.jsonl` release commit over passwordless `rustymetal` SSH.
#
# Defaults to the `rustymetal` SSH host alias (override with `--host` or `DEPLOY_HOST`).
set -euo pipefail

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd)

usage() {
    cat <<'EOF'
Usage: site/leaderboard/deploy/deploy.sh [OPTIONS]

Push staged rustymetal.org HTML, leaderboard server code, and benchmark history
to the server via BatchMode SSH as the `rustymetal` user, then restart the service.

Options:
  --host <SSH_HOST>       SSH host alias or user@host (default: $DEPLOY_HOST or rustymetal)
  --site-dir <DIR>        Local staged site directory containing index.html and leaderboard/index.html
                          (default: $SITE_WORK_DIR or <repo>/../rustmlx-releases/site/work)
  --history <PATH>        Path to benchmarks/history.jsonl (default: <repo>/benchmarks/history.jsonl)
  --version <VER>         Release version for backups & ci-host.json (default: Cargo.toml workspace version)
  --commit <SHA>          Sync only rows matching this commit prefix (default: latest ok commit in history)
  --all-history           Sync the entire history file without commit filtering
  --skip-site             Skip uploading index.html and leaderboard/index.html
  --skip-history          Skip updating ci-host.json and running sync_history.py
  --dry-run               Print planned operations without modifying the remote server
  -h, --help              Show this help message and exit
EOF
}

die() {
    printf 'deploy: error: %s\n' "$1" >&2
    exit 1
}

require_value() {
    if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        die "option $1 requires a non-empty value"
    fi
}

default_version() {
    awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "$REPO_ROOT/Cargo.toml"
}

DEPLOY_HOST="${DEPLOY_HOST:-rustymetal}"
SITE_USER="${SITE_USER:-rustymetal}"
SITE_GROUP="${SITE_GROUP:-www-data}"
SITE_ROOT="${SITE_ROOT:-/var/www/rustymetal.org}"
LB_DIR="${LB_DIR:-/opt/rustymetal-lb}"
DB_PATH="${DB_PATH:-/var/lib/rustymetal-lb/leaderboard.db}"
CI_HOST_PATH="${CI_HOST_PATH:-/etc/rustymetal-lb/ci-host.json}"
SERVICE_NAME="${SERVICE_NAME:-rustymetal-lb.service}"
LB_PORT="${LB_PORT:-8797}"
SITE_WORK_DIR="${SITE_WORK_DIR:-$REPO_ROOT/../rustmlx-releases/site/work}"
HISTORY_PATH="${HISTORY_PATH:-$REPO_ROOT/benchmarks/history.jsonl}"
VERSION=""
COMMIT=""
ALL_HISTORY=0
SKIP_SITE=0
SKIP_HISTORY=0
DRY_RUN=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --host)         require_value "$1" "${2:-}"; DEPLOY_HOST="$2"; shift 2 ;;
        --site-dir)     require_value "$1" "${2:-}"; SITE_WORK_DIR="$2"; shift 2 ;;
        --history)      require_value "$1" "${2:-}"; HISTORY_PATH="$2"; shift 2 ;;
        --version)      require_value "$1" "${2:-}"; VERSION="$2"; shift 2 ;;
        --commit)       require_value "$1" "${2:-}"; COMMIT="$2"; shift 2 ;;
        --all-history)  ALL_HISTORY=1; shift ;;
        --skip-site)    SKIP_SITE=1; shift ;;
        --skip-history) SKIP_HISTORY=1; shift ;;
        --dry-run)      DRY_RUN=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              printf 'deploy: error: unknown option: %s\n\n' "$1" >&2; usage >&2; exit 1 ;;
    esac
done

if [ -z "$VERSION" ]; then
    VERSION=$(default_version)
    [ -n "$VERSION" ] || die "could not determine workspace version from $REPO_ROOT/Cargo.toml"
fi

LB_SERVER_SRC="$REPO_ROOT/site/leaderboard/lb_server.py"
SYNC_HISTORY_SRC="$REPO_ROOT/site/leaderboard/sync_history.py"
[ -f "$LB_SERVER_SRC" ] || die "missing $LB_SERVER_SRC"
[ -f "$SYNC_HISTORY_SRC" ] || die "missing $SYNC_HISTORY_SRC"

if [ "$SKIP_SITE" -eq 0 ]; then
    INDEX_SRC="$SITE_WORK_DIR/index.html"
    LB_INDEX_SRC="$SITE_WORK_DIR/leaderboard/index.html"
    [ -f "$INDEX_SRC" ] || die "missing staged index: $INDEX_SRC"
    [ -f "$LB_INDEX_SRC" ] || die "missing staged leaderboard index: $LB_INDEX_SRC"
fi

TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/rustymetal-deploy.XXXXXX")
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

STAGED_HISTORY="$TMP_DIR/history-sync.jsonl"
HISTORY_ROW_COUNT=0
if [ "$SKIP_HISTORY" -eq 0 ]; then
    [ -f "$HISTORY_PATH" ] || die "missing history file: $HISTORY_PATH"
    if [ "$ALL_HISTORY" -eq 1 ]; then
        cp "$HISTORY_PATH" "$STAGED_HISTORY"
        HISTORY_ROW_COUNT=$(wc -l < "$STAGED_HISTORY" | tr -d '[:space:]')
        COMMIT="all"
    else
        eval "$(python3 - "$HISTORY_PATH" "$STAGED_HISTORY" "$COMMIT" <<'PY'
import json, shlex, sys

src, dst, wanted = sys.argv[1], sys.argv[2], sys.argv[3].strip().lower()
ok_rows = []
with open(src, "r", encoding="utf-8") as fh:
    for raw in fh:
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("status") == "ok":
            ok_rows.append((line, row))

if not ok_rows:
    raise SystemExit("no status=='ok' rows in history.jsonl")

if not wanted:
    last = ok_rows[-1][1]
    wanted = str(last.get("commit_short") or last.get("commit", "")[:8]).strip().lower()

matched = [
    line for line, row in ok_rows
    if str(row.get("commit", "")).strip().lower().startswith(wanted)
    or str(row.get("commit_short", "")).strip().lower().startswith(wanted)
]
if not matched:
    raise SystemExit(f"no status=='ok' rows matching commit prefix '{wanted}'")

with open(dst, "w", encoding="utf-8") as out:
    out.write("\n".join(matched) + "\n")

print(f"COMMIT={shlex.quote(wanted)}")
print(f"HISTORY_ROW_COUNT={len(matched)}")
PY
)"
    fi
fi

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)
printf '== Target: %s (version %s)\n' "$DEPLOY_HOST" "$VERSION"
if [ "$SKIP_SITE" -eq 0 ]; then
    printf '   site:    %s -> %s\n' "$SITE_WORK_DIR" "$SITE_ROOT"
fi
printf '   backend: %s -> %s\n' "$REPO_ROOT/site/leaderboard" "$LB_DIR"
if [ "$SKIP_HISTORY" -eq 0 ]; then
    printf '   history: %s row(s) (commit=%s) -> %s\n' "$HISTORY_ROW_COUNT" "$COMMIT" "$DB_PATH"
fi

if ! ssh "${SSH_OPTS[@]}" "$DEPLOY_HOST" 'true'; then
    die "passwordless BatchMode SSH to '$DEPLOY_HOST' failed; verify ~/.ssh/config and remote authorized_keys"
fi

if [ "$DRY_RUN" -eq 1 ]; then
    printf '== [dry-run] SSH check succeeded; skipping remote writes and service restart.\n'
    exit 0
fi

printf '== Creating remote pre-%s backups\n' "$VERSION"
ssh "${SSH_OPTS[@]}" "$DEPLOY_HOST" \
    "VERSION='$VERSION' SITE_ROOT='$SITE_ROOT' DB_PATH='$DB_PATH' CI_HOST_PATH='$CI_HOST_PATH' bash -s" <<'EOF'
set -euo pipefail
if [ -f "$SITE_ROOT/index.html" ] && [ ! -f "$SITE_ROOT/index.html.bak-pre-$VERSION" ]; then
    cp -p "$SITE_ROOT/index.html" "$SITE_ROOT/index.html.bak-pre-$VERSION"
fi
if [ -f "$SITE_ROOT/leaderboard/index.html" ] && [ ! -f "$SITE_ROOT/leaderboard/index.html.bak-pre-$VERSION" ]; then
    cp -p "$SITE_ROOT/leaderboard/index.html" "$SITE_ROOT/leaderboard/index.html.bak-pre-$VERSION"
fi
if [ -f "$DB_PATH" ] && [ ! -f "$DB_PATH.bak-pre-$VERSION" ]; then
    sqlite3 "$DB_PATH" ".backup '$DB_PATH.bak-pre-$VERSION'"
    chmod 0600 "$DB_PATH.bak-pre-$VERSION"
fi
EOF

if [ "$SKIP_SITE" -eq 0 ]; then
    printf '== Uploading static pages\n'
    scp "${SSH_OPTS[@]}" "$INDEX_SRC" "$DEPLOY_HOST:$SITE_ROOT/index.html"
    scp "${SSH_OPTS[@]}" "$LB_INDEX_SRC" "$DEPLOY_HOST:$SITE_ROOT/leaderboard/index.html"
fi

printf '== Uploading leaderboard backend\n'
scp "${SSH_OPTS[@]}" "$LB_SERVER_SRC" "$DEPLOY_HOST:$LB_DIR/lb_server.py"
scp "${SSH_OPTS[@]}" "$SYNC_HISTORY_SRC" "$DEPLOY_HOST:$LB_DIR/sync_history.py"

REMOTE_HISTORY=""
if [ "$SKIP_HISTORY" -eq 0 ]; then
    REMOTE_HISTORY="/tmp/rustymetal-history-sync-$$.jsonl"
    printf '== Uploading filtered history (%s rows, commit=%s)\n' "$HISTORY_ROW_COUNT" "$COMMIT"
    scp "${SSH_OPTS[@]}" "$STAGED_HISTORY" "$DEPLOY_HOST:$REMOTE_HISTORY"
fi

printf '== Applying permissions, syncing DB, and restarting %s\n' "$SERVICE_NAME"
ssh "${SSH_OPTS[@]}" "$DEPLOY_HOST" \
    "VERSION='$VERSION' SITE_USER='$SITE_USER' SITE_GROUP='$SITE_GROUP' SITE_ROOT='$SITE_ROOT' LB_DIR='$LB_DIR' DB_PATH='$DB_PATH' CI_HOST_PATH='$CI_HOST_PATH' SERVICE_NAME='$SERVICE_NAME' LB_PORT='$LB_PORT' SKIP_SITE='$SKIP_SITE' SKIP_HISTORY='$SKIP_HISTORY' REMOTE_HISTORY='$REMOTE_HISTORY' bash -s" <<'EOF'
set -euo pipefail

if [ "$SKIP_SITE" -eq 0 ]; then
    sudo chown "$SITE_USER:$SITE_GROUP" "$SITE_ROOT/index.html" "$SITE_ROOT/leaderboard/index.html"
    sudo chmod 0644 "$SITE_ROOT/index.html" "$SITE_ROOT/leaderboard/index.html"
fi
sudo chown "$SITE_USER:$SITE_GROUP" "$LB_DIR/lb_server.py" "$LB_DIR/sync_history.py"
sudo chmod 0755 "$LB_DIR/lb_server.py" "$LB_DIR/sync_history.py"

if [ "$SKIP_HISTORY" -eq 0 ]; then
    sudo python3 - "$CI_HOST_PATH" "$VERSION" <<'PY'
import json, pathlib, shutil, sys

cfg_path = pathlib.Path(sys.argv[1])
target_ver = sys.argv[2]
data = json.loads(cfg_path.read_text(encoding="utf-8"))
old_ver = str(data.get("rustymetal_version", "")).strip()
if old_ver != target_ver:
    if old_ver:
        bak = cfg_path.with_name(f"{cfg_path.name}.bak-{old_ver}")
        if not bak.exists():
            shutil.copy2(cfg_path, bak)
    data["rustymetal_version"] = target_ver
    cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {cfg_path}: rustymetal_version {old_ver} -> {target_ver}")
else:
    print(f"{cfg_path} already at rustymetal_version={target_ver}")
PY

    python3 "$LB_DIR/sync_history.py" --history "$REMOTE_HISTORY" --db "$DB_PATH" --ci-host "$CI_HOST_PATH"
    rm -f "$REMOTE_HISTORY"
fi

sudo systemctl restart "$SERVICE_NAME"
sudo systemctl is-active --quiet "$SERVICE_NAME"

for _ in 1 2 3 4 5 6 7 8 9 10; do
    if curl -sf "http://127.0.0.1:${LB_PORT}/api/v1/leaderboard?limit=1" >/dev/null; then
        printf 'Service %s is active and healthy on 127.0.0.1:%s\n' "$SERVICE_NAME" "$LB_PORT"
        exit 0
    fi
    sleep 0.5
done
printf 'deploy: error: %s did not respond on 127.0.0.1:%s\n' "$SERVICE_NAME" "$LB_PORT" >&2
exit 1
EOF
