#!/bin/sh
# Package, sign, verify, and optionally notarize macOS Apple Silicon release artifacts
# (`rustymetal` CLI + versioned `librustymetal_capi.0.dylib` + `rustymetal.h` + `rustymetal.pc`).
#
# Defaults to dry-run mode whenever no signing identity is supplied via `--identity` or
# `CODESIGN_IDENTITY` / `APPLE_SIGNING_IDENTITY`. Never embeds keys, passwords, or team secrets.
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/.." && pwd)

usage() {
    cat <<'EOF'
Usage: scripts/sign-release.sh [OPTIONS]

Package, codesign, verify, and optionally notarize macOS release artifacts for RustyMetal.
When no signing identity is provided (neither --identity nor CODESIGN_IDENTITY /
APPLE_SIGNING_IDENTITY), runs in dry-run mode: builds/stages/verifies Mach-O install names,
exported symbols, archives, and SHA-256 checksums without Developer ID signing or notarization.

Options:
  --identity <ID>            Developer ID Application signing identity
                             (env: CODESIGN_IDENTITY or APPLE_SIGNING_IDENTITY)
  --notary-profile <NAME>    Keychain profile name for `xcrun notarytool submit`
                             (env: NOTARY_PROFILE)
  --version <VER>            Release version string (default: workspace version in Cargo.toml)
  --out-dir <DIR>            Output directory for archives & checksums (default: <repo>/dist)
  --prefix <PATH>            Install prefix substituted into rustymetal.pc
                             (default: /opt/homebrew/opt/rustymetal)
  --target-dir <DIR>         Cargo target directory (default: $CARGO_TARGET_DIR or <repo>/target)
  --skip-build               Reuse existing release artifacts under <target-dir>/release
  --dry-run                  Force dry-run mode even if a signing identity is configured
  -h, --help                 Show this help message and exit
EOF
}

die() {
    printf 'sign-release: error: %s\n' "$1" >&2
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

IDENTITY="${CODESIGN_IDENTITY:-${APPLE_SIGNING_IDENTITY:-}}"
NOTARY_PROFILE="${NOTARY_PROFILE:-}"
VERSION=""
OUT_DIR="$REPO_ROOT/dist"
PREFIX="/opt/homebrew/opt/rustymetal"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
SKIP_BUILD=0
DRY_RUN=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --identity)
            require_value "$1" "${2:-}"
            IDENTITY="$2"
            shift 2
            ;;
        --notary-profile)
            require_value "$1" "${2:-}"
            NOTARY_PROFILE="$2"
            shift 2
            ;;
        --version)
            require_value "$1" "${2:-}"
            VERSION="$2"
            shift 2
            ;;
        --out-dir)
            require_value "$1" "${2:-}"
            OUT_DIR="$2"
            shift 2
            ;;
        --prefix)
            require_value "$1" "${2:-}"
            PREFIX="$2"
            shift 2
            ;;
        --target-dir)
            require_value "$1" "${2:-}"
            TARGET_DIR="$2"
            shift 2
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'sign-release: error: unknown option: %s\n\n' "$1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [ "$(uname -s)" != "Darwin" ]; then
    printf 'sign-release: error: macOS (Darwin) is required (got %s)\n' "$(uname -s)" >&2
    exit 2
fi

if [ -z "$VERSION" ]; then
    VERSION=$(default_version)
    [ -n "$VERSION" ] || die "could not determine workspace version from $REPO_ROOT/Cargo.toml"
fi

if [ -z "$IDENTITY" ]; then
    DRY_RUN=1
    printf 'sign-release: no signing identity provided; defaulting to dry-run mode\n'
fi

EXPECTED_INSTALL_NAME='@rpath/librustymetal_capi.0.dylib'
HEADER_SRC="$REPO_ROOT/crates/capi/include/rustymetal.h"
PC_IN="$REPO_ROOT/crates/capi/rustymetal.pc.in"
[ -f "$HEADER_SRC" ] || die "missing header: $HEADER_SRC"
[ -f "$PC_IN" ] || die "missing pkg-config template: $PC_IN"

if [ "$SKIP_BUILD" -eq 0 ]; then
    printf '== Building release artifacts (rustymetal CLI + rustymetal-capi cdylib)\n'
    CARGO_TARGET_DIR="$TARGET_DIR" cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml" \
        -p rustymetal --bin rustymetal
    CARGO_TARGET_DIR="$TARGET_DIR" cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml" \
        -p rustymetal-capi --lib
fi

CLI_SRC="$TARGET_DIR/release/rustymetal"
DYLIB_SRC="$TARGET_DIR/release/librustymetal_capi.dylib"
[ -f "$CLI_SRC" ] || die "missing CLI binary: $CLI_SRC"
[ -f "$DYLIB_SRC" ] || die "missing C API dylib: $DYLIB_SRC"

TMP_STAGE=$(mktemp -d "${TMPDIR:-/tmp}/rustymetal-release.XXXXXX")
trap 'rm -rf "$TMP_STAGE"' EXIT INT TERM

STAGE_NAME="rustymetal-${VERSION}-darwin-arm64"
STAGE_DIR="$TMP_STAGE/$STAGE_NAME"
mkdir -p "$STAGE_DIR/bin" "$STAGE_DIR/lib/pkgconfig" "$STAGE_DIR/include"

cp -p "$CLI_SRC" "$STAGE_DIR/bin/rustymetal"
[ -x "$STAGE_DIR/bin/rustymetal" ] || chmod 0755 "$STAGE_DIR/bin/rustymetal"
cp -p "$DYLIB_SRC" "$STAGE_DIR/lib/librustymetal_capi.0.dylib"
[ -x "$STAGE_DIR/lib/librustymetal_capi.0.dylib" ] || chmod 0755 "$STAGE_DIR/lib/librustymetal_capi.0.dylib"
ln -s "librustymetal_capi.0.dylib" "$STAGE_DIR/lib/librustymetal_capi.dylib"
cp -p "$HEADER_SRC" "$STAGE_DIR/include/rustymetal.h"

awk -v prefix="$PREFIX" -v version="$VERSION" '{
    gsub(/@PREFIX@/, prefix);
    gsub(/@VERSION@/, version);
    print;
}' "$PC_IN" > "$STAGE_DIR/lib/pkgconfig/rustymetal.pc"

STAGED_CLI="$STAGE_DIR/bin/rustymetal"
STAGED_DYLIB="$STAGE_DIR/lib/librustymetal_capi.0.dylib"
STAGED_SYMLINK="$STAGE_DIR/lib/librustymetal_capi.dylib"

printf '== Verifying Mach-O install name and load commands\n'
ACTUAL_INSTALL_NAME=$(otool -D "$STAGED_DYLIB" | awk 'NR == 2 { print $1 }')
if [ "$ACTUAL_INSTALL_NAME" != "$EXPECTED_INSTALL_NAME" ]; then
    die "unexpected install name in $STAGED_DYLIB: got '$ACTUAL_INSTALL_NAME', expected '$EXPECTED_INSTALL_NAME'"
fi

DYLIB_OTOOL_L=$(otool -L "$STAGED_DYLIB" | awk 'NR > 1')
printf '%s\n' "$DYLIB_OTOOL_L" | grep -F "$EXPECTED_INSTALL_NAME" >/dev/null 2>&1 \
    || die "otool -L on $STAGED_DYLIB missing $EXPECTED_INSTALL_NAME"
if printf '%s\n' "$DYLIB_OTOOL_L" | grep -E '(/Users/|/usr/local/)' >/dev/null 2>&1; then
    printf '%s\n' "$DYLIB_OTOOL_L" >&2
    die "unexpected non-system library reference in $STAGED_DYLIB"
fi

CLI_OTOOL_L=$(otool -L "$STAGED_CLI" | awk 'NR > 1')
if printf '%s\n' "$CLI_OTOOL_L" | grep -E '(/Users/|/usr/local/)' >/dev/null 2>&1; then
    printf '%s\n' "$CLI_OTOOL_L" >&2
    die "unexpected non-system library reference in $STAGED_CLI"
fi

printf '== Verifying exported symbols (nm -gU: _rx_* only)\n'
NM_OUT=$(nm -gU "$STAGED_DYLIB")
SYM_LIST=$(printf '%s\n' "$NM_OUT" | awk 'NF > 0 { print $NF }')
[ -n "$SYM_LIST" ] || die "nm -gU returned no exported symbols for $STAGED_DYLIB"
BAD_SYMS=$(printf '%s\n' "$SYM_LIST" | grep -v '^_rx_' || true)
if [ -n "$BAD_SYMS" ]; then
    printf 'Leaked non-_rx_* global symbols:\n%s\n' "$BAD_SYMS" >&2
    die "librustymetal_capi.0.dylib exports non-_rx_* symbols"
fi
printf '%s\n' "$SYM_LIST" | grep -x '_rx_abi_version' >/dev/null 2>&1 \
    || die "missing required exported symbol _rx_abi_version"
SYM_COUNT=$(printf '%s\n' "$SYM_LIST" | wc -l | tr -d '[:space:]')
printf 'Verified %s exported _rx_* symbols and install name %s\n' "$SYM_COUNT" "$ACTUAL_INSTALL_NAME"

if [ "$DRY_RUN" -eq 0 ]; then
    printf '== Signing artifacts with Developer ID\n'
    codesign --force --options runtime --timestamp --sign "$IDENTITY" "$STAGED_CLI"
    codesign --force --options runtime --timestamp --sign "$IDENTITY" "$STAGED_DYLIB"
    printf '== Verifying code signatures\n'
    codesign --verify --deep --strict --verbose=2 "$STAGED_CLI"
    codesign --verify --deep --strict --verbose=2 "$STAGED_DYLIB"
    codesign --verify --deep --strict --verbose=2 "$STAGED_SYMLINK"
else
    printf '== [dry-run] Skipping Developer ID codesign; would run:\n'
    printf '  codesign --force --options runtime --timestamp --sign "%s" "%s"\n' \
        "${IDENTITY:-<SIGNING_IDENTITY>}" "$STAGED_CLI"
    printf '  codesign --force --options runtime --timestamp --sign "%s" "%s"\n' \
        "${IDENTITY:-<SIGNING_IDENTITY>}" "$STAGED_DYLIB"
    codesign --verify --deep --strict "$STAGED_CLI"
    codesign --verify --deep --strict "$STAGED_DYLIB"
    codesign --verify --deep --strict "$STAGED_SYMLINK"
fi

mkdir -p "$OUT_DIR"
TAR_PATH="$OUT_DIR/${STAGE_NAME}.tar.gz"
ZIP_PATH="$OUT_DIR/${STAGE_NAME}.zip"
SHA_PATH="$OUT_DIR/${STAGE_NAME}.sha256"

printf '== Packaging archives\n'
rm -f "$TAR_PATH" "$ZIP_PATH" "$SHA_PATH"
tar -czf "$TAR_PATH" -C "$TMP_STAGE" "$STAGE_NAME"
ditto -c -k --keepParent "$STAGE_DIR" "$ZIP_PATH"

if [ "$DRY_RUN" -eq 0 ] && [ -n "$NOTARY_PROFILE" ]; then
    printf '== Submitting archive for notarization (profile: %s)\n' "$NOTARY_PROFILE"
    xcrun notarytool submit "$ZIP_PATH" --keychain-profile "$NOTARY_PROFILE" --wait
else
    printf '== [dry-run] Skipping notarization; would run:\n'
    printf '  xcrun notarytool submit "%s" --keychain-profile "%s" --wait\n' \
        "$ZIP_PATH" "${NOTARY_PROFILE:-<KEYCHAIN_PROFILE>}"
fi

printf '== SHA-256 checksums\n'
shasum -a 256 "$TAR_PATH" "$ZIP_PATH" | tee "$SHA_PATH"
