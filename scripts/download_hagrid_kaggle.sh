#!/usr/bin/env bash
set -euo pipefail

# Download HaGRID from Kaggle and unzip into data/raw/hagrid.
#
# Prereqs:
# - Kaggle API credentials:
#   Option A) ~/.kaggle/kaggle.json (recommended)
#   Option B) env vars: KAGGLE_USERNAME and KAGGLE_KEY
#
# Usage:
#   bash scripts/download_hagrid_kaggle.sh
#   HAGRID_OUT=data/raw/hagrid bash scripts/download_hagrid_kaggle.sh

DATASET_SLUG="kapitanov/hagrid"
OUT_DIR="${HAGRID_OUT:-data/raw/hagrid}"
ZIP_PATH="${HAGRID_ZIP:-${OUT_DIR}/hagrid.zip}"

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Missing required command: $1" >&2
    exit 1
  }
}

need_cmd curl
need_cmd unzip

mkdir -p "$OUT_DIR"

# Kaggle auth: if user hasn't set it up, curl will fail with 401.
if [[ ! -f "$HOME/.kaggle/kaggle.json" ]]; then
  if [[ -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ]]; then
    cat >&2 <<'EOF'
Kaggle credentials not found.

Set up one of:
  1) Place your token at: ~/.kaggle/kaggle.json (chmod 600)
  2) Export env vars:
       export KAGGLE_USERNAME=...
       export KAGGLE_KEY=...

Then re-run this script.
EOF
    exit 2
  fi
fi

# Use Kaggle's API download endpoint.
# If you have ~/.kaggle/kaggle.json, curl doesn't automatically read it; you still need basic auth.
# So we support both: env vars auth OR pass-through if user already has a cookie/token workflow.
AUTH_ARGS=()
if [[ -n "${KAGGLE_USERNAME:-}" && -n "${KAGGLE_KEY:-}" ]]; then
  AUTH_ARGS=("-u" "${KAGGLE_USERNAME}:${KAGGLE_KEY}")
else
  cat >&2 <<'EOF'
Note: ~/.kaggle/kaggle.json exists, but curl won't automatically use it.
If this download fails, export KAGGLE_USERNAME and KAGGLE_KEY and retry.
EOF
fi

URL="https://www.kaggle.com/api/v1/datasets/download/${DATASET_SLUG}"

echo "Downloading ${DATASET_SLUG} -> ${ZIP_PATH}"
# -L follows redirects; --fail makes HTTP errors non-zero.
curl -L --fail "${AUTH_ARGS[@]}" -o "$ZIP_PATH" "$URL"

echo "Unzipping into ${OUT_DIR}"
unzip -q -o "$ZIP_PATH" -d "$OUT_DIR"

echo "Done. Contents:"
ls -1 "$OUT_DIR" | head -n 50
