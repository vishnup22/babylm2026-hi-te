#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

LANG_CODE="${LANG_CODE:-hindi}"     # hindi | telugu
SRC_FILE="${SRC_FILE:-hindi.txt}"   # hindi | telugu
LANG_ABBREV="${LANG_ABBREV:-hi}"    # hi | te

OUT_DIR="data/raw/native-babylm-$LANG_CODE"
mkdir -p "$OUT_DIR"

echo "Downloading native (non-translated, CC-100-sourced) $LANG_CODE text from pulipakav-1/hi-te ..."
python - "$OUT_DIR" "$SRC_FILE" "$LANG_ABBREV" <<'PY'
import os
import sys
import urllib.request
from pathlib import Path

out_dir, src_file, lang_abbrev = sys.argv[1], sys.argv[2], sys.argv[3]
out_path = Path(out_dir) / f"native.train.{lang_abbrev}.txt"
url = f"https://huggingface.co/datasets/pulipakav-1/hi-te/resolve/main/{src_file}"
token = os.environ.get("HF_TOKEN", "")

req = urllib.request.Request(url)
if token:
    req.add_header("Authorization", f"Bearer {token}")

with urllib.request.urlopen(req, timeout=600) as resp, open(out_path, "wb") as f:
    while True:
        chunk = resp.read(8 * 1024 * 1024)
        if not chunk:
            break
        f.write(chunk)
print(f"Downloaded {out_path} ({out_path.stat().st_size:,} bytes)")
PY
