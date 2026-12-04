#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# CPU-only AMD candidate preflight. Never launches GPU training or GRPO.
set -euo pipefail
usage() {
  cat <<'EOF'
Usage:
  WORK=/shared/dsv4-43l PROFILE=M4-1 GPU_ARCH=gfx942 \
    bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh [--check-site]

WORK         Absolute work path outside this git checkout (required).
PROFILE      M2-1/M2-2/M2-3/M2F-1/M2F-2/M2F-3/M2F-4/M2F-5/M4-1/M4-2/M4-3/M4-4/M4-5 (default M4-1).
GPU_ARCH     gfx942 for MI308X/MI300X or gfx950 on matching hardware (default gfx942).
SITE_CONFIG  Edited JSON (default $WORK/<lowercase-profile>.json).
--check-site  Check filled host, architecture, model and data fields.
--help        Show help.
Outputs: CPU topology receipt and Docker build dry-run, NOT GPU acceptance.
EOF
}
if [ "$#" -gt 1 ]; then usage >&2; exit 2; fi
if [ "$#" -eq 1 ]; then
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --check-site) CHECK_SITE=1 ;;
    *) usage >&2; exit 2 ;;
  esac
else
  CHECK_SITE=0
fi
WORK="$(printenv WORK || true)"
case "$WORK" in /*) ;; *) echo "Set WORK to an absolute directory" >&2; exit 2 ;; esac
PROFILE="$(printenv PROFILE || printf M4-1)"
GPU_ARCH="$(printenv GPU_ARCH || printf gfx942)"
case "$PROFILE" in M2-1|M2-2|M2-3|M2F-1|M2F-2|M2F-3|M2F-4|M2F-5|M4-1|M4-2|M4-3|M4-4|M4-5) ;; *) echo "Invalid PROFILE" >&2; exit 2 ;; esac
case "$GPU_ARCH" in gfx942|gfx950) ;; *) echo "Invalid GPU_ARCH" >&2; exit 2 ;; esac
LOWER="$(printf %s "$PROFILE" | tr '[:upper:]' '[:lower:]')"
HERE="$(cd -- "$(dirname -- "$0")" && pwd -P)"
ROOT="$(cd "$HERE/../../../.." && pwd -P)"
case "$WORK/" in "$ROOT/"*) echo "WORK must be outside git checkout" >&2; exit 2 ;; esac
PYTHON="$(printenv PYTHON || printf python3)"
command -v "$PYTHON" >/dev/null || { echo "Python 3 required" >&2; exit 2; }
mkdir -p "$WORK"
SITE_CONFIG="$(printenv SITE_CONFIG || printf '%s/%s.json' "$WORK" "$LOWER")"
if [ ! -f "$SITE_CONFIG" ]; then
  echo "Missing SITE_CONFIG: $SITE_CONFIG" >&2
  echo "Copy and edit: $HERE/topology-matrix/configs/$LOWER.json" >&2
  exit 2
fi
"$PYTHON" - "$SITE_CONFIG" "$PROFILE" "$GPU_ARCH" "$CHECK_SITE" <<'PY'
import ipaddress
import json
import sys
from pathlib import Path

path, profile, arch, strict = sys.argv[1:]
c = json.loads(Path(path).read_text())
if c.get("name") != profile:
    raise SystemExit(f"Profile mismatch: expected {profile}")
if strict == "1":
    hw = c["hardware"]
    if hw.get("architecture") != arch:
        raise SystemExit(f"Set hardware.architecture to the measured {arch}")
    model = str(hw.get("model", ""))
    if not model or "OR_" in model or "VERIFY_" in model:
        raise SystemExit("Set hardware.model to the actual GPU model")
    for section, key in (("model", "checkpoint_dir"), ("dataset", "train_path"), ("dataset", "val_path")):
        value = str(c[section].get(key, ""))
        if not value.startswith("/") or "CONFIGURE_" in value:
            raise SystemExit(f"Fill {section}.{key} with an absolute input path")
    ips = c["site"].get("node_ips", [])
    if len(set(ips)) != len(ips):
        raise SystemExit("Each node must have a distinct IP address")
    for ip in ips:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError as exc:
            raise SystemExit(f"Invalid node IP {ip}") from exc
        if not addr.is_private or addr.is_loopback or addr.is_link_local:
            raise SystemExit(f"Use the actual approved private node IP, not {ip}")
PY
if [ "$CHECK_SITE" = 1 ]; then
  "$PYTHON" "$HERE/topology-matrix/check.py" "$SITE_CONFIG" --check-site --output "$WORK/$LOWER-cpu-contract.json"
else
  "$PYTHON" "$HERE/topology-matrix/check.py" "$SITE_CONFIG" --output "$WORK/$LOWER-cpu-contract.json"
fi
"$PYTHON" "$HERE/build_image.py" --work "$WORK" --arch "$GPU_ARCH" --dry-run > "$WORK/$LOWER-docker-plan.json"
printf 'CPU plan: %s\n' "$WORK/$LOWER-cpu-contract.json"
printf 'Docker dry-run: %s\n' "$WORK/$LOWER-docker-plan.json"
printf '%s\n' 'GPU acceptance: NOT RUN. Framework integration and hardware verification remain required.'
