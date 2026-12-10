#!/usr/bin/env bash
# Idempotent, zero-system-pollution installer for the open-source PDKs used by
# the Zym EKV extraction suite.
#
# Everything lands in benchmarks/compare/pdk_ekv_fit/work/ which is gitignored,
# so no foundry model file is ever committed and nothing outside this directory
# is touched (~/.ciel, ~/.spiceinit, site-packages are all left alone).
#
# Path A (primary): sky130 `01v8` primitive SPICE models via FOSSi's `ciel`
#                   (only the `sky130_fd_pr` library, never the stdcells).
# Path B (fallback): GF180MCU `03v3` ngspice models via git sparse-checkout.
#
# Usage:  bash benchmarks/compare/pdk_ekv_fit/setup_pdk.sh [--no-gf180]
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$HERE/work"
PDK_ROOT="$WORK/pdk"
mkdir -p "$PDK_ROOT" "$WORK/decks" "$WORK/data" "$WORK/raw"

INSTALL_GF180=1
for arg in "$@"; do
  case "$arg" in
    --no-gf180) INSTALL_GF180=0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

say() { printf '\n=== %s\n' "$*"; }

# ---------------------------------------------------------------------------
# ngspice check
# ---------------------------------------------------------------------------
NGSPICE="${NGSPICE:-$(command -v ngspice || true)}"
if [ -z "$NGSPICE" ]; then
  echo "error: ngspice not found on PATH (this suite targets ngspice-47)" >&2
  exit 1
fi
say "ngspice: $("$NGSPICE" -v | grep -o 'ngspice-[0-9.]*' | head -n1)"

# ---------------------------------------------------------------------------
# local .spiceinit (loaded because every deck runs with cwd=work/)
# ---------------------------------------------------------------------------
if [ ! -f "$WORK/.spiceinit" ]; then
  cat > "$WORK/.spiceinit" <<'EOF'
set ngbehavior=hsa
set ng_nomodcheck
EOF
fi
cp "$WORK/.spiceinit" "$WORK/spiceinit"

# ---------------------------------------------------------------------------
# Path A: sky130 01v8 via ciel
# ---------------------------------------------------------------------------
SKY_LIB="$PDK_ROOT/ciel/sky130A/libs.tech/ngspice/sky130.lib.spice"
SKY_OK=0
if [ -f "$SKY_LIB" ]; then
  say "sky130 already installed: $SKY_LIB"
  SKY_OK=1
else
  say "installing sky130 (sky130_fd_pr only) via ciel"
  CIEL="$WORK/venv/bin/ciel"
  if [ ! -x "$CIEL" ]; then
    python3 -m venv "$WORK/venv" >/dev/null 2>&1 || true
    "$WORK/venv/bin/pip" install --quiet --upgrade pip >/dev/null 2>&1 || true
    "$WORK/venv/bin/pip" install --quiet --upgrade ciel || {
      echo "warning: could not install ciel; falling back to GF180MCU" >&2
    }
  fi
  if [ -x "$CIEL" ]; then
    # Newest prebuilt release tag; `ciel enable` then downloads only the
    # primitive-device library `sky130_fd_pr` (no standard cells).
    SKY130_TAG="$("$CIEL" ls-remote --pdk-family sky130 2>/dev/null | head -n 1 | awk '{print $1}')"
    echo "sky130 release: ${SKY130_TAG:-<none>}"
    if [ -n "${SKY130_TAG:-}" ]; then
      "$CIEL" enable --pdk-root "$PDK_ROOT/ciel" --pdk-family sky130 \
        -l sky130_fd_pr "$SKY130_TAG" || true
    fi
  fi
  if [ -f "$SKY_LIB" ]; then
    SKY_OK=1
  else
    echo "warning: sky130 install did not produce $SKY_LIB" >&2
  fi
fi

# Record the exact release hash so the report can cite it.
if [ "$SKY_OK" = 1 ]; then
  SKY_VER="$(basename "$(dirname "$(dirname "$(dirname "$(dirname "$(readlink -f "$SKY_LIB")")")")")")"
  echo "$SKY_VER" > "$PDK_ROOT/ciel/REVISION"
  say "sky130 revision: $SKY_VER"
  ls -lh "$SKY_LIB"
fi

# ---------------------------------------------------------------------------
# Path B: GF180MCU ngspice models (sparse checkout, ~3 MB)
# ---------------------------------------------------------------------------
GF_DIR="$PDK_ROOT/gf180mcu_fd_pr"
GF_DESIGN="$GF_DIR/models/ngspice/design.ngspice"
if [ "$INSTALL_GF180" = 1 ]; then
  if [ -f "$GF_DESIGN" ]; then
    say "GF180MCU already installed: $GF_DESIGN"
  else
    say "installing GF180MCU ngspice models via sparse checkout"
    if [ ! -d "$GF_DIR/.git" ]; then
      rm -rf "$GF_DIR"
      git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/google/globalfoundries-pdk-libs-gf180mcu_fd_pr.git \
        "$GF_DIR" || true
    fi
    if [ -d "$GF_DIR/.git" ]; then
      git -C "$GF_DIR" sparse-checkout set models/ngspice || true
      git -C "$GF_DIR" rev-parse HEAD > "$GF_DIR/REVISION" 2>/dev/null || true
    fi
  fi
  if [ -f "$GF_DESIGN" ]; then
    ls -lh "$GF_DESIGN" "$GF_DIR/models/ngspice/sm141064.ngspice"
  else
    echo "warning: GF180MCU models unavailable (companion PDK skipped)" >&2
  fi
fi

# ---------------------------------------------------------------------------
# selection policy (sky130 is the primary showcase)
# ---------------------------------------------------------------------------
if [ "$SKY_OK" = 1 ]; then
  printf '{"family": "sky130"}\n' > "$PDK_ROOT/selected.json"
  say "selected PDK: sky130"
else
  printf '{"family": "gf180mcu"}\n' > "$PDK_ROOT/selected.json"
  say "selected PDK: gf180mcu (sky130 unavailable)"
fi

say "done — models live under $PDK_ROOT (gitignored)"
du -sh "$PDK_ROOT" 2>/dev/null || true
