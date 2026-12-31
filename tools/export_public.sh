#!/usr/bin/env bash
# export_public.sh - build a clean public staging tree from an allowlist.
#
# Usage:
#   tools/export_public.sh <source_checkout> <output_dir>
#
# Public docs/scaffolding (README, docs/, LICENSE, ...) are taken from this
# repository's tree when present; engine source is taken from <source_checkout>.
# <output_dir> may be empty or the same tree that holds this script.
# Exits non-zero if a required allowlisted file is missing or if a copied text
# file contains a personal machine path or private identifier.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <source_checkout> <output_dir>" >&2
  exit 2
fi

SRC=$(cd "$1" && pwd)
OUT=$2
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SELF_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

# ---- public docs/scaffolding (this repo, fall back to source checkout) ----
PUBLIC_FILES=(
  "README.md:README.md"
  "CHANGELOG.md:CHANGELOG.md"
  "LICENSE:LICENSE"
  "CONTRIBUTING.md:CONTRIBUTING.md"
  "THIRD_PARTY_NOTICES.md:THIRD_PARTY_NOTICES.md"
  ".gitignore:.gitignore"
  ".gitattributes:.gitattributes"
  "docs/SETUP.md:docs/SETUP.md"
  "docs/USAGE.md:docs/USAGE.md"
  "docs/BENCHMARKS.md:docs/BENCHMARKS.md"
  "docs/ARCHITECTURE.md:docs/ARCHITECTURE.md"
  "docs/ROADMAP.md:docs/ROADMAP.md"
  "docs/assets/stage_anatomy_v060.png:docs/assets/stage_anatomy_v060.png"
  "docs/assets/stage_anatomy_v060.svg:docs/assets/stage_anatomy_v060.svg"
  ".github/ISSUE_TEMPLATE/bug_report.md:.github/ISSUE_TEMPLATE/bug_report.md"
  "AGENTS.md:AGENTS.md"
  "tools/build_tp2_fast.sh:tools/build_tp2_fast.sh"
  "tools/build_hip_moe.sh:tools/build_hip_moe.sh"
  "tools/build_cuda_moe.sh:tools/build_cuda_moe.sh"
  "tools/commit_gate.sh:tools/commit_gate.sh"
  "tools/readelf_desc.py:tools/readelf_desc.py"
  "tools/tok.py:tools/tok.py"
  "tools/export_public.sh:tools/export_public.sh"
)

# ---- engine source file (from the private checkout only) -----------------
SOURCE_FILES=(
  "tests/test_tp2_fast.hip:tests/test_tp2_fast.hip"
  "tests/test_cu_moe_standalone.cpp:tests/test_cu_moe_standalone.cpp"
  "tests/host_unit_cal_fp.cpp:tests/host_unit_cal_fp.cpp"
  "tests/host_unit_nv1_alloc.cpp:tests/host_unit_nv1_alloc.cpp"
  "tests/host_unit_nvw1_t4_p2p.cpp:tests/host_unit_nvw1_t4_p2p.cpp"
  "tests/host_unit_nvw2_tier_cache.cpp:tests/host_unit_nvw2_tier_cache.cpp"
  "tests/host_unit_nvw3_makespan.cpp:tests/host_unit_nvw3_makespan.cpp"
  "tests/host_unit_nvw4_pf_stream.cpp:tests/host_unit_nvw4_pf_stream.cpp"
  "tests/host_unit_p1_nvme_kv.cpp:tests/host_unit_p1_nvme_kv.cpp"
  "tests/host_unit_p3_dc_box.cpp:tests/host_unit_p3_dc_box.cpp"
  "tests/host_unit_t1_qsa_gvr.cpp:tests/host_unit_t1_qsa_gvr.cpp"
  "tests/host_unit_t6_moe_lookahead.cpp:tests/host_unit_t6_moe_lookahead.cpp"
)

# ---- source directories (recursively, text/source only) -------------------
DIRS=(
  "src:src"
)

# Optional: published benchmark suite, copied only when the source checkout has it.
OPTIONAL_DIRS=(
  "benchmarks:benchmarks"
)

copy_file() {
  local from="$1" to="$2"
  mkdir -p "$(dirname "$to")"
  if [ -e "$to" ] && [ "$(readlink -f "$from")" = "$(readlink -f "$to")" ]; then
    return 0
  fi
  cp "$from" "$to"
}

copy_tree() {
  local from="$1" to="$2"
  mkdir -p "$to"
  (cd "$SRC" && find "$from" -type f \
      ! -path '*/.git/*' \
      ! -path '*/__pycache__/*' \
      ! -name '*.pyc' \
      ! -name '*.log' \
      ! -name '*.tmp' \
      ! -name '*.gguf' \
      ! -name '*.ggml' \
      ! -name '*.safetensors' \
      ! -name '*.bin' \
      ! -name '*.o' \
      ! -name '*.so' \
      -print0) | while IFS= read -r -d '' f; do
    local rel="${f#"$from"/}"
    copy_file "$SRC/$f" "$to/$rel"
  done
}

for item in "${PUBLIC_FILES[@]}"; do
  src="${item%%:*}"
  dst="${item#*:}"
  if [ -f "$SELF_ROOT/$src" ]; then
    copy_file "$SELF_ROOT/$src" "$OUT/$dst"
  elif [ -f "$SRC/$src" ]; then
    copy_file "$SRC/$src" "$OUT/$dst"
  else
    echo "missing allowlisted file: $src" >&2
    exit 1
  fi
done

for item in "${SOURCE_FILES[@]}"; do
  src="${item%%:*}"
  dst="${item#*:}"
  if [ -f "$SRC/$src" ]; then
    copy_file "$SRC/$src" "$OUT/$dst"
  else
    echo "missing allowlisted source file: $src" >&2
    exit 1
  fi
done

for item in "${DIRS[@]}"; do
  src="${item%%:*}"
  dst="${item#*:}"
  if [ -d "$SRC/$src" ]; then
    copy_tree "$src" "$OUT/$dst"
  else
    echo "missing allowlisted source dir: $src" >&2
    exit 1
  fi
done

for item in "${OPTIONAL_DIRS[@]}"; do
  src="${item%%:*}"
  dst="${item#*:}"
  if [ -d "$SRC/$src" ]; then
    copy_tree "$src" "$OUT/$dst"
  fi
done

chmod +x "$OUT/tools/"*.sh 2>/dev/null || true

# ---- leak scan -------------------------------------------------------------
# Supply a newline-separated regex pattern file via GX_LEAK_PATTERNS_FILE to
# check the exported tree for private paths or identifiers before publishing.
if [ -n "${GX_LEAK_PATTERNS_FILE:-}" ]; then
  if [ ! -f "$GX_LEAK_PATTERNS_FILE" ]; then
    echo "ERROR: GX_LEAK_PATTERNS_FILE not found: $GX_LEAK_PATTERNS_FILE" >&2
    exit 3
  fi
  if grep -rInE --binary-files=without-match -f "$GX_LEAK_PATTERNS_FILE" "$OUT"; then
    echo "ERROR: forbidden private path or identifier found in export" >&2
    exit 3
  fi
else
  echo "note: GX_LEAK_PATTERNS_FILE not set; skipping custom leak-pattern scan"
fi

echo "export ok: $OUT"
