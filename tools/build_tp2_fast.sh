#!/usr/bin/env bash
# Build gfx11-engine binaries with auto-detected ROCm clang++ (portable RDNA3 dGPU release build).
#
# Usage:
#   ./tools/build_tp2_fast.sh                             # default: gfx11-qfn-tp2 (+ test_tp2_fast symlink)
#   GX_BUILD_TARGET=gfx11-qfn-tp1 ./tools/build_tp2_fast.sh
#   GX_BUILD_TARGET=gfx11-35b-tp2 ./tools/build_tp2_fast.sh
#   GX_BUILD_TARGET=gfx11-35b-tp1 ./tools/build_tp2_fast.sh
#   GX_BUILD_TARGET=gfx11-glimmer15-tp2 ./tools/build_tp2_fast.sh
#   GX_BUILD_TARGET=gfx11-glimmer15-tp1 ./tools/build_tp2_fast.sh
#   GX_BUILD_TARGET=gfx11-hy41-tp2 ./tools/build_tp2_fast.sh
#   GX_BUILD_TARGET=gfx11-hy41-tp1 ./tools/build_tp2_fast.sh
#   GX_BUILD_TARGET=all ./tools/build_tp2_fast.sh         # strictly serial across all 4 Qwen4 binaries
#   GX_BUILD_TARGET=all6 ./tools/build_tp2_fast.sh        # strictly serial across all 6 binaries (+ Glimmer-1.5)
#   GX_BUILD_TARGET=all8 ./tools/build_tp2_fast.sh        # strictly serial across all 8 binaries (+ NemoChonk + Glimmer-1.5)
#   GX_BUILD_TARGET=all10 ./tools/build_tp2_fast.sh       # strictly serial across all 10 binaries (+ Hy4.1-Flash)
#   GX_BUILD_SPLIT=1 ./tools/build_tp2_fast.sh            # incremental -fno-gpu-rdc multi-TU object build
#   GX_BUILD_JOBS=2 GX_BUILD_SPLIT=1 ./tools/build_tp2_fast.sh
#   GX_NO_CCACHE=1 ./tools/build_tp2_fast.sh              # disable ccache auto-detection
#   GX_BUILD_DRY_RUN=1 ./tools/build_tp2_fast.sh          # print commands without compiling
#   GPU_ARCH=gfx1100,gfx1101,gfx1102 ./tools/build_tp2_fast.sh
#   ROCM_PATH=/opt/rocm ./tools/build_tp2_fast.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ROCM="${ROCM_PATH:-/opt/rocm}"
CLANG=""
for cand in "$ROCM/lib/llvm/bin/clang++" "$ROCM/llvm/bin/clang++"; do
  if [ -x "$cand" ]; then
    CLANG="$cand"
    break
  fi
done
if [ -z "$CLANG" ]; then
  echo "error: ROCm clang++ not found under ROCM_PATH='$ROCM'" >&2
  echo "  checked: $ROCM/lib/llvm/bin/clang++ and $ROCM/llvm/bin/clang++" >&2
  echo "  fix: install ROCm or export ROCM_PATH=/path/to/rocm" >&2
  exit 2
fi

HOST_CXX="${GX_HOST_CXX:-}"
if [ -z "$HOST_CXX" ]; then
  if command -v g++ >/dev/null 2>&1; then
    HOST_CXX="$(command -v g++)"
  else
    HOST_CXX="$CLANG"
  fi
fi

# Auto-detect ccache unless opted out with GX_NO_CCACHE=1
CCACHE_PREFIX=()
CCACHE_STATUS="off"
if [ "${GX_NO_CCACHE:-0}" != "1" ] && command -v ccache >/dev/null 2>&1; then
  CCACHE_PREFIX=(ccache)
  CCACHE_STATUS="on ($(command -v ccache))"
fi

BUILD_SPLIT="${GX_BUILD_SPLIT:-0}"
case "$BUILD_SPLIT" in
  0|1) ;;
  *)
    echo "error: GX_BUILD_SPLIT must be 0 or 1 (got '$BUILD_SPLIT')" >&2
    exit 2
    ;;
esac

# Bounded intra-target TU job count for GX_BUILD_SPLIT=1 (never parallel across targets in `all`).
DEFAULT_JOBS=2
if command -v nproc >/dev/null 2>&1; then
  _ncpu="$(nproc)"
  if [ "$_ncpu" -ge 8 ]; then
    DEFAULT_JOBS=4
  elif [ "$_ncpu" -ge 4 ]; then
    DEFAULT_JOBS=2
  else
    DEFAULT_JOBS=1
  fi
fi
BUILD_JOBS="${GX_BUILD_JOBS:-$DEFAULT_JOBS}"
if ! [[ "$BUILD_JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "error: GX_BUILD_JOBS must be a positive integer (got '$BUILD_JOBS')" >&2
  exit 2
fi

DRY_RUN="${GX_BUILD_DRY_RUN:-0}"

GPU_ARCH_CSV="${GPU_ARCH:-gfx1100}"
OFFLOAD_FLAGS=()
IFS=',' read -r -a _arches <<< "$GPU_ARCH_CSV"
for arch in "${_arches[@]}"; do
  arch="${arch//[[:space:]]/}"
  [ -z "$arch" ] && continue
  case "$arch" in
    gfx1100|gfx1101|gfx1102)
      OFFLOAD_FLAGS+=("--offload-arch=$arch")
      ;;
    *)
      echo "error: unsupported GPU_ARCH '$arch' (supported RDNA3 dGPUs: gfx1100, gfx1101, gfx1102)" >&2
      exit 2
      ;;
  esac
done
if [ "${#OFFLOAD_FLAGS[@]}" -eq 0 ]; then
  echo "error: GPU_ARCH is empty (default: gfx1100)" >&2
  exit 2
fi

mkdir -p build

run_cmd() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

# Wait until fewer than $BUILD_JOBS background compile jobs remain.
throttle_jobs() {
  local max_j="$1"
  while :; do
    local active
    active="$(jobs -pr | wc -l | tr -d '[:space:]')"
    if [ "${active:-0}" -lt "$max_j" ]; then
      break
    fi
    sleep 0.1
  done
}

# Generate the pure-C++20 host manifest TU (`tu_serve_host_manifest.cpp`) when full
# `src/engine/tu_*.{hip,cpp}` split sources are not yet present in the tree.
ensure_host_manifest_tu() {
  local stub_cpp="$1"
  local tmp_cpp="${stub_cpp}.tmp.$$"
  cat > "$tmp_cpp" <<'EOF'
// Auto-generated pure-C++20 host manifest object for GX_BUILD_SPLIT=1 (-march=x86-64-v3).
#include "engine/tu_split_v05.hpp"

extern "C" const gx::tu_split::BuildManifest* gx_tu_serve_host_manifest(void) {
    static constexpr gx::tu_split::BuildManifest kManifest =
        gx::tu_split::make_build_manifest<gx::ActiveSpec>(gx::tu_split::TuId::kTuServeHost, true);
    return &kManifest;
}
EOF
  if [ ! -f "$stub_cpp" ] || ! cmp -s "$tmp_cpp" "$stub_cpp"; then
    mv -f "$tmp_cpp" "$stub_cpp"
  else
    rm -f "$tmp_cpp"
  fi
}

build_one_split() {
  local target_slug="$1"
  local out="$2"
  local compat="$3"
  shift 3
  local spec_flags=("$@")

  local obj_dir="build/obj/${target_slug}"
  if [ "$DRY_RUN" != "1" ]; then
    mkdir -p "$obj_dir"
  fi

  local hip_common=(
    -O3 -std=c++20 -fno-omit-frame-pointer -fno-gpu-rdc
    -Wno-unused-parameter -Wno-unused-function -Wno-unused-result
    "${OFFLOAD_FLAGS[@]}" -march=x86-64-v3 -I src
    -DGX_BUILD_SPLIT=1
    "${spec_flags[@]}"
  )

  # Pure C++20 host TU flags (no HIP headers / no --offload-arch -> <2.5s incremental rebuild).
  local host_spec_flags=()
  for f in "${spec_flags[@]}"; do
    case "$f" in
      -DGX_MODEL_SPEC=*|-DGX_MODEL_TP=*)
        host_spec_flags+=("$f")
        ;;
    esac
  done
  local host_common=(
    -O3 -std=c++20 -fno-omit-frame-pointer -march=x86-64-v3
    -Wno-unused-parameter -Wno-unused-function -Wno-unused-result
    -I src -DGX_BUILD_SPLIT=1
    "${host_spec_flags[@]}"
  )

  local link_objs=()
  local pids=()
  local fail=0

  echo "building $out [split=-fno-gpu-rdc, jobs=$BUILD_JOBS, ccache=$CCACHE_STATUS, arch=$GPU_ARCH_CSV, rocm=$ROCM, host=-march=x86-64-v3]..."

  if [ -f "src/engine/tu_prefill.hip" ] &&
     [ -f "src/engine/tu_decode_core.hip" ] &&
     [ -f "src/engine/tu_mtp_df2.hip" ] &&
     [ -f "src/engine/tu_serve_host.cpp" ] &&
     [ -f "src/engine/tu_main.hip" ]; then
    # Full 5-TU incremental split build (4 HIP -fno-gpu-rdc TUs + 1 pure C++20 host TU).
    local hip_tus=(tu_prefill tu_decode_core tu_mtp_df2 tu_main)
    for tu in "${hip_tus[@]}"; do
      local src="src/engine/${tu}.hip"
      local obj="${obj_dir}/${tu}.o"
      link_objs+=("$obj")
      if [ "$DRY_RUN" = "1" ]; then
        run_cmd "${CCACHE_PREFIX[@]}" "$CLANG" "${hip_common[@]}" -c "$src" -o "$obj"
      else
        throttle_jobs "$BUILD_JOBS"
        "${CCACHE_PREFIX[@]}" "$CLANG" "${hip_common[@]}" -c "$src" -o "$obj" &
        pids+=("$!")
      fi
    done

    local host_obj="${obj_dir}/tu_serve_host.o"
    link_objs+=("$host_obj")
    if [ "$DRY_RUN" = "1" ]; then
      run_cmd "${CCACHE_PREFIX[@]}" "$HOST_CXX" "${host_common[@]}" -c "src/engine/tu_serve_host.cpp" -o "$host_obj"
    else
      throttle_jobs "$BUILD_JOBS"
      "${CCACHE_PREFIX[@]}" "$HOST_CXX" "${host_common[@]}" -c "src/engine/tu_serve_host.cpp" -o "$host_obj" &
      pids+=("$!")
    fi
  else
    # Transitional 2-object split (pure C++20 host manifest TU + -fno-gpu-rdc HIP engine object)
    # until full 5-TU source extraction lands in Phase 2/v0.5.1.
    local host_src="${obj_dir}/tu_serve_host_manifest.cpp"
    local host_obj="${obj_dir}/tu_serve_host_manifest.o"
    local main_obj="${obj_dir}/tu_main.o"
    if [ "$DRY_RUN" != "1" ]; then
      ensure_host_manifest_tu "$host_src"
    fi
    link_objs+=("$main_obj" "$host_obj")
    if [ "$DRY_RUN" = "1" ]; then
      run_cmd "${CCACHE_PREFIX[@]}" "$HOST_CXX" "${host_common[@]}" -c "$host_src" -o "$host_obj"
      run_cmd "${CCACHE_PREFIX[@]}" "$CLANG" "${hip_common[@]}" -c tests/test_tp2_fast.hip -o "$main_obj"
    else
      "${CCACHE_PREFIX[@]}" "$HOST_CXX" "${host_common[@]}" -c "$host_src" -o "$host_obj" &
      pids+=("$!")
      throttle_jobs "$BUILD_JOBS"
      "${CCACHE_PREFIX[@]}" "$CLANG" "${hip_common[@]}" -c tests/test_tp2_fast.hip -o "$main_obj" &
      pids+=("$!")
    fi
  fi

  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done
  if [ "$fail" -ne 0 ]; then
    echo "error: one or more split TU compilations failed for $out" >&2
    exit 1
  fi

  run_cmd "$CLANG" -O3 -std=c++20 -fno-gpu-rdc "${OFFLOAD_FLAGS[@]}" -march=x86-64-v3 \
    "${link_objs[@]}" -o "$out" \
    -L"$ROCM/lib" -lamdhip64 -lrocblas -lhipblaslt -Wl,-rpath,"$ROCM/lib"
  if [ "$DRY_RUN" != "1" ]; then
    ln -sfn "$(basename "$out")" "$compat"
    echo "built: $out (symlink: $compat, split=1) $(stat -c %y "$out")"
  fi
}

build_one() {
  local target="$1"
  local target_slug=""
  local out=""
  local compat=""
  local spec_flags=()
  case "$target" in
    qfn|qfn_tp2|qfn-tp2|gfx11-qfn-tp2)
      target_slug="gfx11-qfn-tp2"
      out="build/gfx11-qfn-tp2"
      compat="build/test_tp2_fast"
      spec_flags=(-DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    qfn_tp1|qfn-tp1|gfx11-qfn-tp1)
      target_slug="gfx11-qfn-tp1"
      out="build/gfx11-qfn-tp1"
      compat="build/test_qfn_tp1"
      spec_flags=(-DGX_MODEL_SPEC=Qfn_TP1_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    q4_35b_tp2|35b-tp2|gfx11-35b-tp2)
      target_slug="gfx11-35b-tp2"
      out="build/gfx11-35b-tp2"
      compat="build/test_q4_35b_tp2"
      spec_flags=(-DGX_MODEL_SPEC=Qwen4_35B_TP2_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    q4_35b_tp1|35b-tp1|gfx11-35b-tp1)
      target_slug="gfx11-35b-tp1"
      out="build/gfx11-35b-tp1"
      compat="build/test_q4_35b_tp1"
      spec_flags=(-DGX_MODEL_SPEC=Qwen4_35B_TP1_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    nemochonk|nemochonk_tp2|nemochonk-tp2|gfx11-nemochonk-tp2)
      target_slug="gfx11-nemochonk-tp2"
      out="build/gfx11-nemochonk-tp2"
      compat="build/test_nemochonk_tp2"
      spec_flags=(-DGX_MODEL_SPEC=NemoChonk95B_TP2_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    nemochonk_tp1|nemochonk-tp1|gfx11-nemochonk-tp1)
      target_slug="gfx11-nemochonk-tp1"
      out="build/gfx11-nemochonk-tp1"
      compat="build/test_nemochonk_tp1"
      spec_flags=(-DGX_MODEL_SPEC=NemoChonk95B_TP1_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    glimmer15|glimmer15_tp2|glimmer15-tp2|gfx11-glimmer15-tp2)
      target_slug="gfx11-glimmer15-tp2"
      out="build/gfx11-glimmer15-tp2"
      compat="build/test_glimmer15_tp2"
      spec_flags=(-DGX_MODEL_SPEC=MuseGlimmer15_TP2_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    glimmer15_tp1|glimmer15-tp1|gfx11-glimmer15-tp1)
      target_slug="gfx11-glimmer15-tp1"
      out="build/gfx11-glimmer15-tp1"
      compat="build/test_glimmer15_tp1"
      spec_flags=(-DGX_MODEL_SPEC=MuseGlimmer15_TP1_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    hy41|hy41_tp2|hy41-tp2|gfx11-hy41-tp2)
      target_slug="gfx11-hy41-tp2"
      out="build/gfx11-hy41-tp2"
      compat="build/test_hy41_tp2"
      spec_flags=(-DGX_MODEL_SPEC=Hy41Flash_TP2_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    hy41_tp1|hy41-tp1|gfx11-hy41-tp1)
      target_slug="gfx11-hy41-tp1"
      out="build/gfx11-hy41-tp1"
      compat="build/test_hy41_tp1"
      spec_flags=(-DGX_MODEL_SPEC=Hy41Flash_TP1_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    dsv41|dsv41_tp2|dsv41-tp2|gfx11-dsv41-tp2)
      target_slug="gfx11-dsv41-tp2"
      out="build/gfx11-dsv41-tp2"
      compat="build/test_dsv41_tp2"
      spec_flags=(-DGX_MODEL_SPEC=DeepSeekV41Flash_TP2_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    dsv41_tp1|dsv41-tp1|gfx11-dsv41-tp1)
      target_slug="gfx11-dsv41-tp1"
      out="build/gfx11-dsv41-tp1"
      compat="build/test_dsv41_tp1"
      spec_flags=(-DGX_MODEL_SPEC=DeepSeekV41Flash_TP1_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    *)
      echo "unknown GX_BUILD_TARGET: $target (expected: qfn|gfx11-qfn-tp2, qfn_tp1|qfn-tp1|gfx11-qfn-tp1, q4_35b_tp2|gfx11-35b-tp2, q4_35b_tp1|gfx11-35b-tp1, nemochonk|gfx11-nemochonk-tp2, nemochonk_tp1|gfx11-nemochonk-tp1, glimmer15_tp2|gfx11-glimmer15-tp2, glimmer15_tp1|gfx11-glimmer15-tp1, hy41|hy41_tp2|gfx11-hy41-tp2, hy41_tp1|gfx11-hy41-tp1, dsv41|dsv41_tp2|gfx11-dsv41-tp2, dsv41_tp1|gfx11-dsv41-tp1, nemochonk_all, glimmer15_all, hy41_all, dsv41_all, all, all6, all8, all10, or all12)" >&2
      exit 2
      ;;
  esac

  if [ "$BUILD_SPLIT" = "1" ]; then
    build_one_split "$target_slug" "$out" "$compat" "${spec_flags[@]}"
    return 0
  fi

  echo "building $out [monolithic, ccache=$CCACHE_STATUS, arch=$GPU_ARCH_CSV, rocm=$ROCM, host=-march=x86-64-v3]..."
  run_cmd "${CCACHE_PREFIX[@]}" "$CLANG" -O3 -std=c++20 -fno-omit-frame-pointer -fno-gpu-rdc \
    -Wno-unused-parameter -Wno-unused-function -Wno-unused-result \
    "${OFFLOAD_FLAGS[@]}" -march=x86-64-v3 -I src \
    "${spec_flags[@]}" \
    tests/test_tp2_fast.hip -o "$out" \
    -L"$ROCM/lib" -lamdhip64 -lrocblas -lhipblaslt -Wl,-rpath,"$ROCM/lib"
  if [ "$DRY_RUN" != "1" ]; then
    ln -sfn "$(basename "$out")" "$compat"
    echo "built: $out (symlink: $compat) $(stat -c %y "$out")"
  fi
}

TARGET="${GX_BUILD_TARGET:-qfn}"
if [ "$TARGET" = "all" ]; then
  # Strictly serial across targets for thermal safety!
  build_one gfx11-qfn-tp2
  build_one gfx11-qfn-tp1
  build_one gfx11-35b-tp2
  build_one gfx11-35b-tp1
elif [ "$TARGET" = "nemochonk_all" ]; then
  build_one gfx11-nemochonk-tp2
  build_one gfx11-nemochonk-tp1
elif [ "$TARGET" = "glimmer15_all" ]; then
  build_one gfx11-glimmer15-tp2
  build_one gfx11-glimmer15-tp1
elif [ "$TARGET" = "hy41_all" ]; then
  build_one gfx11-hy41-tp2
  build_one gfx11-hy41-tp1
elif [ "$TARGET" = "dsv41_all" ]; then
  build_one gfx11-dsv41-tp2
  build_one gfx11-dsv41-tp1
elif [ "$TARGET" = "all6" ]; then
  build_one gfx11-qfn-tp2
  build_one gfx11-qfn-tp1
  build_one gfx11-35b-tp2
  build_one gfx11-35b-tp1
  build_one gfx11-glimmer15-tp2
  build_one gfx11-glimmer15-tp1
elif [ "$TARGET" = "all8" ]; then
  build_one gfx11-qfn-tp2
  build_one gfx11-qfn-tp1
  build_one gfx11-35b-tp2
  build_one gfx11-35b-tp1
  build_one gfx11-nemochonk-tp2
  build_one gfx11-nemochonk-tp1
  build_one gfx11-glimmer15-tp2
  build_one gfx11-glimmer15-tp1
elif [ "$TARGET" = "all10" ]; then
  build_one gfx11-qfn-tp2
  build_one gfx11-qfn-tp1
  build_one gfx11-35b-tp2
  build_one gfx11-35b-tp1
  build_one gfx11-nemochonk-tp2
  build_one gfx11-nemochonk-tp1
  build_one gfx11-glimmer15-tp2
  build_one gfx11-glimmer15-tp1
  build_one gfx11-hy41-tp2
  build_one gfx11-hy41-tp1
elif [ "$TARGET" = "all12" ]; then
  build_one gfx11-qfn-tp2
  build_one gfx11-qfn-tp1
  build_one gfx11-35b-tp2
  build_one gfx11-35b-tp1
  build_one gfx11-nemochonk-tp2
  build_one gfx11-nemochonk-tp1
  build_one gfx11-glimmer15-tp2
  build_one gfx11-glimmer15-tp1
  build_one gfx11-hy41-tp2
  build_one gfx11-hy41-tp1
  build_one gfx11-dsv41-tp2
  build_one gfx11-dsv41-tp1
else
  build_one "$TARGET"
fi
