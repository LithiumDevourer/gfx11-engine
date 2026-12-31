#!/usr/bin/env bash
# tools/commit_gate.sh - pre-commit verification gate (8 checks).
# Every commit must pass this with exit 0 and a ZERO gcvm delta.
#
# Environment:
#   GX_GATE_GGUF   path to a Q2_0 GGUF shard 1 (required for check 7 tokenization)
#   GATE_FAST=1    skip the FP32 oracle comparison in check 1 (--no-oracle)
#
# This is the public form of the private gate: the model path is supplied via
# GX_GATE_GGUF instead of a hardcoded machine path.
set -u
cd "$(dirname "$0")/.."
BIN=./build/test_tp2_fast
OUT=/tmp/cg_$$
mkdir -p "$OUT"
GGUF="${GX_GATE_GGUF:-}"
MODEL_ARGS=()
if [ -n "$GGUF" ]; then
  MODEL_ARGS=(--model "$GGUF")
fi
ORACLE_ARGS=()
if [ "${GATE_FAST:-0}" != "1" ] && [ -d "oracle/q2_0" ]; then
  ORACLE_ARGS=(--oracle oracle/q2_0)
fi
FAILS=0; NRUN=0; TOTAL=8
cleanup() { rm -rf "$OUT"; }
trap cleanup EXIT

say() { printf '%s\n' "$*"; }
pass() { printf '[GATE %d/%d PASS] %s\n' "$NRUN" "$TOTAL" "$*"; }
fail() { printf '[GATE %d/%d FAIL] %s\n' "$NRUN" "$TOTAL" "$*"; FAILS=$((FAILS+1)); }
chk() { NRUN=$((NRUN+1)); say "--- $NRUN/$TOTAL $*"; }

run() {
  local tag="$1" needle="$2"; shift 2
  "$@" > "$OUT/$tag.log" 2>&1; local rc=$?
  if [ $rc -ne 0 ]; then say "    $tag rc=$rc"; tail -5 "$OUT/$tag.log" | sed 's/^/    /'; return 1; fi
  if ! grep -qF "$needle" "$OUT/$tag.log"; then
    say "    $tag missing: $needle"; grep -E "FAIL|RESULT|rc=" "$OUT/$tag.log" | tail -6 | sed 's/^/    /'; return 1
  fi
  grep -E "RESULT|PASS \(|selftest rc=|batch-only:|worst cos" "$OUT/$tag.log" | tail -3 | sed 's/^/    /'
  return 0
}

SHA=$(git rev-parse --short HEAD 2>/dev/null || echo none)
[ -n "$(git status --porcelain 2>/dev/null)" ] && SHA="$SHA-dirty"
say "=== commit_gate.sh @ $SHA $(date -u +%Y-%m-%dT%H:%M:%SZ)"

if [ ! -x "$BIN" ]; then
  say "!! missing or non-executable $BIN - run ./tools/build_tp2_fast.sh first"
  exit 2
fi

# ---- check 0: baseline instrumentation + link hygiene (not counted) --------
say "--- baseline: gcvm lines + ldd (not counted as a check)"
dmesg | grep -i gcvm > "$OUT/gcvm0.txt" 2>/dev/null || true
G0=$(wc -l < "$OUT/gcvm0.txt")
BADL=$(ldd "$BIN" 2>/dev/null | grep -cE 'core-10\.0|core-10\.1')
MISS=$(ldd "$BIN" 2>/dev/null | grep -c 'not found')
if [ "$BADL" -eq 0 ] && [ "$MISS" -eq 0 ]; then pass "baseline ldd 0 bad refs (G0=$G0)"; else fail "ldd bad=$BADL missing=$MISS"; fi

# ---- check 1: Q2_0 default-path Gate A/B (GATE_FAST=1 -> --no-oracle) -----
chk "q2_gate_ab"
if [ "${GATE_FAST:-0}" = "1" ]; then
  run "q2_gate_ab" "RESULT: PASS (0 failing gates)" $BIN "${MODEL_ARGS[@]}" --mode sdot4 --hc-quant q8 --no-oracle
else
  run "q2_gate_ab" "RESULT: PASS (0 failing gates)" $BIN "${MODEL_ARGS[@]}" "${ORACLE_ARGS[@]}" --mode sdot4 --hc-quant q8
fi && pass "q2_gate_ab" || fail "q2_gate_ab"

# ---- check 2: Q2_0 default-mode batched T=5 parity -------------------------
chk "q2_bt5 (default FP16 KV)"
run "q2_bt5" "=== batch-only: PASS ===" $BIN "${MODEL_ARGS[@]}" --mode sdot4 --hc-quant q8 --bt 5 --batch-only \
  && pass "q2_bt5" || fail "q2_bt5"

# ---- check 3: native quant selection unit gate -----------------------------
chk "iq_kquant"
run "iq_kquant" "RESULT: PASS (native quant unit gate)" $BIN --iq-kquant-selftest && pass "iq_kquant" || fail "iq_kquant"

# ---- check 4: cold-expert CPU dot unit gate (12/12) ------------------------
chk "cpu_moe"
run "cpu_moe" "PASS (0 failing cases)" $BIN --cpu-moe-selftest && pass "cpu_moe" || fail "cpu_moe"

# ---- check 5: serve selftest (sampler / prefix reuse / top-k parity) -------
chk "serve"
run "serve" "serve selftest rc=0" $BIN "${MODEL_ARGS[@]}" --mode sdot4 --hc-quant q8 --serve-selftest && pass "serve" || fail "serve"

# ---- check 6: NVMe KV store selftest, BOTH arms ---------------------------
chk "kv_nvme (scalar + indexed)"
mkdir -p "$OUT/kv0" "$OUT/kv1"
KOK=1
run "kv_nvme_scalar" "PASS (0 bad)" $BIN "${MODEL_ARGS[@]}" --mode sdot4 --hc-quant q8 --kv int8 --kv-nvme-selftest \
  --kv-cache-dir "$OUT/kv0" || KOK=0
run "kv_nvme_indexed" "PASS (0 bad)" $BIN "${MODEL_ARGS[@]}" --mode sdot4 --hc-quant q8 --kv int8 --qsa-indexer 1 \
  --kv-resident 2048 --max-context 36864 --prefill-chunk 2048 --kv-nvme-selftest \
  --kv-cache-dir "$OUT/kv1" || KOK=0
[ $KOK -eq 1 ] && pass "kv_nvme both arms 0 bad" || fail "kv_nvme arm(s) failed"

# ---- check 7: chunked-prefill determinism on real prose with indexer ON ----
chk "determinism 4K C=512 x2 (real prose, --kv int8 --qsa-indexer 1)"
DOK=1
head -c 24000 src/serve/http_server.hpp > "$OUT/prose.txt"
if [ -z "$GGUF" ] || [ ! -f "$GGUF" ]; then
  say "    GX_GATE_GGUF is not set or missing; cannot tokenize real prose"
  DOK=0
else
  IDS=$(python3 tools/tok.py "$GGUF" "$(cat "$OUT/prose.txt")" 2>/dev/null | tr ' ' '\n' | head -4096 | tr '\n' ' ')
  if [ -z "$IDS" ]; then
    say "    tokenize real prose (tools/tok.py) returned 0 ids"
    DOK=0
  else
    printf 'q4k|%s\n' "$IDS" > "$OUT/p4k.txt"
  fi
fi
for n in 1 2; do
  [ $DOK -eq 1 ] || break
  "$BIN" "${MODEL_ARGS[@]}" --mode sdot4 --hc-quant q8 --kv int8 --qsa-indexer 1 --eval-file "$OUT/p4k.txt" \
         --eval-out "$OUT/p4k_$n.txt" --eval-gen 64 --prefill-chunk 512 > "$OUT/p4k_$n.log" 2>&1 || DOK=0
done
if [ $DOK -eq 1 ]; then
  [ -s "$OUT/p4k_1.txt" ] || { DOK=0; say "    empty $OUT/p4k_1.txt"; }
  [ -s "$OUT/p4k_2.txt" ] || { DOK=0; say "    empty $OUT/p4k_2.txt"; }
  grep -qF "eval: 1 ok, 0 failed" "$OUT/p4k_1.log" || { DOK=0; say "    run 1 did not report eval: 1 ok, 0 failed"; }
  grep -qF "eval: 1 ok, 0 failed" "$OUT/p4k_2.log" || { DOK=0; say "    run 2 did not report eval: 1 ok, 0 failed"; }
  cmp -s "$OUT/p4k_1.txt" "$OUT/p4k_2.txt" || { DOK=0; say "    outputs differ"; }
fi
if [ $DOK -eq 1 ]; then
  pass "determinism 4K C=512 x2 IDENTICAL ($(sha256sum "$OUT/p4k_1.txt" | cut -c1-16), $(wc -c < "$OUT/p4k.txt") B prompt)"
else
  fail "determinism 4K C=512 x2 real prose"
  grep -E "prefill:|greedy:|eval:" "$OUT/p4k_1.log" "$OUT/p4k_2.log" 2>/dev/null | tail -6 | sed 's/^/    /'
fi

# ---- check 8: gcvm delta on the actual dmesg LINES -------------------------
chk "gcvm delta (line diff)"
dmesg | grep -i gcvm > "$OUT/gcvm1.txt" 2>/dev/null || true
G1=$(wc -l < "$OUT/gcvm1.txt")
if [ -s "$OUT/gcvm0.txt" ]; then
  NEW_GCVM=$(grep -Fvx -f "$OUT/gcvm0.txt" "$OUT/gcvm1.txt" || true)
else
  NEW_GCVM=$(cat "$OUT/gcvm1.txt")
fi
if [ -z "$NEW_GCVM" ]; then
  pass "gcvm: 0 new lines ($G0 line(s) before, $G1 after, ring-eviction safe)"
else
  fail "gcvm: new line(s) appeared ($G0 -> $G1)"
  printf '%s\n' "$NEW_GCVM" | head -6 | sed 's/^/    /'
fi

say ""
if [ $FAILS -eq 0 ]; then
  say "=== commit_gate: ALL $TOTAL CHECKS PASS"
  exit 0
fi
say "=== commit_gate: $FAILS CHECK(S) FAILED"
exit 1
