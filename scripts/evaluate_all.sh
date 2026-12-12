#!/usr/bin/env bash
# E2: regenerate every result of the write-up from the stored artifacts with one command
# (design contract, Stage 5). CPU only, minutes. Deterministic: a rerun gives the same digest.txt.
#
#   scripts/evaluate_all.sh                       # defaults below
#   WORK=... TRUTH=... OUT=... scripts/evaluate_all.sh
#
# Steps
#   1. the single-member tables (member 0 of ens_v1, cut from the stored ensemble tables)
#   2. ecgqg calibrate for every scorer (model, single member, both ablations, both baselines) on the
#      evaluation grid configs/eval_grid.yaml (the release grid plus more tolerances)
#   3. check: the release grid's points get exactly the thresholds the bundle carries
#   4. check: the test labels rebuilt on this machine (TRUTH) equal the build's test labels
#   5. ecgqg evaluate -> $OUT/results
set -euo pipefail
cd "$(dirname "$0")/.."

WORK=${WORK:-data/rtx/data/build}            # RTX handover: labels, splits, predictions, baselines, cache
TRUTH=${TRUTH:-data/eval_test}               # scripts/fetch_truth.py + ecgqg labels: diagnostics, truth index
OUT=${OUT:-data/eval}
BUNDLE_CAL=${BUNDLE_CAL:-data/bundles/v1-cuda/calibration.json}
RUNTIME_OUT=${RUNTIME_OUT:-"data/runtime_demo/out data/runtime_demo/out_mps"}
GRID=configs/eval_grid.yaml
BIN=.venv/bin
MODEL=ens_v1

echo "== 1. single-member tables"
$BIN/python scripts/member_tables.py --pred "$WORK/predictions" --model $MODEL --member 0 --out "$OUT/predictions"

echo "== 2. calibrate every scorer on $GRID"
mkdir -p "$OUT/calibration"
cal() {   # model_id, calib prediction table
    $BIN/ecgqg calibrate --pred "$2" --labels "$WORK/labels.parquet" --splits "$WORK/splits.json" \
        --grid $GRID --out "$OUT/calibration/$1.json" > "$OUT/calibration/$1.log" 2>&1
    echo "   $1: $(grep headline "$OUT/calibration/$1.log" | sed 's/.*headline: //')"
}
cal $MODEL "$WORK/predictions/calib_$MODEL.parquet"
cal ${MODEL}_m0 "$OUT/predictions/calib_${MODEL}_m0.parquet"
cal abl_image_only "$WORK/predictions/calib_abl_image_only.parquet"
cal abl_no_grid "$WORK/predictions/calib_abl_no_grid.parquet"
cal baseline1 "$WORK/baselines/calib_baseline1.parquet"
cal baseline2 "$WORK/baselines/calib_baseline2.parquet"

echo "== 3. the release grid's thresholds match the bundle ($BUNDLE_CAL)"
$BIN/python - "$BUNDLE_CAL" "$OUT/calibration/$MODEL.json" <<'EOF'
import json, sys
b, e = (json.load(open(p)) for p in sys.argv[1:3])
ev = {p["name"]: p for p in e["operating_points"]}
bad = [p["name"] for p in b["operating_points"]
       if any(p[k] != ev[p["name"]][k] for k in ("threshold_u", "q_hat", "accept_none", "calib_yield", "calib_far"))]
if bad:
    sys.exit(f"   MISMATCH at {bad}")
print(f"   {len(b['operating_points'])} points identical")
EOF

if [ -f "$TRUTH/labels.parquet" ]; then
    echo "== 4. test labels rebuilt here ($TRUTH) against the build's"
    $BIN/python - "$WORK/labels.parquet" "$TRUTH/labels.parquet" <<'EOF'
import sys
import numpy as np, pyarrow.parquet as pq
a, b = (pq.read_table(p).to_pandas() for p in sys.argv[1:3])
a, b = (t[t.split == "test"].set_index(["image_id", "region_id"]).sort_index() for t in (a, b))
assert a.index.equals(b.index), "different regions"
assert (a.label_status == b.label_status).all(), "different label status"
ok = a.label_status == "ok"
d = np.abs(a.error_mv[ok] - b.error_mv[ok]).max()
m = max(np.abs(np.stack(a.error_map[ok]) - np.stack(b.error_map[ok])).max(), 0)
print(f"   {len(a)} test regions, {int(ok.sum())} ok; max difference: error {d:.2e} mV, map {m:.2e} (log)")
if d > 1e-9:
    sys.exit("   the rebuilt labels differ from the build's")
EOF
    DIAG=(--diagnostics "$TRUTH/label_diagnostics.parquet" --cache "$WORK/cache" --index "$TRUTH/index.parquet")
else
    echo "== 4. skipped: no $TRUTH/labels.parquet (quality, repair and overlays will be left out)"
    DIAG=()
fi

echo "== 5. evaluate"
CALS=()
for m in $MODEL ${MODEL}_m0 abl_image_only abl_no_grid baseline1 baseline2; do CALS+=("$OUT/calibration/$m.json"); done
RT=()
for d in $RUNTIME_OUT; do [ -f "$d/run_info.json" ] && RT+=("$d"); done
$BIN/ecgqg evaluate --pred "$WORK/predictions" "$WORK/baselines" "$OUT/predictions" --labels "$WORK/labels.parquet" \
    --calibration "${CALS[@]}" --model $MODEL --out "$OUT/results" ${DIAG[@]+"${DIAG[@]}"} \
    ${RT[@]+--runtime-out "${RT[@]}"}
echo "digest: $(cat "$OUT/results/digest.txt")"
