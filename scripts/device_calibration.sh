#!/usr/bin/env bash
# Calibrate the inspector for one device class (ADR-042, ADR-044): digitize the calibration pages
# on this machine, label, shard and score them, calibrate, and package a bundle for this machine.
# Every step resumes or skips finished work, so running the same command again continues.
#
#   python scripts/calib_subset.py --work data/rtx/data/build --dataset data/rtx/data/ecg-image-database \
#       --share 0.333 --out data/calib_mps                     # once: the work folder
#   scripts/device_calibration.sh --work data/calib_mps --device mps --runs data/rtx/runs/ens_v1 \
#       --bundle data/bundles/v1-mps [--steps "digitize labels shards score calibrate bundle"]
#
# Runs at low priority (nice 10) so the machine stays usable, and on macOS under `caffeinate -i`
# so the machine does not sleep mid-step. Logs to logs/sessions/.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WORK="" DEVICE="" RUNS="" BUNDLE="" PLACEMENT=auto WORKERS=1 JOBS=4 MODEL_ID=ens_v1
STEPS="digitize labels shards score calibrate bundle"
while [ $# -gt 0 ]; do
  case "$1" in
    --work) WORK="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --bundle) BUNDLE="$2"; shift 2 ;;
    --placement) PLACEMENT="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
for v in WORK DEVICE RUNS BUNDLE; do
  [ -n "${!v}" ] || { echo "--$(echo "$v" | tr 'A-Z' 'a-z') is required" >&2; exit 2; }
done
[ -f "$WORK/index.parquet" ] || { echo "$WORK/index.parquet missing: run scripts/calib_subset.py first" >&2; exit 2; }

mkdir -p logs/sessions
LOG="logs/sessions/device-calibration-$(date +%Y%m%dT%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
PY=.venv/bin/python
# macOS: keep the machine awake while a step runs (a sleeping Mac paused the first run for 15 min)
AWAKE=""
command -v caffeinate >/dev/null 2>&1 && AWAKE="caffeinate -ims"
ECGQG="$AWAKE nice -n 10 $PY -m ecgqg.cli"
PRED="$WORK/predictions/calib_${MODEL_ID}.parquet"
CAL="$WORK/calibration/calibration.json"
say() { echo "[device-calibration $(date +%H:%M:%S)] $*"; }
say "commit $(git rev-parse --short HEAD), device $DEVICE ($PLACEMENT), work $WORK, steps: $STEPS"

for step in $STEPS; do
  case "$step" in
    digitize)  cmd="$ECGQG digitize-all --index $WORK/index.parquet --splits $WORK/splits.json --cache $WORK/cache \
--only calib --device $DEVICE --placement $PLACEMENT --workers $WORKERS" ;;
    labels)    cmd="$ECGQG labels --cache $WORK/cache --index $WORK/index.parquet --splits $WORK/splits.json \
--out $WORK/labels.parquet --workers $JOBS" ;;
    shards)    cmd="$ECGQG shards --split calib --labels $WORK/labels.parquet --splits $WORK/splits.json \
--cache $WORK/cache --out $WORK/shards --workers $JOBS" ;;
    score)     cmd="$ECGQG score --runs $RUNS/seed* --split calib --shards $WORK/shards --out $PRED --model-id $MODEL_ID" ;;
    calibrate) cmd="$ECGQG calibrate --pred $PRED --labels $WORK/labels.parquet --splits $WORK/splits.json --out $CAL" ;;
    bundle)    if [ -d "$BUNDLE" ]; then say "bundle: $BUNDLE exists, skipped"; continue; fi
               cmd="$ECGQG bundle --runs $RUNS/seed* --calibration $CAL --digitizer-device $DEVICE \
--digitizer-placement $PLACEMENT --out $BUNDLE" ;;
    *) say "unknown step $step"; exit 2 ;;
  esac
  say "start $step: $cmd"
  t0=$(date +%s)
  $cmd
  rc=$?
  say "end $step: exit $rc after $(( $(date +%s) - t0 )) s"
  [ $rc -eq 0 ] || { say "stopped: $step failed"; exit $rc; }
done
say "all steps done"
