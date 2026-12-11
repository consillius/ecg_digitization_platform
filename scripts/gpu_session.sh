#!/usr/bin/env bash
# One working session on the GPU machine: continue the build-and-train pipeline where it stopped,
# and stop cleanly at a deadline. Every step resumes or skips finished work (ADR-027, ADR-030),
# so running the same command in the next session continues; nothing is done twice.
#
#   scripts/gpu_session.sh --until 08:45                       # default steps, see STEPS below
#   scripts/gpu_session.sh --until 18:00 --steps "train:1 train:2"
#
# Steps, in the order given:
#   digitize   digitize-all over test, calib, val, train (engine: resumes; SIGTERM finishes the
#              pages in progress, then stops)
#   labels     the label table (skips itself when up to date)
#   shards     all splits' shards (skips itself when up to date)
#   check      scripts/plane_b_check.py on the build: writes plane_b_report.json for review; its
#              result does not stop the session (some of its checks were written for the Mac sample)
#   train:N    ensemble member with seed N (resumes from last.pt; SIGTERM finishes the step,
#              checkpoints and stops)
#   score:R:S  C2 scorer: every member under runs/R/ (seed*) on split S, written to
#              $WORK/predictions/S_R.parquet (skips itself when up to date), e.g. score:ens_v1:calib
# At the deadline the running step gets SIGTERM, and the session ends after it has stopped.
# Run inside tmux. Each session writes logs/sessions/<start time>.log.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck source=/dev/null
source scripts/remote_env.sh

UNTIL=""
STEPS="digitize labels shards check train:0"
WORK=data/build
PLACEMENT=gpu
WORKERS=2
JOBS=12
MODEL_CFG=configs/model.yaml
while [ $# -gt 0 ]; do
  case "$1" in
    --until) UNTIL="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --placement) PLACEMENT="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --model-cfg) MODEL_CFG="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$UNTIL" ] || { echo "--until HH:MM is required (when this session must end)" >&2; exit 2; }
DEADLINE=$(date -d "$UNTIL" +%s) || exit 2
[ "$DEADLINE" -gt "$(date +%s)" ] || DEADLINE=$((DEADLINE + 86400))     # a time of day already past: tomorrow

mkdir -p logs/sessions
LOG="logs/sessions/$(date +%Y%m%dT%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
PY=.venv/bin/python
RUN_NAME=$($PY -c "import yaml; print(yaml.safe_load(open('$MODEL_CFG'))['name'])")
say() { echo "[session $(date +%H:%M:%S)] $*"; }
say "commit $(git rev-parse --short HEAD), steps: $STEPS, deadline $(date -d "@$DEADLINE" '+%Y-%m-%d %H:%M')"

step_cmd() {
  case "$1" in
    digitize) echo "$PY -m ecgqg.cli digitize-all --index $WORK/index.parquet --splits $WORK/splits.json \
--cache $WORK/cache --workers $WORKERS --device cuda --placement $PLACEMENT" ;;
    labels) echo "$PY -m ecgqg.cli labels --cache $WORK/cache --index $WORK/index.parquet --splits $WORK/splits.json \
--out $WORK/labels.parquet --workers $JOBS" ;;
    shards) echo "$PY -m ecgqg.cli shards --split all --labels $WORK/labels.parquet --splits $WORK/splits.json \
--cache $WORK/cache --out $WORK/shards --workers $JOBS" ;;
    check) echo "$PY scripts/plane_b_check.py --work $WORK" ;;
    train:*) echo "$PY -m ecgqg.cli train --config $MODEL_CFG --seed ${1#train:} --out runs/$RUN_NAME/seed${1#train:} \
--shards $WORK/shards" ;;
    score:*:*) r=${1#score:}; r=${r%%:*}; s=${1##*:}
      ls -d runs/"$r"/seed*/model.pt >/dev/null 2>&1 || return 1
      echo "$PY -m ecgqg.cli score --runs" runs/"$r"/seed* "--split $s --shards $WORK/shards \
--out $WORK/predictions/${s}_${r}.parquet --workers $JOBS" ;;
    *) return 1 ;;
  esac
}

for step in $STEPS; do
  cmd=$(step_cmd "$step") || { say "unknown step $step"; exit 2; }
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    say "deadline reached before $step; the next session continues from here"
    exit 0
  fi
  say "start $step: $cmd"
  # shellcheck disable=SC2086
  $cmd &
  pid=$!
  stopping=0
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$stopping" = 0 ] && [ "$(date +%s)" -ge "$DEADLINE" ]; then
      say "deadline: asking $step (pid $pid) to stop cleanly"
      kill -TERM "$pid"
      stopping=1
    fi
    sleep 5
  done
  wait "$pid"
  rc=$?
  say "end $step: exit $rc"
  if [ "$stopping" = 1 ]; then
    say "stopped at the deadline; run the same command to continue"
    exit 0
  fi
  if [ "$rc" != 0 ] && [ "$step" = check ]; then
    say "check reported failures (exit $rc): review $WORK/plane_b_report.json; continuing"
  elif [ "$rc" != 0 ]; then
    say "$step failed (exit $rc); the session stops here, see the log above"
    exit "$rc"
  fi
done
say "all steps done"
