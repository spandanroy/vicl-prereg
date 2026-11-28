#!/bin/bash
# D1-A selector-stage queue (PLAN_D1A_SEL.md, frozen): checks -> bench -> tune -> eval -> feats -> analyze. Modelled on explore/e0p/e0ps_queue.sh:
# flock on explore/.gpu.lock.0 (held across the GPU parts) + discovery GpuLock(exclusive=False) around each GPU python call.
# Stops at the first failure with "FAILED at <step> (rc=N)". bench fails (before any outcome) if the features cost > 0.2x icl.
# Ends with SEL_DONE.
# Launch detached from experiments/ps1_ptu (do not run as a Claude background task):
#   setsid nohup explore/d1/sel_queue.sh < /dev/null > /dev/null 2>&1 &
# Smoke (SMOKE block, tiny sizes, runs/smoke_sel/ only, no locks): SEL_SMOKE=1 explore/d1/sel_queue.sh
cd "$(dirname "$0")/../.." || exit 1                       # experiments/ps1_ptu
SMOKE=${SEL_SMOKE:-0}
PY=/home/tempRahul/chronos_testbed/.venv/bin/python
D=explore/d1
if [ "$SMOKE" = 1 ]; then LOG=$D/logs/sel_queue_smoke.log; SFLAG=--smoke; RUNS=$D/runs/smoke_sel; SFX=_smoke; LOCKF=$D/.sel_queue_smoke.lock
else LOG=$D/logs/sel_queue.log; SFLAG=; RUNS=$D/runs; SFX=; LOCKF=$D/.sel_queue.lock; fi
mkdir -p $D/logs/sel $RUNS
exec >>"$LOG" 2>&1
ts() { date '+%F %T'; }
exec 7>$LOCKF
flock -n 7 || { echo "[$(ts)] sel queue already running"; exit 1; }
source ../../activate_chronos.sh >/dev/null 2>&1
fail() { echo "[$(ts)] FAILED at $1 (rc=$2); stopping"; exit "$2"; }

if [ "$SMOKE" != 1 ]; then
  echo "[$(ts)] taking explore/.gpu.lock.0"
  exec 8>explore/.gpu.lock.0
  flock 8
  echo "[$(ts)] explore/.gpu.lock.0 acquired"
fi

# gpu STEP args...: one sel.py call (under the discovery GpuLock(exclusive=False) unless smoke)
gpu() {
  local step=$1; shift
  echo "[$(ts)] start $step"
  if [ "$SMOKE" = 1 ]; then
    $PY $D/sel.py "$@" $SFLAG > $D/logs/sel/${step}${SFX}.log 2>&1
  else
    $PY -c "
import sys, subprocess, time; sys.path.insert(0, '../../discovery')
from harness.gpu import GpuLock
with GpuLock(exclusive=False, log=lambda m: print(m, flush=True)):
    print(time.strftime('[%F %T]') + ' [sel] discovery GpuLock acquired', flush=True)
    sys.exit(subprocess.call(['$PY', '$D/sel.py'] + sys.argv[1:]))" "$@" > $D/logs/sel/${step}.log 2>&1
  fi
  local rc=$?
  echo "[$(ts)] done $step rc=$rc"
  [ $rc -eq 0 ] || fail "$step" $rc
}

gpu checks --part checks
gpu bench --part bench
gpu tune --part tune
gpu eval --part eval
gpu feats --part feats
if [ "$SMOKE" != 1 ]; then
  exec 8>&-
  echo "[$(ts)] GPU parts done; released explore/.gpu.lock.0"
fi
# analyze is CPU only (numpy bootstrap)
echo "[$(ts)] start analyze"
CUDA_VISIBLE_DEVICES="" $PY $D/sel.py --part analyze $SFLAG > $D/logs/sel/analyze${SFX}.log 2>&1
rc=$?; echo "[$(ts)] done analyze rc=$rc"; [ $rc -eq 0 ] || fail analyze $rc
echo "[$(ts)] SEL_DONE"
