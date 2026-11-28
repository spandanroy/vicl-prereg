#!/bin/bash
# D1-A G0 queue (PLAN_D1A_G0.md, frozen): checks -> cal -> [anchor] -> run -> analyze. Modelled on explore/e0p/e0ps_queue.sh:
# flock on explore/.gpu.lock.0 (held across the GPU parts) + discovery GpuLock(exclusive=False) around each GPU python call.
# Stops at the first failure with "FAILED at <step> (rc=N)"; stops after cal with "FAILED at anchor" if the clean CAL IoU is
# more than 15 points below the SegGPT paper one-shot FSS-1000 mIoU. Ends with G0_DONE.
# Launch detached from experiments/ps1_ptu (do not run as a Claude background task):
#   setsid nohup explore/d1/g0_queue.sh < /dev/null > /dev/null 2>&1 &
# Smoke (SMOKE block, tiny sizes, runs/smoke/ only, no locks): G0_SMOKE=1 explore/d1/g0_queue.sh
cd "$(dirname "$0")/../.." || exit 1                       # experiments/ps1_ptu
SMOKE=${G0_SMOKE:-0}
PY=/home/tempRahul/chronos_testbed/.venv/bin/python
D=explore/d1
if [ "$SMOKE" = 1 ]; then LOG=$D/logs/g0_queue_smoke.log; SFLAG=--smoke; RUNS=$D/runs/smoke; SFX=_smoke; LOCKF=$D/.g0_queue_smoke.lock
else LOG=$D/logs/g0_queue.log; SFLAG=; RUNS=$D/runs; SFX=; LOCKF=$D/.g0_queue.lock; fi
mkdir -p $D/logs/g0 $RUNS
exec >>"$LOG" 2>&1
ts() { date '+%F %T'; }
exec 7>$LOCKF
flock -n 7 || { echo "[$(ts)] g0 queue already running"; exit 1; }
source ../../activate_chronos.sh >/dev/null 2>&1
fail() { echo "[$(ts)] FAILED at $1 (rc=$2); stopping"; exit "$2"; }

if [ "$SMOKE" != 1 ]; then
  echo "[$(ts)] taking explore/.gpu.lock.0"
  exec 8>explore/.gpu.lock.0
  flock 8
  echo "[$(ts)] explore/.gpu.lock.0 acquired"
fi

# gpu STEP args...: one g0.py call (under the discovery GpuLock(exclusive=False) unless smoke)
gpu() {
  local step=$1; shift
  echo "[$(ts)] start $step"
  if [ "$SMOKE" = 1 ]; then
    $PY $D/g0.py "$@" $SFLAG > $D/logs/g0/${step}${SFX}.log 2>&1
  else
    $PY -c "
import sys, subprocess, time; sys.path.insert(0, '../../discovery')
from harness.gpu import GpuLock
with GpuLock(exclusive=False, log=lambda m: print(m, flush=True)):
    print(time.strftime('[%F %T]') + ' [g0] discovery GpuLock acquired', flush=True)
    sys.exit(subprocess.call(['$PY', '$D/g0.py'] + sys.argv[1:]))" "$@" > $D/logs/g0/${step}.log 2>&1
  fi
  local rc=$?
  echo "[$(ts)] done $step rc=$rc"
  [ $rc -eq 0 ] || fail "$step" $rc
}

gpu checks --part checks
gpu cal --part cal

# anchor: clean CAL icl IoU vs the SegGPT paper one-shot FSS-1000 mIoU (85.6, arXiv 2304.03284 Table 2); fail if > 15 points below
$PY - "$RUNS/g0_severity.json" "$SMOKE" <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1])); smoke = sys.argv[2] == "1"
iou, paper, tol = 100 * s["clean_anchor_iou"], s["paper_oneshot_miou"], s["anchor_tol_points"]
print("anchor: clean CAL icl IoU %.2f vs paper %.1f (tolerance %.0f points below)%s" % (iou, paper, tol, " [smoke: not enforced]" if smoke else ""))
sys.exit(0 if (smoke or iou >= paper - tol) else 1)
PYEOF
rc=$?; [ $rc -eq 0 ] || fail anchor $rc

gpu run --part run
if [ "$SMOKE" != 1 ]; then
  exec 8>&-
  echo "[$(ts)] GPU parts done; released explore/.gpu.lock.0"
fi
# analyze is CPU only (numpy bootstrap)
echo "[$(ts)] start analyze"
CUDA_VISIBLE_DEVICES="" $PY $D/g0.py --part analyze $SFLAG > $D/logs/g0/analyze${SFX}.log 2>&1
rc=$?; echo "[$(ts)] done analyze rc=$rc"; [ $rc -eq 0 ] || fail analyze $rc
echo "[$(ts)] G0_DONE"
