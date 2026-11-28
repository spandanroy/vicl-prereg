#!/bin/bash
# D1-C pilot queue (PLAN_D1C_PILOT.md): checks -> fit (CPU) -> cal -> run -> analyze. flock explore/.gpu.lock.0 across the GPU
# parts + discovery GpuLock(exclusive=False) around each GPU python call. Stops at the first failure ("FAILED at <step>").
# Ends with D1C_PILOT_DONE. Launch detached from experiments/ps1_ptu:
#   setsid nohup explore/d1/d1c_pilot_queue.sh < /dev/null > /dev/null 2>&1 &
# Smoke: D1C_SMOKE=1 explore/d1/d1c_pilot_queue.sh   (2 episodes, runs/d1c_pilot/smoke/, same locks)
cd "$(dirname "$0")/../.." || exit 1
SMOKE=${D1C_SMOKE:-0}
PY=/home/tempRahul/chronos_testbed/.venv/bin/python
D=explore/d1
if [ "$SMOKE" = 1 ]; then SFLAG=--smoke; LOG=$D/logs/d1c_pilot_smoke.log; SFX=_smoke; else SFLAG=; LOG=$D/logs/d1c_pilot.log; SFX=; fi
mkdir -p $D/logs/d1c_pilot
exec >>"$LOG" 2>&1
ts() { date '+%F %T'; }
exec 7>$D/.d1c_pilot_queue$SFX.lock
flock -n 7 || { echo "[$(ts)] d1c pilot queue already running"; exit 1; }
source ../../activate_chronos.sh >/dev/null 2>&1
fail() { echo "[$(ts)] FAILED at $1 (rc=$2); stopping"; exit "$2"; }
if [ "$SMOKE" != 1 ]; then
  sha256sum -c --quiet <(cd $D && awk 'NF>=2 && $1 ~ /^[0-9a-f]{64}$/ {print $1"  "$2}' runs/d1c_pilot/freeze.txt | sed "s#  #  $D/#") \
    || fail freeze 4
  echo "[$(ts)] freeze check ok"
fi
echo "[$(ts)] taking explore/.gpu.lock.0"; exec 8>explore/.gpu.lock.0; flock 8; echo "[$(ts)] explore/.gpu.lock.0 acquired"
gpu() {
  local step=$1; shift; echo "[$(ts)] start $step"
  $PY -c "
import sys, subprocess, time; sys.path.insert(0, '../../discovery')
from harness.gpu import GpuLock
with GpuLock(exclusive=False, log=lambda m: print(m, flush=True)):
    print(time.strftime('[%F %T]') + ' discovery GpuLock acquired', flush=True)
    sys.exit(subprocess.call(['$PY', '$D/d1c_pilot.py'] + sys.argv[1:]))" "$@" $SFLAG > $D/logs/d1c_pilot/${step}${SFX}.log 2>&1
  local rc=$?; echo "[$(ts)] done $step rc=$rc"; [ $rc -eq 0 ] || fail "$step" $rc
}
cpu() {
  local step=$1; shift; echo "[$(ts)] start $step"
  CUDA_VISIBLE_DEVICES="" $PY $D/d1c_pilot.py "$@" $SFLAG > $D/logs/d1c_pilot/${step}${SFX}.log 2>&1
  local rc=$?; echo "[$(ts)] done $step rc=$rc"; [ $rc -eq 0 ] || fail "$step" $rc
}
gpu checks --part checks
cpu fit --part fit
gpu cal --part cal
gpu run --part run
exec 8>&-; echo "[$(ts)] GPU parts done; released explore/.gpu.lock.0"
cpu analyze --part analyze
echo "[$(ts)] $(head -3 $D/runs/d1c_pilot/${SMOKE:+}$( [ "$SMOKE" = 1 ] && echo smoke/ )pilot_summary.md | tail -1)"
echo "[$(ts)] D1C_PILOT_DONE"
