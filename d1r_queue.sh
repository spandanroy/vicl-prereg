#!/bin/bash
# D1-R queue (PLAN_D1R.md): freeze check -> run --cond $COND -> analyze. flock explore/.gpu.lock.0 + discovery GpuLock(exclusive=False).
# Launch detached from experiments/ps1_ptu:  COND=fog setsid nohup explore/d1/d1r_queue.sh < /dev/null > /dev/null 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
COND=${COND:-fog}
PY=/home/tempRahul/chronos_testbed/.venv/bin/python
D=explore/d1; LOG=$D/logs/d1r_$COND.log
mkdir -p $D/logs
exec >>"$LOG" 2>&1
ts() { date '+%F %T'; }
fail() { echo "[$(ts)] FAILED at $1 (rc=$2)"; exit "$2"; }
source ../../activate_chronos.sh >/dev/null 2>&1
sha256sum -c --quiet <(cd $D && awk 'NF>=2 && $1 ~ /^[0-9a-f]{64}$/ {print $1"  "$2}' runs/d1r/freeze.txt | sed "s#  #  $D/#") || fail freeze 4
echo "[$(ts)] freeze check ok; taking explore/.gpu.lock.0"; exec 8>explore/.gpu.lock.0; flock 8; echo "[$(ts)] lock acquired"
$PY -c "
import sys, subprocess, time; sys.path.insert(0, '../../discovery')
from harness.gpu import GpuLock
with GpuLock(exclusive=False, log=lambda m: print(m, flush=True)):
    print(time.strftime('[%F %T]') + ' discovery GpuLock acquired', flush=True)
    sys.exit(subprocess.call(['$PY', '$D/d1r.py', '--part', 'run', '--cond', '$COND']))" || fail run $?
exec 8>&-; echo "[$(ts)] run done; released lock"
CUDA_VISIBLE_DEVICES="" $PY $D/d1r.py --part analyze --cond $COND || fail analyze $?
echo "[$(ts)] D1R_DONE"
