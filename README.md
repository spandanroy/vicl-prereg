# Pre-registered experiments: test-time action selection for a visual in-context segmentation model

These are the plans, code, freeze records and results of a series of pre-registered studies on SegGPT (ViT-L,
k = 3 demonstrations, 448 px). They are part of PhD research at IIT Hyderabad on compute-aware test-time adaptation
for visual in-context models.

## Start here: the router result (G0b)

| what | file |
|---|---|
| frozen plan (written before any outcome) | [`PLAN_D1A_G0B.md`](PLAN_D1A_G0B.md) |
| code that ran | [`g0b.py`](g0b.py), [`g0b_queue.sh`](g0b_queue.sh) |
| SHA-256 hashes of plan and code, recorded at freeze | [`runs/g0b_freeze.txt`](runs/g0b_freeze.txt) |
| results against the frozen gate | [`G0B_RESULTS.md`](G0B_RESULTS.md), [`runs/g0b.json`](runs/g0b.json) |

The headline numbers (error 0.33 → 0.23; −0.073 vs the best fixed action, 95% CI [−0.086, −0.059]; 16.3× compute) come
from `G0B_RESULTS.md`. The section "Checking the freeze" below verifies the hashes.

## How each study was run

1. **A plan was written before any outcome.** It fixed the data split, conditions, metrics, decision gate and what
   each result licenses.
2. **The plan was frozen before launch.** The plan, the code and any data files the analysis reads were hashed
   (SHA-256) into a freeze file (`runs/*freeze.txt`). The run script checks those hashes and refuses to start if
   anything changed.
3. **Results are reported against the frozen gate,** including failures. Anything computed outside the plan is
   labelled post hoc.

Error is 1 − IoU of the predicted binary foreground mask, averaged over episodes. Confidence intervals are clustered
bootstrap intervals over classes (FSS-1000 studies).

## Studies

| study | plan | code | results | outcome |
|---|---|---|---|---|
| G0: headroom of 7 cheap test-time actions under synthetic shift (FSS-1000) | `PLAN_D1A_G0.md` | `g0.py`, `g0_queue.sh` | `G0_RESULTS.md`, `runs/g0*` | passes; the leave-one-out router ≈ the best fixed action |
| G0b: harsher, 8-bit quantised shifts on fresh classes | `PLAN_D1A_G0B.md` | `g0b.py`, `g0b_queue.sh`, `g0b_pilot*.py` | `G0B_RESULTS.md`, `runs/g0b*` | passes: the router cuts error .33 → .23 and beats the best fixed action by .073 [.059, .086], at 16.3× compute |
| SEL: cheap (≈1×) selectors trained to imitate the router | `PLAN_D1A_SEL.md` | `sel.py`, `sel_queue.sh` | `runs/sel*` | **fails** the frozen no-harm rule; no claim |
| D1-C: do demonstration labels pick remedies for new shift kinds? | `PLAN_D1C_PILOT.md` | `d1c_*.py`, `d1c_pilot_queue.sh` | `D1C_PILOT_RESULTS.md`, `runs/d1c_pilot/` | **0 of 6** kinds qualify |
| D1-R: real fog (ACDC): do clean demonstrations hurt, and does self-prompting help? | `PLAN_D1R.md` | `d1r.py`, `d1r_queue.sh`, `d1r_confcheck.py` | `D1R_FOG_RESULTS.md`, `runs/d1r/` | **fails** gate 1: clean ≈ fog demonstrations (error .162 vs .164) |

## Checking the freeze

Every plan and code file here matches its recorded hash. The commands below check them. Five feature files listed in
`runs/d1c_pilot/freeze.txt` (`*.pt`) are not included because of their size.

```bash
for f in runs/*freeze.txt runs/*/freeze.txt; do
  awk 'NF>=2 && $1 ~ /^[0-9a-f]{64}$/ {print $1"  "$2}' "$f" | while read h n; do
    b=$(basename "$n"); [ -f "$b" ] && echo "$(sha256sum "$b" | cut -c1-64 | grep -q "$h" && echo OK || echo MISMATCH) $b"
  done
done | sort -u
```

## Notes

- **Data is not included.** FSS-1000 and ACDC must be obtained from their official sources. ACDC requires
  registration.
- The queue scripts contain absolute paths from the machine they ran on. They are kept unchanged so that their hashes
  still match.
- These studies include negative results by design. The frozen rules, not the outcomes, decided what is claimed.
