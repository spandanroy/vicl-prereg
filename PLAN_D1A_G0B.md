# D1-A G0b: cheap headroom for SegGPT under harsher, information-losing shifts (exploratory pre-registration)

Parent: PLAN_D1A_G0.md (G0, frozen a653ce39) and G0_RESULTS.md. On 2026-11-27 the user chose "new G0, harsher shifts".
This plan is frozen by hashing it, `g0b.py` and `g0b_queue.sh` into `explore/d1/runs/g0b_freeze.txt` before the first
outcome run. Unless stated otherwise, everything is as in PLAN_D1A_G0.md: model, data, prompt rendering, error metric,
actions, policies, bootstrap, checks and lock pattern. Nothing here is confirmatory.

## 0. What G0 showed, and why G0b changes what it changes

**G0 passed the frozen rule, but:**
- den matched always-`r_smooth` (den − BFA −.0004 [−.009, .009]) at 15.9× icl.
- The gain was almost all in the noise cells.
- SegGPT barely reacted to dark (max CAL drop .027) or haze (.008), so the severities collapsed to 4 unique seen cells.

**Hypothesis (not established):** G0 applied dark and haze in float and never quantised them. Both maps are monotone and
lose no information in float, and SegGPT may simply be invariant to such re-mappings. Its input normalisation is a fixed
mean and std, so it does not undo them by itself. G0b cannot separate "quantisation" from "harsher range"; it asks only
whether harsher, information-losing versions open headroom.

**Changes in G0b** (each one answers a G0 finding):

1. **Information-losing shifts.** Every shifted image is quantised to 8 bits after the shift, as stored images are:
   x′ ← round(255·x′)/255. Clean images are quantised the same way, so the clean cell is comparable. The grids are
   extended into the range where that quantisation removes information (§2).
2. **A new condition (iv), den beats the best fixed action.** This is the question G0's rule did not ask (§4).
3. **Fresh G0b episodes from RESERVE**, so the G0 outcomes never touch G0b's decision episodes.
4. **The clean-cell oracle floor is reported next to every oracle ratio.**

## 1. Blocks and episodes

| Block | perm positions | episodes | seed offset | use |
|---|---|---|---|---|
| SMOKE | 0–9 | – | 0 | smoke only |
| CAL | 10–109 | 100 | 1 | the G0 CAL block, re-used for calibration only, on new grid values |
| G0 | 110–309 | – | – | spent; not used |
| **G0B** | 310–509 | 200 | 3 | decision block |
| RESERVE | 510–999 | 490 | – | untouched, for a selector stage |

- Permutation seed 7101, episode seed 7102 + offset, noise seed 7103. Each episode has 3 demos and 1 query of the same
  class.
- Conditions: BOTH is primary (all 4 images shifted). QUERY (query only) runs on the first 100 G0B episodes and is
  reported only.

## 2. Shifts (pixel values in [0, 1]; every shifted and clean image is then 8-bit quantised)

| kind | formula | candidate grid (mild → harsh) |
|---|---|---|
| dark | s · x^(2 − s) | s ∈ {.05, .035, .025, .018, .012, .009, .007, .005} |
| haze | (1 − a) x + .8a | a ∈ {.9, .93, .95, .97, .98, .985, .99} |
| noise | clip(x + N(0, σ²)) | σ ∈ {.12, .16, .20, .24, .28, .32, .40} |
| blur (held out) | Gaussian, kernel radius ⌈3σ⌉ | σ ∈ {4, 6, 8, 12, 16, 24} |

The grids were set after a pre-freeze pilot (see the disclosure at the end). They aim to span the .05 / .15 / .30 targets
with several steps between them.

- Noise is fixed per episode and per slot (as in G0), so every action sees identical noise.
- **Reference points:**
  - At dark s = .012 the brightest pixel maps to 3/255, so about 4 grey levels survive; at s = .005 about 2.
  - At haze a = .98 the contrast is .02, about 5 levels around 204/255; at a = .99 about 3.
- **Calibration** works as in G0 (CAL block, BOTH, icl only):
  - Severity j ∈ {1, 2, 3} is the mildest grid value whose mean IoU drop vs the quantised clean cell is ≥ .05 / .15 / .30.
  - If no value reaches a target, the largest value is used and the miss is logged.
  - Duplicates are kept and pooled once.
- Cells: clean + up to 9 unique seen cells (dark, haze, noise × 3) + up to 3 blur cells.
- **Pilot severities are expected, not fixed.** Calibration on the full grids decides them.

## 3. Actions and policies

These are identical to PLAN_D1A_G0.md §4–5:
- Actions: `icl`, `r_gamma`, `r_dehaze`, `r_smooth`, `m_gamma`, `m_dehaze`, `m_smooth` (the cheap set, each 1× icl by
  canvas forwards); `tta_flip` (2×) is reported only.
- Policies: oracle-cheap, BFA (pooled), CBF (per cell), den (demo-LOO argmin, ties go to icl).

Restorations run on the quantised shifted images, and their outputs are not re-quantised. They are left unchanged on
purpose, so that G0 and G0b differ only in the shifts. With r_gamma's g ≥ .3 clip, very dark images are only partly
brightened; that is a property of the fixed action, not something to tune.

## 4. G0b decision rule (BOTH, pooled over the unique seen shifted cells)

- **Pool, BFA and bootstrap** are as in G0 §6: 2000 resamples, episodes as clusters, BFA and CBF re-chosen in every
  resample, 95% percentile CIs.
- **Conditions:**
  - (i) Oracle headroom: mean err(oracle) ≤ .9 · mean err(icl).
  - (ii) Reachable vs icl: the CI upper bound of err(den) − err(icl) is < 0.
  - (iii) Selection headroom beyond a fixed action: mean err(oracle) ≤ .9 · mean err(BFA).
  - **(iv) Reachable beyond a fixed action (new): the CI upper bound of err(den) − err(BFA) is < 0.**
- **Outcomes** (the rows are evaluated in order; the first that matches applies). (iv) implies (ii), because BFA ≤ icl in
  every resample.

  | Row | Conditions | Outcome and next step |
  |---|---|---|
  | 1a | (i) and (iv), and the CI upper bound of den − CBF is < 0 | **G0b passes, per-episode wording.** den beats even the per-cell best action. Write the selector-stage plan (P4b-T1 port, E0′-S rules) on RESERVE. |
  | 1b | (i) and (iv), but not den < CBF | **G0b passes, "shift detection expected" wording.** den beats one pooled action but not per-shift routing, so a selector stage is expected to reduce to shift detection. Write the selector plan only if the user still wants it. |
  | 2 | (i) and (ii), not (iv) | **Always-on cheap action.** BFA (or CBF, if shift detection is cheap) captures the reachable headroom. No selector stage; report BFA's gain and its clean-cell harm. |
  | 3 | (i) only | **Headroom not reachable** from demo evidence. |
  | 4 | not (i) | **No cheap headroom.** TTT-type actions remain the only lever. |

  (iii), oracle ≤ .9 · BFA, is reported in every case and does not gate.

**Reported, not decided:**
- Everything listed under G0 §6.
- Plus the **clean floor**: oracle/icl and oracle/BFA on the clean cell, shown next to the pooled ratios.
- Plus the **floor-adjusted headroom**: pooled oracle/icl minus clean oracle/icl.
- Plus **den vs CBF** (paired CI).
- Plus the per-kind pools (dark, haze, noise), each with den − icl and den − BFA.

## 5. Checks, run and budget

- **Checks:** G0's checks, plus a quantisation unit test. A quantised image has at most 256 distinct values per channel,
  and quantised clean differs from float clean by at most 1/510.
- **Anchor:** the quantised clean CAL IoU must be within 1.0 IoU point of G0's unquantised 87.86, since the same CAL
  episodes are used. Otherwise the run stops with `FAILED at anchor`.
- **Smoke:** `g0b.py` asserts quantisation on every tensor sent to the model (load_batch and apply_shift outputs, including
  the unshifted demo slots in QUERY). Outputs, chunks and the freeze file use g0b names, so no G0 cache can be re-used.
- **Sizes (as in G0's lean settings):**
  - BOTH: 200 episodes; den LOO on clean and the seen cells, none on blur.
  - QUERY: 100 episodes, no LOO.
- **Estimate** (scaled from G0's measured run on the shared GPU): calibration about 15 min (26 grid values × 100 episodes,
  icl only). The G0B run takes up to about 4.5 GPU-h at the maximum cell count (10 LOO cells, 3 blur cells, 12 QUERY
  cells), less if severities collapse.
- **Launch:** detached (`setsid nohup`), under `flock explore/.gpu.lock.0` plus the discovery `GpuLock(exclusive=False)`.
  The log ends with `G0B_DONE` or `FAILED`.
- **Outputs:**
  - explore/d1/runs/g0b_{checks,cal,severity}.json
  - explore/d1/runs/g0b_perep.pt
  - explore/d1/runs/g0b.json
  - explore/d1/runs/g0b_summary.md
- No checkpoints are written.

## 6. Risks

- **Harsh quantised dark or haze may destroy the object outright.** Then no restoration helps, and (i) fails at
  severity 3. That would be a finding, not a bug, and severities 1–2 still enter the pool.
- **The restorations are crude and fixed.** A fail means "these cheap actions".
- **Condition (iv) is strict.** den spends 15× icl on its evidence. If it cannot beat BFA, a 1.2× selector built from
  cheaper features is not expected to either.

## Seen before this plan (disclosure)

- All G0 outcomes on the CAL and G0 blocks (G0_RESULTS.md).
- No outcome on G0B classes (perm 310–509).
- **A pre-freeze grid pilot** (2026-11-27; `g0b_pilot.py`, `g0b_pilot2.py`; runs/g0b_pilot*.json):
  - CAL block only, icl only, quantised, BOTH.
  - Mean IoU drops vs quantised clean (.878):

    | kind | value: drop |
    |---|---|
    | dark | .12: .024 · .035: .079 · .012: .221 · .008: .291 · .005: .391 · .003: .565 |
    | haze | .8: .009 · .93: .049 · .98: .170 · .99: .359 · .995: .531 |
    | noise | .16: .051 · .40: .338 · .80: .712 |
    | blur | 6: .080 · 12: .218 · 24: .358 |

  - The first grids did not reach the .30 target for dark or haze, so both were extended.
  - This is calibration-type data on CAL, which the plan already uses for calibration.
- No outcome on G0B classes, and no action other than icl run on any quantised input.
