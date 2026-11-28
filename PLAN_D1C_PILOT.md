# D1-C Stage 0 pilot: do new shift kinds exist where demo labels pick the remedy? (exploratory, frozen before outcomes)

**Status:** approved by the user on 2026-11-28 (PLAN_D1C_DRAFT.md §5), with one disclosed amendment made before the freeze
(§6, stat0). Frozen by hashing into `runs/d1c_pilot/freeze.txt`, after the smoke run and before the launch: this plan,
`d1c_pilot.py`, `d1c_pilot_queue.sh`, every module it imports (`g0b.py`, `sel.py`, `d1c_loko_check.py`,
`d1c_labelfree.py`, `d1c_statsel.py`) and every data file the selector fit reads (`runs/d1c_labelfree_feats.pt`,
`runs/d1c_stat_feats.pt`, `runs/sel_feats.pt`, `runs/sel_tune.pt`, `runs/g0b_perep.pt`). The pilot is a
disclosed exploratory stage: its outcomes shape the Stage 1 plan, and its classes are never used for a Stage 1 decision.

Frozen D1 files are only imported, never edited (g0b.py, sel.py and every PLAN_D1A_* file). Outputs go to
`runs/d1c_pilot/` only.

## 1. Data

- CAL block (perm 10–110, episodes as g0b.make_episodes("CAL")), so far used only for G0 / G0b severity calibration.
- **Calibration** (icl only): CAL episodes 60–99 (40 classes).
- **Outcomes**: CAL episodes 0–59 (60 classes). They are disjoint from the calibration episodes.
- BOTH condition (demos and query shifted). Every image is 8-bit quantised after the shift, as in G0b.

## 2. New shift kinds (never run in any D1 stage)

x is in [0, 1]. Random draws use a per-(episode, slot) seeded generator on the GPU, as g0b.noise_for does (seed 7203).

| kind | operator | grid (mild → harsh) |
|---|---|---|
| expo (under-exposure) | s · x | s ∈ .5, .35, .25, .18, .12, .08, .05, .03 |
| lowc (low contrast) | .5 + c (x − .5) | c ∈ .5, .35, .25, .18, .12, .08, .05 |
| cast (colour cast) | per-channel gains (1, 1 − c/2, 1 − c) | c ∈ .2, .35, .5, .65, .8, .9 |
| salt (salt-and-pepper) | a fraction p of pixels set to 0 or 1 (equal odds, all channels) | p ∈ .02, .05, .1, .15, .2, .3, .4 |
| jpeg | JPEG round trip at quality q (torchvision, CPU) | q ∈ 30, 20, 15, 10, 7, 5, 3, 2 |
| grad (uneven illumination) | x · (1 − v · t), t ∈ [0, 1] a linear ramp along a random direction per image, independent of the mask | v ∈ .5, .7, .8, .9, .95, .98 |

**Severity calibration:** for each kind, the mildest grid value whose icl IoU drop (vs clean, on the 40 calibration
classes) reaches .15 is severity "mild", and the mildest reaching .30 is "harsh". If .30 is not reached, the largest grid
value is used and the shortfall is logged.

## 3. Action menu (13 cheap actions + tta_flip)

The 7 G0b actions, plus three new restorations, each as r_ (query only) and m_ (query and demos), applied through
g0b.action_inputs / g0b.restore (registered in g0b.RESTORE at run time, not by editing g0b.py):
- **wb**: grey-world white balance; each channel is scaled so that its mean equals the mean of the three channel means.
- **median**: 3 × 3 median filter per channel (reflect padding).
- **loceq**: local luminance equalisation. With L the luminance, μ and σ its 31 × 31 box mean and std,
  L' = clamp(.5 + .25 (L − μ) / (σ + .02), 0, 1). Colour is scaled by L' / max(L, .02), then clamped to [0, 1].

## 4. Runs

| cells | outcomes |
|---|---|
| clean | 13 actions + tta_flip, den LOO for all 13 |
| each new kind at harsh | 13 actions + tta_flip, den LOO for all 13 |
| each new kind at mild | 13 actions + tta_flip, no LOO |

Features for every outcome cell, for all 13 actions (per sel.py definitions, generalised to the new restorations):
- sep (demo-mask Fisher ratio, full resolution);
- lf (label-free 2-means Fisher at full resolution, as d1c_labelfree.kmeans2_fisher_full);
- match (query–demo statistics distance);
- F1 (27 image statistics).

Budget: about 2.5–3 GPU-h. Launch detached under `flock explore/.gpu.lock.0` plus the discovery GpuLock(exclusive=False).
The log ends with `D1C_PILOT_DONE` or `FAILED`.

## 5. Selectors (fitted on D1-A data only, before any pilot outcome)

Shared-weight, action-agnostic selectors as in d1c_loko_check.SharedVar, fitted on G0B (clean + 9 D1-A cells) and
tuned (α, margin) on TUNE, exactly as the all-kinds fit in PLAN_D1C_DRAFT.md §2b. They are applied to all 13 actions
through each action's own features:
- **sep0** (primary): demo-mask separability only;
- **lf0**: label-free separability (full resolution) only;
- **match0**: query–demo match only;
- **stat0** (added before the freeze; d1c_statsel.py): label-free, action-agnostic, on the change of the 9 image
  statistics (noise, high-frequency energy, contrast, …) that each action's restoration causes, for the query fed and the
  demos fed; no F1;
- reported: S-F1 and H-kind as fitted in sel.py on G0B/TUNE (they can output only the 7 old actions).

**Tie rule:** for sep0 and lf0 the six query-only (r_) actions have identical demo-side evidence (the demos are not
restored), so they always tie; the lowest index wins (r_gamma). The fraction of picks in the r_ group is reported.
**Check:** on the stored 7-action D1-A features, the 13-action selector code returns exactly what each fitted model's
own `choose` returns (asserted in the fit step).

## 6. Gate (fixed in PLAN_D1C_DRAFT.md §5 before any outcome; evaluated at each kind's harsh cell)

Pre-named remedies: expo → m_gamma, lowc → m_loceq, cast → m_wb, salt → m_median, jpeg → m_smooth, grad → m_loceq.
Paired cluster bootstrap over the 60 classes (2000 resamples).
1. The pre-named remedy beats icl by ≥ .10 · err(icl), and the CI of err(icl) − err(remedy) excludes 0.
2. The best mask-free comparator (lf0, match0 or stat0) captures < .50 of the remedy's gain (point).
   **Amendment (before the freeze, disclosed):** stat0 was added after the user's approval. Its leave-one-kind-out on
   the stored D1-A data (runs/d1c_statsel.json) captures .97 of held-out noise's CBF gain (sep0: .77), .90 of haze and
   −.03 of dark, with clean ratios 1.04–1.08. So the stored evidence that labels help on noise does not survive a
   statistics-based label-free comparator. What remains for the labels in the stored data is no harm on clean (sep0
   1.010 vs stat0 1.055–1.082).
3. sep0 captures ≥ .60 of the remedy's gain (point).

A kind **qualifies** if all three hold.
- ≥ 2 qualifying kinds: write a frozen Stage 1 plan.
- 1: report; the user decides.
- 0: within this menu, demo labels add nothing a label-free score lacks, and the thesis narrows (PLAN_D1C_DRAFT.md §5).

**Prediction (recorded before outcomes, revised with the amendment):** expo, lowc and grad fail condition 2 (lf0
captures contrast remedies); salt and jpeg now probably fail it too (stat0 captures noise-like remedies); cast is the
only plausible qualifier. The most likely outcome is 0 or 1 qualifying kinds.

**Reported, not decided:** for every cell, the icl drop, oracle/icl, CBF action and gain, den's capture of CBF, each
selector's capture and pick fractions; sep0 on clean (harm ratio, with the 13-action menu); the mild cells.

## 7. Checks (smoke; before any outcome)

- Each new shift is deterministic (two calls agree), quantised, and independent of the masks (the operator never reads M).
- The new restorations keep the shape and range [0, 1].
- The sep feature for the 7 old actions on 8 G0B episodes reproduces runs/sel_feats.pt.
- The selector refit reproduces the §2b all-kinds fit (α, margin).

## Seen before this plan (disclosure)

- All D1-A outcomes (perm 10–889 under clean, dark, haze, noise, blur), the D1-C free tests, the gate dry-run and the
  stat0 leave-one-kind-out.
- **Smoke exposure:** the first smoke run used pilot outcome episodes 0–1 (2 of the 60 classes) under the new kinds, at
  smoke severities. Only its one-line summary was read ("0 qualifying", meaningless at n = 2); its files were moved
  aside unread (runs/d1c_pilot/smoke_v1_exposed/). The code was then changed so that the smoke uses calibration classes
  only.
- No other outcome under any §2 kind or with the new actions.
