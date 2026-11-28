# D1-A selector stage: does a ≤1.2× selector keep den's gain for SegGPT under shift? (exploratory pre-registration, DRAFT)

**Status: draft, not frozen.** It is frozen by hashing this plan, `sel.py` and `sel_queue.sh` into
`explore/d1/runs/sel_freeze.txt` after the smoke run and before the first EVAL outcome.

**Parents:**
- G0B_RESULTS.md: G0b passed §4 row 1b, "shift detection expected". On 2026-11-27 the user asked for the selector plan.
- The decision rules are ported from PLAN_E0PS.md §3–§6, and its interpretation lock is kept. The deviations are listed
  in §6b. Model, data, shifts,
  quantisation, actions and the den router are exactly as in PLAN_D1A_G0B.md, unless stated otherwise.

## 1. Question and expected outcome

At deployment, can a selector that costs ≤ 1.2× icl GPU time pick the per-episode restoration action well enough to keep
most of den's gain? den is the 16×, demo-LOO argmin router. And does anything beyond shift-kind detection help?

**Expected, stated before any run:**
- G0b found that den ≈ CBF (pooled), and that the shift kind alone picks the remedy.
- So an image-statistics selector (S-F1) is expected to pass S1 and S2, and S3d (per-episode value) is expected to
  fail. The licensed wording would then be "deployable selector = shift detection", as in E0′-S.
- **Unlike E0′-S, a pure shift detector (S-F1 or H-kind) can earn "deployable selector" here.** E0′-S put P4b-F1 in the
  sanity rule (§6b, deviation 1). That is the user's decision before freezing.
- The informative parts are:
  - whether **cheap demo-label evidence** (F2d, §3) adds anything beyond image statistics;
  - **no harm** on mild and clean cells;
  - the **held-out kind** (leave-one-kind-out) and **blur** (no remedy in the menu).

## 2. Cost model (differs from E0′-S)

- Every cheap action is one SegGPT canvas forward (1.00× icl by count; measured 1.00–1.01× in G0). Restorations cost
  microseconds on the GPU.
- **A selector's cost = its feature cost + 1.** There is no λ trade-off between actions. The budget
  "≤ 1.2×" means **feature cost ≤ 0.2× icl**, measured as GPU-ms (+ CPU-ms) per episode against icl, timed in the same
  process.
- An icl-first selector (run icl, then decide) would cost 1 + P(switch) ≈ 1.8×, so it is out of budget and not tested.
- den costs 16.3× (measured in G0b). tta_flip costs 2×.

## 3. Selectors

Every selector sees only the 3 demo pairs (images and masks) and the query image. None sees the query mask, the shift
kind or the severity, except the labelled references.

| id | selector | evidence | role | expected cost × icl |
|---|---|---|---|---|
| **S-T1** | learned, image stats + cheap demo-label evidence | F1 + F2d | **primary** | ≈ 1.0x |
| **S-F1** | learned, image stats only (deployable shift detector) | F1 | primary comparator | ≈ 1.0x |
| H-kind | hand rule: dark → m_gamma, haze → m_dehaze, noise → r_smooth, else icl | 3 thresholds on F1 (query mean luminance, dark-channel mean, Laplacian-MAD noise) | S3a comparator | ≈ 1.0 |
| S-T1sep / S-T1match | S-T1 with only the separability, or only the query–demo match, half of F2d | F1 + half of F2d | reported ablation (S3d attribution) | ≈ 1.0 |
| S-T1sh | one shared ridge over (episode, action) rows | F1, that action's F2d, F1 × F2d products | reported; the leave-one-kind-out variant that can transfer | ≈ 1.0 |
| S-T3 | learned, F1 + F2d + den's LOO errors | 16× | reported (learned vs argmin on LOO); α fixed at 1 (no LOO on SEL_TUNE) | ≈ 16.3 |
| den | argmin demo-LOO error over the 7 cheap actions (G0b) | LOO | denominator router | 16.3 |
| Fixed | always one of the 7 cheap actions; tta_flip; den | – | Mix hull points | 1 / 2 / 16.3 |
| *CBF* | *reference:* per-cell best cheap action on EVAL outcomes | cell labels | S3d | 1 |
| *Oracle* | *upper bound:* per-episode best cheap action | target | capture_O | – |

**Features** (per episode; identical on TRAIN, SEL_TUNE and EVAL; computed on the GPU in torch on the quantised inputs).
Mean, std, the dark and bright fractions and the level count use 448 px. Noise, high-frequency energy, dark channel
(7×7) and saturation use a 2×2 average-pooled 224 px copy. This was set for cost after the first smoke bench, which gave
0.35× icl, before any outcome. Each restoration is applied once to all 4 images and shared by the r_ and m_ actions; a
unit check confirms this equals the per-action definition.
- **F1, image statistics.** Computed for the mean over the 3 demo images and for the query, plus query − demo
  differences, about 30 dims:
  - mean luminance, luminance std;
  - fraction of pixels < .05 and > .95;
  - noise σ (MAD of the Laplacian);
  - high-frequency energy fraction;
  - dark-channel mean (min filter), mean saturation;
  - distinct 8-bit luminance levels / 256.
- **F2d, cheap demo-label evidence** (new; uses the demo masks but no SegGPT pass). For each cheap action a, apply a's
  restoration as the action would (to the query for r_*, to the query and demos for m_*). 14 dims:
  1. **Demo separability:** the Fisher ratio of fg vs bg colour in each restored demo (|μ_fg − μ_bg|² / (σ²_fg + σ²_bg),
     summed over RGB), averaged over the 3 demos.
  2. **Query–demo match:** the L2 distance between the restored query's F1 vector and the restored demos' mean F1
     vector (on standardised F1).

  The idea: an action that makes the demos' foreground more separable, and the query more like the demos, should help.
  That is labelled test-time evidence at about 0 cost. It is the cheap analogue of E0′-S's F2 closed-form fit diagnostics.

**Model** (torch only, as in E0′-S):
- For each action a ≠ icl, a ridge regression on standardised features, with pairwise products within F2d.
  - Target: y_a = err_a − err_icl per episode (IoU errors are bounded, so no log transform).
  - Decision: argmin_a ŷ_a, with ŷ_icl = 0. Switch away from icl only if min ŷ_a < −m. Ties go to icl.
  - The tuned quantities are the ridge α ∈ {0.1, 1, 10, 100} and the switch margin m ∈ {0, .005, .01, .02}. They are
    picked jointly by SEL_TUNE regret, then frozen. The margin guards clean and mild cells against spurious switches
    (S1 condition 4).
- **Reported only:**
  - a multinomial logistic classifier on the oracle argmin (L2 1e-3; ties go to icl);
  - the selector's predicted best-gain score as a selective-escalation signal (AUROC for "the best cheap action beats icl
    by ≥ .02 IoU").
- **H-kind thresholds** are tuned on SEL_TUNE by regret, in order: dark, then haze, then noise. **Disclosure:** H-kind's
  kind-to-action mapping was read off G0b outcomes, which are on the TRAIN block here. So H-kind is a hand rule informed
  by TRAIN, not a prior-free one.

## 4. Data (fresh classes only; no G0B-block episode is in EVAL)

| block | perm positions | n (1 episode per class) | outcomes needed | used for |
|---|---|---|---|---|
| TRAIN | 310–509 (the G0B block; outcomes already in runs/g0b_perep.pt) | 200 × 10 cells (clean + 9 seen) | already stored, incl. LOO | fitting S-T1, S-F1, S-T3 and the classifier |
| SEL_TUNE | 510–589 | 80 × 10 cells | 7 cheap actions, no LOO | α and the H-kind thresholds only |
| **EVAL** | 590–889 | 300 × 13 cells (clean + 9 seen + 3 blur) | 7 cheap actions + tta_flip; den LOO on clean + 9 seen | every decision |
| RESERVE2 | 890–999 | 110 | none | untouched; for a replication |

- Shifts and severities are exactly runs/g0b_severity.json (frozen in G0b):
  - dark .05 / .018 / .005
  - haze .95 / .98 / .99
  - noise .16 / .28 / .40
  - blur 6 / 12 / 24
- The condition is BOTH only (demos and query shifted). G0b already reported QUERY (CBF share .91), so it is not rerun.
- Episode seeds: 7102 + offset (SEL_TUNE offset 4, EVAL offset 5). Noise seed 7103, as in G0b.
- **Leave-one-kind-out:** for each seen kind, refit the selectors on TRAIN's other 2 kinds (+ clean) and re-tune α and m
  on the same 2 kinds of SEL_TUNE. Evaluate on that kind's EVAL cells. Covered: the S4 selector, S-T1, S-F1 and
  S-T1sh.
  - **Expected to fail for the per-action models:** with one ridge per action, the held-out kind's remedy (for example
    m_dehaze when haze is held out) has no positive training example.
  - S-T1sh, whose weights are shared across actions and keyed to each action's own F2d, is the variant that could
    transfer. Its result is reported.
- **Blur** (never in TRAIN) is the unseen-kind check for no harm.

## 5. Metrics (ported from PLAN_E0PS.md §5; single model, so no checkpoint axis)

- **Unit:** an EVAL cell. Decisions use the 9 seen shifted cells; clean and blur are reported, with the no-harm rules
  below. Error = 1 − IoU.
- **Gain:** gain(π) = err(icl) − err(π).
  - capture_R(π) = gain(π) / gain(den). Pooled capture_R = Σ gain / Σ gain(den) over all 9 seen cells.
  - capture_O(π) = gain(π) / gain(Oracle).
- **Regret:** (err(π) − err(Oracle)) / err(icl).
- **Bootstrap:** 2000 resamples; episodes are the clusters, each carrying all of its cells (as in G0). Every
  outcome-dependent quantity is re-chosen inside each resample: CBF, BFA and the Mix hull.
- **Mix hull:** the lower convex hull of the Fixed points (7 cheap actions at cost 1, tta_flip at 2, den at 16.3) in
  (cost, err). At cost ≈ 1.0–1.2, this is essentially BFA mixed with a small share of den.
- **Cost:** measured on 64 EVAL episodes, batch 1, after warm-up: GPU-ms of the features plus GPU-ms of the chosen
  action, over icl GPU-ms, all in the same process. CPU-ms of the features is reported.

## 6. Decision rules (fixed before any EVAL outcome)

**S1, the cheap selector keeps den's gain.** Evaluated for S-T1, S-F1 and H-kind separately, by the same conditions.
- **Eligible cell:** a seen shifted EVAL cell where gain(den) ≥ .05 · err(icl) and the CI upper bound of den − icl is < 0.
- **Conditions:**
  1. capture_R ≥ .60 in ≥ 2/3 of eligible cells. If fewer than 6 cells are eligible, this condition is not evaluated,
     and that is stated.
  2. Pooled capture_R ≥ .60.
  3. Pooled capture_O ≥ .35.
  4. **No harm**, in every non-eligible seen cell, in clean, and in each blur cell: err(π)/err(icl) ≤ 1.02 by point
     estimate, and ≤ 1.10 at the paired-bootstrap upper bound. A blur failure alone gives the verdict "holds on trained
     shift kinds only".
  5. Measured cost ≤ 1.2× icl.
- **Sanity rule:** each of the 7 always-actions and tta_flip runs through conditions 1–5. If any passes, S1 is declared
  **uninformative**.

**S2, better than mixing fixed policies.** err(π) is below the Mix hull at π's own measured cost, with the CI upper bound
of the difference < 0, on the pooled seen cells. Evaluated for S-T1, S-F1 and H-kind.

**S3, what the value comes from:**
- **S3a, learning adds value:** the regret of the best learned selector (S-T1 or S-F1) is ≥ 10% lower than H-kind's, and
  the CI of the difference excludes 0. Otherwise the deployable recommendation is H-kind.
- **S3d, per-episode, not shift detection:** both must hold on the pooled seen cells:
  - (a) S-T1's regret is ≥ 10% lower than S-F1's, and the CI of the difference excludes 0. This tests whether cheap demo
    evidence adds to image statistics.
  - (b) err(S-T1) < err(CBF), with the CI upper bound < 0. S-T1 must also recover ≥ 50% of den's gain over CBF; if den
    does not beat CBF, (b) reduces to its first part, and that is stated.
  - If S3d fails: "selection = shift / cell detection", and no per-episode claim.
  - **Attribution (reported):** if (a) passes, S-T1sep and S-T1match show which half of F2d carries the gain. Only
    separability uses the demo masks; query–demo match measures how much a restoration changes the image, which is
    shift-detection-like. "Demo-label evidence adds value" is worded only if S-T1sep alone also passes (a) against
    S-F1.
- **S3c (reported):** S-T3 vs den, i.e. learned vs argmin on the same LOO information.

**S4, recommended deployable selector.** All three candidates cost ≈ 1.0×, so cost cannot break ties. Instead, choose in
order of simplicity among those that pass S1 and S2:
1. Start with H-kind.
2. Replace it with S-F1 if S3a holds for S-F1 (regret ≥ 10% lower than H-kind's, CI excluding 0).
3. Replace that with S-T1 if S3d(a) holds.

If H-kind fails S1 or S2, start at S-F1; if S-F1 fails too, S-T1 is the only candidate. The interpretation lock and
leave-one-kind-out apply to the S4 selector.

**Leave-one-kind-out (governs wording):** if pooled capture_R on a held-out kind's EVAL cells drops by > .30 relative to
the all-kinds fit, for the recommended selector, the "cause-agnostic" wording is void. The selector is then described as
fitted to the trained shift families.

**Interpretation lock (as in E0′-S; chained):**
- "Deployable selector": S1 and S2 hold, and S1 is not uninformative.
- "Per-episode selection": additionally S3d.
- "Learned selection adds value": additionally S3a.
- The lock is applied to the S4 selector.
- "Cause-agnostic": additionally leave-one-kind-out.
- Nothing is confirmatory. A pass licenses a replication on RESERVE2, nothing more.

**Reported, not decided:**
- per-cell capture, regret and pick fractions;
- the classifier;
- the selective-escalation AUROC;
- CPU cost;
- the fraction of the CBF → oracle gap closed by S-T1 and by den;
- the F2d feature importances (ridge coefficients).

## 6b. Deviations from PLAN_E0PS.md

1. **Sanity rule.** E0′-S put P4b-F1 (image statistics) in the sanity rule, so a passing shift detector made S1
   uninformative. Here the sanity rule covers only the fixed policies (7 cheap actions and tta_flip). A shift
   detector (S-F1, H-kind) can therefore earn "deployable selector".
   - Reason: in G0b each shift kind has its own remedy, and a fixed action captures only .18 of the oracle gain. So
     routing by detected shift is itself the deployable result here, not a trivial baseline.
   - The "per-episode" wording still requires S3d, exactly as in E0′-S.
2. **One model, no checkpoint axis.** Every "on each checkpoint" condition is evaluated once. The bootstrap clusters are
   episodes.
3. **No HELD-structure condition.** Every EVAL class is unseen in TRAIN. Blur plays the role of the unseen shift kind,
   through the no-harm condition (S1.4).
4. **Cost.** There is no λ. All actions cost 1×, so the budget constrains only feature cost (§2). The tuned quantities
   are α and the switch margin m.
5. **Selectors.** P4b-T0, C-cascade and P4b-T2 have no analogue here. Search-first routes do not exist, and the
   equivariance probes were dropped in E0′-S S3b. H-kind replaces the Probe-T1 family.

## 7. Checks (before any EVAL outcome; logged in sel.json["checks"])

- **Re-use check:** sel.py recomputes the G0b errors of 16 TRAIN episodes × 2 cells, which must match runs/g0b_perep.pt
  within bf16 tolerance (IoU agreement ≥ .99). The G0b checks (quantisation, equivalence, LOO indexing) are re-run.
- **Feature determinism and causality:** features use no query mask. A unit test permutes the query masks and asserts
  identical features.
- **Leakage:** TRAIN, SEL_TUNE and EVAL are disjoint class blocks, and the classes are asserted disjoint.
- **Cost bench:** feature GPU-ms on 64 episodes. If the features exceed 0.2× icl in the smoke bench, stop and tell the
  user before launch.

## 8. Run and budget

- **GPU** (scaled from G0b's measured chunk times on the shared GPU):
  - EVAL with den LOO on 10 cells × 300 episodes ≈ 4 h;
  - blur, 3 × 300 without LOO, ≈ 0.5 h;
  - SEL_TUNE, 10 × 80 without LOO, ≈ 0.4 h;
  - checks and benchmarks ≈ 0.2 h.
  - Total ≈ **5 GPU-h**, fitting and analysis on CPU.
- **Launch:** detached (setsid nohup), under `flock explore/.gpu.lock.0` plus the discovery GpuLock(exclusive=False). The
  discovery worker now shares the GPU but serialises on the same lock, so its queue waits. The log ends with `SEL_DONE` or
  `FAILED`.
- **Outputs:**
  - runs/sel_{checks,tune,eval}.json
  - runs/sel_perep.pt
  - runs/sel.json
  - runs/sel_summary.md
- No checkpoints are written; the fitted ridge weights are saved (a few KB).

## 9. Risks

- **S-F1 may be near-perfect.** Dark, haze and noise have strong statistical signatures, so S3d is very likely to fail.
  That is the expected result, not a defect.
- **F2d may be weak.** The Fisher separability of fg vs bg colour is a crude proxy for what SegGPT needs. If it adds
  nothing, that is a clean negative for "cheap demo evidence".
- **TRAIN is small** (200 episodes × 10 cells). The ridge models have about 30–45 features per action; α tuning guards
  against overfitting.
- **Blur has no remedy in the menu,** so the best possible outcome there is "no harm".

## Seen before this plan (disclosure)

- All G0 and G0b outcomes (CAL; G0 block 110–309; G0B block 310–509, which becomes TRAIN here).
- No outcome on perm 510–999.
- The E0′-S results and rules.
