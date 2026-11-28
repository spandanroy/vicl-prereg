# D1-A G0: is there cheap headroom for SegGPT under appearance shift? (exploratory pre-registration)

Parent: explore/d1/PLAN_D1_DRAFT.md (track D1-A; the user chose SegGPT G0 on 2026-11-27).
This plan is frozen by hashing it into `explore/d1/runs/g0_freeze.txt` before the first outcome run. The smoke run uses
a disjoint class block and does not count as an outcome. Nothing here is confirmatory.

## 1. Question

On SegGPT's native task (one-shot / few-shot foreground segmentation), with appearance shifts, does a set of **cheap**
actions (≤ 1.5× icl GPU time) contain enough per-episode headroom over plain icl to justify a selector stage? Is that
headroom reachable by a deployable rule that uses only the demos (a LOO router), not only by an oracle?

## 2. Model, data, episodes

- **Model:** SegGPT ViT-L, `BAAI/seggpt-vit-large` (cached), bf16 autocast, as in explore/d1a/d1a_diag.py SegGPTRunner.
  - k prompts use SegGPT's feature ensemble.
  - To batch several episodes, the ensemble mean is taken within groups of k (a patched layer forward). A unit test
    checks that the result equals the unpatched model run one episode at a time (max abs diff < 1e-3 in fp32).
- **Data:** FSS-1000 via the HF parquet `nobg/FSS-1000`: 1000 classes × 10 images, image + binary mask, 224 px.
  Images are resized to 448 (bilinear) and masks to 448 (nearest). Shifts are applied at 448.
  - Prompt masks are rendered as white foreground on black.
  - The prediction is the bottom canvas, thresholded at mean over channels > 0.5.
  - Error = 1 − IoU; IoU = 1 if the union is empty.
- **Class blocks** (random permutation of the class ids with seed 7101, fixed before any outcome):
  - SMOKE: 10 classes;
  - CAL: 100 classes (severity calibration);
  - G0: 200 classes;
  - RESERVE: 690 classes, untouched, kept for the selector stage.
- **Episodes:** one per class in CAL and G0. Draw 4 distinct images of the class (seed 7102 + block offset): 3 demos
  and 1 query.
- **Conditions:**
  - **BOTH (primary):** the demos and the query carry the same shift (in-domain prompts, as in VICT's one-shot setting).
    Only here does demo LOO evidence reflect the shift.
  - QUERY (reported): only the query is shifted; the demos stay clean. It runs on the first 100 G0 episodes.

## 3. Shifts and calibration

Kinds (pixel values in [0, 1]):
- dark(s): x′ = s · x^(2 − s)
- haze(a): x′ = (1 − a) x + 0.8 a
- noise(σ): x′ = clip(x + N(0, σ²))
- blur(σ), the held-out kind: Gaussian blur, kernel radius ⌈3σ⌉

Noise uses a per-episode seed, so every action sees identical noise.

Candidate grids:
- dark s ∈ {.8, .65, .5, .4, .3, .2, .12}
- haze a ∈ {.1, .2, .3, .4, .5, .6, .7, .8}
- noise σ ∈ {.02, .04, .06, .08, .12, .16, .24}
- blur σ ∈ {1, 1.5, 2, 3, 4, 6}

**Calibration** (CAL block, BOTH, icl only):
- For each kind and each grid value, compute the mean IoU drop vs clean.
- Severity j ∈ {1, 2, 3} = the smallest grid value with a drop ≥ .05 / .15 / .30.
- If no value reaches a target, use the largest grid value, and log that the target was not reached.
- If two severities resolve to the same value, keep the duplicate and log it.

The chosen values are written to `runs/g0_severity.json` before the G0 block runs. Cells: clean + 3 seen kinds × 3
severities (the 9 seen shifted cells) + blur × 3 = 13 cells.

## 4. Actions (all cheap)

| id | definition | expected cost (canvas forwards × icl) |
|---|---|---|
| `icl` | k = 3 demos, raw | 1 |
| `r_gamma` | query brightened: per image, luminance mean m, g = clip(ln .5 / ln max(m, 1e-3), .3, 1), x^g | ≈ 1 |
| `r_dehaze` | query dark-channel-prior dehaze: 15×15 min filter, A = mean of the top 0.1% dark-channel pixels, t = max(1 − .95·minfilter(min_c x/A), .1) smoothed by a 15×15 box, J = clip((x − A)/t + A) | ≈ 1 |
| `r_smooth` | query Gaussian blur σ = 1 (denoise) | ≈ 1 |
| `m_gamma`, `m_dehaze`, `m_smooth` | the same restoration applied to the query and the 3 demo images (masks unchanged) | ≈ 1 |
| `tta_flip` | mean of icl and the h-flipped episode's prediction (flipped back), before thresholding | 2 |

- Restorations run on the GPU in torch, deterministic.
- **"Cheap" is defined by count:** canvas forwards ≤ 1.5× icl's. On this rule the cheap set is the 7 actions `icl`,
  `r_*` and `m_*`. `tta_flip` (2×) is reported separately.
- GPU-ms per episode per action is also measured (32 G0 episodes, batch 1, after warm-up) and reported only. Timings
  are noisy on the shared GPU.

## 5. Policies

- **Oracle-cheap:** per episode, the cheap action with the lowest error. Ties go to icl.
- **CBF:** per cell, the single cheap action with the lowest mean error on that cell's G0 episodes. It uses outcomes,
  so it is a reference, not deployable.
- **den (deployable LOO router):**
  - For each cheap action a and each demo i: predict demo i's mask from the other 2 demos, with a's preprocessing
    applied to demo i as the query, and for `m_*` to the 2 prompt images too. Compute the error.
  - den picks the action with the lowest mean LOO error over the 3 demos. Ties go to icl.
  - Cost = icl + the LOO forwards (reported; expected ≈ 2×(number of cheap actions)× icl). den is a headroom proof, not
    the deployable selector.

## 6. G0 decision rule (BOTH condition, pooled over the seen shifted cells)

- **Pool:** the **unique** (kind, value) cells among the 9 seen shifted cells. Duplicates from calibration count once.
- **BFA (best fixed action):** the single cheap action with the lowest pooled mean error. It is chosen on G0 outcomes,
  so it is a reference, the analogue of a Fixed-* policy in E0′-S.
- **Bootstrap:** paired, with **episodes as clusters**. Resample the 200 episodes with replacement, and each sampled
  episode carries all of its pooled cells. 2000 resamples, 95% percentile CI. BFA and CBF are re-chosen inside each
  resample.
- **Conditions:**
  - **(i) Oracle headroom:** mean error(oracle-cheap) ≤ (1 − .10) · mean error(icl).
  - **(ii) Reachable:** CI upper bound of [error(den) − error(icl)] < 0.
  - **(iii) Selection headroom beyond a fixed action:** mean error(oracle-cheap) ≤ (1 − .10) · mean error(BFA).
- **Outcomes:**
  - **G0 passes** iff (i), (ii) and (iii). Then write the selector-stage plan (port of P4b-T1 with the E0′-S rules,
    including S2 against the Mix hull of fixed actions) on the RESERVE block.
  - **(i) and (ii) but not (iii):** "an always-on cheap action (BFA) captures the headroom". The deployment answer is
    BFA, and there is no selector stage. Report BFA's gain and its clean-cell harm.
  - **(i) only:** "headroom exists but is not reachable from demo evidence".
  - **Not (i):** "no cheap headroom for SegGPT under these shifts". TTT-type actions remain the only lever.
- **Kinds that never reach the .05 drop:** if a seen kind does not reach the .05 drop at any grid value, its cells
  still enter the pool. The write-up then says that SegGPT with in-domain prompts is robust to that kind in this range,
  which is itself a finding.

**Reported, not decided:**
- BFA's and CBF's shares of the oracle gain. If CBF's share is ≥ .8, the per-episode question is expected to reduce to
  shift detection;
- den vs BFA (paired CI);
- den's share of the oracle gain, and den's cost;
- per-cell results for every action;
- the clean cell (harm: den vs icl);
- the blur cells;
- the full QUERY condition with the same statistics;
- tta_flip;
- action-pick fractions;
- severity values and calibration drops.

## 7. Run and budget

- **Measured cost** (smoke benchmark, shared GPU): ≈ 11.1 s per BOTH episode-cell with LOO, ≈ 4 s without.
- **Lean sizes** (user's choice, 2026-11-27, before the freeze):
  - BOTH: 200 episodes × 13 cells; den LOO only on clean plus the 9 seen cells, not on blur.
  - QUERY: 100 episodes × 12 cells, no LOO.
  - Estimate ≈ 6.2 + 0.7 + 1.3 h, plus CAL ≈ 0.5 h, so ≈ 9 GPU-h. Less if the other user's job ends.
- **Launch:** detached (setsid nohup), under `flock explore/.gpu.lock.0` plus the discovery GpuLock(exclusive=False),
  as in e0ps_queue.sh. The log ends with `G0_DONE` or `FAILED`.
- **Outputs:**
  - explore/d1/runs/g0_cal.json
  - explore/d1/runs/g0_severity.json
  - explore/d1/runs/g0_perep.pt (per-episode errors for every action, LOO errors, timings)
  - explore/d1/runs/g0.json
  - explore/d1/runs/g0_summary.md
- **Disk:** the dataset is ≈ 650 MB in the HF cache. No checkpoints are written.

## 7b. Pipeline checks (must pass before any G0 outcome is computed; logged in g0.json["checks"])

- **Data integrity:** 1000 classes × 10 rows; masks binary after loading (or after > 127 thresholding, logged);
  image and mask sizes match.
- **Batched-ensemble equivalence:** on the SMOKE block, the batched patched model vs one episode at a time, in both
  fp32 (max abs diff < 1e-3) and bf16 (prediction-mask IoU agreement ≥ .99).
- **Anchor:** clean icl mean IoU on CAL, reported next to the SegGPT paper's FSS-1000 figure. If CAL is more than 15 IoU
  points below the paper's figure, stop and debug before running G0. Clean CAL outcomes are disclosed as calibration
  data.
- **LOO indexing:** a unit test with synthetic episodes where demo i's mask is recoverable only from the correct other
  two.
- **Resume and safety:** per-cell result chunks are saved atomically. If a timed smoke batch extrapolates to > 6 GPU-h,
  the user is told before launch.

## 7c. Deviations from PLAN_D1_DRAFT.md

- The primary condition is **BOTH** (shifted demos and query), not query-only. Demo LOO evidence only reflects the
  shift when the demos carry it, and in-domain prompts are VICT's one-shot setting. QUERY is still computed and
  reported.
- `icl_k1best` and `vict_lite` are dropped from G0. G0 is about cheap actions; a TTT rung belongs to a later stage.
- `restore_match` became the three `m_*` actions.
- **Lean amendment** (before the freeze): G0 has 200 episodes, not 300; QUERY uses 100; blur cells get no den LOO, so
  den is not reported on blur. No decision rule changed.

## 8. Risks

- **FSS-1000 may overlap SegGPT's training data.** That is to be checked and stated. It does not change G0's
  comparison, because every action uses the same model on the same images.
- **The restorations are crude.** A G0 fail means "these cheap actions", not "no cheap action exists". The grids and the
  restorations are fixed here so that they cannot be tuned on G0 outcomes.
- **den's argmin over 7 noisy LOO estimates on 3 demos may be noisy.** Condition (ii) uses den's real outcome, so
  noise counts against it.

## Seen before this plan (disclosure)

- D1a SegGPT results on driving / coco RGB→RGB operator prompts.
- P0.9 controls (n = 3).
- No SegGPT outcome on FSS-1000 or on any shifted segmentation input.
