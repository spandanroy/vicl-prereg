# D1-A G0b results (2026-11-27 19:36; SegGPT ViT-L, FSS-1000, 8-bit quantised harsher shifts; exploratory)

Plan: PLAN_D1A_G0B.md, sha256 5b7408a6…. The plan, g0b.py and g0b_queue.sh match runs/g0b_freeze.txt.
- All queue steps returned rc=0 and every check passed (data, LOO, equivalence, determinism, quantisation).
- Anchor: quantised clean CAL IoU is 87.83, against G0's 87.86.
- n = 200 G0B episodes (perm 310–509) for BOTH and 100 for QUERY; 2000 cluster-bootstrap resamples.
- Calibration reached every target with no duplicates, so there are 9 unique seen cells:

  | kind | severity values |
  |---|---|
  | dark | .05 / .018 / .005 |
  | haze | .95 / .98 / .99 |
  | noise | .16 / .28 / .40 |
  | blur (held out) | 6 / 12 / 24 |

- Sources: runs/g0b.json, runs/g0b_summary.md, logs/g0b_queue.log.

## Verdict by the frozen §4 rule: row 1b, **G0b PASSES with the "shift detection expected" wording**

| Condition | Result | BOTH, pooled over the 9 seen cells |
|---|---|---|
| (i) oracle ≤ .9 · icl | true | oracle/icl .530 [.490, .572] (icl .332 → oracle .176) |
| (iv) den − BFA CI upper bound < 0 | true | −.073 [−.086, −.059]; BFA = `m_gamma` (.305) |
| (ii) den − icl CI upper bound < 0 | true | −.100 [−.117, −.082] |
| (iii), reported | true | oracle/BFA .578 [.541, .618] |
| den − CBF CI upper bound < 0 | **false** | +.002 [−.005, .012] |

By the rule, a selector stage is licensed, but it is expected to reduce to shift detection. Per §4 row 1b, the selector
plan is written only if the user still wants it.

## What changed from G0

- **The harsher range opens real headroom; quantisation alone does not.**
  - In the pilot, quantised dark .12 and haze .8 dropped .024 and .009, essentially G0's unquantised .027 and .008. So
    the launch-time hypothesis that rounding drives the effect is not supported; the harsher range does.
  - Pooled icl error is .33 (G0's was .17). G0 and G0b use different class blocks, so this is not a paired comparison.
  - The oracle's pooled ratio (.53) is far below the clean floor (oracle/icl .885 on clean; floor-adjusted −.354), so
    this is not a min-over-7 artefact.
- **The gain sits mostly in the harshest cells.** Mean gain of the per-cell best action over icl:

  | severity | gain |
  |---|---|
  | 1 | .012 |
  | 2 | .078 |
  | 3 | .217 |

  - About 70% of the pooled gain comes from the three severity-3 cells. There icl error is already about .5 and the
    images keep only 2–5 grey levels (dark, haze).
  - At severity 1 every fixed remedy gains only about .01.
- **The headroom is now reachable from demo evidence beyond any fixed action.** den beats the best fixed action by .073.
  In G0 the difference was ≈ 0.
- **Pooled, den matches the per-cell oracle rule (CBF).** den − CBF is +.002 [−.005, .012], and their shares of the
  oracle gain are .64 and .66.
  - Per cell, den − CBF (point estimates):

    | kind | sev 1 | sev 2 | sev 3 |
    |---|---|---|---|
    | dark | +.009 | −.002 | +.015 |
    | haze | **−.037** | +.009 | +.024 |
    | noise | +.007 | +.004 | −.007 |

  - Only haze .95 shows den doing better than the cell's best action (.134 vs .171), which hints at some per-episode
    value. den is worse at the harshest dark and haze cells.
  - Within each kind, den ≈ that kind's best action: den − BFA_kind is dark +.007, haze −.001, noise −.001, every CI
    crossing 0.
  - So, pooled, den's gain is identifying the shift and its remedy, not a per-episode judgement beyond that.
  - It does this with no cell label, from 3 demos, at 16.3× icl measured cost.
- **Each kind has its own remedy, and a wrong remedy hurts:**

  | kind | right remedy | its error | wrong remedy | its error | icl error |
  |---|---|---|---|---|---|
  | dark .005 | `m_gamma` | .340 | `r_smooth` | .585 | .536 |
  | haze .99 | `m_dehaze` | .267 | `r_smooth` | .564 | .520 |
  | noise .40 | `m_smooth` / `r_smooth` | .283 / .289 | – | – | .486 |

  - In BOTH, restoring the demos too (`m_*`) beats restoring the query alone for dark and haze.
  - So one fixed action cannot serve all shifts. That is why BFA captures only .18 of the oracle gain.

## Reported only

- **Clean-cell harm:** den on clean is .142 vs icl .144 (den − icl −.003 [−.008, .001]), so no harm.
- **QUERY condition** (demos clean, query shifted; n = 100):
  - icl .448, oracle .235, CBF .254; the CBF share is **.91** [.86, .95].
  - The per-kind remedies apply to the query only: `r_gamma` for dark (.911 → .417 at .005), `r_dehaze` for haze (.847 →
    .316 at .99), smoothing for noise.
  - This is a cleaner shift-detection case still.
- **Blur (held out, BOTH):** icl .405, oracle .357, BFA .401, CBF .400. No action in the menu addresses blur; there is
  no deblur action. den is not run on blur (lean design).
- **tta_flip:** no gain (.334 vs .332).
- **Pick fractions, calibration drops and per-kind pools** are in runs/g0b_summary.md and runs/g0b.json.
  - den's picks are spread across `m_dehaze` .23, `m_gamma` .20, `m_smooth` .18 and `r_smooth` .15.
  - In the bootstrap, BFA is `m_gamma` in 79% of resamples and `m_dehaze` in 20%.
- **Remaining per-episode headroom:** the gap between CBF and oracle is .229 vs .176, and nothing found reaches it.
  Part of it is the min-over-7 noise floor; on clean, oracle/BFA is .894.

## Reading for D1-A

- The deployment-relevant result is that **cheap restoration headroom is large and reachable under realistic
  (quantised) degradation**, provided the right remedy is chosen per shift.
- The demos alone are enough to choose it: den finds the remedy with no shift label. But den costs about 16× icl, and
  its gain equals per-shift routing.
- **The kind alone picks the remedy:** `m_gamma` wins all three dark cells, `m_dehaze` all three haze cells, and smoothing
  all three noise cells. So a cheap selector (≤1.2×) only has to classify the shift kind from image statistics, which is
  nearly trivial for dark, haze and noise.
- So the expected selector-stage outcome mirrors E0′-S: **"deployable selector = shift / cell detection"**.
  - The rule licenses that stage, and the user decides whether to run it.
  - The open, novel question would be whether the demo-LOO signal adds anything on shifts that statistics cannot
    classify. No such shift exists in this menu.
