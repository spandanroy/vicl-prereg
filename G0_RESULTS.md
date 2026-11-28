# D1-A G0 results (2026-11-27 13:49; SegGPT ViT-L on FSS-1000; exploratory)

Plan: PLAN_D1A_G0.md, sha256 a653ce39… The plan, g0.py and g0_queue.sh all match runs/g0_freeze.txt.
- All queue steps returned rc=0, and every pipeline check passed (data, LOO unit test, normalisation, determinism, batched
  equivalence).
- n = 200 G0 episodes (BOTH) and 100 (QUERY); 2000 cluster-bootstrap resamples.
- Sources: runs/g0.json, runs/g0_summary.md, logs/g0_queue.log.
- The run took about 2 h against a 9 h estimate, because calibration collapsed the duplicate severities (only 4 unique
  seen cells and 1 blur cell).

## Verdict by the frozen §6 rule: **G0 PASSES**

| Condition | Result | Numbers (BOTH, pooled over the 4 unique seen cells) |
|---|---|---|
| (i) oracle ≤ .9 · icl | true | oracle/icl .654 [.593, .714] (icl .169 → oracle .111) |
| (ii) CI upper bound of den − icl < 0 | true | −.022 [−.034, −.012] |
| (iii) oracle ≤ .9 · BFA | true | oracle/BFA .750 [.688, .812]; BFA = `r_smooth` (.147) |

By the rule's branch, the next step is the selector-stage plan on RESERVE. It has **not** been started; the readings below
bear on whether to start it.

## Readings outside the rule (they do not change the verdict)

1. **den does not beat a fixed action.** den − BFA is −.0004 [−.009, .009], at 15.9× icl measured cost. Condition (ii)
   compares den only to icl, so the pass does not show that per-episode selection headroom is reachable from demo
   evidence. CBF (.137) beats den (.147).
2. **The gain is almost all noise.** Of the 4 pooled cells, 2 are noise:
   - noise .16: icl .172 → `r_smooth` .134;
   - noise .24: icl .250 → `r_smooth` .181;
   - dark .12: den .125 vs icl .136 (`m_gamma` .121);
   - haze .8: **den is worse than icl** (.136 vs .118).
3. **The oracle has a floor.** On the clean cell, oracle/icl is .873 [.786, .942], with no shift at all. Part of
   (i) and (iii) is the min over 7 near-equivalent actions. Per-cell oracle/icl:

   | Cell | oracle/icl |
   |---|---|
   | clean | .87 |
   | dark | .71 |
   | haze | .79 |
   | noise .16 | .67 |
   | noise .24 | .54 |

4. **SegGPT with in-domain prompts is robust to dark and haze in this range** (a §6 finding).
   - Maximum CAL IoU drop: dark .027 and haze .008, against the .05 target. Noise reaches .121 and blur .082; neither
     reaches .15.
   - So every severity collapsed to the grid maximum: dark .12, haze .8, noise .16 / .24, blur 6.
5. **Shares of the oracle gain (BOTH):**

   | Policy | Share |
   |---|---|
   | BFA | .37 [.13, .55] |
   | CBF | .55 [.37, .71] |
   | den | .38 [.22, .51] |

## Reported only

- **Clean-cell harm:** BFA `r_smooth` on clean is .117 vs icl .116, so the harm is negligible. den on clean is .110
  (den − icl −.005 [−.017, .002]).
- **QUERY condition** (only the query shifted; n = 100):
  - oracle/icl .744 [.646, .828]; BFA = `m_smooth`; BFA − icl −.017 [−.030, −.008].
  - **The CBF share is .82 [.69, .90], at or above .8**, so here the per-episode question is expected to reduce to shift
    detection.
  - The per-cell bests are sensible: `r_gamma` for dark (.150 → .111), `r_dehaze` for haze (.129 → .107), smoothing for
    noise.
  - There is no den here (no LOO by design).
- **Blur (held out, BOTH):** icl .209, oracle .175, BFA .209. No fixed action helps; den is not reported (lean amendment).
- **tta_flip:** no gain (.170 vs icl .169 in BOTH; .161 vs .160 in QUERY).
- **Pick fractions (BOTH, seen pool):** see the table below.

  | Action | den | oracle |
  |---|---|---|
  | icl | .11 | .12 |
  | `r_gamma` | .07 | .07 |
  | `r_dehaze` | .07 | .07 |
  | `r_smooth` | .25 | .21 |
  | `m_gamma` | .13 | .13 |
  | `m_dehaze` | .16 | .19 |
  | `m_smooth` | .22 | .22 |

- **Anchor:** clean CAL IoU 87.9 vs the paper's 85.6. Ours uses k = 3 prompts and the paper's figure is one-shot, so this
  is a sanity check, not a reproduction.
- **Cost:**
  - Each cheap action is 1.00× icl by canvas forwards (≈ 232 ms per episode on the shared GPU).
  - tta_flip is 2×.
  - den is 15 icl-units by count, or 15.9× measured.

## What this means for D1-A

- **The rule says pass**, but the headroom that is reachable at any cost is captured by an always-on denoise (`r_smooth`).
- The extra per-episode headroom (oracle .111 vs BFA .147) is partly min-over-7 noise (the clean floor), and den, with
  15× more evidence, does not reach any of it.
- **A selector stage on this setup would most likely:**
  - end in "selection = shift detection" again (CBF beats den, and the QUERY CBF share is .82);
  - or fail S2 against the Mix hull that contains always-`r_smooth`.
- **Options for the user:**
  - (a) Write the selector-stage plan anyway, as the rule licenses. Expect a shift-detection outcome.
  - (b) Record "BFA-type always-on restoration captures the reachable cheap headroom" and stop D1-A.
  - (c) Re-scope to harsher or different shifts (SegGPT shrugs off dark and haze here), or to a costlier action rung such
    as VICT-style TTT. That would need a new frozen G0, because this plan's grids are fixed.
