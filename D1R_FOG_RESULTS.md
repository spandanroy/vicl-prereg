# D1-R fog: results against the frozen gate (PLAN_D1R.md §6)

**Run:** 2026-11-28, 15:07 to 19:55. The log shows "freeze check ok" (runs/d1r/freeze.txt), so the frozen code ran. Log
`logs/d1r_fog.log` ends with `D1R_DONE`. Outputs are runs/d1r/fog_result.json, fog_adverse.pt and fog_clean.pt.

The counts reconcile:
- 4,330 scored (half, class) pairs × 8 rows = 34,640 records;
- 2,208 clean pairs × 2 rows = 4,416 records;
- per-drive halves sum to 1,000.

## Verdict: gate 1 fails. On ACDC fog, mismatched demos do not hurt.

| gate | rule | value | result |
|---|---|---|---|
| 1 | err(mismatch) − err(matched) ≥ .03 pooled, and > 0 in every drive with ≥ 40 halves | **−.002** pooled; > 0 only in 0478 (+.0002) | **fail** |
| 2a | gated recovers ≥ ½ the gap, and beats mismatch in every drive | the gap is negative, so recovery is undefined; gated is **.020 worse** pooled and worse in 4 of 5 drives (0479: tie, −.0006) | **fail** |
| 2b | err(gated) ≤ min(d_match, restore, retr_clean) + .01 | .181 vs .161 + .01 | **fail** |
| 3 | clean stream: err(gated) ≤ 1.02 × err(mismatch) | **1.10×** (.151 vs .137) | **fail** |
| 4 | gated cost ≤ 1.2 × forward | 1.03× (retrieval 0.010 s per forward of 0.39 s) | pass |

Plan §6 branch: "1 fails: fog mismatch is not the problem. Night still runs" (needs the user's go-ahead; see the end).

## Pooled error (1 − IoU), 4,330 pairs

| row | err |
|---|---|
| oracle-mem (true masks on gated's retrieved entries) | .160 |
| retr_clean | .161 |
| **mismatch** (clean demos) | **.162** |
| **matched** (fog demos, oracle) | **.164** |
| d_match | .167 |
| **gated** (method) | **.181** |
| nogate | .199 |
| restore (dehaze) | .342 |

**Every labelled demo source lands at about .16.** This includes clean, fog-matched, retrieved-clean and fog demos with
true masks. On ACDC fog, for these 7 classes, swapping clean demos for fog demos changes nothing measurable. These runs
do not show why, so no mechanism is claimed. SegGPT's Cityscapes training is context, not an explanation.

## Per drive (drives with ≥ 40 halves are used for decisions)

| drive | halves | mismatch | matched | mm − matched | gated | gated − mm | retr_clean |
|---|---|---|---|---|---|---|---|
| 0475 | 134 | .166 | .170 | −.004 | .188 | +.022 | .156 |
| 0476 | 284 | .177 | .182 | −.005 | .207 | +.030 | .177 |
| 0477 | 328 | .151 | .151 | −.000 | .160 | +.009 | .150 |
| 0478 | 182 | .152 | .151 | +.000 | .172 | +.021 | .158 |
| 0479 | 58 | .109 | .115 | −.006 | .108 | −.001 | .121 |
| 0480 (reported only) | 14 | .230 | .223 | +.007 | .243 | +.013 | .197 |

## Per class (pooled over drives)

| class | mismatch | matched | gated | retr_clean |
|---|---|---|---|---|
| road | .075 | .076 | .093 | .074 |
| sidewalk | .291 | .325 | .313 | .267 |
| building | .228 | .217 | .268 | .233 |
| vegetation | .236 | .237 | .253 | .242 |
| sky | .041 | .038 | .042 | .041 |
| car | .125 | .134 | .138 | .123 |
| pole | .453 | .443 | .542 | .455 |

Matched versus mismatch goes both ways by class: sidewalk is .034 worse with fog demos, building is .011 better. There
is no consistent direction.

## Reported, not decided

- **No headroom for self-prompting here.** Oracle-mem (.160) ≈ mismatch (.162): even a perfect fog memory would not have
  helped. Gated − oracle-mem ≈ .022 is the cost of pseudo-mask noise. Without the gate (nogate .199) it is worse.
- **Memory purity:**
  - The mean true error of retrieved masks is .187 for gated and .226 for nogate.
  - The gated figure is above mismatch's own query error (.162), so the memory demos are worse than labelled clean demos.
  - At τ = .85 the FSS-derived threshold did not carry over to ACDC: on FSS, kept masks had a mean IoU of .874 (error
    about .13).
- **Memory use:** 99% of gated queries used ≥ 1 memory demo (mean 2.96 of 3), so gated almost never fell back to clean
  demos.
- **Clean-stream harm (gate 3)** is a separate failure of the method. Replacing labelled clean demos with pseudo-masked
  ones costs about 10% on clean queries.
- **The restore baseline was weak here.** Dehazing breaks sky (.04 → .61), and restore is the worst row overall. This
  does not change the verdict.
- **Synthetic vs real.** The G0b synthetic haze mismatch (.51 → .85 at haze .99) did **not** reproduce on real ACDC fog.
  This is the result that matters for the thesis. One hypothesis, not measured: the synthetic effect was at grid
  extremes, and real fog is milder. Fog severity was never matched to the haze grid.
- **Do not read a "fog cost" from fog .162 vs clean .137.** They are different image sets with different class mixes.

## Caveats

- The fog drives 0475–0480 are consecutive recordings, probably one foggy session (plan §8), so per-drive agreement is
  weaker than independent replication.
- No confidence intervals were computed (plan §5). The gate-1 miss (−.002 against a .03 threshold) is far from the
  threshold, so the verdict does not hinge on noise.
- Any further cut of fog_adverse.pt (early vs late stream, memory size) would be post hoc and must be labelled so.

## Night (plan §6 branch; not launched)

- The plan says night still runs, unchanged, all rows. It would take about 5 h (fog took 4 h 48 min including the clean
  stream).
- Any change to the method (τ, purity filter, labelled padding) would need a new plan, not an edit.
- **Realistic payoff:** the Q1 diagnostic only.
  - The night smoke hinted at a gap (mismatch .40 vs matched .25 over 30 pairs, disclosed), and G0b dark predicts one.
  - The method is likely to fail again: the smoke had gated above mismatch (.45 vs .40), and the clean-stream harm
    mechanism does not depend on the condition.
- Awaiting the user's decision.
