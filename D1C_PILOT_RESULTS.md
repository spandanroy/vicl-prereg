# D1-C pilot results (2026-11-28; frozen PLAN_D1C_PILOT.md, freeze runs/d1c_pilot/freeze.txt)

**Verdict by the frozen gate: 0 of 6 new kinds qualify**, so no Stage 1 plan follows. Within this menu, on these kinds,
demo labels add nothing that a label-free score lacks. Files: runs/d1c_pilot/pilot.json, pilot_summary.md.

| kind (harsh) | icl | clean | best fixed (action) | pre-named remedy gain [CI] | c1 | c2 | c3 | why it fails |
|---|---|---|---|---|---|---|---|---|
| expo .03 | .224 | .115 | .182 (m_gamma) | .042 [−.021, .105] | n | n | – | condition 1 on the CI only (power at n = 60) |
| lowc .05 | .187 | .115 | .162 (m_dehaze) | −.016 (m_loceq) | n | – | – | pre-named remedy wrong; m_dehaze was best |
| cast .9 | .130 | .115 | .119 (m_dehaze) | −.011 (m_wb) | n | – | – | no headroom; pre-named remedy wrong |
| salt .4 | .272 | .115 | .126 (m_median) | .146 [.074, .224] | Y | n | Y | stat0 captures .51 (see below) |
| jpeg 2 | .383 | .115 | .318 (m_smooth) | .065 [.016, .115] | Y | Y | n | sep0 harms (−.40 capture) |
| grad .98 | .116 | .115 | .116 (icl) | −.007 | n | – | – | no headroom |

Capture ratios are omitted where the remedy's gain CI includes 0: they are not meaningful there.

**Salt-and-pepper is not a label effect (reported-only check, runs/d1c_pilot/stat0_m_only_check.json).**
- sep0 (error .126) chose m_median on 100% of episodes; stat0 (.198) chose r_median on 98%.
- sep0 never picks a query-only action in any cell. Its demo-side evidence cannot tell r_ actions from icl (plan §5 tie
  rule), so its preference for the query-and-demos form is built in.
- Restricted to the m_ actions, stat0 also picks m_median on 100% and reaches .126, identical to sep0.
- So the gap is "clean the demos too", not the labels. Condition 2 failed by a wide margin, not by .01.

**No harm with the 13-action menu.** Error ratio to icl on clean: sep0 1.035, lf0 1.026, stat0 1.10, den 1.08.
sep0 also harms jpeg (1.07) and grad (1.10); den harms grad (1.30). The larger menu makes harm easier for every
selector, including den.

**Matched shifts: calibration vs outcome classes.** The icl drop vs clean differs between the 40 calibration classes
and the 60 outcome classes:

| kind | 40 calibration classes | 60 outcome classes |
|---|---|---|
| expo | .04 | .11 |
| lowc | .01 | .07 |
| cast | −.01 | .02 |
| salt | .10 | .16 |
| jpeg | .20 | .27 |
| grad | .00 | .00 |

Pooled, matched under-exposure and low contrast cost about .08 and .05 IoU at the grid extremes. That is small for such
extreme settings, but not "≤ .04" as first stated.

**Predictions (recorded before outcomes):**
- expo, lowc, grad fail condition 2: they failed condition 1 first. ✓ in outcome, not in mechanism.
- salt, jpeg fail condition 2: salt ✓; jpeg failed condition 3 instead.
- cast as the only plausible qualifier: ✗ (no headroom).
- 0–1 qualifying: ✓ (0).

**What it means.** Across D1-A's held-out kinds and six new kinds, every advantage of the label-based score has an
explanation that needs no labels: contrast (dark, haze), noise statistics (noise), or the r_ / m_ form (salt). The
"demo labels pick the remedy" thesis is closed for this menu. The remaining open line is the demo/query mismatch
(PLAN_D1M_DRAFT.md) and self-prompting (memory: self-prompting-thesis).
