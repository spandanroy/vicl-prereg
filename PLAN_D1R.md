# D1-R: real fog (then night) — does demo/query mismatch hurt, and can the prompts adapt? (exploratory pre-registration)

**Status:** approved by the user on 2026-11-28 as **fog first** (night later under this plan). Frozen by hashing this plan,
`d1r.py`, `d1r_queue.sh`, `g0b.py`, `d1c_pilot.py` (imported only to register restorations) and `d1r_confcheck.py` into
`runs/d1r/freeze.txt` after the smoke run and before the first fog outcome. It supersedes PLAN_D1R_DRAFT.md.

## 1. Questions

On ACDC fog (then night), with SegGPT ViT-L and k = 3 demos:
- **Q1:** with clean daytime demos, how much worse is SegGPT than with demos from the same condition (the matched oracle)?
- **Q2:** does **gated self-prompting** recover that gap at about 1× cost, with no labels from the new condition?
  Self-prompting uses SegGPT's own confident predictions on earlier stream images as demos.
- **Q3:** how do histogram-aligned demos, query restoration and plain nearest-neighbour retrieval of clean demos compare?

**Context:**
- SegGPT trained on Cityscapes semantic data (7% weight; checked in the SegGPT paper): clean street scenes are
  in-distribution.
- SegGPT's semantic training used transformed views of the input as in-context examples (p = .5).

## 2. Data (ACDC, MD5-verified, `~/chronos_testbed/data/driving/acdc/`)

- **Fog:** 500 labelled adverse frames (official train + val pooled) and 250 labelled clean references.
- **Drives (4-digit recording id; GoPro chapter folders merged) are the unit.**
  - Fog: 0475 (67 frames), 0476 (142), 0477 (164), 0478 (91), 0479 (29), 0480 (7).
  - Night: 0351, 0356, 0376, 0397.
- **A demo never comes from the query's drive**, clean or adverse. This excludes paired references and the same street.
- Each 1920 × 1080 image is split into left / right 1080 × 960 halves, each resized to 448 × 448 (bilinear; labels
  nearest) and 8-bit quantised.
- **Classes:** road, sidewalk, building, vegetation, sky, car, pole (Cityscapes trainIds; 255 ignored in IoU).
  - A (half, class) pair is **scored** if ground truth has ≥ 1% of that class (scoring only).
  - A labelled demo half needs ≥ 2%.
  - Traffic sign and person are dropped as too rare.

## 3. Rows (one SegGPT forward per query half and class)

| id | demos | query |
|---|---|---|
| **mismatch** | 3 clean labelled halves (random, other drives; per-query seed) | adverse |
| **matched** (oracle) | 3 labelled adverse halves of the same condition, other drives | adverse |
| d_match | the mismatch demos, histogram-matched per channel to the query | adverse |
| restore | the mismatch demos | adverse, restored (fog: dehaze; night: gamma) |
| **retr_clean** | 3 clean labelled halves nearest to the query by 32 × 32 thumbnail L2 (other drives) | adverse |
| **gated** (method) | memory, §4 | adverse |
| nogate (ablation) | memory, same retrieval, no confidence gate | adverse |
| oracle-mem (upper bound) | gated's retrieved entries with their **true** masks (kept if ≥ 2% fg) | adverse |

- Padding: the memory rows use the mismatch demos to fill up to 3.
- r_loceq and the 16× demo-LOO reference are not run.

## 4. Self-prompting

- **Prequential stream:** all fog adverse halves (about 1,000) in a fixed random order (seed 8101). Each query is scored
  on arrival, with the memory as it stands. The memory starts empty. No labels from the condition are used.
- **Every half is run for all 7 classes** in the memory rows, whatever its labels. Ground truth only selects which pairs
  are scored.
- **Memory entry (per class):** the half, SegGPT's binary prediction (soft > .5) from that row, a foreground-only
  confidence and the drive id.
  - Confidence = mean |2s − 1| over predicted-foreground pixels.
  - It is set to −1 if the predicted foreground is < 2%; such entries are never retrieved.
- **gated:** eligible if conf ≥ **τ = .85**, fixed from an FSS-1000 check on already-seen classes (d1r_confcheck.py:
  foreground confidence vs IoU, Spearman .63–.73; whole-image confidence was negatively related).
- **Retrieval (gated and nogate):** the 3 eligible entries of the class from other drives with the nearest thumbnails.
- **nogate** differs from gated only by dropping the τ filter.
- **Clean no-harm stream:** the labelled clean reference halves of the condition, as a prequential stream with an empty
  memory; rows mismatch (clean demos) and gated.

## 5. Metrics

- Error = 1 − IoU per scored (half, class) pair. Pooled means over pairs, per class, and per drive.
- **Per-drive consistency** uses drives with ≥ 40 scored halves. For fog that is 0475, 0476, 0477, 0478 and 0479; 0480
  has 14 halves.
- **Reported:**
  - seconds per forward, and retrieval time;
  - the fraction of gated queries using ≥ 1 memory demo, and the mean number used;
  - the purity of retrieved memory masks (their true IoU error; reporting only).
- **Not computed in this run:** false-positive rates on absent classes, memory size over time, and block-bootstrap
  intervals.

## 6. Gate (fixed before outcomes; per condition)

1. **Mismatch matters:** pooled err(mismatch) − err(matched) ≥ .03, and > 0 in every drive with ≥ 40 halves.
2. **Self-prompting recovers it:**
   - (a) pooled err(gated) ≤ err(mismatch) − .5 × gap, and err(mismatch) − err(gated) > 0 in every such drive;
   - (b) pooled err(gated) ≤ min(err(d_match), err(restore), err(retr_clean)) + .01.
3. **No harm:** on the clean stream, err(gated) ≤ 1.02 × err(mismatch).
4. **Cost:** (forward + retrieval time) per (query, class) for gated ≤ 1.2 × the forward time.

**What a fog-only result licenses:**
- All four pass: night runs next, under this plan unchanged. Only a pass on both conditions supports writing a frozen
  confirmation plan (more data: rain and snow, other night / fog sets, a second model).
- 1 passes and 2 fails: the mismatch diagnostic stands for fog, and the method needs rework before night.
- 1 fails: fog mismatch is not the problem. Night still runs, because the G0b dark result predicts a larger effect at
  night.

## 7. Budget and run

- **Fog forwards:** about 4,300 scored pairs × 6 rows + about 7,000 × 2 memory rows + the clean stream (about 2,300 +
  3,500) ≈ 46,000.
- At the measured 0.57–0.61 s per forward that is **about 7–8 GPU-h** while another job (not part of this project)
  shares the GPU, and about 4 h without it.
- All rows of one query half go through one batched SegGPT call (max 12 prompt items per forward, the memory-safe
  setting). Memory masks are kept on the CPU.
- There is no mid-run checkpoint. A crash restarts the condition from the beginning.
- Launch detached under `flock explore/.gpu.lock.0` plus the discovery GpuLock(exclusive=False). The log ends with
  `D1R_DONE` or `FAILED`.

## 8. Risks

- **Few drives** (fog 5 usable, night 4). Fog drives 0475–0480 are consecutive recordings, probably one foggy session, so
  per-drive agreement is weaker than independent replication.
- **Error accumulation** in the memory: nogate and the purity report measure it.
- **Matched may not beat mismatch** on real fog.
- At night, SegGPT's own predictions may rarely pass τ, so gated falls back to the mismatch demos.

## Seen before this plan (disclosure)

- No SegGPT outcome on ACDC fog.
- **Smoke:** night drive 0356, first 4 frames and their paired references (8 adverse + 8 clean halves), run with
  per-frame pseudo-drives. Its pooled numbers were seen (mismatch .40, matched .25, gated .45 over 30 pairs). These
  frames are excluded from the night run.
- ACDC layout, labels and per-class pixel counts (labels only).
- The FSS-1000 confidence check. All D1-A, D1-C and D1-M evidence.
