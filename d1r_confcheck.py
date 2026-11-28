"""D1-R pre-check (seen FSS-1000 data only): does SegGPT's soft-output confidence rank its mask quality?
G0B block (already-seen classes), clean + dark .018 + noise .28 (BOTH), icl only. Writes runs/d1r/confcheck.json."""
import json, os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import g0b as G
fss = G.FSS(); model = G.load_model("cuda")
eps = G.make_episodes(fss, "G0B")[:120]
pred = G.make_pred_fn(model, True, 12)
out = {}
for kind, val in ((None, None), ("dark", .018), ("noise", .28)):
    rows = []
    for b0 in range(0, len(eps), 4):
        bs = eps[b0:b0 + 4]; X, M = G.load_batch(fss, bs, "cuda")
        Xs = G.apply_shift(X, list(range(b0, b0 + len(bs))), kind, val, "both")
        s = pred(Xs[:, :3], M[:, :3], Xs[:, 3]).float()
        iou = 1 - G.iou_err(s > .5, M[:, 3])
        for i in range(len(bs)):
            si = s[i]
            rows.append(dict(iou=float(iou[i]), conf=float((2 * si - 1).abs().clamp(max=1).mean()),
                             conf_fg=float((2 * si[si > .5] - 1).abs().clamp(max=1).mean()) if (si > .5).any() else 0.0,
                             smin=float(si.min()), smax=float(si.max()), fg=float((si > .5).float().mean())))
    out[G.cell_key(kind, val)] = rows
    a = np.array([[r["iou"], r["conf"], r["conf_fg"]] for r in rows])
    def spearmanr(x, y):
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y)); return (np.corrcoef(rx, ry)[0, 1],)
    print(G.cell_key(kind, val), "IoU %.3f" % a[:, 0].mean(), "conf range %.2f–%.2f" % (a[:, 1].min(), a[:, 1].max()),
          "s range %.2f–%.2f" % (min(r["smin"] for r in rows), max(r["smax"] for r in rows)),
          "rho(conf,IoU) %.2f" % spearmanr(a[:, 1], a[:, 0])[0], "rho(conf_fg,IoU) %.2f" % spearmanr(a[:, 2], a[:, 0])[0], flush=True)
json.dump(out, open(os.path.join(HERE, "runs", "d1r", "confcheck.json"), "w"))
