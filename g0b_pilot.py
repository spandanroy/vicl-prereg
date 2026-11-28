"""G0b grid pilot (pre-freeze, disclosed in PLAN_D1A_G0B.md): icl-only quantised IoU on the CAL block at the ends and middle
of each candidate grid, to check the grids span the .05/.15/.30 drop targets. Writes runs/g0b_pilot.json. Not an outcome run."""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g0b as G
dev = "cuda"
tot = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, 16 * 2 ** 30 / tot))

fss = G.FSS(); model = G.load_model(dev)
eps = G.make_episodes(fss, "CAL")
pred_fn = G.make_pred_fn(model, True, 12)
def iou(kind, val):
    out = []
    for b0 in range(0, len(eps), 4):
        bs = eps[b0:b0 + 4]
        X, M = G.load_batch(fss, bs, dev)
        Xs = G.apply_shift(X, list(range(b0, b0 + len(bs))), kind, val, "both")
        err, _ = G.compute_batch(pred_fn, Xs, M, do_loo=False, actions=["icl"], with_flip=False)
        out.append((1 - err["icl"]).cpu())
    return float(torch.cat(out).mean())
res = {"clean": iou(None, None)}
print("clean", res["clean"], flush=True)
for kind, vals in G.GRIDS.items():
    for v in (vals[0], vals[len(vals) // 2], vals[-1]):
        res["%s:%g" % (kind, v)] = r = iou(kind, v)
        print(kind, v, "iou %.4f drop %.4f" % (r, res["clean"] - r), flush=True)
json.dump(res, open(os.path.join(G.HERE, "runs", "g0b_pilot.json"), "w"), indent=1)
