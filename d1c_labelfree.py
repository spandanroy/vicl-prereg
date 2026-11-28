"""D1-C control test: does LABEL-FREE separability transfer to a held-out kind as well as demo-mask separability (sep0)?

Stage feats (GPU, features only, no SegGPT pass): for the stored G0B / TUNE / EVAL episodes and the 10 clean+seen cells,
recompute each action's images exactly as sel.py f2d_feats does, then
  lf_demo[a]  : Fisher ratio of a mask-free 2-means colour split, on the 3 demos fed as prompts (the label-free twin of sep)
  lf_query[a] : the same on the query fed to SegGPT
  sep_check[a]: sel.fisher with the demo masks (must reproduce runs/sel_feats.pt; integrity check)
Stage loko (CPU): leave-one-kind-out exactly as d1c_loko_check.py, with the sep columns replaced by lf_demo / lf_query.
Reads sel.py / g0b.py as modules. Writes runs/d1c_labelfree_feats.pt and runs/d1c_labelfree.json. No outcome is read
beyond the stored D1-A ones.
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sel as S  # noqa: E402
G = S.G
OUTF = os.path.join(HERE, "runs", "d1c_labelfree_feats.pt")


def kmeans2_fisher(P, iters=10, side=64):
    """P (N,3,H,W) in [0,1] -> (N,) Fisher ratio (sum over RGB) of a 2-means colour split (no labels).
    Deterministic init: the darkest and the brightest pixel (luminance) of each image."""
    x = F.interpolate(P, size=(side, side), mode="area").flatten(2).transpose(1, 2)     # N, n, 3
    L = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    c0 = torch.gather(x, 1, L.argmin(1).view(-1, 1, 1).expand(-1, 1, 3))[:, 0]
    c1 = torch.gather(x, 1, L.argmax(1).view(-1, 1, 1).expand(-1, 1, 3))[:, 0]
    for _ in range(iters):
        a = ((x - c1[:, None]) ** 2).sum(2) < ((x - c0[:, None]) ** 2).sum(2)          # True -> cluster 1
        w = a.float()[..., None]
        n1, n0 = w.sum(1).clamp_min(1), (1 - w).sum(1).clamp_min(1)
        c1 = (x * w).sum(1) / n1; c0 = (x * (1 - w)).sum(1) / n0
    v1 = (((x - c1[:, None]) ** 2) * w).sum(1) / n1; v0 = (((x - c0[:, None]) ** 2) * (1 - w)).sum(1) / n0
    ok = ((w.sum(1) > 0) & ((1 - w).sum(1) > 0))[:, 0].float()
    return ((c1 - c0) ** 2 / (v1 + v0 + 1e-4)).sum(1) * ok


def kmeans2_fisher_full(P, iters=10, side=64):
    """label-free at full resolution: centroids from the 64 px 2-means, then every full-res pixel assigned and scored."""
    x = F.interpolate(P, size=(side, side), mode="area").flatten(2).transpose(1, 2)
    L = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    c0 = torch.gather(x, 1, L.argmin(1).view(-1, 1, 1).expand(-1, 1, 3))[:, 0]
    c1 = torch.gather(x, 1, L.argmax(1).view(-1, 1, 1).expand(-1, 1, 3))[:, 0]
    for _ in range(iters):
        a = ((x - c1[:, None]) ** 2).sum(2) < ((x - c0[:, None]) ** 2).sum(2)
        w = a.float()[..., None]
        c1 = (x * w).sum(1) / w.sum(1).clamp_min(1); c0 = (x * (1 - w)).sum(1) / (1 - w).sum(1).clamp_min(1)
    xf = P.flatten(2).transpose(1, 2)
    m = ((xf - c1[:, None]) ** 2).sum(2) < ((xf - c0[:, None]) ** 2).sum(2)
    return S.fisher(P[:, None], m.view(P.shape[0], 1, *P.shape[2:]))


def fisher64(P, Pm, side=64):
    """mask-based Fisher on 64 px area-downsampled demos and nearest-downsampled masks."""
    E = P.shape[0]
    Pd = F.interpolate(P.reshape(-1, *P.shape[2:]), size=(side, side), mode="area").view(E, 3, 3, side, side)
    Md = F.interpolate(Pm.float().reshape(-1, 1, *Pm.shape[2:]), size=(side, side), mode="nearest").view(E, 3, side, side) > 0.5
    return S.fisher(Pd, Md)


def feats_batch(X, M):
    E = X.shape[0]
    imgs = {"raw": X}
    for nm in ("gamma", "dehaze", "smooth"):
        imgs[nm] = G.restore(nm, X)
    lfd = {k: kmeans2_fisher(v[:, :3].reshape(-1, *v.shape[2:])).view(E, 3).mean(1) for k, v in imgs.items()}
    lfq = {k: kmeans2_fisher(v[:, 3]) for k, v in imgs.items()}
    sepc = {k: S.fisher(v[:, :3], M[:, :3]) for k, v in imgs.items()}
    lff = {k: kmeans2_fisher_full(v[:, :3].reshape(-1, *v.shape[2:])).view(E, 3).mean(1) for k, v in imgs.items()}
    s64 = {k: fisher64(v[:, :3], M[:, :3]) for k, v in imgs.items()}
    out = {"lf_demo": [], "lf_query": [], "sep_check": [], "lf_full": [], "sep64": []}
    for a in S.CHEAP:
        if a == "icl": dk, qk = "raw", "raw"
        elif a.startswith("r_"): dk, qk = "raw", a[2:]
        else: dk, qk = a[2:], a[2:]
        out["lf_demo"].append(lfd[dk]); out["lf_query"].append(lfq[qk]); out["sep_check"].append(sepc[dk])
        out["lf_full"].append(lff[dk]); out["sep64"].append(s64[dk])
    return {k: torch.stack(v, 1).cpu() for k, v in out.items()}


def stage_feats():
    dev = "cuda"
    fss = G.FSS()
    args = argparse.Namespace(smoke=False, smoke_eps=0)
    out = {}
    for block in ("G0B", "TUNE", "EVAL"):
        eps = S.episodes(fss, block, args)
        if block == "G0B": eps = eps[:200]
        out[block] = {}
        for ck in S.CELLS10:
            kind, val = G.key_parse(ck)
            acc = {"lf_demo": [], "lf_query": [], "sep_check": [], "lf_full": [], "sep64": []}
            for b0 in range(0, len(eps), 8):
                bs = eps[b0:b0 + 8]
                X, M = G.load_batch(fss, bs, dev)
                Xs = G.apply_shift(X, [S.OFFSET[block] + b0 + i for i in range(len(bs))], kind, val, "both")
                r = feats_batch(Xs, M)
                for k in acc: acc[k].append(r[k])
            out[block][ck] = {k: torch.cat(v) for k, v in acc.items()}
        out[block + "_classes"] = [c for c, _ in eps]
        print(block, len(eps), flush=True)
    torch.save(out, OUTF)


def stage_loko():
    import d1c_loko_check as D
    P = S.paths(False)
    per = torch.load(P["g0bperep"], weights_only=False)
    tune = torch.load(P["tune"], weights_only=False); ev = torch.load(P["eval"], weights_only=False)
    fe = torch.load(P["feats"], weights_only=False); lf = torch.load(OUTF, weights_only=False)
    ntr = len(fe["G0B_classes"])
    for b in ("G0B", "TUNE", "EVAL"):
        assert lf[b + "_classes"][:len(fe[b + "_classes"])] == fe[b + "_classes"], b
    # integrity: our mask Fisher must reproduce the stored sep columns
    chk = max(float((lf[b][c]["sep_check"][:len(fe[b + "_classes"])].double()
                     - fe[b][c][:, 27:34].double()).abs().max()) for b in ("G0B", "TUNE", "EVAL") for c in S.CELLS10)
    Etr3 = S.errs_of({"err": per["err"]["both"]}, S.CELLS10, ntr)
    Etu3 = S.errs_of(tune, S.CELLS10)
    Eev3 = S.errs_of(ev, S.CELLS13); Lev3 = S.loo_of(ev, S.CELLS10)
    cidx = {c: i for i, c in enumerate(S.CELLS13)}

    def swap(block, key):
        """feature dict with the sep columns (27:34) replaced by lf[key]."""
        n = len(fe[block + "_classes"])
        d = {}
        for c in S.CELLS10:
            x = fe[block][c].numpy().astype(np.float64).copy()
            if key is not None: x[:, 27:34] = lf[block][c][key][:n].numpy().astype(np.float64)
            d[c] = x
        return d

    res = {"sep_reproduction_max_abs_diff": chk}
    for key, label in ((None, "sep0 (masks, full res)"), ("sep64", "sep0_64 (masks, 64 px)"),
                       ("lf_full", "lf0 (label-free, full res)"), ("lf_demo", "lf0_64 (label-free, 64 px)"),
                       ("lf_query", "lf0_query (label-free, query, 64 px)")):
        fG, fT, fE = swap("G0B", key), swap("TUNE", key), swap("EVAL", key)
        res[label] = {}
        for kd in S.SEEN_KINDS:
            tr = ["clean"] + [c for c in S.SEEN if not c.startswith(kd + ":")]
            held = [c for c in S.SEEN if c.startswith(kd + ":")]
            Ftr, Etr = S.flat({c: torch.tensor(fG[c]) for c in tr}, Etr3[:, [S.CELLS10.index(c) for c in tr]], tr)
            Ftu, Etu = S.flat({c: torch.tensor(fT[c]) for c in tr}, Etu3[:, [S.CELLS10.index(c) for c in tr]], tr)
            mdl, tuned = D.fit_tuned_var(D.VARS["sep0"], Ftr, Etr, Ftu, Etu)
            hi = [cidx[c] for c in held]
            pk = np.stack([mdl.choose(fE[c]) for c in held], 1)
            e = np.take_along_axis(Eev3[:, hi, :7], pk[..., None], 2)[..., 0].mean(0)
            icl = Eev3[:, hi, 0].mean(0); cbf = Eev3[:, hi, :7].mean(0).min(1)
            den = np.take_along_axis(Eev3[:, hi, :7], Lev3[:, [S.CELLS10.index(c) for c in held]].argmin(2)[..., None], 2)[..., 0].mean(0)
            pc = mdl.choose(fE["clean"])
            res[label][kd] = {"capture_CBF": float((icl - e).sum() / (icl - cbf).sum()),
                              "capture_R": float((icl - e).sum() / (icl - den).sum()),
                              "switch_frac_heldout": float((pk > 0).mean()),
                              "pick_frac_heldout": {S.CHEAP[a]: float((pk == a).mean()) for a in np.unique(pk)},
                              "clean_switch_frac": float((pc > 0).mean()),
                              "clean_ratio": float(Eev3[np.arange(len(pc)), cidx["clean"], pc].mean() / Eev3[:, cidx["clean"], 0].mean()),
                              **tuned}
    json.dump(res, open(os.path.join(HERE, "runs", "d1c_labelfree.json"), "w"), indent=1)
    print("sep reproduction max |diff|:", chk)
    for label, v in res.items():
        if not isinstance(v, dict): continue
        print(label, " | ".join("%s capCBF %+.2f sw %.2f clean %.3f (sw %.2f)" % (kd, r["capture_CBF"], r["switch_frac_heldout"], r["clean_ratio"], r["clean_switch_frac"]) for kd, r in v.items()))
        if "noise" in v: print("    noise picks:", {a: round(f, 2) for a, f in v["noise"]["pick_frac_heldout"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["feats", "loko"], required=True)
    a = ap.parse_args()
    stage_feats() if a.stage == "feats" else stage_loko()
