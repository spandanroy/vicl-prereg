"""D1-C: label-free, action-agnostic comparator on restored-image statistics ('stat0'), per the advisor's gate amendment.

Per action a, the evidence is the change of the 9 sel.img_stats statistics (luminance mean/std, dark/bright fractions,
noise MAD, high-frequency energy, dark channel, saturation, levels) caused by a's restoration, relative to icl:
  dq = stats(query fed under a) - stats(raw query);  dd = mean stats(demos fed under a) - mean stats(raw demos).
No masks. One shared ridge over (episode, action) rows on [dq, dd] (no F1), as d1c_loko_check's '0' variants.
Stage feats (GPU, features only): G0B / TUNE / EVAL episodes, 10 clean+seen cells, the 7 D1-A actions.
Stage loko (CPU): leave-one-kind-out capture of the CBF gain, as d1c_labelfree.
Writes runs/d1c_stat_feats.pt and runs/d1c_statsel.json.
"""
import argparse, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sel as S  # noqa: E402
G = S.G
OUTF = os.path.join(HERE, "runs", "d1c_stat_feats.pt")


def stat_deltas(X, actions, restore_names):
    """X (E,4,3,H,W) -> (E, len(actions), 18): [query-fed delta (9), demo-fed mean delta (9)] vs raw."""
    imgs = {"raw": X}
    for nm in restore_names: imgs[nm] = G.restore(nm, X)
    st = {k: S.raw_stats(v) for k, v in imgs.items()}                     # E,4,9
    rows = []
    for a in actions:
        if a == "icl": dk, qk = "raw", "raw"
        elif a.startswith("r_"): dk, qk = "raw", a[2:]
        else: dk, qk = a[2:], a[2:]
        dq = st[qk][:, 3] - st["raw"][:, 3]
        dd = st[dk][:, :3].mean(1) - st["raw"][:, :3].mean(1)
        rows.append(torch.cat([dq, dd], 1))
    return torch.stack(rows, 1).cpu()


class StatShared:
    """shared ridge over (episode, action>0) rows on standardised 18-dim deltas; choose argmin, switch if < -margin."""
    def __init__(self, alpha, margin): self.alpha, self.margin = alpha, margin
    def fit(self, Z, E):                                                     # Z (N,A,18), E (N, >=A) errors
        A = Z.shape[1]
        X = np.concatenate([Z[:, a] for a in range(1, A)], 0); y = np.concatenate([E[:, a] - E[:, 0] for a in range(1, A)], 0)
        self.sx = S.Std().fit(X)
        self.w, self.b = S.ridge(self.sx(X), y[:, None], self.alpha)
        return self
    def predict(self, Z):
        return np.stack([np.zeros(len(Z))] + [(self.sx(Z[:, a]) @ self.w + self.b)[:, 0] for a in range(1, Z.shape[1])], 1)
    def choose(self, Z):
        yh = self.predict(Z); j = yh[:, 1:].argmin(1) + 1
        return np.where(yh[np.arange(len(j)), j] < -self.margin, j, 0)


def fit_tuned_stat(Ztr, Etr, Ztu, Etu):
    best = None
    for al in S.ALPHAS:
        m0 = StatShared(al, 0.0).fit(Ztr, Etr)
        for m in S.MARGINS:
            m0.margin = m
            r = S.regret_rows(Etu, m0.choose(Ztu))
            if best is None or r < best[0] - 1e-12: best = (r, al, m)
    return StatShared(best[1], best[2]).fit(Ztr, Etr), {"alpha": best[1], "margin": best[2]}


def stage_feats():
    fss = G.FSS(); args = argparse.Namespace(smoke=False, smoke_eps=0)
    out = {}
    for block in ("G0B", "TUNE", "EVAL"):
        eps = S.episodes(fss, block, args)
        if block == "G0B": eps = eps[:200]
        out[block] = {}
        for ck in S.CELLS10:
            kind, val = G.key_parse(ck); acc = []
            for b0 in range(0, len(eps), 8):
                bs = eps[b0:b0 + 8]
                X, M = G.load_batch(fss, bs, "cuda")
                Xs = G.apply_shift(X, [S.OFFSET[block] + b0 + i for i in range(len(bs))], kind, val, "both")
                acc.append(stat_deltas(Xs, S.CHEAP, ("gamma", "dehaze", "smooth")))
            out[block][ck] = torch.cat(acc)
        out[block + "_classes"] = [c for c, _ in eps]
        print(block, len(eps), flush=True)
    torch.save(out, OUTF)


def load_pool():
    P = S.paths(False)
    per = torch.load(P["g0bperep"], weights_only=False)
    tune = torch.load(P["tune"], weights_only=False); ev = torch.load(P["eval"], weights_only=False)
    fe = torch.load(P["feats"], weights_only=False); zf = torch.load(OUTF, weights_only=False)
    ntr = len(fe["G0B_classes"])
    for b in ("G0B", "TUNE", "EVAL"): assert zf[b + "_classes"][:len(fe[b + "_classes"])] == fe[b + "_classes"]
    return dict(Etr3=S.errs_of({"err": per["err"]["both"]}, S.CELLS10, ntr), Etu3=S.errs_of(tune, S.CELLS10),
                Eev3=S.errs_of(ev, S.CELLS13), Lev3=S.loo_of(ev, S.CELLS10), zf=zf)


def Zs(zf, block, cells):
    return np.concatenate([zf[block][c].numpy().astype(np.float64) for c in cells], 0)


def fit_all_kinds():
    d = load_pool()
    Etr = np.concatenate([d["Etr3"][:, i] for i in range(10)], 0); Etu = np.concatenate([d["Etu3"][:, i] for i in range(10)], 0)
    return fit_tuned_stat(Zs(d["zf"], "G0B", S.CELLS10), Etr, Zs(d["zf"], "TUNE", S.CELLS10), Etu)


def stage_loko():
    d = load_pool(); zf, Eev3, Lev3 = d["zf"], d["Eev3"], d["Lev3"]
    cidx = {c: i for i, c in enumerate(S.CELLS13)}
    res = {}
    for kd in S.SEEN_KINDS:
        tr = ["clean"] + [c for c in S.SEEN if not c.startswith(kd + ":")]
        held = [c for c in S.SEEN if c.startswith(kd + ":")]
        ti = [S.CELLS10.index(c) for c in tr]
        Etr = np.concatenate([d["Etr3"][:, i] for i in ti], 0); Etu = np.concatenate([d["Etu3"][:, i] for i in ti], 0)
        mdl, tuned = fit_tuned_stat(Zs(zf, "G0B", tr), Etr, Zs(zf, "TUNE", tr), Etu)
        hi = [cidx[c] for c in held]
        pk = np.stack([mdl.choose(zf["EVAL"][c].numpy().astype(np.float64)) for c in held], 1)
        e = np.take_along_axis(Eev3[:, hi, :7], pk[..., None], 2)[..., 0].mean(0)
        icl = Eev3[:, hi, 0].mean(0); cbf = Eev3[:, hi, :7].mean(0).min(1)
        pc = mdl.choose(zf["EVAL"]["clean"].numpy().astype(np.float64))
        res[kd] = {"capture_CBF": float((icl - e).sum() / (icl - cbf).sum()), "switch_frac": float((pk > 0).mean()),
                   "pick_frac": {S.CHEAP[a]: float((pk == a).mean()) for a in np.unique(pk)},
                   "clean_ratio": float(Eev3[np.arange(len(pc)), cidx["clean"], pc].mean() / Eev3[:, cidx["clean"], 0].mean()), **tuned}
    mdl, tuned = fit_all_kinds(); res["all_kinds_fit"] = tuned
    json.dump(res, open(os.path.join(HERE, "runs", "d1c_statsel.json"), "w"), indent=1)
    for kd in S.SEEN_KINDS:
        r = res[kd]; print("stat0 held-out %-5s capCBF %+.2f sw %.2f clean %.3f picks %s" % (kd, r["capture_CBF"], r["switch_frac"], r["clean_ratio"], {a: round(f, 2) for a, f in r["pick_frac"].items()}))
    print("all-kinds fit", tuned)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["feats", "loko"], required=True)
    a = ap.parse_args(); stage_feats() if a.stage == "feats" else stage_loko()
