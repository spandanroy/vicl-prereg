"""D1-C free test (CPU, stored D1-A data only; imports sel.py read-only).

Leave-one-kind-out for action-agnostic shared-weight selectors that differ only in their evidence:
  full  : F1 + each action's separability (uses demo masks) + match (mask-free), as S-T1sh
  sep   : F1 + separability only        (label evidence)
  match : F1 + query-demo match only    (mask-free evidence)
  sep0 / match0 : the same without F1 (and without F1 interactions)
If 'match' transfers as well as 'sep', demo labels add nothing for unseen kinds.
Protocol as sel.py LOKO: fit on G0B (clean + the 2 other kinds), tune alpha and margin on TUNE (same cells), evaluate on
the held-out kind's 3 EVAL cells. Reports capture_R (vs den) and capture of CBF, plus clean harm of the held-out fit.
Writes runs/d1c_loko_check.json.
"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sel as S  # noqa: E402


class SharedVar(S.Shared):
    def __init__(self, alpha, margin, use_f1=True, use_sep=True, use_mat=True):
        super().__init__(alpha, margin); self.uf, self.us, self.um = use_f1, use_sep, use_mat

    def rows(self, Fe, fit=False):
        f1, sep, mat = Fe[:, :27], Fe[:, 27:34], Fe[:, 34:41]
        if fit: self.s1 = S.Std().fit(f1)
        z1 = self.s1(f1)
        G_ = []
        for a in range(1, 7):
            cols = []
            if self.us: cols += [sep[:, a], sep[:, a] - sep[:, 0]]
            if self.um: cols += [mat[:, a], mat[:, a] - mat[:, 0]]
            G_.append(np.stack(cols, 1))
        Gall = np.concatenate(G_, 0)
        if fit: self.sg = S.Std().fit(Gall)
        X = []
        for g in G_:
            zg = self.sg(g)
            parts = [zg]
            if self.uf: parts = [z1, zg, (z1[:, :, None] * zg[:, None, :]).reshape(len(z1), -1)]
            X.append(np.concatenate(parts, 1))
        return X


VARS = {"full": (1, 1, 1), "sep": (1, 1, 0), "match": (1, 0, 1), "sep0": (0, 1, 0), "match0": (0, 0, 1)}


def fit_tuned_var(cfg, Ftr, Etr, Ftu, Etu):
    best = None
    for al in S.ALPHAS:
        mdl = SharedVar(al, 0.0, *map(bool, cfg)).fit(Ftr, Etr)
        for m in S.MARGINS:
            mdl.margin = m
            r = S.regret_rows(Etu, mdl.choose(Ftu))
            if best is None or r < best[0] - 1e-12: best = (r, al, m)
    return SharedVar(best[1], best[2], *map(bool, cfg)).fit(Ftr, Etr), {"alpha": best[1], "margin": best[2]}


def main():
    P = S.paths(False)
    per = torch.load(P["g0bperep"], weights_only=False)
    tune = torch.load(P["tune"], weights_only=False); ev = torch.load(P["eval"], weights_only=False)
    fe = torch.load(P["feats"], weights_only=False)
    ntr = len(fe["G0B_classes"])
    Etr3 = S.errs_of({"err": per["err"]["both"]}, S.CELLS10, ntr)
    Etu3 = S.errs_of(tune, S.CELLS10)
    Eev3 = S.errs_of(ev, S.CELLS13); Lev3 = S.loo_of(ev, S.CELLS10)
    cidx = {c: i for i, c in enumerate(S.CELLS13)}
    out = {}
    for kd in S.SEEN_KINDS:
        tr_cells = ["clean"] + [c for c in S.SEEN if not c.startswith(kd + ":")]
        held = [c for c in S.SEEN if c.startswith(kd + ":")]
        Ftr, Etr = S.flat(fe["G0B"], Etr3[:, [S.CELLS10.index(c) for c in tr_cells]], tr_cells)
        Ftu, Etu = S.flat(fe["TUNE"], Etu3[:, [S.CELLS10.index(c) for c in tr_cells]], tr_cells)
        hi = [cidx[c] for c in held]
        icl = Eev3[:, hi, 0].mean(0)
        den = np.take_along_axis(Eev3[:, hi, :7], Lev3[:, [S.CELLS10.index(c) for c in held]].argmin(2)[..., None], 2)[..., 0].mean(0)
        cbf = Eev3[:, hi, :7].mean(0).min(1)
        out[kd] = {"den_gain": float((icl - den).sum()), "cbf_gain": float((icl - cbf).sum())}
        for name, cfg in VARS.items():
            mdl, tuned = fit_tuned_var(cfg, Ftr, Etr, Ftu, Etu)
            pk = np.stack([mdl.choose(fe["EVAL"][c].numpy().astype(np.float64)) for c in held], 1)
            e = np.take_along_axis(Eev3[:, hi, :7], pk[..., None], 2)[..., 0].mean(0)
            pc = mdl.choose(fe["EVAL"]["clean"].numpy().astype(np.float64))
            clean_ratio = float(Eev3[np.arange(len(pc)), cidx["clean"], pc].mean() / Eev3[:, cidx["clean"], 0].mean())
            out[kd][name] = {"capture_R": float((icl - e).sum() / (icl - den).sum()),
                             "capture_CBF": float((icl - e).sum() / (icl - cbf).sum()),
                             "clean_ratio": clean_ratio, **tuned}
    json.dump(out, open(os.path.join(HERE, "runs", "d1c_loko_check.json"), "w"), indent=1)
    print("held-out kind | variant: capture_R (vs den), capture of CBF, clean err ratio")
    for kd, v in out.items():
        print(kd, "den gain %.3f cbf gain %.3f" % (v["den_gain"], v["cbf_gain"]))
        for name in VARS:
            r = v[name]; print("   %-6s capR %+.2f  capCBF %+.2f  clean %.3f  (alpha %g, m %g)" %
                               (name, r["capture_R"], r["capture_CBF"], r["clean_ratio"], r["alpha"], r["margin"]))


if __name__ == "__main__":
    main()
