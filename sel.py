"""D1-A selector stage (PLAN_D1A_SEL.md is the spec; do not edit it once frozen). Re-uses g0b.py (frozen G0b code) as a
module for data, shifts, quantisation, restorations, SegGPT and the den LOO.

usage (from experiments/ps1_ptu):  python explore/d1/sel.py --part checks|bench|tune|eval|feats|analyze [--smoke]
  checks   re-use check vs g0b_perep, G0b checks re-run, feature determinism + query-mask independence, class disjointness
  bench    feature GPU-ms vs icl GPU-ms on 64 EVAL episodes (noise:0.28, batch 1); fails if features > 0.2x icl
  tune     SEL_TUNE outcomes (perm 510-589): 7 cheap actions (+flip), 10 cells, no LOO
  eval     EVAL outcomes (perm 590-889): 7 cheap actions + flip, 13 cells, den LOO on clean + 9 seen
  feats    F1/F2d features for TRAIN (G0B block), SEL_TUNE and EVAL, every cell
  analyze  fit, tune, PLAN section 6 rules, reported items (CPU)                          -> sel.json, sel_summary.md
"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g0b as G  # noqa: E402

PLAN = os.path.join(HERE, "PLAN_D1A_SEL.md")
CHEAP = G.CHEAP
ACTS = G.ACTS                                  # CHEAP + tta_flip
G.BLOCKS["TUNE"] = (510, 590, 4)
G.BLOCKS["EVAL"] = (590, 890, 5)
OFFSET = {"G0B": 0, "TUNE": 10000, "EVAL": 20000}   # ep_idx offsets (noise seeds); G0B uses g0b's own (0)
SEV = json.load(open(os.path.join(HERE, "runs", "g0b_severity.json")))
SEEN_KINDS = ["dark", "haze", "noise"]
SEEN = [G.cell_key(k, SEV["kinds"][k][j]) for k in SEEN_KINDS for j in ("1", "2", "3")]
BLUR = [G.cell_key("blur", SEV["kinds"]["blur"][j]) for j in ("1", "2", "3")]
CELLS10 = ["clean"] + SEEN
CELLS13 = CELLS10 + BLUR
ALPHAS, MARGINS = [0.1, 1.0, 10.0, 100.0], [0.0, 0.005, 0.01, 0.02]
BUDGET = 1.2


def paths(smoke):
    runs = os.path.join(HERE, "runs", "smoke_sel") if smoke else os.path.join(HERE, "runs")
    os.makedirs(runs, exist_ok=True)
    return dict(runs=runs, chunks=os.path.join(runs, "sel_chunks"), checks=os.path.join(runs, "sel_checks.json"),
                g0bchecks=os.path.join(runs, "sel_g0b_checks.json"), bench=os.path.join(runs, "sel_bench.json"),
                tune=os.path.join(runs, "sel_tune.pt"), eval=os.path.join(runs, "sel_eval.pt"),
                feats=os.path.join(runs, "sel_feats.pt"), out=os.path.join(runs, "sel.json"),
                md=os.path.join(runs, "sel_summary.md"), freeze=os.path.join(HERE, "runs", "sel_freeze.txt"),
                g0bperep=os.path.join(HERE, "runs", "g0b_perep.pt"), g0bjson=os.path.join(HERE, "runs", "g0b.json"))


def log(*a):
    print(time.strftime("[%F %T]"), *a, flush=True)


def check_freeze(args, P):
    if args.smoke: return
    h = hashlib.sha256(open(PLAN, "rb").read()).hexdigest()
    assert os.path.exists(P["freeze"]), "runs/sel_freeze.txt missing: freeze before outcome runs"
    have = open(P["freeze"]).read().split()[0]
    assert have == h, "PLAN_D1A_SEL.md differs from runs/sel_freeze.txt (%s vs %s)" % (have, h)


def episodes(fss, block, args):
    eps = G.make_episodes(fss, block)
    if args.smoke: eps = eps[:(16 if block == "G0B" else args.smoke_eps)]
    return eps


# ------------------------------------------------------------------------------------------------ features (no query mask)
LAPK = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)
STAT_NAMES = ["lum_mean", "lum_std", "frac_lo", "frac_hi", "noise_mad", "hf_frac", "darkch_mean", "sat_mean", "levels"]


def lum(x):
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def img_stats(x):
    """x (N,3,H,W) in [0,1] -> (N,9) float64-safe float32 stats."""
    L = lum(x)
    mean, std = L.mean((1, 2)), L.std((1, 2))
    lo, hi = (L < .05).float().mean((1, 2)), (L > .95).float().mean((1, 2))
    gl = (x[:, 1] * 255).round().long().clamp(0, 255)
    lev = (torch.zeros(len(x), 256, device=x.device).scatter_(1, gl.flatten(1), 1.0) > 0).sum(1).float() / 256
    xh = F.avg_pool2d(x, 2); Lh = lum(xh)                                   # noise / spectrum / dark channel at 224 px
    N, _, H, W = xh.shape
    lap = F.conv2d(Lh[:, None], LAPK.to(x.device), padding=1)[:, 0, 1:-1, 1:-1].flatten(1)
    med = lap.median(1, keepdim=True)[0]
    mad = (lap - med).abs().median(1)[0] * 1.4826
    Fq = torch.fft.rfft2(Lh - Lh.mean((1, 2)).view(-1, 1, 1))
    Pw = Fq.real ** 2 + Fq.imag ** 2
    fy = torch.fft.fftfreq(H, device=x.device).abs().view(-1, 1); fx = torch.fft.rfftfreq(W, device=x.device).view(1, -1)
    hfm = ((fy ** 2 + fx ** 2).sqrt() > 0.25).float()
    hf = (Pw * hfm).sum((1, 2)) / (Pw.sum((1, 2)) + 1e-8)
    dch = (-F.max_pool2d(-xh.min(1, keepdim=True)[0], 7, 1, 3)).mean((1, 2, 3))
    mx, mn = xh.max(1)[0], xh.min(1)[0]
    sat = ((mx - mn) / (mx + 1e-3)).mean((1, 2))
    return torch.stack([mean, std, lo, hi, mad, hf, dch, sat, lev], 1)


def raw_stats(X):
    E = X.shape[0]
    return img_stats(X.reshape(-1, *X.shape[2:])).view(E, 4, -1)


def f1_from(st):
    d, q = st[:, :3].mean(1), st[:, 3]
    return torch.cat([d, q, q - d], 1)


def f1_feats(X):
    """X (E,4,3,H,W) shifted+quantised. -> (E,27): demo-mean stats, query stats, query - demo."""
    return f1_from(raw_stats(X))


def fisher(P, Pm):
    """P (E,3,3,H,W) demo images fed as prompts, Pm (E,3,H,W) bool masks -> (E,) mean over demos of sum_c Fisher ratio."""
    w = Pm.float().unsqueeze(2)                                       # E 3 1 H W
    nf, nb = w.sum((3, 4)), (1 - w).sum((3, 4))                       # E 3 1
    mf = (P * w).sum((3, 4)) / nf.clamp_min(1); mb = (P * (1 - w)).sum((3, 4)) / nb.clamp_min(1)
    vf = ((P - mf[..., None, None]) ** 2 * w).sum((3, 4)) / nf.clamp_min(1)
    vb = ((P - mb[..., None, None]) ** 2 * (1 - w)).sum((3, 4)) / nb.clamp_min(1)
    r = ((mf - mb) ** 2 / (vf + vb + 1e-4)).sum(2)                    # E 3
    ok = ((nf > 0) & (nb > 0)).squeeze(2).float()
    return (r * ok).mean(1)


def f2d_feats(X, M, st_raw=None):
    """Per cheap action a: [sep_a (demo-mask Fisher ratio on the demos fed as prompts), match_a (scale-free query-vs-demo
    stats distance after a's preprocessing)]. Uses demo masks M[:, :3] only. -> (E,14): 7 sep then 7 match.
    Each restoration is applied once to all 4 images (per-image ops, identical to g0b.action_inputs) and shared by r_/m_."""
    E = X.shape[0]
    Dm = M[:, :3]
    st = {"raw": st_raw if st_raw is not None else raw_stats(X)}
    imgs = {"raw": X}
    for nm in ("gamma", "dehaze", "smooth"):
        imgs[nm] = G.restore(nm, X)
        st[nm] = raw_stats(imgs[nm])
    fis = {k: fisher(v[:, :3], Dm) for k, v in imgs.items()}
    def dist(sq, sd): return ((sq - sd).abs() / (sq.abs() + sd.abs() + 1e-3)).sum(1)
    sep, match = [], []
    for a in CHEAP:
        if a == "icl": dk, qk = "raw", "raw"
        elif a.startswith("r_"): dk, qk = "raw", a[2:]
        else: dk, qk = a[2:], a[2:]
        sep.append(fis[dk])
        match.append(dist(st[qk][:, 3], st[dk][:, :3].mean(1)))
    return torch.cat([torch.stack(sep, 1), torch.stack(match, 1)], 1)


def all_feats(X, M):
    st = raw_stats(X)
    return torch.cat([f1_from(st), f2d_feats(X, M, st)], 1)            # E x 41


# ------------------------------------------------------------------------------------------------ parts
def part_checks(args, P):
    dev = "cuda"
    out = {}
    fss = G.FSS()
    # class disjointness
    perm = np.random.RandomState(G.SEED_PERM).permutation(1000)
    blocks = {b: set(int(c) for c in perm[a:z]) for b, (a, z, _) in G.BLOCKS.items()}
    names = list(blocks)
    out["blocks_disjoint"] = bool(all(not (blocks[x] & blocks[y]) for i, x in enumerate(names) for y in names[i + 1:]))
    out["blocks"] = {b: [a, z] for b, (a, z, _) in G.BLOCKS.items()}
    # G0b checks re-run (quantisation, equivalence, LOO indexing, data)
    ns = argparse.Namespace(smoke=args.smoke, max_items=args.max_items)
    rc = G.part_checks(ns, {"checks": P["g0bchecks"]})
    out["g0b_checks_ok"] = bool(rc == 0)
    # re-use check: recompute G0b errors for 16 TRAIN episodes x 2 cells
    model = G.load_model(dev); pred_fn = G.make_pred_fn(model, True, args.max_items)
    per = torch.load(P["g0bperep"], weights_only=False)
    eps = G.make_episodes(fss, "G0B")[:16]
    assert [c for c, _ in eps] == per["classes"][:16], "G0B episode classes differ from g0b_perep"
    diffs = {}
    for ck in ("clean", SEEN[1]):
        kind, val = G.key_parse(ck)
        errs = {a: [] for a in CHEAP}
        for b0 in range(0, 16, 4):
            X, M = G.load_batch(fss, eps[b0:b0 + 4], dev)
            Xs = G.apply_shift(X, list(range(b0, b0 + 4)), kind, val, "both")
            e, _ = G.compute_batch(pred_fn, Xs, M, do_loo=False, actions=CHEAP, with_flip=False)
            for a in CHEAP: errs[a].append(e[a].cpu())
        d = torch.stack([(torch.cat(errs[a]) - per["err"]["both"][ck][a][:16]).abs() for a in CHEAP])
        diffs[ck] = {"mean_abs": float(d.mean()), "max_abs": float(d.max())}
    out["reuse"] = diffs
    out["reuse_ok"] = bool(all(v["mean_abs"] <= .01 for v in diffs.values()))
    # features: determinism + query-mask independence
    X, M = G.load_batch(fss, eps[:4], dev)
    Xs = G.apply_shift(X, list(range(4)), "haze", SEV["kinds"]["haze"]["2"], "both")
    f1 = all_feats(Xs, M); f2 = all_feats(Xs, M)
    M2 = M.clone(); M2[:, 3] = M[:, 3].flip(0) | ~M[:, 3]
    f3 = all_feats(Xs, M2)
    out["feat_deterministic"] = bool(torch.equal(f1, f2))
    out["feat_query_mask_independent"] = bool(torch.equal(f1, f3))
    out["feat_finite"] = bool(torch.isfinite(f1).all())
    out["ok"] = bool(out["blocks_disjoint"] and out["g0b_checks_ok"] and out["reuse_ok"] and out["feat_deterministic"]
                     and out["feat_query_mask_independent"] and out["feat_finite"])
    G.json_atomic(out, P["checks"]); log("checks", json.dumps(out)[:600])
    return 0 if out["ok"] else 2


@torch.no_grad()
def part_bench(args, P):
    dev = "cuda"
    fss = G.FSS(); model = G.load_model(dev); pred_fn = G.make_pred_fn(model, True, args.max_items)
    eps = G.make_episodes(fss, "EVAL")[:(8 if args.smoke else 64)]
    kind, val = G.key_parse(SEEN[7])
    sync = torch.cuda.synchronize
    t = {"icl": [], "f1": [], "f2d": []}
    for i in range(len(eps) + 3):
        j = i % len(eps)
        X, M = G.load_batch(fss, eps[j:j + 1], dev)
        Xs = G.apply_shift(X, [OFFSET["EVAL"] + j], kind, val, "both")
        sync(); t0 = time.perf_counter(); pred_fn(Xs[:, :3], M[:, :3], Xs[:, 3]); sync(); t1 = time.perf_counter()
        st = raw_stats(Xs); f1_from(st); sync(); t2 = time.perf_counter()
        f2d_feats(Xs, M, st); sync(); t3 = time.perf_counter()
        if i >= 3:
            t["icl"].append(1e3 * (t1 - t0)); t["f1"].append(1e3 * (t2 - t1)); t["f2d"].append(1e3 * (t3 - t2))
    # CPU cost of the features (reported only)
    Xc, Mc = Xs.cpu(), M.cpu()
    c0 = time.process_time(); [all_feats(Xc, Mc) for _ in range(3)]; cpu_ms = 1e3 * (time.process_time() - c0) / 3
    r = {k: float(np.mean(v)) for k, v in t.items()}
    r.update({"n": len(eps), "cell": SEEN[7], "f1_over_icl": r["f1"] / r["icl"], "f1f2d_over_icl": (r["f1"] + r["f2d"]) / r["icl"],
              "cpu_feats_ms_1ep": cpu_ms})
    r["ok"] = bool(r["f1f2d_over_icl"] <= BUDGET - 1.0)
    G.json_atomic(r, P["bench"]); log("bench", r)
    return 0 if r["ok"] else 2


def run_block(args, P, block, cells, loo_cells):
    dev = "cuda"
    check_freeze(args, P)
    fss = G.FSS(); model = G.load_model(dev)
    eps = episodes(fss, block, args)
    err, loo = {}, {}
    for ck in cells:
        kind, val = G.key_parse(ck)
        r = G.run_cell_chunks(fss, model, eps, kind, val, "both", do_loo=(ck in loo_cells), chunk_dir=P["chunks"],
                              tag="sel_" + block.lower(), chunk=args.chunk, ep_batch=args.ep_batch, amp=True,
                              max_items=args.max_items, ep_offset=OFFSET[block])
        err[ck], loo[ck] = r["err"], r["loo"]
    G.save_atomic({"err": err, "loo": loo, "classes": [c for c, _ in eps], "n": len(eps)}, P[block.lower()])
    log(block, "outcomes saved")
    return 0


def part_tune(args, P): return run_block(args, P, "TUNE", CELLS10, [])
def part_eval(args, P): return run_block(args, P, "EVAL", CELLS13, CELLS10)


@torch.no_grad()
def part_feats(args, P):
    dev = "cuda"
    fss = G.FSS()
    out = {}
    for block in ("G0B", "TUNE", "EVAL"):
        eps = episodes(fss, block, args)
        out[block] = {}
        for ck in CELLS13:
            kind, val = G.key_parse(ck)
            fs = []
            for b0 in range(0, len(eps), 8):
                bs = eps[b0:b0 + 8]
                X, M = G.load_batch(fss, bs, dev)
                Xs = G.apply_shift(X, [OFFSET[block] + b0 + i for i in range(len(bs))], kind, val, "both")
                fs.append(all_feats(Xs, M).cpu())
            out[block][ck] = torch.cat(fs)
        out[block + "_classes"] = [c for c, _ in eps]
        log("feats", block, len(eps))
    G.save_atomic(out, P["feats"])
    return 0


# ------------------------------------------------------------------------------------------------ analysis (CPU)
def errs_of(store, cells, n=None):
    """-> (n, C, 8) errors over ACTS (CHEAP + tta_flip where present, else nan)."""
    A = []
    for c in cells:
        cols = []
        for a in ACTS:
            v = store["err"][c].get(a) if isinstance(store["err"][c], dict) else None
            cols.append(v.numpy().astype(np.float64) if v is not None else None)
        nn_ = len(next(x for x in cols if x is not None))
        cols = [x if x is not None else np.full(nn_, np.nan) for x in cols]
        A.append(np.stack(cols, 1))
    E = np.stack(A, 1)
    return E[:n] if n else E


def loo_of(store, cells, n=None):
    L = np.stack([np.stack([store["loo"][c][a].numpy().astype(np.float64).mean(1) for a in CHEAP], 1) for c in cells], 1)
    return L[:n] if n else L


def design(Fe, kind):
    """Fe (N,41) raw features -> design columns for a selector kind (before standardisation of products)."""
    f1, sep, mat = Fe[:, :27], Fe[:, 27:34], Fe[:, 34:41]
    if kind == "F1": return f1, None
    if kind == "T1": return f1, np.concatenate([sep, mat], 1)
    if kind == "T1sep": return f1, sep
    if kind == "T1match": return f1, mat
    raise ValueError(kind)


class Std:
    def fit(self, X):
        self.m, self.s = X.mean(0), X.std(0); self.s[self.s < 1e-8] = 1.0; return self
    def __call__(self, X): return (X - self.m) / self.s


def prods(Z):
    k = Z.shape[1]
    if k < 2: return np.zeros((Z.shape[0], 0))
    return np.stack([Z[:, i] * Z[:, j] for i in range(k) for j in range(i + 1, k)], 1)


def ridge(X, y, alpha):
    mu, ym = X.mean(0), y.mean(0)
    Xc = X - mu
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, ym - mu @ w


class PerAction:
    """one ridge per action a != icl on y_a = err_a - err_icl (plan section 3)."""
    def __init__(self, kind, alpha, margin, extra=None):
        self.kind, self.alpha, self.margin = kind, alpha, margin
    def feats(self, Fe, Lx=None, fit=False):
        f1, g = design(Fe, "T1" if self.kind == "T3" else self.kind)
        if fit:
            self.s1 = Std().fit(f1); self.sg = Std().fit(g) if g is not None else None
        cols = [self.s1(f1)]
        if g is not None:
            zg = self.sg(g); cols += [zg, prods(zg)]
        if self.kind == "T3":
            lx = np.concatenate([Lx, Lx[:, 1:] - Lx[:, :1]], 1)
            if fit: self.sl = Std().fit(lx)
            cols.append(self.sl(lx))
        X = np.concatenate(cols, 1)
        if fit:
            self.sx = Std().fit(X)
        return self.sx(X)
    def fit(self, Fe, E, Lx=None):
        X = self.feats(Fe, Lx, fit=True)
        Y = E[:, 1:7] - E[:, :1]
        self.W, self.b = ridge(X, Y, self.alpha)
        self.coef_names = None
        return self
    def predict(self, Fe, Lx=None):
        return self.feats(Fe, Lx) @ self.W + self.b                    # N x 6 (actions 1..6)
    def choose(self, Fe, Lx=None):
        yh = self.predict(Fe, Lx)
        j = yh.argmin(1)
        return np.where(yh[np.arange(len(j)), j] < -self.margin, j + 1, 0)


class Shared:
    """S-T1sh: one ridge over (episode, action) rows; features F1, the action's own F2d, F1 x those (no action identity)."""
    def __init__(self, alpha, margin): self.alpha, self.margin = alpha, margin
    def rows(self, Fe, fit=False):
        f1, sep, mat = Fe[:, :27], Fe[:, 27:34], Fe[:, 34:41]
        if fit: self.s1 = Std().fit(f1)
        z1 = self.s1(f1)
        G_ = []
        for a in range(1, 7):
            g = np.stack([sep[:, a], mat[:, a], sep[:, a] - sep[:, 0], mat[:, a] - mat[:, 0]], 1)
            G_.append(g)
        Gall = np.concatenate(G_, 0)
        if fit: self.sg = Std().fit(Gall)
        X = []
        for g in G_:
            zg = self.sg(g)
            X.append(np.concatenate([z1, zg, (z1[:, :, None] * zg[:, None, :]).reshape(len(z1), -1)], 1))
        return X                                                        # list of 6 (N, d)
    def fit(self, Fe, E, Lx=None):
        X = self.rows(Fe, fit=True)
        Xa = np.concatenate(X, 0); ya = np.concatenate([E[:, a] - E[:, 0] for a in range(1, 7)], 0)
        self.sx = Std().fit(Xa)
        self.w, self.b = ridge(self.sx(Xa), ya[:, None], self.alpha)
        return self
    def predict(self, Fe, Lx=None):
        X = self.rows(Fe)
        return np.stack([(self.sx(x) @ self.w + self.b)[:, 0] for x in X], 1)
    def choose(self, Fe, Lx=None):
        yh = self.predict(Fe); j = yh.argmin(1)
        return np.where(yh[np.arange(len(j)), j] < -self.margin, j + 1, 0)


I_LUM, I_DCH, I_NOI = 9 + 0, 9 + 6, 9 + 4      # query stats in F1


class HKind:
    A = {"dark": CHEAP.index("m_gamma"), "haze": CHEAP.index("m_dehaze"), "noise": CHEAP.index("r_smooth")}
    def __init__(self, drop=None): self.t = [-np.inf, np.inf, np.inf]; self.drop = drop
    def choose(self, Fe, Lx=None):
        n = len(Fe); c = np.zeros(n, int)
        lum_, dch, noi = Fe[:, I_LUM], Fe[:, I_DCH], Fe[:, I_NOI]
        rules = [("dark", lum_ < self.t[0]), ("haze", dch > self.t[1]), ("noise", noi > self.t[2])]
        done = np.zeros(n, bool)
        for k, m in rules:
            if k == self.drop: continue
            take = m & ~done; c[take] = self.A[k]; done |= m
        return c
    def tune(self, Fe, E):
        qs = np.linspace(0, 1, 41)
        for i, (idx, sign) in enumerate([(I_LUM, -1), (I_DCH, 1), (I_NOI, 1)]):
            if self.drop == ["dark", "haze", "noise"][i]: continue
            vals = np.quantile(Fe[:, idx], qs)
            cands = ([-np.inf] if sign < 0 else [np.inf]) + list(vals)
            best = None
            for v in cands:
                self.t[i] = v
                r = regret_rows(E, self.choose(Fe))
                if best is None or r < best[0] - 1e-12: best = (r, v)
            self.t[i] = best[1]
        return self


def regret_rows(E, sel):
    """E (N,8) rows pooled over cells; pooled regret (mean err(sel) - mean err(oracle)) / mean err(icl)."""
    e = E[np.arange(len(sel)), sel]
    return (e.mean() - E[:, :7].min(1).mean()) / E[:, 0].mean()


def flat(Fd, store_E, cells):
    """features dict {cell: (n,41)} + E (n,C,8) -> rows (n*C, 41), (n*C, 8) in cell-major order."""
    Fe = np.concatenate([Fd[c].numpy().astype(np.float64) for c in cells], 0)
    E = np.concatenate([store_E[:, i] for i in range(len(cells))], 0)
    return Fe, E


def fit_tuned(kind, Ftr, Etr, Ftu, Etu, Ltr=None):
    if kind == "H": return HKind().tune(Ftu, Etu), {}
    best = None
    for al in ALPHAS:
        mdl = (Shared(al, 0.0) if kind == "T1sh" else PerAction(kind, al, 0.0)).fit(Ftr, Etr, Ltr)
        for m in MARGINS:
            mdl.margin = m
            r = regret_rows(Etu, mdl.choose(Ftu))
            if best is None or r < best[0] - 1e-12: best = (r, al, m)
    mdl = (Shared(best[1], best[2]) if kind == "T1sh" else PerAction(kind, best[1], best[2])).fit(Ftr, Etr, Ltr)
    return mdl, {"alpha": best[1], "margin": best[2], "tune_regret": best[0]}


def boot_W(n, B, seed):
    rng = np.random.RandomState(seed)
    W = np.zeros((B + 1, n)); W[0] = 1.0 / n
    for b in range(B): W[b + 1] = np.bincount(rng.randint(0, n, n), minlength=n) / n
    return W


def ci(x):
    return [float(x[0]), float(np.nanpercentile(x[1:], 2.5)), float(np.nanpercentile(x[1:], 97.5))]


def hull_at(points, c):
    """points [(cost, err (B+1,))]; lower convex hull value at cost c (policies with cost <= c, or mixtures straddling c)."""
    best = None
    for ci_, ei in points:
        if ci_ <= c + 1e-12:
            best = ei if best is None else np.minimum(best, ei)
            for cj, ej in points:
                if cj > c:
                    t = (c - ci_) / (cj - ci_)
                    v = (1 - t) * ei + t * ej
                    best = np.minimum(best, v)
    return best


def part_analyze(args, P):
    B = args.boot
    per = torch.load(P["g0bperep"], weights_only=False)
    tune = torch.load(P["tune"], weights_only=False); ev = torch.load(P["eval"], weights_only=False)
    fe = torch.load(P["feats"], weights_only=False)
    ntr = len(fe["G0B_classes"])
    assert fe["G0B_classes"] == per["classes"][:ntr] and fe["EVAL_classes"] == ev["classes"] and fe["TUNE_classes"] == tune["classes"]
    Etr3 = errs_of(per["err"] and {"err": per["err"]["both"]}, CELLS10, ntr)
    Ltr3 = loo_of({"loo": per["loo"]["both"]}, CELLS10, ntr)
    Etu3 = errs_of(tune, CELLS10)
    Eev3 = errs_of(ev, CELLS13)
    Lev3 = loo_of(ev, CELLS10)
    bench = json.load(open(P["bench"]))
    g0bj = json.load(open(P["g0bjson"])) if os.path.exists(P["g0bjson"]) else {"cost": {"den_over_icl_measured": 16.3}}
    den_cost = float(g0bj["cost"]["den_over_icl_measured"])
    cost = {"F1": 1 + bench["f1_over_icl"], "H": 1 + bench["f1_over_icl"], "T1": 1 + bench["f1f2d_over_icl"],
            "T1sep": 1 + bench["f1f2d_over_icl"], "T1match": 1 + bench["f1f2d_over_icl"], "T1sh": 1 + bench["f1f2d_over_icl"],
            "T3": den_cost + bench["f1f2d_over_icl"], "den": den_cost}

    def rows(block_feats, E3, cells):
        return flat(block_feats, E3, cells)

    Ftr, Etr = rows(fe["G0B"], Etr3, CELLS10)
    Ltr = np.concatenate([Ltr3[:, i] for i in range(len(CELLS10))], 0)
    Ftu, Etu = rows(fe["TUNE"], Etu3, CELLS10)
    nev = Eev3.shape[0]

    def select_eval(mdl, cells, kind=None):
        """-> picks (nev, len(cells)) cheap-action indices on EVAL."""
        out = []
        for c in cells:
            Fx = fe["EVAL"][c].numpy().astype(np.float64)
            Lx = Lev3[:, CELLS10.index(c)] if (kind == "T3" and c in CELLS10) else None
            if kind == "T3" and Lx is None: out.append(np.full(nev, -1)); continue
            out.append(mdl.choose(Fx, Lx))
        return np.stack(out, 1)

    models, tuned = {}, {}
    for k in ("T1", "F1", "H", "T1sep", "T1match", "T1sh"):
        models[k], tuned[k] = fit_tuned(k, Ftr, Etr, Ftu, Etu)
    models["T3"] = PerAction("T3", 1.0, 0.0).fit(Ftr, Etr, Ltr); tuned["T3"] = {"alpha": 1.0, "margin": 0.0}
    picks = {k: select_eval(m, CELLS13, k) for k, m in models.items()}
    picks["den"] = np.concatenate([Lev3.argmin(2), np.full((nev, len(BLUR)), -1)], 1)
    for i, a in enumerate(ACTS): picks["always_" + a] = np.full((nev, len(CELLS13)), i)
    cost.update({"always_" + a: 1.0 for a in CHEAP}); cost["always_tta_flip"] = 2.0

    W = boot_W(nev, B, 31)
    cidx = {c: i for i, c in enumerate(CELLS13)}
    S = [cidx[c] for c in SEEN]

    def err_ep(pk, cols=None):
        """per-episode err (nev, len(cols)); cols = EVAL cell indices (default all 13); nan where pick == -1 (n/a)."""
        Ex = Eev3 if cols is None else Eev3[:, cols]
        e = np.take_along_axis(Ex, np.where(pk < 0, 0, pk)[..., None], 2)[..., 0]
        return np.where(pk < 0, np.nan, e)

    def cellmeans(e):
        if np.isnan(e).all(): return None
        r = np.einsum("bn,nc->bc", W, np.nan_to_num(e))
        r[:, np.isnan(e).any(0)] = np.nan                               # n/a cells (e.g. den / T3 on blur)
        return r

    icl = cellmeans(Eev3[..., 0])
    orc = cellmeans(Eev3[..., :7].min(2))
    Mact = np.einsum("bn,nca->bca", W, Eev3[..., :7])                   # B+1 x 13 x 7
    cbf = Mact.min(2)
    pooled_act = Mact[:, S].mean(1)                                    # B+1 x 7
    bfa = pooled_act.min(1); bfa_a = pooled_act.argmin(1)
    cm = {k: cellmeans(err_ep(p)) for k, p in picks.items()}
    den = cm["den"]
    pool = lambda m: m[:, S].mean(1)
    g_den = icl[:, S] - den[:, S]
    elig = [c for j, c in enumerate(SEEN) if g_den[0, j] >= .05 * icl[0, S[j]] and np.percentile(-g_den[1:, j], 97.5) < 0]
    flip_m = cellmeans(Eev3[..., 7])
    hull_pts = [(1.0, pooled_act[:, a]) for a in range(7)] + [(2.0, pool(flip_m)), (den_cost, pool(den))]

    def s1(k):
        m = cm[k]
        capR = (icl[:, S] - m[:, S]) / np.where(np.abs(g_den) > 1e-12, g_den, np.nan)
        pc = {c: float(capR[0, j]) for j, c in enumerate(SEEN)}
        e_ok = [pc[c] >= .60 for c in elig]
        c1 = None if len(elig) < 6 else bool(sum(e_ok) >= 2 / 3 * len(elig))
        pooled_capR = ((icl[:, S] - m[:, S]).sum(1)) / g_den.sum(1)
        pooled_capO = ((icl[:, S] - m[:, S]).sum(1)) / ((icl[:, S] - orc[:, S]).sum(1))
        c2, c3 = bool(pooled_capR[0] >= .60), bool(pooled_capO[0] >= .35)
        harm_cells = [c for c in SEEN if c not in elig] + ["clean"] + BLUR
        harm, fails = {}, []
        for c in harm_cells:
            j = cidx[c]
            if m is None or np.isnan(Eev3[0, j, 0]): continue
            ratio = m[:, j] / icl[:, j]
            ok = bool(ratio[0] <= 1.02 and np.percentile(ratio[1:], 97.5) <= 1.10)
            harm[c] = [float(ratio[0]), float(np.percentile(ratio[1:], 97.5)), ok]
            if not ok: fails.append(c)
        c4 = len(fails) == 0
        c4_blur_only = bool(fails and all(c in BLUR for c in fails))
        c5 = bool(cost[k] <= BUDGET)
        holds = bool((c1 is None or c1) and c2 and c3 and (c4 or c4_blur_only) and c5)
        return {"capture_R_cell": pc, "c1": c1, "n_elig": len(elig), "pooled_capture_R": ci(pooled_capR),
                "pooled_capture_O": ci(pooled_capO), "c2": c2, "c3": c3, "harm": harm, "c4": c4, "c4_fail_cells": fails,
                "c4_blur_only_fail": c4_blur_only, "cost": cost[k], "c5": c5, "holds": holds,
                "qualifier": "holds on trained shift kinds only" if (holds and c4_blur_only) else None}

    def s2(k):
        m = pool(cm[k]); h = hull_at(hull_pts, cost[k])
        d = m - h
        return {"err": ci(m), "hull": ci(h), "diff": ci(d), "holds": bool(np.percentile(d[1:], 97.5) < 0)}

    def regret(k):
        return (pool(cm[k]) - pool(orc)) / pool(icl)

    res = {"elig_cells": elig, "tuned": tuned, "cost": cost, "bench": bench}
    sel_names = ["T1", "F1", "H"]
    res["S1"] = {k: s1(k) for k in sel_names + ["T1sep", "T1match", "T1sh"]}
    res["S2"] = {k: s2(k) for k in sel_names + ["T1sep", "T1match", "T1sh"]}
    sanity = {("always_" + a): s1("always_" + a) for a in ACTS}
    res["sanity"] = {k: v["holds"] for k, v in sanity.items()}
    uninformative = any(res["sanity"].values())
    res["S1_uninformative"] = uninformative
    rg = {k: regret(k) for k in list(cm) if cm[k] is not None and k != "T3"}
    rg["T3"] = regret("T3"); rg["den"] = regret("den")
    res["regret"] = {k: ci(v) for k, v in rg.items()}
    # S3a
    best_l = "T1" if rg["T1"][0] <= rg["F1"][0] else "F1"
    dH = rg[best_l] - rg["H"]
    res["S3a"] = {"best_learned": best_l, "diff": ci(dH),
                  "holds": bool(rg[best_l][0] <= .9 * rg["H"][0] and np.percentile(dH[1:], 97.5) < 0)}
    s3a_F1 = bool(rg["F1"][0] <= .9 * rg["H"][0] and np.percentile((rg["F1"] - rg["H"])[1:], 97.5) < 0)

    def s3d_a(k):
        d = rg[k] - rg["F1"]
        return {"diff": ci(d), "holds": bool(rg[k][0] <= .9 * rg["F1"][0] and np.percentile(d[1:], 97.5) < 0)}
    a_ = s3d_a("T1")
    dT = pool(cm["T1"]) - pool(cbf)
    den_beats_cbf = bool(pool(den)[0] < pool(cbf)[0])
    rec = (pool(cbf) - pool(cm["T1"])) / (pool(cbf) - pool(den)) if den_beats_cbf else None
    b_first = bool(np.percentile(dT[1:], 97.5) < 0)
    b_ = {"T1_minus_CBF": ci(dT), "den_beats_CBF": den_beats_cbf, "recover_of_den_over_CBF": (float(rec[0]) if rec is not None else None),
          "holds": bool(b_first and (rec is None or rec[0] >= .5))}
    gap = lambda m: float(((pool(cbf) - pool(m)) / (pool(cbf) - pool(orc)))[0])
    res["S3d"] = {"a": a_, "b": b_, "holds": bool(a_["holds"] and b_["holds"]), "gap_closed_T1": gap(cm["T1"]), "gap_closed_den": gap(den),
                  "attribution": {"T1sep": s3d_a("T1sep"), "T1match": s3d_a("T1match")}}
    res["S3c"] = {"T3_minus_den": ci(pool(cm["T3"]) - pool(den))}
    # S4
    passes = {k: bool(res["S1"][k]["holds"] and res["S2"][k]["holds"]) for k in sel_names}
    s4 = None
    if passes["H"]: s4 = "H"
    if passes["F1"] and (s4 is None or s3a_F1): s4 = "F1"
    if passes["T1"] and (s4 is None or a_["holds"]): s4 = "T1"
    res["S4"] = {"passes_S1_S2": passes, "S3a_F1_vs_H": s3a_F1, "recommended": s4}
    # leave-one-kind-out
    lok = {}
    for kd in SEEN_KINDS:
        tr_cells = ["clean"] + [c for c in SEEN if not c.startswith(kd + ":")]
        held = [c for c in SEEN if c.startswith(kd + ":")]
        Ftr_k, Etr_k = flat(fe["G0B"], Etr3[:, [CELLS10.index(c) for c in tr_cells]], tr_cells)
        Ftu_k, Etu_k = flat(fe["TUNE"], Etu3[:, [CELLS10.index(c) for c in tr_cells]], tr_cells)
        lok[kd] = {}
        for k in ("T1", "F1", "T1sh", "H"):
            if k == "H":
                mdl = HKind(drop=kd).tune(Ftu_k, Etu_k)
            else:
                mdl, _ = fit_tuned(k, Ftr_k, Etr_k, Ftu_k, Etu_k)
            pk = select_eval(mdl, held)
            hi = [cidx[c] for c in held]
            e = err_ep(pk, hi)
            m_k = np.einsum("bn,nc->bc", W, e)
            cap_k = float(((icl[0, hi] - m_k[0]).sum()) / ((icl[0, hi] - den[0, hi]).sum()))
            cap_all = float(((icl[0, hi] - cm[k][0, hi]).sum()) / ((icl[0, hi] - den[0, hi]).sum()))
            lok[kd][k] = {"capture_R_heldout": cap_k, "capture_R_allkinds": cap_all, "drop": cap_all - cap_k,
                          "void": bool(cap_all - cap_k > .30)}
    res["LOKO"] = lok
    lok_void = bool(s4 is not None and s4 in ("T1", "F1", "H") and any(lok[kd][s4]["void"] for kd in SEEN_KINDS))
    # lock
    dep = bool(s4 is not None and not uninformative)
    pe = bool(dep and s4 == "T1" and res["S3d"]["holds"])
    la = bool(pe and res["S3a"]["holds"])
    ca = bool(la and not lok_void)
    res["lock"] = {"deployable_selector": dep, "per_episode": pe, "learned_adds_value": la, "cause_agnostic": ca,
                   "selector": s4, "wording": ("selection = shift / cell detection" if dep and not pe else None),
                   "loko_void_for_S4": lok_void}
    # reported
    res["pooled_err"] = {k: ci(pool(m)) for k, m in cm.items() if m is not None}
    res["pooled_err"].update({"icl": ci(pool(icl)), "oracle": ci(pool(orc)), "cbf": ci(pool(cbf)), "bfa": ci(bfa)})
    res["bfa_action_point"] = CHEAP[int(bfa_a[0])]
    res["per_cell"] = {c: {**{k: float(cm[k][0, cidx[c]]) for k in ["T1", "F1", "H", "T1sh", "den", "T3"] if cm[k] is not None and not np.isnan(cm[k][0, cidx[c]])},
                           "icl": float(icl[0, cidx[c]]), "oracle": float(orc[0, cidx[c]]), "cbf": float(cbf[0, cidx[c]]),
                           "cbf_action": CHEAP[int(Mact[0, cidx[c]].argmin())]} for c in CELLS13}
    res["pick_frac"] = {k: {c: {a: float((picks[k][:, cidx[c]] == i).mean()) for i, a in enumerate(CHEAP)} for c in CELLS13}
                        for k in ("T1", "F1", "H")}
    # escalation AUROC for T1: score = -min predicted y; label = best cheap beats icl by >= .02
    Fev = np.concatenate([fe["EVAL"][c].numpy().astype(np.float64) for c in CELLS10], 0)
    Eev = np.concatenate([Eev3[:, cidx[c]] for c in CELLS10], 0)
    sc = -models["T1"].predict(Fev).min(1); lab = (Eev[:, 0] - Eev[:, :7].min(1)) >= .02
    order = np.argsort(sc); ranks = np.empty(len(sc)); ranks[order] = np.arange(1, len(sc) + 1)
    npos, nneg = lab.sum(), (~lab).sum()
    res["escalation_auroc_T1"] = float((ranks[lab].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))
    # classifier (reported): multinomial logistic on T1 design, target oracle argmin (ties -> icl)
    try:
        mdl = models["T1"]; Xtr = mdl.feats(Ftr); ytr = Etr[:, :7].argmin(1)
        Xt = torch.tensor(Xtr, dtype=torch.float64); yt = torch.tensor(ytr)
        Wc = torch.zeros(Xt.shape[1], 7, dtype=torch.float64, requires_grad=True); bc = torch.zeros(7, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([Wc, bc], max_iter=500)
        def closure():
            opt.zero_grad(); l = F.cross_entropy(Xt @ Wc + bc, yt) + 1e-3 * (Wc ** 2).sum(); l.backward(); return l
        opt.step(closure)
        pc_ = (torch.tensor(mdl.feats(Fev)) @ Wc + bc).argmax(1).numpy()
        res["classifier_pooled_err_clean_and_seen"] = float(Eev[np.arange(len(pc_)), pc_].mean())
    except Exception as ex:  # reported only
        res["classifier_error"] = str(ex)
    # F2d ridge coefficients (T1), top 10 by |w| summed over actions
    res["n"] = {"train": int(ntr), "tune": int(Etu3.shape[0]), "eval": int(nev)}
    G.json_atomic(res, P["out"]); write_md(res, P["md"])
    log("lock", res["lock"])
    return 0


def write_md(r, path):
    L = ["# D1-A selector stage summary", "", "n: %s. Eligible cells: %s." % (json.dumps(r["n"]), r["elig_cells"]), "",
         "## Lock", "", "```", json.dumps(r["lock"], indent=1), "```", "", "## S1 / S2 (selectors)", ""]
    L += ["| sel | cost | pooled capR | pooled capO | c1 | c4 fails | S1 | S2 diff vs hull | S2 |", "|---|---|---|---|---|---|---|---|---|"]
    for k in r["S1"]:
        a, b = r["S1"][k], r["S2"][k]
        L.append("| %s | %.3f | %.3f [%.3f, %.3f] | %.3f | %s | %s | %s | %.4f [%.4f, %.4f] | %s |" % (
            k, a["cost"], *a["pooled_capture_R"], a["pooled_capture_O"][0], a["c1"], a["c4_fail_cells"], a["holds"], *b["diff"], b["holds"]))
    L += ["", "Sanity (always-actions through S1): %s; uninformative=%s" % (json.dumps(r["sanity"]), r["S1_uninformative"]), "",
          "## S3 / S4", "", "```", json.dumps({k: r[k] for k in ("S3a", "S3d", "S3c", "S4")}, indent=1), "```", "",
          "## Regret (pooled seen)", "", "```", json.dumps(r["regret"], indent=1), "```", "",
          "## Leave-one-kind-out", "", "```", json.dumps(r["LOKO"], indent=1), "```", "", "## Per cell (mean error)", ""]
    ks = ["icl", "T1", "F1", "H", "T1sh", "den", "T3", "cbf", "oracle"]
    L += ["| cell | " + " | ".join(ks) + " | CBF action |", "|" + "---|" * (len(ks) + 2)]
    for c, row in r["per_cell"].items():
        L.append("| %s | " % c + " | ".join(("%.3f" % row[k]) if k in row else "-" for k in ks) + " | %s |" % row["cbf_action"])
    L += ["", "Tuned: %s" % json.dumps(r["tuned"]), "", "Bench: %s" % json.dumps(r["bench"]),
          "", "Escalation AUROC (T1): %.3f" % r["escalation_auroc_T1"]]
    with open(path, "w") as f: f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["checks", "bench", "tune", "eval", "feats", "analyze"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke_eps", type=int, default=6)
    ap.add_argument("--boot", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--ep_batch", type=int, default=4)
    ap.add_argument("--max_items", type=int, default=12)
    ap.add_argument("--mem_gb", type=float, default=16.0)
    args = ap.parse_args()
    if args.boot is None: args.boot = 50 if args.smoke else 2000
    P = paths(args.smoke)
    if args.part != "analyze":
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb * 2 ** 30 / tot))
    torch.backends.cuda.matmul.allow_tf32 = False
    rc = {"checks": part_checks, "bench": part_bench, "tune": part_tune, "eval": part_eval, "feats": part_feats,
          "analyze": part_analyze}[args.part](args, P)
    sys.exit(rc)


if __name__ == "__main__":
    main()
