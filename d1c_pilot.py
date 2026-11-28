"""D1-C Stage 0 pilot (PLAN_D1C_PILOT.md). Imports g0b.py / sel.py / d1c_* modules read-only; writes runs/d1c_pilot/ only.

Parts: checks (smoke-able), fit (CPU: selectors on D1-A data), cal (icl severity calibration), run (outcomes + features),
analyze (gate). --smoke: 2 episodes, tiny grids, runs/d1c_pilot/smoke/.
"""
import argparse, hashlib, io, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g0b as G  # noqa: E402
import sel as S  # noqa: E402
import d1c_loko_check as D  # noqa: E402
import d1c_labelfree as LF  # noqa: E402
import d1c_statsel as ST  # noqa: E402

PLAN = os.path.join(HERE, "PLAN_D1C_PILOT.md")
SEED_NEW = 7203
GRIDS = {"expo": [.5, .35, .25, .18, .12, .08, .05, .03], "lowc": [.5, .35, .25, .18, .12, .08, .05],
         "cast": [.2, .35, .5, .65, .8, .9], "salt": [.02, .05, .1, .15, .2, .3, .4],
         "jpeg": [30, 20, 15, 10, 7, 5, 3, 2], "grad": [.5, .7, .8, .9, .95, .98]}
KINDS = list(GRIDS)
REMEDY = {"expo": "m_gamma", "lowc": "m_loceq", "cast": "m_wb", "salt": "m_median", "jpeg": "m_smooth", "grad": "m_loceq"}
TARGETS = {"mild": .15, "harsh": .30}
CHEAP13 = G.CHEAP + ["r_wb", "r_median", "r_loceq", "m_wb", "m_median", "m_loceq"]


def paths(smoke):
    r = os.path.join(HERE, "runs", "d1c_pilot", "smoke" if smoke else "")
    os.makedirs(os.path.join(r, "chunks"), exist_ok=True)
    return dict(runs=r, chunks=os.path.join(r, "chunks"), fit=os.path.join(r, "fit.pt"), cal=os.path.join(r, "cal.json"),
                out=os.path.join(r, "pilot.json"), md=os.path.join(r, "pilot_summary.md"), checks=os.path.join(r, "checks.json"),
                freeze=os.path.join(HERE, "runs", "d1c_pilot", "freeze.txt"))


def log(*a): print(time.strftime("[%F %T]"), *a, flush=True)


def check_freeze(P, smoke):
    if smoke: return
    assert os.path.exists(P["freeze"]), "not frozen"
    for line in open(P["freeze"]):
        p = line.split()
        if len(p) >= 2 and len(p[0]) == 64:
            h = hashlib.sha256(open(os.path.join(HERE, p[1]), "rb").read()).hexdigest()
            assert h == p[0], "freeze mismatch: " + p[1]


# ------------------------------------------------------------------------------------------------ new restorations
def r_wb(x):
    m = x.mean((2, 3), keepdim=True)
    return (x * m.mean(1, keepdim=True) / m.clamp_min(1e-3)).clamp(0, 1)


def r_median(x):
    N, C, H, W = x.shape
    p = F.pad(x, (1, 1, 1, 1), mode="reflect")
    u = F.unfold(p.reshape(N * C, 1, H + 2, W + 2), 3)                         # NC, 9, HW
    return u.median(1)[0].view(N, C, H, W)


def r_loceq(x):
    L = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
    mu = F.avg_pool2d(F.pad(L, (15,) * 4, mode="reflect"), 31, 1)
    sd = (F.avg_pool2d(F.pad(L * L, (15,) * 4, mode="reflect"), 31, 1) - mu * mu).clamp_min(0).sqrt()
    Lp = (.5 + .25 * (L - mu) / (sd + .02)).clamp(0, 1)
    return (x * Lp / L.clamp_min(.02)).clamp(0, 1)


G.RESTORE.update({"wb": r_wb, "median": r_median, "loceq": r_loceq})       # runtime registration (g0b.py unchanged)


# ------------------------------------------------------------------------------------------------ new shifts
def gen_for(ep, slot, dev):
    g = torch.Generator(device=dev); g.manual_seed(SEED_NEW * 1000003 + int(ep) * 8 + int(slot)); return g


def shift_new(x, kind, val, ep, slot):
    """x (3,H,W) in [0,1] (one image). Never reads a mask."""
    if kind == "expo": return x * val
    if kind == "lowc": return .5 + val * (x - .5)
    if kind == "cast": return x * torch.tensor([1, 1 - val / 2, 1 - val], device=x.device).view(3, 1, 1)
    if kind == "salt":
        g = gen_for(ep, slot, x.device)
        u = torch.rand(x.shape[1:], generator=g, device=x.device); v = torch.rand(x.shape[1:], generator=g, device=x.device)
        hit = u < val
        return torch.where(hit[None], (v < .5).float()[None].expand_as(x), x)
    if kind == "jpeg":
        from torchvision.io import encode_jpeg, decode_jpeg
        u8 = (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
        return decode_jpeg(encode_jpeg(u8, quality=int(val))).float().div(255).to(x.device)
    if kind == "grad":
        g = gen_for(ep, slot, x.device)
        th = float(torch.rand(1, generator=g, device=x.device)) * 2 * math.pi
        H, W = x.shape[1:]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=x.device), torch.linspace(-1, 1, W, device=x.device), indexing="ij")
        t = xx * math.cos(th) + yy * math.sin(th); t = (t - t.min()) / (t.max() - t.min())
        return x * (1 - val * t)[None]
    raise ValueError(kind)


def apply_shift_new(X, ep_idx, kind, val):
    if kind is None: return X
    Y = X.clone()
    for e in range(X.shape[0]):
        for slot in range(4):
            Y[e, slot] = G.q8(shift_new(X[e, slot], kind, val, ep_idx[e], slot).clamp(0, 1))
    G.assert_q8(Y)
    return Y


# ------------------------------------------------------------------------------------------------ features (13 actions)
def feats13(X, M):
    """-> dict sep/lf/match (E,13) and f1 (E,27). Same definitions as sel.f2d_feats / d1c_labelfree, over CHEAP13."""
    E = X.shape[0]
    imgs = {"raw": X}
    for nm in ("gamma", "dehaze", "smooth", "wb", "median", "loceq"):
        imgs[nm] = G.restore(nm, X)
    st = {k: S.raw_stats(v) for k, v in imgs.items()}
    sep = {k: S.fisher(v[:, :3], M[:, :3]) for k, v in imgs.items()}
    lf = {k: LF.kmeans2_fisher_full(v[:, :3].reshape(-1, *v.shape[2:])).view(E, 3).mean(1) for k, v in imgs.items()}
    def dist(sq, sd): return ((sq - sd).abs() / (sq.abs() + sd.abs() + 1e-3)).sum(1)
    out = {"sep": [], "lf": [], "match": []}
    for a in CHEAP13:
        if a == "icl": dk, qk = "raw", "raw"
        elif a.startswith("r_"): dk, qk = "raw", a[2:]
        else: dk, qk = a[2:], a[2:]
        out["sep"].append(sep[dk]); out["lf"].append(lf[dk]); out["match"].append(dist(st[qk][:, 3], st[dk][:, :3].mean(1)))
    r = {k: torch.stack(v, 1).cpu() for k, v in out.items()}
    r["f1"] = S.f1_from(st["raw"]).cpu()
    r["stat"] = ST.stat_deltas(X, CHEAP13, ("gamma", "dehaze", "smooth", "wb", "median", "loceq"))
    return r


# ------------------------------------------------------------------------------------------------ parts
def episodes(fss, part, smoke):
    eps = G.make_episodes(fss, "CAL")
    if smoke: return eps[98:100] if part == "run" else eps[96:98]      # calibration classes only (never pilot outcomes)
    return eps[:60] if part == "run" else eps[60:100]


def part_checks(args, P):
    dev = "cuda"
    fss = G.FSS()
    eps = G.make_episodes(fss, "CAL")[:2]
    X, M = G.load_batch(fss, eps, dev)
    res = {}
    for k in KINDS:
        v = GRIDS[k][len(GRIDS[k]) // 2]
        a = apply_shift_new(X, [0, 1], k, v); b = apply_shift_new(X, [0, 1], k, v)
        res[k] = {"deterministic": bool(torch.equal(a, b)), "changed": float((a - X).abs().mean())}
    for nm in ("wb", "median", "loceq"):
        y = G.restore(nm, X)
        res[nm] = {"shape_ok": y.shape == X.shape, "range_ok": bool(y.min() >= 0 and y.max() <= 1)}
    # sep for the 7 old actions reproduces sel_feats on 8 G0B episodes (clean)
    fe = torch.load(os.path.join(HERE, "runs", "sel_feats.pt"), weights_only=False)
    g0 = G.make_episodes(fss, "G0B")[:8]
    Xg, Mg = G.load_batch(fss, g0, dev)
    f = feats13(Xg, Mg)
    d = float((f["sep"][:, :7].double() - fe["G0B"]["clean"][:8, 27:34].double()).abs().max())
    d1 = float((f["f1"].double() - fe["G0B"]["clean"][:8, :27].double()).abs().max())
    res["sep_reproduces_sel_feats_maxdiff"] = d; res["f1_reproduces_maxdiff"] = d1
    ok = all(r.get("deterministic", True) and r.get("shape_ok", True) and r.get("range_ok", True) for r in res.values() if isinstance(r, dict))
    ok = ok and d < 1e-3 and d1 < 1e-3 and all(res[k]["changed"] > 0 for k in KINDS)
    res["ok"] = bool(ok)
    G.json_atomic(res, P["checks"]); log("checks", json.dumps(res))
    return 0 if ok else 3


def part_fit(args, P):
    """selectors on D1-A data (G0B fit, TUNE tune), all kinds, as PLAN_D1C_DRAFT.md §2b; plus S-F1 and H-kind (sel.py)."""
    Q = S.paths(False)
    per = torch.load(Q["g0bperep"], weights_only=False); tune = torch.load(Q["tune"], weights_only=False)
    fe = torch.load(Q["feats"], weights_only=False)
    lf = torch.load(os.path.join(HERE, "runs", "d1c_labelfree_feats.pt"), weights_only=False)
    ntr = len(fe["G0B_classes"])
    Etr3 = S.errs_of({"err": per["err"]["both"]}, S.CELLS10, ntr); Etu3 = S.errs_of(tune, S.CELLS10)

    def fd(block, key):
        n = len(fe[block + "_classes"]); d = {}
        for c in S.CELLS10:
            x = fe[block][c].numpy().astype(np.float64).copy()
            if key: x[:, 27:34] = lf[block][c][key][:n].numpy().astype(np.float64)
            d[c] = torch.tensor(x)
        return d
    models, tuned = {}, {}
    for name, var, key in (("sep0", "sep0", None), ("lf0", "sep0", "lf_full"), ("match0", "match0", None)):
        Ftr, Etr = S.flat(fd("G0B", key), Etr3, S.CELLS10); Ftu, Etu = S.flat(fd("TUNE", key), Etu3, S.CELLS10)
        models[name], tuned[name] = D.fit_tuned_var(D.VARS[var], Ftr, Etr, Ftu, Etu)
    Ftr, Etr = S.flat(fd("G0B", None), Etr3, S.CELLS10); Ftu, Etu = S.flat(fd("TUNE", None), Etu3, S.CELLS10)
    for k in ("F1", "H"):
        models[k], tuned[k] = S.fit_tuned(k, Ftr, Etr, Ftu, Etu)
    models["stat0"], tuned["stat0"] = ST.fit_all_kinds()
    # equivalence: choose13 must equal each shared model's own choose on the stored 7-action D1-A features (EVAL, all cells)
    ev_lf = lf["EVAL"]; bad = 0; tot = 0
    for c in S.CELLS10:
        x = fe["EVAL"][c].numpy().astype(np.float64); n = len(x)
        ft = {"f1": torch.tensor(x[:, :27]), "sep": torch.tensor(x[:, 27:34]), "match": torch.tensor(x[:, 34:41]),
              "lf": ev_lf[c]["lf_full"][:n]}
        for name in ("sep0", "lf0", "match0"):
            m = models[name]; m._lf = (name == "lf0")
            xin = x.copy()
            if name == "lf0": xin[:, 27:34] = ev_lf[c]["lf_full"][:n].numpy().astype(np.float64)
            bad += int((choose13(m, ft) != m.choose(xin)).sum()); tot += n
    tuned["choose13_equivalence_mismatches"] = [bad, tot]
    if bad: log("choose13 mismatch", bad, tot); return 3
    for name in ("sep0", "lf0", "match0"): models[name]._lf = (name == "lf0")
    torch.save({"models": models, "tuned": tuned}, P["fit"])
    log("fit", json.dumps(tuned, default=float))
    return 0


def run_cell(model, fss, eps, kind, val, do_loo, P, tag, args):
    pred_fn = G.make_pred_fn(model, True, args.max_items)
    path = os.path.join(P["chunks"], "%s__%s.pt" % (tag, G.cell_key(kind, val).replace(":", "_")))
    if os.path.exists(path): return torch.load(path)
    errs, loos, fts = {}, {}, {}
    t0 = time.time()
    for b0 in range(0, len(eps), args.ep_batch):
        bs = eps[b0:b0 + args.ep_batch]
        X, M = G.load_batch(fss, bs, "cuda")
        Xs = apply_shift_new(X, list(range(b0, b0 + len(bs))), kind, val)
        e, l = G.compute_batch(pred_fn, Xs, M, do_loo=do_loo, actions=CHEAP13, with_flip=True)
        for a, v in e.items(): errs.setdefault(a, []).append(v.cpu())
        for a, v in l.items(): loos.setdefault(a, []).append(v.cpu())
        if tag != "cal":
            for a, v in feats13(Xs, M).items(): fts.setdefault(a, []).append(v)
    out = {"err": {a: torch.cat(v) for a, v in errs.items()}, "loo": {a: torch.cat(v) for a, v in loos.items()},
           "feat": {a: torch.cat(v) for a, v in fts.items()}, "sec": time.time() - t0}
    G.save_atomic(out, path)
    log("cell", tag, G.cell_key(kind, val), "n=%d %.0fs" % (len(eps), out["sec"]))
    return out


def part_cal(args, P):
    check_freeze(P, args.smoke)
    fss = G.FSS(); model = G.load_model("cuda")
    eps = episodes(fss, "cal", args.smoke)
    pred_fn = G.make_pred_fn(model, True, args.max_items)

    def icl_iou(kind, val):
        path = os.path.join(P["chunks"], "cal__%s.pt" % G.cell_key(kind, val).replace(":", "_"))
        if os.path.exists(path): return torch.load(path)
        o = []
        for b0 in range(0, len(eps), args.ep_batch):
            bs = eps[b0:b0 + args.ep_batch]
            X, M = G.load_batch(fss, bs, "cuda")
            Xs = apply_shift_new(X, [1000 + b0 + i for i in range(len(bs))], kind, val)
            e, _ = G.compute_batch(pred_fn, Xs, M, do_loo=False, actions=["icl"], with_flip=False)
            o.append((1 - e["icl"]).cpu())
        t = torch.cat(o); G.save_atomic(t, path); return t
    clean = float(icl_iou(None, None).mean())
    cal = {"clean_iou": clean, "n": len(eps), "kinds": {}, "severity": {}, "log": []}
    for k in KINDS:
        grid = GRIDS[k][::3] if args.smoke else GRIDS[k]
        rows = [{"value": v, "drop": clean - float(icl_iou(k, v).mean())} for v in grid]
        cal["kinds"][k] = rows
        sev = {}
        for lab, tg in TARGETS.items():
            hit = next((r["value"] for r in rows if r["drop"] >= tg), None)
            if hit is None:
                hit = grid[-1]; cal["log"].append("%s %s: target %.2f not reached (max drop %.3f); using %g" % (k, lab, tg, max(r["drop"] for r in rows), hit))
            sev[lab] = hit
        cal["severity"][k] = sev
        log("cal", k, json.dumps(rows), "->", sev)
    G.json_atomic(cal, P["cal"])
    return 0


def part_run(args, P):
    check_freeze(P, args.smoke)
    cal = json.load(open(P["cal"]))
    fss = G.FSS(); model = G.load_model("cuda")
    eps = episodes(fss, "run", args.smoke)
    run_cell(model, fss, eps, None, None, True, P, "run", args)
    for k in KINDS:
        run_cell(model, fss, eps, k, cal["severity"][k]["harsh"], True, P, "run", args)
    for k in KINDS:
        if cal["severity"][k]["mild"] != cal["severity"][k]["harsh"]:
            run_cell(model, fss, eps, k, cal["severity"][k]["mild"], False, P, "run", args)
    return 0


# ------------------------------------------------------------------------------------------------ analysis
def choose13(mdl, ft):
    """shared-weight selector over 13 actions: build sel-format rows (41 cols) per action from the 13-action features."""
    f1 = ft["f1"].numpy().astype(np.float64)
    sep, mat = ft["sep"].numpy().astype(np.float64), ft["match"].numpy().astype(np.float64)
    if getattr(mdl, "_lf", False): sep = ft["lf"].numpy().astype(np.float64)
    z1 = mdl.s1(f1)
    preds = [np.zeros(len(f1))]
    for a in range(1, sep.shape[1]):
        cols = []
        if mdl.us: cols += [sep[:, a], sep[:, a] - sep[:, 0]]
        if mdl.um: cols += [mat[:, a], mat[:, a] - mat[:, 0]]
        zg = mdl.sg(np.stack(cols, 1))
        parts = [z1, zg, (z1[:, :, None] * zg[:, None, :]).reshape(len(z1), -1)] if mdl.uf else [zg]
        x = np.concatenate(parts, 1)
        preds.append((mdl.sx(x) @ mdl.w + mdl.b)[:, 0])
    yh = np.stack(preds, 1); yh[:, 0] = 0
    j = yh[:, 1:].argmin(1) + 1                    # ties (e.g. all r_ actions under sep0 / lf0) go to the lowest index
    return np.where(yh[np.arange(len(j)), j] < -mdl.margin, j, 0)


def part_analyze(args, P):
    cal = json.load(open(P["cal"])); fit = torch.load(P["fit"], weights_only=False)
    models = fit["models"]
    B = 50 if args.smoke else 2000
    rng = np.random.RandomState(11)
    cells = [("clean", None, None)] + [(k, k, cal["severity"][k]["harsh"]) for k in KINDS] + \
            [(k + "_mild", k, cal["severity"][k]["mild"]) for k in KINDS if cal["severity"][k]["mild"] != cal["severity"][k]["harsh"]]
    res = {"severity": cal["severity"], "cal_log": cal["log"], "tuned": fit["tuned"], "cells": {}, "gate": {}}
    for lab, kind, val in cells:
        d = torch.load(os.path.join(P["chunks"], "run__%s.pt" % G.cell_key(kind, val).replace(":", "_")))
        E = np.stack([d["err"][a].numpy().astype(np.float64) for a in CHEAP13], 1); n = len(E)
        icl = E[:, 0]
        pk = {k: choose13(models[k], d["feat"]) for k in ("sep0", "lf0", "match0")}
        pk["stat0"] = models["stat0"].choose(d["feat"]["stat"].numpy().astype(np.float64))
        F1old = np.concatenate([d["feat"]["f1"].numpy().astype(np.float64), d["feat"]["sep"][:, :7].numpy().astype(np.float64),
                                d["feat"]["match"][:, :7].numpy().astype(np.float64)], 1)
        pk["F1"] = models["F1"].choose(F1old); pk["H"] = models["H"].choose(F1old)
        if d["loo"]: pk["den"] = np.stack([d["loo"][a].numpy().mean(1) for a in CHEAP13], 1).argmin(1)
        e = {k: E[np.arange(n), v] for k, v in pk.items()}
        cbf_a = int(E.mean(0).argmin())
        cell = {"n": n, "icl": float(icl.mean()), "oracle": float(E.min(1).mean()), "cbf_action": CHEAP13[cbf_a],
                "cbf": float(E[:, cbf_a].mean()), "per_action": {a: float(E[:, i].mean()) for i, a in enumerate(CHEAP13)},
                "flip": float(d["err"]["tta_flip"].mean()), "sel": {k: float(v.mean()) for k, v in e.items()},
                "r_group_pick_frac": {k: float(np.isin(v, [1, 2, 3, 7, 8, 9]).mean()) for k, v in pk.items()},
                "pick_frac": {k: {CHEAP13[a]: float((v == a).mean()) for a in np.unique(v)} for k, v in pk.items()}}
        if kind is not None and not lab.endswith("_mild") or (kind is not None and lab.endswith("_mild")):
            rem = CHEAP13.index(REMEDY[kind]); gain = icl - E[:, rem]
            W = np.stack([np.bincount(rng.randint(0, n, n), minlength=n) / n for _ in range(B)])
            bs = W @ gain
            cap = {k: float((icl - v).mean() / gain.mean()) if abs(gain.mean()) > 1e-9 else None for k, v in e.items()}
            c1 = bool(gain.mean() >= .10 * icl.mean() and np.percentile(bs, 2.5) > 0)
            best_free = max(x for x in (cap["lf0"], cap["match0"], cap["stat0"]) if x is not None) if cap["lf0"] is not None else None
            c2 = bool(best_free is not None and best_free < .50)
            c3 = bool(cap["sep0"] is not None and cap["sep0"] >= .60)
            cell.update({"remedy": REMEDY[kind], "remedy_gain": float(gain.mean()), "remedy_gain_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                         "capture_of_remedy": cap, "c1": c1, "c2": c2, "c3": c3, "qualifies": bool(c1 and c2 and c3)})
            if not lab.endswith("_mild"): res["gate"][kind] = cell["qualifies"]
        res["cells"][lab] = cell
    nq = sum(res["gate"].values())
    res["n_qualifying"] = nq
    res["decision"] = ("write a frozen Stage 1 plan" if nq >= 2 else "report; the user decides" if nq == 1 else
                       "no kind qualifies: demo labels add nothing a label-free score lacks, within this menu")
    G.json_atomic(res, P["out"])
    L = ["# D1-C pilot summary", "", "Qualifying kinds: %d -> %s" % (nq, res["decision"]), "", "Severity: " + json.dumps(cal["severity"]),
         "", "| cell | icl | oracle | CBF (action) | remedy gain [CI] | sep0 | lf0 | match0 | stat0 | F1 | H | den | c1 c2 c3 | qualifies |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, c in res["cells"].items():
        cap = c.get("capture_of_remedy", {})
        f = lambda k: ("%.2f" % cap[k]) if cap.get(k) is not None else "-"
        L.append("| %s | %.3f | %.3f | %.3f (%s) | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            lab, c["icl"], c["oracle"], c["cbf"], c["cbf_action"],
            ("%.3f [%.3f, %.3f]" % (c["remedy_gain"], *c["remedy_gain_ci"])) if "remedy_gain" in c else "-",
            f("sep0"), f("lf0"), f("match0"), f("stat0"), f("F1"), f("H"), f("den"),
            " ".join("Y" if c.get(x) else "n" for x in ("c1", "c2", "c3")) if "c1" in c else "-", c.get("qualifies", "-")))
    L += ["", "Capture columns are shares of the pre-named remedy's gain. Clean row: selector errors in pilot.json (sel)."]
    open(P["md"], "w").write("\n".join(L) + "\n")
    log("analyze", "qualifying", nq, res["gate"])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["checks", "fit", "cal", "run", "analyze"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ep_batch", type=int, default=4)
    ap.add_argument("--max_items", type=int, default=12)
    ap.add_argument("--mem_gb", type=float, default=16.0)
    args = ap.parse_args()
    P = paths(args.smoke)
    if args.part in ("checks", "cal", "run"):
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb * 2 ** 30 / tot))
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.exit({"checks": part_checks, "fit": part_fit, "cal": part_cal, "run": part_run, "analyze": part_analyze}[args.part](args, P))


if __name__ == "__main__":
    main()
