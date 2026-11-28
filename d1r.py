"""D1-R (PLAN_D1R.md, frozen): real fog / night mismatch and gated self-prompting on ACDC with SegGPT ViT-L.

Parts: run --cond fog|night (adverse prequential stream + clean no-harm stream), analyze --cond ..., smoke.
Imports g0b.py (model, predict, restore) and d1c_pilot.py (r_loceq registration) read-only. Writes runs/d1r/ only.
"""
import argparse, glob, hashlib, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g0b as G  # noqa: E402
import d1c_pilot as DP  # noqa: E402,F401  (registers r_loceq etc. in G.RESTORE)

ROOT = os.path.expanduser("~/chronos_testbed/data/driving/acdc")
CLASSES = {"road": 0, "sidewalk": 1, "building": 2, "vegetation": 8, "sky": 10, "car": 13, "pole": 5}
CN = list(CLASSES)
S = G.S                                                     # 448
TAU, FG_MIN_MEM, Q_MIN, D_MIN = .85, .02, .01, .02
SEED_STREAM = 8101
RESTORE = {"fog": "dehaze", "night": "gamma"}
METHODS = ["mismatch", "matched", "d_match", "restore", "retr_clean", "gated", "nogate", "oracle"]
SMOKE_EXCL = ("night", "0356", 4)                           # first 4 frames of night drive 0356 (smoke only; never scored)


def log(*a): print(time.strftime("[%F %T]"), *a, flush=True)


def paths(smoke):
    r = os.path.join(HERE, "runs", "d1r", "smoke" if smoke else "")
    os.makedirs(r, exist_ok=True)
    return dict(runs=r, freeze=os.path.join(HERE, "runs", "d1r", "freeze.txt"))


def check_freeze(P, smoke):
    if smoke: return
    for line in open(P["freeze"]):
        p = line.split()
        if len(p) >= 2 and len(p[0]) == 64:
            assert hashlib.sha256(open(os.path.join(HERE, p[1]), "rb").read()).hexdigest() == p[0], "freeze mismatch " + p[1]


# ------------------------------------------------------------------------------------------------ data
def frames(cond, ref):
    """list of dicts: rgb, gt (or None), drive, frame key. Pooled train + val. ref=True: clean references (labelled only)."""
    out = []
    for sp in ("train", "val"):
        spd = sp + ("_ref" if ref else "")
        for f in sorted(glob.glob(f"{ROOT}/rgb_anon/{cond}/{spd}/*/*.png")):
            d = os.path.basename(os.path.dirname(f)); key = os.path.basename(f).split("_rgb")[0]
            gt = f"{ROOT}/gt/{cond}/{spd}/{d}/{key}_gt{'_ref' if ref else ''}_labelTrainIds.png"
            if ref and not os.path.exists(gt): continue
            out.append(dict(rgb=f, gt=gt if os.path.exists(gt) else None, drive=d[-4:], key=key, split=sp))
    return out


def load_halves(fr, dev):
    """-> X (2,3,S,S) q8 in [0,1], L (2,S,S) int64 trainIds (255 ignore)."""
    from PIL import Image
    im = torch.from_numpy(np.array(Image.open(fr["rgb"]).convert("RGB"))).permute(2, 0, 1).float().div(255).to(dev)
    lb = torch.from_numpy(np.array(Image.open(fr["gt"])).astype(np.int64)).to(dev)
    W = im.shape[2] // 2
    X = torch.stack([F.interpolate(im[None, :, :, s:s + W], size=(S, S), mode="bilinear", align_corners=False)[0] for s in (0, W)])
    L = torch.stack([F.interpolate(lb[None, None, :, s:s + W].float(), size=(S, S), mode="nearest")[0, 0].long() for s in (0, W)])
    return G.q8(X), L


class Halves:
    """all halves of a frame list, on the GPU (uint8 images), with per-class fractions and drive ids."""
    def __init__(self, frs, dev):
        Xs, Ls = [], []
        for fr in frs:
            X, L = load_halves(fr, dev); Xs.append((X * 255).round().to(torch.uint8)); Ls.append(L.to(torch.uint8))
        self.X = torch.cat(Xs); self.L = torch.cat(Ls)
        self.drive = [fr["drive"] for fr in frs for _ in (0, 1)]
        self.key = ["%s_%s" % (fr["key"], h) for fr in frs for h in ("L", "R")]
        self.frac = {c: (self.L == i).float().mean((1, 2)).cpu().numpy() for c, i in CLASSES.items()}
        self.thumb = F.interpolate(self.X.float() / 255, size=(32, 32), mode="area").flatten(1)
    def img(self, idx): return self.X[idx].float() / 255
    def mask(self, idx, c): return self.L[idx] == CLASSES[c]
    def valid(self, idx): return self.L[idx] != 255


def iou_err(pred, gt, valid):
    p, g = pred & valid, gt & valid
    inter = (p & g).flatten(1).sum(1).float(); uni = (p | g).flatten(1).sum(1).float()
    return (1 - torch.where(uni == 0, torch.ones_like(uni), inter / uni.clamp_min(1))).cpu().numpy()


def fg_conf(s):
    """foreground-only confidence: mean |2s-1| over pixels with s > .5 (0 if none). s (N,H,W)."""
    fg = s > .5
    v = ((2 * s - 1).abs().clamp(max=1) * fg).flatten(1).sum(1) / fg.flatten(1).sum(1).clamp_min(1)
    return torch.where(fg.flatten(1).any(1), v, torch.zeros_like(v)), fg.float().flatten(1).mean(1)


def hist_match(D, Q):
    """exact per-channel CDF matching of each demo image to the query (8-bit LUT). D (k,3,S,S), Q (3,S,S) in [0,1]."""
    d8, q8 = (D * 255).round().long(), (Q * 255).round().long()
    out = torch.empty_like(D)
    for ch in range(3):
        qc = torch.bincount(q8[ch].flatten(), minlength=256).float().cumsum(0); qc = qc / qc[-1]
        for j in range(D.shape[0]):
            dc = torch.bincount(d8[j, ch].flatten(), minlength=256).float().cumsum(0); dc = dc / dc[-1]
            lut = torch.searchsorted(qc, dc.clamp(max=1 - 1e-7)).clamp(0, 255).float() / 255
            out[j, ch] = lut[d8[j, ch]]
    return G.q8(out)


def pick_demos(pool_idx, pool_drive, qdrive, rng, k=3):
    cand = [i for i, d in zip(pool_idx, pool_drive) if d != qdrive]
    return list(rng.choice(cand, k, replace=False)) if len(cand) >= k else None


# ------------------------------------------------------------------------------------------------ streams
def run_stream(model, H, cond, demo_clean, demo_adv, stream_order, scored_only_methods, mem_methods, excl, P, tag, args):
    """prequential stream. H: query halves. demo_clean / demo_adv: Halves pools (or None). Returns list of records."""
    pred = G.make_pred_fn(model, True, args.max_items)
    rec = []
    mem = {m: {c: [] for c in CN} for m in mem_methods}          # entries: (half idx, mask uint8 cpu? -> keep GPU bool, conf, drive)
    memmask = {m: {} for m in mem_methods}
    tim = {m: 0.0 for m in METHODS}; nfw = {m: 0 for m in METHODS}
    nproc = 0
    for t, qi in enumerate(stream_order):
        if excl(H, qi): continue
        qd = H.drive[qi]; Q = H.img(qi); valid = H.valid(qi)
        rng = np.random.RandomState(SEED_STREAM * 7 + qi)
        scored = [c for c in CN if H.frac[c][qi] >= Q_MIN]
        # fixed clean demos per class (shared by mismatch / d_match / restore and as padding)
        cd = {c: pick_demos(demo_clean.pools[c], demo_clean.pool_drive[c], qd, rng) for c in CN}
        groups = {}                                            # method -> list of (class, P_img, P_msk, Q)
        for c in scored:
            if cd[c] is None: continue
            Dimg = torch.stack([demo_clean.img(i) for i in cd[c]]); Dm = torch.stack([demo_clean.mask(i, c) for i in cd[c]])
            if "mismatch" in scored_only_methods: groups.setdefault("mismatch", []).append((c, Dimg, Dm, Q))
            if "d_match" in scored_only_methods: groups.setdefault("d_match", []).append((c, hist_match(Dimg, Q), Dm, Q))
            if "restore" in scored_only_methods:
                groups.setdefault("restore", []).append((c, Dimg, Dm, G.restore(RESTORE[cond], Q[None])[0]))
            if "retr_clean" in scored_only_methods:               # clean labelled demos chosen by the same thumbnail rule
                cand = [i for i, d in zip(demo_clean.pools[c], demo_clean.pool_drive[c]) if d != qd]
                if len(cand) >= 3:
                    dist = ((demo_clean.thumb[cand] - H.thumb[qi]) ** 2).sum(1)
                    rc = [cand[j] for j in dist.argsort()[:3].tolist()]
                    groups.setdefault("retr_clean", []).append((c, torch.stack([demo_clean.img(i) for i in rc]),
                                                                 torch.stack([demo_clean.mask(i, c) for i in rc]), Q))
            if "matched" in scored_only_methods and demo_adv is not None:
                ad = pick_demos(demo_adv.pools[c], demo_adv.pool_drive[c], qd, rng)
                if ad is not None:
                    groups.setdefault("matched", []).append((c, torch.stack([demo_adv.img(i) for i in ad]),
                                                             torch.stack([demo_adv.mask(i, c) for i in ad]), Q))
        # memory methods: all classes (memory building), scored where GT present
        memsel = {}; t_sel = time.time()
        for m in mem_methods:
            for c in CN:
                if cd[c] is None: continue
                ent = [e for e in mem[m][c] if e[3] != qd]
                ent = [e for e in ent if e[2] >= (TAU if m == "gated" else 0.0)]   # nogate: only the fg >= 2% filter
                if True:
                    if ent:
                        th = torch.stack([H.thumb[e[0]] for e in ent]); dist = ((th - H.thumb[qi]) ** 2).sum(1)
                        ent = [ent[j] for j in dist.argsort()[:3].tolist()]
                memsel[(m, c)] = ent
                imgs = [H.img(e[0]) for e in ent]; msks = [memmask[m][(e[0], c)].to(Q.device) for e in ent]
                pad = cd[c][:3 - len(ent)]
                imgs += [demo_clean.img(i) for i in pad]; msks += [demo_clean.mask(i, c) for i in pad]
                groups.setdefault(m, []).append((c, torch.stack(imgs), torch.stack(msks), Q))
                if m == "gated" and "oracle" in scored_only_methods and c in scored:
                    ok = [e for e in ent if H.frac[c][e[0]] >= D_MIN]
                    oi = [H.img(e[0]) for e in ok]; om = [H.mask(e[0], c) for e in ok]
                    pad = cd[c][:3 - len(ok)]
                    oi += [demo_clean.img(i) for i in pad]; om += [demo_clean.mask(i, c) for i in pad]
                    groups.setdefault("oracle", []).append((c, torch.stack(oi), torch.stack(om), Q))
        t_sel = time.time() - t_sel
        tim["retrieval"] = tim.get("retrieval", 0.0) + t_sel
        allg = [(m, x) for m, g in groups.items() for x in g]
        if not allg: nproc += 1; continue
        for m, _ in allg: nfw[m] += 1
        t0 = time.time()
        sall = pred(torch.stack([x[1] for _, x in allg]), torch.stack([x[2] for _, x in allg]), torch.stack([x[3] for _, x in allg])).float()
        torch.cuda.synchronize(); tim["forward_all"] = tim.get("forward_all", 0.0) + time.time() - t0
        off = 0
        for m, g in groups.items():
            s = sall[off:off + len(g)]; off += len(g)
            cls = [x[0] for x in g]
            gt = torch.stack([H.mask(qi, c) for c in cls]); vv = valid[None].expand_as(gt)
            err = iou_err(s > .5, gt, vv)
            conf, fgf = fg_conf(s)
            for j, c in enumerate(cls):
                if m in mem_methods:
                    mem[m][c].append((qi, None, float(conf[j]) if fgf[j] >= FG_MIN_MEM else -1.0, qd))
                    memmask[m][(qi, c)] = (s[j] > .5).cpu()
                if c in scored:
                    r = dict(t=t, q=H.key[qi], drive=qd, cls=c, method=m, err=float(err[j]), conf=float(conf[j]), fg=float(fgf[j]))
                    if m in mem_methods:
                        ent = memsel.get((m, c), [])
                        r["n_mem"] = len(ent)
                        r["mem_purity"] = [float(iou_err(memmask[m][(e[0], c)].to(Q.device)[None], H.mask(e[0], c)[None], H.valid(e[0])[None])[0]) for e in ent]
                    rec.append(r)
        nproc += 1
        if nproc % 50 == 0: log(tag, "processed", nproc, "records", len(rec), "peak GPU GB %.1f" % (torch.cuda.max_memory_allocated() / 2 ** 30))
    return rec, {"sec": {m: v for m, v in tim.items() if v > 0}, "forwards": {m: v for m, v in nfw.items() if v > 0}}, nproc


def build_pool(H):
    H.pools = {c: [i for i in range(len(H.drive)) if H.frac[c][i] >= D_MIN] for c in CN}
    H.pool_drive = {c: [H.drive[i] for i in H.pools[c]] for c in CN}
    return H


def part_run(args, P):
    check_freeze(P, args.smoke)
    dev = "cuda"
    model = G.load_model(dev)
    cond = args.cond
    adv = frames(cond, False); ref = frames(cond, True)
    sc, sd, sn = SMOKE_EXCL
    bad = set(f["key"] for f in [f for f in frames(sc, False) if f["drive"] == sd][:sn])   # smoke frames (keys shared by refs)
    if args.smoke:
        assert cond == sc
        adv = [f for f in adv if f["key"] in bad]
        ref = [f for f in ref if f["key"] in bad] + [f for f in ref if f["drive"] != sd][:8]
    log("frames adverse", len(adv), "clean-ref labelled", len(ref))
    if args.smoke:                                               # smoke: each frame its own pseudo-drive, so memory and matched paths run
        for f in adv: f["drive"] = "s" + f["key"][-6:]
        for f in ref:
            if f["key"] in bad: f["drive"] = "s" + f["key"][-6:]
    HA = build_pool(Halves(adv, dev)); HC = build_pool(Halves(ref, dev))
    is_bad = lambda H, i: H.key[i].rsplit("_", 1)[0] in bad
    if args.smoke: excl = lambda H, i: not is_bad(H, i)          # smoke: process only the smoke frames
    elif cond == sc: excl = is_bad                              # real run: never process / score the smoke frames
    else: excl = lambda H, i: False
    order = np.random.RandomState(SEED_STREAM).permutation(len(HA.drive))
    rec, tim, n = run_stream(model, HA, cond, HC, HA, order, ["mismatch", "matched", "d_match", "restore", "retr_clean", "oracle"],
                             ["gated", "nogate"], excl, P, "adverse", args)
    torch.save({"records": rec, "time": tim, "n": n}, os.path.join(P["runs"], f"{cond}_adverse.pt"))
    order_c = np.random.RandomState(SEED_STREAM + 1).permutation(len(HC.drive))
    recc, timc, nc = run_stream(model, HC, cond, HC, None, order_c, ["mismatch"], ["gated"], excl, P, "clean", args)
    torch.save({"records": recc, "time": timc, "n": nc}, os.path.join(P["runs"], f"{cond}_clean.pt"))
    log("done", cond, "adverse records", len(rec), "clean records", len(recc))
    return 0


# ------------------------------------------------------------------------------------------------ analysis
def part_analyze(args, P):
    cond = args.cond
    A = torch.load(os.path.join(P["runs"], f"{cond}_adverse.pt"), weights_only=False)
    C = torch.load(os.path.join(P["runs"], f"{cond}_clean.pt"), weights_only=False)
    import collections
    def table(recs):
        d = collections.defaultdict(dict)
        for r in recs: d[(r["q"], r["cls"])][r["method"]] = r
        return d
    TA, TC = table(A["records"]), table(C["records"])
    need = [m for m in ["mismatch", "matched", "d_match", "restore", "retr_clean", "gated"] if any(m in v for v in TA.values())]
    if "matched" not in need:                                    # smoke (single drive): no matched demos; report only
        G.json_atomic({"smoke": True, "methods": need}, os.path.join(P["runs"], f"{cond}_result.json")); log("analyze smoke: no matched"); return 0
    keys = [k for k, v in TA.items() if all(m in v for m in need)]
    err = lambda m, ks: np.array([TA[k][m]["err"] for k in ks])
    drv = np.array([TA[k]["mismatch"]["drive"] for k in keys])
    res = {"cond": cond, "n_episodes": len(keys), "pooled": {}, "per_drive": {}, "per_class": {}}
    for m in METHODS:
        ks = [k for k in keys if m in TA[k]]
        if ks: res["pooled"][m] = float(err(m, ks).mean())
    halves_per_drive = collections.Counter(TA[k]["mismatch"]["drive"] for k in keys)
    big = [d for d in sorted(set(drv)) if len(set(k[0] for k in keys if TA[k]["mismatch"]["drive"] == d)) >= 40]
    for d in sorted(set(drv)):
        ks = [k for k in keys if TA[k]["mismatch"]["drive"] == d]
        res["per_drive"][d] = {"halves": len(set(k[0] for k in ks)), "episodes": len(ks), **{m: float(err(m, ks).mean()) for m in need}}
    for c in CN:
        ks = [k for k in keys if k[1] == c]
        if ks: res["per_class"][c] = {m: float(err(m, ks).mean()) for m in need}
    p = res["pooled"]
    gap = p["mismatch"] - p["matched"]
    g1 = bool(gap >= .03 and all(res["per_drive"][d]["mismatch"] - res["per_drive"][d]["matched"] > 0 for d in big))
    g2a = bool(p["gated"] <= p["mismatch"] - .5 * gap and all(res["per_drive"][d]["mismatch"] - res["per_drive"][d]["gated"] > 0 for d in big))
    g2b = bool(p["gated"] <= min(p["d_match"], p["restore"], p["retr_clean"]) + .01)
    kc = [k for k, v in TC.items() if "mismatch" in v and "gated" in v]
    cm, cg = np.mean([TC[k]["mismatch"]["err"] for k in kc]), np.mean([TC[k]["gated"]["err"] for k in kc])
    g3 = bool(cg <= 1.02 * cm)
    tA = A["time"]
    nf = sum(tA["forwards"].values()); per_fw = tA["sec"]["forward_all"] / nf          # every forward has the same shape
    ret_per_mem_fw = tA["sec"].get("retrieval", 0.0) / max(tA["forwards"].get("gated", 0) + tA["forwards"].get("nogate", 0), 1)
    res["cost"] = {"sec": tA["sec"], "forwards": tA["forwards"], "sec_per_forward": per_fw,
                   "retrieval_sec_per_memory_forward": ret_per_mem_fw,
                   "gated_over_mismatch_per_query_class": (per_fw + ret_per_mem_fw) / per_fw}
    g4 = bool(res["cost"]["gated_over_mismatch_per_query_class"] <= 1.2)
    res["clean"] = {"episodes": len(kc), "mismatch": float(cm), "gated": float(cg), "ratio": float(cg / cm)}
    res["gate"] = {"g1_mismatch_matters": g1, "gap": float(gap), "g2a_recovers_half": g2a, "g2b_not_dominated": g2b,
                   "g3_no_harm_clean": g3, "g4_cost": g4, "drives_used": big, "all": bool(g1 and g2a and g2b and g3 and g4)}
    gr = [r for r in A["records"] if r["method"] == "gated"]
    res["gated_mem"] = {"frac_with_mem_demo": float(np.mean([r["n_mem"] > 0 for r in gr])),
                        "mean_mem_demos": float(np.mean([r["n_mem"] for r in gr])),
                        "mean_purity_err": float(np.mean([x for r in gr for x in r["mem_purity"]])) if any(r["mem_purity"] for r in gr) else None}
    fr = [r for r in A["records"] if r["method"] == "nogate"]
    if fr: res["nogate_mem"] = {"mean_purity_err": float(np.mean([x for r in fr for x in r["mem_purity"]])) if any(r["mem_purity"] for r in fr) else None}
    G.json_atomic(res, os.path.join(P["runs"], f"{cond}_result.json"))
    log("analyze", json.dumps(res["gate"]), json.dumps(res["pooled"]))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["run", "analyze"])
    ap.add_argument("--cond", required=True, choices=["fog", "night"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max_items", type=int, default=12)
    ap.add_argument("--mem_gb", type=float, default=20.0)
    args = ap.parse_args()
    P = paths(args.smoke)
    if args.part == "run":
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb * 2 ** 30 / tot))
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        sys.exit({"run": part_run, "analyze": part_analyze}[args.part](args, P))


if __name__ == "__main__":
    main()
