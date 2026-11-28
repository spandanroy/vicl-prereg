"""D1-A G0b (PLAN_D1A_G0B.md is the spec; copy of g0.py with the G0b changes: 8-bit quantised inputs, harsher grids,
G0B block, condition (iv), extra reported pools). SegGPT ViT-L on FSS-1000 under appearance shifts: is there cheap
per-episode headroom over plain icl, and is it reachable by a demo-only LOO router (den)?

usage (from experiments/ps1_ptu):  python explore/d1/g0b.py --part checks|cal|run|analyze [--smoke]
  checks   data integrity, LOO-indexing unit test, batched-ensemble equivalence (fp32 + bf16)      -> runs/g0b_checks.json
  cal      severity calibration on CAL (BOTH, icl only)                                          -> g0b_cal.json, g0b_severity.json
  run      G0B block, BOTH + QUERY, all actions + den LOO + tta_flip, chunked/resumable; timing    -> g0b_chunks/, g0b_perep.pt
  analyze  PLAN section 4 rule + reported items                                                   -> g0b.json, g0b_summary.md
--smoke runs every part on the SMOKE block with tiny sizes and writes to runs/smoke_g0b/ only.
"""
import argparse, glob, hashlib, io, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "PLAN_D1A_G0B.md")
S = 448

# SegGPT paper (arXiv 2304.03284, Wang et al., ICCV 2023), Table 2 "Quantitative results on few-shot semantic segmentation
# on FSS-1000": SegGPT one-shot mIoU 85.6, few-shot 89.3 (Painter 61.7 / 62.3; specialists trained on FSS-1000 85.2-90.8).
# Table 2 groups SegGPT under "not trained on FSS-1000", and Sec 4.4 says "our model is not trained on the FSS-1000 dataset
# at all". Training data (Sec 4.1) are ADE20K, COCO, PASCAL VOC, PACO, CHASE, STARE, iSAID, etc.; FSS-1000 is not listed. The
# paper's number is on the FSS-1000 test split (240 classes); ours are random classes from all 1000. Semantic overlap of
# FSS-1000 categories with COCO/ADE20K object classes is possible (not checked).
PAPER_FSS1000_ONESHOT_MIOU = 85.6
PAPER_FSS1000_FEWSHOT_MIOU = 89.3
ANCHOR_TOL = 15.0  # IoU points below the paper figure at which the queue stops ("FAILED at anchor")

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

CHEAP = ["icl", "r_gamma", "r_dehaze", "r_smooth", "m_gamma", "m_dehaze", "m_smooth"]
ACTS = CHEAP + ["tta_flip"]
GRIDS = {"dark": [.05, .035, .025, .018, .012, .009, .007, .005], "haze": [.9, .93, .95, .97, .98, .985, .99],
         "noise": [.12, .16, .20, .24, .28, .32, .40], "blur": [4, 6, 8, 12, 16, 24]}   # after the CAL pilot (PLAN §2)
G0_CLEAN_CAL_IOU = 0.8785848021507263   # G0 runs/g0_severity.json clean_anchor_iou (same CAL episodes, unquantised)
ANCHOR_G0_TOL_POINTS = 1.0              # PLAN_D1A_G0B.md §5: quantised clean CAL IoU within 1 IoU point of G0's
SEEN = ["dark", "haze", "noise"]
TARGETS = [.05, .15, .30]
BLOCKS = {"SMOKE": (0, 10, 0), "CAL": (10, 110, 1), "G0": (110, 310, 2), "G0B": (310, 510, 3)}   # (start, stop in perm, seed offset); RESERVE 510: (PLAN_D1A_G0B.md §1)
N_QUERY = 100   # QUERY condition uses the first 100 G0B episodes (PLAN_D1A_G0B.md §1)
SEED_PERM, SEED_EP, SEED_NOISE = 7101, 7102, 7103


# ------------------------------------------------------------------------------------------------ paths / io
def paths(smoke):
    runs = os.path.join(HERE, "runs", "smoke_g0b") if smoke else os.path.join(HERE, "runs")
    os.makedirs(runs, exist_ok=True)
    return dict(runs=runs, chunks=os.path.join(runs, "g0b_chunks"), checks=os.path.join(runs, "g0b_checks.json"),
                cal=os.path.join(runs, "g0b_cal.json"), sev=os.path.join(runs, "g0b_severity.json"),
                perep=os.path.join(runs, "g0b_perep.pt"), out=os.path.join(runs, "g0b.json"),
                md=os.path.join(runs, "g0b_summary.md"), freeze=os.path.join(HERE, "runs", "g0b_freeze.txt"))


def save_atomic(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    torch.save(obj, tmp); os.replace(tmp, path)


def json_atomic(obj, path):
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as f: json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def log(*a):
    print(time.strftime("[%F %T]"), *a, flush=True)


def cell_key(kind, val):
    return "clean" if kind is None else "%s:%g" % (kind, val)


def key_parse(k):
    if k == "clean": return None, None
    a, b = k.split(":"); return a, float(b)


# ------------------------------------------------------------------------------------------------ data
class FSS:
    def __init__(self):
        import pyarrow as pa, pyarrow.parquet as pq
        fs = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--nobg--FSS-1000/snapshots/*/data/*.parquet")))
        assert fs, "FSS-1000 parquet missing: huggingface_hub.snapshot_download('nobg/FSS-1000', repo_type='dataset')"
        tab = pa.concat_tables([pq.read_table(f) for f in fs]).combine_chunks()
        self.label = np.asarray(tab["class_label"].to_numpy())
        self.name = tab["class_name"].to_pylist()
        self.img = tab["image"].combine_chunks().field("bytes")
        self.msk = tab["mask"].combine_chunks().field("bytes")
        self.n = len(self.label)
        self.classes = sorted(set(int(x) for x in self.label))
        from PIL import Image
        self.bad_rows = [r for r in range(self.n) if Image.open(io.BytesIO(self.img[r].as_py())).size !=
                         Image.open(io.BytesIO(self.msk[r].as_py())).size]     # image/mask size mismatch: excluded from sampling
        bad = set(self.bad_rows)
        self.rows = {c: [int(i) for i in np.nonzero(self.label == c)[0] if int(i) not in bad] for c in self.classes}
        self._cache = {}

    def get(self, r):
        """uint8 image (H,W,3) and binary mask (H,W) uint8 {0,1} (>127 thresholded), original size."""
        if r not in self._cache:
            from PIL import Image
            im = np.asarray(Image.open(io.BytesIO(self.img[r].as_py())).convert("RGB"))
            mk = np.asarray(Image.open(io.BytesIO(self.msk[r].as_py())).convert("L"))
            self._cache[r] = (im, (mk > 127).astype(np.uint8))
        return self._cache[r]

    def integrity(self):
        from PIL import Image
        bad_size, nonbin, nonbin_rows, empty = 0, 0, 0, 0
        for r in range(self.n):
            im = Image.open(io.BytesIO(self.img[r].as_py())); mk = Image.open(io.BytesIO(self.msk[r].as_py())).convert("L")
            if im.size != mk.size: bad_size += 1
            u = np.unique(np.asarray(mk))
            if not set(u.tolist()) <= {0, 255}:
                nonbin_rows += 1; nonbin += int(((np.asarray(mk) != 0) & (np.asarray(mk) != 255)).sum())
            if not (np.asarray(mk) > 127).any(): empty += 1
        counts = np.bincount(self.label, minlength=1000)
        return {"n_rows": self.n, "n_classes": len(self.classes), "classes_are_0_999": self.classes == list(range(1000)),
                "rows_per_class_all_10": bool((counts == 10).all()), "size_mismatch_rows": bad_size, "size_mismatch_row_ids_excluded_from_sampling": self.bad_rows,
                "size_mismatch_rows_detail": [(r, self.name[r], Image.open(io.BytesIO(self.img[r].as_py())).size, Image.open(io.BytesIO(self.msk[r].as_py())).size) for r in self.bad_rows],
                "non_binary_mask_rows": nonbin_rows, "non_binary_pixels": nonbin,
                "note_nonbinary": "masks are thresholded at >127 after loading" if nonbin_rows else "masks already binary {0,255}",
                "empty_mask_rows": empty,
                "ok": bool(self.n == 10000 and len(self.classes) == 1000 and (counts == 10).all() and bad_size == len(self.bad_rows)
                           and min(len(v) for v in self.rows.values()) >= 4)}


def make_episodes(fss, block):
    perm = np.random.RandomState(SEED_PERM).permutation(1000)
    a, b, off = BLOCKS[block]
    rng = np.random.RandomState(SEED_EP + off)
    eps = []
    for c in perm[a:b]:
        pick = rng.choice(len(fss.rows[int(c)]), 4, replace=False)
        eps.append((int(c), [fss.rows[int(c)][int(j)] for j in pick]))   # 3 demos + 1 query (index 3)
    return eps


def q8(x):
    """8-bit quantisation (PLAN_D1A_G0B.md §0/§2): every clean and shifted image the model sees is round(255 x)/255."""
    return (x.clamp(0, 1) * 255).round() / 255


def assert_q8(x):
    d = (x * 255 - (x * 255).round()).abs().max().item()
    assert d < 1e-3, "input not 8-bit quantised (max dev %.2e)" % d


def load_batch(fss, eps, dev):
    """X (E,4,3,448,448) in [0,1] (bilinear), M (E,4,448,448) bool (nearest), on dev."""
    X, M = [], []
    for _, rows in eps:
        xs, ms = [], []
        for r in rows:
            im, mk = fss.get(r)
            x = torch.from_numpy(im).permute(2, 0, 1)[None].float().div(255).to(dev)
            m = torch.from_numpy(mk)[None, None].float().to(dev)
            xs.append(F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)[0])
            ms.append(F.interpolate(m, size=(S, S), mode="nearest")[0, 0] > 0.5)
        X.append(torch.stack(xs)); M.append(torch.stack(ms))
    X = q8(torch.stack(X)); assert_q8(X)
    return X, torch.stack(M)


# ------------------------------------------------------------------------------------------------ shifts + restorations (GPU, deterministic)
def gauss_blur(x, sigma):
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    N, C, H, W = x.shape
    y = F.pad(x, (r, r, 0, 0), mode="reflect"); y = F.conv2d(y, k.view(1, 1, 1, -1).expand(C, 1, 1, -1).contiguous(), groups=C)
    y = F.pad(y, (0, 0, r, r), mode="reflect"); y = F.conv2d(y, k.view(1, 1, -1, 1).expand(C, 1, -1, 1).contiguous(), groups=C)
    return y


def shift_images(x, kind, val, noise=None):
    """x (N,3,H,W) in [0,1]. noise (N,3,H,W) standard normal (kind == noise only)."""
    if kind == "dark": return (val * x.clamp(0, 1) ** (2 - val)).clamp(0, 1)
    if kind == "haze": return (1 - val) * x + 0.8 * val
    if kind == "noise": return (x + val * noise).clamp(0, 1)
    if kind == "blur": return gauss_blur(x, val)
    raise ValueError(kind)


def noise_for(ep_idx, slot, dev):
    g = torch.Generator(device=dev); g.manual_seed(SEED_NOISE * 1000003 + int(ep_idx) * 8 + int(slot))
    return torch.randn(3, S, S, generator=g, device=dev)


def apply_shift(X, ep_idx, kind, val, cond):
    """X (E,4,3,H,W). cond 'both': shift all 4 images; 'query': only slot 3. Per-episode fixed noise (slot-specific)."""
    if kind is None: assert_q8(X); return X
    Y = X.clone()
    for slot in ([0, 1, 2, 3] if cond == "both" else [3]):
        nz = torch.stack([noise_for(e, slot, X.device) for e in ep_idx]) if kind == "noise" else None
        Y[:, slot] = q8(shift_images(X[:, slot], kind, val, nz))
    assert_q8(Y)   # shifted slots quantised after the shift; unshifted (QUERY demo) slots already quantised by load_batch
    return Y


def r_gamma(x):
    lum = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).mean((1, 2))
    m = lum.clamp(1e-3, 1 - 1e-6)
    g = (math.log(.5) / torch.log(m)).clamp(.3, 1.0)
    return x.clamp(0, 1) ** g.view(-1, 1, 1, 1)


def r_dehaze(x):
    N, C, H, W = x.shape
    dark = -F.max_pool2d(-x.min(1, keepdim=True)[0], 15, 1, 7)                    # 15x15 min filter of the channel min
    ntop = max(1, int(round(0.001 * H * W)))
    idx = torch.sort(dark.view(N, -1), dim=1, descending=True, stable=True)[1][:, :ntop]
    A = torch.gather(x.view(N, C, -1), 2, idx[:, None, :].expand(N, C, ntop)).mean(2).view(N, C, 1, 1).clamp_min(1e-3)
    tm = -F.max_pool2d(-(x / A).min(1, keepdim=True)[0], 15, 1, 7)
    t = (1 - 0.95 * tm).clamp_min(0.1)
    t = F.avg_pool2d(t, 15, 1, 7, count_include_pad=False)                         # 15x15 box smoothing
    return ((x - A) / t + A).clamp(0, 1)


def r_smooth(x):
    return gauss_blur(x, 1.0)


RESTORE = {"gamma": r_gamma, "dehaze": r_dehaze, "smooth": r_smooth}


def restore(name, x):
    """x (...,3,H,W) any leading dims."""
    lead = x.shape[:-3]
    return RESTORE[name](x.reshape(-1, *x.shape[-3:])).reshape(*lead, *x.shape[-3:])


def action_inputs(a, D, Q):
    """D (E,3,3,H,W) demo images, Q (E,3,H,W) query. Returns prompts (images fed as prompts), query (fed), RD (restored demos
    as available for LOO queries). icl: raw. r_*: query restored only. m_*: query and the 3 demo images restored."""
    if a == "icl": return D, Q, D
    nm = a[2:]
    RQ, RD = restore(nm, Q), restore(nm, D)
    return (RD if a.startswith("m_") else D), RQ, RD


def loo_inputs(prompts, RD, Dm, i):
    """LOO for demo i: prompts = the other two demos (same action preprocessing as the full episode), query = demo i with
    the action's restoration applied (RD[:, i]; = raw for icl), target = demo i's mask. Order of others is ascending."""
    others = [j for j in range(3) if j != i]
    return prompts[:, others], Dm[:, others], RD[:, i], Dm[:, i]


def iou_err(pred_bool, gt_bool):
    inter = (pred_bool & gt_bool).flatten(1).sum(1).float(); uni = (pred_bool | gt_bool).flatten(1).sum(1).float()
    iou = torch.where(uni == 0, torch.ones_like(uni), inter / uni.clamp_min(1))
    return 1 - iou


# ------------------------------------------------------------------------------------------------ model + patched ensemble
_GK = [None, None]  # [k, G] for the patched SegGptLayer forward; k None = original behaviour (whole-batch mean)
_ORIG = [None]


def _patched_layer_forward(self, hidden_states, ensemble_cond, feature_ensemble=False, output_attentions=False):
    k = _GK[0]
    if k is None or not feature_ensemble or k < 2:
        return _ORIG[0](self, hidden_states, ensemble_cond, feature_ensemble, output_attentions)
    sa = self.attention(self.layernorm_before(hidden_states), output_attentions=output_attentions)
    attention_output, outputs = sa[0], sa[1:]
    # --- ENSEMBLE PATCH (grouped). Batch layout: while the two canvas streams are still separate the batch is
    # [stream0 items | stream1 items] with nb = 2*G*k (layers 0..merge_index, i.e. ensemble_cond == 2 at layers 0,1 and
    # ensemble_cond == 1 at layer merge_index = 2 whose batch is STILL 2*G*k, merged only after that layer); after the
    # merge nb = G*k. Items inside a stream are G consecutive groups of k. Original semantics reproduced per group:
    #   ensemble_cond == 2 (layers 0,1): mean over the k prompts, separately per stream
    #   ensemble_cond == 1, nb == 2*G*k (layer 2): mean over the k prompts AND both streams (original: mean over dim 0 of 2B)
    #   ensemble_cond == 1, nb == G*k (layers 3..): mean over the k prompts
    nb = attention_output.shape[0]
    G = _GK[1]
    prompt, inputs = attention_output.split(attention_output.shape[1] // 2, dim=1)
    if nb == 2 * G * k:
        x = inputs.reshape(2, G, k, *inputs.shape[1:])
        x = x.mean(dim=2, keepdim=True) if ensemble_cond == 2 else x.mean(dim=(0, 2), keepdim=True)
    else:
        assert nb == G * k and ensemble_cond == 1, (nb, G, k, ensemble_cond)
        x = inputs.reshape(1, G, k, *inputs.shape[1:]).mean(dim=2, keepdim=True)
    inputs = x.expand(2 if nb == 2 * G * k else 1, G, k, *inputs.shape[1:]).reshape(nb, *inputs.shape[1:])
    attention_output = torch.cat([prompt, inputs], dim=1)
    # --- end patch
    hidden_states = self.drop_path(attention_output) + hidden_states
    residual = hidden_states
    hidden_states = self.mlp(self.layernorm_after(hidden_states))
    hidden_states = residual + self.drop_path(hidden_states)
    return (hidden_states,) + outputs


def install_patch():
    from transformers.models.seggpt import modeling_seggpt as ms
    if _ORIG[0] is None:
        _ORIG[0] = ms.SegGptLayer.forward
        ms.SegGptLayer.forward = _patched_layer_forward


def load_model(dev):
    from transformers import SegGptForImageSegmentation
    install_patch()
    return SegGptForImageSegmentation.from_pretrained("BAAI/seggpt-vit-large", local_files_only=True).to(dev).eval()


@torch.no_grad()
def predict(model, P_img, P_msk, Q, amp=True, max_items=24, grouped=True):
    """P_img (G,k,3,H,W) [0,1]; P_msk (G,k,H,W) bool; Q (G,3,H,W). Each of the G groups is one episode with k prompts (feature
    ensemble inside the group). Returns soft prediction (G,H,W) float32 (bottom canvas, un-normalised, channel mean)."""
    G, k = P_img.shape[:2]
    mean, std = MEAN.to(P_img.device), STD.to(P_img.device)
    gm = max(1, max_items // k)
    outs = []
    for s in range(0, G, gm):
        e = min(G, s + gm); g = e - s; B = g * k
        xp = P_img[s:e].reshape(B, 3, S, S)
        yp = P_msk[s:e].reshape(B, 1, S, S).float().expand(B, 3, S, S)
        xq = Q[s:e].repeat_interleave(k, 0)
        _GK[0], _GK[1] = (k, g) if grouped else (None, None)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out = model.model(pixel_values=(xq - mean) / std, prompt_pixel_values=(xp - mean) / std,
                                  prompt_masks=(yp - mean) / std, feature_ensemble=(k >= 2))
                ih = torch.cat(out.intermediate_hidden_states, dim=-1)[::k]    # one canvas per group (all k are identical)
                pm = model.decoder(ih)
        finally:
            _GK[0] = None
        canvas = pm.float()[:, :, S:, :]
        outs.append((canvas * std + mean).clamp(0, 1).mean(1))
    return torch.cat(outs)


@torch.no_grad()
def predict_reference(model, P_img, P_msk, Q, amp=True):
    """Reference: UNPATCHED model, ordinary HF forward (whole-batch ensemble), ONE episode at a time."""
    mean, std = MEAN.to(P_img.device), STD.to(P_img.device)
    outs = []
    for g in range(P_img.shape[0]):
        k = P_img.shape[1]
        xp = P_img[g]; yp = P_msk[g][:, None].float().expand(k, 3, S, S); xq = Q[g][None].expand(k, 3, S, S)
        _GK[0] = None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(pixel_values=(xq - mean) / std, prompt_pixel_values=(xp - mean) / std,
                        prompt_masks=(yp - mean) / std, feature_ensemble=(k >= 2))
        outs.append((out.pred_masks.float()[:1, :, S:, :] * std + mean).clamp(0, 1).mean(1))
    return torch.cat(outs)


def make_pred_fn(model, amp, max_items):
    return lambda P, Pm, Q: predict(model, P, Pm, Q, amp=amp, max_items=max_items)


# ------------------------------------------------------------------------------------------------ one episode batch
def compute_batch(pred_fn, X, M, do_loo=True, actions=CHEAP, with_flip=True):
    """X (E,4,3,H,W) already shifted, M (E,4,H,W) bool. Returns err {action: (E,)}, loo {action: (E,3)} (BOTH only)."""
    D, Q, Dm, Qm = X[:, :3], X[:, 3], M[:, :3], M[:, 3]
    err, loo, soft = {}, {}, {}
    for a in actions:
        prompts, q, RD = action_inputs(a, D, Q)
        s = pred_fn(prompts, Dm, q)
        soft[a] = s; err[a] = iou_err(s > 0.5, Qm)
        if do_loo:
            cols = []
            for i in range(3):
                P, Pm, q_i, gt = loo_inputs(prompts, RD, Dm, i)
                cols.append(iou_err(pred_fn(P, Pm, q_i) > 0.5, gt))
            loo[a] = torch.stack(cols, 1)
    if with_flip:
        s2 = pred_fn(D.flip(-1), Dm.flip(-1), Q.flip(-1)).flip(-1)
        err["tta_flip"] = iou_err((0.5 * (soft["icl"] + s2)) > 0.5, Qm)
    return err, loo


def run_cell_chunks(fss, model, eps, kind, val, cond, do_loo, chunk_dir, tag, chunk, ep_batch, amp, max_items, ep_offset=0):
    """Per-cell result chunks over episode blocks, atomic + resumable. Returns {'err':{a:(n,)}, 'loo':{a:(n,3)}}."""
    pred_fn = make_pred_fn(model, amp, max_items)
    key = cell_key(kind, val).replace(":", "_")
    parts = []
    for c0 in range(0, len(eps), chunk):
        sub = eps[c0:c0 + chunk]
        path = os.path.join(chunk_dir, "%s__%s__%s__%d.pt" % (tag, cond, key, c0))
        if os.path.exists(path):
            parts.append(torch.load(path)); continue
        errs, loos = {a: [] for a in ACTS}, {a: [] for a in CHEAP}
        t0 = time.time()
        for b0 in range(0, len(sub), ep_batch):
            bs = sub[b0:b0 + ep_batch]
            X, M = load_batch(fss, bs, "cuda")
            ep_idx = list(range(ep_offset + c0 + b0, ep_offset + c0 + b0 + len(bs)))
            Xs = apply_shift(X, ep_idx, kind, val, cond)
            e, l = compute_batch(pred_fn, Xs, M, do_loo=do_loo)
            for a in e: errs[a].append(e[a].cpu())
            for a in l: loos[a].append(l[a].cpu())
        part = {"err": {a: torch.cat(v) for a, v in errs.items() if v},
                "loo": {a: torch.cat(v) for a, v in loos.items() if v}, "sec": time.time() - t0}
        save_atomic(part, path)
        parts.append(part)
        log("chunk %s %s %s eps[%d:%d] %.1fs" % (tag, cond, cell_key(kind, val), c0, c0 + len(sub), part["sec"]))
    return {"err": {a: torch.cat([p["err"][a] for p in parts]) for a in parts[0]["err"]},
            "loo": {a: torch.cat([p["loo"][a] for p in parts]) for a in parts[0]["loo"]}}


# ------------------------------------------------------------------------------------------------ part: checks
def loo_unit_test():
    """Synthetic episodes: m0 = A, m1 = B, m2 = A xor B. A fake model returns xor of its 2 prompt masks, so demo i's mask is
    recovered exactly iff the prompts are the OTHER two demos. Images are constant planes (id/4) so that prompt/query image
    identity is checked too. Runs the real compute_batch/loo_inputs plumbing (batched over E episodes)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E = 3
    rng = np.random.RandomState(0)
    X = torch.zeros(E, 4, 3, S, S, device=dev); M = torch.zeros(E, 4, S, S, dtype=torch.bool, device=dev)
    for e in range(E):
        A = torch.from_numpy(rng.rand(S, S) > 0.5).to(dev); B = torch.from_numpy(rng.rand(S, S) > 0.7).to(dev)
        M[e, 0], M[e, 1], M[e, 2] = A, B, A ^ B
        M[e, 3] = A | B
        for s in range(4): X[e, s] = (s + 1) / 4.0
    calls = []

    def fake(P, Pm, Q):
        calls.append((P.shape[1], P.mean((2, 3, 4))[0].tolist(), float(Q.mean((1, 2, 3))[0])))
        if P.shape[1] == 2: return (Pm[:, 0] ^ Pm[:, 1]).float()
        return Pm[:, 0].float()
    err, loo = compute_batch(fake, X, M, do_loo=True)
    res = {"loo_err_max_all_actions": max(float(v.max()) for v in loo.values())}
    # image/query identity for action icl: the first three k=2 calls are icl LOO i = 0, 1, 2
    k2 = [c for c in calls if c[0] == 2][:3]
    exp = [([0.5, 0.75], 0.25), ([0.25, 0.75], 0.5), ([0.25, 0.5], 0.75)]
    res["icl_prompt_query_ids_ok"] = all(np.allclose(c[1], x[0]) and abs(c[2] - x[1]) < 1e-6 for c, x in zip(k2, exp))
    # negative control: a wrong LOO (prompts include the held-out demo) must NOT recover the mask
    def bad_loo(prompts, RD, Dm, i):
        others = [(i + 1) % 3, i]
        return prompts[:, others], Dm[:, others], RD[:, i], Dm[:, i]
    global loo_inputs
    good = loo_inputs; loo_inputs = bad_loo
    try:
        _, loo_bad = compute_batch(fake, X, M, do_loo=True, actions=["icl"], with_flip=False)
    finally:
        loo_inputs = good
    res["negative_control_err_min"] = float(loo_bad["icl"].min())
    res["ok"] = bool(res["loo_err_max_all_actions"] == 0.0 and res["icl_prompt_query_ids_ok"] and res["negative_control_err_min"] > 0)
    return res


def part_checks(args, P):
    dev = "cuda"
    fss = FSS()
    out = {"data": fss.integrity()}
    log("data integrity", out["data"])
    out["loo_unit_test"] = loo_unit_test(); log("loo unit test", out["loo_unit_test"])
    model = load_model(dev)
    from transformers import SegGptImageProcessor
    pr = SegGptImageProcessor.from_pretrained("BAAI/seggpt-vit-large", local_files_only=True)
    out["norm_matches_processor"] = bool(np.allclose(pr.image_mean, MEAN.flatten().tolist()) and np.allclose(pr.image_std, STD.flatten().tolist()))
    # restoration determinism
    eps = make_episodes(fss, "SMOKE")[:(3 if args.smoke else 4)]
    X, M = load_batch(fss, eps, dev)
    Xs = apply_shift(X, list(range(len(eps))), "noise", .08, "both")
    det = {}
    for nm in RESTORE:
        det[nm] = bool((restore(nm, Xs) == restore(nm, Xs)).all())
    det["noise_repeatable"] = bool((apply_shift(X, list(range(len(eps))), "noise", .08, "both") == Xs).all())
    out["deterministic"] = det
    Xf = X  # load_batch output (quantised)
    qt = {"max_levels_per_channel": int(max(len(torch.unique(Xf[:, :, c])) for c in range(3))),
          "clean_q_dev_le_1_510": True}
    # float (unquantised) reference of the same images: re-load without q8
    Xr = []
    for _, rows in eps:
        xs = []
        for r in rows:
            im, _ = fss.get(r)
            x = torch.from_numpy(im).permute(2, 0, 1)[None].float().div(255).to(dev)
            xs.append(F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)[0])
        Xr.append(torch.stack(xs))
    Xr = torch.stack(Xr)
    qt["clean_q_dev_le_1_510"] = bool((Xf - Xr.clamp(0, 1)).abs().max().item() <= 1 / 510 + 1e-6)
    for kind, val in (("dark", .012), ("haze", .98), ("noise", .4), ("blur", 8)):
        assert_q8(apply_shift(X, list(range(len(eps))), kind, val, "both"))
        assert_q8(apply_shift(X, list(range(len(eps))), kind, val, "query"))
    qt["ok"] = bool(qt["max_levels_per_channel"] <= 256 and qt["clean_q_dev_le_1_510"])
    out["quantisation"] = qt; log("quantisation", qt)
    # batched-ensemble equivalence on the SMOKE block
    eq = {}
    for k in (3, 2):
        for amp in (False, True):
            D = Xs[:, :k]; Dm = M[:, :k]; Q = Xs[:, 3]
            ref = predict_reference(model, D, Dm, Q, amp=amp)
            bat = predict(model, D, Dm, Q, amp=amp, max_items=args.max_items)
            bat1 = torch.cat([predict(model, D[g:g + 1], Dm[g:g + 1], Q[g:g + 1], amp=amp) for g in range(len(eps))])
            unp = predict(model, D, Dm, Q, amp=amp, max_items=args.max_items, grouped=False)   # NEGATIVE control: whole-batch mean
            iou_agree = lambda a, b: float(1 - iou_err(a > .5, b > .5).mean())
            r = {"max_abs_diff_batched_vs_ref": float((bat - ref).abs().max()),
                 "max_abs_diff_G1_vs_ref": float((bat1 - ref).abs().max()),
                 "mask_iou_agreement_batched_vs_ref": iou_agree(bat, ref),
                 "negative_control_max_abs_diff_unpatched_batch_vs_ref": float((unp - ref).abs().max()),
                 "negative_control_mask_iou_agreement": iou_agree(unp, ref)}
            eq["k%d_%s" % (k, "bf16" if amp else "fp32")] = r
            log("equivalence k=%d %s" % (k, "bf16" if amp else "fp32"), r)
    out["equivalence"] = eq
    fp = [eq["k%d_fp32" % k]["max_abs_diff_batched_vs_ref"] for k in (3, 2)]
    bf = [eq["k%d_bf16" % k]["mask_iou_agreement_batched_vs_ref"] for k in (3, 2)]
    out["equivalence_ok"] = bool(max(fp) < 1e-3 and min(bf) >= 0.99)
    out["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    out["ok"] = bool(out["data"]["ok"] and out["loo_unit_test"]["ok"] and out["equivalence_ok"] and all(det.values()) and qt["ok"])
    json_atomic(out, P["checks"])
    log("checks ok =", out["ok"], "peak mem GB %.1f" % out["max_mem_gb"])
    return 0 if out["ok"] else 2


# ------------------------------------------------------------------------------------------------ part: cal
def grids(args):
    return {k: (v[:2] if args.smoke else v) for k, v in GRIDS.items()}


def part_cal(args, P):
    dev = "cuda"
    check_freeze(args, P)
    fss = FSS(); model = load_model(dev)
    eps = make_episodes(fss, "SMOKE" if args.smoke else "CAL")
    if args.smoke: eps = eps[:args.smoke_eps]
    gr = grids(args)
    res = {}
    def icl_iou(kind, val):
        pred_fn = make_pred_fn(model, True, args.max_items)
        key = cell_key(kind, val).replace(":", "_")
        path = os.path.join(P["chunks"], "cal__both__%s.pt" % key)
        if os.path.exists(path): return torch.load(path)
        out = []
        for b0 in range(0, len(eps), args.ep_batch):
            bs = eps[b0:b0 + args.ep_batch]
            X, M = load_batch(fss, bs, dev)
            Xs = apply_shift(X, list(range(b0, b0 + len(bs))), kind, val, "both")
            err, _ = compute_batch(pred_fn, Xs, M, do_loo=False, actions=["icl"], with_flip=False)
            out.append((1 - err["icl"]).cpu())
        t = torch.cat(out); save_atomic(t, path); log("cal", cell_key(kind, val), "mean IoU %.4f" % t.mean()); return t
    clean = icl_iou(None, None)
    anchor = float(clean.mean())
    cal = {"n_episodes": len(eps), "clean_iou": anchor, "paper_oneshot_miou": PAPER_FSS1000_ONESHOT_MIOU, "kinds": {}}
    sev = {"clean_anchor_iou": anchor, "paper_oneshot_miou": PAPER_FSS1000_ONESHOT_MIOU, "anchor_tol_points": ANCHOR_TOL,
           "anchor_ok": bool(abs(anchor - G0_CLEAN_CAL_IOU) * 100 <= ANCHOR_G0_TOL_POINTS),
           "g0_clean_cal_iou": G0_CLEAN_CAL_IOU, "anchor_g0_tol_points": ANCHOR_G0_TOL_POINTS, "kinds": {}, "log": []}
    for kind, vals in gr.items():
        rows = []
        for v in vals:
            iou = icl_iou(kind, v)
            rows.append({"value": v, "mean_iou": float(iou.mean()), "drop": float(clean.mean() - iou.mean())})
        cal["kinds"][kind] = rows
        chosen = {}
        for j, tg in enumerate(TARGETS, 1):
            hit = next((r["value"] for r in rows if r["drop"] >= tg), None)   # mildest grid value (list order) reaching the target
            if hit is None:
                hit = vals[-1]; sev["log"].append("%s severity %d: target drop %.2f not reached (max drop %.3f); using largest grid value %g"
                                                  % (kind, j, tg, max(r["drop"] for r in rows), hit))
            chosen[str(j)] = hit
        if len(set(chosen.values())) < 3:
            sev["log"].append("%s: duplicate severities %s (kept; cells pooled once)" % (kind, chosen))
        sev["kinds"][kind] = chosen
    json_atomic(cal, P["cal"]); json_atomic(sev, P["sev"])
    log("severity", json.dumps(sev["kinds"]), "anchor clean IoU %.4f (paper %.1f) anchor_ok=%s" % (anchor, PAPER_FSS1000_ONESHOT_MIOU, sev["anchor_ok"]))
    return 0


def check_freeze(args, P):
    if args.smoke: return
    h = hashlib.sha256(open(PLAN, "rb").read()).hexdigest()
    if os.path.exists(P["freeze"]):
        have = open(P["freeze"]).read().split()[0]
        assert have == h, "PLAN_D1A_G0B.md differs from runs/g0b_freeze.txt (%s vs %s)" % (have, h)
    else:
        with open(P["freeze"], "w") as f:
            f.write("%s  PLAN_D1A_G0B.md (sha256), frozen %s before the first outcome run\n%s  g0b.py (sha256 at freeze)\n" % (
                h, time.strftime("%F %T"), hashlib.sha256(open(__file__, "rb").read()).hexdigest()))
        log("wrote", P["freeze"])


# ------------------------------------------------------------------------------------------------ part: run
def cell_lists(sev):
    """Returns seen_cells (unique shifted keys of dark/haze/noise), blur_cells (unique), sev_map {kind:{j:key}}."""
    seen, blur, smap = [], [], {}
    for kind in SEEN + ["blur"]:
        smap[kind] = {}
        for j in ("1", "2", "3"):
            k = cell_key(kind, sev["kinds"][kind][j]); smap[kind][j] = k
            tgt = blur if kind == "blur" else seen
            if k not in tgt: tgt.append(k)
    return seen, blur, smap


@torch.no_grad()
def timing(fss, model, eps, args, path):
    if os.path.exists(path): return torch.load(path)
    dev = "cuda"; n = min(len(eps), 32)
    names = CHEAP + ["tta_flip", "den_loo_one_action"]
    t = torch.zeros(n, len(names))
    def sync(): torch.cuda.synchronize()
    amp = True
    for pass_ in range(2):    # pass 0 = warm-up (3 episodes), pass 1 = timed
        rng_eps = range(min(3, n)) if pass_ == 0 else range(n)
        for e in rng_eps:
            X, M = load_batch(fss, [eps[e]], dev)
            D, Q, Dm, Qm = X[:, :3], X[:, 3], M[:, :3], M[:, 3]
            for ai, a in enumerate(CHEAP):
                sync(); t0 = time.perf_counter()
                prompts, q, RD = action_inputs(a, D, Q)
                s = predict(model, prompts, Dm, q, amp=amp)
                _ = iou_err(s > .5, Qm); sync()
                if pass_: t[e, ai] = (time.perf_counter() - t0) * 1000
            sync(); t0 = time.perf_counter()
            s1 = predict(model, D, Dm, Q, amp=amp); s2 = predict(model, D.flip(-1), Dm.flip(-1), Q.flip(-1), amp=amp).flip(-1)
            _ = iou_err(((s1 + s2) / 2) > .5, Qm); sync()
            if pass_: t[e, len(CHEAP)] = (time.perf_counter() - t0) * 1000
            sync(); t0 = time.perf_counter()
            prompts, q, RD = action_inputs("m_gamma", D, Q)
            for i in range(3):
                P_, Pm_, q_i, gt = loo_inputs(prompts, RD, Dm, i)
                _ = iou_err(predict(model, P_, Pm_, q_i, amp=amp) > .5, gt)
            sync()
            if pass_: t[e, len(CHEAP) + 1] = (time.perf_counter() - t0) * 1000
    out = {"names": names, "ms": t, "note": "batch 1 (one episode, k prompts as the ensemble batch), clean images, bf16, after warm-up; includes preprocessing"}
    save_atomic(out, path)
    log("timing ms/episode (mean):", {a: round(float(t[:, i].mean()), 1) for i, a in enumerate(names)})
    return out


def part_run(args, P):
    dev = "cuda"
    check_freeze(args, P)
    sev = json.load(open(P["sev"]))
    if not args.smoke and not sev["anchor_ok"]:
        log("anchor not ok; refusing to run G0"); return 3
    fss = FSS(); model = load_model(dev)
    eps = make_episodes(fss, "SMOKE" if args.smoke else "G0B")
    if args.smoke: eps = eps[:args.smoke_eps]
    seen, blur, smap = cell_lists(sev)
    cells_both = [None] + seen + blur
    tm = timing(fss, model, eps, args, os.path.join(P["chunks"], "timing.pt"))
    err, loo = {"both": {}, "query": {}}, {"both": {}, "query": {}}
    eps_q = eps[:N_QUERY] if not args.smoke else eps
    for cond in ("both", "query"):
        for ck in (["clean"] + seen + blur):
            if cond == "query" and ck == "clean": continue
            kind, val = key_parse(ck)
            r = run_cell_chunks(fss, model, eps if cond == "both" else eps_q, kind, val, cond,
                                do_loo=(cond == "both" and ck not in blur), chunk_dir=P["chunks"], tag="g0b",
                                chunk=args.chunk, ep_batch=args.ep_batch, amp=True, max_items=args.max_items, ep_offset=0)
            err[cond][ck] = r["err"]; loo[cond][ck] = r["loo"]
    perep = {"err": err, "loo": loo, "timing": tm, "seen_cells": seen, "blur_cells": blur, "sev_map": smap,
             "classes": [c for c, _ in eps], "rows": [r for _, r in eps], "n": len(eps), "severity": sev,
             "max_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
    save_atomic(perep, P["perep"])
    log("run done; perep saved; peak mem GB %.1f" % perep["max_mem_gb"])
    return 0


# ------------------------------------------------------------------------------------------------ part: analyze
def boot_stats(E, L, B, seed):
    """E (n,C,A) cheap-action errors; L (n,C,A) mean LOO errors or None. Episodes are the bootstrap clusters; BFA and CBF are
    re-chosen inside each resample. Row 0 of every array is the point estimate (full sample)."""
    n, C, A = E.shape
    rng = np.random.RandomState(seed)
    W = np.zeros((B + 1, n)); W[0] = 1.0 / n
    for b in range(B): W[b + 1] = np.bincount(rng.randint(0, n, n), minlength=n) / n
    M = np.einsum("bn,nca->bca", W, E)
    pm = lambda arr: np.einsum("bn,nc->b", W, arr) / arr.shape[1]
    icl = M[:, :, 0].mean(1)
    orc_e = E.min(2); orc = pm(orc_e)
    pooled = M.mean(1); bfa_a = pooled.argmin(1); bfa = pooled[np.arange(B + 1), bfa_a]
    cbf = M.min(2).mean(1)
    r = {"icl": icl, "oracle": orc, "bfa": bfa, "cbf": cbf, "bfa_action": bfa_a}
    if L is not None:
        den_sel = L.argmin(2)
        den_e = np.take_along_axis(E, den_sel[..., None], 2)[..., 0]
        r["den"] = pm(den_e); r["den_sel"] = den_sel
    r["oracle_sel"] = E.argmin(2)
    return r


def ci(x):
    return [float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))]


def pool_report(E, L, B, seed):
    r = boot_stats(E, L, B, seed)
    out = {"n_episodes": int(E.shape[0]), "n_cells": int(E.shape[1])}
    for k in ("icl", "oracle", "bfa", "cbf") + (("den",) if L is not None else ()):
        out["err_" + k] = ci(r[k])
    out["oracle_over_icl"] = ci(r["oracle"] / r["icl"])
    out["oracle_over_bfa"] = ci(r["oracle"] / r["bfa"])
    out["bfa_minus_icl"] = ci(r["bfa"] - r["icl"])
    gain = r["icl"] - r["oracle"]
    sh = lambda x: (r["icl"] - x) / np.where(gain > 1e-9, gain, np.nan)
    out["bfa_share_of_oracle_gain"] = ci(sh(r["bfa"])); out["cbf_share_of_oracle_gain"] = ci(sh(r["cbf"]))
    if L is not None:
        out["den_minus_icl"] = ci(r["den"] - r["icl"]); out["den_minus_bfa"] = ci(r["den"] - r["bfa"])
        out["den_minus_cbf"] = ci(r["den"] - r["cbf"])
        out["den_share_of_oracle_gain"] = ci(sh(r["den"]))
        out["den_pick_frac"] = {a: float((r["den_sel"] == i).mean()) for i, a in enumerate(CHEAP)}
    out["oracle_pick_frac"] = {a: float((r["oracle_sel"] == i).mean()) for i, a in enumerate(CHEAP)}
    out["bfa_action_point"] = CHEAP[int(r["bfa_action"][0])]
    out["bfa_action_frac_boot"] = {a: float((r["bfa_action"][1:] == i).mean()) for i, a in enumerate(CHEAP)}
    return out


def arrays(perep, cond, cells, with_loo=True):
    E = np.stack([np.stack([perep["err"][cond][c][a].numpy().astype(np.float64) for a in CHEAP], 1) for c in cells], 1)
    L = None
    if cond == "both" and with_loo and all(perep["loo"][cond].get(c) for c in cells):   # blur cells carry no LOO
        L = np.stack([np.stack([perep["loo"][cond][c][a].numpy().astype(np.float64).mean(1) for a in CHEAP], 1) for c in cells], 1)
    return E, L


def part_analyze(args, P):
    perep = torch.load(P["perep"])
    B = args.boot
    seen, blur = perep["seen_cells"], perep["blur_cells"]
    out = {"n_episodes": perep["n"], "n_boot": B, "severity": perep["severity"], "seen_cells": seen, "blur_cells": blur,
           "paper_oneshot_miou": PAPER_FSS1000_ONESHOT_MIOU}
    if os.path.exists(P["checks"]): out["checks"] = json.load(open(P["checks"]))
    out["calibration"] = json.load(open(P["cal"])) if os.path.exists(P["cal"]) else None
    out["decision"] = {}
    rep = {}
    for cond in ("both", "query"):
        rep[cond] = {"seen_pool": pool_report(*arrays(perep, cond, seen), B, 11),
                     "blur_pool": pool_report(*arrays(perep, cond, blur, with_loo=False), B, 12)}
    rep["both"]["clean"] = pool_report(*arrays(perep, "both", ["clean"]), B, 13)
    for i, kind in enumerate(SEEN):   # per-kind pools (reported only, PLAN_D1A_G0B.md §4)
        kc = [c for c in seen if c.startswith(kind + ":")]
        rep["both"]["kind_" + kind] = pool_report(*arrays(perep, "both", kc), B, 20 + i)
    # clean cell is shared by QUERY (demos and query are both clean there)
    out["report"] = rep
    pb = rep["both"]["seen_pool"]; pc = rep["both"]["clean"]
    c1 = pb["err_oracle"][0] <= 0.9 * pb["err_icl"][0]
    c2 = pb["den_minus_icl"][2] < 0
    c3 = pb["err_oracle"][0] <= 0.9 * pb["err_bfa"][0]
    c4 = pb["den_minus_bfa"][2] < 0
    per_ep = pb["den_minus_cbf"][2] < 0
    out["decision"] = {"i_oracle_headroom": bool(c1), "ii_den_beats_icl": bool(c2), "iii_beyond_bfa_reported": bool(c3),
                       "iv_den_beats_bfa": bool(c4), "den_beats_cbf": bool(per_ep), "G0b_pass": bool(c1 and c4)}
    out["clean_floor"] = {"oracle_over_icl_clean": pc["oracle_over_icl"], "oracle_over_bfa_clean": pc["oracle_over_bfa"],
                          "floor_adjusted_oracle_over_icl": pb["oracle_over_icl"][0] - pc["oracle_over_icl"][0]}
    # rows evaluated in order (PLAN_D1A_G0B.md §4); (iv) implies (ii) because BFA <= icl in every resample
    if c1 and c4:
        o = ("G0b PASSES (per-episode: den beats CBF): write the selector-stage plan (RESERVE)." if per_ep else
             "G0b PASSES (shift detection expected: den does not beat CBF): write the selector-stage plan (RESERVE).")
    elif c1 and c2: o = "(i)+(ii), not (iv): an always-on cheap action (BFA, or CBF if shift detection is cheap) captures the reachable headroom; no selector stage."
    elif c1: o = "(i) only: headroom exists but is not reachable from demo evidence."
    else: o = "Not (i): no cheap headroom for SegGPT under these shifts; TTT-type actions remain the only lever."
    out["decision"]["outcome"] = o
    # per-cell tables
    cells_all = ["clean"] + seen + blur
    tab = {}
    for cond in ("both", "query"):
        tab[cond] = {}
        for c in cells_all:
            if c not in perep["err"][cond]: continue
            E, L = arrays(perep, cond, [c]); E, L = E[:, 0], (None if L is None else L[:, 0])
            row = {a: float(perep["err"][cond][c][a].mean()) for a in ACTS}
            row["oracle"] = float(E.min(1).mean())
            row["cbf_action"] = CHEAP[int(E.mean(0).argmin())]
            if L is not None: row["den"] = float(np.take_along_axis(E, L.argmin(1)[:, None], 1).mean())
            tab[cond][c] = row
    out["per_cell"] = tab
    # tta_flip pooled
    out["tta_flip"] = {cond: {"seen_pool_err": float(np.mean([perep["err"][cond][c]["tta_flip"].mean().item() for c in seen])),
                              "icl_seen_pool_err": float(np.mean([perep["err"][cond][c]["icl"].mean().item() for c in seen]))}
                       for cond in ("both", "query")}
    # costs
    tm = perep["timing"]; ms = tm["ms"].numpy(); names = tm["names"]
    mean_ms = {a: float(ms[:, i].mean()) for i, a in enumerate(names)}
    out["timing_ms_per_episode"] = mean_ms
    out["cost"] = {"cheap_set_canvas_forward_ratio": {a: 1.0 for a in CHEAP}, "tta_flip_ratio": 2.0,
                   "den_total_icl_units": 1 + 7 * 3 * 2 / 3.0, "den_loo_note": "21 LOO groups of k=2 prompts vs icl k=3: 14 icl-units by prompt-forward count",
                   "den_total_ms_measured": mean_ms["icl"] + 7 * mean_ms["den_loo_one_action"],
                   "icl_ms": mean_ms["icl"], "den_over_icl_measured": (mean_ms["icl"] + 7 * mean_ms["den_loo_one_action"]) / mean_ms["icl"]}
    json_atomic(out, P["out"])
    write_md(out, P["md"])
    log("decision:", out["decision"])
    return 0


def fmt(x): return "%.4f [%.4f, %.4f]" % tuple(x)


def write_md(o, path):
    L = []
    d = o["decision"]
    L += ["# D1-A G0b summary", "", "Episodes n=%d, bootstrap resamples %d (clusters = episodes, BFA/CBF re-chosen per resample)." % (o["n_episodes"], o["n_boot"]),
          "", "## Decision (BOTH, pooled over %d unique seen shifted cells)" % len(o["seen_cells"]), "",
          "- (i) oracle headroom: **%s**; (ii) den < icl: **%s**; (iv) den < BFA: **%s**; (iii, reported) oracle <= .9 BFA: %s; den < CBF: %s" % (
              d["i_oracle_headroom"], d["ii_den_beats_icl"], d["iv_den_beats_bfa"], d["iii_beyond_bfa_reported"], d["den_beats_cbf"]),
          "- Outcome: %s" % d["outcome"], "- Clean floor: %s" % json.dumps(o["clean_floor"]), ""]
    sp = o["report"]["both"]["seen_pool"]
    L += ["| quantity | point [95% CI] |", "|---|---|"]
    for k in ("err_icl", "err_oracle", "err_bfa", "err_cbf", "err_den", "oracle_over_icl", "oracle_over_bfa", "bfa_minus_icl", "den_minus_icl",
              "den_minus_bfa", "den_minus_cbf", "bfa_share_of_oracle_gain", "cbf_share_of_oracle_gain", "den_share_of_oracle_gain"):
        L.append("| %s | %s |" % (k, fmt(sp[k])))
    L += ["", "BFA point: `%s`; oracle picks %s; den picks %s." % (sp["bfa_action_point"], json.dumps({k: round(v, 3) for k, v in sp["oracle_pick_frac"].items()}),
                                                              json.dumps({k: round(v, 3) for k, v in sp["den_pick_frac"].items()})), ""]
    L += ["## Other pools", ""]
    for cond in ("both", "query"):
        for nm in ("seen_pool", "blur_pool") + (("clean", "kind_dark", "kind_haze", "kind_noise") if cond == "both" else ()):
            r = o["report"][cond][nm]
            L.append("- %s/%s: icl %.4f, oracle %.4f, BFA %.4f, CBF %.4f%s" % (cond, nm, r["err_icl"][0], r["err_oracle"][0], r["err_bfa"][0], r["err_cbf"][0],
                     (", den %.4f, den-icl %s, den-BFA %s" % (r["err_den"][0], fmt(r["den_minus_icl"]), fmt(r["den_minus_bfa"]))) if "err_den" in r else " (den n/a: no LOO for this pool)"))
    L += ["", "## Per-cell mean error (rows = cells)", ""]
    for cond in ("both", "query"):
        L += ["### %s" % cond.upper(), "", "| cell | " + " | ".join(ACTS) + " | oracle | den | CBF action |", "|" + "---|" * (len(ACTS) + 4)]
        for c, row in o["per_cell"][cond].items():
            L.append("| %s | " % c + " | ".join("%.3f" % row[a] for a in ACTS) + " | %.3f | %s | %s |" % (row["oracle"], ("%.3f" % row["den"]) if "den" in row else "-", row["cbf_action"]))
        L.append("")
    L += ["## tta_flip (seen pool mean error)", "", json.dumps(o["tta_flip"]), "", "## Severity", "", "```", json.dumps(o["severity"]["kinds"]), json.dumps(o["severity"]["log"]), "```", "",
          "Clean anchor IoU %.4f vs paper one-shot %.1f." % (o["severity"]["clean_anchor_iou"], o["paper_oneshot_miou"]), "",
          "## Cost", "", "```", json.dumps(o["cost"]), json.dumps(o["timing_ms_per_episode"]), "```"]
    with open(path, "w") as f: f.write("\n".join(L))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["checks", "cal", "run", "analyze", "bench"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke_eps", type=int, default=3)
    ap.add_argument("--boot", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=50, help="episodes per saved chunk")
    ap.add_argument("--ep_batch", type=int, default=4, help="episodes per GPU batch")
    ap.add_argument("--max_items", type=int, default=12, help="G*k prompt items per forward (transformer batch = 2x this)")
    ap.add_argument("--mem_gb", type=float, default=16.0, help="hard cap on this process's CUDA allocator")
    ap.add_argument("--bench_eps", type=int, default=16)
    args = ap.parse_args()
    if args.boot is None: args.boot = 50 if args.smoke else 2000
    P = paths(args.smoke)
    if args.part != "analyze":
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb * 2 ** 30 / tot))
    torch.backends.cuda.matmul.allow_tf32 = False
    rc = {"checks": part_checks, "cal": part_cal, "run": part_run, "analyze": part_analyze, "bench": part_bench}[args.part](args, P)
    sys.exit(rc)


def part_bench(args, P):
    """Timing benchmark for the GPU-h extrapolation (not part of the queue): CAL-sized episodes, BOTH, one cell, all actions + LOO + flip."""
    dev = "cuda"
    fss = FSS(); model = load_model(dev)
    eps = make_episodes(fss, "CAL")[:args.bench_eps]
    pred_fn = make_pred_fn(model, True, args.max_items)
    res = {}
    for kind, val in ((None, None), ("dark", .4)):
        torch.cuda.synchronize(); t0 = None; ts = []
        for rep in range(2):                                   # rep 0 warm-up
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for b0 in range(0, len(eps), args.ep_batch):
                bs = eps[b0:b0 + args.ep_batch]; X, M = load_batch(fss, bs, dev)
                Xs = apply_shift(X, list(range(b0, b0 + len(bs))), kind, val, "both")
                compute_batch(pred_fn, Xs, M, do_loo=True)
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        res[cell_key(kind, val)] = {"sec_for_eps": ts[1], "n_eps": len(eps), "sec_per_ep_cell_both": ts[1] / len(eps)}
        log("bench", cell_key(kind, val), res[cell_key(kind, val)])
    res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    json_atomic(res, os.path.join(P["runs"], "g0b_bench.json"))
    log(res)
    return 0


if __name__ == "__main__":
    main()
