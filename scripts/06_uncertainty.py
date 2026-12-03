"""
06_uncertainty.py  -  can the segmenter tell, WITHOUT ground truth, how good its own segmentation is?

For every evaluation patient and every one of the 15 sequence subsets, the trained segmenter is run
T times (test-time flips + MC dropout). From the T probability maps we get, per region (WT/TC/ET):
    soft_dice     label-free Dice estimate: 2*sum(p*mask) / (sum p + sum mask)
    sample_dice   mean agreement (Dice) between each sample's mask and the consensus mask
    ent_in        mean predictive entropy in the tumour neighbourhood        (total uncertainty)
    mi_in         mean mutual information in the same area                 (model / epistemic part)
    unc_frac      uncertain voxels (0.2 < p < 0.8) per predicted tumour voxel
    vol           predicted volume (voxels)
plus the TRUE Dice for comparison. These features feed 07_gain_predictor.py (label-free stopping).

Experiment E8 (calibration): does uncertainty track real error?
    - Spearman correlation of every feature with true Dice, per region (pooled, and within subset)
    - voxel reliability diagram + expected calibration error (ECE)

Kaggle: GPU T4 x2, attach gliomacache + the segmenter run output. Save & Run All. ~2-3 h for label+val.
    !python scripts/06_uncertainty.py --ckpt /kaggle/input/<seg-run>/runs/seg_segresnet/best.pt
    (add --final once, at the end, for the locked test split)

Outputs in /kaggle/working/uncertainty/:
    feats/<split>/<subject>.csv         resumable per-patient rows
    features_<split>.csv                one row per (subject, subset, region)
    maps/<split>/<subject>.npz          half-resolution uint8 maps (15, 3, ...): prob and entropy (for 07 + 3D viewer)
    calib_<split>.csv                   reliability bins per (subset size, region)
    report_<split>.txt                  E8 summary
"""

import argparse, os, sys, time, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import GliomaDataset, find_cache, load_splits, release_memory, SUBSETS, REGIONS, subset_name
from monai.networks.nets import SegResNet, UNet
from monai.inferers import sliding_window_inference

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--splits", default="label,val")
p.add_argument("--final", action="store_true", help="also process the locked test split")
p.add_argument("--samples", type=int, default=8, help="flips x MC-dropout passes per subset")
p.add_argument("--no-mc", action="store_true", help="flips only, dropout off")
p.add_argument("--crop", type=int, default=128)
p.add_argument("--overlap", type=float, default=0.25)
p.add_argument("--no-maps", action="store_true")
p.add_argument("--cache-root", default="/kaggle/input")
p.add_argument("--out", default="/kaggle/working/uncertainty")
p.add_argument("--max", type=int, default=0, help="limit patients per split (smoke test)")
a = p.parse_args()
splits_to_run = a.splits.split(",") + (["test"] if a.final else [])
if "test" in a.splits.split(","):
    raise SystemExit("The test split is locked. Use --final only for the final evaluation.")

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LN2 = float(np.log(2))
BINS = np.linspace(0, 1, 11)
FLIPS = [(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]

# ---------------- model ----------------
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
model_name = ck["config"]["model"]
net = (SegResNet(spatial_dims=3, in_channels=8, out_channels=3, init_filters=16,
                 blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.2)
       if model_name == "segresnet" else
       UNet(spatial_dims=3, in_channels=8, out_channels=3, channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2), num_res_units=2, dropout=0.2))
net.load_state_dict(ck["model"]); net.to(dev).eval()
if not a.no_mc:                                   # MC dropout: dropout layers stay stochastic at test time
    n_drop = 0
    for m in net.modules():
        if "Dropout" in type(m).__name__:
            m.train(); n_drop += 1
    print(f"MC dropout on {n_drop} layers")
fwd = torch.nn.DataParallel(net) if torch.cuda.device_count() > 1 else net
cache = find_cache(a.cache_root); sp = load_splits(cache)
print(f"model {model_name} epoch {ck.get('epoch')} | splits {splits_to_run} | T={a.samples} | device {dev}")


def h(p_):                                        # binary entropy in bits
    p_ = p_.clamp(1e-6, 1 - 1e-6)
    return -(p_ * p_.log() + (1 - p_) * (1 - p_).log()) / LN2


def nest(m):
    m[1] &= m[0]; m[2] &= m[1]
    return m


def dice(x, y):
    s = x.sum() + y.sum()
    return 1.0 if s == 0 else float(2 * (x & y).sum() / s)


@torch.no_grad()
def mc_predict(img):
    """img (8,X,Y,Z) -> mean prob (3,...), mean per-sample entropy (3,...), list of sample masks."""
    x = img[None].to(dev)
    psum = hsum = None; masks = []
    for t in range(a.samples):
        fl = FLIPS[t % len(FLIPS)]
        xi = torch.flip(x, fl) if fl else x
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            lo = sliding_window_inference(xi, (a.crop,) * 3, 4, fwd, overlap=a.overlap)
        pt = torch.sigmoid(lo.float())
        pt = (torch.flip(pt, fl) if fl else pt)[0]
        psum = pt if psum is None else psum + pt
        hsum = h(pt) if hsum is None else hsum + h(pt)
        masks.append(nest(pt > 0.5))
    return psum / a.samples, hsum / a.samples, masks


def half(v):                                      # (3,X,Y,Z) float in [0,1] -> half-res uint8
    v = F.avg_pool3d(v[None], 2, ceil_mode=True)[0]
    return (v.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


for split in splits_to_run:
    ids = sp[split][: a.max] if a.max else sp[split]
    fdir, mdir = f"{a.out}/feats/{split}", f"{a.out}/maps/{split}"
    os.makedirs(fdir, exist_ok=True); os.makedirs(mdir, exist_ok=True)
    calib = np.zeros((4, 3, 10, 3))               # subset size, region, bin, [n, sum p, sum y]
    t0 = time.time()
    for n, sub in enumerate(ids):
        fpath = f"{fdir}/{sub}.csv"
        if os.path.exists(fpath) and os.path.exists(f"{fdir}/{sub}.calib.npy"):
            calib += np.load(f"{fdir}/{sub}.calib.npy"); continue
        full = GliomaDataset(cache, [sub], "eval", subset=SUBSETS[-1])[0]
        truth = full["label"].to(dev).bool()
        brain = (full["image"][:4] != 0).any(0).to(dev)
        rows, pc = [], np.zeros_like(calib); maps_p, maps_h = [], []
        for s in SUBSETS:
            item = GliomaDataset(cache, [sub], "eval", subset=s)[0]
            pbar, hexp, smasks = mc_predict(item["image"])
            mask = nest(pbar > 0.5)
            ent = h(pbar); mi = (ent - hexp).clamp(min=0)
            for r, reg in enumerate(REGIONS):
                pr, mk = pbar[r], mask[r]
                near = (mk | (pr > 0.1)) & brain          # tumour neighbourhood
                nn_ = int(near.sum()); vol = int(mk.sum())
                sd = np.mean([dice(sm[r], mk) for sm in smasks])
                soft = 1.0 if (pr.sum() + vol) == 0 else float(2 * (pr * mk).sum() / (pr.sum() + vol))
                rows.append({"subject": sub, "subset": subset_name(s), "n_seq": len(s), "region": reg,
                             "vol": vol, "soft_dice": soft, "sample_dice": sd,
                             "ent_in": float(ent[r][near].mean()) if nn_ else 0.0,
                             "mi_in": float(mi[r][near].mean()) if nn_ else 0.0,
                             "unc_frac": float(((pr > 0.2) & (pr < 0.8)).sum() / (vol + 1)),
                             "true_dice": dice(mk, truth[r])})
                pv = pr[brain].float(); yv = truth[r][brain].float()
                b = torch.bucketize(pv, torch.tensor(BINS[1:-1], device=dev))
                pc[len(s) - 1, r, :, 0] += torch.bincount(b, minlength=10).cpu().numpy()
                pc[len(s) - 1, r, :, 1] += torch.bincount(b, pv, minlength=10).cpu().numpy()
                pc[len(s) - 1, r, :, 2] += torch.bincount(b, yv, minlength=10).cpu().numpy()
            if not a.no_maps:
                maps_p.append(half(pbar)); maps_h.append(half(ent))
            del pbar, hexp, smasks, mask, ent, mi
        if not a.no_maps:
            np.savez_compressed(f"{mdir}/{sub}.npz", prob=np.stack(maps_p), entropy=np.stack(maps_h))
        pd.DataFrame(rows).to_csv(fpath, index=False); np.save(f"{fdir}/{sub}.calib.npy", pc)
        calib += pc
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        release_memory()
        el = (time.time() - t0) / 60
        print(f"{split} {n+1}/{len(ids)} {sub} | {el:.1f} min | eta {el/(n+1)*(len(ids)-n-1):.0f} min", flush=True)

    # ---------------- collect + E8 report ----------------
    f = pd.concat([pd.read_csv(f"{fdir}/{s}.csv") for s in ids], ignore_index=True)
    f.to_csv(f"{a.out}/features_{split}.csv", index=False)
    cr = []
    for k in range(4):
        for r, reg in enumerate(REGIONS):
            for b in range(10):
                n_, sp_, sy = calib[k, r, b]
                cr.append({"n_seq": k + 1, "region": reg, "bin": b, "n": n_,
                           "mean_p": sp_ / n_ if n_ else np.nan, "frac_pos": sy / n_ if n_ else np.nan})
    cr = pd.DataFrame(cr); cr.to_csv(f"{a.out}/calib_{split}.csv", index=False)

    def spear(x, y):
        return float(x.rank().corr(y.rank()))

    FEATS = {"soft_dice": 1, "sample_dice": 1, "ent_in": -1, "mi_in": -1, "unc_frac": -1}
    L = [f"=== E8 UNCERTAINTY ({split}, {len(ids)} patients, T={a.samples}, MC={'off' if a.no_mc else 'on'}) ===",
         "Spearman with TRUE Dice (sign-flipped so higher = better; pooled over 15 subsets | mean within subset)"]
    for reg in REGIONS:
        q = f[f.region == reg]
        parts = []
        for feat, sgn in FEATS.items():
            pooled = spear(sgn * q[feat], q.true_dice)
            within = np.nanmean([spear(sgn * g[feat], g.true_dice) for _, g in q.groupby("subset")])
            parts.append(f"{feat} {pooled:+.2f}|{within:+.2f}")
        L.append(f"  {reg}: " + "  ".join(parts))
    L.append("\nMean absolute error of soft_dice as a Dice estimate (by number of sequences):")
    for k, g in f.groupby("n_seq"):
        L.append(f"  {k} seq: " + "  ".join(f"{reg} {(g[g.region == reg].soft_dice - g[g.region == reg].true_dice).abs().mean():.3f}"
                                           for reg in REGIONS))
    L.append("\nVoxel calibration, ECE (lower = better calibrated):")
    for k in range(1, 5):
        e = []
        for reg in REGIONS:
            c = cr[(cr.n_seq == k) & (cr.region == reg) & (cr.n > 0)]
            e.append(f"{reg} {float((c.n * (c.mean_p - c.frac_pos).abs()).sum() / c.n.sum()):.4f}")
        L.append(f"  {k} seq: " + "  ".join(e))
    txt = "\n".join(L); open(f"{a.out}/report_{split}.txt", "w").write(txt); print(txt)
