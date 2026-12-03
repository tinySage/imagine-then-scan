"""
03_true_gain.py  -  segment every evaluation patient with all 15 sequence subsets, then compute
true gains and the oracle analysis (experiments E1 and E2).

Kaggle: GPU, attach gliomacache + the output of the segmenter run. Save & Run All.
    !python scripts/03_true_gain.py --ckpt /kaggle/input/<seg-run-output>/runs/seg_segresnet/best.pt
Test split is locked: it is only processed with --final (do that once, at the end of the project).

Outputs in /kaggle/working/gains/:
    masks/<split>/<subject>.npz     uint8 (15, X, Y, Z): bit0 WT, bit1 TC, bit2 ET, one row per subset
    dice_<split>.csv                one row per (subject, subset): Dice WT/TC/ET           -> E1
    gains_<split>.csv               one row per (subject, S, m, purpose): dice_S, dice_Sm, delta
    oracle_<split>.txt              how often the best next scan differs from fixed orders   -> E2
"""

import argparse, os, sys, time
from itertools import permutations
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import GliomaDataset, find_cache, load_splits, release_memory, SUBSETS, SEQS, REGIONS, subset_name
from monai.networks.nets import SegResNet, UNet
from monai.inferers import sliding_window_inference

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--splits", default="label,val")
p.add_argument("--final", action="store_true", help="also process the locked test split")
p.add_argument("--crop", type=int, default=128)
p.add_argument("--out", default="/kaggle/working/gains")
p.add_argument("--max", type=int, default=0, help="limit patients per split (smoke test)")
a = p.parse_args()
splits_to_run = a.splits.split(",") + (["test"] if a.final else [])
if "test" in splits_to_run and not a.final:
    raise SystemExit("The test split is locked. Use --final only for the final evaluation.")

PURPOSE = {"surgery": "TC", "radiotherapy": "WT", "followup": "ET"}   # clinical purpose -> region
RIDX = {r: i for i, r in enumerate(REGIONS)}
FIXED = {"consensus": ["t1", "flair", "t2", "t1ce"], "kronberg": ["t1", "t2", "t1ce", "flair"]}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
model_name = ck["config"]["model"]
net = (SegResNet(spatial_dims=3, in_channels=8, out_channels=3, init_filters=16,
                 blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.2)
       if model_name == "segresnet" else
       UNet(spatial_dims=3, in_channels=8, out_channels=3, channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2), num_res_units=2, dropout=0.2))
net.load_state_dict(ck["model"]); net.to(dev).eval()
cache = find_cache(); sp = load_splits(cache)
print(f"model {model_name} epoch {ck['epoch']} | splits {splits_to_run}")


def dice(p_, t_):
    s = p_.sum() + t_.sum()
    return 1.0 if s == 0 else float(2 * (p_ & t_).sum() / s)


@torch.no_grad()
def segment(item):
    x = item["image"][None].to(dev)
    with torch.autocast(dev.type, enabled=dev.type == "cuda"):
        logits = sliding_window_inference(x, (a.crop,) * 3, 4, net, overlap=0.5)
    pr = torch.sigmoid(logits[0]) > 0.5
    pr[1] &= pr[0]; pr[2] &= pr[1]
    return pr.cpu().numpy()


key = lambda s: frozenset(s)
POP = None
if "label" not in splits_to_run and os.path.exists(f"{a.out}/population_best.csv"):
    POP = pd.read_csv(f"{a.out}/population_best.csv")
for split in splits_to_run:
    ids = sp[split][: a.max] if a.max else sp[split]
    mdir = f"{a.out}/masks/{split}"; os.makedirs(mdir, exist_ok=True)
    rows, t0 = [], time.time()
    for n, sub in enumerate(ids):
        path = f"{mdir}/{sub}.npz"
        if os.path.exists(path):                                    # resumable
            packed = np.load(path)["masks"]; truth = None
        else:
            packed = None
        truth = GliomaDataset(cache, [sub], "eval", subset=SUBSETS[-1])[0]["label"].numpy().astype(bool)
        if packed is None:
            out = []
            for s in SUBSETS:
                item = GliomaDataset(cache, [sub], "eval", subset=s)[0]
                pr = segment(item)
                out.append(pr[0] | (pr[1] << 1) | (pr[2] << 2))
            packed = np.stack(out).astype(np.uint8)
            np.savez_compressed(path, masks=packed)
        for si, s in enumerate(SUBSETS):
            pr = np.stack([(packed[si] >> b) & 1 for b in range(3)]).astype(bool)
            rows.append({"subject": sub, "subset": subset_name(s), "n_seq": len(s),
                         **{r: dice(pr[i], truth[i]) for i, r in enumerate(REGIONS)}})
        release_memory()
        print(f"{split} {n+1}/{len(ids)} {sub} | {(time.time()-t0)/60:.1f} min", flush=True)

    d = pd.DataFrame(rows); d.to_csv(f"{a.out}/dice_{split}.csv", index=False)

    # ---------------- true gains Δ(S, m, purpose) ----------------
    look = {(r.subject, r.subset): r for r in d.itertuples()}
    g = []
    for sub in ids:
        for S in SUBSETS:
            if len(S) == 4:
                continue
            for m in set(range(4)) - set(S):
                Sm = tuple(sorted(S + (m,)))
                for purpose, reg in PURPOSE.items():
                    a0 = getattr(look[(sub, subset_name(S))], reg); a1 = getattr(look[(sub, subset_name(Sm))], reg)
                    g.append({"subject": sub, "S": subset_name(S), "m": SEQS[m], "purpose": purpose,
                              "dice_S": a0, "dice_Sm": a1, "delta": a1 - a0})
    g = pd.DataFrame(g); g.to_csv(f"{a.out}/gains_{split}.csv", index=False)

    # ---------------- oracle analysis (E2) ----------------
    best = g.loc[g.groupby(["subject", "S", "purpose"]).delta.idxmax()][["subject", "S", "purpose", "m", "delta"]]
    # population-best next scan for each (S, purpose) = the m with highest mean gain on this split
    # population-best next scan for each (S, purpose) is LEARNED on the label split only and then applied
    # unchanged to val/test, so its score there is an honest out-of-sample estimate.
    pop_src = g if split == "label" or POP is None else None
    if pop_src is not None:
        pop = pop_src.groupby(["S", "purpose", "m"]).delta.mean().reset_index()
        pop = pop.loc[pop.groupby(["S", "purpose"]).delta.idxmax()].rename(columns={"m": "pop_m"})[["S", "purpose", "pop_m"]]
        if split == "label":
            POP = pop; pop.to_csv(f"{a.out}/population_best.csv", index=False)
    else:
        pop = POP
    pop_note = "learned on label (in-sample)" if split == "label" else "learned on label, tested here (out-of-sample)"
    best = best.merge(pop, on=["S", "purpose"])

    def fixed_next(order, S):
        have = set(S.split("+"))
        return next(x for x in order if x not in have)

    EPS = 0.005   # a choice only "differs" if it loses at least half a Dice point (ties are not differences)
    gi = g.set_index(["subject", "S", "purpose", "m"]).delta

    def regret(r, m):
        return r.delta - gi[(r.subject, r.S, r.purpose, m)]

    lines = [f"=== ORACLE ({split}, {len(ids)} patients) | population-best {pop_note} ===",
             "E1: mean Dice by subset (WT / TC / ET)"]
    e1 = d.groupby("subset")[REGIONS].mean().sort_values("WT", ascending=False)
    lines += [f"  {s:24s} {r.WT:.3f} / {r.TC:.3f} / {r.ET:.3f}" for s, r in e1.iterrows()]
    lines.append(f"\nE2: % of partial exams where a rule's next scan is worse than the oracle's by >= {EPS} Dice")
    for purpose in PURPOSE:
        b = best[best.purpose == purpose]
        rp = np.array([regret(r, r.pop_m) for r in b.itertuples()])
        row = [f"  {purpose:12s} population-best {100*(rp >= EPS).mean():5.1f}% (mean loss {rp.mean():.3f})"]
        for name, order in FIXED.items():
            rf = np.array([regret(r, fixed_next(order, r.S)) for r in b.itertuples()])
            row.append(f"| {name} {100*(rf >= EPS).mean():5.1f}% (mean loss {rf.mean():.3f})")
        lines.append(" ".join(row))
    # H2: using the surgery-best scan for radiotherapy costs >= EPS of radiotherapy gain
    bs = best[best.purpose == "surgery"].set_index(["subject", "S"]).m
    br = best[best.purpose == "radiotherapy"].set_index(["subject", "S"])
    cost = np.array([r.delta - gi[(i[0], i[1], "radiotherapy", bs[i])] for i, r in br.iterrows()])
    lines.append(f"\nH2: surgery's best next scan is worse for radiotherapy by >= {EPS} Dice in "
                 f"{100*(cost >= EPS).mean():.1f}% of partial exams")
    lines.append(f"mean |delta|: {g.delta.abs().mean():.4f} | share of gains < 0: {100*(g.delta < 0).mean():.1f}%")
    txt = "\n".join(lines); open(f"{a.out}/oracle_{split}.txt", "w").write(txt); print(txt)
