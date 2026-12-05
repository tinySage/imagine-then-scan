"""
09_compare_models.py  -  robustness: do the findings survive a different segmenter (SegResNet vs U-Net)?

CPU, <1 min. Reads the outputs of 03, 05 and 07 for both models (folders found under /kaggle/working
and /kaggle/input; pass --a / --b suffixes if you named them differently):
    gains, policies, adaptive               (model A, SegResNet)
    gains_unet, policies_unet, adaptive_unet (model B, U-Net)

Reports, side by side:
    E1   full-exam Dice and single-sequence Dice
    PO   do both models learn the same purpose order? (agreement of best next scan per acquired set/purpose)
         and how strongly do their mean gains correlate (Spearman over all (S, m, purpose))
    E6   purpose order vs consensus/Kronberg after 2 scans, and gap to the oracle (test)
    H2   share of partial exams where surgery's best scan is clearly worse for radiotherapy
    E9   adaptive stopping vs population rule (minutes saved, Dice change)
Outputs: /kaggle/working/robustness/report.txt + compare.csv
"""

import argparse, glob, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import REGIONS

p = argparse.ArgumentParser()
p.add_argument("--roots", default="/kaggle/working,/kaggle/input")
p.add_argument("--a", default="", help="folder suffix of model A (default: none)")
p.add_argument("--b", default="_unet", help="folder suffix of model B")
p.add_argument("--names", default="SegResNet,U-Net")
p.add_argument("--split", default="test")
p.add_argument("--out", default="/kaggle/working/robustness")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
NA, NB = a.names.split(",")
PURPOSE = {"surgery": "TC", "radiotherapy": "WT", "followup": "ET"}
EPS = 0.005


def folder(base, suf):
    for r in a.roots.split(","):
        for h in sorted(glob.glob(f"{r}/**/{base}{suf}", recursive=True)):
            if os.path.isdir(h) and os.path.basename(h) == f"{base}{suf}":
                return h
    return None


def load(suf):
    g, po, ad = folder("gains", suf), folder("policies", suf), folder("adaptive", suf)
    out = {"gains": g, "policies": po, "adaptive": ad}
    print(f"{suf or '(model A)':>10}: gains {g} | policies {po} | adaptive {ad}")
    return out


A, B = load(a.a), load(a.b)
L, rows = [f"=== ROBUSTNESS: {NA} vs {NB} ({a.split}) ==="], []


def add(section, metric, va, vb):
    rows.append({"section": section, "metric": metric, NA: va, NB: vb})
    fa = f"{va:.3f}" if isinstance(va, float) else str(va)
    fb = f"{vb:.3f}" if isinstance(vb, float) else str(vb)
    L.append(f"  {metric:52s} {fa:>9s} {fb:>9s}")


def head(t):
    L.append(f"\n{t}\n  {'':52s} {NA:>9s} {NB:>9s}")


# ---------------- E1 ----------------
if A["gains"] and B["gains"]:
    head("E1  Dice by sequences available")
    da = pd.read_csv(f"{A['gains']}/dice_{a.split}.csv"); db = pd.read_csv(f"{B['gains']}/dice_{a.split}.csv")
    for sub in ["t1+t1ce+t2+flair", "t1ce", "flair", "t2+flair"]:
        for r in REGIONS:
            add("E1", f"{sub} {r}", float(da[da.subset == sub][r].mean()), float(db[db.subset == sub][r].mean()))

    # ---------------- purpose order agreement ----------------
    head("PO  Same purpose order? (learned on label)")
    ga = pd.read_csv(f"{A['gains']}/gains_label.csv"); gb = pd.read_csv(f"{B['gains']}/gains_label.csv")
    ma = ga.groupby(["S", "m", "purpose"]).delta.mean(); mb = gb.groupby(["S", "m", "purpose"]).delta.mean()
    ba = ma.reset_index().loc[lambda d: d.groupby(["S", "purpose"]).delta.idxmax()].set_index(["S", "purpose"]).m
    bb = mb.reset_index().loc[lambda d: d.groupby(["S", "purpose"]).delta.idxmax()].set_index(["S", "purpose"]).m
    agree = (ba == bb.reindex(ba.index))
    j = pd.concat([ma, mb], axis=1, keys=["a", "b"]).dropna()
    rho = float(j.a.rank().corr(j.b.rank()))
    L.append(f"  best next scan identical in {agree.sum()}/{len(agree)} (acquired set, purpose) cases "
             f"({100*agree.mean():.0f}%); Spearman of mean gains = {rho:.2f}")
    rows.append({"section": "PO", "metric": "same best next scan %", NA: 100 * agree.mean(), NB: 100 * agree.mean()})
    rows.append({"section": "PO", "metric": "spearman mean gains", NA: rho, NB: rho})
    dis = agree[~agree]
    for (S, pu) in dis.index:
        L.append(f"    differs: {S:24s} {pu:12s} {NA} -> {ba[(S, pu)]:5s}  {NB} -> {bb[(S, pu)]}")
    for pu in PURPOSE:
        k = agree.xs(pu, level="purpose")
        L.append(f"    {pu:12s} agreement {100*k.mean():.0f}%")

    # ---------------- H2 ----------------
    head("H2  Surgery's best scan clearly worse for radiotherapy (% partial exams)")
    for split in ["label", "val", a.split]:
        vals = []
        for M in (A, B):
            f = f"{M['gains']}/gains_{split}.csv"
            if not os.path.exists(f):
                vals.append(float("nan")); continue
            g = pd.read_csv(f)
            gi = g.set_index(["subject", "S", "purpose", "m"]).delta
            best = g.loc[g.groupby(["subject", "S", "purpose"]).delta.idxmax()]
            bs = best[best.purpose == "surgery"].set_index(["subject", "S"]).m
            br = best[best.purpose == "radiotherapy"].set_index(["subject", "S"])
            cost = np.array([r.delta - gi[(i[0], i[1], "radiotherapy", bs[i])] for i, r in br.iterrows()])
            vals.append(100 * float((cost >= EPS).mean()))
        add("H2", f"{split}", vals[0], vals[1])

# ---------------- E6 ----------------
if A["policies"] and B["policies"]:
    head("E6  Dice of purpose region after 2 scans (test) and AUC")
    for pu in PURPOSE:
        va, vb = [], []
        for M, v in ((A, va), (B, vb)):
            ex = pd.read_csv(f"{M['policies']}/exams.csv")
            q = ex[ex.purpose == pu]
            for pol in ["consensus", "kronberg", "purpose-order", "oracle"]:
                v.append(float(q[q.policy == pol].dice_2.mean()))
            v.append(float(q[q.policy == "purpose-order"].auc.mean() - q[q.policy == "consensus"].auc.mean()))
            v.append(float(q[q.policy == "oracle"].auc.mean() - q[q.policy == "purpose-order"].auc.mean()))
        for k, nm in enumerate(["consensus", "kronberg", "purpose order", "oracle"]):
            add("E6", f"{pu}: {nm} @2", va[k], vb[k])
        add("E6", f"{pu}: AUC gain purpose order vs consensus", va[4], vb[4])
        add("E6", f"{pu}: AUC gap oracle - purpose order", va[5], vb[5])

# ---------------- E9 ----------------
if A["adaptive"] and B["adaptive"]:
    head("E9  Adaptive minus population rule at val-chosen thresholds (test)")
    oa = pd.read_csv(f"{A['adaptive']}/operating_points.csv"); ob = pd.read_csv(f"{B['adaptive']}/operating_points.csv")
    for pu in PURPOSE:
        for col, nm in [("minutes", "minutes"), ("loss", "Dice loss"), ("auc", "trade-off AUC")]:
            d = []
            for o in (oa, ob):
                x = o[o.purpose == pu].set_index("policy")[col]
                d.append(float(x["adaptive"] - x["population"]))
            add("E9", f"{pu}: {nm} change", d[0], d[1])
else:
    L.append("\nE9 skipped: adaptive outputs for one model missing (run 07 for it)")

pd.DataFrame(rows).to_csv(f"{a.out}/compare.csv", index=False)
txt = "\n".join(L); open(f"{a.out}/report.txt", "w").write(txt); print(txt)
