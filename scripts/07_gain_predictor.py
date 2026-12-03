"""
07_gain_predictor.py  -  label-free, per-patient acquisition: "is the next scan worth it FOR THIS PATIENT?"

At scan time there is no ground truth, only the segmenter's own output. 06 showed that its uncertainty
tracks real Dice (Spearman ~0.8-0.9). Here a small model learns, from those label-free features, how much
each missing sequence would add for this patient and purpose, and a stopping rule acts on it.

Policies compared (all start from each single sequence, as in 05):
    population   best mean gain per cost from the label split; same for every patient  (05's rule)
    confidence   population order, but stop once the estimated Dice of the purpose region >= q
    adaptive     predicted gain per cost for THIS patient (gradient boosting on 06 features); stop below tau
    oracle-stop  true gains; upper bound

Protocol (no leakage):  train on label  ->  choose tau / q on val (cheapest setting with mean loss <= tol)
                        ->  report on test with that fixed setting.  Without test features, reports val only.

CPU only, ~2 min.   !python scripts/07_gain_predictor.py
Needs: gains/dice_*.csv + gains/gains_*.csv (03) and uncertainty/features_*.csv (06).
Outputs in /kaggle/working/adaptive/: report.txt, tradeoff_<split>.csv, operating_points.csv,
                                      gain_model_quality.csv, tradeoff_<split>.png
"""

import argparse, glob, os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import SEQS, REGIONS

p = argparse.ArgumentParser()
p.add_argument("--gains", default=None)
p.add_argument("--unc", default=None)
p.add_argument("--learn", default="label")
p.add_argument("--tune", default="val")
p.add_argument("--eval", default="test")
p.add_argument("--lam", type=float, default=5.0, help="extra minutes charged for gadolinium (t1ce)")
p.add_argument("--tol", type=float, default=0.02, help="allowed mean Dice loss vs the full exam")
p.add_argument("--boot", type=int, default=2000)
p.add_argument("--out", default="/kaggle/working/adaptive")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

PURPOSE = {"surgery": "TC", "radiotherapy": "WT", "followup": "ET"}
COST = {"t1": 4.0, "t1ce": 5.0 + a.lam, "t2": 4.0, "flair": 5.0}
MINUTES = {"t1": 4, "t1ce": 5, "t2": 4, "flair": 5}
FEATS = ["soft_dice", "sample_dice", "ent_in", "mi_in", "unc_frac", "lvol"]
rng = np.random.default_rng(0)


def find(name, given, roots):
    if given:
        return given
    for r in roots:
        h = glob.glob(f"{r}/**/{name}", recursive=True)
        if h:
            return os.path.dirname(h[0])
    raise SystemExit(f"cannot find {name}; pass the folder explicitly")


GD = find("dice_label.csv", a.gains, ["/kaggle/working/gains", "/kaggle/working", "/kaggle/input"])
UD = find("features_label.csv", a.unc, ["/kaggle/working/uncertainty", "/kaggle/working", "/kaggle/input"])
print("gains:", GD, "| uncertainty:", UD)


def key(names):                                   # canonical subset name in SEQS order
    return "+".join(s for s in SEQS if s in names)


def load(split):
    need = [f"{GD}/dice_{split}.csv", f"{GD}/gains_{split}.csv", f"{UD}/features_{split}.csv"]
    if not all(os.path.exists(x) for x in need):
        return None
    dice = pd.read_csv(need[0]).set_index(["subject", "subset"])
    gains = pd.read_csv(need[1])
    f = pd.read_csv(need[2]); f["lvol"] = np.log1p(f.vol)
    wide = f.pivot_table(index=["subject", "subset"], columns="region", values=FEATS)
    wide.columns = [f"{c}_{r}" for c, r in wide.columns]
    return {"dice": dice, "gains": gains, "feat": wide, "subjects": sorted(dice.index.get_level_values(0).unique())}


D = {s: load(s) for s in {a.learn, a.tune, a.eval}}
if D[a.learn] is None or D[a.tune] is None:
    raise SystemExit("label and val outputs of 03 and 06 are required")
if D[a.eval] is None:
    print(f"no {a.eval} features yet (run 06 with --final) -> reporting {a.tune} only")
FCOLS = list(D[a.learn]["feat"].columns)


def design(feat, subject, S, m, purpose):
    x = list(feat.loc[(subject, S)].values)
    have = S.split("+")
    x += [float(s in have) for s in SEQS] + [float(s == m) for s in SEQS]
    x += [float(purpose == q) for q in PURPOSE] + [len(have)]
    return x


def xy(d):
    g = d["gains"]
    X = np.array([design(d["feat"], r.subject, r.S, r.m, r.purpose) for r in g.itertuples()])
    return X, g.delta.values


# ---------------- gain model (trained on label only) ----------------
from sklearn.ensemble import HistGradientBoostingRegressor
Xl, yl = xy(D[a.learn])
model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
                                      min_samples_leaf=20, l2_regularization=0.5, random_state=0).fit(Xl, yl)
POP = D[a.learn]["gains"].groupby(["S", "m", "purpose"]).delta.mean().to_dict()

qual = []
for split in [a.tune, a.eval]:
    d = D[split]
    if d is None:
        continue
    X, y = xy(d); yh = model.predict(X)
    g = d["gains"].assign(pred=yh, pop=[POP[(r.S, r.m, r.purpose)] for r in d["gains"].itertuples()])
    d["pred"] = g.set_index(["subject", "S", "m", "purpose"]).pred.to_dict()
    rank = lambda v: pd.Series(v).rank()
    hit = {"model": [], "pop": []}
    for _, grp in g.groupby(["subject", "S", "purpose"]):
        best = grp.delta.max()
        for k, col in [("model", "pred"), ("pop", "pop")]:
            hit[k].append(best - grp.loc[grp[col].idxmax(), "delta"] < 0.005)
    qual.append({"split": split,
                 "spearman_model": float(rank(yh).corr(rank(y))),
                 "spearman_population": float(rank(g["pop"]).corr(rank(y))),
                 "best_next_scan_model_%": 100 * np.mean(hit["model"]),
                 "best_next_scan_population_%": 100 * np.mean(hit["pop"])})
pd.DataFrame(qual).to_csv(f"{a.out}/gain_model_quality.csv", index=False)


# ---------------- exam simulation ----------------
def simulate(d, policy, thr):
    dice, feat = d["dice"], d["feat"]
    gl = d["gains"].set_index(["subject", "S", "m", "purpose"]).delta.to_dict()
    rows = []
    for sub in d["subjects"]:
        for purpose, reg in PURPOSE.items():
            full = dice.loc[(sub, key(SEQS)), reg]
            for start in SEQS:
                have = [start]
                while len(have) < 4:
                    S = key(have); miss = [m for m in SEQS if m not in have]
                    if policy == "confidence":
                        if feat.loc[(sub, S), f"soft_dice_{reg}"] >= thr:
                            break
                        m = max(miss, key=lambda m: POP[(S, m, purpose)] / COST[m])
                    else:
                        src = {"population": lambda m: POP[(S, m, purpose)],
                               "adaptive": lambda m: d["pred"][(sub, S, m, purpose)],
                               "oracle-stop": lambda m: gl[(sub, S, m, purpose)]}[policy]
                        sc = {m: src(m) / COST[m] for m in miss}
                        m = max(sc, key=sc.get)
                        if sc[m] < thr:
                            break
                    have.append(m)
                fin = dice.loc[(sub, key(have)), reg]
                rows.append({"subject": sub, "purpose": purpose, "start": start, "n_seq": len(have),
                             "minutes": sum(MINUTES[s] for s in have), "loss": full - fin,
                             "dice": fin, "contrast": "t1ce" in have})
    return pd.DataFrame(rows)


TAU = [0.0, 0.0002, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.006, 0.008, 0.012, 0.016, 0.024, 0.032, 1.0]
Q = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1.01]
GRID = {"population": TAU, "adaptive": TAU, "oracle-stop": TAU, "confidence": Q}

curves, sims = {}, {}
for split in [a.tune, a.eval]:
    d = D[split]
    if d is None:
        continue
    rs = []
    for pol, grid in GRID.items():
        for t in grid:
            s = simulate(d, pol, t); sims[(split, pol, t)] = s
            for purpose, q in s.groupby("purpose"):
                rs.append({"policy": pol, "thr": t, "purpose": purpose, "minutes": q.minutes.mean(),
                           "loss": q.loss.mean(), "dice": q.dice.mean(), "no_contrast_%": 100 * (~q.contrast).mean()})
    curves[split] = pd.DataFrame(rs); curves[split].to_csv(f"{a.out}/tradeoff_{split}.csv", index=False)


def auc(c):                                      # mean Dice over minutes range [min, 18] (step interpolation)
    c = c.sort_values("minutes"); xs = np.linspace(4.5, 18, 200)
    best = [c[c.minutes <= x].dice.max() if (c.minutes <= x).any() else np.nan for x in xs]
    return float(np.nanmean(best))


# ---------------- operating points: choose on tune, apply on eval ----------------
L = [f"=== ADAPTIVE ACQUISITION (learn {a.learn}, tune {a.tune}, eval {a.eval if D[a.eval] else '-'}) ===",
     f"costs (min): t1 4, t1ce 5 + contrast {a.lam:g}, t2 4, flair 5 | tolerance: mean Dice loss <= {a.tol}", "",
     "Gain prediction quality (Spearman with true gain | % next-scan choices within 0.005 of best):"]
for q in qual:
    L.append(f"  {q['split']:5s} model {q['spearman_model']:+.2f} | {q['best_next_scan_model_%']:.1f}%    "
             f"population {q['spearman_population']:+.2f} | {q['best_next_scan_population_%']:.1f}%")

rep = a.eval if D[a.eval] is not None else a.tune
op = []
L += ["", f"Operating point chosen on {a.tune}, reported on {rep}:"]
for purpose in PURPOSE:
    L.append(f"  {purpose}")
    for pol in GRID:
        c = curves[a.tune].query("policy == @pol and purpose == @purpose")
        ok = c[c.loss <= a.tol]
        t = ok.sort_values("minutes").thr.iloc[0] if len(ok) else c.sort_values("loss").thr.iloc[0]
        r = curves[rep].query("policy == @pol and purpose == @purpose and thr == @t").iloc[0]
        op.append({"purpose": purpose, "policy": pol, "thr": t, "minutes": r.minutes, "loss": r.loss,
                   "no_contrast_%": r["no_contrast_%"], "auc": auc(curves[rep].query("policy == @pol and purpose == @purpose"))})
        L.append(f"    {pol:12s} thr {t:<7g} minutes {r.minutes:5.1f}  Dice loss {r.loss:.4f}  "
                 f"no contrast {r['no_contrast_%']:5.1f}%  tradeoff-AUC {op[-1]['auc']:.4f}")
opd = pd.DataFrame(op); opd.to_csv(f"{a.out}/operating_points.csv", index=False)

# paired bootstrap over patients: adaptive vs population at their chosen operating points
L += ["", f"Adaptive minus population on {rep} (per-patient paired bootstrap, 95% CI):"]
for purpose in PURPOSE:
    pick = lambda pol: sims[(rep, pol, opd.query("purpose == @purpose and policy == @pol").thr.iloc[0])] \
        .query("purpose == @purpose").groupby("subject")[["minutes", "loss"]].mean()
    A, B = pick("adaptive"), pick("population"); diff = A - B; n = len(diff)
    bs = np.array([diff.iloc[rng.integers(0, n, n)].mean().values for _ in range(a.boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    L.append(f"  {purpose:12s} minutes {diff.minutes.mean():+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}]   "
             f"Dice loss {diff.loss.mean():+.4f} [{lo[1]:+.4f}, {hi[1]:+.4f}]")

# ---------------- figure ----------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
STY = {"population": ("#4C72B0", "-"), "confidence": ("#DD8452", "-"), "adaptive": ("#C44E52", "-"), "oracle-stop": ("#555555", "--")}
for split, cv in curves.items():
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    for i, purpose in enumerate(PURPOSE):
        for pol, (col, ls) in STY.items():
            c = cv.query("policy == @pol and purpose == @purpose").sort_values("minutes")
            ax[i].plot(c.minutes, c.dice, ls, color=col, marker="o", ms=3, lw=1.5, label=pol)
        ax[i].set_title(f"{purpose} ({PURPOSE[purpose]})"); ax[i].set_xlabel("mean scan minutes")
        ax[i].grid(alpha=.3)
    ax[0].set_ylabel("mean Dice"); ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{a.out}/tradeoff_{split}.png", dpi=200); plt.close(fig)

txt = "\n".join(L); open(f"{a.out}/report.txt", "w").write(txt); print(txt)
print(f"\noutputs in {a.out}")
