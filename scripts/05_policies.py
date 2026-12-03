"""
05_policies.py  -  simulate MRI acquisition policies from the cached Dice tables (CPU only, minutes).

Needs the output of 03_true_gain.py attached (dice_label.csv, dice_val.csv; dice_test.csv after --final).
    !python scripts/05_policies.py                 # learn on label, evaluate on val
    !python scripts/05_policies.py --eval test     # final run, after 03_true_gain.py --final

A simulated exam starts with one sequence (each of the four), then a policy adds one sequence per step
until all four are acquired or it chooses STOP. Dice after each step is read from the cache, so every
policy is scored on exactly the same segmentations.

Policies
    consensus      fixed order T1, FLAIR, T2, T1ce
    kronberg       fixed order T1, T2, T1ce, FLAIR
    purpose-order  for each (acquired set, purpose): the next sequence with the highest mean gain,
                   learned on the label split only
    oracle         the true best next sequence for this patient (upper bound, not usable in practice)
    random         uniform among missing sequences (mean of 50 draws)

Outputs in /kaggle/working/policies/: curves.csv, exams.csv, stopping.csv, harm.csv, report.txt, figures.
"""

import argparse, glob, os
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

p = argparse.ArgumentParser()
p.add_argument("--gains", default="", help="folder with dice_*.csv (default: search /kaggle/input and /kaggle/working)")
p.add_argument("--learn", default="label")
p.add_argument("--eval", default="val")
p.add_argument("--out", default="/kaggle/working/policies")
p.add_argument("--boot", type=int, default=2000)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)

SEQS = ["t1", "t1ce", "t2", "flair"]
PURPOSE = {"surgery": "TC", "radiotherapy": "WT", "followup": "ET"}
FIXED = {"consensus": ["t1", "flair", "t2", "t1ce"], "kronberg": ["t1", "t2", "t1ce", "flair"]}
MINUTES = {"t1": 4, "t1ce": 5, "t2": 4, "flair": 5}          # approximate scan times; see proposal
name = lambda S: "+".join(s for s in SEQS if s in S)


def find(split):
    roots = [a.gains] if a.gains else []
    roots += ["/kaggle/working/gains"] + sorted(glob.glob("/kaggle/input/**/gains", recursive=True))
    for r in roots:
        f = os.path.join(r, f"dice_{split}.csv")
        if r and os.path.exists(f):
            return f
    raise SystemExit(f"dice_{split}.csv not found. Attach the 03_true_gain.py output (or pass --gains).")


def table(split):
    d = pd.read_csv(find(split))
    return {(r.subject, r.subset): {"WT": r.WT, "TC": r.TC, "ET": r.ET} for r in d.itertuples()}, sorted(d.subject.unique())


learn, learn_ids = table(a.learn)
evl, eval_ids = table(a.eval)
print(f"learn on {a.learn} ({len(learn_ids)} patients), evaluate on {a.eval} ({len(eval_ids)} patients)")
STATES = [frozenset(c) for r in range(1, 4) for c in combinations(SEQS, r)]

# ---------------- purpose-order: learned mean gain of each next sequence, per state and purpose ----------------
mean_gain = {}
for S in STATES:
    for m in set(SEQS) - S:
        for purpose, reg in PURPOSE.items():
            g = [learn[(s, name(S | {m}))][reg] - learn[(s, name(S))][reg] for s in learn_ids]
            mean_gain[(S, m, purpose)] = float(np.mean(g))
order_choice = {(S, pu): max(set(SEQS) - S, key=lambda m: mean_gain[(S, m, pu)]) for S in STATES for pu in PURPOSE}
pd.DataFrame([{"acquired": name(S), "purpose": pu, "next": order_choice[(S, pu)],
               "mean_gain": round(mean_gain[(S, order_choice[(S, pu)], pu)], 4)} for S in STATES for pu in PURPOSE]
             ).to_csv(f"{a.out}/purpose_order.csv", index=False)


def choose(policy, S, subject, purpose, r=None):
    missing = [m for m in SEQS if m not in S]
    if policy in FIXED:
        return next(m for m in FIXED[policy] if m in missing)
    if policy == "purpose-order":
        return order_choice[(S, purpose)]
    if policy == "oracle":
        reg = PURPOSE[purpose]
        return max(missing, key=lambda m: evl[(subject, name(S | {m}))][reg])
    if policy == "random":
        return missing[r.integers(len(missing))]


def rollout(policy, subject, start, purpose, r=None):
    S, reg = frozenset([start]), PURPOSE[purpose]
    curve, path = [evl[(subject, name(S))][reg]], [start]
    while len(S) < 4:
        m = choose(policy, S, subject, purpose, r); S = S | {m}; path.append(m)
        curve.append(evl[(subject, name(S))][reg])
    return curve, path


# ---------------- E6: Dice after each scan, per policy ----------------
POLICIES = ["consensus", "kronberg", "purpose-order", "random", "oracle"]
rows = []
for subject in eval_ids:
    for start in SEQS:
        for purpose in PURPOSE:
            for pol in POLICIES:
                if pol == "random":
                    curves = [rollout(pol, subject, start, purpose, np.random.default_rng(k))[0] for k in range(50)]
                    curve, path = list(np.mean(curves, 0)), ["-"]
                else:
                    curve, path = rollout(pol, subject, start, purpose)
                rows.append({"subject": subject, "start": start, "purpose": purpose, "policy": pol,
                             **{f"dice_{k+1}": v for k, v in enumerate(curve)},
                             "auc": float(np.mean(curve)), "path": ">".join(path)})
ex = pd.DataFrame(rows); ex.to_csv(f"{a.out}/exams.csv", index=False)
curves = ex.groupby(["purpose", "policy"])[[f"dice_{k}" for k in range(1, 5)] + ["auc"]].mean().round(4)
curves.to_csv(f"{a.out}/curves.csv")

# ---------------- statistics: purpose-order vs each baseline, paired over exams ----------------
def boot_ci(x):
    b = [np.mean(rng.choice(x, len(x))) for _ in range(a.boot)]
    return np.percentile(b, [2.5, 97.5])

stats = []
for purpose in PURPOSE:
    base = ex[(ex.purpose == purpose) & (ex.policy == "purpose-order")].set_index(["subject", "start"]).auc
    for other in ["consensus", "kronberg", "random", "oracle"]:
        o = ex[(ex.purpose == purpose) & (ex.policy == other)].set_index(["subject", "start"]).auc.loc[base.index]
        diff = (base - o).to_numpy()
        pval = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        lo, hi = boot_ci(diff)
        stats.append({"purpose": purpose, "vs": other, "mean_auc_diff": diff.mean(), "ci_low": lo, "ci_high": hi, "p": pval})
st = pd.DataFrame(stats)
order = np.argsort(st.p.values); holm = np.empty(len(st))
running = 0
for rank, i in enumerate(order):                                       # Holm step-down correction
    running = max(running, min(1.0, (len(st) - rank) * st.p.values[i])); holm[i] = running
st["p_holm"] = holm

# ---------------- E7: cost-aware stopping and contrast ----------------
# rule: at each state take the scan with the best learned gain per cost; stop if that ratio < tau
stop_rows = []
full = {(s, pu): evl[(s, name(frozenset(SEQS)))][PURPOSE[pu]] for s in eval_ids for pu in PURPOSE}
for lam in [0, 5, 10]:
    cost = {m: MINUTES[m] + (lam if m == "t1ce" else 0) for m in SEQS}
    for tau in [0.0, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032]:
        for purpose in PURPOSE:
            used, loss, minutes, no_contrast = [], [], [], []
            for s in eval_ids:
                for start in SEQS:
                    S = frozenset([start])
                    while len(S) < 4:
                        # cost-aware choice: best learned gain per unit cost; stop when even that is below tau
                        m = max(set(SEQS) - S, key=lambda x: mean_gain[(S, x, purpose)] / cost[x])
                        if mean_gain[(S, m, purpose)] / cost[m] < tau:
                            break
                        S = S | {m}
                    used.append(len(S)); minutes.append(sum(MINUTES[x] for x in S))
                    loss.append(full[(s, purpose)] - evl[(s, name(S))][PURPOSE[purpose]])
                    no_contrast.append("t1ce" not in S)
            stop_rows.append({"lambda": lam, "tau": tau, "purpose": purpose, "mean_scans": np.mean(used),
                              "mean_minutes": np.mean(minutes), "dice_loss_vs_full": np.mean(loss),
                              "share_no_contrast": np.mean(no_contrast)})
stp = pd.DataFrame(stop_rows).round(4); stp.to_csv(f"{a.out}/stopping.csv", index=False)

# ---------------- harmful additions ----------------
harm = []
for S in STATES:
    for m in set(SEQS) - S:
        for purpose, reg in PURPOSE.items():
            g = np.array([evl[(s, name(S | {m}))][reg] - evl[(s, name(S))][reg] for s in eval_ids])
            harm.append({"acquired": name(S), "add": m, "purpose": purpose, "mean_gain": g.mean(),
                         "share_harmful": (g < -0.005).mean()})
hm = pd.DataFrame(harm).round(4).sort_values("mean_gain"); hm.to_csv(f"{a.out}/harm.csv", index=False)

# ---------------- figures ----------------
fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
style = {"consensus": ("tab:gray", "--"), "kronberg": ("tab:brown", "--"), "random": ("lightgray", ":"),
         "purpose-order": ("tab:blue", "-"), "oracle": ("black", "-")}
for i, purpose in enumerate(PURPOSE):
    for pol in POLICIES:
        y = curves.loc[(purpose, pol)][[f"dice_{k}" for k in range(1, 5)]].values
        c, ls = style[pol]; ax[i].plot([1, 2, 3, 4], y, ls, color=c, marker="o", ms=3, label=pol)
    ax[i].set_title(f"{purpose} ({PURPOSE[purpose]})"); ax[i].set_xlabel("sequences acquired"); ax[i].set_xticks([1, 2, 3, 4])
ax[0].set_ylabel("Dice (mean over exams)"); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{a.out}/dice_vs_scans.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for i, purpose in enumerate(PURPOSE):
    for lam, c in zip([0, 5, 10], ["tab:blue", "tab:orange", "tab:red"]):
        d = stp[(stp.purpose == purpose) & (stp["lambda"] == lam)]
        ax[i].plot(d.mean_minutes, d.dice_loss_vs_full, "o-", color=c, label=f"contrast penalty {lam}")
    ax[i].set_title(purpose); ax[i].set_xlabel("scan minutes"); ax[i].invert_xaxis()
ax[0].set_ylabel("Dice lost vs full exam"); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{a.out}/stopping_tradeoff.png", dpi=150); plt.close(fig)

# ---------------- report ----------------
L = [f"=== POLICIES: learned on {a.learn} ({len(learn_ids)}), evaluated on {a.eval} ({len(eval_ids)}) | "
     f"{len(eval_ids) * 4} exams per purpose ===", "",
     "E6: mean Dice after 1/2/3/4 sequences, and area under the curve (AUC = mean of the four)"]
for purpose in PURPOSE:
    L.append(f"  {purpose} ({PURPOSE[purpose]})")
    for pol in POLICIES:
        r = curves.loc[(purpose, pol)]
        L.append(f"    {pol:14s} {r.dice_1:.3f} {r.dice_2:.3f} {r.dice_3:.3f} {r.dice_4:.3f} | AUC {r.auc:.4f}")
L += ["", "purpose-order minus baseline, AUC (95% bootstrap CI, Wilcoxon p Holm-corrected)"]
for r in st.itertuples():
    L.append(f"  {r.purpose:12s} vs {r.vs:9s} {r.mean_auc_diff:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}] p={r.p_holm:.2g}")
L += ["", "purpose-order: next sequence from each starting scan (learned on label)"]
for pu in PURPOSE:
    L.append(f"  {pu:12s} " + " | ".join(f"{s}->{order_choice[(frozenset([s]), pu)]}" for s in SEQS))
for tol in (0.01, 0.02):
    L += ["", f"E7: cheapest stopping rule keeping Dice within {tol} of the full four-sequence exam (full exam = 18 min)"]
    for (lam, pu), d in stp.groupby(["lambda", "purpose"]):
        ok = d[d.dice_loss_vs_full <= tol].sort_values("mean_minutes")
        if len(ok):
            r = ok.iloc[0]
            L.append(f"  contrast penalty {lam:2d} {pu:12s} tau {r.tau:<6} scans {r.mean_scans:.2f}  minutes {r.mean_minutes:.1f}  "
                     f"Dice loss {r.dice_loss_vs_full:.4f}  exams without contrast {100 * r.share_no_contrast:.0f}%")
L += ["", "Most harmful additions (mean gain, share of exams worse by > 0.005)"]
for r in hm.head(8).itertuples():
    L.append(f"  {r.acquired:17s} + {r.add:5s} for {r.purpose:12s} {r.mean_gain:+.4f}  harmful in {100 * r.share_harmful:.0f}%")
L.append(f"\nfigures and CSVs in {a.out}")
txt = "\n".join(L); open(f"{a.out}/report.txt", "w").write(txt); print(txt)
