"""
08_figures.py  -  all paper figures, one consistent style, vector PDF + 300-dpi PNG.

CPU, ~1 min. Finds every input under /kaggle/working and /kaggle/input; a figure whose inputs are
missing is skipped with a note, the rest are still drawn.
    !python scripts/08_figures.py                      # test split (default)
    !python scripts/08_figures.py --split val

Figures (outputs in /kaggle/working/figures/):
    fig2_subsets        Dice of every sequence subset, per region                     (E1)
    fig3_policies       Dice of the purpose region vs number of sequences, per policy  (E6)
    fig4_purpose_map    best next sequence for each acquired set and purpose           (H2)
    fig5_tradeoff       Dice vs scan minutes for the stopping rules                    (E7, adaptive)
    fig6_calibration    does uncertainty know when the segmenter is wrong?            (E8)
    fig7_case           one patient: segmentation and uncertainty as scans are added
    fig8_sites          full-exam Dice per hospital
"""

import argparse, glob, os, re, sys, traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import SEQS, REGIONS, SUBSETS, subset_name

p = argparse.ArgumentParser()
p.add_argument("--split", default="test")
p.add_argument("--learn", default="label")
p.add_argument("--roots", default="/kaggle/working,/kaggle/input")
p.add_argument("--case", default=None, help="subject for fig7 (default: median-volume test patient)")
p.add_argument("--out", default="/kaggle/working/figures")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
ROOTS = a.roots.split(",")

# ---------------- style ----------------
SINGLE, DOUBLE = 3.5, 7.2                          # inches: one / two journal columns
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.4, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
INK, GRID = "#222222", "#E6E6E6"
POL = {"consensus": ("#8C8C8C", "Consensus"), "kronberg": ("#B9A27A", "Kronberg"),
       "random": ("#CFCFCF", "Random"), "purpose-order": ("#2F6DB3", "Purpose order"),
       "oracle": ("#222222", "Oracle"),
       "population": ("#2F6DB3", "Population rule"), "confidence": ("#E08A2E", "Confidence stop"),
       "adaptive": ("#C2352F", "Adaptive (ours)"), "oracle-stop": ("#222222", "Oracle")}
PURPOSE = {"surgery": "TC", "radiotherapy": "WT", "followup": "ET"}
PNAME = {"surgery": "Surgery (tumour core)", "radiotherapy": "Radiotherapy (whole tumour)",
         "followup": "Follow-up (enhancing)"}
SEQ_LABEL = {"t1": "T1", "t1ce": "T1ce", "t2": "T2", "flair": "FLAIR"}
SEQ_COL = {"t1": "#9DB4C0", "t1ce": "#C2352F", "t2": "#5C8D5A", "flair": "#2F6DB3"}
BLUES = LinearSegmentedColormap.from_list("b", ["#F4F7FB", "#9CBCE0", "#2F6DB3", "#14325E"])


def lab(s):
    return " + ".join(SEQ_LABEL[x] for x in s.split("+"))


def find(pattern):
    for r in ROOTS:
        h = sorted(glob.glob(f"{r}/**/{pattern}", recursive=True))
        if h:
            return h[0]
    return None


def need(pattern):
    f = find(pattern)
    if f is None:
        raise FileNotFoundError(pattern)
    return f


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}/{name}.{ext}", dpi=300)
    plt.close(fig); print("  wrote", name)


def boot(x, n=1000, rng=np.random.default_rng(0)):
    x = np.asarray(x); m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def panel_letter(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# ---------------- figures ----------------
def fig2():
    d = pd.read_csv(need(f"dice_{a.split}.csv"))
    m = d.groupby("subset")[REGIONS].mean()
    order = sorted(m.index, key=lambda s: (len(s.split("+")), -m.loc[s].mean()))
    m = m.loc[order]
    fig, ax = plt.subplots(figsize=(SINGLE, 4.3))
    im = ax.imshow(m.values, cmap=BLUES, vmin=0.4, vmax=0.95, aspect="auto")
    for i in range(len(m)):
        for j in range(3):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.75 else INK)
    ax.set_xticks(range(3), ["Whole\ntumour", "Tumour\ncore", "Enhancing\ntumour"])
    ax.set_yticks(range(len(m)), [lab(s) for s in m.index])
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for k in (4, 10, 14):                                     # group separators by subset size
        ax.axhline(k - 0.5, color="white", lw=2)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("Mean Dice"); cb.outline.set_visible(False)
    save(fig, "fig2_subsets")


def fig3():
    ex = pd.read_csv(need("exams.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.4), sharex=True)
    for i, (purpose, ax) in enumerate(zip(PURPOSE, axs)):
        for pol in ["random", "consensus", "kronberg", "purpose-order", "oracle"]:
            q = ex[(ex.purpose == purpose) & (ex.policy == pol)]
            if q.empty:
                continue
            per = q.groupby("subject")[[f"dice_{k}" for k in range(1, 5)]].mean()
            mu = per.mean().values
            col, name = POL[pol]
            ls = "--" if pol == "oracle" else "-"
            ax.plot(range(1, 5), mu, ls, color=col, marker="o", ms=3.5, label=name,
                    lw=2.0 if pol == "purpose-order" else 1.3, zorder=3 if pol == "purpose-order" else 2)
        ax.set_title(PNAME[purpose]); ax.set_xticks(range(1, 5)); ax.set_xlabel("Sequences acquired")
        ax.grid(axis="y", color=GRID, lw=0.5); panel_letter(ax, "abc"[i])
    axs[0].set_ylabel("Mean Dice of purpose region")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=1.5, rect=(0, 0.06, 1, 1)); save(fig, "fig3_policies")


def fig4():
    g = pd.read_csv(need(f"gains_{a.learn}.csv"))
    mg = g.groupby(["S", "purpose", "m"]).delta.mean().reset_index()
    best = mg.loc[mg.groupby(["S", "purpose"]).delta.idxmax()].set_index(["S", "purpose"])
    states = sorted(best.index.get_level_values(0).unique(), key=lambda s: (len(s.split("+")), s))
    fig, ax = plt.subplots(figsize=(SINGLE, 4.0))
    for i, S in enumerate(states):
        for j, purpose in enumerate(PURPOSE):
            r = best.loc[(S, purpose)]
            size = 12 + 500 * max(r.delta, 0)
            ax.scatter(1.35 * j, i, s=size, color=SEQ_COL[r.m], edgecolor="white", lw=0.6, zorder=3)
            ax.text(1.35 * j + 0.17, i, f"{SEQ_LABEL[r.m]} +{r.delta:.2f}", va="center", fontsize=6.2, color=INK)
    ax.set_yticks(range(len(states)), [lab(s) for s in states]); ax.invert_yaxis()
    ax.set_xticks([0.3, 1.65, 3.0], ["Surgery", "Radiotherapy", "Follow-up"]); ax.xaxis.tick_top()
    ax.set_xlim(-0.3, 3.75); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel("Already acquired")
    hs = [plt.Line2D([], [], marker="o", ls="", color=SEQ_COL[s], label=SEQ_LABEL[s]) for s in SEQS]
    ax.legend(handles=hs, title="Best next", frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.45, -0.01), handletextpad=0.1, columnspacing=0.8)
    save(fig, "fig4_purpose_map")


def fig5():
    t = pd.read_csv(need(f"tradeoff_{a.split}.csv"))
    opf = find("adaptive/operating_points.csv")
    op = pd.read_csv(opf) if opf else None
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.4))
    for i, (purpose, ax) in enumerate(zip(PURPOSE, axs)):
        for pol in ["population", "confidence", "adaptive", "oracle-stop"]:
            c = t[(t.policy == pol) & (t.purpose == purpose)].sort_values("minutes")
            # keep the Pareto front so curves read as trade-offs
            front, best = [], -1
            for r in c.itertuples():
                if r.dice > best:
                    front.append(r); best = r.dice
            f = pd.DataFrame(front)
            col, name = POL[pol]
            ax.plot(f.minutes, f.dice, "--" if pol == "oracle-stop" else "-", color=col, marker="o", ms=2.5,
                    label=name, drawstyle="steps-post")
        if op is not None:
            for pol in ["population", "adaptive"]:
                r = op[(op.purpose == purpose) & (op.policy == pol)]
                if len(r):
                    ax.plot(r.minutes, 1 - 0 * r.minutes, alpha=0)  # keep limits
                    d = t[(t.policy == pol) & (t.purpose == purpose) & (t.thr == r.thr.iloc[0])].dice
                    if len(d):
                        ax.plot(r.minutes.iloc[0], d.iloc[0], "*", ms=11, color=POL[pol][0],
                                markeredgecolor="white", markeredgewidth=0.6, zorder=5)
        ax.set_title(PNAME[purpose]); ax.set_xlabel("Mean scan time (min)")
        ax.grid(color=GRID, lw=0.5); panel_letter(ax, "abc"[i])
    axs[0].set_ylabel("Mean Dice")
    h, l = axs[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="*", ls="", color="#555555", ms=9)); l.append("Chosen on validation")
    fig.legend(h, l, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=1.5, rect=(0, 0.06, 1, 1)); save(fig, "fig5_tradeoff")


def fig6():
    f = pd.read_csv(need(f"features_{a.split}.csv"))
    c = pd.read_csv(need(f"calib_{a.split}.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.35), gridspec_kw={"width_ratios": [1, 1, 1]})
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, 4))
    for k, ax in zip(range(2), axs[:2]):
        reg = ["TC", "ET"][k]
        q = f[f.region == reg]
        for n in range(1, 5):
            s = q[q.n_seq == n]
            ax.scatter(np.clip(1 - s.sample_dice, 1e-4, 1), s.true_dice, s=4, alpha=0.45, color=cols[n - 1],
                       lw=0, label=f"{n} seq")
        rho = q.sample_dice.rank().corr(q.true_dice.rank())
        ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Disagreement between passes\n(1 − agreement, no labels)"); ax.set_ylabel(f"True Dice, {reg}")
        ax.text(0.04, 0.06, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes)
        ax.grid(color=GRID, lw=0.5)
        panel_letter(ax, "ab"[k])
    axs[0].legend(frameon=False, loc="lower right", markerscale=3, handletextpad=0.1)
    axs[0].legend(frameon=False, loc="upper right", markerscale=3, handletextpad=0.1)
    ax = axs[2]
    for n in range(1, 5):
        g = c[(c.n_seq == n) & (c.n > 0)].groupby("bin")[["n"]].sum()
        g["p"] = c[(c.n_seq == n) & (c.n > 0)].assign(w=lambda d: d.n * d.mean_p).groupby("bin").w.sum() / g.n
        g["y"] = c[(c.n_seq == n) & (c.n > 0)].assign(w=lambda d: d.n * d.frac_pos).groupby("bin").w.sum() / g.n
        ax.plot(g.p, g.y, marker="o", ms=2.5, color=cols[n - 1], label=f"{n} seq")
    ax.plot([0, 1], [0, 1], color=INK, lw=0.6, ls=":")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Voxel reliability"); panel_letter(ax, "c")
    fig.tight_layout(w_pad=1.2); save(fig, "fig6_calibration")


def fig7():
    from src.data.dataset import find_cache, load_case
    cache = None
    for r in ROOTS:
        try:
            cache = find_cache(r); break
        except FileNotFoundError:
            pass
    maps_f = find(f"maps/{a.split}/*.npz")
    if cache is None or maps_f is None:
        raise FileNotFoundError("glioma_cache + uncertainty maps")
    mdir = os.path.dirname(maps_f)
    subs = sorted(os.path.basename(x)[:-4] for x in glob.glob(f"{mdir}/*.npz"))
    feat = pd.read_csv(need(f"features_{a.split}.csv"))
    if a.case:
        sub = a.case
    else:   # most instructive case: T1 alone is poor for the core, T1+T1ce is good
        tc = feat[(feat.region == "TC") & feat.subject.isin(subs)].pivot_table(index="subject", columns="subset", values="true_dice")
        ok = tc[(tc["t1+t1ce+t2+flair"] > 0.85) & (tc["t1+t1ce"] > 0.85)]
        sub = (ok["t1+t1ce"] - ok["t1"]).idxmax() if len(ok) else tc.index[0]
    from scipy.ndimage import zoom
    img, labl = load_case(cache, sub)
    mp = np.load(f"{mdir}/{sub}.npz"); prob, ent = mp["prob"] / 255.0, mp["entropy"] / 255.0
    path = ["t1", "t1ce", "flair", "t2"]                    # surgery purpose order from T1
    idx = {subset_name(s): i for i, s in enumerate(SUBSETS)}
    z = int(np.argmax((labl > 0).sum((0, 1))))              # axial slice with most tumour
    zh = min(z // 2, prob.shape[-1] - 1)
    base = img[3][:, :, z].astype(np.float32)               # FLAIR, full resolution
    brain = img[:4, :, :, z].any(0)
    xs, ys = np.where(brain); pad = 3
    sl = (slice(max(xs.min() - pad, 0), xs.max() + pad + 1), slice(max(ys.min() - pad, 0), ys.max() + pad + 1))

    def up(m):                                              # half-res map -> full-res slice
        u = zoom(m, 2, order=1)[: base.shape[0], : base.shape[1]]
        out = np.zeros_like(base); out[: u.shape[0], : u.shape[1]] = u
        return out[sl]

    show = np.ma.masked_where(~brain[sl], base[sl])
    gray = plt.cm.gray.copy(); gray.set_bad("black")
    truth_tc = np.isin(labl[:, :, z], (1, 3))[sl]
    fs = feat[(feat.subject == sub) & (feat.region == "TC")].set_index("subset")
    fig, axs = plt.subplots(2, 4, figsize=(DOUBLE, 3.9))
    for k in range(4):
        S = "+".join(s for s in SEQS if s in path[:k + 1])
        i = idx[S]
        for row, ax in enumerate(axs[:, k]):
            ax.imshow(np.rot90(show), cmap=gray, vmin=-2, vmax=3, interpolation="bilinear")
            if row == 0:
                ax.contour(np.rot90(truth_tc), [0.5], colors="#FFD23F", linewidths=0.8)
                ax.contour(np.rot90(up(prob[i, 1, :, :, zh])), [0.5], colors="#E0352B", linewidths=1.0)
                r = fs.loc[S]
                ax.set_title(f"+{SEQ_LABEL[path[k]]}\nDice {r.true_dice:.2f} · est. {r.sample_dice:.2f}", fontsize=7.5)
            else:
                e = up(ent[i, 1, :, :, zh])
                im = ax.imshow(np.rot90(np.ma.masked_less(e, 0.04)), cmap="magma", vmin=0, vmax=1,
                               alpha=0.9, interpolation="bilinear")
            ax.set_xticks([]); ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(False)
    axs[0, 0].set_ylabel("Tumour core\n(red: model, yellow: expert)", fontsize=7)
    axs[1, 0].set_ylabel("Uncertainty\n(predictive entropy)", fontsize=7)
    cax = fig.add_axes([0.92, 0.08, 0.012, 0.36])
    cb = fig.colorbar(im, cax=cax); cb.set_label("bits", fontsize=7); cb.outline.set_visible(False)
    fig.suptitle(f"Patient {sub}: acquiring for surgery", fontsize=8.5, y=1.0)
    fig.subplots_adjust(left=0.06, right=0.9, wspace=0.04, hspace=0.12); save(fig, "fig7_case")


def fig8():
    d = pd.read_csv(need(f"dice_{a.split}.csv"))
    d = d[d.n_seq == 4].copy()
    d["site"] = d.subject.str.extract(r"sub-([A-Z]+)")[0]
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.2), sharey=True)
    sites = d.site.value_counts().index.tolist()
    for j, (reg, ax) in enumerate(zip(REGIONS, axs)):
        for i, s in enumerate(sites):
            v = d[d.site == s][reg].values
            lo, hi = boot(v) if len(v) > 1 else (v.mean(), v.mean())
            ax.plot([lo, hi], [i, i], color="#9CBCE0", lw=2.5, solid_capstyle="round")
            ax.plot(v.mean(), i, "o", color="#2F6DB3", ms=4)
        ax.axvline(d[reg].mean(), color=INK, lw=0.6, ls=":")
        ax.set_title({"WT": "Whole tumour", "TC": "Tumour core", "ET": "Enhancing tumour"}[reg])
        ax.set_xlabel("Dice (all four sequences)"); ax.grid(axis="x", color=GRID, lw=0.5)
    axs[0].set_yticks(range(len(sites)), [f"{s} (n={(d.site == s).sum()})" for s in sites]); axs[0].invert_yaxis()
    fig.tight_layout(w_pad=1.0); save(fig, "fig8_sites")


print(f"figures for split '{a.split}' -> {a.out}")
for fn in (fig2, fig3, fig4, fig5, fig6, fig7, fig8):
    try:
        fn()
    except FileNotFoundError as e:
        print(f"  skipped {fn.__name__}: missing {e}")
    except Exception:
        print(f"  FAILED {fn.__name__}:"); traceback.print_exc()
