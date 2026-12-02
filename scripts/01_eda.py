"""
01_eda.py  -  first look at glioma-cache. Kaggle CPU notebook, attach glioma-cache.
    !python scripts/01_eda.py
Writes figures + eda_summary.txt to /kaggle/working/eda/
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import find_cache, load_splits, load_case, SEQS

OUT = "/kaggle/working/eda"; os.makedirs(OUT, exist_ok=True)
cache = find_cache()
man = pd.read_csv(f"{cache}/manifest.csv")
part_files = [os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input") for f in fs if f == "participants.tsv"]
if part_files:
    part = pd.read_csv(part_files[0], sep="\t").rename(columns={"participant_id": "subject"})
    man = man.merge(part, on="subject", how="left")

lines = [f"patients: {len(man)}"]
for col in ["site", "split", "field_strength", "scanner_model", "sex", "MGMT"]:
    if col in man:
        lines.append(f"{col}: {man[col].value_counts(dropna=False).to_dict()}")
for r in ["wt_vox", "tc_vox", "et_vox"]:
    v = man[r] / 1000
    lines.append(f"{r[:2].upper()} volume cm3: median {v.median():.1f}, IQR {v.quantile(.25):.1f}-{v.quantile(.75):.1f}, min {v.min():.1f}, max {v.max():.1f}")
lines.append(f"ET share of WT, median: {(man.et_vox / man.wt_vox).median():.2f}")
lines.append(f"no-ET patients: {(man.et_vox == 0).sum()}")

# 1. tumour volume by region and site
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].boxplot([man.wt_vox / 1000, man.tc_vox / 1000, man.et_vox / 1000]); ax[0].set_xticks([1, 2, 3], ["WT", "TC", "ET"])
ax[0].set_ylabel("volume (cm³)"); ax[0].set_title("Tumour region volumes")
order = man.site.value_counts().index
ax[1].boxplot([man.wt_vox[man.site == s] / 1000 for s in order]); ax[1].set_xticks(range(1, len(order) + 1), list(order))
ax[1].set_title("Whole-tumour volume by site"); ax[1].set_ylabel("cm³")
fig.tight_layout(); fig.savefig(f"{OUT}/volumes.png", dpi=120); plt.close(fig)

# 2. intensity histograms inside the brain, per sequence, a few patients per site
fig, ax = plt.subplots(1, 4, figsize=(14, 3))
for site in order[:4]:
    for sub in man.subject[man.site == site].head(3):
        img, _ = load_case(cache, sub)
        for c in range(4):
            v = img[c][img[c] != 0]
            ax[c].hist(v, bins=100, range=(-4, 6), histtype="step", density=True, label=site)
for c in range(4):
    ax[c].set_title(SEQS[c]); ax[c].set_xlabel("z-score")
h, l = ax[0].get_legend_handles_labels(); ax[3].legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/intensity_by_site.png", dpi=120); plt.close(fig)

# 3. one patient: 4 sequences + label at the slice with most tumour
sub = man.sort_values("wt_vox").subject.iloc[len(man) // 2]
img, lab = load_case(cache, sub)
z = int(np.argmax((lab > 0).sum(axis=(0, 1))))
fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
for c in range(4):
    ax[c].imshow(img[c, :, :, z].T, cmap="gray", origin="lower"); ax[c].set_title(SEQS[c]); ax[c].axis("off")
cmap = matplotlib.colors.ListedColormap(["none", "red", "green", "blue"])
ax[4].imshow(img[3, :, :, z].T, cmap="gray", origin="lower")
ax[4].imshow(np.ma.masked_equal(lab[:, :, z].T, 0), cmap=cmap, vmin=0, vmax=3, origin="lower", alpha=.6)
ax[4].set_title("label: necrotic / oedema / enhancing"); ax[4].axis("off")
fig.suptitle(f"{sub}, slice {z}"); fig.tight_layout(); fig.savefig(f"{OUT}/example_case.png", dpi=120); plt.close(fig)

open(f"{OUT}/eda_summary.txt", "w").write("\n".join(lines))
print("\n".join(lines)); print("figures in", OUT)
