"""
00_prepare_data.py  -  GBM-337 (OpenNeuro ds007045)  ->  compact cache + splits

Kaggle: CPU notebook, Internet not needed. Add Input: tinymomo/glioma.
Run with "Save Version -> Save & Run All". About 20-40 minutes.
Then: Output -> New Dataset -> "glioma-cache".

Per subject it:
  loads T1, T1ce, T2, FLAIR + tumour mask  ->  checks shapes and labels
  -> crops to the brain  ->  saves one compressed .npz (float16 images, uint8 label)
Then it writes:
  manifest.csv   one row per subject (site, sizes, label volumes, problems)
  splits.json    patient-level split: train 60 / label 15 / val 10 / test 15,
                 stratified by site and whole-tumour volume, fixed seed
  report.txt     summary to send back
"""

import os, re, glob, json
import numpy as np
import pandas as pd
import nibabel as nib

SEED = 42
SEQS = {"t1": "t1", "t1ce": "t1ce", "t2": "t2", "flair": "flair"}   # file key -> channel name
ORDER = ["t1", "t1ce", "t2", "flair"]                            # channel order in the cache
OUT = "/kaggle/working/glioma_cache"
MARGIN = 2
SHARES = {"train": 0.60, "label": 0.15, "val": 0.10, "test": 0.15}
os.makedirs(f"{OUT}/cases", exist_ok=True)

# ---------- locate the data inside /kaggle/input ----------
masks = sorted(glob.glob("/kaggle/input/**/*tumor-mask.nii*", recursive=True))
if not masks:
    print("No masks found. What /kaggle/input contains (first 40 files):")
    for i, p in enumerate(glob.iglob("/kaggle/input/**/*", recursive=True)):
        print("  ", p)
        if i > 40: break
    raise SystemExit("Send this listing to fix the paths.")
root = masks[0].split("/masks/")[0] if "/masks/" in masks[0] else os.path.dirname(os.path.dirname(os.path.dirname(masks[0])))
img_root = glob.glob(f"{root}/images/**/processing_MNI152_skull-stripped_N4", recursive=True)
img_root = img_root[0] if img_root else f"{root}/images"
print("data root:", root, "\nimage root:", img_root, "\nmasks found:", len(masks))

# ---------- participants.tsv ----------
part_path = glob.glob(f"{root}/participants.tsv") or glob.glob("/kaggle/input/**/participants.tsv", recursive=True)
part = pd.read_csv(part_path[0], sep="\t") if part_path else pd.DataFrame()
print("participants.tsv:", part.shape, list(part.columns))

def find_image(sub, key):
    pats = [f"{img_root}/{sub}/{sub}_{key}_MNI152_brain_n4.nii*",
            f"{img_root}/**/{sub}_{key}_MNI152_brain_n4.nii*",
            f"{root}/**/{sub}_{key}_MNI152_brain_n4.nii*"]
    for p in pats:
        hit = glob.glob(p, recursive=True)
        if hit:
            return hit[0]
    return None

rows = []
for mpath in masks:
    sub = os.path.basename(mpath).split("_")[0]          # e.g. sub-BA2
    site = re.match(r"sub-([A-Za-z]+)", sub).group(1)          # e.g. BA
    rec = {"subject": sub, "site": site, "problem": ""}
    try:
        paths = {k: find_image(sub, k) for k in SEQS}
        missing = [k for k, p in paths.items() if p is None]
        if missing:
            rec["problem"] = "missing " + ",".join(missing); rows.append(rec); continue

        vols = [np.asarray(nib.load(paths[k]).dataobj, dtype=np.float32) for k in ORDER]
        mimg = nib.load(mpath)
        mask = np.rint(np.asarray(mimg.dataobj)).astype(np.uint8)
        shapes = {v.shape for v in vols} | {mask.shape}
        if len(shapes) != 1:
            rec["problem"] = f"shape mismatch {shapes}"; rows.append(rec); continue
        labels = set(np.unique(mask).tolist())
        if not labels <= {0, 1, 2, 3}:
            rec["problem"] = f"unexpected labels {sorted(labels)}"; rows.append(rec); continue

        brain = np.zeros(mask.shape, bool)
        for v in vols:
            brain |= v != 0
        idx = np.argwhere(brain)
        lo = np.maximum(idx.min(0) - MARGIN, 0)
        hi = np.minimum(idx.max(0) + 1 + MARGIN, mask.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        # z-score each sequence inside the brain BEFORE float16 (raw N4 values can exceed float16's 65504)
        chans = []
        for v in vols:
            c = v[sl].astype(np.float64)
            inside = c != 0
            mu, sd = c[inside].mean(), c[inside].std() + 1e-8
            z = np.where(inside, (c - mu) / sd, 0.0)
            chans.append(np.clip(z, -20, 20))
        image = np.stack(chans).astype(np.float16)
        if not np.isfinite(image).all():
            rec["problem"] = "non-finite values after normalisation"; rows.append(rec); continue
        label = mask[sl]
        np.savez_compressed(f"{OUT}/cases/{sub}.npz", image=image, label=label,
                            bbox_lo=lo, bbox_hi=hi, orig_shape=np.array(mask.shape),
                            affine=mimg.affine, channels=np.array(ORDER))

        wt = int((label > 0).sum()); tc = int(np.isin(label, [1, 3]).sum()); et = int((label == 3).sum())
        rec.update(orig_shape="x".join(map(str, mask.shape)), crop_shape="x".join(map(str, label.shape)),
                   wt_vox=wt, tc_vox=tc, et_vox=et, has_et=et > 0, labels=" ".join(map(str, sorted(labels))))
    except Exception as e:
        rec["problem"] = f"{type(e).__name__}: {e}"
    rows.append(rec)
    if len(rows) % 25 == 0:
        print(f"{len(rows)}/{len(masks)} done")

man = pd.DataFrame(rows)
ok = man[man.problem == ""].copy()

# ---------- patient-level split, stratified by site and tumour-volume tercile ----------
rng = np.random.default_rng(SEED)
ok["vol_bin"] = pd.qcut(ok.wt_vox.rank(method="first"), 3, labels=False)
ok["split"] = ""
# A repeating 20-slot pattern (12 train, 3 label, 2 val, 3 test) is dealt across all strata in turn,
# so the global shares are exact and every site/size stratum gets a fair mix, even small ones.
pattern = ["train"] * 12 + ["label"] * 3 + ["val"] * 2 + ["test"] * 3
rng.shuffle(pattern)
k = 0
for _, grp in ok.groupby(["site", "vol_bin"]):
    ids = grp.index.to_numpy().copy(); rng.shuffle(ids)
    for i in ids:
        ok.loc[i, "split"] = pattern[k % len(pattern)]; k += 1
man = man.merge(ok[["subject", "split"]], on="subject", how="left")
man.to_csv(f"{OUT}/manifest.csv", index=False)
splits = {s: sorted(ok.subject[ok.split == s]) for s in SHARES}
json.dump({"seed": SEED, "channels": ORDER, "splits": splits}, open(f"{OUT}/splits.json", "w"), indent=1)

# ---------- report ----------
lines = [
    "=== REPORT ===",
    f"subjects with masks: {len(man)} | usable: {len(ok)} | problems: {(man.problem != '').sum()}",
    "problems: " + "; ".join(f"{r.subject}: {r.problem}" for r in man[man.problem != ''].itertuples())[:1500],
    f"sites: {ok.site.value_counts().to_dict()}",
    f"original shapes: {ok.orig_shape.value_counts().to_dict()}",
    f"crop shapes (max): {ok.crop_shape.max()}",
    f"cases without ET: {(~ok.has_et.astype(bool)).sum()}",
    f"WT voxels median / min / max: {int(ok.wt_vox.median())} / {ok.wt_vox.min()} / {ok.wt_vox.max()}",
    "split sizes: " + str({s: len(v) for s, v in splits.items()}),
    "split x site:\n" + ok.pivot_table(index="site", columns="split", values="subject", aggfunc="count", fill_value=0).to_string(),
    f"participants.tsv rows: {len(part)} | columns: {list(part.columns)}",
]
if len(part) and "participant_id" in part.columns:
    in_tsv = set(part.participant_id)
    lines.append(f"masked subjects not in participants.tsv: {sorted(set(man.subject) - in_tsv)[:30]}")
    lines.append(f"participants.tsv subjects without mask: {sorted(in_tsv - set(man.subject))[:30]}")
size_gb = sum(os.path.getsize(p) for p in glob.glob(f"{OUT}/cases/*.npz")) / 1e9
lines.append(f"cache size: {size_gb:.2f} GB")
report = "\n".join(lines)
open(f"{OUT}/report.txt", "w").write(report)
print(report)
