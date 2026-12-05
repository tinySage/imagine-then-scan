"""
11_export_3d.py  -  particle data for the "Scan Story" 3D viewer.

For a few test patients, exports one JSON (base64 binary inside) with:
    brain       ~N points on the brain surface (full resolution)
    per subset  (all 15) particles for oedema, tumour core and enhancing tumour, sampled from the model's
                segmentation; particle i of a region is matched across subsets (Morton order), so the
                viewer can morph particle i from one scan step to the next
                + per-particle uncertainty (predictive entropy, 0-1)
    truth       expert-label particles (optional overlay)
    numbers     true Dice and label-free estimate per subset and region
    orders      learned purpose order (from label split) and the label-free stop step per purpose

CPU, ~1 min. Needs gliomacache, uncertainty/maps/test, uncertainty/features_test.csv, gains/gains_label.csv.
    !python scripts/11_export_3d.py                                   # auto-picks 3 instructive patients
    !python scripts/11_export_3d.py --cases sub-ME2,sub-KA03,sub-BO5
Output: /kaggle/working/viewer/scan_story_data.json  (~3-6 MB; send it back for the viewer)
"""

import argparse, base64, glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import SEQS, SUBSETS, REGIONS, subset_name, find_cache, load_case

p = argparse.ArgumentParser()
p.add_argument("--cases", default="", help="comma list; default: one instructive case per purpose")
p.add_argument("--split", default="test")
p.add_argument("--roots", default="/kaggle/working,/kaggle/input")
p.add_argument("--brain-pts", type=int, default=45000)
p.add_argument("--pts", default="5000,4000,2500", help="particles for oedema, core, enhancing")
p.add_argument("--stop-q", type=float, default=0.96, help="label-free stop: estimated Dice >= q")
p.add_argument("--out", default="/kaggle/working/viewer")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
ROOTS = a.roots.split(",")
NP = dict(zip(["oedema", "core", "enhancing"], map(int, a.pts.split(","))))
PURPOSE = {"surgery": "TC", "radiotherapy": "WT", "followup": "ET"}
rng = np.random.default_rng(7)


def find(pattern):
    for r in ROOTS:
        h = sorted(glob.glob(f"{r}/**/{pattern}", recursive=True))
        if h:
            return h[0]
    raise SystemExit(f"missing {pattern}")


cache = None
for r in ROOTS:
    try:
        cache = find_cache(r); break
    except Exception:
        pass
if cache is None:
    raise SystemExit("attach gliomacache")
mdir = os.path.dirname(find(f"maps/{a.split}/*.npz"))
feat = pd.read_csv(find(f"features_{a.split}.csv"))
gains = pd.read_csv(find("gains/gains_label.csv"))
mean_gain = gains.groupby(["S", "m", "purpose"]).delta.mean()


def key(names):
    return "+".join(s for s in SEQS if s in names)


def purpose_order(purpose, start):
    have = [start]
    while len(have) < 4:
        S = key(have)
        miss = [m for m in SEQS if m not in have]
        have.append(max(miss, key=lambda m: mean_gain.get((S, m, purpose), -1)))
    return have


# ---------------- choose cases ----------------
td = feat.pivot_table(index=["subject", "region"], columns="subset", values="true_dice")
have_maps = {os.path.basename(f)[:-4] for f in glob.glob(f"{mdir}/*.npz")}
vol = feat[(feat.subset == "t1+t1ce+t2+flair")].pivot_table(index="subject", columns="region", values="vol")


def pick(region, first, second, used):
    q = td.xs(region, level="region")
    q = q[q.index.isin(have_maps) & ~q.index.isin(used)]
    ok = q[(q["t1+t1ce+t2+flair"] > 0.85) & (q[key([first, second])] > 0.85) & q[first].between(0.3, 0.8)
           & (vol[region].reindex(q.index) > vol[region].median())]
    if not len(ok):
        ok = q
    return (ok[key([first, second])] - ok[first]).idxmax()


if a.cases:
    cases = a.cases.split(",")
else:
    cases = []
    for purpose, region in PURPOSE.items():
        o = purpose_order(purpose, "t1")
        cases.append(pick(region, o[0], o[1], cases))
print("cases:", cases)


# ---------------- particles ----------------
def morton(pts):
    """Morton (Z-order) code of integer coords: nearby points get nearby ranks -> smooth index matching."""
    x = pts.astype(np.uint32) & 0x3FF
    code = np.zeros(len(x), np.uint64)
    for b in range(10):
        for d in range(3):
            code |= ((x[:, d] >> b) & 1).astype(np.uint64) << np.uint64(3 * b + d)
    return code


def sample(mask, n, unc=None):
    """n points inside mask (voxel coords, jittered), Morton-sorted; with per-point uncertainty."""
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    sel = idx[rng.integers(0, len(idx), n)]
    u = unc[tuple(sel.T)] if unc is not None else np.zeros(n)
    pts = sel + rng.random((n, 3))
    o = np.argsort(morton(pts))
    return pts[o].astype(np.float32), u[o].astype(np.float32)


def surface(brain, n):
    from scipy.ndimage import binary_erosion
    shell = brain & ~binary_erosion(brain, iterations=2)
    pts, _ = sample(shell, n)
    return pts


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()


out = {"version": 1, "regions": list(NP), "seqs": SEQS, "cases": []}
for sub in cases:
    img, lab = load_case(cache, sub)
    brain = img[:4].any(0)
    centre = np.argwhere(brain).mean(0)
    scale = 1.0 / (np.ptp(np.argwhere(brain), 0).max() / 2)     # brain fits in [-1, 1]

    def norm(pts):
        q = (pts - centre) * scale
        return np.stack([q[:, 0], q[:, 2], -q[:, 1]], 1).astype(np.float16)   # x right, y up, z towards viewer

    mp = np.load(f"{mdir}/{sub}.npz")
    prob, ent = mp["prob"] / 255.0, mp["entropy"] / 255.0          # (15, 3, X/2, Y/2, Z/2)

    def full(v):                                                    # (..., X/2, Y/2, Z/2) -> (..., X, Y, Z)
        u = np.repeat(np.repeat(np.repeat(v, 2, -3), 2, -2), 2, -1)
        out = np.zeros(v.shape[:-3] + lab.shape, u.dtype)
        sx, sy, sz = (min(a_, b_) for a_, b_ in zip(u.shape[-3:], lab.shape))
        out[..., :sx, :sy, :sz] = u[..., :sx, :sy, :sz]
        return out

    case = {"id": sub, "brain": b64(norm(surface(brain, a.brain_pts))), "subsets": {}, "numbers": {}, "orders": {}}
    t = {"oedema": np.isin(lab, (2,)), "core": np.isin(lab, (1,)), "enhancing": lab == 3}
    case["truth"] = {r: b64(norm(sample(m, NP[r] // 2)[0])) for r, m in t.items()}
    for i, s in enumerate(SUBSETS):
        name = subset_name(s)
        m = full(prob[i]) > 0.5
        m[1] &= m[0]; m[2] &= m[1]
        e = full(ent[i])
        regions = {"oedema": (m[0] & ~m[1], e[0]), "core": (m[1] & ~m[2], e[1]), "enhancing": (m[2], e[2])}
        entry = {}
        for r, (mask, u) in regions.items():
            pts, uu = sample(mask, NP[r], u)
            entry[r] = {"p": b64(norm(pts)), "u": b64((np.clip(uu, 0, 1) * 255).astype(np.uint8)), "n": int(len(pts))}
        case["subsets"][name] = entry
        f = feat[(feat.subject == sub) & (feat.subset == name)].set_index("region")
        case["numbers"][name] = {reg: {"dice": round(float(f.loc[reg, "true_dice"]), 3),
                                       "est": round(float(f.loc[reg, "sample_dice"]), 3)} for reg in REGIONS}
    for purpose, reg in PURPOSE.items():
        o = {}
        for start in SEQS:
            order = purpose_order(purpose, start)
            stop = 4
            for k in range(1, 5):
                if case["numbers"][key(order[:k])][reg]["est"] >= a.stop_q:
                    stop = k; break
            o[start] = {"order": order, "stop": stop}
        case["orders"][purpose] = o
    out["cases"].append(case)
    print(f"  {sub}: done")

path = f"{a.out}/scan_story_data.json"
json.dump(out, open(path, "w"), separators=(",", ":"))
print(f"wrote {path}  ({os.path.getsize(path)/1e6:.1f} MB)")
