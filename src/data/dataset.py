"""
Data layer for Imagine, Then Scan.

Reads the glioma-cache built by 00_prepare_data.py:
    <cache>/cases/sub-XX.npz   image (4, X, Y, Z) float16, z-scored, channels t1, t1ce, t2, flair
                               label (X, Y, Z) uint8, 0 bg / 1 necrotic / 2 oedema / 3 enhancing
    <cache>/splits.json        {"splits": {"train": [...], "label": [...], "val": [...], "test": [...]}}
    <cache>/manifest.csv

Main pieces
    find_cache()            locate the cache under /kaggle/input
    load_splits()           subject lists per split
    to_regions(label)       3 nested binary channels WT, TC, ET
    SUBSETS                 the 15 non-empty sequence subsets
    apply_subset(img, s)    zero missing channels + append 4 availability channels -> 8 channels
    GliomaDataset           torch Dataset: random 128^3 crop, augmentation, random subset
"""

import glob, json, os
from itertools import combinations

import numpy as np
import torch
from torch.utils.data import Dataset

SEQS = ["t1", "t1ce", "t2", "flair"]
REGIONS = ["WT", "TC", "ET"]
SUBSETS = [tuple(c) for r in range(1, 5) for c in combinations(range(4), r)]   # 15 subsets
FULL = (0, 1, 2, 3)


# ---------------- locating data ----------------
def find_cache(root="/kaggle/input"):
    hits = glob.glob(f"{root}/**/glioma_cache/splits.json", recursive=True)
    if not hits:
        raise FileNotFoundError(f"No glioma_cache/splits.json under {root}. Attach the glioma-cache dataset.")
    return os.path.dirname(hits[0])


def load_splits(cache):
    with open(f"{cache}/splits.json") as f:
        return json.load(f)["splits"]


def load_case(cache, subject):
    with np.load(f"{cache}/cases/{subject}.npz") as d:          # closes the file handle every read
        return d["image"].astype(np.float32), d["label"].astype(np.uint8)


# ---------------- labels and subsets ----------------
def to_regions(label):
    """uint8 label (X,Y,Z) -> float32 (3,X,Y,Z): WT = 1,2,3 ; TC = 1,3 ; ET = 3."""
    wt = label > 0
    tc = (label == 1) | (label == 3)
    et = label == 3
    return np.stack([wt, tc, et]).astype(np.float32)


def subset_name(subset):
    return "+".join(SEQS[i] for i in subset)


def apply_subset(image, subset):
    """image (4,...) -> (8,...): missing sequences zeroed, then 4 availability channels (1 = acquired)."""
    avail = np.zeros(4, dtype=image.dtype)
    avail[list(subset)] = 1
    masked = image * avail.reshape(4, *([1] * (image.ndim - 1)))
    flags = np.broadcast_to(avail.reshape(4, *([1] * (image.ndim - 1))), image.shape)
    return np.concatenate([masked, flags], axis=0)


# ---------------- cropping and augmentation ----------------
def pad_to(arr, size):
    """Pad spatial dims (last 3) up to at least `size` with zeros."""
    pads = [(0, 0)] * (arr.ndim - 3)
    for s, t in zip(arr.shape[-3:], size):
        extra = max(t - s, 0)
        pads.append((extra // 2, extra - extra // 2))
    return np.pad(arr, pads)


def random_crop(image, regions, size, rng, p_tumour=2 / 3):
    """Crop `size` from (C,X,Y,Z) arrays. With prob p_tumour the crop is centred near a tumour voxel."""
    image, regions = pad_to(image, size), pad_to(regions, size)
    shape = np.array(image.shape[1:])
    size = np.array(size)
    tumour = np.argwhere(regions[0] > 0)
    if len(tumour) and rng.random() < p_tumour:
        centre = tumour[rng.integers(len(tumour))]
        start = np.clip(centre - size // 2, 0, shape - size)
    else:
        start = np.array([rng.integers(0, s - c + 1) for s, c in zip(shape, size)])
    sl = (slice(None),) + tuple(slice(a, a + c) for a, c in zip(start, size))
    return image[sl], regions[sl]


def augment(image, regions, rng):
    for axis in (1, 2, 3):                         # random flips
        if rng.random() < 0.5:
            image, regions = np.flip(image, axis), np.flip(regions, axis)
    scale = rng.uniform(0.9, 1.1, size=(image.shape[0], 1, 1, 1))
    shift = rng.uniform(-0.1, 0.1, size=(image.shape[0], 1, 1, 1))
    brain = image != 0                             # keep background at exactly 0
    image = np.where(brain, image * scale + shift, 0)
    return np.ascontiguousarray(image, dtype=np.float32), np.ascontiguousarray(regions)


# ---------------- dataset ----------------
class GliomaDataset(Dataset):
    """
    mode="train": random crop + augmentation + random subset (uniform over the 15)
    mode="eval" : whole brain-cropped volume, fixed subset (default FULL); use sliding-window inference
    Returns dict: image (8,...) float32, label (3,...) float32, subset (4,) float32, subject str
    """

    def __init__(self, cache, subjects, mode="train", crop=(128, 128, 128), subset=None,
                 seed=0, preload=False):
        assert mode in ("train", "eval")
        self.cache, self.subjects, self.mode = cache, list(subjects), mode
        self.crop, self.fixed_subset = tuple(crop), subset
        self.rng = np.random.default_rng(seed)
        self.mem = {s: load_case(cache, s) for s in self.subjects} if preload else None

    def __len__(self):
        return len(self.subjects)

    def _get(self, s):
        return self.mem[s] if self.mem is not None else load_case(self.cache, s)

    def __getitem__(self, i):
        subject = self.subjects[i]
        image, label = self._get(subject)
        regions = to_regions(label)
        if self.mode == "train":
            image, regions = random_crop(image, regions, self.crop, self.rng)
            image, regions = augment(image, regions, self.rng)
            subset = self.fixed_subset or SUBSETS[self.rng.integers(len(SUBSETS))]
        else:
            subset = self.fixed_subset or FULL
        x = apply_subset(image, subset)
        avail = np.zeros(4, np.float32); avail[list(subset)] = 1
        return {"image": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                "label": torch.from_numpy(np.ascontiguousarray(regions, dtype=np.float32)),
                "subset": torch.from_numpy(avail),
                "subject": subject}


def worker_init_fn(worker_id):
    """Give each DataLoader worker its own random stream."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2**32)

def release_memory():
    """Return freed memory to the OS. Large numpy volumes otherwise fragment glibc's heap and RAM keeps climbing."""
    import ctypes, gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
