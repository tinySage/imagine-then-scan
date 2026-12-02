"""Run on Kaggle (CPU) with glioma-cache attached:   !pytest tests -q
Uses the real cache if found; otherwise builds a tiny fake one so the logic is still tested."""

import json, os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import (SUBSETS, FULL, apply_subset, to_regions, random_crop, augment,
                              GliomaDataset, find_cache, load_splits, load_case)


@pytest.fixture(scope="session")
def cache(tmp_path_factory):
    try:
        return find_cache()
    except FileNotFoundError:
        root = tmp_path_factory.mktemp("glioma_cache")
        os.makedirs(root / "cases")
        rng = np.random.default_rng(0)
        subs = [f"sub-T{i}" for i in range(8)]
        for s in subs:
            img = np.zeros((4, 60, 70, 60), np.float16)
            img[:, 5:55, 5:65, 5:55] = rng.normal(size=(4, 50, 60, 50))
            lab = np.zeros((60, 70, 60), np.uint8)
            lab[20:35, 20:35, 20:35] = 2; lab[24:30, 24:30, 24:30] = 1; lab[26:28, 26:28, 26:28] = 3
            np.savez_compressed(root / "cases" / f"{s}.npz", image=img, label=lab)
        json.dump({"splits": {"train": subs[:5], "label": subs[5:6], "val": subs[6:7], "test": subs[7:]}},
                  open(root / "splits.json", "w"))
        return str(root)


def test_fifteen_unique_subsets():
    assert len(SUBSETS) == 15 and len(set(SUBSETS)) == 15
    assert all(1 <= len(s) <= 4 for s in SUBSETS)


def test_regions_are_nested():
    lab = np.array([0, 1, 2, 3], np.uint8).reshape(4, 1, 1)
    r = to_regions(lab)
    assert r[:, :, 0, 0].tolist() == [[0, 1, 1, 1], [0, 1, 0, 1], [0, 0, 0, 1]]   # WT, TC, ET
    assert (r[2] <= r[1]).all() and (r[1] <= r[0]).all()


def test_apply_subset_zeros_missing_and_flags():
    img = np.ones((4, 3, 3, 3), np.float32)
    x = apply_subset(img, (0, 2))
    assert x.shape == (8, 3, 3, 3)
    assert x[0].all() and x[2].all() and not x[1].any() and not x[3].any()
    assert x[4:, 0, 0, 0].tolist() == [1, 0, 1, 0]


def test_crop_size_and_padding():
    rng = np.random.default_rng(0)
    img = np.ones((4, 50, 60, 70), np.float32); reg = np.zeros((3, 50, 60, 70), np.float32)
    reg[:, 20:25, 20:25, 20:25] = 1
    a, b = random_crop(img, reg, (64, 64, 64), rng)
    assert a.shape == (4, 64, 64, 64) and b.shape == (3, 64, 64, 64)


def test_augment_keeps_background_zero_and_labels_binary():
    rng = np.random.default_rng(1)
    img = np.zeros((4, 8, 8, 8), np.float32); img[:, 2:6, 2:6, 2:6] = 1
    reg = np.zeros((3, 8, 8, 8), np.float32); reg[:, 3:5, 3:5, 3:5] = 1
    a, b = augment(img, reg, rng)
    assert (a[img == 0] == 0).all()
    assert set(np.unique(b)) <= {0.0, 1.0} and b.sum() == reg.sum()


def test_splits_disjoint(cache):
    sp = load_splits(cache)
    seen = [s for v in sp.values() for s in v]
    assert len(seen) == len(set(seen)), "a patient appears in two splits"


def test_cached_case_is_valid(cache):
    sub = load_splits(cache)["train"][0]
    img, lab = load_case(cache, sub)
    assert img.shape[0] == 4 and img.shape[1:] == lab.shape
    assert np.isfinite(img).all()
    assert set(np.unique(lab)) <= {0, 1, 2, 3}


def test_dataset_train_and_eval(cache):
    sp = load_splits(cache)
    ds = GliomaDataset(cache, sp["train"][:2], mode="train", crop=(48, 48, 48), seed=0)
    item = ds[0]
    assert item["image"].shape == (8, 48, 48, 48) and item["label"].shape == (3, 48, 48, 48)
    assert item["image"].dtype == torch.float32 and 1 <= item["subset"].sum() <= 4
    ev = GliomaDataset(cache, sp["val"][:1], mode="eval")[0]
    assert ev["subset"].tolist() == [1, 1, 1, 1]
    assert ev["image"].shape[1:] == ev["label"].shape[1:]


def test_subset_sampling_covers_all(cache):
    sp = load_splits(cache)
    ds = GliomaDataset(cache, sp["train"][:1], mode="train", crop=(32, 32, 32), seed=3, preload=True)
    seen = {tuple(ds[0]["subset"].int().tolist()) for _ in range(400)}
    assert len(seen) == 15
