# Which Scan Next?

**Purpose-aware, uncertainty-guided MRI sequence acquisition for 3D glioblastoma segmentation**

Muktanan Mohapatra · M.Tech CSE, ITER, Siksha 'O' Anusandhan, Bhubaneswar

---

A brain-tumour MRI exam acquires T1, T1ce, T2 and FLAIR in one fixed order, whatever the segmentation will be used for. This project asks three questions with a single 3D network that segments from **any** of the 15 sequence subsets:

1. **Which scan next?** Does the best next sequence depend on the clinical purpose (surgery, radiotherapy, follow-up)?
2. **What do fixed clinical orders cost?** Compared with a learned purpose-aware order and with a per-patient oracle.
3. **When to stop?** Can the segmenter's own uncertainty decide, per patient and without ground truth, that a further scan (or a contrast injection) is not worth it?

Data: [OpenNeuro ds007045](https://openneuro.org/datasets/ds007045), 363 preoperative glioblastoma patients from 8 hospitals, expert labels (necrosis, oedema, enhancing tumour). Patient-level split: 217 train / 55 label / 37 validation / 54 test. The test split is locked in code and was run once.

## Key results (held-out test set, 54 patients)

| | Consensus order | Purpose order (ours) | Per-patient oracle |
| --- | --- | --- | --- |
| Surgery: tumour-core Dice after 2 scans | 0.758 | **0.898** | 0.900 |
| Follow-up: enhancing Dice after 2 scans | 0.653 | **0.873** | 0.875 |
| Radiotherapy: whole-tumour Dice after 2 scans | 0.857 | **0.882** | 0.894 |

- **Purpose changes the answer.** In about a third of partial exams, the best next scan for surgery is clearly worse for radiotherapy.
- **The segmenter knows when it is wrong.** Agreement across test-time passes correlates with true Dice at Spearman ρ ≈ 0.85–0.92, and voxel calibration error stays below 0.012.
- **Label-free adaptive stopping shortens scans.** Surgery exams are 2.1 min shorter (95% CI 1.5–2.7) at unchanged accuracy, and follow-up exams 3.1 min shorter (95% CI 2.5–3.7).
- **Radiotherapy can usually skip gadolinium.** About 75% of radiotherapy exams can omit contrast within 0.02 Dice of the full exam. Surgery and follow-up cannot.

## Interactive viewer

`viewer/` holds **Which Scan Next?**, a three.js particle viewer of real test patients: the tumour particles morph as each sequence is acquired, and uncertain particles shimmer. Data comes from `scripts/11_export_3d.py`. Run locally with `python -m http.server` inside `viewer/`.

## Pipeline

```
OpenNeuro NIfTI ──00──► brain-cropped, z-scored cache + splits
                 ──02──► subset-robust 3D SegResNet (8-channel input, random sequence dropout)
                 ──03──► every patient × 15 subsets → Dice, true gains, oracle            (E1, E2)
                 ──05──► policies: consensus / Kronberg / purpose order / oracle, stopping (E6, E7)
                 ──06──► TTA + MC-dropout uncertainty, calibration                       (E8)
                 ──07──► label-free per-patient stopping from uncertainty                (E9)
                 ──08──► all paper figures (PDF + PNG)
```

| Script | What it does | Hardware | Time |
| --- | --- | --- | --- |
| `00_prepare_data.py` | Raw data to cache, manifest and patient-level splits | CPU | ~20 min |
| `01_eda.py` | Volumes, intensities per hospital, example case | CPU | 2 min |
| `02_train_seg.py` | Train SegResNet or U-Net, resumable | GPU T4×2 | ~5–9 h |
| `03_true_gain.py` | Segment all 15 subsets, gains, oracle | GPU | ~1.5 h |
| `05_policies.py` | Acquisition policies, statistics, stopping | CPU | 2 min |
| `06_uncertainty.py` | Uncertainty features, calibration | GPU | ~2 h |
| `07_gain_predictor.py` | Adaptive stopping, val-tuned, test-reported | CPU | 2 min |
| `08_figures.py` | Figures 2–8 | CPU | 1 min |
| `09_compare_models.py` | SegResNet vs U-Net robustness | CPU | 1 min |
| `11_export_3d.py` | Particle data for the 3D viewer | CPU | 1 min |

## Running on Kaggle

Attach the `gliomacache` dataset, choose GPU T4×2, and run:

```python
!git clone -q https://github.com/tinySage/imagine-then-scan
!pip install -q -r imagine-then-scan/requirements-kaggle.txt
!pytest -q imagine-then-scan/tests

!python imagine-then-scan/scripts/02_train_seg.py --model segresnet
!python imagine-then-scan/scripts/03_true_gain.py --ckpt <run>/runs/seg_segresnet/best.pt
!python imagine-then-scan/scripts/05_policies.py --learn label --eval val
!python imagine-then-scan/scripts/06_uncertainty.py --ckpt <run>/runs/seg_segresnet/best.pt
!python imagine-then-scan/scripts/07_gain_predictor.py
!python imagine-then-scan/scripts/08_figures.py
```

For the final evaluation only, add `--final` to 03 and 06 and `--eval test` to 05. Every long step resumes after a session restart. To carry results across sessions, attach a previous notebook version as an input.

## Repository layout

```
scripts/         numbered pipeline steps (00–08)
src/data/        dataset, 15 sequence subsets, 8-channel input, crops, augmentation
tests/           unit tests (run on the real cache when attached, else on a synthetic one)
archive/         04_train_ae.py: latent autoencoder from the earlier generative plan, not used in the results
```

## Method notes

- **Input:** four sequences, zero-filled when missing, plus four availability flags. Outputs are whole tumour, tumour core and enhancing tumour, with nesting ET ⊆ TC ⊆ WT enforced.
- **Training:** each sample keeps a random non-empty subset of sequences, sampled uniformly over all 15.
- **True gain:** Δ = Dice(S ∪ {m}) − Dice(S) of the purpose region. The oracle is the per-patient argmax. The purpose order is the argmax of mean gain on the label split.
- **Costs:** T1 4 min, T1ce 5 min (plus a configurable contrast penalty), T2 4 min, FLAIR 5 min.
- **Statistics:** paired Wilcoxon tests with Holm correction, and patient-level bootstrap 95% confidence intervals.

## Limitations

Missing sequences are simulated by removing them from complete exams. All gains are measured with one segmenter; a U-Net repeat is in progress. Two of the eight hospitals contribute 77% of patients. The cohort is preoperative glioblastoma only. Research software; not for clinical use.

## Licence

Code: MIT. Data: see the licence on the OpenNeuro dataset page.
