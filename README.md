<div align="center">

# Which Scan Next?

**Purpose-aware, uncertainty-guided MRI sequence acquisition for 3D glioblastoma segmentation**

[![Live demo](https://img.shields.io/badge/live_demo-imagine--then--scan.vercel.app-F4B6CC?style=for-the-badge&labelColor=000000)](https://imagine-then-scan.vercel.app)

![PyTorch](https://img.shields.io/badge/PyTorch-000000?style=flat-square&logo=pytorch&logoColor=F4B6CC)
![MONAI](https://img.shields.io/badge/MONAI-000000?style=flat-square)
![three.js](https://img.shields.io/badge/three.js-000000?style=flat-square&logo=threedotjs&logoColor=F4B6CC)
![Kaggle](https://img.shields.io/badge/trained_on-Kaggle_T4×2-000000?style=flat-square&logo=kaggle&logoColor=F4B6CC)
![License](https://img.shields.io/badge/license-MIT-000000?style=flat-square)

Muktanan Mohapatra · M.Tech Computer Science and Engineering · ITER, Siksha 'O' Anusandhan, Bhubaneswar

<a href="https://imagine-then-scan.vercel.app"><img src="docs/img/hero.png" alt="Which Scan Next? interactive viewer: a particle brain with the tumour in pink" width="100%"></a>

</div>

## Paper

**[Which Scan Next? (IEEE conference format, PDF)](paper/Which_Scan_Next_IEEE.pdf)** with LaTeX source in `paper/` (IEEEtran, compiles with `pdflatex main.tex`).

## The idea

A brain-tumour MRI exam acquires four sequences (T1, T1ce, T2, FLAIR) in one fixed order, whatever the segmentation will be used for. But a **surgeon** needs the tumour core, a **radiotherapy** plan needs the whole tumour including oedema, and **follow-up** tracks the enhancing tumour. One 3D network that can segment from **any** of the 15 sequence subsets lets us ask:

1. **Which scan next?** Does the best next sequence depend on the clinical purpose?
2. **What do fixed clinical orders cost?** Compared with a learned purpose-aware order and a per-patient oracle.
3. **When to stop?** Can the network's own uncertainty decide, per patient and without ground truth, that another scan, or a contrast injection, is not worth it?

<div align="center">
<img src="docs/img/morph.gif" alt="Tumour particles morph from the T1-only segmentation to the T1 + T1ce segmentation" width="560"><br>
<sub>Adding T1ce: every particle flies from where the network thought the tumour was to where it now believes it is, and the shimmer (uncertainty) settles.</sub>
</div>

## Key results

Held-out test set, 54 patients, never seen during training or tuning.

| Dice after 2 sequences | Clinical consensus order | Learned purpose order | Per-patient oracle |
| --- | ---: | ---: | ---: |
| Surgery (tumour core) | 0.758 | **0.898** | 0.900 |
| Radiotherapy (whole tumour) | 0.857 | **0.882** | 0.894 |
| Follow-up (enhancing tumour) | 0.653 | **0.873** | 0.875 |

- **Purpose changes the answer.** In about a third of partial exams, the best next scan for surgery is clearly worse for radiotherapy.
- **A simple learned order is nearly optimal.** It comes within 0.003–0.005 (area under the Dice curve) of choosing the best scan for each patient individually.
- **The network knows when it is wrong.** Disagreement across 8 test-time passes tracks true Dice (Spearman ρ 0.86–0.92), with voxel calibration error below 0.012.
- **Label-free stopping shortens exams.** Surgery exams are 2.1 min shorter (95% CI 1.5–2.7) at unchanged accuracy, and follow-up exams 3.1 min shorter (95% CI 2.5–3.7).
- **Radiotherapy can usually skip gadolinium.** 75% of exams stay within 0.02 Dice of the full exam without contrast.
- **Robust to the architecture.** A 3D U-Net reproduces the findings, with 93% of next-scan decisions identical.

## Interactive viewer

**[imagine-then-scan.vercel.app](https://imagine-then-scan.vercel.app)** replays real test-set exams one sequence at a time. Choose a patient, what the segmentation is for, and the scan order, then press **Next scan**.

| Radiotherapy: FLAIR alone lifts whole-tumour Dice from 0.61 to 0.92 | Clinical order: contrast comes last, so the tumour stays blurry |
| --- | --- |
| <img src="docs/img/radiotherapy.png" alt="Radiotherapy view with labelled oedema, core and enhancing tumour"> | <img src="docs/img/clinical_order.png" alt="Clinical consensus order for follow-up"> |
| **About the study:** question, glossary, data, results and limitations | **On a phone** |
| <img src="docs/img/about.png" alt="About the study panel"> | <img src="docs/img/phone.png" alt="Phone layout" width="260"> |

The viewer is plain HTML and three.js (`viewer/`), fed by `scripts/11_export_3d.py`. Run it locally with `python -m http.server` inside `viewer/`.

## Figures

<table>
<tr><td width="50%"><img src="docs/figures/fig3_policies.png" alt="Dice versus sequences acquired for each policy"><br><sub><b>Policies.</b> Dice of the purpose region as sequences are added. The learned order (blue) jumps at the second scan; the clinical orders wait for contrast.</sub></td>
<td width="50%"><img src="docs/figures/fig5_tradeoff.png" alt="Dice versus scan time for stopping rules"><br><sub><b>Stopping.</b> Dice against scan time. Stars mark the thresholds chosen on validation; the adaptive rule reaches the same Dice minutes earlier.</sub></td></tr>
<tr><td><img src="docs/figures/fig6_calibration.png" alt="Uncertainty against true Dice and voxel reliability"><br><sub><b>Uncertainty.</b> Label-free disagreement tracks true Dice; voxel probabilities are close to calibrated.</sub></td>
<td><img src="docs/figures/fig8_sites.png" alt="Dice per hospital"><br><sub><b>Hospitals.</b> Full-exam Dice per hospital on the test set, with bootstrap intervals.</sub></td></tr>
<tr><td colspan="2"><img src="docs/figures/fig7_case.png" alt="Test patient sub-ME2: segmentation and uncertainty as sequences are added"><br><sub><b>One patient, acquiring for surgery.</b> With T1 alone the core leaks into oedema (Dice 0.51) and the uncertainty sits exactly on that band. T1ce fixes it (0.96); FLAIR and T2 add nothing, so the exam can stop after two scans.</sub></td></tr>
</table>

## Data

[OpenNeuro ds007045](https://openneuro.org/datasets/ds007045): 363 preoperative glioblastoma patients from 8 hospitals, with expert segmentations (necrotic core, oedema, enhancing tumour), registered to MNI152 at 1 mm. Patient-level split: 217 train, 55 for learning orders, 37 validation, 54 test. The test split is locked in code and was run once.

## Method

- **One subset-robust segmenter.** A 3D SegResNet with 8 input channels (four sequences, zero-filled when missing, plus four availability flags) and nested outputs (ET ⊆ TC ⊆ WT). It is trained with random sequence dropout, so it handles all 15 subsets.
- **Exhaustive evaluation.** Every evaluation patient is segmented under all 15 subsets, so every acquisition policy is scored on identical segmentations.
- **True gain:** Δ = Dice(S ∪ {m}) − Dice(S) for the purpose region. The oracle picks the per-patient best scan; the learned order picks the best mean gain on the label split.
- **Uncertainty:** 8 passes with test-time flips and MC dropout give predictive entropy, mutual information and agreement between passes.
- **Adaptive stopping:** gradient boosting on those label-free features predicts each scan's gain. The exam stops when predicted gain per minute falls below a threshold chosen on validation.
- **Statistics:** paired Wilcoxon tests with Holm correction, and patient-level bootstrap 95% CIs.

## Pipeline

```
OpenNeuro NIfTI ──00──► brain-cropped, z-scored cache + patient-level splits
                 ──02──► subset-robust 3D SegResNet / U-Net (random sequence dropout)
                 ──03──► every patient × 15 subsets → Dice, true gains, oracle
                 ──05──► consensus / Kronberg / learned order / oracle, stopping, statistics
                 ──06──► TTA + MC-dropout uncertainty, calibration
                 ──07──► label-free per-patient stopping
                 ──08──► paper figures            ──09──► SegResNet vs U-Net
                 ──11──► particle data for the 3D viewer
```

| Script | What it does | Hardware | Time |
| --- | --- | --- | --- |
| `00_prepare_data.py` | Raw data to cache, manifest and patient-level splits | CPU | ~20 min |
| `01_eda.py` | Volumes, intensities per hospital, example case | CPU | 2 min |
| `02_train_seg.py` | Train SegResNet or U-Net; resumable, RAM-safe chunks | GPU T4×2 | ~5–9 h |
| `03_true_gain.py` | Segment all 15 subsets; gains and oracle | GPU | 0.5–1.5 h |
| `05_policies.py` | Acquisition policies, statistics, stopping | CPU | 2 min |
| `06_uncertainty.py` | Uncertainty features and calibration | GPU | ~2 h |
| `07_gain_predictor.py` | Adaptive stopping, tuned on val, reported on test | CPU | 2 min |
| `08_figures.py` | Figures 2–8, PDF and PNG | CPU | 1 min |
| `09_compare_models.py` | Robustness across architectures | CPU | 1 min |
| `11_export_3d.py` | Particle data for the viewer | CPU | 1 min |

## Running on Kaggle

Attach the `gliomacache` dataset, choose GPU T4×2, and run:

```python
!git clone -q https://github.com/tinySage/imagine-then-scan
!pip install -q -r imagine-then-scan/requirements-kaggle.txt
!pytest -q imagine-then-scan/tests

S = "imagine-then-scan/scripts"
for i in range(8):                                   # RAM-safe chunks, resumes automatically
    !python {S}/02_train_seg.py --model segresnet --resume auto --chunk 40
!python {S}/03_true_gain.py --ckpt /kaggle/working/runs/seg_segresnet/best.pt
!python {S}/05_policies.py --learn label --eval val
!python {S}/06_uncertainty.py --ckpt /kaggle/working/runs/seg_segresnet/best.pt
!python {S}/07_gain_predictor.py
!python {S}/08_figures.py
```

For the final evaluation only, add `--final` to 03 and 06 and `--eval test` to 05. To carry results across sessions, attach a previous notebook version as an input.

## Repository layout

```
scripts/        pipeline steps 00–11
src/data/       dataset, 15 sequence subsets, 8-channel input, crops, augmentation
tests/          unit tests (real cache when attached, otherwise synthetic)
viewer/         Which Scan Next? interactive particle viewer (deployed on Vercel)
paper/          IEEE-format paper: LaTeX source, figures and PDF
docs/           screenshots and figures for this README
archive/        latent autoencoder from an earlier generative plan, not used in the results
```

## Limitations

Missing sequences are simulated by withholding them from complete exams. Two of the eight hospitals contribute 77% of patients, and the cohort is preoperative glioblastoma only. Scan times are typical values and the contrast penalty is a modelling choice. This is research software and must not be used for diagnosis or treatment decisions.

## Licence

Code: MIT. Data: OpenNeuro ds007045 under its own licence.

<div align="center"><sub>© 2026 Muktanan Mohapatra</sub></div>
