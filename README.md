# Imagine, Then Scan

Generative value of information for patient-specific MRI acquisition in glioblastoma segmentation.
Data: OpenNeuro ds007045 (363 patients, 8 hospitals), cached as the Kaggle dataset `glioma-cache`.

## Run on Kaggle
```python
!git clone https://github.com/tinySage/imagine-then-scan.git
%cd imagine-then-scan
!pip install -q -r requirements-kaggle.txt
!pytest tests -q
!python scripts/01_eda.py
```

## Layout
- `scripts/00_prepare_data.py`: raw OpenNeuro data -> brain-cropped, z-scored float16 cache + patient-level splits
- `scripts/01_eda.py`: volumes, intensity by site, example case
- `src/data/dataset.py`: loader, 15 sequence subsets, 8-channel input, crops, augmentation
- `tests/test_data.py`: unit tests (run on the real cache if attached)
