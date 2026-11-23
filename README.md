# Conditional Generative Models for Synthetic ECG Heartbeats and Minority-Class Augmentation

## Short Description

This project implements conditional generative models (GAN and VAE) for synthesizing ECG heartbeats from the MIT-BIH Arrhythmia Database, with applications to minority-class augmentation for imbalanced classification tasks.

## Main Objectives

- Segment annotated ECG recordings into approximately 250-sample heartbeat windows.
- Implement a conditional 1D GAN as the primary generator.
- Implement a conditional VAE for comparison.
- Evaluate synthetic signal fidelity, diversity, downstream classification utility, and privacy risk.
- Provide a Gradio demonstration for interactive exploration.

## Technology Stack

- **Python**: 3.11+
- **Deep Learning**: PyTorch
- **ECG I/O & Annotation**: WFDB
- **Numerical Computing**: NumPy, SciPy
- **Machine Learning**: scikit-learn
- **Imbalance Learning**: imbalanced-learn
- **Plotting**: Matplotlib
- **Web Interface**: Gradio

## Repository Structure

```
ecg-synthesis/
├── data/           # Raw and processed data directories
├── notebooks/      # Jupyter notebooks for exploration
├── src/            # Python source packages
│   ├── data/       # Data loading and preprocessing
│   ├── models/     # Generator and discriminator models
│   ├── training/   # Training loops and utilities
│   ├── evaluation/ # Evaluation metrics and analysis
│   └── utils/      # Helper functions
├── scripts/        # Utility scripts
├── configs/        # Configuration files
├── app/            # Gradio demonstration
├── tests/          # Unit and integration tests
├── outputs/        # Generated outputs
│   ├── checkpoints/ # Model checkpoints
│   ├── figures/    # Generated figures/plots
│   └── results/    # Evaluation results
├── .gitignore      # Git exclusions
├── README.md       # This file
└── requirements.txt # Dependencies (created later)
```

## Current Development Status

**Iteration 0 — Environment & test harness (done)**

- Pinned dependencies in `requirements.txt` (CPU PyTorch locally; CUDA build on Colab/Kaggle).
- Central config: `configs/default.yaml` (256-sample beats at 360 Hz: 90 before / 166 after the R-peak, MLII lead, classes N/S/V).
- `src/utils/config.py`: config loading with absolute paths, patient-split loading, seeding, device selection.
- Tests in `tests/` (run with `python -m pytest`), including patient-split integrity checks.

**Split note:** the split follows the de Chazal DS1/DS2 inter-patient protocol, except that record 202 is moved to train because 201 and 202 come from the same patient. Paced records 102, 104, 107 and 217 are excluded.

**Iteration 1 — Data download & AAMI class statistics (done)**

- `scripts/download_data.py`: downloads all 48 MIT-BIH records (signals + `atr` annotations) into `data/raw/mitdb`, one record at a time with retries, then verifies every file against PhysioNet's SHA-256 checksums.
- `src/data/aami.py`: maps MIT-BIH beat symbols to AAMI classes (N: N L R e j · S: A a J S · V: V E · F: F · Q: / f Q); non-beat annotations are ignored.
- `src/data/mitbih.py`: reads annotations and signals, selecting the lead by name (record 114 has MLII on channel 1).
- `scripts/class_stats.py`: writes per-record and per-split counts to `outputs/results/`.

Beat counts on the project split (MLII available in every used record):

| Split | Records | N | S | V | S % | V % |
|---|---|---|---|---|---|---|
| train | 18 | 38,322 | 791 | 2,617 | 1.90 | 6.27 |
| validation | 5 | 9,605 | 208 | 1,190 | 1.89 | 10.82 |
| test | 21 | 42,198 | 1,782 | 3,202 | 3.78 | 6.79 |

(% are of N+S+V.) On the standard DS1/DS2 grouping the counts reproduce de Chazal et al. (2004) exactly (DS1: 45,866 / 944 / 3,788; DS2: 44,259 / 1,837 / 3,221).

**Iteration 2 — Beat segmentation (done)**

- `src/data/preprocess.py`: zero-phase 0.5–40 Hz Butterworth band-pass on the whole MLII record; 256-sample window around every annotated N/S/V beat (R-peak at index 90); RR features (previous, next, local mean); per-beat normalisation (`zscore` or `minmax` to [-1, 1]).
- `scripts/build_dataset.py`: writes `data/processed/beats_{train,validation,test}.npz` with the beats (in mV), labels (0=N, 1=S, 2=V), record/sample/symbol provenance and RR features. Normalisation is applied at load time (`src/data/dataset.py`), so the classifier and GAN can use different scalings.
- `scripts/plot_beats.py`: example beats and class means → `outputs/figures/`.

| Split | Beats | N | S | V | Dropped at record edges |
|---|---|---|---|---|---|
| train | 41,714 | 38,306 | 791 | 2,617 | 16 |
| validation | 11,000 | 9,602 | 208 | 1,190 | 3 |
| test | 47,163 | 42,180 | 1,782 | 3,201 | 19 |

Notes: S beats are morphologically close to N; many S windows contain the next beat at ~380 ms because S beats occur in fast runs. RR intervals across unannotated stretches (e.g. the flutter episode in record 207) are very long and must be clipped if used as features.

No models have been implemented yet.

## Warning

**Generated ECG signals are experimental and not suitable for medical diagnosis.** These outputs are intended for research and educational purposes only. Do not use for clinical decision-making or patient care.

## Getting Started

1. Ensure Python 3.11+ is installed.
2. Activate the virtual environment: `.\.venv\Scripts\Activate.ps1`
3. Install CPU PyTorch: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`
4. Install the remaining dependencies: `pip install -r requirements.txt`
5. Download the data: `python scripts/download_data.py`
6. Build the beat dataset: `python scripts/build_dataset.py`
7. Run the tests: `python -m pytest` (data tests are skipped until steps 5–6 are done)