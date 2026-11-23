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

**Iteration 3 — Baseline classifier and non-generative augmentation (done)**

- `src/models/classifier.py`: 1D-CNN (4 conv blocks, position-preserving pooled head), morphology only (no RR features), so that generated beats can be added to its training data later.
- `src/data/augment.py`: random oversampling and SMOTE. Every augmentation method raises S and V to `target_ratio` (0.25) × N count = 9,576 beats each.
- `src/training/classifier.py`: Adam + cross-entropy, **fixed budget of 15 epochs, final weights evaluated**. Validation is monitored only: the validation patients are dominated by atypical records (203: noisy, multiform PVCs; 118/207: S beats on bundle-branch-block morphology), and best-validation-epoch selection picked epoch 1 for every method.
- `scripts/train_classifier.py --augment none|oversample|smote --seeds ...` saves metrics (JSON) and checkpoints.

First results on the unseen test patients (single seed 42; multi-seed results come in Iteration 7):

| Method | Macro-F1 | N F1 | S F1 | V F1 | S Se | V Se |
|---|---|---|---|---|---|---|
| Real only | 0.608 | 0.949 | 0.047 | 0.828 | 0.051 | 0.954 |
| Random oversampling | 0.636 | 0.921 | 0.051 | 0.937 | 0.093 | 0.913 |
| SMOTE | 0.527 | 0.895 | 0.038 | 0.648 | 0.062 | 0.960 |

S beats are almost never recognised on new patients from morphology alone. This is the gap the generative augmentation targets. V F1 varies a lot between runs (0.65–0.94), so single-seed differences between methods are not yet meaningful.

**Iteration 4 — Conditional GAN (implemented; full ECG training pending)**

- `src/models/gan.py`: generator = 2 BiLSTM layers (50 units, forward/backward summed) + per-time-step linear layer + tanh, with noise z ∈ R^T (Delaney et al. 2019); discriminator = the paper's 4CNN Conv-ReLU-MaxPool stack (Table 2) + minibatch discrimination + linear output. **Deviation:** both are class-conditional (label embedding per time step in G, one-hot label channels in D).
- `src/training/gan.py`: non-saturating BCE loss (paper) or WGAN-GP (fallback), Adam lr 2e-4, 2 D updates per G update, class-balanced batches, per-class MMD every epoch with best/last checkpoints.
- `src/evaluation/fidelity.py`: unbiased MMD² with multi-scale RBF kernels (paper Eq. 11).
- `scripts/train_gan.py --data ecg|sine` trains, logs per-class MMD and saves sample figures.

Conditional sine-wave sanity check (paper Section 4.2.1, 3 frequency bands as classes, 40 epochs on CPU):

| Discriminator | Mean MMD² | Generated waves in their class's frequency band (per class) |
|---|---|---|
| 1CNN, no minibatch discrimination | ~3.0 | 0% / 0% / 100%, all samples identical (mode collapse) |
| 1CNN + minibatch discrimination (10) | 0.06 | 99.5% / 99.8% / 99.9%, diverse amplitudes and phases |

This reproduces the paper's finding that minibatch discrimination prevents mode collapse, so it is on by default (5 kernels) for ECG. Short ECG runs with both losses train without errors, but full ECG training (60 epochs) takes about 4 h on CPU and has not been run yet.

**Training the GAN on Colab:** `notebooks/train_gan_colab.ipynb`
1. Locally: `python scripts/make_bundle.py` → `ecg-synthesis.zip` (source only, ~50 KB; respects `.gitignore`).
2. Open the notebook in Colab, set *Runtime → T4 GPU*, run all cells and upload the zip when asked.
3. The notebook installs the missing packages, downloads and checks MIT-BIH, builds the beats, runs the tests, trains, plots the curves, and offers `gan_outputs_<tag>.zip`. With Google Drive enabled, checkpoints are written to Drive as they are saved.
4. Unzip the results in the local project root (paths match `outputs/`).

**Iteration 5 — Conditional VAE (done)**

- `src/models/vae.py`: conditional 1D convolutional VAE (Kingma & Welling 2014; CVAE conditioning). Encoder = 4 strided Conv-BN-LeakyReLU blocks on the beat plus one-hot label channels → μ, log σ² (latent dim 16); decoder = latent + one-hot label → 4 transposed-conv blocks → tanh (256 samples). Same `generate(labels)` interface as the GAN generator.
- `src/training/vae.py`: negative ELBO (summed squared error + β·KL, β = 1) with linear KL warm-up over 10 epochs. Same protocol as the GAN: training beats scaled to [-1, 1], class-balanced batches, per-class MMD against training beats each epoch, best/last checkpoints (best chosen only after warm-up).
- `scripts/train_vae.py` (runs on CPU, ~15 s/epoch).

Result of the 50-epoch run (CPU, 13 min): best epoch 46, mean MMD² 0.036 (N 0.039, S 0.042, V 0.028). Generated beats have the R-peak at the right position and class-typical shapes (narrow QRS for N/S, some S samples with a premature next beat, wide QRS for V) with varied baselines and amplitudes (no mode collapse). They show slight high-frequency jitter and smoother T waves than real beats. Validation −ELBO (unseen patients) stays at 13.6–15.1 while the training reconstruction error keeps falling, so later epochs fit the training patients more closely.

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