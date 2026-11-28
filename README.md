# Conditional Generative Models for Synthetic ECG Heartbeats and Minority-Class Augmentation

AI4009 Generative AI (Fall 2026), FAST-NUCES Karachi — Vishal Kothari (23K-0040), Samay Kumar (23K-0620).

Class-conditional generators for single ECG heartbeats (AAMI classes N, S, V) trained on the MIT-BIH Arrhythmia Database with an inter-patient split. The main model follows Delaney et al. (2019), *Synthesis of Realistic ECG using Generative Adversarial Networks* (BiLSTM generator, CNN discriminator, MMD/DTW evaluation, presence-disclosure privacy test), made class-conditional; a conditional VAE is the comparison model. Synthetic S and V beats are used to augment a beat classifier, which is tested on patients never seen in training, and the generators are checked for memorisation and membership leakage. A Gradio demo generates labelled synthetic beats.

> **Synthetic ECG from this project is for research and teaching only and is not suitable for medical diagnosis.**

## Results at a glance

| Question | Answer |
|---|---|
| Can the paper's GAN generate realistic N/S/V beats? | Not as published: with BCE (paper loss) the discriminator won within 5 epochs; WGAN-GP was stable but placed R-peaks at random (the BiLSTM generator has no notion of position). With time-position inputs, a per-beat latent, a wider critic without minibatch discrimination and a weight EMA (**GAN v2**), it does: MMD² 0.016–0.023 vs real training beats (old GAN 0.51–0.77). |
| GAN or VAE? | GAN v2 matches the real data better (MMD² a third to two thirds of the VAE's, recall 0.46–0.75 vs 0.21–0.51, real-like diversity); the VAE is more precise for N and is cheaper and stable to train. |
| Does augmentation help the classifier on unseen patients? | No significant gain. Macro-F1 over 5 seeds: none 0.601 ± 0.056, oversampling 0.594, SMOTE 0.575, VAE 0.613 ± 0.024, GAN v2 0.607 ± 0.015. Generated beats mainly make training **more stable across seeds**; S beats stay almost undetected (F1 ≈ 0.05) because a single-beat morphology window carries little of what distinguishes S from N across patients. |
| Do the generators memorise training beats? | No beat-level copies (copy rate ≈ 0; SMOTE: 50%). But both reveal which *patients* were in the training set (membership AUC 0.85–0.91, close to releasing real beats of those patients, 0.87–0.97). The better the GAN got, the more it leaked (60-epoch GAN 0.46–0.80): the fidelity–privacy trade-off. |

Details, tables and figures for each step are in the [development log](#development-log) below; result files are written to `outputs/results/` and figures to `outputs/figures/`.

## Technology Stack

- **Python** 3.11+, **PyTorch** 2.15 (CPU locally; CUDA on Colab for GAN training)
- **WFDB** (MIT-BIH I/O), **SciPy** (filtering, Welch PSD), **NumPy**, **pandas**
- **scikit-learn**, **imbalanced-learn** (SMOTE), **fastdtw** (DTW cross-check in tests)
- **Matplotlib** (figures), **Gradio** (demo), **pytest** (tests)

## Repository Structure

```
ecg-synthesis/
├── app.py                    # Gradio demo
├── configs/
│   ├── default.yaml          # all settings: data window, models, training, checkpoints used
│   └── patient_split.json    # inter-patient train / validation / test records
├── notebooks/
│   └── train_gan_colab.ipynb # GAN training on a Colab GPU
├── scripts/                  # command-line entry points (see "Reproducing the results")
├── src/
│   ├── data/                 # MIT-BIH reading, AAMI mapping, segmentation, datasets, augmentation, sine data
│   ├── models/               # conditional GAN (BiLSTM G, CNN D), conditional VAE, 1D-CNN classifier
│   ├── training/             # GAN / VAE / classifier training loops, multi-seed experiments
│   ├── evaluation/           # fidelity (MMD, DTW, PSD, precision/recall), classification metrics, privacy
│   ├── demo/                 # demo logic without Gradio (unit-tested)
│   └── utils/                # config, seeding, plotting
├── tests/                    # pytest suite (data tests skip until the dataset is built)
├── data/                     # raw/ and processed/ (not in git)
├── outputs/                  # checkpoints/, results/, figures/ (not in git)
└── requirements.txt
```

## Getting Started

1. Ensure Python 3.11+ is installed.
2. Activate the virtual environment: `.\.venv\Scripts\Activate.ps1`
3. Install CPU PyTorch: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`
4. Install the remaining dependencies: `pip install -r requirements.txt`
5. Download the data: `python scripts/download_data.py`
6. Build the beat dataset: `python scripts/build_dataset.py`
7. Run the tests: `python -m pytest` (data tests are skipped until steps 5–6 are done)
8. Run the demo: `python app.py` and open the printed URL (http://127.0.0.1:7860, or the next free port; `--port` to choose one, `--share` for a public link, e.g. on Colab). It needs the processed dataset and at least one generator checkpoint.

## Reproducing the results

After steps 1–6 above (times: CPU laptop unless noted):

| Step | Command | Output |
|---|---|---|
| Class statistics, example beats | `python scripts/class_stats.py`, `python scripts/plot_beats.py` | `outputs/results/class_counts_*.csv`, `outputs/figures/beats_examples_train.png` |
| Conditional VAE (~13 min) | `python scripts/train_vae.py` | `outputs/checkpoints/vae/vae/` |
| Conditional GAN v2 (~50 min on a T4) | `python scripts/train_gan.py --data ecg --preset v2 --epochs 100 --tag ecg_v2`, or the Colab notebook | `outputs/checkpoints/gan/ecg_v2/` |
| Fidelity and diversity | `python scripts/evaluate_fidelity.py` | `outputs/results/fidelity/`, `outputs/figures/fidelity/` |
| Augmentation comparison, 5 seeds (~1.5 h) | `python scripts/run_experiments.py` | `outputs/results/experiments/`, `outputs/figures/experiments/` |
| Privacy | `python scripts/evaluate_privacy.py` | `outputs/results/privacy/`, `outputs/figures/privacy/` |
| Demo | `python app.py` | — |

The generator checkpoints used by the last three steps and the demo are set in `configs/default.yaml` (`augmentation.gan_checkpoint`, `augmentation.vae_checkpoint`); each script also accepts `--gan` / `--vae`. The paper-style GAN runs from the log are `--loss bce` (default config) and `--loss wgan-gp --d-steps 5`.

## Development log

The project was built in iterations; each entry records what was added, the results at that point and the decisions taken.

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

**Iteration 4 — Conditional GAN (done; see Iterations 6 and 10 for the ECG runs)**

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

**Iteration 6 — Fidelity and diversity evaluation (done)**

- `src/evaluation/fidelity.py`: MMD² (paper Eq. 11); exact DTW (paper Section 3.7; vectorised, checked against `fastdtw` and a naive implementation); mean log Welch PSD distance; diversity ratio (mean pairwise distance generated / real); k-NN precision (realism) and recall (coverage) from Kynkäänniemi et al. (2019).
- `scripts/evaluate_fidelity.py`: per class, each source vs real **training** beats and vs real **test-patient** beats, with a real-vs-real floor. Outputs `outputs/results/fidelity/fidelity.csv` and figures (`class_means.png`, `power_spectra.png`, `examples.png`).

Results vs training beats (N: 1,000, S: 395, V: 1,000 per source; MMD² ↓, precision/recall ↑, diversity ≈ 1):

| Class | Source | MMD² | DTW | PSD L1 | Diversity | Precision | Recall |
|---|---|---|---|---|---|---|---|
| N | real (floor) | 0.000 | 54.5 | 0.011 | 1.03 | 0.95 | 0.92 |
| N | VAE | 0.039 | 56.8 | 0.073 | 0.88 | 0.82 | 0.21 |
| S | real (floor) | −0.002 | 46.2 | 0.027 | 0.96 | 0.96 | 0.95 |
| S | VAE | 0.051 | 44.1 | 0.048 | 0.79 | 0.95 | 0.51 |
| S | SMOTE | −0.002 | 49.6 | 0.033 | 0.92 | 0.99 | 0.91 |
| V | real (floor) | −0.001 | 55.4 | 0.005 | 0.99 | 0.92 | 0.96 |
| V | VAE | 0.043 | 59.3 | 0.130 | 0.81 | 0.78 | 0.41 |
| V | SMOTE | 0.001 | 58.2 | 0.028 | 0.98 | 0.98 | 0.92 |
| N | GAN (WGAN-GP, 60 ep.) | 0.768 | 59.6 | 0.500 | 1.40 | 0.01 | 0.10 |
| S | GAN (WGAN-GP, 60 ep.) | 0.575 | 46.1 | 0.094 | 0.92 | 0.30 | 0.01 |
| V | GAN (WGAN-GP, 60 ep.) | 0.514 | 54.9 | 0.294 | 0.96 | 0.04 | 0.00 |
| N | **GAN v2** (Iteration 10) | 0.023 | 61.4 | 0.026 | 1.00 | 0.56 | 0.46 |
| S | **GAN v2** | 0.017 | 44.8 | 0.021 | 0.96 | 0.89 | 0.75 |
| V | **GAN v2** | 0.016 | 52.6 | 0.041 | 0.95 | 0.61 | 0.56 |

Findings:
- The VAE produces realistic beats (high precision) but covers only part of the real variety (recall 0.21–0.51, diversity 0.79–0.88).
- SMOTE scores like real data because it interpolates between neighbouring training beats; that is closeness to the training set, which the privacy checks (Iteration 8) should reflect.
- Against unseen test patients even real training beats are far away (S: MMD² 0.88, precision 0.43), so the inter-patient gap is large; the VAE (S MMD² 0.96) is close to that floor.
- DTW rewards smooth, average beats (VAE S DTW below the real floor), consistent with the paper's remark that DTW favours mode-collapsed output; MMD and precision/recall are more informative.

**GAN status:** the first Colab run (BCE loss, paper settings, 60 epochs, 10 min on a T4) failed: the discriminator loss reached ~0 by epoch 5, the generator loss climbed to ~16, and the generator saturated its tanh (noise for N, flat lines for S/V). The best checkpoint is epoch 1, so the GAN rows in `fidelity.csv` describe that failed run, not the method. This matches the paper's report that its ECG GANs were highly unstable. Next step: WGAN-GP (the planned fallback). A short local check (4 epochs × 60 iterations, 5 critic steps) stayed balanced (critic loss 0.1–0.5 instead of 0) and S/V MMD² fell from ~3–4 to ~0.7 within 240 generator updates, while N was still flat. That is promising but not yet usable, so the full WGAN-GP run is next; the Colab notebook now runs it by default (`TAG = "ecg_wgangp"`, `--loss wgan-gp --d-steps 5`).

**WGAN-GP run (Colab T4, 60 epochs, 29 min):** stable throughout (critic loss −1.3 to −3.7, no divergence). Mean MMD² fell from 3.9 to 0.5–1.0 within 5 epochs, then fluctuated; the best checkpoint is the final epoch (0.63), so it was still improving.
- **S and V** look ECG-like: QRS at the R-peak position, a premature next beat at ~235 samples for S, a wide QRS with two T-wave patterns for V. S samples are very similar to each other.
- **N fails**: no R-peak, wandering shapes, even though N has the most training data.
- **Metrics** (table above): MMD² 0.51–0.77, about 10× the VAE's. Precision is low (S 0.30, V 0.04, N 0.01) and recall is ~0: in raw-signal space most GAN beats fall outside the real-data neighbourhoods (jitter, baseline offsets) and cover very little of the real variety.
- The class-mean plot shows GAN artefacts at both window edges (jumps at −250 ms and +450 ms), a BiLSTM boundary effect; the VAE mean lies almost on the real mean.
- Compared with the BCE run (discriminator won, generator saturated), WGAN-GP fixes the stability problem, but at 60 epochs its beats are clearly less faithful than the VAE's.

**Iteration 7 — Augmentation comparison over 5 seeds (done; GAN v2 added in Iteration 10)**

- `src/data/augment.py`: `generative_oversample` samples only the missing S/V beats from a trained GAN/VAE and z-scores them like the real beats (z-score of a min-max beat equals the z-score of the original). Every method fills S and V to 0.25 × N = 9,576 beats each.
- `src/training/experiments.py` + `scripts/run_experiments.py`: one classifier per (method, seed), seeds 0–4, the same 15-epoch budget and initialisation per seed. Results are labelled by generator run (`gan-ecg_wgangp`), so a better GAN checkpoint can be added without overwriting. Outputs `outputs/results/experiments/{runs,summary}.csv` and `outputs/figures/experiments/augmentation_comparison.png`.

Test set (21 unseen patients), mean ± std over 5 seeds; Δ is the mean paired difference to no augmentation (same seed):

| Method | Macro-F1 | S F1 | V F1 | S Se | S PPV | V Se | V PPV | Δ macro-F1 |
|---|---|---|---|---|---|---|---|---|
| none | 0.601 ± 0.056 | 0.041 ± 0.015 | 0.829 ± 0.135 | 0.050 | 0.036 | 0.937 | 0.766 | — |
| oversample | 0.594 ± 0.045 | 0.049 ± 0.011 | 0.823 ± 0.116 | 0.087 | 0.035 | 0.936 | 0.754 | −0.007 |
| SMOTE | 0.575 ± 0.053 | 0.041 ± 0.017 | 0.776 ± 0.146 | 0.073 | 0.030 | 0.944 | 0.687 | −0.026 |
| VAE | **0.613 ± 0.024** | 0.046 ± 0.011 | **0.858 ± 0.057** | 0.059 | 0.046 | 0.936 | 0.797 | +0.012 |
| GAN (WGAN-GP, 60 ep.) | 0.610 ± 0.037 | 0.049 ± 0.023 | 0.828 ± 0.092 | 0.044 | 0.064 | 0.909 | 0.779 | +0.008 |
| GAN v2 (Iteration 10) | 0.607 ± **0.015** | 0.042 ± 0.011 | 0.849 ± 0.056 | 0.063 | 0.039 | 0.944 | 0.776 | +0.005 |

Findings:
- No method clearly beats training on real beats only: every Δ is smaller than the seed-to-seed spread (std 0.02–0.06), and each method beats the baseline on 3 of 5 seeds.
- The generative methods have the best mean macro-F1 and markedly **lower variance** (VAE std 0.024 vs 0.056), mainly through more stable V F1 and V precision. SMOTE is the worst on average.
- S stays essentially undetected (F1 ≈ 0.05) whichever method is used. The morphology-only classifier cannot separate S from N across patients (S beats differ from N mainly in timing, which a 256-sample window centred on one beat barely captures), and none of the methods add that information.
- The single-seed (42) baseline numbers from Iteration 3 (oversample 0.636 vs none 0.608) were within this seed noise; the multi-seed result is the one to report.

**Iteration 8 — Privacy: memorisation and presence disclosure (done; GAN rows: 60-epoch WGAN-GP → GAN v2)**

- `src/evaluation/privacy.py`: nearest-neighbour distances (distance to closest record, DCR), a memorisation report, the paper's presence-disclosure test (Sec. 3.8: sample r records from the training set and r from unseen patients, claim "member" if a synthetic beat lies within ε × mean pairwise distance, sweep r and ε) and a threshold-free membership AUC.
- `scripts/evaluate_privacy.py`: per class, half of the training beats are the attacked members and the memorisation reference; non-members are test-patient beats. Released sets: VAE, GAN (size = class training count, N capped at 10,000), SMOTE (S/V), plus two references: **real-same** (the other half of the training beats, i.e. publishing real data of the same patients) and **real-other** (validation-patient beats, which never saw the members). Euclidean distance on [−1, 1] beats, as in the paper. Outputs `outputs/results/privacy/{summary,presence_disclosure}.csv`, `presence_disclosure.png`, `dcr_histograms.png`.

| Class | Released | Membership AUC | Median DCR | Copy rate |
|---|---|---|---|---|
| N | VAE | 0.905 | 0.84 | 0.000 |
| N | GAN (60 ep. → v2) | 0.464 → 0.892 | 5.23 → 1.04 | 0.000 → 0.000 |
| N | real-same / real-other | 0.971 / 0.499 | 0.49 / 2.59 | 0.054 / 0.000 |
| S | VAE | 0.869 | 1.24 | 0.004 |
| S | GAN (60 ep. → v2) | 0.733 → 0.851 | 3.85 → 1.40 | 0.000 → 0.000 |
| S | SMOTE | 0.958 | 0.57 | **0.506** |
| S | real-same / real-other | 0.868 / 0.228 | 1.10 / 7.50 | 0.086 / 0.000 |
| V | VAE | 0.913 | 1.02 | 0.003 |
| V | GAN (60 ep. → v2) | 0.799 → 0.886 | 3.58 → 1.02 | 0.000 → 0.000 |
| V | SMOTE | 0.977 | 0.35 | **0.502** |
| V | real-same / real-other | 0.945 / 0.339 | 0.65 / 3.04 | 0.063 / 0.000 |

Median distance between a training beat and its nearest *other* training beat (same-recording near-duplicates): N 0.48, S 1.19, V 0.66; unseen-patient beat to nearest training beat: N 1.96, S 2.44, V 2.05. Copy rate = share of released beats closer to a training beat than the 5th percentile of those within-training distances. AUC 0.5 = the attacker learns nothing.

Findings:
- **No record-level memorisation by the generators.** VAE and GAN copy rates are ≈ 0; the VAE's median DCR is at or above the within-training distance (N 0.84 vs 0.48, S 1.24 vs 1.19, V 1.02 vs 0.66) and the GAN's is far above it. **SMOTE does memorise**: half of its beats are as close to a training beat as a same-recording near-duplicate, as expected from interpolating between neighbours.
- **The VAE still discloses which patients were in the training set.** Its membership AUC (0.87–0.91) is almost as high as publishing other real beats of the same patients (0.87–0.97). Because the members and non-members are different *patients* (the inter-patient split), the attack detects patient-level presence: the VAE reproduces each training patient's typical morphology without copying individual beats.
- **Fidelity–privacy trade-off (Hayes et al. 2019).** The 60-epoch GAN leaked least (AUC 0.46–0.80; at the paper's thresholds ε ≤ 0.3 it made almost no claims for N and S) only because it was the least faithful generator. Once the GAN was fixed (GAN v2, Iteration 10), its AUC rose to 0.85–0.89, just below the VAE's, while it still copies no beats (copy rate 0, median DCR at or above the within-training distance). As in the paper, precision approaches 0.5 once ε is large enough to claim most records.
- The real-other reference gives AUC < 0.5 for S and V: validation-patient beats happen to resemble the test patients more than the training patients, so the patient shift itself moves the baseline away from 0.5.
- Limitation (as in the paper): Euclidean distance only; DTW-based matching, which would catch shifted or stretched copies, is left out.

**Iteration 9 — Gradio demo (done)**

- `app.py` (Gradio 6.32): pick a generator (GAN or VAE, whichever checkpoints exist), a class (N/S/V), a number of beats and a seed, then generate. The page shows the generated beats, their class mean ± std against real training beats, and two automatic checks for each batch:
  - the class a classifier trained on real beats only assigns to each beat (the share recognised as the requested class);
  - the distance from each beat to its closest real training beat, compared with how close real beats of that class are to each other (a quick memorisation check, as in Iteration 8).
- Beats download as a CSV whose header marks them as synthetic and not for diagnosis; the warning is also shown on the page and in every figure title. A second tab shows the saved result figures (augmentation comparison, fidelity, privacy).
- `src/demo/core.py` holds the logic without Gradio so it is unit-tested (`tests/test_demo.py`). Example outputs (seed 0, 16 beats): VAE S beats are 81% recognised as S; the 60-epoch GAN's V beats only 44% as V. With GAN v2 (Iteration 10, now the default) 500 beats per class are recognised as N 99%, S 65%, V 100% (VAE: 99%, 68%, 98%), with no near-copies.
- Environment note: Windows Smart App Control began blocking the pandas 3.1.1 binary (`pandas/_libs/lib`) even after a reinstall, while 3.1.0 loads, so `requirements.txt` now pins `pandas==3.1.0`. On first load after an install, Smart App Control can block a newly installed extension once; re-running fixes that.

**Iteration 10 — Stabilised GAN, "v2" (done)**

Diagnosis of the paper-style WGAN-GP generator (the 60-epoch run, and a 150-epoch Colab run that was worse: best mean MMD² 0.72 at epoch 73, oscillating between 0.7 and 3.0):
- **The generator had no clock.** Every real beat has its R-peak at sample 90 (the maximum is within ±5 samples for 97% of N, 76% of S, 78% of V training beats), but a BiLSTM fed only i.i.d. noise and the label cannot tell where sample 90 is. Only 15% of the 60-epoch GAN's N beats peaked there (150-epoch run: 0%), so its class means were flat.
- **Minibatch discrimination conflicts with WGAN-GP:** it makes the critic's score of one beat depend on the rest of the batch, while the gradient penalty constrains each beat's score on its own. Its features had grown to ~110 against ~1 for the convolutional ones.

Fixes (`scripts/train_gan.py --preset v2`; all optional, the defaults remain the paper architecture):
- generator: 8 sinusoidal time-position inputs and a 16-dim per-beat latent at every step (`pos_dim`, `latent_dim`);
- critic: same layout as the paper's 4CNN with more channels (16/32/64/64, `wide_4cnn`), no minibatch discrimination;
- Adam lr 1e-4, betas (0, 0.9), 5 critic steps (Gulrajani et al. 2017);
- an exponential moving average (decay 0.999, warmed up) of the generator weights is evaluated and saved;
- training logs the share of generated beats whose peak is at the R-peak position.

A 400-iteration CPU check already showed the effect (R-peak in place N/S/V: old 0/4/4%, v2 46/65/53%). Full run on a Colab T4 (`TAG = "ecg_v2"`, 100 epochs, 50 min): smooth, monotone training; mean MMD² 1.24 → 0.14 by epoch 6 → **0.016** at the best epoch (94), against 0.63 for the 60-epoch GAN; R-peak in place 98/96/82%.

Results (GAN v2 is now `augmentation.gan_checkpoint`, used by the experiments and the demo):
- **Fidelity (Iteration 6 table):** MMD² 0.016–0.023, 30–40× lower than the old GAN and about half the VAE's (0.039–0.051), for every class and against test patients too (N 0.14 vs VAE 0.16, S 0.90 vs 0.96, V 0.90 vs 1.06). Much better coverage than the VAE (recall 0.46/0.75/0.56 vs 0.21/0.51/0.41) and real-like diversity (0.95–1.00 vs 0.79–0.88); the VAE stays more precise on N (0.82 vs 0.56). A small upturn remains in the last ~10 samples of the window (a BiLSTM edge effect).
- **Augmentation (Iteration 7 table):** macro-F1 0.607 ± 0.015, the **lowest seed-to-seed variance of all methods**, but the same mean as the others; S detection does not improve (F1 0.04). Better beats do not fix the morphology-only classifier's S problem.
- **Privacy (Iteration 8 table):** no copies, but patient-level presence disclosure is now close to the VAE's (AUC 0.85–0.89), i.e. the fidelity–privacy trade-off.
