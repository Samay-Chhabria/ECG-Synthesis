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

No data has been downloaded and no models have been implemented yet.

## Warning

**Generated ECG signals are experimental and not suitable for medical diagnosis.** These outputs are intended for research and educational purposes only. Do not use for clinical decision-making or patient care.

## Getting Started

1. Ensure Python 3.11+ is installed.
2. Activate the virtual environment: `.\.venv\Scripts\Activate.ps1`
3. Install CPU PyTorch: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`
4. Install the remaining dependencies: `pip install -r requirements.txt`
5. Run the tests: `python -m pytest`