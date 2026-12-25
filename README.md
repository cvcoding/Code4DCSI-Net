# DCSI-Net: Diagnosis-Preserving Spectral Fusion and Low-Rank Subspace Projection

Official implementation of **DCSI-Net** for cross-center generalization in transvaginal ultrasound endometrial cancer diagnosis. DCSI-Net performs prior-gated conditional spectral fusion during training and projects out a low-rank scanner-perturbation subspace from pre-logit features. At deployment, the projector is algebraically folded into the final linear classifier, so inference uses a standard Swin-Transformer-Tiny with **zero added parameters or latency**.

> **Paper:** *Diagnosis-Preserving Spectral Fusion and Low-Rank Subspace Projection for Cross-Center Generalization in Endometrial Cancer Ultrasound* (Dongjing Shan, Chunxia Cheng, Lu Huang, Fengjuan Yao, Jing Huang, Chunxiang Zhang, Yong Tang).

---

## Highlights

- **Offline band-role prior.** Orthogonal 2D FFT over 16 radial bands; variance decomposition into disease, center, interaction, and residual components yields a statistical gate prior `g0` instead of a heuristic "low frequency = style" assumption.
- **Same-label cross-center spectral fusion.** Pairs same-class scans across source centers and perturbs only gate-selected amplitude bands along the cross-center residual direction, keeping phase exact and enforcing a Parseval-consistent FDA-referenced energy budget.
- **Low-rank twin-difference subspace.** Estimates a rank-`k` (`k=8`, `D=512`) nuisance subspace from EMA covariance of counterfactual twin differences `d = h_tilde - h`, then applies the orthogonal-complement projector `Pi_perp = I - U U^T` before the final linear layer.
- **Zero-overhead deployment.** Folds `W'_out = W_out @ Pi_perp` into the classifier at inference; the deployed network is plain Swin-T (28.6M parameters).

---

## Repository Structure

```text
Code4DCSI-Net/
├── ablation_train.py          # Single entry point: train / bands / role_eval / loco / backfill / verify / all
├── config.py                  # Global configuration, automatic source/target center discovery
├── engine.py                  # Variant definitions, training/evaluation loop, result aggregation
├── test.py                    # Standalone patient-level evaluation on held-out target centers
├── datasets/
│   └── dataset.py             # Patient-level multi-center dataset and data loaders
├── models/
│   ├── dann.py                # FreqDANN: dual-stream encoder, projection head, low-rank projector, folding
│   ├── encoders.py            # Swin-T / ResNet-50 encoders
│   ├── frequency.py           # Fourier utilities
│   ├── spectral_intervention.py  # BandRolePrior and ConditionalSpectralIntervention
│   ├── lowrank_projector.py   # EMA covariance, eigendecomposition, orthogonal-complement projection
│   ├── discriminator.py       # Domain discriminator (adversarial comparator only)
│   └── grl.py                 # Gradient reversal layer and schedule
├── losses/
│   └── losses.py              # L_cls, L_adv, L_cons, L_role and DCSITotalLoss
├── analysis/
│   ├── band_effects.py        # Stage 0: variance decomposition -> band_effects.json
│   ├── role_eval.py           # Three-level evaluation of L_role
│   └── verify_intervention.py # Spectral intervention self-check
├── utils/
│   └── utils.py               # Logging, seeding, checkpointing, patient-level metrics
└── diagnose_deyang_auc.py, analyze_band_selection.py, verify_*.py  # Diagnostic scripts
```

All results are written to `outputs/` inside this directory.

---

## Requirements

Tested with Python 3.8+ and PyTorch 1.12+ on CUDA.

```bash
pip install torch torchvision timm numpy scipy scikit-learn pandas pillow matplotlib tqdm psutil
```

`fvcore` is optional and only used by `test.py` for FLOPs estimation.

A CUDA GPU is recommended. ImageNet-pretrained Swin-Transformer-Tiny weights are downloaded automatically by `timm` on first run (`--no_pretrain` disables this).

---

## Dataset Preparation

The clinical ultrasound images cannot be distributed because of patient privacy and institutional data-use agreements. To reproduce the experiments, place the multi-center cohort in a directory `data1/` located **one level above this repository** (`../data1`), or set the environment variable `SDANET_DATA_ROOT` to its absolute path:

```bash
export SDANET_DATA_ROOT=/path/to/data1
```

Expected layout. The category directory names are Chinese literals read directly by `datasets/dataset.py`:

```text
data1/
├── <source_center_1>/
│   ├── 子宫内膜癌/          # cancer (label 1)
│   │   └── <patient_id>/
│   │       └── *.jpg, *.jpeg, *.png, *.tif, *.tiff, *.bmp
│   └── 正常子宫/            # normal (label 0; "正常" is also accepted)
│       └── <patient_id>/
│           └── *.jpg ...
├── <source_center_2>/
│   └── ...
└── 测试-<target_center>/     # prefix "测试-" = external test center
    ├── 子宫内膜癌/
    │   └── <patient_id>/
    └── 正常子宫/
        └── <patient_id>/
```

Key conventions:

- Directory names not starting with `测试-` are automatically discovered as **source centers** for training and validation; every directory starting with `测试-` is held out completely as an **external target center**.
- Each `<patient_id>` folder contains all scans of one patient. All images of a patient stay in the same split; no patient-level leakage occurs.
- Within each source center and class, 80% of patients are used for training and 20% for validation (stratified by hospital and class). Model selection uses internal patient-level validation AUC only.
- Supported image extensions: `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.bmp`.

In the published study, 7 source centers (3,508 patients, 17,125 images) and 3 external target centers (1,240 patients, 5,830 images) from ten hospitals were used.

---

## Quick Start

Run all commands from the repository root.

### Full pipeline (recommended)

```bash
python ablation_train.py all
```

This executes three stages in order:

1. `bands`: offline 16-band variance decomposition, producing `outputs/band_analysis/band_effects.json`.
2. `train`: all six variants with seeds `42 43 44` (paper protocol), producing `outputs/variants/results.csv` and `ablation_loo.csv`.
3. `role_eval`: counterfactual evaluation of `full` vs. `full_minus_role`, reusing already trained checkpoints.

If `band_effects.json` already exists, stage 1 is skipped unless `--run_bands` is passed.

### Train the full model only

```bash
python ablation_train.py train --variant full --seeds 42 43 44
```

Stage 0 must be completed first so that `band_effects.json` exists. Every DCSI variant loads this **real statistical prior**; training without it raises an error rather than silently falling back to a low-frequency heuristic (the legacy fallback requires explicit `--allow_fallback_prior` and is not for paper reproduction).

### Individual commands

```bash
python ablation_train.py list                          # list all variants and groups
python ablation_train.py bands                         # Stage 0 only
python ablation_train.py train --variant core          # main model + primary ablations + comparator
python ablation_train.py train --variant all --eval_only  # evaluate existing checkpoints only
python ablation_train.py role_eval --seeds 42 43 44     # L_role three-level assessment
python ablation_train.py backfill --dry_run            # list checkpoints missing from results.csv
python ablation_train.py backfill                      # evaluate those checkpoints without retraining
python ablation_train.py loco --centers <center_A> <center_B>  # leave-one-center-out
python ablation_train.py verify                        # spectral intervention self-check
python test.py --ckpt outputs/variants/full_seed42/checkpoints/best_model.pth
```

`results.csv`, `summary.json`, `ablation_loo.csv`, and `role_eval_runs.csv` are **accumulatively merged** by `(variant, seed, holdout_center)`, so running seeds in separate batches does not erase earlier records. Add `--overwrite` to discard previous records.

---

## Variants

`ablation_train.py` defines six controlled variants, all sharing the same Swin-T encoder, projection head, patient-level split, and optimization recipe.

| Variant | Low-rank projector | Spectral fusion | `lambda_role` | `lambda_adv` | Role |
|---|---:|---:|---:|---:|---|
| `full` | Yes (`k=8`) | Yes | 1.0 | 0.0 | **Complete DCSI-Net** (formerly `full_lowrank`) |
| `full_no_lowrank` | No | Yes | 1.0 | 0.0 | Ablation: remove low-rank projection |
| `full_no_intervention` | Yes | Identity | 1.0 | 0.0 | Ablation: remove spectral fusion; keeps dual-stream forward and `L_cons` |
| `full_minus_role` | Yes | Yes | 0.0 | 0.0 | Ablation: remove role constraint only |
| `model_adv` | No | No | 1.0 | 3.0 | Class-conditional domain-adversarial comparator |
| `model_adv_legacy` | No | No | 1.0 | 1.0 | Historical adversarial comparator before the fix |

Default hyperparameters: `image_size=224`, `feature_dim=512`, `num_bands=16`, `batch_size=16`, `num_epochs=100`, `lr_encoder=1e-4`, `lr_head=1e-3`, `weight_decay=1e-4`, `lambda_cons=0.2`, `lowrank_ema=0.99`, `lowrank_update_every=20`, `lowrank_warmup_epochs=5`, `lowrank_position=pre_logits`, `pairing=same_class`, `energy_budget_mode=fda_reference`, `seed=42`.

Important implementation details:

- Twin differences are computed in the pre-logit space (`D=512`) from same-label cross-center pairs. The top-`k` eigenvectors of the EMA covariance `C_Delta` are refreshed every `T_eig=20` iterations.
- The projector is inactive during the first `E_warm=5` epochs while covariance accumulates, then activated for both classification and consistency training.
- The frozen checkpoints store `lowrank_proj.eigvals`, `lowrank_proj.cov_ema`, and `lowrank_proj.basis_u`, enabling offline mechanism diagnostics without retraining.
- `model_adv` uses class-conditional adversarial alignment, global inverse-frequency domain balancing, and a 20-epoch GRL ramp; it is a comparator rather than a strict single-component ablation.

---

## Evaluation Protocol

- All metrics are computed at the **patient level**: predicted cancer probabilities are averaged over all scans of a patient before computing AUC, accuracy, F1, sensitivity, specificity, and ECE at threshold 0.5.
- The three external target centers never participate in training, validation, or hyperparameter selection.
- Main results are reported as mean ± standard deviation over three random seeds (`42, 43, 44`). Center-specific ROC curves with 95% bootstrap confidence bands aggregate patient probabilities across seeds.

### Main comparison (patient-level AUC, three unseen target hospitals)

| Method | #Params (M) | Deyang | Yubei | Luzhou | Overall |
|---|---:|---:|---:|---:|---:|
| **DCSI-Net (`full`)** | **28.6** | 0.815 | **0.860** | **0.928** | **0.902** |
| Domain-Adversarial (`model_adv`) | **28.6** | 0.699 | 0.798 | 0.857 | 0.828 |

Pooled thresholded metrics of DCSI-Net at 0.5: accuracy 0.842, F1 0.841, sensitivity 0.879, specificity 0.808, ECE 0.078. Among the eight baselines in the paper, the strongest pooled competitor is FACT (0.876, 49.6M parameters).

### Component ablation (mean ± std over three seeds, `outputs/variants`)

| Variant | Deyang | Yubei | Luzhou | Overall |
|---|---:|---:|---:|---:|
| **`full` (DCSI-Net)** | **0.815 ± 0.027** | 0.860 ± 0.047 | **0.928 ± 0.008** | **0.902 ± 0.008** |
| `full_no_lowrank` | 0.803 ± 0.079 | 0.818 ± 0.025 | 0.923 ± 0.017 | 0.892 ± 0.008 |
| `full_minus_role` | 0.740 ± 0.053 | 0.890 ± 0.020 | 0.916 ± 0.014 | 0.888 ± 0.015 |
| `full_no_intervention` | 0.739 ± 0.111 | **0.907 ± 0.029** | 0.919 ± 0.024 | 0.890 ± 0.021 |

The role constraint reduces mean gate drift from 0.511 to 0.0035. On the frozen checkpoints, the leading `k=8` directions (1.56% of `D=512`) carry `rho_8 = 0.727` of twin-difference perturbation energy (46.5× a random isotropic basis), and the low-rank projector adds +0.010 pooled AUC with zero inference cost after folding.

---

## Outputs

```text
outputs/
├── band_analysis/
│   ├── band_effects.json          # Offline band-role prior (required by all DCSI variants)
│   └── ...
└── variants/
    ├── results.csv                # Aggregated per-seed / per-center records
    ├── summary.json               # Mean ± std summary
    ├── ablation_loo.csv           # Paired same-seed differences vs. full
    └── <variant>_seed<seed>/
        ├── checkpoints/best_model.pth
        ├── logs/
        └── ...                    # Gate profiles, predictions, diagnostic JSONs
```

---

## Reproducibility Notes

1. **Run `bands` before `train`.** All DCSI variants require the real `band_effects.json` derived from the source centers. Mixed priors across runs will invalidate the paired ablation comparison.
2. **Keep the dataset version fixed.** Center-specific AUCs depend on the exact cohort snapshot; do not combine checkpoints trained on one data version with evaluation on another.
3. **Use the same three seeds** (`42 43 44`) for paired ablations and seed-ensemble ROC curves.
4. Checkpoint paths recorded in `run_args.json` are machine-specific; on a new machine `build_dcs_kwargs` falls back to `outputs/band_analysis/band_effects.json` when the recorded path is missing.

---

## Citation

If this code is useful for your research, please cite the corresponding paper (bibtex will be updated upon publication):

```bibtex
@article{shan2026dcsinet,
  title={Diagnosis-Preserving Spectral Fusion and Low-Rank Subspace Projection for Cross-Center Generalization in Endometrial Cancer Ultrasound},
  author={Shan, Dongjing and Cheng, Chunxia and Huang, Lu and Yao, Fengjuan and Huang, Jing and Zhang, Chunxiang and Tang, Yong},
  journal={Submitted},
  year={2026}
}
```

## Contact

For questions about the code, please open a GitHub issue or contact the corresponding authors listed in the paper.

## License

To be added upon publication.
