# 🥈 CSIRO Image2Biomass — 76th Private / 11th Public Place Solution

[![Kaggle Silver Medal](https://img.shields.io/badge/Kaggle-Silver%20Medal-20BEFF?logo=kaggle)](https://www.kaggle.com/competitions/csiro-biomass)
![Python](https://img.shields.io/badge/Python-PyTorch%20%7C%20DINOv3%20%7C%20SigLIP%20%7C%20S5-orange)

**Public leaderboard:** global weighted R² = **0.777** · **Aligned out-of-fold (OOF):** weighted mean target-wise R² = **0.7897** for the constrained target-specific ensemble.

This repository documents our **76th-place private / 11th-place public** solution to the [CSIRO – Image2Biomass Prediction](https://www.kaggle.com/competitions/csiro-biomass) Kaggle competition. The approach combines three complementary vision-foundation-model pipelines to predict five dry-biomass components from top-view RGB images of Australian pasture.

It also includes supplementary analysis code and saved evaluation outputs prepared for our manuscript, *Uncertainty-Aware Multi-Target Pasture Biomass Estimation Using Heterogeneous Vision Foundation Models*.

> **Metric distinction:** The public leaderboard's **0.777** is the competition's **global weighted R²** on its public test subset. The **0.7897** is a **weighted mean of five target-wise R² values** on 357 aligned OOF training predictions, after the target-specific weights and agronomic constraints were applied. These scores use different evaluation data and different R² definitions; they should not be compared as equivalent measurements.

## 👥 Competition team

- **William Alabi** — [@williamalabi](https://www.kaggle.com/williamalabi)
- **Stefano Claes** — [@stefanoclss](https://www.kaggle.com/stefanoclss)
- **Evan Sinclair Smith** — [@evnsnclr](https://www.kaggle.com/evnsnclr)

The competition team is distinct from the wider authorship of the associated research manuscript.

## 🧠 Architecture overview

The final ensemble combines **S5-DINO**, **S5-SigLIP**, and **uncertainty-aware DINOv3 MIL**. All three produce five biomass predictions, but use different representations and processing strategies.

### Model 1: S5-DINO (multi-scale visual features)

- **Backbone:** pretrained DINOv3 ViT-Huge+ (1,280-dimensional crop embeddings).
- **Crops:** a 3 × 3 grid (9 fine crops) and a 2 × 2 grid (4 coarse crops): **13 crops per image**.
- **RGB vegetation features:** green fractional cover from HSV masking and the Excess Green Index (ExG).
- **Input representation:** 13 × (1,280 DINOv3 features + 2 vegetation indices) = **16,666 original feature values**. The implementation also concatenates a fold-fitted MinMax-scaled copy before reshaping for sequence processing.
- **Sequence processing:** four S5 state-space layers, followed by a context-aware regression head using mean and standard-deviation context features.
- **Output:** five nonnegative biomass components aggregated across the sequence positions.

### Model 2: S5-SigLIP (multi-scale semantic features)

- **Backbones:** pretrained DINOv3 ViT-Huge+ and SigLIP SO400M.
- **Crops:** the same 13-crop, two-scale image partitioning.
- **Eight image–text concept similarities:** bare soil, sparse pasture, medium pasture, dense pasture, green vegetation, dead vegetation, clover, and grass.
- **Three derived similarity ratios:** greenness, clover-to-grass, and vegetation-cover ratios. These are **derived from similarity scores**, not direct measurements of species abundance or vegetation cover.
- **Input representation:** 13 × (1,280 DINOv3 + 11 semantic + 2 RGB features) = **16,809 original feature values**, with original and fold-scaled representations combined for S5 processing.
- **Sequence processing:** four S5 layers and a context-aware regression head.

### Model 3: DINOv3 MIL uncertainty (18 tiles)

- **Backbone:** pretrained DINOv3 ViT-7B (4,096-dimensional tile embeddings).
- **Tiles:** a 3 × 6 grid of **18 image tiles**. Tile dimensions are aligned to multiples of the backbone's 16-pixel patch size; this is not the same as using only 16 × 16-pixel tiles.
- **Prediction head:** `MILUncertaintyHead`, comprising a feature projection and an MLP. It predicts a **mean (μ)** and **variance (σ²)** for each biomass component at each tile, then **sums** tile-level means and variances to obtain image-level predictions. **This implementation does not use an attention-weighted MIL head.**
- **Deep ensemble:** 5 folds × 3 members per fold, evaluated on original and horizontally flipped views: up to **30 member/view predictions per image**.
- **Uncertainty use:** variance is retained for analysis and **is not used to determine the final three-model fusion weights**.

The final competition inference pipeline is available in [`notebooks/3x6-mil.ipynb`](notebooks/3x6-mil.ipynb). Large pretrained checkpoints, trained fold weights, and cached features are external dependencies rather than files included in this repository package.

## ⚙️ Training, inference, and validation

| Component | Grouped validation | Inference views |
| --- | --- | --- |
| S5-DINO | 3-fold `GroupKFold`, grouped by image | Original crop order + two fixed crop-order shuffles (seeds 42 and 123) |
| S5-SigLIP | 3-fold `GroupKFold`, grouped by image | Original crop order + two fixed crop-order shuffles (seeds 42 and 123) |
| DINOv3 MIL uncertainty | 5-fold grouped validation, 3 ensemble members per fold | Original RGB view + horizontal flip |

The S5 models use fold-specific feature scaling, target scaling and a SmoothL1 regression objective. The uncertainty-aware MIL heads use a weighted Gaussian negative log-likelihood objective. Validation grouping prevents the same image from appearing in training and validation, **but does not establish independence across pasture sites, seasons, or similar acquisition conditions**.

## ⚖️ Ensemble optimisation and agronomic constraints

A grid search with **0.01** weight increments selected nonnegative model weights summing to one, separately for each biomass target, using aligned OOF predictions.

| Biomass target | DINOv3 MIL | S5-DINO | S5-SigLIP | OOF R² before constraints |
| --- | ---: | ---: | ---: | ---: |
| `Dry_Clover_g` | 0.33 | 0.31 | 0.36 | 0.8315 |
| `Dry_Dead_g` | 0.37 | 0.38 | 0.25 | 0.6013 |
| `Dry_Green_g` | 0.31 | 0.62 | 0.07 | 0.8498 |
| `Dry_Total_g` | 0.56 | 0.36 | 0.08 | 0.7924 |
| `GDM_g` | 0.25 | 0.69 | 0.06 | 0.8280 |

The documented final post-processing applies **partial** agronomic constraints:

1. Clip each prediction to **[0, 200] g**.
2. Where `Dry_Green_g + Dry_Dead_g > Dry_Total_g`, proportionally reduce the predicted green and dead components until their sum does not exceed the predicted total.

The final notebook **does not implement an additional `GDM_g <= Dry_Total_g` correction**. The applied constraints do not guarantee every possible biomass-component identity.

## 📊 Results

### Aligned OOF model and ensemble scores

**Metric:** weighted mean of target-wise R² on the same 357 images. Per-target weight fitting and these particular ensemble scores use the same aligned OOF predictions.

| Method | Weighted mean target-wise R² |
| --- | ---: |
| Uncertainty-aware DINOv3 MIL | 0.749575 |
| S5-SigLIP | 0.755562 |
| S5-DINO | 0.763084 |
| Three-model simple average | 0.786453 |
| Globally weighted ensemble | 0.787974 |
| Globally weighted ensemble + constraints | 0.787831 |
| Target-specific weighted ensemble, **before** constraints | **0.790070** |
| Target-specific weighted ensemble, **after** constraints | **0.789710** |

The higher **0.790070** score is the *unconstrained* OOF result. It must not be labelled as the final *constrained* score.

### Cross-fitted ensemble evaluation

Target-specific weights were also fitted on four of five meta-folds and evaluated on the held-out meta-fold:

| Metric | Simple average | Target-specific constrained ensemble |
| --- | ---: | ---: |
| Weighted mean target-wise R² | 0.7865 | 0.7856 |
| Global weighted R² | 0.8462 | 0.8465 |

The additional benefit of fitting target-specific weights was therefore **small and not consistently better than simple averaging**. These are meta-fold evaluations of existing OOF predictions, **not** a fully nested cross-validation of the complete training pipeline.

### MIL uncertainty analysis

The MIL predictive standard deviations were positively correlated with absolute prediction errors across all five targets (Spearman's **ρ = 0.2159–0.6723**). Retaining the 80% of images with the lowest predicted standard deviation reduced MAE for all five targets.

Uncalibrated nominal 95% Gaussian prediction intervals covered **73.1%–89.6%** of observations. Cross-fitted normalized conformal intervals reached approximately **93.8%–95.2%** empirical coverage, but were wider; an absolute-residual conformal baseline gave similar coverage with narrower intervals. These diagnostics use **original-view MIL OOF predictions**, not the final heterogeneous ensemble or its flip-TTA uncertainty. Because base-model training folds overlap, the reported cross-fitted calibration is **not a formal finite-sample conformal coverage guarantee**.

### Competition result

- **Public leaderboard:** global weighted R² **0.777**, **11th place**.
- **Private leaderboard:** **76th place** (the private numerical score is not reported in the companion manuscript).

## 📁 Repository files

```text
.
├── notebooks/
│   ├── 3x6-mil.ipynb
│   ├── csiro-emb-s5-wdwn-mil-msc-sum.ipynb
│   ├── fork-of-deep-ensembles-updated.ipynb
│   ├── notebook-deep-ensembles-updated-multilayer.ipynb
│   ├── CSIRO_Experiments_1_2_Kaggle_v3.ipynb
│   └── CSIRO_MIL_Calibration_Kaggle.ipynb
├── scripts/
│   ├── CSIRO_Kaggle_Ridge_Baselines.py
│   ├── CSIRO_Kaggle_Ridge_Baselines_Notebook_Fixed.py
│   ├── csiro_oof_crossfit_uncertainty.py
│   ├── csiro_mil_crossfit_calibration.py
│   └── CSIRO_quick_diagnostics.py
├── results/
│   ├── crossfit_predictions.csv
│   ├── crossfit_scores.csv
│   ├── mil_uncertainty_oof.csv
│   ├── uncertainty_error_correlations.csv
│   ├── selective_risk_curve.csv
│   ├── calibration_comparison.csv
│   ├── ridge_baseline_oof.csv
│   ├── ridge_baseline_scores.csv
│   ├── target_MAE_RMSE.csv
│   └── ... additional calibration and meta-fold results
├── docs/
│   └── CSIRO_Experiments_1_2_README.md
└── README_UPLOAD_GUIDE.md
```

**Provenance of the notebooks:**

- [`3x6-mil.ipynb`](notebooks/3x6-mil.ipynb) is the competition **inference/ensemble** notebook integrating the three model branches; it is **not** a standalone end-to-end training reproduction of every backbone and head.
- [`csiro-emb-s5-wdwn-mil-msc-sum.ipynb`](notebooks/csiro-emb-s5-wdwn-mil-msc-sum.ipynb) contains S5-based training code, including an **auxiliary sixth-target variant**. It should not automatically be treated as the exact final five-target training configuration.
- The `fork-of-deep-ensembles-updated.ipynb` and `notebook-deep-ensembles-updated-multilayer.ipynb` files document related MIL/deep-ensemble implementations and experiments.
- `CSIRO_Experiments_1_2_Kaggle_v3.ipynb`, `CSIRO_MIL_Calibration_Kaggle.ipynb` and the scripts in `scripts/` support **post-hoc evaluation and uncertainty analysis** using existing saved predictions.

See [`README_UPLOAD_GUIDE.md`](README_UPLOAD_GUIDE.md) and [`docs/CSIRO_Experiments_1_2_README.md`](docs/CSIRO_Experiments_1_2_README.md) for additional context and dependency requirements.

## 🔁 Reproduce the saved-results diagnostics (CPU only)

The following command re-computes MAE/RMSE summaries, uncertainty–error correlations, selective-prediction statistics and plots from the **already saved results**. It does **not** retrain any model. This command was checked against the packaged result files.

```bash
python -m pip install numpy pandas scipy matplotlib

python scripts/CSIRO_quick_diagnostics.py \
  --predictions results/crossfit_predictions.csv \
  --uncertainty results/mil_uncertainty_oof.csv \
  --calibration results/calibration_comparison.csv \
  --output outputs/quick_diagnostics
```

On **Windows PowerShell**, use the same command on one line (or PowerShell backticks instead of Bash backslashes):

```powershell
python scripts/CSIRO_quick_diagnostics.py --predictions results/crossfit_predictions.csv --uncertainty results/mil_uncertainty_oof.csv --calibration results/calibration_comparison.csv --output outputs/quick_diagnostics
```

Reproducing **model inference or training** requires access to the original competition data, pretrained backbone/checkpoint files, cached features, and GPU-compatible dependencies not bundled with this small research-support package.

## 📂 Data access

The original RGB imagery and labels can be obtained from the [official Kaggle data page](https://www.kaggle.com/competitions/csiro-biomass/data), subject to Kaggle's access and licence conditions. The modelling analyses use **357 competition training images**, each with five biomass targets. The downloaded competition imagery is **not redistributed in this repository**.

The `results/` directory contains saved predictions, fitted weights, error summaries and uncertainty/calibration diagnostics. They provide an audit trail for reported results but are not a substitute for every original training checkpoint or feature cache.

## ⚠️ Interpretation and limitations

- OOF predictions were aligned by image path and target label; base models used different validation splits.
- Ensemble weights chosen on the same aligned OOF predictions used for reporting the original OOF scores may lead to optimistic fitting estimates.
- Validation folds separate images, not necessarily field sites, acquisition dates or regions.
- Ridge baseline comparisons use pooled/precomputed features and different cross-validation designs; they do **not** isolate the causal contribution of S5 layers.
- Uncertainty validation was performed for the MIL branch independently of the final three-model blend.
- The code here is a collection of competition and analysis artifacts. Some notebooks are experimental variants, and the exact final model weights and backbone feature caches are external.

## 📖 Research context

- **Competition and source data:** [CSIRO – Image2Biomass Prediction](https://www.kaggle.com/competitions/csiro-biomass).
- **Dataset description:** [*Estimating Pasture Biomass from Top-View Images: A Dataset for Precision Agriculture*](https://arxiv.org/abs/2510.22916).
- **Associated manuscript (in preparation):** *Uncertainty-Aware Multi-Target Pasture Biomass Estimation Using Heterogeneous Vision Foundation Models*.

Please cite the Kaggle dataset and the corresponding original model/method papers when reusing the relevant data or implementations. A stable software release and formal article citation can be added when available.
