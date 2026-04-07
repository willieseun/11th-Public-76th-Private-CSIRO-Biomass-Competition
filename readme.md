# 🥈 76th Place Solution: CSIRO - Image2Biomass Prediction

[![Kaggle](https://img.shields.io/badge/Kaggle-Silver_Medal_%7C_Top_2%25-blue?style=flat-square&logo=kaggle)](#)
[![Tech Stack](https://img.shields.io/badge/Tech-PyTorch_%7C_DINOv3_%7C_SigLIP-orange?style=flat-square)](#)

> **Achieved 0.790 weighted R² by ensembling complementary deep learning models with optimized per-target weights and physical constraints.**

This repository contains the code and methodology for our 76th Place Private / 11th Place Public solution (out of 3,803 teams) in the [CSIRO - Image2Biomass Prediction](https://www.kaggle.com/competitions/csiro-image2biomass-prediction) Kaggle competition. 

## 👥 Team
* **William Alabi** ([@williamalabi](https://www.kaggle.com/williamalabi))
* **Stefano** ([@stefanoclss](https://www.kaggle.com/stefanoclss))
* **Evan** ([@evnsnclr](https://www.kaggle.com/evnsnclr))

## 🧠 Architecture Overview
Our pipeline consists of three diverse models combined through an optimized ensemble:

### Model 1: S5-DINO (ContextAwareMIL)
* **Backbone:** DINOv3 ViT-Huge (1,280-dim embeddings)
* **Multi-Scale Crops:** 3×3 grid (9 crops) + 2×2 grid (4 crops) = 13 crops total
* **Physics Features:** Green Fraction (HSV-based) + Excess Green Index (ExG)
* **Sequence Model:** 4-layer S5 (State Space) blocks with residual connections
* **Context Aggregation:** Mean + Std pooling across crops
* **Output:** Softplus activation → Sum across crops (MIL aggregation)
* **Feature dimensions:** 13 crops × (1,280 DINO + 2 physics) = 16,666 features

### Model 2: S5-SigLIP (ContextAwareMIL + Semantic)
* **Backbone:** DINOv3 ViT-Huge + SigLIP SO400M
* **Multi-Scale Crops:** Same 13-crop strategy
* **Semantic Features:** 8 concept groups via CLIP-style similarity:
  * Coverage: *bare, sparse, medium, dense*
  * Vitality: *green, dead*
  * Species: *clover, grass*
* **Derived Ratios:** greenness, clover fraction, cover ratio
* **Feature dimensions:** 13 crops × (1,280 DINO + 11 SigLIP + 2 physics) = 16,809 features

### Model 3: MIL Uncertainty (DINOv3 7B)
*(Implementation available in `3x6-mil.ipynb`)*
* **Backbone:** DINOv3 ViT-7B (4,096-dim embeddings)
* **Tile Strategy:** 3×6 patch-aligned grid = 18 tiles
* **Head:** `MILUncertaintyHead` with attention-based aggregation
* **Uncertainty:** Predicts both μ (mean) and σ² (variance) per target
* **Ensemble:** 5-fold × 3 members × 2 TTA (orig + hflip) = 30 components

## ⚙️ Training Strategy
* **Cross-Validation:** * S5 Models: 3-fold GroupKFold (grouped by image ID)
  * MIL Model: 5-fold GroupKFold with 3 ensemble members per fold
* **Data Augmentation:** * S5 Models: Crop shuffle TTA (seeds: None, 42, 123)
  * MIL Model: Horizontal flip TTA
* **Normalization:** * Features: `MinMaxScaler(0, 1)` fitted per fold
  * Targets: `MinMaxScaler(1e-5, 1)` for stable gradients

## ⚖️ Ensemble Optimization & Post-Processing
We used a brute-force grid search (`step=0.01`) to find the optimal blending weights for each specific target metric. 

### Optimal Weight Distribution
| Target | Weight: MIL | Weight: S5 | Weight: SigLIP | R² |
| :--- | :--- | :--- | :--- | :--- |
| **Dry_Clover_g** | 0.33 | 0.31 | 0.36 | 0.832 |
| **Dry_Dead_g** | 0.37 | 0.38 | 0.25 | 0.601 |
| **Dry_Green_g** | 0.31 | 0.62 | 0.07 | 0.850 |
| **Dry_Total_g** | 0.56 | 0.36 | 0.08 | 0.792 |
| **GDM_g** | 0.25 | 0.69 | 0.06 | 0.828 |

### Physical Constraints
To ensure biologically valid predictions, we applied the following post-processing rules to the final ensemble outputs:
1. Clip all values to `[0, 200]`
2. Enforce: `Dry_Total_g >= Dry_Green_g + Dry_Dead_g`
3. Enforce: `GDM_g <= Dry_Total_g`

## 📊 Results Summary

| Method | Weighted R² |
| :--- | :--- |
| MIL Uncertainty (single) | 0.7496 |
| S5-SigLIP (single) | 0.7556 |
| S5-DINO (single) | 0.7631 |
| Simple Average (3-model) | 0.7865 |
| Global Optimal (3-model) | 0.7880 |
| **Per-Target + Constraints (Final)** | **0.7901** 🏆 |

## 📁 Repository Structure
* `3x6-mil.ipynb`: Training and inference code for the Model 3 (MIL Uncertainty DINOv3 7B) architecture.
* *(Add other scripts/folders here as you upload them)*
