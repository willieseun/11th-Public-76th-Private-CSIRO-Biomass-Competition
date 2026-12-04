# CSIRO Image2Biomass: two lightweight post-hoc experiments

Based on the user's `3x6-mil.ipynb` (particularly cells 18, 21, 24, 25 and 27–31). **No pretrained vision backbone is retrained or evaluated here.**

## Dataset attachments (Kaggle)

Attach the **same Kaggle input datasets** used by `3x6-mil.ipynb`:

**1. `final-ensemble-weights`** — needs:
- `oof_preds_multiscale.npy`
- `y_multiscale.npy`
- `df_model_input_multiscale.csv` (including `image_path`, targets and `group_id`)
- `oof_preds_siglip.npy`
- `y_siglip.npy`
- `df_model_input_siglip.csv`

**2. `weights-tiles3x6-off-raw-mil-deep3-hfliptta`** — the nested folder with:
- `model_config.json`
- `oof_predictions.parquet` (the saved **means**, not variances)
- `folds.csv`
- `fold0_ensemble.json` ... `fold4_ensemble.json`, plus member `.pth` weights.

**3. For Experiment 2, original cached TRAIN 18-tile feature arrays** with keys `X` and `image_paths`, where `X` has shape `[N, 18, 4096]` and was extracted with the same DINOv3-7B model/processor as training. Supply an **original-view cache** and, ideally, a **horizontally flipped** cache as well. The notebook can auto-discover candidates or you can enter exact paths. These are distinct from the 13-crop S5 CSV features. If they are absent, Experiment 2 will report a blocker instead of fabricating variance values. Re-extracting them requires the expensive vision backbone, which this lightweight notebook intentionally avoids.

The provided notebooks do **not** contain the actual `.npy`, `.parquet`, training feature `.npz`, or MIL `.pth` weights. They only reference those Kaggle datasets.

## How to run

- Open `CSIRO_Experiments_1_2_Kaggle.ipynb` in Kaggle and attach the above dataset(s). Run all cells. Edit `ORIG_CACHE` and `FLIP_CACHE` if needed.
- Or run the standalone script from a Kaggle notebook / terminal:

```bash
python csiro_oof_crossfit_uncertainty.py --run both --output /kaggle/working/csiro_audit
```

For Experiment 1 only (no feature caches required):

```bash
python csiro_oof_crossfit_uncertainty.py --run ensemble
```

For Experiment 2 with known caches:

```bash
python csiro_oof_crossfit_uncertainty.py --run uncertainty \
 --orig-cache /kaggle/input/your-cache/orig_train.npz \
 --flip-cache /kaggle/input/your-cache/hflip_train.npz
```

## Experiment 1: meta-held-out weight selection

- Align all three architectures' OOF means by image path, targets in a fixed order; assert ground truths agree.
- Use five **GroupKFold meta-folds** based on the existing S5 `group_id`. Log how many groups there are; verify what `group_id` represents in the original training code before calling it geographic/temporal grouping.
- In each meta-fold, optimize the three-model simplex weights on **meta-training** OOF predictions only, with the original notebook's exact 0.01 grid. Test on that fold's meta-held-out OOF predictions.
- Compare uniform averaging, globally tuned weights optimized for the notebook's weighted mean of target-wise R², globally tuned weights optimized for the official global weighted R², and target-specific weights, with/without existing partial agronomic constraints.
- Output `crossfit_scores.csv`, `crossfit_predictions.csv`, `crossfit_fold_weights.json`, and `full_oof_weight_fit_DIAGNOSTIC.json` (the last one is labeled *in-sample*).

**Caveat:** This is **cross-fitting at the ensemble meta-layer**, not fully nested base-model CV. The base learners' training sets can still overlap the meta-fold images; claiming full unbiased generalization requires retraining base models in outer folds. The analysis is nonetheless a strong improvement over evaluating optimized ensemble weights on the same 357 images.

## Experiment 2: MIL uncertainty audit

- Your original `oof_predictions.parquet` has five predictive means and image paths; **it has no variance columns**. Variance must be regenerated using the original five held-out folds' three uncertainty-head checkpoint members, paired with the original training 18-tile **feature caches**. Never use all five folds' heads on all images (that would leak training images into evaluation).
- Compute the held-out mixture mean and variance with the same moment formulas as the original inference notebook, including horizontal-flip view if cache exists.
- Compare mean predictions to the original saved OOF means as a consistency check.
- Report per-target 68.27% and 95% nominal interval coverage, Gaussian NLL, Spearman correlation between sigma and absolute error, MAE, RMSE, and selective prediction (risk vs fraction retained).
- Output `mil_uncertainty_metrics.csv`, `mil_uncertainty_oof.csv`, `uncertainty_provenance.json`, and per-target PNG plots for uncertainty-error, coverage and risk-coverage.

**Caveats:** These are diagnostic scores for **uncalibrated** predicted Gaussian variance. Coverage close to nominal would be evidence of calibration; the program does **not** recalibrate parameters, improve the model, or establish that the heterogeneous ensemble (which does not use variance) has calibrated uncertainty.

## Interpretation

- Local `mean_targetwise_r2` is the 0.1/0.1/0.1/0.5/0.2 weighted arithmetic mean of five separately calculated R² values (your notebook's metric).
- `official_global_r2` uses one globally weighted mean over all `N × 5` target observations, consistent with the Kaggle competition's evaluation definition.
- Only compare results calculated using the **same metric** and same image set.

## Validation performed when preparing these files

The Python implementation passed isolated synthetic tests of exact-grid ensemble fitting, meta GroupKFold predictions, uncertainty metrics, Gaussian coverage plotting, cached MIL feature alignment, fold-specific head weight loading, and held-out moment aggregation. **Synthetic test scores are not real CSIRO results and are not included in the deliverables.**

## Fix for object-array `image_paths` cache (v2)

The original feature extractor can save `image_paths` with dtype=object.
The patched cache loader uses `np.load(p, allow_pickle=True)` to read those paths.
**Only use this with NPZ archives you created or otherwise trust**; object-array
unpickling is unsafe for untrusted files. The numeric `X` embeddings and the fold
alignment checks are unchanged. Restart/re-execute the function definition cell
before re-running Experiment 2.


## Version 3 cache-format fix

The source training tile archive may store X as a flattened array
`[N, 73728]` instead of `[N, 18, 4096]`. Version 3 restores the
18-tile axis before feeding X into the MIL uncertainty head. Both formats
are supported; the conversion preserves feature order and does not change
model weights. The object-array image path fix from version 2 is retained.

If your `image_paths` were saved as NumPy object arrays, only use trusted
feature cache files (`allow_pickle=True` is required for their loading).
