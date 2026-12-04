# CSIRO Image2Biomass: Previously uploaded research files

This bundle is an organised COPY of files uploaded earlier in the conversation and scripts extracted from previously supplied ZIP packages. No experiments were rerun and no numerical results were generated here.

## What to upload to GitHub
- notebooks/3x6-mil.ipynb: competition inference/ensemble notebook with DINOv3 MIL, S5-DINO, S5-SigLIP, target weighting and constraints.
- notebooks/csiro-emb-s5-wdwn-mil-msc-sum.ipynb: S5-based DINO training notebook; this version trains an auxiliary sixth sum target internally. VERIFY this is the exact run reported in your manuscript before describing it as such.
- notebooks/fork-of-deep-ensembles-updated.ipynb and notebooks/notebook-deep-ensembles-updated-multilayer.ipynb: MIL/deep-ensemble inference variants; check which checkpoint/configuration was used in the published result.
- notebooks/CSIRO_Experiments_1_2_Kaggle_v3.ipynb and scripts/csiro_oof_crossfit_uncertainty.py: grouped meta-fold blender validation and MIL uncertainty audit, subject to checkpoint/feature-cache availability.
- notebooks/CSIRO_MIL_Calibration_Kaggle.ipynb and scripts/csiro_mil_crossfit_calibration.py: cross-fitted uncertainty calibration.
- scripts/CSIRO_Kaggle_Ridge_Baselines*.py: original baseline script and notebook-compatible variant. Check which was used to generate results.
- scripts/CSIRO_quick_diagnostics.py: diagnostic plots and error summaries.
- results/: saved numeric outputs from the prior experiment packages, including ensemble OOF, MIL uncertainty, Ridge, calibration and MAE/RMSE.

## Important publication notes
1. The files are not a fully independently runnable pipeline on their own. Some notebooks require pretrained weights, feature caches, or Kaggle input datasets not included here. Check notebook references and document the exact sources/versions.
2. Compare the scripts and output CSVs with Draft 5 before asserting reproducibility. Do not claim S5 attribution or independent site-level validation without evidence.
3. Do not upload copyrighted or licence-restricted CSIRO images, third-party weights, access tokens, or files you cannot redistribute. Link to Kaggle data and original model sources instead.
4. Inspect notebooks for personal paths, credentials, and large retained output cells before publicly uploading.
5. Saved model checkpoints and complete training scripts for all final branches are NOT confirmed present in this bundle.
6. Where several alternative notebook versions exist, document which one produced the reported result and place variants in an `archive/` folder instead of claiming every variant as final.
