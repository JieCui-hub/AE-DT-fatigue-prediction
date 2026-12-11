# AE-DT Fatigue-Life Prediction and Condition-Weight Transfer

Datasets and Python source code accompanying the manuscript:

> **Acoustic-emission-informed machine learning with damage-information transfer for fatigue-life prediction in Ni-based single-crystal superalloys**

## Overview

This repository provides processed experimental and literature fatigue datasets (`data/Supplementary_Data.xlsx`) together with self-contained Python implementations (`code/`) for filter-state quality evaluation, damage-trajectory descriptor extraction, source-domain machine-learning evaluation, external validation across a pre-rafting microstructural shift, and AE-informed condition-weight transfer to AE-free literature fatigue datasets.

## Repository Structure

- `data/Supplementary_Data.xlsx` — Processed 12-sheet reproducibility workbook supporting the study, including the 28-specimen AE-instrumented source cohort across four filtering states (`Source_Small_Sample_*`), the 6-specimen pre-rafted external-validation cohort (`Pre_raft`), the 209-record AE-free literature benchmark across 113 condition groups (`Literature_Large_Sample`), a representative 20,000-event AE trajectory across four filtering states (`AE_Raw` and `AE_Filter_*`, used for Fig. 2e–i and Supplementary Fig. 3), and cohort-level filtering summaries/subsamples (`PU_State_Counts`, `PU_Descriptor_Subsamples`). Full-cohort raw AE waveform streams (`2,151,859` raw events) are available from the corresponding author upon reasonable request.
- `code/ae_filtering_damage_descriptors.py` — Filter-state quality assessment, amplitude completeness / *b*-value estimation, and damage-trajectory descriptor extraction (**Fig. 2e–k** and **Supplementary Figs. 3, 5**).
- `code/filter_state_fatigue_models.py` — Source-domain cross-validated fatigue-life estimation across filtering states, feature ablation, and grouped condition validation (**Fig. 4a–i** and **Supplementary Fig. 6**).
- `code/microstructure_shift_validation.py` — Comparison of AE trajectory descriptors with static microstructural metrics, permutation SHAP attribution, and zero-refitting external validation on pre-rafted specimens (**Fig. 5a–f** and **Fig. 6g–j**).
- `code/condition_reweighting_transfer.py` — Source-domain condition-weight learning and weighted RBF-SVR transfer to the 209-record AE-free literature benchmark, including paired bootstrap MAE comparisons, transfer-strength sensitivity, and alternative RBF-SVR source-learner analyses (**Fig. 8a–i** and **Supplementary Figs. 8, 9, 12, 13**).
- `code/supplementary_validation_controls.py` — Nested source-domain LOGO validation, condition-share stability, target-only shared-condition controls, weight-mapping transformations, 23-permutation placebo tests, and source–target condition coverage (**Supplementary Figs. 7, 10, 11**).

## Requirements

- Python 3.11+
- `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `joblib`, `openpyxl`

All scripts automatically read from `data/Supplementary_Data.xlsx` by default (override via `--data <path>`) and export reproducibility tables in `.csv` or `.xlsx` format via `--output <path>`.

## Usage Examples

```bash
python code/ae_filtering_damage_descriptors.py --panel 2k --output results/Fig2k.csv
python code/filter_state_fatigue_models.py --panel 4d --output results/Fig4d.csv
python code/microstructure_shift_validation.py --panel 6j --output results/Fig6j.csv
python code/condition_reweighting_transfer.py --panel 8b --output results/Fig8b.csv
python code/supplementary_validation_controls.py --panel S10a --output results/FigS10a.csv
```

## License

Released under the MIT License (see `LICENSE`).
