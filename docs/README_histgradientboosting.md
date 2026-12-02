# HistGradientBoosting Regressor

Merge `src/` into the repository root. Keep your existing `src/models/model_evaluation.py` unchanged. The new package follows `src/models/dummy/` organization. Run from the repository root using the same Python environment as the other regressors (scikit-learn, pandas, numpy, scipy, joblib, threadpoolctl). The supplied ML archive recorded scikit-learn 1.6.1; this implementation was actually tested with scikit-learn 1.8.0, Python 3.13.5, pandas 2.2.3 and numpy 2.3.5. Use the same versions for all final reported models; saved joblib artifacts should be used only in a compatible environment.

## Inputs

Defaults are extracted `data/processed/ml_dataset/` and `data/processed/features/`. The same two original ZIPs can also be passed directly. `load_dataset` validates the files' SHA-256 provenance and preserves the provided training and test groups and four training CV folds. The predictor allowlist, fold-local median imputation and one-hot encoding, and all metrics are from the unchanged shared evaluator. The final target is `accessibility_loss`. No clipping or target transformation is applied. HistGradientBoosting can produce negative predictions; these are counted explicitly, not silently altered.

## Run

From repository root, tune only:

```bash
python -m src.models.histgradientboosting.histgradientboosting_regressor --stage tune
```

Or use the original archives, with paths adjusted to their actual location:

```bash
python -m src.models.histgradientboosting.histgradientboosting_regressor --stage tune --dataset data/processed/ml_dataset_outputs.zip --features data/processed/feature_engineering_outputs.zip
```

Nine predeclared configurations (36 CV fits) compare squared and absolute error, leaf sizes, learning rate, iterations and L2 regularization. Select the lowest unweighted mean fold MAE (RMSE and trial ID break exact ties). Internal early stopping is disabled so the existing grouped folds are the only tuning validation. No test scores are used to choose a trial. Once the configuration is frozen, run:

```bash
python -m src.models.histgradientboosting.histgradientboosting_regressor --stage final
```

Use the same input paths/options for finalization if they were overridden for tuning. Alternatively `--stage all` runs both stages in order. `--threads 2` is the default native thread limit. The output defaults to `outputs/histgradientboosting/`. Use a fresh `--output` directory for a separate experiment; a frozen or finalized run is protected from overwrite. Fingerprints bind the selected parameters to the input data, source code and software versions. If these change, run a new experiment instead of editing the fingerprint. A failed finalization may leave a partial final directory; inspect it before retrying. Keep test results locked after finalization; do not adjust configurations based on them.

## Outputs

- `tuning_results.csv`: nine candidates ranked by CV MAE; fold mean/SD for every metric and trial CV wall time (including fitting, scoring and file writes, not direct simulation comparison).
- `selected_configuration.json`: frozen parameters and reproducibility metadata.
- `tuning/trial_*/`: CV-only metric and prediction files using the shared evaluation module.
- `final/metrics.csv`, `metrics_summary.csv`, `cv_predictions.csv`, `test_predictions.csv`, `model.joblib`: standard evaluation artifacts.
- `final/run_summary.json`: prediction bound diagnostics, dataset counts and expected random top-k recall.

The separate results archive contains the actual completed experiment and a reproduced Dummy baseline comparison (`comparison_metrics_summary.csv`). These are not a replacement for a consistent final run in your own environment. Feature-group ablation and end-to-end computational efficiency evaluation are separate subsequent experiments; timing recorded here is not sufficient for RQ3's computational claim. CV scores for the selected model are tuning scores, not an independent performance estimate; the held-out test is used for the final estimate. Spatial grouping by assigned barangay does not guarantee that every geographically neighboring road segment is separated.

## Commit

```bash
git add src/models/histgradientboosting/ README_histgradientboosting.md
git commit -m "feat: implement histgradientboosting regressor with spatial cross-validation"
git push
```
