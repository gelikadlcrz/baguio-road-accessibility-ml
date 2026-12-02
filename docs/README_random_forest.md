# Random Forest Regressor

Merge the supplied `src/`, `tests/` and `docs/` directories into the repository root. The existing `src/models/model_evaluation.py`, Dummy and HistGradientBoosting packages are unchanged. Run in the same Python environment used for the other final models. The repository pins scikit-learn 1.6.1; the implementation's synthetic integration tests and real-data default-configuration CV smoke test were run with scikit-learn 1.8.0, Python 3.13.5, pandas 2.2.3 and NumPy 2.3.5. Use compatible environments for saved joblib artifacts and keep the environment consistent across tuning and finalization.

## Run

From the repository root:

```bash
python -m pytest tests/test_random_forest_regressor.py -q
python -m src.models.random_forest.random_forest_regressor --stage tune
python -m src.models.random_forest.random_forest_regressor --stage final
```

The default inputs are `data/processed/ml_dataset/` and `data/processed/features/`. Original archives may be passed instead; adjust paths to their actual location, and repeat the same paths and thread count in both stages:

```bash
python -m src.models.random_forest.random_forest_regressor --stage tune --dataset data/processed/ml_dataset_outputs.zip --features data/processed/feature_engineering_outputs.zip
python -m src.models.random_forest.random_forest_regressor --stage final --dataset data/processed/ml_dataset_outputs.zip --features data/processed/feature_engineering_outputs.zip
```

`--stage all` performs both stages sequentially. `--threads 2` is the default for the forest's `n_jobs` and native threadpool limits. Do not alter hyperparameters in response to held-out test results. Use a fresh `--output` directory for a separate experiment; tuning refuses to overwrite an existing trial directory and finalization refuses to overwrite an existing final directory. Interrupted experiments may leave partial directories. Preserve these for investigation and start a fresh output directory if necessary.

## Experimental design

The shared loader verifies dataset/feature hashes and original spatial assignments. Use only the 27 allowlisted predictors and primary `accessibility_loss` target. Four predefined training CV folds are used on 5,365 segments; 1,466 segments from 25 held-out barangays remain outside the tuning experiment. Median imputation and one-hot encoding are fitted separately in each CV fit through the shared pipeline. No scaling, target transformation, sample weighting or prediction clipping is added.

Nine predeclared configurations (36 CV fits) match the number of HistGradientBoosting trials, not necessarily its computational cost. The first is the standard seeded 100-tree forest. All use squared error, bootstrap sampling and seed 42. Select the lowest unweighted mean fold MAE; mean RMSE and trial ID break exact ties. The final stage repeats CV with the frozen configuration and trains on all training rows before scoring the fixed test set. CV performance of the selected configuration is a tuning result, not an independent test estimate.

| Trial | Trees | Maximum depth | Min split | Min leaf | Max features |
|---|---:|---:|---:|---:|---|
| 00 | 100 | None | 2 | 1 | 1.0 |
| 01 | 200 | None | 2 | 1 | 1.0 |
| 02 | 300 | None | 2 | 1 | 0.7 |
| 03 | 200 | None | 5 | 2 | 0.7 |
| 04 | 200 | 15 | 5 | 2 | 1.0 |
| 05 | 200 | 10 | 10 | 4 | 0.7 |
| 06 | 200 | 20 | 2 | 1 | 0.5 |
| 07 | 300 | None | 2 | 1 | sqrt |
| 08 | 300 | 20 | 5 | 2 | 0.5 |

## Outputs

Default output: `outputs/random_forest/`.

- `tuning_results.csv`: nine ranked configurations, CV mean/SD of each metric, and trial CV wall time.
- `selected_configuration.json`: frozen hyperparameters and input/code/software fingerprints.
- `tuning/trial_*/`: CV-only metrics and predictions.
- `final/metrics.csv`, `metrics_summary.csv`, `cv_predictions.csv`, `test_predictions.csv`, `model.joblib`: same format as the other models.
- `final/run_summary.json`: prediction diagnostics, dataset counts, expected random top-k recall and final evaluation wall time (includes CV, fit, scoring and file writes).

The shared evaluator calculates MAE, RMSE, R², Spearman correlation, recall at k and NDCG at k, with k = ceil(0.01 * evaluation-set size). Fractional membership handles cutoff ties. Expected random top-k recall on the 1,466 test segments is 15/1466. The final model artifact contains both preprocessing and the fitted regressor.

Feature-group ablation, a consolidated comparison with the completed models, and a controlled direct-simulation vs ML timing benchmark remain separate experiments. Trial and final evaluation wall times are not isolated model training or inference times and must not be used alone as evidence of a speedup.

## Commit

```bash
git add src/models/random_forest/ tests/test_random_forest_regressor.py docs/README_random_forest.md
git commit -m "feat: implement random forest regressor with spatial cross-validation"
git push
```
