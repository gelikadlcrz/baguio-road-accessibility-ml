"""Fixed-configuration leave-one-feature-group-out experiments.

Run from the repository root. Reuses the original shared evaluator and
full-feature prediction artifacts; never retunes or changes the partitions.
"""
import argparse
import copy
import hashlib
import json
import platform
import warnings

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from src.models import model_evaluation as ev

ESTIMATORS = {"randomforest": RandomForestRegressor,
              "histgradientboosting": HistGradientBoostingRegressor}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def configurations(schema):
    groups, subgroups = schema["groups"], schema["subgroups"]
    road, network, hazard = [set(groups[k]) for k in ("road", "network", "hazard")]
    structural, hospital = [set(subgroups[k]) for k in ("network_structural", "network_hospital")]
    require(len(road | network | hazard) == len(road)+len(network)+len(hazard)
            and road | network | hazard == set(schema["predictors"]), "Primary feature groups do not partition predictors.")
    require(not structural & hospital and structural | hospital == network,
            "Network subgroups do not partition network features.")
    return {"without_road": road, "without_network": network,
            "without_hazard": hazard, "without_network_structural": structural,
            "without_network_hospital": hospital}


def reduced_dataset(data, removed):
    """Filter the raw allowlist AND all preprocessing selectors; keep partitions intact."""
    schema = copy.deepcopy(data.schema)
    keep = [c for c in schema["predictors"] if c not in removed]
    require(len(keep) > 0 and set(keep) | removed == set(data.predictors), "Invalid ablation set.")
    dropped_categories = set(schema["categorical"]) & removed
    for name in ("predictors", "categorical", "numeric"):
        schema[name] = [c for c in schema[name] if c in keep]
    schema["encoded_predictors"] = [c for c in schema["encoded_predictors"]
                                    if c not in removed and not any(c.startswith(k + "_") for k in dropped_categories)]
    for name in ("groups", "subgroups"):
        schema[name] = {k: [c for c in v if c in keep] for k, v in schema[name].items()}
    schema["imputation"]["values"] = {k: v for k,v in schema["imputation"]["values"].items() if k in keep}
    schema["imputation"]["indicators"] = {k: v for k,v in schema["imputation"]["indicators"].items() if k in keep and v in keep}
    require(set(schema["categorical"]) | set(schema["numeric"]) == set(keep), "Preprocessing selectors mismatch.")
    return ev.Dataset(data.frame, schema, data.summary)


def score_predictions(path, expected, data, fold):
    """Check each saved prediction against original identifiers, target and split."""
    ident, group = data.identifier, data.schema["group_column"]
    p = pd.read_csv(path, dtype={ident: str, group: str}, float_precision="round_trip")
    if fold is not None:
        p = p.loc[p.cv_fold.eq(fold)]
    else:
        require(p.cv_fold.isna().all(), f"Test file contains CV fold labels: {path}")
    require(p[ident].is_unique and set(p[ident]) == set(expected[ident]), f"Segment IDs mismatch: {path}, fold={fold}")
    actual = expected.set_index(ident).loc[p[ident]]
    require(np.array_equal(p[group].to_numpy(), actual[group].to_numpy()), f"Barangay mismatch: {path}")
    np.testing.assert_allclose(p.actual_accessibility_loss, actual[data.target], atol=1e-14, rtol=1e-10)
    return ev.regression_metrics(p.actual_accessibility_loss, p.predicted_accessibility_loss, top_share=0.01)


def verified_scores(final, data):
    """Recompute the saved full/reduced scores without fitting anything."""
    final = Path(final)
    cv_file, test_file = final / "cv_predictions.csv", final / "test_predictions.csv"
    cv = pd.read_csv(cv_file, dtype={data.identifier: str})
    require(cv[data.identifier].is_unique and set(cv[data.identifier]) == set(data.train[data.identifier])
            and set(cv.cv_fold) == {0,1,2,3}, f"Incomplete CV predictions: {cv_file}")
    stored = pd.read_csv(final / "metrics.csv")
    require(len(stored) == 5 and set(stored.split) == {"cv", "test"}, f"Invalid metrics inventory: {final}")
    rows = []
    for fold in [0,1,2,3,None]:
        split = "test" if fold is None else "cv"
        expected = data.test if fold is None else data.train.loc[data.train.cv_fold.eq(fold)]
        n_fit = len(data.train) if fold is None else len(data.train)-len(expected)
        scores = score_predictions(test_file if fold is None else cv_file, expected, data, fold)
        mask = stored.split.eq(split) & (stored.cv_fold.isna() if fold is None else stored.cv_fold.eq(fold))
        require(mask.sum() == 1, f"Missing/duplicate metrics row: {final}, {fold}")
        row = stored.loc[mask].iloc[0]
        require(row.n_fit == n_fit and row.top_share == .01, f"Evaluation settings mismatch: {final}")
        for k,v in scores.items():
            np.testing.assert_allclose(float(row[k]), v, rtol=1e-8, atol=1e-12, equal_nan=True, err_msg=f"{final}: {split} {fold} {k}")
        rows.append({"split":split, "cv_fold":fold, "n_fit":n_fit, **scores})
    scores = pd.DataFrame(rows)
    summary = pd.read_csv(final / "metrics_summary.csv").set_index("metric")
    require(summary.index.is_unique and set(summary.index) == set(ev.METRIC_COLUMNS), f"Invalid metrics summary: {final}")
    for m in ev.METRIC_COLUMNS:
        vals = scores.loc[scores.split.eq("cv"), m]
        for col, val in [("cv_mean", vals.mean()), ("cv_std", vals.std(ddof=1)), ("valid_folds", vals.count()), ("test", scores.loc[scores.split.eq("test"), m].iloc[0])]:
            np.testing.assert_allclose(summary.loc[m,col], val, atol=1e-12, rtol=1e-8, equal_nan=True)
    return scores


def baseline(model, directory, data):
    directory = Path(directory)
    config_path = directory / "selected_configuration.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    require(isinstance(config.get("parameters"), dict), f"Expected a 'parameters' object in {config_path}. Use the original frozen configuration, not a new search.")
    params = config["parameters"]
    estimator = ESTIMATORS[model](**params)
    fp = config.get("fingerprint", {})
    require(fp.get("dataset_output_sha256") == data.summary["output_sha256"] or (
        isinstance(fp.get("dataset_output_sha256"),dict) and all(data.summary["output_sha256"].get(k)==v for k,v in fp["dataset_output_sha256"].items()) and {"ml_dataset.csv","partitions.csv","ml_feature_schema.json"} <= set(fp["dataset_output_sha256"])),
        f"Missing or different dataset fingerprints in {config_path}.")
    require(fp.get("evaluation_sha256") == sha(ev.__file__), f"Shared evaluator fingerprint mismatch in {config_path}.")
    require(fp.get("sklearn") == sklearn.__version__, f"scikit-learn mismatch in {config_path}: expected {fp.get('sklearn')}, current {sklearn.__version__}.")
    for k, current in [("python",platform.python_version()), ("numpy",np.__version__), ("pandas",pd.__version__)]:
        if fp.get(k) is not None and fp[k] != current:
            raise ValueError(f"{k} mismatch in {config_path}: expected {fp[k]}, current {current}. Use the original training environment.")
    require(fp.get("top_share", .01) == .01, "Ranking threshold mismatch.")
    final = directory / "final"
    run_path = final / "run_summary.json"
    if run_path.exists():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if "selection" in run:
            require(run["selection"] == config, f"Final run selection mismatch: {run_path}")
    scores = verified_scores(final,data)
    if "cv_mae_mean" in config:
        np.testing.assert_allclose(config["cv_mae_mean"], scores.loc[scores.split.eq("cv"),"mae"].mean(), rtol=1e-8, atol=1e-12)
    files = [config_path, *(final / name for name in ("metrics.csv","metrics_summary.csv","cv_predictions.csv","test_predictions.csv"))]
    if run_path.exists(): files.append(run_path)
    return estimator, scores, {"parameters": params, "trial": config.get("trial"), "files_sha256": {str(p):sha(p) for p in files}, "directory":str(directory)}


def baseline_saved_rf(directory, data):
    """Explicit legacy-layout option: recover parameters from trusted saved RF.

    Verify original predictions/metrics and reproduce saved test predictions
    without refitting. Missing historical fingerprints are not fabricated.
    """
    directory = Path(directory)
    final = directory / "final" if (directory / "final" / "model.joblib").is_file() else directory
    model_path = final / "model.joblib"
    scores = verified_scores(final, data)
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        pipeline = joblib.load(model_path)
    require(isinstance(pipeline, Pipeline) and list(pipeline.named_steps) == ["preprocessor", "regressor"],
            "Saved RF must be the original shared-evaluator pipeline.")
    regressor = pipeline.named_steps["regressor"]
    require(type(regressor) is RandomForestRegressor, "Saved pipeline is not a Random Forest Regressor.")
    require(list(pipeline.feature_names_in_) == list(data.predictors), "Saved RF predictor schema differs from the current dataset.")
    params = regressor.get_params(deep=False)
    require(isinstance(params.get("random_state"), int), "Expected a fixed integer RF random seed.")
    expected = ev.make_pipeline(clone(regressor), data.schema)
    require(repr(clone(pipeline.named_steps["preprocessor"])) == repr(expected.named_steps["preprocessor"]),
            "Saved RF preprocessing differs from the shared evaluator.")
    pred = pd.read_csv(final / "test_predictions.csv", dtype={data.identifier: str}, float_precision="round_trip")
    rows = data.test.set_index(data.identifier).loc[pred[data.identifier], data.predictors]
    np.testing.assert_allclose(pipeline.predict(rows), pred.predicted_accessibility_loss.to_numpy(),
                               rtol=1e-9, atol=1e-12, err_msg="Saved RF pipeline does not reproduce original test predictions.")
    files = [model_path, *(final / name for name in ("metrics.csv", "metrics_summary.csv", "cv_predictions.csv", "test_predictions.csv"))]
    for extra in (final / "run_summary.json", directory / "selected_configuration.json"):
        if extra.is_file() and extra not in files:
            files.append(extra)
    return clone(regressor), scores, {"parameters": params, "trial": None, "directory": str(directory),
        "files_sha256": {str(p): sha(p) for p in files},
        "verification_mode": "saved_rf_pipeline_and_prediction_reproduction",
        "provenance_limit": "Historical configuration/data/evaluator fingerprints and original environment beyond sklearn are not independently authenticated by this mode."}


def summary_row(model, variant, removed, scores, full, data):
    row = {"model":model, "configuration":variant, "predictors_removed":len(removed), "predictors_retained":len(data.predictors)-len(removed)}
    for m in ev.METRIC_COLUMNS:
        vals = scores.loc[scores.split.eq("cv"),m]
        ref = full.loc[full.split.eq("cv"),m]
        test = scores.loc[scores.split.eq("test"),m].iloc[0]
        full_test = full.loc[full.split.eq("test"),m].iloc[0]
        row.update({f"cv_{m}_mean":vals.mean(), f"cv_{m}_sd":vals.std(ddof=1), f"test_{m}":test,
                    f"delta_cv_{m}":vals.mean()-ref.mean(), f"delta_test_{m}":test-full_test})
    for subset, base_mae in [("cv", full.loc[full.split.eq("cv"),"mae"].mean()), ("test", full.loc[full.split.eq("test"),"mae"].iloc[0])]:
        row[f"pct_delta_{subset}_mae"] = 100*row[f"delta_{subset}_mae"]/base_mae if base_mae else np.nan
    return row


def find_rf():
    candidates = [Path("outputs") / n for n in ("randomforest","random_forest","random_forest_regressor")]
    matches = [p for p in candidates if (p/"selected_configuration.json").is_file()]
    if len(matches)==1: return matches[0]
    return candidates[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("data/processed/ml_dataset"))
    p.add_argument("--features", type=Path, default=Path("data/processed/features"))
    p.add_argument("--rf-dir", type=Path, default=find_rf())
    p.add_argument("--rf-from-saved-model", action="store_true", help="Use trusted saved RF pipeline and flat or final/ evaluation files when original frozen selection JSON is absent.")
    p.add_argument("--hgb-dir", type=Path, default=Path("outputs/histgradientboosting"))
    p.add_argument("--output", type=Path, default=Path("outputs/feature_group_ablation"))
    p.add_argument("--model", choices=["all",*ESTIMATORS], default="all")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    require(args.threads > 0, "Threads must be positive.")
    require(not args.output.exists() or (args.output.is_dir() and not any(args.output.iterdir())), "Output directory already contains files. Choose a new --output directory.")
    data = ev.load_dataset(args.dataset,args.features)
    variants = configurations(data.schema)
    models = list(ESTIMATORS) if args.model=="all" else [args.model]
    dirs = {"randomforest":args.rf_dir,"histgradientboosting":args.hgb_dir}
    # Complete preflight for all models before training any variant.
    baselines = {m: (baseline_saved_rf(dirs[m], data) if m == "randomforest" and args.rf_from_saved_model
                     else baseline(m, dirs[m], data)) for m in models}
    print(f"Verified full-feature artifacts; {len(models)*len(variants)*5} new training fits.",flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    summary, folds = [], []
    for model,(estimator,full,provenance) in baselines.items():
        summary.append(summary_row(model,"full",set(),full,full,data))
        for variant, removed in variants.items():
            print(f"{model}: {variant} ({len(data.predictors)-len(removed)} predictors)",flush=True)
            reduced = reduced_dataset(data,removed)
            out = args.output/model/variant
            with threadpool_limits(limits=args.threads):
                ev.evaluate_model(estimator,reduced,f"{model}_{variant}",out,evaluate_test=True,top_share=.01)
            scores = verified_scores(out,data)
            summary.append(summary_row(model,variant,removed,scores,full,data))
            for i,row in scores.iterrows():
                ref = full.iloc[i]
                folds.append({"model":model,"configuration":variant,"split":row.split,"cv_fold":row.cv_fold,
                              **{f"{m}":row[m] for m in ev.METRIC_COLUMNS},
                              **{f"full_{m}":ref[m] for m in ev.METRIC_COLUMNS},
                              **{f"delta_{m}":row[m]-ref[m] for m in ev.METRIC_COLUMNS}})
            (out/"feature_subset.json").write_text(json.dumps({"removed":sorted(removed),"retained":reduced.predictors,"parameters":provenance["parameters"]},indent=2),encoding="utf-8")
    s = pd.DataFrame(summary)
    s.to_csv(args.output/"ablation_summary.csv",index=False)
    pd.DataFrame(folds).to_csv(args.output/"ablation_fold_comparison.csv",index=False)
    compare = []
    for model in models:
        rows = s.loc[s.model.eq(model)].set_index("configuration")
        for split in ("cv","test"):
            col = f"delta_{split}_mae"
            a,b = rows.loc["without_network_structural",col], rows.loc["without_hazard",col]
            compare.append({"model":model,"evaluation":split,"delta_mae_without_network_structural":a,"delta_mae_without_hazard":b,
                            "structural_minus_hazard_delta_mae":a-b,"h2_expected_order_observed":bool(a>b)})
    pd.DataFrame(compare).to_csv(args.output/"h2_comparison.csv",index=False)
    manifest = {"status":"complete","design":"leave-one-group-out, fixed full-feature hyperparameters; no model selection on test", "fit_count":len(models)*len(variants)*5,
                "baseline_provenance":{m:b[2] for m,b in baselines.items()}, "dataset_sha256":data.summary["output_sha256"],
                "removed_features":{k:sorted(v) for k,v in variants.items()},"evaluator_sha256":sha(ev.__file__),"script_sha256":sha(__file__),
                "versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__},"top_share":.01,"threads":args.threads}
    (args.output/"ablation_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(s[["model","configuration","predictors_retained","cv_mae_mean","test_mae","delta_cv_mae","delta_test_mae"]].to_string(index=False),flush=True)
    print(f"Complete: {args.output}",flush=True)


if __name__ == "__main__":
    main()
