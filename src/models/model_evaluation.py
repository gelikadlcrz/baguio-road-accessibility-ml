"""Shared regression evaluation for the road-segment accessibility project.

Use the provided spatial partitions. Fit preprocessing inside each CV fold.
No target, identifier, partition, or post-closure field is used as a predictor.
"""
from pathlib import Path
from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import json
import zipfile

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, ndcg_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@contextmanager
def archive_reader(source, folder):
    """Read from an original ZIP or its extracted folder (or parent folder)."""
    source = Path(source)
    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            yield lambda name: archive.read(f"{folder}/{name}")
    elif source.is_dir():
        root = source / folder if (source / folder).is_dir() else source
        yield lambda name: (root / name).read_bytes()
    else:
        raise FileNotFoundError(f"Dataset ZIP or directory not found: {source}")


@dataclass
class Dataset:
    frame: pd.DataFrame
    schema: dict
    summary: dict

    @property
    def target(self):
        return self.schema["primary_target"]

    @property
    def identifier(self):
        return self.schema["identifier"]

    @property
    def predictors(self):
        return self.schema["predictors"]

    @property
    def train(self):
        return self.frame.loc[self.frame["partition"].eq("train")]

    @property
    def test(self):
        return self.frame.loc[self.frame["partition"].eq("test")]


def load_dataset(source, feature_source=None):
    """Load the original raw ML table and verify partition and archive integrity."""
    from io import BytesIO

    with archive_reader(source, "ml_dataset") as read:
        summary = json.loads(read("ml_dataset_summary.json"))
        # Validate original dataset files against the recorded output hashes.
        for name in ("ml_dataset.csv", "partitions.csv", "ml_feature_schema.json"):
            if hashlib.sha256(read(name)).hexdigest() != summary["output_sha256"][name]:
                raise ValueError(f"Dataset hash mismatch: {name}")
        schema = json.loads(read("ml_feature_schema.json"))
        identifier, group = schema["identifier"], schema["group_column"]
        dtype = {identifier: str, group: str}
        frame = pd.read_csv(BytesIO(read("ml_dataset.csv")), dtype=dtype)
        partitions = pd.read_csv(BytesIO(read("partitions.csv")), dtype=dtype)

    if feature_source is not None:
        files = {"features": "engineered_features.csv", "metadata": "segment_metadata.csv",
                 "groups": "feature_groups.json", "dictionary": "feature_dictionary.csv",
                 "fe_summary": "feature_engineering_summary.json"}
        with archive_reader(feature_source, "features") as read:
            for key, name in files.items():
                if hashlib.sha256(read(name)).hexdigest() != summary["input_sha256"][key]:
                    raise ValueError(f"Feature provenance mismatch: {name}")

    if frame[identifier].isna().any() or not frame[identifier].is_unique:
        raise ValueError("Road segment IDs must be nonmissing and unique.")
    if frame[group].isna().any():
        raise ValueError("Missing barangay IDs.")
    cols = ["partition", "cv_fold", group]
    left = frame.set_index(identifier)[cols].sort_index()
    right = partitions.set_index(identifier)[cols].sort_index()
    pd.testing.assert_frame_equal(left, right)
    data = Dataset(frame, schema, summary)
    if set(frame["partition"]) != {"train", "test"}:
        raise ValueError("Unexpected partition labels.")
    if set(data.train[group]) & set(data.test[group]):
        raise ValueError("Barangay overlap between train and test.")
    if data.train.cv_fold.isna().any() or data.test.cv_fold.notna().any():
        raise ValueError("Invalid CV fold assignment.")
    if sorted(data.train.cv_fold.unique()) != [0, 1, 2, 3]:
        raise ValueError("Expected four predefined training folds.")
    if data.train.groupby(group).cv_fold.nunique().gt(1).any():
        raise ValueError("A barangay spans multiple CV folds.")
    if (len(data.train), len(data.test)) != (summary["train_rows"], summary["test_rows"]):
        raise ValueError("Partition row counts differ from the manifest.")
    if set(data.predictors) & ({identifier, group, "partition", "cv_fold", data.target}
                               | set(schema["sensitivity_targets"])
                               | set(schema["post_closure_excluded"])):
        raise ValueError("Predictor allowlist contains forbidden columns.")
    y = frame[data.target].to_numpy(dtype=float)
    if not np.isfinite(y).all() or not ((0 <= y) & (y <= 1)).all():
        raise ValueError("Accessibility loss must be finite and in [0, 1].")
    return data


def make_pipeline(estimator, schema):
    """Reproduce schema-based encoding; fit only on the current training rows."""
    impute_cols = list(schema["imputation"]["values"])
    # Preserve the original reference encoder's feature order.
    impute_cols = [c for c in schema["encoded_predictors"] if c in impute_cols]
    remaining = [c for c in schema["numeric"] if c not in impute_cols]
    preprocessing = ColumnTransformer([
        ("imputed", SimpleImputer(strategy="median"), impute_cols),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), schema["categorical"]),
        ("numeric", "passthrough", remaining),
    ], remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("preprocessor", preprocessing), ("regressor", clone(estimator))])


def _top_membership(scores, k):
    """Fractional membership of the top k, treating cutoff ties uniformly."""
    cutoff = np.sort(scores)[-k]
    above = scores > cutoff
    tied = scores == cutoff
    weights = above.astype(float)
    weights[tied] = (k - above.sum()) / tied.sum()
    return weights


def regression_metrics(y_true, y_pred, top_share=0.01):
    """Common metrics; all errors are on the original target scale.

    Top-k recall uses k=ceil(top_share*n) separately for each evaluation set.
    If either actual or predicted scores tie at the cutoff, fractional membership
    represents the expected overlap under independent uniform tie breaking.
    Spearman rho is undefined when either vector is constant (NaN, not zero).
    NDCG uses true loss as relevance and averages tied predicted rankings.
    """
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if actual.ndim != 1 or pred.ndim != 1 or actual.shape != pred.shape or len(actual) < 2:
        raise ValueError("Provide equal-length one-dimensional arrays of at least two observations.")
    if not np.isfinite(actual).all() or not np.isfinite(pred).all():
        raise ValueError("Targets and predictions must be finite.")
    if np.any(actual < 0) or np.any(actual > 1):
        raise ValueError("Actual accessibility loss must be in [0, 1].")
    if not 0 < top_share <= 1:
        raise ValueError("top_share must be in (0, 1].")
    n = len(actual)
    k = max(1, int(np.ceil(n * top_share)))
    actual_constant = np.all(actual == actual[0])
    pred_constant = np.all(pred == pred[0])
    rho = np.nan if actual_constant or pred_constant else float(spearmanr(actual, pred).statistic)
    return {
        "n_segments": n,
        "top_k": k,
        "mae": float(mean_absolute_error(actual, pred)),
        "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
        "r2": np.nan if actual_constant else float(r2_score(actual, pred)),
        "spearman_rho": rho,
        "recall_at_k": float(np.dot(_top_membership(actual, k), _top_membership(pred, k)) / k),
        "ndcg_at_k": float(ndcg_score(actual[None, :], pred[None, :], k=k, ignore_ties=False))
        if np.any(actual > 0) else np.nan,
    }


METRIC_COLUMNS = ["mae", "rmse", "r2", "spearman_rho", "recall_at_k", "ndcg_at_k"]


def evaluate_model(estimator, data, model_name, output_dir, *, evaluate_test=True, top_share=0.01):
    """Evaluate on predefined folds; optionally fit all train and score test once.

    During tuning, use evaluate_test=False and compare CV only. Use True for the
    final fixed configuration. This function saves fold/test scores, prediction
    files, and the final fitted pipeline (when test evaluation is enabled).
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train = data.train
    target, identifier = data.target, data.identifier
    predictors = data.predictors
    metrics_rows, cv_predictions = [], []

    def fit_and_score(fitting, evaluation, split, fold=None):
        pipeline = make_pipeline(estimator, data.schema)
        pipeline.fit(fitting[predictors], fitting[target])
        # No clipping or target transformation: score predictions as produced.
        pred = pipeline.predict(evaluation[predictors])
        values = regression_metrics(evaluation[target].to_numpy(), pred, top_share)
        metrics_rows.append({"model": model_name, "split": split, "cv_fold": fold,
                             "top_share": top_share, "n_fit": len(fitting), **values})
        predictions = evaluation[[identifier, data.schema["group_column"], target]].copy()
        predictions = predictions.rename(columns={target: "actual_accessibility_loss"})
        predictions["predicted_accessibility_loss"] = pred
        predictions["residual"] = predictions["actual_accessibility_loss"] - pred
        predictions["absolute_error"] = predictions["residual"].abs()
        predictions["cv_fold"] = fold
        return pipeline, predictions

    for fold in sorted(train.cv_fold.unique()):
        _, predictions = fit_and_score(train.loc[train.cv_fold.ne(fold)],
                                       train.loc[train.cv_fold.eq(fold)], "cv", int(fold))
        cv_predictions.append(predictions)
    pd.concat(cv_predictions, ignore_index=True).to_csv(output / "cv_predictions.csv", index=False)
    cv = pd.DataFrame(metrics_rows)
    # Fold-level average and sample SD. Undefined values remain blank in CSV.
    summary = pd.DataFrame({"metric": METRIC_COLUMNS,
                            "cv_mean": cv[METRIC_COLUMNS].mean().to_numpy(),
                            "cv_std": cv[METRIC_COLUMNS].std(ddof=1).to_numpy(),
                            "valid_folds": cv[METRIC_COLUMNS].count().to_numpy()})
    summary.insert(0, "model", model_name)
    if evaluate_test:
        pipeline, predictions = fit_and_score(train, data.test, "test")
        predictions.to_csv(output / "test_predictions.csv", index=False)
        joblib.dump(pipeline, output / "model.joblib")
        summary["test"] = [metrics_rows[-1][name] for name in METRIC_COLUMNS]
    scores = pd.DataFrame(metrics_rows)
    scores.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "metrics_summary.csv", index=False)
    return scores, summary
