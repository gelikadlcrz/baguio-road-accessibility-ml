"""Check Random Forest tuning/finalization without touching real test results."""
import json

import numpy as np
import pandas as pd
import pytest

from src.models.model_evaluation import Dataset
from src.models.random_forest import random_forest_regressor as rf


def example_data():
    rows = []
    for fold in range(5):
        for i in range(6):
            rows.append({
                'physical_segment_id': f's{fold}_{i}',
                'barangay_id': f'b{fold}',
                'partition': 'test' if fold == 4 else 'train',
                'cv_fold': np.nan if fold == 4 else fold,
                'length': float(i + fold),
                'distance': np.nan if i == 0 else float(i + fold),
                'highway': 'local' if i % 2 == 0 else 'main',
                'accessibility_loss': (i + fold) / 100,
            })
    schema = {'identifier': 'physical_segment_id', 'group_column': 'barangay_id',
              'primary_target': 'accessibility_loss',
              'predictors': ['length', 'distance', 'highway'],
              'numeric': ['length', 'distance'], 'categorical': ['highway'],
              'encoded_predictors': ['distance', 'highway_local', 'highway_main', 'length'],
              'imputation': {'values': {'distance': 4.0}}}
    summary = {'output_sha256': dict.fromkeys(('ml_dataset.csv', 'partitions.csv',
                'ml_feature_schema.json'), 'synthetic'), 'input_sha256': {}}
    return Dataset(pd.DataFrame(rows), schema, summary)


def test_declared_configurations():
    configs = rf.configurations()
    assert len(configs) == 9
    assert len({json.dumps(p, sort_keys=True) for p in configs}) == 9
    assert configs[0]['n_estimators'] == 100
    assert all(p['random_state'] == 42 and p['bootstrap'] for p in configs)


def test_tune_then_finalize(tmp_path, monkeypatch):
    data = example_data()
    configs = rf.configurations()[:2]
    # Small forests for a fast end-to-end synthetic integration test.
    configs = [dict(p, n_estimators=n) for p, n in zip(configs, (3, 5))]
    monkeypatch.setattr(rf, 'configurations', lambda: configs)
    rf.tune(data, tmp_path, threads=1)
    assert not (tmp_path / 'final').exists()
    assert not list(tmp_path.rglob('test_predictions.csv'))
    ranked = pd.read_csv(tmp_path / 'tuning_results.csv')
    selected = json.loads((tmp_path / 'selected_configuration.json').read_text())
    assert selected['trial'] == ranked.iloc[0]['trial']
    assert ranked.cv_valid_mae_folds.eq(4).all()
    assert ranked.cv_mae_mean.is_monotonic_increasing
    with pytest.raises(FileExistsError):
        rf.tune(data, tmp_path, threads=1)
    with pytest.raises(ValueError, match='Frozen selection'):
        rf.finalize(data, tmp_path, threads=2)
    rf.finalize(data, tmp_path, threads=1)
    final = tmp_path / 'final'
    pred = pd.read_csv(final / 'test_predictions.csv')
    cv = pd.read_csv(final / 'cv_predictions.csv')
    assert set(pred.physical_segment_id) == set(data.test.physical_segment_id)
    assert set(cv.physical_segment_id) == set(data.train.physical_segment_id)
    assert len(pred) == len(data.test) and len(cv) == len(data.train)
    assert pred.predicted_accessibility_loss.between(0, 1).all()
    assert (final / 'model.joblib').exists()
    with pytest.raises(FileExistsError):
        rf.finalize(data, tmp_path, threads=1)
