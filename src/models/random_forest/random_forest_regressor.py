"""Train RandomForest with the project's fixed spatial partitions."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

from src.models.model_evaluation import load_dataset, evaluate_model
import src.models.model_evaluation as evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_NAME = 'random_forest'
TOP_SHARE = 0.01
SEED = 42


def configurations():
    """Nine predeclared trials, including the standard random forest."""
    grid = [
        (100, None, 2, 1, 1.0),
        (200, None, 2, 1, 1.0),
        (300, None, 2, 1, 0.7),
        (200, None, 5, 2, 0.7),
        (200, 15, 5, 2, 1.0),
        (200, 10, 10, 4, 0.7),
        (200, 20, 2, 1, 0.5),
        (300, None, 2, 1, 'sqrt'),
        (300, 20, 5, 2, 0.5),
    ]
    names = ('n_estimators', 'max_depth', 'min_samples_split',
             'min_samples_leaf', 'max_features')
    return [dict(zip(names, vals), criterion='squared_error',
                 bootstrap=True, random_state=SEED) for vals in grid]


def fingerprint(data, threads):
    return {'dataset_output_sha256': {k: data.summary['output_sha256'][k] for k in
                ('ml_dataset.csv','partitions.csv','ml_feature_schema.json')},
            'feature_input_sha256': data.summary['input_sha256'],
            'evaluation_sha256': hashlib.sha256(Path(evaluation.__file__).read_bytes()).hexdigest(),
            'training_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'python': platform.python_version(), 'sklearn': sklearn.__version__,
            'numpy': np.__version__, 'pandas': pd.__version__, 'top_share': TOP_SHARE, 'threads': threads}


def save_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def tune(data, output, threads=2):
    """Tune only on predefined CV folds. Do not use held-out test scores."""
    output.mkdir(parents=True, exist_ok=True)
    selection = output/'selected_configuration.json'
    if selection.exists() or (output/'final').exists() or (output/'tuning').exists():
        raise FileExistsError('Experiment already started/frozen/finalized. Use a new output directory.')
    records = []
    for i, params in enumerate(configurations()):
        trial = f'trial_{i:02d}'
        start = perf_counter()
        _, summary = evaluate_model(RandomForestRegressor(**params, n_jobs=threads), data,
                    f'{MODEL_NAME}_{trial}', output/'tuning'/trial,
                    evaluate_test=False, top_share=TOP_SHARE)
        metrics = summary.set_index('metric')
        row = {'trial':trial, **params,
               **{f'cv_{m}_mean':float(r.cv_mean) for m,r in metrics.iterrows()},
               **{f'cv_{m}_std':float(r.cv_std) for m,r in metrics.iterrows()},
               'cv_valid_mae_folds':int(metrics.loc['mae','valid_folds']),
               'cv_seconds':perf_counter()-start}
        if row['cv_valid_mae_folds'] != 4 or not np.isfinite(row['cv_mae_mean']):
            raise ValueError(f'Invalid CV MAE for {trial}')
        records.append(row)
        pd.DataFrame(records).to_csv(output/'tuning_results.csv',index=False)
        print(f"{trial}: MAE={row['cv_mae_mean']:.9f}, RMSE={row['cv_rmse_mean']:.9f}, rho={row['cv_spearman_rho_mean']:.5f}",flush=True)
    ranked = pd.DataFrame(records).sort_values(['cv_mae_mean','cv_rmse_mean','trial']).reset_index(drop=True)
    ranked.insert(0,'selection_rank',np.arange(1,len(ranked)+1))
    ranked.to_csv(output/'tuning_results.csv',index=False)
    best = ranked.iloc[0]
    selected = {'model':MODEL_NAME,
                'selection_rule':'minimum unweighted mean fold MAE; RMSE then trial ID break exact ties',
                'trial':best.trial,'parameters':configurations()[int(best.trial.split('_')[-1])],
                'cv_mae_mean':float(best.cv_mae_mean),'cv_rmse_mean':float(best.cv_rmse_mean),
                'n_trials':len(records),'fingerprint':fingerprint(data, threads)}
    save_json(selection,selected)
    print(f"Frozen configuration: {selected['trial']} {selected['parameters']}",flush=True)


def finalize(data, output, threads=2):
    """Evaluate the frozen configuration without modifying the shared evaluator."""
    selected = json.loads((output/'selected_configuration.json').read_text(encoding='utf-8'))
    if selected['fingerprint'] != fingerprint(data, threads):
        raise ValueError('Frozen selection does not match dataset, code or software versions.')
    if selected['parameters'] != configurations()[int(selected['trial'].split('_')[-1])]:
        raise ValueError('Frozen parameters do not match the declared trial.')
    final = output/'final'
    if final.exists():
        raise FileExistsError('Final directory exists; do not overwrite held-out results.')
    start = perf_counter()
    scores, summary = evaluate_model(RandomForestRegressor(**selected['parameters'], n_jobs=threads),data,
                       MODEL_NAME,final,evaluate_test=True,top_share=TOP_SHARE)
    if not np.isclose(summary.set_index('metric').loc['mae','cv_mean'],selected['cv_mae_mean'],rtol=1e-10,atol=1e-13):
        raise ValueError('Final CV does not reproduce selected CV score.')
    pred = pd.read_csv(final/'test_predictions.csv').predicted_accessibility_loss
    save_json(final/'run_summary.json',{'selection':selected,'final_evaluation_wall_seconds':perf_counter()-start,'train_rows':len(data.train),
            'test_rows':len(data.test),'predictor_count':len(data.predictors),
            'test_negative_predictions':int((pred<0).sum()),'test_above_one_predictions':int((pred>1).sum()),
            'test_prediction_min':float(pred.min()),'test_prediction_max':float(pred.max()),
            'prediction_policy':'Raw predictions: no clipping or target transformation.',
            'random_top_k_expected_recall':float(scores.loc[scores.split.eq('test'),'top_k'].iloc[0]/len(data.test))})
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.9f}'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default=PROJECT_ROOT/'data'/'processed'/'ml_dataset')
    p.add_argument('--features',default=PROJECT_ROOT/'data'/'processed'/'features')
    p.add_argument('--output',type=Path,default=PROJECT_ROOT/'outputs'/'random_forest')
    p.add_argument('--stage',choices=['tune','final','all'],default='tune')
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    if args.threads<1:
        p.error('--threads must be positive')
    data=load_dataset(args.dataset,args.features)
    print(f'Target: {data.target}; predictors: {len(data.predictors)}; train: {len(data.train)}; test: {len(data.test)}',flush=True)
    with threadpool_limits(limits=args.threads):
        if args.stage in ('tune','all'):
            tune(data,args.output,args.threads)
        if args.stage in ('final','all'):
            finalize(data,args.output,args.threads)
    print(f'Outputs: {args.output.resolve()}')


if __name__=='__main__':
    main()
