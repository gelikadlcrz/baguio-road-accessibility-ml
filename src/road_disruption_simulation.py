"""Resumable single-segment closure experiment. Run from the repository root.

Only a complete, checked run publishes final CSVs and simulation_summary.json.
SQLite commits the segment and all barangay records together after each scenario.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import sqlite3
import time
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

from src.accessibility_metrics import load_routing_graph
from src.disruption_metrics import DisruptionSimulator, strict_bool
from src.validate_disruption_metrics import validate_inventory

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def input_paths(processed, baseline):
    graph = processed / 'roads_routing.graphml'
    if not graph.is_file():
        graph = processed / 'roads_routing.graphml.xml'
    paths = {'graph': graph, 'segments': processed/'road_susceptibility_features.csv',
             'mapping': processed/'road_segment_edge_map.csv',
             'prepared_hospitals': processed/'hospital_access_points_provisional.gpkg',
             'origins': baseline/'baseline_origins.csv', 'hospitals': baseline/'hospital_nodes.csv'}
    for p in paths.values():
        if not p.is_file():
            raise FileNotFoundError(p)
    return paths


def load_inputs(paths):
    graph = load_routing_graph(paths['graph'])
    origins = pd.read_csv(paths['origins'], dtype={'origin_node': str})
    hospitals = pd.read_csv(paths['hospitals'], dtype={'hospital_node': str})
    segments = pd.read_csv(paths['segments'])
    mapping = pd.read_csv(paths['mapping'])
    prepared = gpd.read_file(paths['prepared_hospitals'])
    validate_inventory(graph, segments, mapping, hospitals, prepared)
    return DisruptionSimulator(graph, origins, hospitals, segments)


def metadata(sim, paths):
    return {'schema_version': SCHEMA_VERSION,
            'inputs_sha256': {k: sha256(p) for k,p in paths.items()},
            'code_sha256': {name: sha256(Path(__file__).parent/name) for name in
                            ('road_disruption_simulation.py','disruption_metrics.py','accessibility_metrics.py','validate_disruption_metrics.py')},
            'versions': {'python': platform.python_version(), 'networkx': nx.__version__,
                         'numpy': np.__version__, 'pandas': pd.__version__, 'geopandas': gpd.__version__},
            'caps': list(sim.caps), 'tolerance_m': sim.tolerance_m,
            'candidates': list(sim.candidate_ids), 'barangays': list(sim.areas),
            'origins': len(sim.nodes), 'reachable_origins': int(sim.reachable.sum()),
            'eligible_origins': int(sim.eligible.sum()), 'eligible_barangays': int(sim.valid_areas.sum()),
            'hospital_entrances': len(sim.hospitals), 'hospitals': sim.hospitals['hospital'].nunique().item() if isinstance(sim.hospitals['hospital'].nunique(), np.generic) else sim.hospitals['hospital'].nunique(),
            'baseline_max_error_m': sim.baseline_max_error_m}


def json_record(record):
    def clean(v):
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float) and math.isnan(v):
            return None
        return v
    return {k: clean(v) for k,v in record.items()}


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def validate_result(sim, sid, summary, areas):
    """Check coverage, fixed denominators, accounting, and loss aggregation."""
    def require(ok, msg):
        if not bool(ok):
            raise ValueError(f'{sid}: {msg}')
    require(summary['physical_segment_id'] == sid, 'wrong segment summary ID')
    require(len(areas) == len(sim.areas) and not areas['barangay'].duplicated().any()
            and set(areas['barangay']) == set(sim.areas), 'barangay coverage mismatch')
    require(areas['physical_segment_id'].eq(sid).all(), 'wrong barangay segment ID')
    a = areas.set_index('barangay').loc[sim.areas]
    for col, expected in [('total_origins',sim.total_by_area),('baseline_reachable_origins',sim.reachable_by_area),('loss_eligible_origins',sim.eligible_by_area)]:
        require(np.array_equal(a[col].to_numpy(), expected), f'changed {col}')
    counts = ['total_origins','baseline_reachable_origins','loss_eligible_origins','post_reachable_origins','newly_isolated_origins','detour_origins','affected_origins','paired_reachable_origins','relative_distance_origins']
    for c in counts:
        require(a[c].notna().all() and a[c].ge(0).all() and (a[c] % 1 == 0).all() and a[c].sum() == summary[c], f'count mismatch: {c}')
    require((a.post_reachable_origins + a.newly_isolated_origins == a.baseline_reachable_origins).all(), 'reachability accounting')
    require((a.detour_origins + a.newly_isolated_origins == a.affected_origins).all() and (a.detour_origins <= a.post_reachable_origins).all(), 'affected origin accounting')
    require((a.paired_reachable_origins == a.post_reachable_origins).all() and (a.relative_distance_origins <= a.paired_reachable_origins).all(), 'paired reachability accounting')
    require(summary['affected_barangays'] == (a.affected_origins > 0).sum(), 'affected barangay count')
    require(summary['loss_eligible_barangays'] == int(sim.valid_areas.sum()), 'eligible barangay count')
    require(summary['removed_routing_edges'] == len(sim.edges_by_segment.get(sid, ())), 'removed edge count')
    active = sim.hospitals[sim.hospitals.hospital_node.isin(sim.active_hospital_nodes(sid))]
    require(summary['active_hospital_entrances'] == len(active) and summary['inactive_hospital_entrances'] == len(sim.hospitals)-len(active) and summary['active_hospitals'] == active.hospital.nunique(), 'hospital accounting')
    for cap in sim.caps:
        col = 'accessibility_loss' if cap == 1 else 'loss_cap_' + str(float(cap)).replace('.', 'p')
        origin_col = 'origin_weighted_loss' if cap == 1 else 'origin_weighted_' + col
        vals = a[col].to_numpy(dtype=float)
        require(np.isfinite(vals[sim.valid_areas]).all() and np.isnan(vals[~sim.valid_areas]).all(), f'missing {col}')
        require(((vals[sim.valid_areas]>=0)&(vals[sim.valid_areas]<=cap+1e-12)).all(), f'{col} out of bounds')
        require(np.isclose(summary[col], np.nanmean(vals), atol=1e-12, rtol=0), f'{col} barangay mean')
        require(np.isclose(summary[origin_col], np.nansum(vals*sim.eligible_by_area)/sim.eligible.sum(), atol=1e-12, rtol=0), f'{col} origin mean')
    require(np.isclose(summary['max_barangay_loss'], a.accessibility_loss.max(), atol=1e-12, rtol=0), 'max barangay loss')
    require(math.isfinite(summary['simulation_seconds']) and summary['simulation_seconds'] >= 0, 'invalid runtime')


def open_checkpoint(path, meta):
    db = sqlite3.connect(path, timeout=30)
    try:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS scenarios (segment_id TEXT PRIMARY KEY, summary TEXT NOT NULL, barangays TEXT NOT NULL)')
            old = db.execute('SELECT payload FROM metadata WHERE id=1').fetchone()
            if old is None:
                if db.execute('SELECT COUNT(*) FROM scenarios').fetchone()[0]:
                    raise ValueError('Checkpoint has scenarios but no metadata.')
                db.execute('INSERT INTO metadata VALUES(1,?)', (dump(meta),))
            elif json.loads(old[0]) != meta:
                raise ValueError('Checkpoint input/code/settings mismatch. Use a new --output directory; do not mix runs.')
        return db
    except BaseException:
        db.close()
        raise


def write_csv(path, rows):
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
        if writer is None:
            raise ValueError(f'No rows to export: {path}')
    tmp.replace(path)


def export_complete(db, sim, meta, output):
    ids = [r[0] for r in db.execute('SELECT segment_id FROM scenarios ORDER BY segment_id')]
    if ids != list(sim.candidate_ids):
        raise ValueError('Cannot publish incomplete or unexpected scenario inventory.')
    # Revalidate all committed scenarios before publishing, including resumed rows.
    for sid,s,b in db.execute('SELECT segment_id,summary,barangays FROM scenarios ORDER BY segment_id'):
        validate_result(sim,sid,json.loads(s),pd.DataFrame(json.loads(b)))
    manifest = output/'simulation_summary.json'
    manifest.unlink(missing_ok=True)
    def summaries():
        for (raw,) in db.execute('SELECT summary FROM scenarios ORDER BY segment_id'):
            yield json.loads(raw)
    def barangays():
        for (raw,) in db.execute('SELECT barangays FROM scenarios ORDER BY segment_id'):
            yield from json.loads(raw)
    files = {'segment_accessibility_loss.csv': summaries(),
             'barangay_accessibility_loss.csv': barangays(),
             'simulation_candidates.csv': ({'physical_segment_id': sid,'removed_routing_edges':len(sim.edges_by_segment[sid])} for sid in ids),
             'simulation_timing.csv': ({'physical_segment_id':r['physical_segment_id'],'simulation_seconds':r['simulation_seconds']} for r in summaries())}
    for name, rows in files.items():
        write_csv(output/name, rows)
    stats = {'status':'complete','scenario_count':len(ids),'barangay_row_count':len(ids)*len(sim.areas),
             'core_simulation_seconds_sum':sum(r['simulation_seconds'] for r in summaries()),
             'zero_loss_segments':sum(r['accessibility_loss']==0 for r in summaries()),
             'segments_with_isolation':sum(r['newly_isolated_origins']>0 for r in summaries()),
             'methodology': {k:v for k,v in meta.items() if k not in ('candidates','barangays')},
             'output_sha256': {name:sha256(output/name) for name in files}}
    tmp = manifest.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(manifest)
    return stats


def run(sim, meta, output, limit=None, progress_every=100):
    """Run up to `limit` total committed scenarios; None means all candidates.

    Use a single runner per output directory. Partial runs only publish SQLite.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if limit is not None and limit <= 0 or progress_every <= 0:
        raise ValueError('Limit and progress interval must be positive.')
    db = open_checkpoint(output/'simulation_checkpoint.sqlite3', meta)
    try:
        done = {r[0] for r in db.execute('SELECT segment_id FROM scenarios')}
        if done - set(sim.candidate_ids):
            raise ValueError('Unexpected scenario IDs in checkpoint.')
        total = len(sim.candidate_ids)
        goal = total if limit is None else min(limit,total)
        print(f'Resuming {len(done)}/{total}; target for this invocation: {goal}', flush=True)
        for sid in sim.candidate_ids:
            if len(done) >= goal:
                break
            if sid in done:
                continue
            result = sim.evaluate(sid)
            validate_result(sim,sid,result.segment_summary,result.barangay_results)
            summary = dump(json_record(result.segment_summary))
            areas = dump([json_record(r) for r in result.barangay_results.to_dict('records')])
            with db:
                db.execute('INSERT INTO scenarios VALUES(?,?,?)',(sid,summary,areas))
            done.add(sid)
            if len(done)%progress_every==0 or len(done)==goal:
                print(f'Committed {len(done)}/{total} scenarios', flush=True)
        if len(done)==total:
            stats = export_complete(db,sim,meta,output)
            print(f'Complete: {stats["scenario_count"]} segments, {stats["barangay_row_count"]} barangay rows. {output}',flush=True)
            return stats
        print(f'Partial checkpoint: {len(done)}/{total}. Rerun without --limit to finish.',flush=True)
        return {'status':'partial','scenario_count':len(done)}
    finally:
        db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed',type=Path,default=ROOT/'data'/'processed')
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs'/'baseline')
    p.add_argument('--output',type=Path,default=ROOT/'outputs'/'simulation')
    p.add_argument('--limit',type=int,help='Stop after this many TOTAL committed scenarios; default all.')
    p.add_argument('--progress-every',type=int,default=100)
    args = p.parse_args()
    start = time.perf_counter()
    paths = input_paths(args.processed,args.baseline)
    before = {k:sha256(v) for k,v in paths.items()}
    sim = load_inputs(paths)
    meta = metadata(sim,paths)
    if before != meta['inputs_sha256']:
        raise ValueError('Inputs changed while loading.')
    print(f'{len(sim.candidate_ids)} candidates; {len(sim.nodes)} origins; {len(sim.areas)} barangays; baseline max error {sim.baseline_max_error_m:.3g} m',flush=True)
    run(sim,meta,args.output,args.limit,args.progress_every)
    print(f'Invocation wall time (including loading/checkpointing/export): {time.perf_counter()-start:.3f} s',flush=True)


if __name__ == '__main__':
    main()
