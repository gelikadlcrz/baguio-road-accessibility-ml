"""Reproducible pilot checks, not the full simulation runner.

Run from repository root: python -m src.validate_disruption_metrics
Optional paths allow testing the exact exported files without moving them.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

from src.accessibility_metrics import load_routing_graph
from src.disruption_metrics import DisruptionSimulator, strict_bool

ROOT = Path(__file__).resolve().parents[1]


def validate_inventory(graph, features, mapping, hospitals, prepared):
    """Check source segment membership and approved public hospital destinations."""
    if mapping['directed_edge_id'].duplicated().any():
        raise ValueError('Duplicate parent directed-edge ID.')
    if features['physical_segment_id'].duplicated().any():
        raise ValueError('Duplicate feature segment ID.')
    parents = mapping.set_index('directed_edge_id')
    expected = features.set_index('physical_segment_id')
    counts = mapping.groupby('physical_segment_id').size()
    if set(counts.index) != set(expected.index) or not counts.eq(expected['directed_edge_count'].reindex(counts.index)).all():
        raise ValueError('Segment membership count mismatch.')
    if not strict_bool(mapping['closure_candidate']).eq(mapping['physical_segment_id'].map(strict_bool(expected['closure_candidate']))).all():
        raise ValueError('Candidate flags disagree between source inventories.')
    for _, _, d in graph.edges(data=True):
        if d.get('edge_kind') != 'road':
            continue
        parent = d['parent_directed_edge_id']
        if parent not in parents.index or parents.at[parent,'physical_segment_id'] != d['physical_segment_id']:
            raise ValueError('Routing road parent mismatch.')
    if prepared['entrance_id'].duplicated().any():
        raise ValueError('Duplicate prepared entrance ID.')
    approved = (strict_bool(prepared['routing_approved']) & strict_bool(prepared['eligible_for_routing'])
                & strict_bool(prepared['gate_verified_bool']) & strict_bool(prepared['decision_resolved']))
    p = prepared.loc[approved].set_index('entrance_id')
    if set(p.index) != set(hospitals['access_point_id']):
        raise ValueError('Saved and approved entrance inventories disagree.')
    for r in hospitals.itertuples(index=False):
        row = p.loc[r.access_point_id]
        expected_node = json.dumps([str(row['anchor_node_id']), 'P'], separators=(',', ':'))
        if row['anchor_access_mode'] != 'public' or expected_node != r.hospital_node or row['hospital_name'] != r.hospital:
            raise ValueError(f'Hospital assignment mismatch: {r.access_point_id}')


def reference_distances(graph, hospitals, origin_nodes, sid):
    """Independent reference: copy graph, remove matching edges, route per hospital."""
    g = graph.copy()
    remove = [(u,v,k) for u,v,k,d in g.edges(keys=True,data=True)
              if d.get('edge_kind') == 'road' and d.get('physical_segment_id') == sid]
    g.remove_edges_from(remove)
    active = {n for n in hospitals['hospital_node']
              if any(d.get('edge_kind') == 'road' for _,_,d in g.in_edges(n,data=True))}
    best = np.full(len(origin_nodes), np.inf)
    for _, group in hospitals.groupby('hospital'):
        seeds = set(group['hospital_node']) & active
        if seeds:
            dist = nx.multi_source_dijkstra_path_length(g.reverse(copy=False), seeds, weight='length')
            best = np.minimum(best, [dist.get(n,np.inf) for n in origin_nodes])
    return best, len(remove), active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, default=ROOT/'data'/'processed')
    parser.add_argument('--baseline', type=Path, default=ROOT/'outputs'/'baseline')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs'/'simulation'/'pilot_validation.csv')
    args = parser.parse_args()
    graph_path = args.processed/'roads_routing.graphml'
    if not graph_path.exists():
        graph_path = args.processed/'roads_routing.graphml.xml'
    graph = load_routing_graph(graph_path)
    baseline = pd.read_csv(args.baseline/'baseline_origins.csv', dtype={'origin_node':str})
    hospitals = pd.read_csv(args.baseline/'hospital_nodes.csv', dtype={'hospital_node':str})
    features = pd.read_csv(args.processed/'road_susceptibility_features.csv')
    mapping = pd.read_csv(args.processed/'road_segment_edge_map.csv')
    prepared = gpd.read_file(args.processed/'hospital_access_points_provisional.gpkg')
    validate_inventory(graph, features, mapping, hospitals, prepared)
    sim = DisruptionSimulator(graph, baseline, hospitals, features)
    print(f'Candidates: {len(sim.candidate_ids)}, origins: {len(baseline)}, eligible origins: {sim.eligible.sum()}, barangays: {len(sim.areas)}')
    print(f'Baseline maximum distance error: {sim.baseline_max_error_m:.12g} m')
    assert sim.evaluate().segment_summary['accessibility_loss'] == 0
    # Select all hospital access segments plus deterministic non-hospital examples.
    chosen = {}
    for r in prepared.itertuples(index=False):
        sid = r.anchor_segment_id
        if sid in sim.candidate_ids:
            chosen.setdefault(sid, []).append(r.entrance_id)
    route_counts = Counter()
    for raw in baseline.loc[strict_bool(baseline['reachable']), 'route_edges']:
        ids = {graph[u][v][k].get('physical_segment_id') for u,v,k in json.loads(raw)}
        route_counts.update(ids)
    for label, candidates in [
        ('most_used_nonhospital', sorted(sim.candidate_ids, key=lambda s: (-route_counts[s], s))),
        ('unused', [s for s in sim.candidate_ids if not route_counts[s]]),
        ('individual_alignment', [s for s in sim.candidate_ids if s.startswith('EDGE:') and route_counts[s]]),
        ('reciprocal_pair', [s for s in sim.candidate_ids if s.startswith('PAIR:') and route_counts[s]]),
        ('split_or_state_expanded', [s for s in sim.candidate_ids if len(sim.edges_by_segment[s]) > 2]),
    ]:
        sid = next((s for s in candidates if s not in chosen), None)
        if sid is not None:
            chosen[sid] = [label]
    before = set(graph.edges(keys=True))
    records = []
    for sid, labels in chosen.items():
        result = sim.evaluate(sid)
        ref, removed, active = reference_distances(graph,hospitals,sim.nodes,sid)
        actual = result.origin_results['post_distance_m'].fillna(np.inf).to_numpy()
        finite = np.isfinite(ref)
        assert np.array_equal(finite, np.isfinite(actual)), sid
        error = float(np.max(np.abs(ref[finite]-actual[finite]))) if finite.any() else 0.
        assert error <= sim.tolerance_m, sid
        assert removed == result.segment_summary['removed_routing_edges'], sid
        assert active == sim.active_hospital_nodes(sid), sid
        # Independently recompute the primary target with pandas group means.
        eligible = baseline.loc[sim.eligible, ['barangay','distance_m']].copy()
        difference = ref[sim.eligible] - eligible['distance_m'].to_numpy()
        difference[difference <= sim.tolerance_m] = 0
        eligible['loss'] = np.minimum(difference / eligible['distance_m'].to_numpy(), 1)
        expected_loss = eligible.groupby('barangay')['loss'].mean().mean()
        assert np.isclose(expected_loss,result.segment_summary['accessibility_loss'],atol=1e-12,rtol=0), sid
        assert set(graph.edges(keys=True)) == before, sid
        record = {'scenario': '/'.join(labels), **result.segment_summary, 'reference_max_error_m':error, 'reference_passed':True}
        records.append(record)
        print(f"{record['scenario']}: {record['accessibility_loss']:.9f}, isolated={record['newly_isolated_origins']}, detours={record['detour_origins']}, reference passed", flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(args.output,index=False)
    print(f'{len(records)} pilot scenarios passed. Saved {args.output}')


if __name__ == '__main__':
    main()
