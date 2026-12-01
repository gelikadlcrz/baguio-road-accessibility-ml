"""Single-physical-segment closures on the prepared directed routing graph.

Distances are metres; loss is dimensionless. No post-closure information is
used to change the fixed baseline origin population. All scenarios start from
one undisrupted graph. This module computes labels, not landslide probabilities.
"""
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import networkx as nx
import numpy as np
import pandas as pd

from src.accessibility_metrics import validate_graph

TOLERANCE_M = 0.001
PRIMARY_CAP = 1.0
SENSITIVITY_CAPS = (0.5, 2.0, 5.0)


def strict_bool(series):
    """Parse CSV/GraphML booleans without treating 'False' as truthy."""
    values = series.astype(str).str.strip().str.lower()
    parsed = values.map({'true': True, 'false': False, '1': True, '0': False})
    if parsed.isna().any():
        raise ValueError(f'Invalid boolean values: {values[parsed.isna()].unique()}')
    return parsed.astype(bool)


def _required(frame, columns):
    if not set(columns).issubset(frame.columns):
        raise ValueError(f'Missing columns: {set(columns) - set(frame.columns)}')
    if frame[list(columns)].isna().any().any():
        raise ValueError(f'Missing values in required columns: {columns}')


def _cap_column(cap):
    return 'loss_cap_' + str(float(cap)).replace('.', 'p')


@dataclass
class DisruptionResult:
    segment_summary: dict
    barangay_results: pd.DataFrame
    origin_results: pd.DataFrame


class DisruptionSimulator:
    """Validate inputs once; evaluate independent scenarios without graph mutation.

    The caller must not mutate the supplied graph during the experiment. Only
    approved, public hospital entrance states from the saved baseline are used.
    An entrance is active only while it has at least one incoming road edge.
    Policy transitions are never removed and cannot activate an entrance.
    """

    def __init__(self, graph, baseline, hospitals, segments,
                 tolerance_m=TOLERANCE_M, sensitivity_caps=SENSITIVITY_CAPS):
        validate_graph(graph)
        if not np.isfinite(tolerance_m) or tolerance_m < 0:
            raise ValueError('Tolerance must be finite and nonnegative.')
        self.tolerance_m = float(tolerance_m)
        self.caps = (PRIMARY_CAP, *sorted(set(map(float, sensitivity_caps)) - {PRIMARY_CAP}))
        if any(not np.isfinite(c) or c <= 0 for c in self.caps):
            raise ValueError('Loss caps must be finite and positive.')
        _required(baseline, ['barangay', 'origin_node', 'reachable'])
        _required(hospitals, ['access_point_id', 'hospital', 'hospital_node'])
        _required(segments, ['physical_segment_id', 'closure_candidate'])
        if baseline.empty or hospitals.empty or segments.empty:
            raise ValueError('Baseline, hospital and segment inventories must not be empty.')
        if baseline.duplicated(['barangay', 'origin_node']).any():
            raise ValueError('Duplicate origin assignments.')
        if hospitals['access_point_id'].duplicated().any():
            raise ValueError('Duplicate hospital entrance identifiers.')
        if segments['physical_segment_id'].duplicated().any():
            raise ValueError('Duplicate physical segment identifiers.')
        self.graph = graph
        self.reverse = graph.reverse(copy=False)
        self.baseline = baseline[['barangay', 'origin_node']].copy().reset_index(drop=True)
        self.hospitals = hospitals.copy()
        self.nodes = self.baseline['origin_node'].tolist()
        self.hospital_nodes = set(hospitals['hospital_node'])
        if (set(self.nodes) | self.hospital_nodes) - set(graph):
            raise ValueError('A fixed origin or hospital node is absent from the graph.')
        if any(graph.nodes[n].get('phase') != 'P' for n in set(self.nodes) | self.hospital_nodes):
            raise ValueError('This experiment requires public (P) origin and hospital states.')
        self.reachable = strict_bool(baseline['reachable']).to_numpy()
        self.base = pd.to_numeric(baseline['distance_m'], errors='raise').to_numpy(dtype=float)
        if (not np.isfinite(self.base[self.reachable]).all()
                or (self.base[self.reachable] < 0).any()
                or not np.isnan(self.base[~self.reachable]).all()):
            raise ValueError('Inconsistent saved reachability and distance values.')
        self.eligible = self.reachable & (self.base > 0)
        if not self.eligible.any():
            raise ValueError('No positive-distance baseline-reachable origins.')
        self.areas, self.area_codes = np.unique(self.baseline['barangay'], return_inverse=True)
        self.n_areas = len(self.areas)
        self.total_by_area = self._count(np.ones(len(self.nodes), dtype=bool))
        self.reachable_by_area = self._count(self.reachable)
        self.eligible_by_area = self._count(self.eligible)
        self.valid_areas = self.eligible_by_area > 0
        inventory = dict(zip(segments['physical_segment_id'], strict_bool(segments['closure_candidate'])))
        self.candidate_ids = tuple(sorted(sid for sid, eligible in inventory.items() if eligible))
        self.edges_by_segment = defaultdict(list)
        for u, v, k, d in graph.edges(keys=True, data=True):
            kind = d.get('edge_kind')
            if kind not in {'road', 'policy_transition'}:
                raise ValueError(f'Unexpected routing edge kind: {kind}')
            flag = strict_bool(pd.Series([d.get('closure_candidate')])).iloc[0] if not isinstance(d.get('closure_candidate'), bool) else d['closure_candidate']
            if kind == 'policy_transition':
                if flag:
                    raise ValueError('Policy transition marked as closure candidate.')
                continue
            sid = d.get('physical_segment_id')
            if sid not in inventory or flag != inventory[sid]:
                raise ValueError(f'Routing edge segment/eligibility mismatch: {(u, v, k)}')
            self.edges_by_segment[sid].append((u, v, k))
        if set(self.candidate_ids) - set(self.edges_by_segment):
            raise ValueError('An eligible segment has no routing edges.')
        self.incoming_segments = {
            n: {d['physical_segment_id'] for _, _, d in graph.in_edges(n, data=True)
                if d.get('edge_kind') == 'road'}
            for n in self.hospital_nodes
        }
        if self.active_hospital_nodes() != self.hospital_nodes:
            raise ValueError('A baseline hospital entrance lacks incoming road access.')
        # Mandatory no-closure check: match saved baseline, not a newly invented one.
        current = self.distances()
        if not np.array_equal(np.isfinite(current), self.reachable):
            raise ValueError('Baseline reachability mismatch.')
        self.baseline_max_error_m = float(np.max(np.abs(current[self.reachable] - self.base[self.reachable])))
        if self.baseline_max_error_m > self.tolerance_m:
            raise ValueError('Baseline distance mismatch.')

    def _count(self, mask):
        return np.bincount(self.area_codes[mask], minlength=self.n_areas)

    def _sum(self, values):
        return np.bincount(self.area_codes, weights=values, minlength=self.n_areas)

    @staticmethod
    def _divide(n, d):
        return np.divide(n, d, out=np.full(np.shape(n), np.nan, dtype=float), where=np.asarray(d) > 0)

    def active_hospital_nodes(self, segment_id=None):
        return {n for n, ids in self.incoming_segments.items() if ids - {segment_id}}

    def _check_candidate(self, segment_id):
        if segment_id is not None and segment_id not in self._candidate_set:
            raise ValueError(f'Not an eligible closure candidate: {segment_id}')

    @property
    def _candidate_set(self):
        # Built once on first use; the candidate inventory is fixed.
        if not hasattr(self, '_candidate_lookup'):
            self._candidate_lookup = frozenset(self.candidate_ids)
        return self._candidate_lookup

    def distances(self, segment_id=None):
        """Nearest hospital distance for each fixed origin; infinity if unreachable.

        NetworkX's weight callback hides only matching road edges. For parallel
        edges the minimum of surviving weights is used; if none survive, the
        entire adjacency is hidden. No graph copies or edge mutations occur.
        """
        self._check_candidate(segment_id)
        sources = self.active_hospital_nodes(segment_id)
        if not sources:
            return np.full(len(self.nodes), np.inf)
        if segment_id is None:
            weight = 'length'
        else:
            def weight(u, v, edges):
                return min((float(d['length']) for d in edges.values()
                            if not (d.get('edge_kind') == 'road'
                                    and d.get('physical_segment_id') == segment_id)),
                           default=None)
        distances = nx.multi_source_dijkstra_path_length(self.reverse, sources, weight=weight)
        return np.array([distances.get(n, np.inf) for n in self.nodes], dtype=float)

    def evaluate(self, segment_id=None):
        """Compute primary and sensitivity targets plus diagnostic metrics.

        Zero baseline distances are excluded from all relative-loss scores, but
        remain in reachability and detour diagnostics. No-closure is allowed
        for validation only. A shorter route beyond tolerance is an error.
        """
        start = perf_counter()
        after = self.distances(segment_id)
        post = np.isfinite(after)
        if (post & ~self.reachable).any():
            raise ValueError('Closure created newly reachable origins.')
        paired = self.reachable & post
        delta = np.zeros(len(self.nodes), dtype=float)
        delta[paired] = after[paired] - self.base[paired]
        if (delta[paired] < -self.tolerance_m).any():
            raise ValueError('Closure shortened a route beyond tolerance.')
        delta[delta <= self.tolerance_m] = 0.0
        detour = paired & (delta > 0)
        isolated = self.reachable & ~post
        affected = detour | isolated
        rel = np.full(len(self.nodes), np.nan)
        valid_paired = self.eligible & post
        rel[valid_paired] = delta[valid_paired] / self.base[valid_paired]
        loss_by_cap = {}
        for cap in self.caps:
            loss = np.full(len(self.nodes), np.nan)
            loss[valid_paired] = np.minimum(rel[valid_paired], cap)
            loss[self.eligible & isolated] = cap
            loss_by_cap[cap] = loss
        primary = loss_by_cap[PRIMARY_CAP]
        origins = self.baseline.assign(
            physical_segment_id=segment_id, baseline_reachable=self.reachable,
            baseline_distance_m=self.base, post_reachable=post,
            post_distance_m=np.where(post, after, np.nan), loss_eligible=self.eligible,
            newly_isolated=isolated, detour=detour, affected=affected,
            added_distance_m=np.where(paired, delta, np.nan),
            relative_increase=rel, accessibility_loss=primary,
        )
        counts = {name: self._count(mask) for name, mask in {
            'post_reachable_origins': post, 'newly_isolated_origins': isolated,
            'detour_origins': detour, 'affected_origins': affected,
            'paired_reachable_origins': paired,
            'relative_distance_origins': valid_paired,
        }.items()}
        barangays = pd.DataFrame({
            'physical_segment_id': segment_id, 'barangay': self.areas,
            'total_origins': self.total_by_area,
            'baseline_reachable_origins': self.reachable_by_area,
            'loss_eligible_origins': self.eligible_by_area,
            **counts,
            'reachability_loss_pp': 100 * self._divide(counts['newly_isolated_origins'], self.total_by_area),
            'mean_added_distance_m': self._divide(self._sum(delta), counts['paired_reachable_origins']),
            'mean_relative_increase': self._divide(self._sum(np.nan_to_num(rel)), counts['relative_distance_origins']),
            'accessibility_loss': self._divide(self._sum(np.nan_to_num(primary)), self.eligible_by_area),
        })
        active = self.active_hospital_nodes(segment_id)
        active_rows = self.hospitals[self.hospitals['hospital_node'].isin(active)]
        summary = {
            'physical_segment_id': segment_id,
            'removed_routing_edges': len(self.edges_by_segment.get(segment_id, ())),
            'active_hospital_entrances': len(active_rows),
            'inactive_hospital_entrances': len(self.hospitals) - len(active_rows),
            'active_hospitals': active_rows['hospital'].nunique(),
            'total_origins': len(self.nodes),
            'baseline_reachable_origins': int(self.reachable.sum()),
            'loss_eligible_origins': int(self.eligible.sum()),
            'zero_baseline_distance_origins': int((self.reachable & ~self.eligible).sum()),
            'loss_eligible_barangays': int(self.valid_areas.sum()),
            **{name: int(values.sum()) for name, values in counts.items()},
            'affected_barangays': int((counts['affected_origins'] > 0).sum()),
            'reachability_loss_pp': 100 * isolated.sum() / len(self.nodes),
            'mean_added_distance_m': float(delta[paired].mean()) if paired.any() else np.nan,
            'mean_relative_increase': float(rel[valid_paired].mean()) if valid_paired.any() else np.nan,
            'accessibility_loss': float(barangays['accessibility_loss'].mean()),
            'origin_weighted_loss': float(np.nanmean(primary)),
            'max_barangay_loss': float(barangays['accessibility_loss'].max()),
        }
        for cap, loss in loss_by_cap.items():
            if cap == PRIMARY_CAP:
                continue
            col = _cap_column(cap)
            origins[col] = loss
            barangays[col] = self._divide(self._sum(np.nan_to_num(loss)), self.eligible_by_area)
            summary[col] = float(barangays[col].mean())
            summary['origin_weighted_' + col] = float(np.nanmean(loss))
        summary['simulation_seconds'] = perf_counter() - start
        return DisruptionResult(summary, barangays, origins)
