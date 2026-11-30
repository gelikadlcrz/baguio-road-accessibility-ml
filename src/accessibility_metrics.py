import json
from typing import cast
from shapely import wkt

import networkx as nx
import numpy as np
import pandas as pd


ORIGIN_COLUMNS = [
    "barangay",
    "origin_node",
    "reachable",
    "nearest_hospital",
    "hospital_node",
    "distance_m",
    "route_node_count",
    "intermediate_node_count",
    "route_edge_count",
    "barangay_count",
    "other_barangay_count",
    "barangays_traversed",
    "route_nodes",
    "route_edges",
]


def percentage(numerator, denominator):
    return 100 * numerator / denominator if denominator else np.nan


def validate_graph(graph):
    if not graph.is_directed() or not graph.is_multigraph():
        raise ValueError("Expected a directed multigraph.")

    for u, v, key, data in graph.edges(keys=True, data=True):
        length = float(data.get("length", np.nan))

        if not np.isfinite(length) or length < 0:
            raise ValueError(f"Invalid edge length: {(u, v, key)}")

def load_routing_graph(path):
    """Load the prepared routing graph without changing its identifiers."""
    graph = nx.read_graphml(
        path,
        node_type=str,
        edge_key_type=str,
        force_multigraph=True,
    )

    if not graph.is_directed():
        raise ValueError("Expected a directed routing graph.")

    if "crs" not in graph.graph:
        raise ValueError("Routing graph has no CRS metadata.")

    # Ensure node coordinates are numeric.
    for node, data in graph.nodes(data=True):
        data["x"] = float(data["x"])
        data["y"] = float(data["y"])

    # Restore numeric edge weights and spatial geometries.
    for u, v, key, data in graph.edges(keys=True, data=True):
        data["length"] = float(data["length"])

        if isinstance(data.get("geometry"), str):
            data["geometry"] = wkt.loads(data["geometry"])

    validate_graph(graph)

    return graph


def load_edge_barangays(path):
    """Restore the fixed edge-to-barangay mapping."""
    data = pd.read_csv(
        path,
        dtype={
            "u": str,
            "v": str,
            "key": str,
            "barangays": str,
        },
    )

    return {
        (u, v, key): set(json.loads(areas))
        for u, v, key, areas in zip(
            data["u"].tolist(),
            data["v"].tolist(),
            data["key"].tolist(),
            data["barangays"].tolist(),
        )
    }


def evaluate_accessibility(graph, origins, hospitals, edge_barangays):
    """Compute nearest-hospital routes for fixed origin nodes."""
    validate_graph(graph)

    if origins.duplicated(["barangay", "origin_node"]).any():
        raise ValueError("Duplicate origin assignments.")

    reverse_graph = graph.reverse(copy=False)
    best_routes = {}

    # Evaluate each hospital's access points.
    # Alphabetical hospital ordering resolves exact distance ties.
    for hospital, group in hospitals.groupby("hospital", sort=True):

        targets = sorted({
            node
            for node in group["hospital_node"]
            if node in graph
        })

        if not targets:
            continue

        distances, paths = cast(
            tuple[
                dict[str | int, float],
                dict[str | int, list[str | int]],
            ],
            nx.multi_source_dijkstra(
                reverse_graph,
                sources=targets,
                target=None,
                weight=lambda u, v, edges: min(
                    float(edge["length"])
                    for edge in edges.values()
                ),
            ),
        )

        for node, distance in distances.items():
            if (
                node not in best_routes
                or distance < best_routes[node][0]
            ):
                best_routes[node] = (
                    distance,
                    hospital,
                    list(reversed(paths[node])),
                )

    records = []

    for row in origins.itertuples(index=False):
        origin = row.origin_node
        barangay = row.barangay

        record = {
            "barangay": barangay,
            "origin_node": origin,
            "reachable": origin in best_routes,
        }

        if origin not in best_routes:
            records.append(record)
            continue

        distance, hospital, path = best_routes[origin]

        route_edges = []
        # Count only positive-length road intersections from the edge mapping.
        # The assigned origin barangay is retained separately in the record.
        traversed_barangays = set()

        for u, v in zip(path[:-1], path[1:]):

            key = min(
                graph[u][v],
                key=lambda k: (
                    float(graph[u][v][k]["length"]),
                    str(k),
                ),
            )

            edge = (u, v, key)

            route_edges.append(edge)
            traversed_barangays.update(edge_barangays[edge])

        record.update({
            "nearest_hospital": hospital,
            "hospital_node": path[-1],
            "distance_m": distance,
            "route_node_count": len(path),
            "intermediate_node_count": max(len(path) - 2, 0),
            "route_edge_count": len(route_edges),
            "barangay_count": len(traversed_barangays),
            "other_barangay_count": len(
                traversed_barangays - {barangay}
            ),
            "barangays_traversed": json.dumps(
                sorted(traversed_barangays),
                ensure_ascii=False,
            ),
            "route_nodes": json.dumps(path, default=int),
            "route_edges": json.dumps(route_edges, default=int),
        })

        records.append(record)

    # Preserve hospital node identifiers without float conversion.
    hospital_ids = pd.Series(
        [record.get("hospital_node") for record in records],
        dtype="object",
    )

    results = pd.DataFrame(records, columns=ORIGIN_COLUMNS)
    results["hospital_node"] = hospital_ids

    numeric_columns = [
        "distance_m",
        "route_node_count",
        "intermediate_node_count",
        "route_edge_count",
        "barangay_count",
        "other_barangay_count",
    ]

    for column in numeric_columns:
        results[column] = pd.to_numeric(
            results[column], errors="raise"
        )

    return results.sort_values(
        ["barangay", "origin_node"]
    ).reset_index(drop=True)


def route_summary(row, prefix):
    """Extract descriptive fields from an actual route."""
    return {
        f"{prefix}_origin_node": str(row["origin_node"]),
        f"{prefix}_hospital": row["nearest_hospital"],
        f"{prefix}_distance_km": row["distance_m"] / 1000,
        f"{prefix}_nodes": row["route_node_count"],
        f"{prefix}_intermediate_nodes":
            row["intermediate_node_count"],
        f"{prefix}_edges": row["route_edge_count"],
        f"{prefix}_barangays": row["barangay_count"],
        f"{prefix}_other_barangays":
            row["other_barangay_count"],
        f"{prefix}_barangay_names":
            row["barangays_traversed"],
    }


def summarize_accessibility(results, barangay_names):
    """Generate one accessibility record per barangay."""
    records = []

    for barangay in sorted(set(barangay_names), key=str.casefold):

        group = results[results["barangay"] == barangay]

        reachable = group[
            group["distance_m"].notna()
        ].sort_values(["distance_m", "origin_node"])

        total = len(group)
        reached = len(reachable)

        if total == 0:
            status = "NO_ORIGINS"
        elif reached == 0:
            status = "INACCESSIBLE"
        elif reached < total:
            status = "PARTIALLY_ACCESSIBLE"
        else:
            status = "ACCESSIBLE"

        distances = reachable["distance_m"] / 1000
        counts = reachable["nearest_hospital"].value_counts()

        predominant = (
            sorted(counts[counts == counts.max()].index)[0]
            if reached else None
        )

        record = {
            "barangay": barangay,
            "accessibility_status": status,
            "total_origin_nodes": total,
            "reachable_origin_nodes": reached,
            "unreachable_origin_nodes": total - reached,
            "reachability_pct": percentage(reached, total),
            "predominant_nearest_hospital": predominant,
            "predominant_hospital_share_pct": percentage(
                counts.max() if reached else 0, reached
            ),
            "distinct_nearest_hospitals":
                reachable["nearest_hospital"].nunique(),
            "min_distance_km": distances.min(),
            "mean_distance_km": distances.mean(),
            "median_distance_km": distances.median(),
            "p90_distance_km": distances.quantile(0.90),
            "max_distance_km": distances.max(),
            "std_distance_km": distances.std(ddof=0),
            "mean_route_nodes":
                reachable["route_node_count"].mean(),
            "mean_route_edges":
                reachable["route_edge_count"].mean(),
            "mean_barangays_traversed":
                reachable["barangay_count"].mean(),
        }

        # Maintain the same CSV schema for unreachable barangays.
        route_fields = [
            "origin_node", "hospital", "distance_km",
            "nodes", "intermediate_nodes", "edges",
            "barangays", "other_barangays", "barangay_names",
        ]

        for prefix in ["shortest_route", "representative_route"]:
            record.update({
                f"{prefix}_{field}": None
                for field in route_fields
            })

        if reached:
            shortest = reachable.iloc[0]

            # Select the actual route closest to the median distance.
            representative = (
                reachable.assign(
                    deviation=(
                        reachable["distance_m"]
                        - reachable["distance_m"].median()
                    ).abs()
                )
                .sort_values(
                    ["deviation", "distance_m", "origin_node"]
                )
                .iloc[0]
            )

            record.update(
                route_summary(shortest, "shortest_route")
            )

            record.update(
                route_summary(representative, "representative_route")
            )

        records.append(record)

    return pd.DataFrame(records)


def compare_accessibility(
    baseline,
    simulation,
    barangay_names=None,
    tolerance_m=0.001,
):
    """Compare accessibility using identical origin assignments."""
    keys = ["barangay", "origin_node"]

    columns = keys + [
        "distance_m",
        "nearest_hospital",
        "hospital_node",
        "route_node_count",
        "route_edge_count",
        "barangay_count",
    ]

    paired = baseline[columns].merge(
        simulation[columns],
        on=keys,
        how="outer",
        suffixes=("_base", "_sim"),
        indicator=True,
        validate="one_to_one",
    )

    if not paired["_merge"].eq("both").all():
        raise ValueError(
            "Baseline and simulation origins do not match."
        )

    if barangay_names is None:
        barangay_names = paired["barangay"].unique()

    records = []

    for barangay in sorted(set(baray_names := barangay_names),
                           key=str.casefold):

        group = paired[paired["barangay"] == barangay]

        base_reachable = group["distance_m_base"].notna()
        sim_reachable = group["distance_m_sim"].notna()

        both = base_reachable & sim_reachable
        isolated = base_reachable & ~sim_reachable
        recovered = ~base_reachable & sim_reachable

        comparable = group[both]

        delta = (
            comparable["distance_m_sim"]
            - comparable["distance_m_base"]
        )

        delta = delta.mask(delta.abs() <= tolerance_m, 0)

        valid = comparable["distance_m_base"] > 0

        relative_increase = (
            delta[valid]
            / comparable.loc[valid, "distance_m_base"]
        ) * 100

        changed_hospital = (
            comparable["nearest_hospital_base"]
            != comparable["nearest_hospital_sim"]
        )

        # Identify entrance changes within the same hospital.
        changed_entrance = (
            ~changed_hospital
            & (
                comparable["hospital_node_base"]
                != comparable["hospital_node_sim"]
            )
        )

        total = len(group)
        base_count = int(base_reachable.sum())
        sim_count = int(sim_reachable.sum())
        paired_count = len(comparable)

        base_rate = percentage(base_count, total)
        sim_rate = percentage(sim_count, total)

        records.append({
            "barangay": barangay,
            "total_origin_nodes": total,
            "baseline_reachable_nodes": base_count,
            "simulation_reachable_nodes": sim_count,
            "paired_reachable_nodes": paired_count,

            "baseline_reachability_pct": base_rate,
            "simulation_reachability_pct": sim_rate,
            "reachability_loss_pp": base_rate - sim_rate,

            "newly_isolated_nodes": int(isolated.sum()),
            "newly_isolated_pct": percentage(
                isolated.sum(), base_count
            ),
            "newly_reachable_nodes": int(recovered.sum()),

            "paired_baseline_mean_km":
                comparable["distance_m_base"].mean() / 1000,
            "paired_simulation_mean_km":
                comparable["distance_m_sim"].mean() / 1000,

            "mean_added_distance_km": delta.mean() / 1000,
            "median_added_distance_km": delta.median() / 1000,
            "p90_added_distance_km": delta.quantile(0.90) / 1000,
            "max_added_distance_km": delta.max() / 1000,

            "mean_relative_increase_pct":
                relative_increase.mean(),
            "median_relative_increase_pct":
                relative_increase.median(),
            "relative_increase_valid_nodes": len(relative_increase),

            "detour_incidence_pct": percentage(
                (delta > 0).sum(), paired_count
            ),

            "hospital_reassignment_pct": percentage(
                changed_hospital.sum(), paired_count
            ),

            "entrance_reassignment_nodes":
                int(changed_entrance.sum()),

            "entrance_reassignment_pct": percentage(
                changed_entrance.sum(), paired_count
            ),

            "mean_change_route_nodes": (
                comparable["route_node_count_sim"]
                - comparable["route_node_count_base"]
            ).mean(),

            "mean_change_route_edges": (
                comparable["route_edge_count_sim"]
                - comparable["route_edge_count_base"]
            ).mean(),

            "mean_change_barangays_traversed": (
                comparable["barangay_count_sim"]
                - comparable["barangay_count_base"]
            ).mean(),

            "improved_distance_nodes": int((delta < 0).sum()),
        })

    return pd.DataFrame(records)