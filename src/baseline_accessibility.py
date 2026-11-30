import argparse
import json
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import pandas as pd
from shapely.geometry import Point

from src.accessibility_metrics import (
    load_routing_graph,
    evaluate_accessibility,
    summarize_accessibility,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUTPUT = ROOT / "outputs" / "baseline"

METRIC_CRS = "EPSG:32651"


def assign_origins(nodes, barangays):
    """Assign every eligible road node to its barangay."""
    joined = gpd.sjoin(
        nodes[["node", "geometry"]],
        barangays[["barangay", "geometry"]],
        how="inner",
        predicate="intersects",
    )

    return (
        joined[["barangay", "node"]]
        .rename(columns={"node": "origin_node"})
        .drop_duplicates()
        .sort_values(["barangay", "origin_node"])
        .reset_index(drop=True)
    )



def add_fallback_origins(origins, barangays, graph, community_path):
    """Use one approved community anchor only when no ordinary origin exists."""
    missing = set(barangays["barangay"]) - set(origins["barangay"])
    columns = [
        "barangay", "origin_node", "fallback_snap_distance_m",
        "fallback_anchor_inside_barangay",
    ]
    if not missing:
        return origins, pd.DataFrame(columns=columns)

    community = gpd.read_file(community_path)
    community["barangay_name"] = community["barangay_name"].astype(str).str.strip()

    def approved(series):
        return series.astype(str).str.strip().str.lower().isin(
            ["true", "1", "1.0", "yes"]
        )

    candidates = community.loc[
        community["barangay_name"].isin(missing)
        & approved(community["routing_approved"])
        & approved(community["decision_resolved"])
        & community["anchor_access_mode"].eq("public")
    ]
    polygons = barangays.set_index("barangay").geometry
    records = []

    for barangay in sorted(missing):
        matches = candidates.loc[candidates["barangay_name"].eq(barangay)]
        if len(matches) != 1:
            raise ValueError(f"Expected one approved public anchor for {barangay}.")

        row = matches.iloc[0]
        anchor = str(row["anchor_node_id"])
        node = json.dumps([anchor, "P"], separators=(",", ":"))
        if not anchor.startswith("__anchor__") or node not in graph:
            raise ValueError(f"Prepared community anchor missing: {barangay}: {node}")

        # Both the prepared routing graph and barangays use the metric CRS.
        if str(graph.graph["crs"]).upper() != METRIC_CRS:
            raise ValueError("Fallback anchor check requires the metric graph CRS.")
        data = graph.nodes[node]
        point = Point(data["x"], data["y"])
        records.append({
            "barangay": barangay,
            "origin_node": node,
            "fallback_snap_distance_m": float(row["snap_distance_m"]),
            "fallback_anchor_inside_barangay": polygons.loc[barangay].covers(point),
        })

    fallback = pd.DataFrame(records, columns=columns)
    combined = pd.concat(
        [origins, fallback[["barangay", "origin_node"]]], ignore_index=True
    ).sort_values(["barangay", "origin_node"]).reset_index(drop=True)
    return combined, fallback


def assign_hospitals(
    hospitals,
    nodes,
    name_field,
    node_field=None,
):
    """Reuse prepared hospital nodes or snap access points."""
    hospitals = hospitals.copy().reset_index(drop=True)

    hospitals["hospital"] = hospitals[name_field].astype(str)
    hospitals["access_point_id"] = hospitals["entrance_id"].astype(str)

    if node_field:
        hospitals["hospital_node"] = hospitals[node_field].map(str)

        if not hospitals["hospital_node"].isin(nodes["node"]).all():
            raise ValueError(
                "A prepared hospital node is absent from the graph."
            )

        node_geometry = nodes.set_index("node").geometry

        hospitals["snap_distance_m"] = [
            geometry.distance(node_geometry.loc[node])
            for geometry, node in zip(
                hospitals.geometry,
                hospitals["hospital_node"],
            )
        ]

    else:
        hospitals = gpd.sjoin_nearest(
            hospitals,
            nodes[["node", "geometry"]],
            how="left",
            distance_col="snap_distance_m",
        )

        hospitals = (
            hospitals.sort_values(
                ["access_point_id", "snap_distance_m", "node"]
            )
            .drop_duplicates("access_point_id")
            .rename(columns={"node": "hospital_node"})
        )

    if hospitals["hospital_node"].isna().any():
        raise ValueError("A hospital could not be assigned a node.")

    hospitals["hospital_node"] = hospitals["hospital_node"].map(str)

    return hospitals[[
        "access_point_id",
        "hospital",
        "hospital_node",
        "snap_distance_m",
    ]].reset_index(drop=True)


def map_edge_barangays(edges, barangays):
    """Identify barangays crossed by the actual road geometries."""
    mapping = {}

    for edge_id, geometry in edges.geometry.items():

        traversed = set()

        candidates = barangays.sindex.query(
            geometry,
            predicate="intersects",
        )

        for position in candidates:
            area = barangays.iloc[position]

            intersection = (
                geometry.intersection(area.geometry)
                .difference(area.geometry.boundary)
            )

            # Exclude mere point or boundary contact.
            if intersection.length > 0.001:
                traversed.add(area["barangay"])

        mapping[edge_id] = traversed

    return mapping


def summarize_origin_coverage(barangays, origins, edge_barangays):
    """Document the coverage of the barangay-wide origin set."""
    records = []

    for barangay in barangays["barangay"]:

        local_nodes = set(
            origins.loc[
                origins["barangay"] == barangay,
                "origin_node",
            ]
        )

        local_edges = [
            edge
            for edge, areas in edge_barangays.items()
            if barangay in areas
        ]

        records.append({
            "barangay": barangay,
            "origin_nodes": len(local_nodes),
            "intersecting_directed_edges": len(local_edges),
            "edges_without_local_endpoints": sum(
                u not in local_nodes and v not in local_nodes
                for u, v, key in local_edges
            ),
        })

    return pd.DataFrame(records).sort_values(
        "barangay", key=lambda s: s.str.casefold()
    )


def main(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Load the prepared routing network.
    graph = load_routing_graph(args.graph)

    nodes, edges = ox.graph_to_gdfs(
        graph,
        fill_edge_geometry=True,
    )

    nodes = (
        nodes.to_crs(METRIC_CRS)
        .rename_axis("node")
        .reset_index()
    )

    edges = edges.to_crs(METRIC_CRS)

    # Load the prepared barangay boundaries.
    barangays = gpd.read_file(
        args.barangays,
        layer=args.barangay_layer,
    )

    if not barangays.geometry.geom_type.isin(
        ["Polygon", "MultiPolygon"]
    ).all():
        raise ValueError(
            "Barangay-wide evaluation requires polygon boundaries."
        )

    barangays = (
        barangays[[args.barangay_field, "geometry"]]
        .rename(columns={args.barangay_field: "barangay"})
        .to_crs(METRIC_CRS)
    )

    barangays["barangay"] = (
        barangays["barangay"].astype(str).str.strip()
    )

    barangays = (
        barangays.dissolve(by="barangay")
        .reset_index()
    )

    # Establish fixed starting nodes.
    origin_nodes = nodes.loc[
        nodes["phase"].eq("P")
        & ~nodes["physical_node"]
            .astype(str)
            .str.startswith("__anchor__")
    ].copy()

    origins = assign_origins(
        origin_nodes,
        barangays,
    )

    # Preserve ordinary origins and fill zero-origin barangays only.
    ordinary_origins = origins.copy()
    origins, fallback = add_fallback_origins(
        origins, barangays, graph, args.community_origins,
    )

    # Load the prepared hospital access points.
    hospital_points = gpd.read_file(
        args.hospitals,
        layer=args.hospital_layer,
    ).to_crs(METRIC_CRS)

    eligible = (
        hospital_points["eligible_for_routing"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )

    approved = (
        hospital_points["routing_approved"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )

    # Resolve approved anchors to existing state-expanded graph nodes.
    hospital_points["routing_node_id"] = (
        hospital_points["anchor_node_id"].map(
            lambda anchor: json.dumps(
                [str(anchor), "P"],
                separators=(",", ":"),
            )
        )
    )

    # Ensure all approved destinations exist in the prepared graph.
    missing_anchors = hospital_points.loc[
        ~hospital_points["routing_node_id"].isin(graph.nodes)
    ]

    if not missing_anchors.empty:
        raise ValueError(
            "Approved hospital anchors missing from the graph:\n"
            + missing_anchors[[
                "entrance_id",
                "routing_node_id",
            ]].to_string(index=False)
        )

    # Reuse existing approved hospital destinations.
    hospitals = assign_hospitals(
        hospital_points,
        nodes,
        args.hospital_field,
        "routing_node_id",
    )

    # Determine which barangays each graph edge traverses.
    edge_barangays = map_edge_barangays(edges, barangays)

    # Evaluate accessibility under undisrupted conditions.
    origin_results = evaluate_accessibility(
        graph,
        origins,
        hospitals,
        edge_barangays,
    )

    barangay_results = summarize_accessibility(
        origin_results,
        barangays["barangay"],
    )

    road_only_mapping = {
        edge: areas
        for edge, areas in edge_barangays.items()
        if graph.edges[edge].get("edge_kind") == "road"
    }

    coverage = summarize_origin_coverage(
        barangays,
        origins,
        road_only_mapping,
    )

    # Keep origin selection transparent in the coverage output.
    ordinary_counts = ordinary_origins.groupby("barangay").size()
    coverage["ordinary_origin_nodes"] = (
        coverage["barangay"].map(ordinary_counts).fillna(0).astype(int)
    )
    coverage["fallback_origin_nodes"] = (
        coverage["origin_nodes"] - coverage["ordinary_origin_nodes"]
    )
    coverage["origin_selection_method"] = coverage["fallback_origin_nodes"].map(
        lambda count: "approved_community_anchor" if count else "ordinary_road_nodes"
    )
    coverage = coverage.merge(
        fallback.drop(columns="origin_node"), on="barangay", how="left",
        validate="one_to_one",
    )

    edge_mapping = pd.DataFrame([
        {
            "u": u,
            "v": v,
            "key": key,
            "barangays": json.dumps(
                sorted(areas),
                ensure_ascii=False,
            ),
        }
        for (u, v, key), areas in edge_barangays.items()
    ])

    # Export all baseline results and reusable mappings.
    outputs = {
        "baseline_barangays.csv": barangay_results,
        "baseline_origins.csv": origin_results,
        "hospital_nodes.csv": hospitals,
        "edge_barangays.csv": edge_mapping,
        "barangay_origin_coverage.csv": coverage,
    }

    for filename, dataframe in outputs.items():
        dataframe.to_csv(output / filename, index=False)

    print("\nBaseline accessibility completed.")
    print(f"Graph nodes: {graph.number_of_nodes():,}")
    print(f"Graph edges: {graph.number_of_edges():,}")
    print(f"Barangays: {len(barangays)}")
    print(f"Origin assignments: {len(origins):,}")
    print(f"Fallback origin assignments: {len(fallback):,}")
    if not fallback.empty:
        print(fallback.to_string(index=False))
    print(f"Unique origin nodes: {origins['origin_node'].nunique():,}")
    print(f"Hospitals: {hospitals['hospital'].nunique()}")

    print("\nAccessibility summary:")
    print(
        barangay_results[[
            "barangay",
            "predominant_nearest_hospital",
            "reachability_pct",
            "median_distance_km",
        ]].to_string(index=False)
    )

    print(
        f"Approved hospital entrances: "
        f"{len(hospitals)}"
    )

    print(
        f"Unique hospital facilities: "
        f"{hospitals['hospital'].nunique()}"
    )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Baseline barangay accessibility evaluation."
    )

    parser.add_argument(
        "--graph",
        type=Path,
        default=DATA / "roads_routing.graphml",
    )

    parser.add_argument(
        "--barangays",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--hospitals",
        type=Path,
        default=DATA / "hospital_access_points_provisional.gpkg",
    )

    parser.add_argument(
        "--community-origins",
        type=Path,
        default=DATA / "community_origins_provisional.gpkg",
    )

    parser.add_argument("--barangay-field", required=True)
    parser.add_argument("--hospital-field", required=True)
    parser.add_argument("--hospital-node-field", default=None)

    parser.add_argument("--barangay-layer", default=None)
    parser.add_argument("--hospital-layer", default=None)

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
    )

    main(parser.parse_args())