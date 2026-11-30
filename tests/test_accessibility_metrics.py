import json

import networkx as nx
import pandas as pd
import pytest

from src.accessibility_metrics import (
    evaluate_accessibility,
    summarize_accessibility,
    compare_accessibility,
)

def get_record(dataframe, column, value):
    """Retrieve exactly one record for metric assertions."""
    matches = dataframe.loc[dataframe[column] == value]

    assert len(matches) == 1

    return matches.to_dict(orient="records")[0]

@pytest.fixture
def sample_network():
    graph = nx.MultiDiGraph()

    graph.add_nodes_from([1, 2, 3, 4, 5, 6])

    graph.add_edge(1, 2, key=0, length=100)
    graph.add_edge(1, 2, key=1, length=250)
    graph.add_edge(2, 3, key=0, length=100)
    graph.add_edge(1, 4, key=0, length=400)
    graph.add_edge(2, 4, key=0, length=500)
    graph.add_edge(5, 3, key=0, length=50)

    origins = pd.DataFrame({
        "barangay": ["A", "A", "A", "A"],
        "origin_node": [1, 2, 5, 6],
    })

    hospitals = pd.DataFrame({
        "hospital": ["Hospital A", "Hospital B"],
        "hospital_node": [3, 4],
    })

    edge_barangays = {
        (1, 2, 0): {"A"},
        (1, 2, 1): {"A"},
        (2, 3, 0): {"B", "C"},
        (1, 4, 0): {"A", "D"},
        (2, 4, 0): {"A", "D"},
        (5, 3, 0): {"A", "C"},
    }

    return graph, origins, hospitals, edge_barangays


def test_shortest_path(sample_network):
    results = evaluate_accessibility(*sample_network)
    row = get_record(results, "origin_node", 1)

    assert row["nearest_hospital"] == "Hospital A"
    assert row["distance_m"] == pytest.approx(200)
    assert row["route_node_count"] == 3
    assert row["intermediate_node_count"] == 1
    assert row["route_edge_count"] == 2
    assert row["barangay_count"] == 3
    assert row["other_barangay_count"] == 2

    assert json.loads(row["route_edges"]) == [
        [1, 2, 0],
        [2, 3, 0],
    ]


def test_unreachable_origin(sample_network):
    results = evaluate_accessibility(*sample_network)
    row = get_record(results, "origin_node", 6)

    assert not row["reachable"]
    assert pd.isna(row["distance_m"])


def test_barangay_summary(sample_network):
    results = evaluate_accessibility(*sample_network)

    summary = summarize_accessibility(
        results, ["B", "A"]
    )

    assert summary["barangay"].tolist() == ["A", "B"]

    row = get_record(summary, "barangay", "A")

    assert row["total_origin_nodes"] == 4
    assert row["reachable_origin_nodes"] == 3
    assert row["reachability_pct"] == pytest.approx(75)
    assert row["median_distance_km"] == pytest.approx(0.1)
    assert row["min_distance_km"] == pytest.approx(0.05)
    assert row["mean_distance_km"] == pytest.approx(350 / 3000)
    assert row["accessibility_status"] == "PARTIALLY_ACCESSIBLE"

    missing = get_record(summary, "barangay", "B")

    assert missing["accessibility_status"] == "NO_ORIGINS"
    assert pd.isna(missing["reachability_pct"])


def test_no_disruption(sample_network):
    baseline = evaluate_accessibility(*sample_network)

    result = compare_accessibility(
        baseline, baseline.copy()
    ).iloc[0]

    assert result["reachability_loss_pp"] == 0
    assert result["newly_isolated_nodes"] == 0
    assert result["mean_added_distance_km"] == 0
    assert result["hospital_reassignment_pct"] == 0
    assert result["detour_incidence_pct"] == 0


def test_road_disruption(sample_network):
    graph, origins, hospitals, mapping = sample_network

    baseline = evaluate_accessibility(
        graph, origins, hospitals, mapping
    )

    disrupted = graph.copy()

    disrupted.remove_edges_from([
        (1, 2, 0),
        (1, 2, 1),
        (5, 3, 0),
    ])

    simulation = evaluate_accessibility(
        disrupted, origins, hospitals, mapping
    )

    result = compare_accessibility(
        baseline, simulation
    ).iloc[0]

    assert result["baseline_reachable_nodes"] == 3
    assert result["simulation_reachable_nodes"] == 2

    assert result["simulation_reachability_pct"] == (
        pytest.approx(50)
    )

    assert result["reachability_loss_pp"] == pytest.approx(25)
    assert result["newly_isolated_nodes"] == 1

    assert result["newly_isolated_pct"] == (
        pytest.approx(100 / 3)
    )

    assert result["mean_added_distance_km"] == pytest.approx(0.1)

    assert result["mean_relative_increase_pct"] == (
        pytest.approx(50)
    )

    assert result["detour_incidence_pct"] == pytest.approx(50)

    assert result["hospital_reassignment_pct"] == (
        pytest.approx(50)
    )

    assert result["newly_reachable_nodes"] == 0
    assert result["improved_distance_nodes"] == 0


def test_complete_isolation(sample_network):
    graph, origins, hospitals, mapping = sample_network

    baseline = evaluate_accessibility(
        graph, origins, hospitals, mapping
    )

    disrupted = graph.copy()

    disrupted.remove_edges_from(
        list(disrupted.edges(keys=True))
    )

    simulation = evaluate_accessibility(
        disrupted, origins, hospitals, mapping
    )

    result = compare_accessibility(
        baseline, simulation
    ).iloc[0]

    assert result["simulation_reachability_pct"] == 0
    assert result["newly_isolated_pct"] == 100
    assert result["paired_reachable_nodes"] == 0
    assert pd.isna(result["mean_added_distance_km"])


def test_zero_baseline_distance(sample_network):
    graph, _, hospitals, mapping = sample_network

    origins = pd.DataFrame({
        "barangay": ["C"],
        "origin_node": [3],
    })

    baseline = evaluate_accessibility(
        graph, origins, hospitals, mapping
    )

    result = compare_accessibility(
        baseline, baseline
    ).iloc[0]

    assert result["mean_added_distance_km"] == 0
    assert result["relative_increase_valid_nodes"] == 0
    assert pd.isna(result["mean_relative_increase_pct"])


def test_origin_mismatch(sample_network):
    baseline = evaluate_accessibility(*sample_network)

    with pytest.raises(ValueError):
        compare_accessibility(
            baseline, baseline.iloc[:-1]
        )


def test_directed_routing(sample_network):
    graph, _, _, mapping = sample_network

    origins = pd.DataFrame({
        "barangay": ["C"],
        "origin_node": [3],
    })

    hospitals = pd.DataFrame({
        "hospital": ["Test Hospital"],
        "hospital_node": [1],
    })

    results = evaluate_accessibility(
        graph, origins, hospitals, mapping
    )

    assert not results.iloc[0]["reachable"]


def test_hospital_tie():
    graph = nx.MultiDiGraph()

    graph.add_edge(1, 2, key=0, length=100)
    graph.add_edge(1, 3, key=0, length=100)

    origins = pd.DataFrame({
        "barangay": ["A"],
        "origin_node": [1],
    })

    hospitals = pd.DataFrame({
        "hospital": ["Hospital B", "Hospital A"],
        "hospital_node": [2, 3],
    })

    mapping = {
        (1, 2, 0): {"A"},
        (1, 3, 0): {"A"},
    }

    result = evaluate_accessibility(
        graph, origins, hospitals, mapping
    ).iloc[0]

    assert result["nearest_hospital"] == "Hospital A"


def test_multiple_hospital_entrances():
    """Validate routing to alternative existing hospital entrances."""
    graph = nx.MultiDiGraph()

    origin = '["1","P"]'
    entrance_a = '["__anchor__a","P"]'
    entrance_b = '["__anchor__b","P"]'

    graph.add_edge(
        origin,
        entrance_a,
        key="road_a",
        length=100,
    )

    graph.add_edge(
        origin,
        entrance_b,
        key="road_b",
        length=150,
    )

    origins = pd.DataFrame({
        "barangay": ["A"],
        "origin_node": [origin],
    })

    hospitals = pd.DataFrame({
        "hospital": ["Hospital A", "Hospital A"],
        "hospital_node": [entrance_a, entrance_b],
    })

    mapping = {
        (origin, entrance_a, "road_a"): {"A"},
        (origin, entrance_b, "road_b"): {"A"},
    }

    baseline = evaluate_accessibility(
        graph,
        origins,
        hospitals,
        mapping,
    )

    baseline_row = baseline.iloc[0].to_dict()

    assert baseline_row["hospital_node"] == entrance_a
    assert baseline_row["distance_m"] == pytest.approx(100)

    # Disrupt the road serving the nearest entrance.
    disrupted = graph.copy()

    disrupted.remove_edge(
        origin,
        entrance_a,
        key="road_a",
    )

    simulation = evaluate_accessibility(
        disrupted,
        origins,
        hospitals,
        mapping,
    )

    simulation_row = simulation.iloc[0].to_dict()

    assert simulation_row["hospital_node"] == entrance_b
    assert simulation_row["distance_m"] == pytest.approx(150)
    assert simulation_row["nearest_hospital"] == "Hospital A"

    result = compare_accessibility(
        baseline,
        simulation,
    ).iloc[0].to_dict()

    assert result["newly_isolated_nodes"] == 0
    assert result["reachability_loss_pp"] == 0
    assert result["hospital_reassignment_pct"] == 0
    assert result["entrance_reassignment_nodes"] == 1
    assert result["entrance_reassignment_pct"] == 100
    assert result["mean_added_distance_km"] == pytest.approx(0.05)
    assert result["mean_relative_increase_pct"] == pytest.approx(50)


def test_external_origin_barangay_not_physically_traversed():
    graph = nx.MultiDiGraph()
    graph.add_edge(1, 2, key=0, length=100)
    origins = pd.DataFrame({"barangay": ["A"], "origin_node": [1]})
    hospitals = pd.DataFrame({"hospital": ["Hospital B"], "hospital_node": [2]})
    mapping = {(1, 2, 0): {"B", "C"}}
    results = evaluate_accessibility(graph, origins, hospitals, mapping)
    row = results.iloc[0]
    assert row["barangay"] == "A"
    assert row["reachable"]
    assert row["distance_m"] == pytest.approx(100)
    assert row["barangay_count"] == 2
    assert row["other_barangay_count"] == 2
    assert json.loads(row["barangays_traversed"]) == ["B", "C"]
    summary = summarize_accessibility(results, ["A"]).iloc[0]
    assert summary["mean_barangays_traversed"] == 2
    assert summary["representative_route_barangays"] == 2


def test_zero_edge_route_traverses_no_barangay():
    graph = nx.MultiDiGraph()
    graph.add_node(1)
    origins = pd.DataFrame({"barangay": ["A"], "origin_node": [1]})
    hospitals = pd.DataFrame({"hospital": ["Hospital A"], "hospital_node": [1]})
    row = evaluate_accessibility(graph, origins, hospitals, {}).iloc[0]
    assert row["reachable"]
    assert row["distance_m"] == 0
    assert row["route_edge_count"] == 0
    assert row["barangay_count"] == 0
    assert row["other_barangay_count"] == 0
    assert json.loads(row["barangays_traversed"]) == []


def test_route_can_enter_assigned_origin_barangay_after_departure():
    graph = nx.MultiDiGraph()
    graph.add_edge(1, 2, key=0, length=100)
    graph.add_edge(2, 3, key=0, length=100)
    origins = pd.DataFrame({"barangay": ["A"], "origin_node": [1]})
    hospitals = pd.DataFrame({"hospital": ["Hospital C"], "hospital_node": [3]})
    mapping = {(1, 2, 0): {"B"}, (2, 3, 0): {"A", "C"}}
    row = evaluate_accessibility(graph, origins, hospitals, mapping).iloc[0]
    assert row["barangay_count"] == 3
    assert row["other_barangay_count"] == 2
    assert json.loads(row["barangays_traversed"]) == ["A", "B", "C"]
