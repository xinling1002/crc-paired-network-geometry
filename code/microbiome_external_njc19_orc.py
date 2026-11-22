#!/usr/bin/env python
"""Patient-level ORCO on an external, fixed NJC19 microbial metabolic graph.

Protocol: notes/microbiome_external_idopnet_orc_protocol.md
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import networkx as nx
import numpy as np
import ot
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import microbiome_curvature_analysis as mca  # noqa: E402
import microbiome_orc_analysis as moa  # noqa: E402
from patient_level_curvature import fit_linear_stats  # noqa: E402


SEED = 20260910
SUPPORT_THRESHOLD = 4
VARIANTS = (
    ("orco_alpha0", "orco", 0.0),
    ("orco_alpha0_5", "orco", 0.5),
    ("hop_alpha0", "hop", 0.0),
)
DEFAULT_OUTPUT = ROOT / "results" / "microbiome_external_idopnet_curvature" / "external_njc19_orc"
NJC_ROOT = ROOT / "references" / "microbiome_njc19" / "NJC19_network_data_and_code"
TAXONOMY_MAP = ROOT / "results" / "microbiome_curvature_nhsii" / "taxonomy_mapping.csv"
PROTOCOL = ROOT / "notes" / "microbiome_external_idopnet_orc_protocol.md"


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_wide_gzip(
    path: Path,
    data: mca.CohortData,
    labels: Sequence[str],
    values: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Run", "SampleName", "Study_condition", "fold", *labels])
        for i in range(len(data.samples)):
            writer.writerow(
                [data.runs[i], data.samples[i], data.condition[i], data.fold[i], *values[i]]
            )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def norm_taxid(value: object) -> str:
    text = str(value or "").strip()
    return text[:-2] if text.endswith(".0") else text


def filtered_species(data: mca.CohortData) -> tuple[set[str], np.ndarray, np.ndarray]:
    primary = np.isin(data.condition, ["Control", "Adenoma"])
    counts = data.species_counts[primary]
    relative = counts / np.maximum(np.sum(counts, axis=1, keepdims=True), 1)
    mean_ra = np.mean(relative, axis=0)
    prevalence = np.mean(counts > 0, axis=0)
    keep = (mean_ra > 1e-5) & (prevalence >= 0.30)
    return {data.species[i] for i in np.flatnonzero(keep)}, mean_ra, prevalence


def build_topology(data: mca.CohortData) -> dict[str, object]:
    eligible, mean_ra, prevalence = filtered_species(data)
    with TAXONOMY_MAP.open(encoding="utf-8-sig", newline="") as stream:
        taxonomy_rows = list(csv.DictReader(stream))
    taxonomy_by_species = {row["species"]: row for row in taxonomy_rows}
    with (NJC_ROOT / "NJC19_organism.json").open(encoding="utf-8") as stream:
        organisms = json.load(stream)
    with (NJC_ROOT / "NJC19_network.json").open(encoding="utf-8") as stream:
        network = json.load(stream)

    njc_name_by_taxid = {
        norm_taxid(row.get("NCBI Taxonomy ID")): name
        for name, row in organisms.items()
        if norm_taxid(row.get("NCBI Taxonomy ID"))
    }
    local_by_njc: dict[str, str] = {}
    taxid_by_local: dict[str, str] = {}
    for species in eligible:
        row = taxonomy_by_species.get(species)
        taxid = norm_taxid(row.get("species_taxid") if row else "")
        if taxid in njc_name_by_taxid:
            local_by_njc[njc_name_by_taxid[taxid]] = species
            taxid_by_local[species] = taxid

    producers: dict[str, set[str]] = defaultdict(set)
    consumers: dict[str, set[str]] = defaultdict(set)
    evidence_refs: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    activity_counts: Counter[str] = Counter()
    for row in network.values():
        njc_species = row["Species"]
        activity = row["Metabolic activity"]
        if njc_species not in local_by_njc or "(-)" in activity:
            continue
        species = local_by_njc[njc_species]
        compound = row["Small-molecule metabolite or macromolecule"]
        references = {str(value) for value in row.get("Ref. #", [])}
        activity_counts[activity] += 1
        if "Production" in activity:
            producers[compound].add(species)
            evidence_refs[(species, compound, "production")].update(references)
        if "Consumption" in activity:
            consumers[compound].add(species)
            evidence_refs[(species, compound, "consumption")].update(references)

    directed_support: dict[tuple[str, str], set[str]] = defaultdict(set)
    directed_refs: dict[tuple[str, str], set[str]] = defaultdict(set)
    for compound in sorted(set(producers) & set(consumers)):
        for source in producers[compound]:
            for target in consumers[compound]:
                if source == target:
                    continue
                directed_support[(source, target)].add(compound)
                directed_refs[(source, target)].update(
                    evidence_refs[(source, compound, "production")]
                    | evidence_refs[(target, compound, "consumption")]
                )

    undirected_support: dict[tuple[str, str], set[str]] = defaultdict(set)
    undirected_refs: dict[tuple[str, str], set[str]] = defaultdict(set)
    for (source, target), compounds in directed_support.items():
        edge = tuple(sorted((source, target)))
        undirected_support[edge].update(compounds)
        undirected_refs[edge].update(directed_refs[(source, target)])

    all_matched = sorted(local_by_njc.values())
    threshold_rows: list[dict[str, object]] = []
    graphs: dict[int, nx.Graph] = {}
    for threshold in range(1, 8):
        graph = nx.Graph()
        graph.add_nodes_from(all_matched)
        graph.add_edges_from(
            edge for edge, support in undirected_support.items() if len(support) >= threshold
        )
        graphs[threshold] = graph
        component_sizes = sorted(
            (len(component) for component in nx.connected_components(graph)), reverse=True
        )
        degrees = np.asarray([degree for _, degree in graph.degree()], dtype=int)
        threshold_rows.append(
            {
                "minimum_distinct_metabolic_channels": threshold,
                "matched_nodes_before_LCC": len(all_matched),
                "edges_before_LCC": graph.number_of_edges(),
                "components": len(component_sizes),
                "largest_component_nodes": component_sizes[0],
                "largest_component_fraction_of_matched": component_sizes[0] / len(all_matched),
                "isolates": int(np.sum(degrees == 0)),
                "median_degree_all_matched": float(np.median(degrees)),
                "maximum_degree_all_matched": int(np.max(degrees)),
            }
        )

    graph_all = graphs[SUPPORT_THRESHOLD]
    component = max(nx.connected_components(graph_all), key=len)
    graph = graph_all.subgraph(component).copy()
    nodes = sorted(graph.nodes())
    edges = sorted(tuple(sorted(edge)) for edge in graph.edges())
    position = {name: i for i, name in enumerate(nodes)}
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=bool)
    edge_indices: list[tuple[int, int]] = []
    edge_rows: list[dict[str, object]] = []
    for source, target in edges:
        left, right = position[source], position[target]
        adjacency[left, right] = adjacency[right, left] = True
        edge_indices.append((left, right))
        forward = directed_support.get((source, target), set())
        reverse = directed_support.get((target, source), set())
        support = undirected_support[(source, target)]
        edge_rows.append(
            {
                "source": source,
                "target": target,
                "source_taxid": taxid_by_local[source],
                "target_taxid": taxid_by_local[target],
                "distinct_metabolic_channels": len(support),
                "source_to_target_channels": len(forward),
                "target_to_source_channels": len(reverse),
                "bidirectional": int(bool(forward) and bool(reverse)),
                "compounds": " | ".join(sorted(support)),
                "NJC19_reference_numbers": "|".join(sorted(undirected_refs[(source, target)])),
            }
        )

    feature_position = {name: i for i, name in enumerate(data.species)}
    global_indices = np.asarray([feature_position[name] for name in nodes], dtype=int)
    node_rows: list[dict[str, object]] = []
    for species in data.species:
        i = feature_position[species]
        row = taxonomy_by_species.get(species, {})
        taxid = norm_taxid(row.get("species_taxid"))
        njc_name = njc_name_by_taxid.get(taxid, "")
        node_rows.append(
            {
                "species": species,
                "species_taxid": taxid,
                "mean_relative_abundance_primary_883": float(mean_ra[i]),
                "prevalence_primary_883": float(prevalence[i]),
                "passes_abundance_filter": int(species in eligible),
                "exact_NJC19_taxid_match": int(species in taxid_by_local),
                "NJC19_species_name": njc_name,
                "included_primary_LCC": int(species in component),
                "degree_primary": int(graph.degree(species)) if species in component else 0,
            }
        )

    return {
        "nodes": nodes,
        "edges": edges,
        "adjacency": adjacency,
        "edge_indices": edge_indices,
        "edge_rows": edge_rows,
        "node_rows": node_rows,
        "threshold_rows": threshold_rows,
        "global_indices": global_indices,
        "eligible_count": len(eligible),
        "matched_count": len(all_matched),
        "activity_counts": dict(activity_counts),
        "directed_edge_count": len(directed_support),
    }


def make_references(
    data: mca.CohortData, nodes: Sequence[str], global_indices: np.ndarray
) -> dict[str, mca.ReferenceNetwork]:
    values = mca.clr(data.species_counts[:, global_indices])
    references: dict[str, mca.ReferenceNetwork] = {}
    for fold in ("A", "B"):
        training = (data.condition == "Control") & (data.fold == fold)
        center, scale = mca.robust_center_scale(values[training])
        references[fold] = mca.ReferenceNetwork(
            level="species",
            fold=fold,
            feature_names=list(nodes),
            feature_global_indices=global_indices,
            clr_center=center,
            clr_scale=scale,
            edge_values={},
            prevalence_threshold=0.30,
            mean_ra_threshold=1e-5,
            ridge=float("nan"),
            mutual_k=0,
            min_abs_partial=float("nan"),
        )
    return references


def exact_orc_pot(
    adjacency: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    geodesic: np.ndarray,
    edge_indices: Sequence[tuple[int, int]],
) -> np.ndarray:
    measures = [moa.local_measure(i, adjacency, weights, alpha) for i in range(len(weights))]
    output = np.empty(len(edge_indices), dtype=float)
    for edge_index, (left, right) in enumerate(edge_indices):
        ls, lm = measures[left]
        rs, rm = measures[right]
        costs = np.ascontiguousarray(geodesic[np.ix_(ls, rs)], dtype=np.float64)
        wasserstein = float(
            ot.emd2(
                np.ascontiguousarray(lm / np.sum(lm), dtype=np.float64),
                np.ascontiguousarray(rm / np.sum(rm), dtype=np.float64),
                costs,
                numItermax=100000,
            )
        )
        output[edge_index] = 1.0 - wasserstein / float(geodesic[left, right])
    if not np.all(np.isfinite(output)):
        raise ValueError("Non-finite ORC")
    return output


def node_curvature(
    edge_values: np.ndarray,
    edge_indices: Sequence[tuple[int, int]],
    node_count: int,
) -> np.ndarray:
    total = np.zeros(node_count, dtype=float)
    degree = np.zeros(node_count, dtype=float)
    for value, (left, right) in zip(edge_values, edge_indices):
        total[left] += value
        total[right] += value
        degree[left] += 1
        degree[right] += 1
    return total / degree


def compute_reference(
    data: mca.CohortData,
    reference: mca.ReferenceNetwork,
    adjacency: np.ndarray,
    edge_indices: Sequence[tuple[int, int]],
) -> dict[str, object]:
    node_z = mca.sample_node_z(data, reference)
    n_samples, n_edges = len(data.samples), len(edge_indices)
    raw_edges = {name: np.empty((n_samples, n_edges)) for name, _, _ in VARIANTS}
    raw_nodes = {
        name: np.empty((n_samples, adjacency.shape[0])) for name, _, _ in VARIANTS
    }
    raw_global = {name: np.empty(n_samples) for name, _, _ in VARIANTS}
    hop_lengths, hop_geodesic = moa.sample_metric(
        adjacency, np.ones(adjacency.shape[0]), "hop"
    )
    for i in range(n_samples):
        weights = np.exp(np.clip(node_z[i], -3.0, 3.0))
        orco_lengths, orco_geodesic = moa.sample_metric(adjacency, weights, "orco")
        for name, mode, alpha in VARIANTS:
            geodesic = orco_geodesic if mode == "orco" else hop_geodesic
            edge_curvature = exact_orc_pot(
                adjacency, weights, alpha, geodesic, edge_indices
            )
            raw_edges[name][i] = edge_curvature
            raw_nodes[name][i] = node_curvature(
                edge_curvature, edge_indices, adjacency.shape[0]
            )
            raw_global[name][i] = float(np.mean(edge_curvature))
        if (i + 1) % 50 == 0 or i + 1 == n_samples:
            print(f"reference {reference.fold}: {i + 1}/{n_samples}", flush=True)
    endpoints = np.asarray(edge_indices, dtype=int)
    endpoint_z = 0.5 * (node_z[:, endpoints[:, 0]] + node_z[:, endpoints[:, 1]])
    return {
        "node_z": node_z,
        "raw_edges": raw_edges,
        "raw_nodes": raw_nodes,
        "raw_global": raw_global,
        "endpoint_z": endpoint_z,
    }


def robust_standardize(values: np.ndarray, training: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center, scale = mca.robust_center_scale(values[training], axis=0)
    standard = np.std(values[training], axis=0, ddof=1)
    informative = (np.isfinite(scale) & (scale > 1e-8)) | (
        np.isfinite(standard) & (standard > 1e-8)
    )
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, standard)
    scale = np.where(informative, scale, 1.0)
    return (values - center) / scale, informative


def pool_crossfit(
    data: mca.CohortData, calculations: dict[str, dict[str, object]]
) -> dict[str, object]:
    n = len(data.samples)
    edge_count = next(iter(calculations.values()))["raw_edges"]["orco_alpha0"].shape[1]
    node_count = next(iter(calculations.values()))["raw_nodes"]["orco_alpha0"].shape[1]
    pooled: dict[str, object] = {
        "edges": {name: np.full((n, edge_count), np.nan) for name, _, _ in VARIANTS},
        "nodes": {name: np.full((n, node_count), np.nan) for name, _, _ in VARIANTS},
        "global": {name: np.full(n, np.nan) for name, _, _ in VARIANTS},
        "raw_global": {name: np.full(n, np.nan) for name, _, _ in VARIANTS},
        "node_z": np.full((n, node_count), np.nan),
        "endpoint_z": np.full((n, edge_count), np.nan),
        "informative_edges": {},
        "informative_nodes": {},
    }
    standardized: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for fold, calc in calculations.items():
        training = np.flatnonzero((data.condition == "Control") & (data.fold == fold))
        standardized[fold] = {"edges": {}, "nodes": {}, "global": {}}
        for name, _, _ in VARIANTS:
            edge_z, edge_ok = robust_standardize(calc["raw_edges"][name], training)
            node_z, node_ok = robust_standardize(calc["raw_nodes"][name], training)
            global_z, _ = robust_standardize(calc["raw_global"][name], training)
            standardized[fold]["edges"][name] = edge_z
            standardized[fold]["nodes"][name] = node_z
            standardized[fold]["global"][name] = global_z
            pooled["informative_edges"].setdefault(name, edge_ok.copy())
            pooled["informative_edges"][name] &= edge_ok
            pooled["informative_nodes"].setdefault(name, node_ok.copy())
            pooled["informative_nodes"][name] &= node_ok

    for sample_fold, reference_fold in (("A", "B"), ("B", "A")):
        positions = np.flatnonzero(
            np.isin(data.condition, ["Control", "Adenoma"]) & (data.fold == sample_fold)
        )
        calc = calculations[reference_fold]
        for name, _, _ in VARIANTS:
            pooled["edges"][name][positions] = standardized[reference_fold]["edges"][name][positions]
            pooled["nodes"][name][positions] = standardized[reference_fold]["nodes"][name][positions]
            pooled["global"][name][positions] = standardized[reference_fold]["global"][name][positions]
            pooled["raw_global"][name][positions] = calc["raw_global"][name][positions]
        pooled["node_z"][positions] = calc["node_z"][positions]
        pooled["endpoint_z"][positions] = calc["endpoint_z"][positions]

    crc = np.flatnonzero(data.condition == "CRC")
    for name, _, _ in VARIANTS:
        pooled["edges"][name][crc] = 0.5 * (
            standardized["A"]["edges"][name][crc]
            + standardized["B"]["edges"][name][crc]
        )
        pooled["nodes"][name][crc] = 0.5 * (
            standardized["A"]["nodes"][name][crc]
            + standardized["B"]["nodes"][name][crc]
        )
        pooled["global"][name][crc] = 0.5 * (
            standardized["A"]["global"][name][crc]
            + standardized["B"]["global"][name][crc]
        )
        pooled["raw_global"][name][crc] = 0.5 * (
            calculations["A"]["raw_global"][name][crc]
            + calculations["B"]["raw_global"][name][crc]
        )
    pooled["node_z"][crc] = 0.5 * (
        calculations["A"]["node_z"][crc] + calculations["B"]["node_z"][crc]
    )
    pooled["endpoint_z"][crc] = 0.5 * (
        calculations["A"]["endpoint_z"][crc]
        + calculations["B"]["endpoint_z"][crc]
    )
    for name, _, _ in VARIANTS:
        pooled["edges"][name][:, ~pooled["informative_edges"][name]] = 0.0
        pooled["nodes"][name][:, ~pooled["informative_nodes"][name]] = 0.0
    return pooled


def endpoint_audit(
    data: mca.CohortData,
    positions: np.ndarray,
    labels: Sequence[str],
    edge_rows: Sequence[dict[str, object]],
    curvature: np.ndarray,
    endpoint_z: np.ndarray,
    primary_result_rows: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    full_base, _, _ = mca.make_design(data, positions)
    result_by_feature = {row["feature"]: row for row in primary_result_rows}
    output: list[dict[str, object]] = []
    for i, (label, evidence) in enumerate(zip(labels, edge_rows)):
        y = curvature[positions, i]
        endpoint = endpoint_z[positions, i]
        stats = fit_linear_stats(y, np.column_stack([full_base, endpoint]))
        t_hc3 = float(stats.beta[0] / stats.se_hc3[0]) if stats.se_hc3[0] > 0 else 0.0
        p_hc3 = float(2.0 * student_t.sf(abs(t_hc3), stats.dof))
        base = result_by_feature[label]
        output.append(
            {
                "edge": label,
                "source": evidence["source"],
                "target": evidence["target"],
                "edge_beta": base["beta_adenoma_adjusted"],
                "edge_p_Freedman_Lane": base["p_Freedman_Lane"],
                "edge_q_BH": base["q_BH_family"],
                "edge_p_maxT_FWER": base["p_maxT_FWER"],
                "curvature_endpoint_correlation": float(np.corrcoef(y, endpoint)[0, 1]),
                "incremental_beta_controlling_endpoint": float(stats.beta[0]),
                "incremental_se_HC3": float(stats.se_hc3[0]),
                "incremental_ci95_low": float(stats.ci_low[0]),
                "incremental_ci95_high": float(stats.ci_high[0]),
                "incremental_p_HC3_nominal_postselection": p_hc3,
            }
        )
    output.sort(key=lambda row: float(row["edge_p_Freedman_Lane"]))
    return output


def descriptive_rows(data: mca.CohortData, pooled: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, _, _ in VARIANTS:
        for group in ("Control", "Adenoma", "CRC"):
            values = pooled["global"][name][data.condition == group]
            rows.append(
                {
                    "definition": name,
                    "group": group,
                    "n": len(values),
                    "mean_z": float(np.mean(values)),
                    "sd_z": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                    "median_z": float(np.median(values)),
                    "q25_z": float(np.quantile(values, 0.25)),
                    "q75_z": float(np.quantile(values, 0.75)),
                }
            )
    return rows


def sample_rows(data: mca.CohortData, pooled: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i in range(len(data.samples)):
        row: dict[str, object] = {
            "Run": data.runs[i],
            "SampleName": data.samples[i],
            "Study_condition": data.condition[i],
            "fold": data.fold[i],
            "Age": float(data.age[i]),
            "BMI": float(data.bmi[i]),
            "reference_used": "A+B average" if data.condition[i] == "CRC" else ("B" if data.fold[i] == "A" else "A"),
        }
        for name, _, _ in VARIANTS:
            row[f"mean_{name}_z"] = float(pooled["global"][name][i])
            row[f"mean_{name}_raw"] = float(pooled["raw_global"][name][i])
        rows.append(row)
    return rows


def self_test() -> None:
    triangle = np.ones((3, 3), dtype=bool) ^ np.eye(3, dtype=bool)
    edges = [(0, 1), (0, 2), (1, 2)]
    _, geodesic = moa.sample_metric(triangle, np.ones(3), "orco")
    curvature = exact_orc_pot(triangle, np.ones(3), 0.0, geodesic, edges)
    if not np.allclose(curvature, 0.5):
        raise AssertionError(curvature)


def run(data_root: Path, output: Path, permutations_count: int) -> None:
    started = time.time()
    output.mkdir(parents=True, exist_ok=True)
    self_test()
    data, input_qc = mca.load_data(data_root, SEED)
    topology = build_topology(data)
    write_csv(output / "input_qc.csv", input_qc)
    write_csv(output / "node_mapping_and_filter_audit.csv", topology["node_rows"])
    write_csv(output / "topology_threshold_sensitivity.csv", topology["threshold_rows"])
    write_csv(output / "fixed_topology_edges.csv", topology["edge_rows"])

    references = make_references(data, topology["nodes"], topology["global_indices"])
    calculations = {
        fold: compute_reference(
            data, reference, topology["adjacency"], topology["edge_indices"]
        )
        for fold, reference in references.items()
    }
    pooled = pool_crossfit(data, calculations)
    positions = mca.analysis_indices(data)
    permutations = mca.make_permutations(data, positions, permutations_count, SEED + 1701)
    variant_names = [name for name, _, _ in VARIANTS]
    global_values = np.column_stack([pooled["global"][name] for name in variant_names])
    global_tests = mca.test_matrix(data, positions, global_values, permutations)
    global_rows = mca.result_rows(global_tests, variant_names)
    write_csv(output / "global_definition_tests.csv", global_rows)
    write_csv(output / "group_descriptives_including_crc.csv", descriptive_rows(data, pooled))
    write_csv(output / "sample_global_curvature.csv", sample_rows(data, pooled))

    labels = [f"{row['source']} -- {row['target']}" for row in topology["edge_rows"]]
    edge_extras = [
        {
            "source": row["source"],
            "target": row["target"],
            "distinct_metabolic_channels": row["distinct_metabolic_channels"],
            "bidirectional": row["bidirectional"],
            "compounds": row["compounds"],
        }
        for row in topology["edge_rows"]
    ]
    edge_results_by_variant: dict[str, list[dict[str, object]]] = {}
    for name, mode, alpha in VARIANTS:
        tests = mca.test_matrix(data, positions, pooled["edges"][name], permutations)
        extras = [
            {
                **row,
                "distance_mode": mode,
                "alpha": alpha,
                "informative_both_references": int(pooled["informative_edges"][name][i]),
            }
            for i, row in enumerate(edge_extras)
        ]
        rows = mca.result_rows(tests, labels, extras)
        edge_results_by_variant[name] = rows
        write_csv(output / name / "edge_tests.csv", rows)

    primary_edges = edge_results_by_variant["orco_alpha0"]
    endpoint_rows = endpoint_audit(
        data,
        positions,
        labels,
        topology["edge_rows"],
        pooled["edges"]["orco_alpha0"],
        pooled["endpoint_z"],
        primary_edges,
    )
    write_csv(output / "orco_alpha0" / "edge_endpoint_abundance_audit.csv", endpoint_rows)

    node_tests = mca.test_matrix(
        data, positions, pooled["nodes"]["orco_alpha0"], permutations
    )
    node_extras = [
        {
            "species": name,
            "degree_fixed_topology": int(np.sum(topology["adjacency"][i])),
            "informative_both_references": int(pooled["informative_nodes"]["orco_alpha0"][i]),
        }
        for i, name in enumerate(topology["nodes"])
    ]
    node_rows = mca.result_rows(node_tests, topology["nodes"], node_extras)
    write_csv(output / "orco_alpha0" / "node_incident_curvature_tests.csv", node_rows)

    abundance_tests = mca.test_matrix(data, positions, pooled["node_z"], permutations)
    abundance_rows = mca.result_rows(
        abundance_tests,
        topology["nodes"],
        [{"species": name} for name in topology["nodes"]],
    )
    write_csv(output / "node_clr_abundance_tests.csv", abundance_rows)
    write_wide_gzip(
        output / "orco_alpha0" / "sample_edge_curvature_z.csv.gz",
        data,
        labels,
        pooled["edges"]["orco_alpha0"],
    )
    write_wide_gzip(
        output / "orco_alpha0" / "sample_node_curvature_z.csv.gz",
        data,
        topology["nodes"],
        pooled["nodes"]["orco_alpha0"],
    )

    manifest = {
        "analysis": "external fixed NJC19 species graph plus sample abundance ORCO",
        "seed": SEED,
        "permutations": permutations_count,
        "primary_comparison": "Adenoma vs Control",
        "CRC_role": "descriptive only",
        "species_filter_count_current_files": topology["eligible_count"],
        "species_filter_count_reported_2026_idopNetwork_paper": 630,
        "exact_NJC19_taxid_matches": topology["matched_count"],
        "minimum_distinct_metabolic_channels": SUPPORT_THRESHOLD,
        "primary_nodes_LCC": len(topology["nodes"]),
        "primary_edges": len(topology["edges"]),
        "directed_edges_before_symmetrization_all_supports": topology["directed_edge_count"],
        "NJC19_positive_activity_counts_on_matched_nodes": topology["activity_counts"],
        "definitions": [
            {"name": name, "distance_mode": mode, "alpha": alpha}
            for name, mode, alpha in VARIANTS
        ],
        "hashes": {
            "abundance": data.abundance_hash,
            "sample_mapping": data.mapping_hash,
            "metadata": data.metadata_hash,
            "NJC19_network_json": sha256(NJC_ROOT / "NJC19_network.json"),
            "NJC19_organism_json": sha256(NJC_ROOT / "NJC19_organism.json"),
            "protocol": sha256(PROTOCOL),
            "analysis_code": sha256(Path(__file__)),
        },
        "elapsed_seconds": time.time() - started,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    global_primary = next(row for row in global_rows if row["feature"] == "orco_alpha0")
    q_edges = sum(float(row["q_BH_family"]) < 0.05 for row in primary_edges)
    fwer_edges = sum(float(row["p_maxT_FWER"]) < 0.05 for row in primary_edges)
    q_nodes = sum(float(row["q_BH_family"]) < 0.05 for row in node_rows)
    fwer_nodes = sum(float(row["p_maxT_FWER"]) < 0.05 for row in node_rows)
    top = primary_edges[:10]
    lines = [
        "# NJC19 外部固定网络 + NHSII 个体丰度 ORCO：结果摘要",
        "",
        "## 一句话结论",
        "",
        "本路线严格复刻了‘外部固定生物网络 + 每个样本赋权 + 患者级曲率’思想；统计结果必须以本文件生成的校正后结果为准。",
        "",
        "## 图与曲率",
        "",
        f"- 当前文件按预过滤得到 {topology['eligible_count']} 个菌；其中 {topology['matched_count']} 个精确映射到 NJC19。",
        f"- 至少 4 条代谢通道并取最大连通分量后：{len(topology['nodes'])} 个节点、{len(topology['edges'])} 条边，单一连通分量。",
        "- 主曲率：ORCO alpha=0；节点质量来自交叉拟合健康参考下的 CLR z 分数。",
        "",
        "## 主检验",
        "",
        f"- 全局平均曲率：beta={float(global_primary['beta_adenoma_adjusted']):.6g}，95% CI [{float(global_primary['ci95_low_HC3']):.6g}, {float(global_primary['ci95_high_HC3']):.6g}]，置换 p={float(global_primary['p_Freedman_Lane']):.6g}。",
        f"- {len(primary_edges)} 条边中：BH q<0.05 有 {q_edges} 条；maxT-FWER<0.05 有 {fwer_edges} 条。",
        f"- {len(node_rows)} 个节点中：BH q<0.05 有 {q_nodes} 个；maxT-FWER<0.05 有 {fwer_nodes} 个。",
        "",
        "## nominal 排名前 10 的边（仅用于候选排序，不能替代校正）",
        "",
        "|边|beta|p|BH q|maxT|",
        "|---|---:|---:|---:|---:|",
    ]
    for row in top:
        lines.append(
            f"|{row['feature']}|{float(row['beta_adenoma_adjusted']):.4g}|{float(row['p_Freedman_Lane']):.4g}|{float(row['q_BH_family']):.4g}|{float(row['p_maxT_FWER']):.4g}|"
        )
    lines += [
        "",
        "## 解释边界",
        "",
        "这是腺瘤相关微生物代谢网络几何的关联分析，不是宿主 RIF1--UBE2N 或 MMR 机制验证。曲率变化不自动等于稳定性、致癌作用或可治疗靶点。",
    ]
    (output / "RESULTS_SUMMARY_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--permutations", type=int, default=10000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.data_root.resolve(), args.output.resolve(), args.permutations)
