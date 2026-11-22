#!/usr/bin/env python
"""Paired hospital 16S ORCO on a fixed NJC19 metabolic topology.

Frozen protocol: notes/hospital_16s_network_curvature_protocol.md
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
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import networkx as nx
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from curvature_pilot import MinimalXlsxReader, augment_metadata  # noqa: E402
from feature_network_curvature import PatientPair, complete_pairs  # noqa: E402
import microbiome_external_njc19_orc as ext  # noqa: E402
import microbiome_orc_analysis as moa  # noqa: E402
from patient_level_curvature import (  # noqa: E402
    benjamini_hochberg,
    fit_linear_stats,
    freedman_lane,
    make_stratified_permutations,
)


SEED = 20260910
PERMUTATIONS = 10_000
SUPPORT_THRESHOLD = 4
VARIANTS = (
    ("orco_alpha0", "orco", 0.0),
    ("orco_alpha0_5", "orco", 0.5),
    ("hop_alpha0", "hop", 0.0),
)
DEFAULT_XLSX = ROOT / "SampleID_Group.xlsx"
DEFAULT_OUTPUT = ROOT / "results" / "hospital_16s_network_curvature" / "external_njc19"
NJC_ROOT = ROOT / "references" / "microbiome_njc19" / "NJC19_network_data_and_code"
PROTOCOL = ROOT / "notes" / "hospital_16s_network_curvature_protocol.md"


@dataclass
class Hospital16S:
    metadata: list[dict[str, str]]
    sample_ids: list[str]
    pairs: list[PatientPair]
    fold_by_patient: dict[str, str]
    raw_taxonomy: list[tuple[str, ...]]
    raw_counts: np.ndarray  # samples x raw taxonomy rows
    raw_total: np.ndarray


@dataclass
class FixedTopology:
    level: str
    all_features: list[str]
    all_counts: np.ndarray
    mean_relative_abundance: np.ndarray
    prevalence: np.ndarray
    eligible: set[str]
    exact_external: set[str]
    nodes: list[str]
    node_counts: np.ndarray
    adjacency: np.ndarray
    edge_indices: list[tuple[int, int]]
    edge_rows: list[dict[str, object]]
    node_rows: list[dict[str, object]]
    threshold_rows: list[dict[str, object]]
    activity_counts: dict[str, int]
    directed_edges_all_supports: int


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_wide_gzip(
    path: Path,
    pairs: Sequence[PatientPair],
    labels: Sequence[str],
    normal: np.ndarray,
    tumor: np.ndarray,
    fold_by_patient: dict[str, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["PatientID", "MMR", "Onset", "Tstage", "reference_fold", *labels])
        for i, pair in enumerate(pairs):
            base = [
                pair.patient_id,
                pair.mmr,
                "EO" if pair.patient_id.startswith("E") else "LO",
                pair.stratum.split("|", 1)[1],
                "B" if fold_by_patient[pair.patient_id] == "A" else "A",
            ]
            writer.writerow([*base, *normal[i], *tumor[i], *(tumor[i] - normal[i])])


def assign_patient_folds(pairs: Sequence[PatientPair]) -> dict[str, str]:
    groups: dict[tuple[str, str], list[PatientPair]] = defaultdict(list)
    for pair in pairs:
        onset = "EO" if pair.patient_id.startswith("E") else "LO"
        groups[(pair.mmr, onset)].append(pair)
    output: dict[str, str] = {}
    for key, current in sorted(groups.items()):
        ordered = sorted(
            current,
            key=lambda pair: hashlib.sha256(
                f"{SEED}|{key[0]}|{key[1]}|{pair.patient_id}".encode("utf-8")
            ).hexdigest(),
        )
        for i, pair in enumerate(ordered):
            output[pair.patient_id] = "A" if i % 2 == 0 else "B"
    return output


def load_hospital_16s(path: Path) -> Hospital16S:
    with MinimalXlsxReader(path) as reader:
        metadata = reader.read_metadata()
        augment_metadata(metadata)
        assay_ids, taxonomy, raw = reader.read_numeric_matrix("16S", 7)
    canonical = [row["Sample"] for row in metadata]
    assay_to_sample: dict[str, str] = {}
    for row in metadata:
        for value in (row["Sample"], row.get("16S_ID", "")):
            if value:
                if value in assay_to_sample and assay_to_sample[value] != row["Sample"]:
                    raise ValueError(f"Ambiguous 16S identifier: {value}")
                assay_to_sample[value] = row["Sample"]
    mapped = [assay_to_sample.get(value, "") for value in assay_ids]
    if "" in mapped or len(set(mapped)) != len(mapped) or set(mapped) != set(canonical):
        raise ValueError("16S columns do not map one-to-one to the 130 metadata samples")
    source_position = {name: i for i, name in enumerate(mapped)}
    order = [source_position[name] for name in canonical]
    counts = np.nan_to_num(raw[:, order].T.astype(np.float64), nan=0.0)
    counts[counts < 0] = 0.0
    pairs = complete_pairs(metadata)
    if len(pairs) != 64:
        raise AssertionError(f"Expected 64 complete hospital pairs, found {len(pairs)}")
    fold_by_patient = assign_patient_folds(pairs)
    return Hospital16S(
        metadata=metadata,
        sample_ids=canonical,
        pairs=pairs,
        fold_by_patient=fold_by_patient,
        raw_taxonomy=taxonomy,
        raw_counts=counts,
        raw_total=np.sum(counts, axis=1),
    )


def aggregate_taxa(data: Hospital16S, level: str) -> tuple[list[str], np.ndarray]:
    aggregated: dict[str, np.ndarray] = {}
    column = 5 if level == "genus" else 6
    unknown = "unknown genus" if level == "genus" else "unknown species"
    for taxonomy, counts in zip(data.raw_taxonomy, data.raw_counts.T, strict=True):
        name = taxonomy[column].strip()
        if not name or name.lower().startswith(unknown):
            continue
        if name in aggregated:
            aggregated[name] += counts
        else:
            aggregated[name] = counts.copy()
    names = sorted(aggregated)
    matrix = np.column_stack([aggregated[name] for name in names])
    return names, matrix


def njc_genus(species: str) -> str:
    words = species.strip().split()
    if not words:
        return ""
    if words[0] == "Candidatus" and len(words) >= 2:
        return " ".join(words[:2])
    return words[0]


def build_topology(data: Hospital16S, level: str) -> FixedTopology:
    features, counts = aggregate_taxa(data, level)
    relative = counts / np.maximum(data.raw_total[:, None], 1e-12)
    mean_ra = np.mean(relative, axis=0)
    prevalence = np.mean(counts > 0, axis=0)
    eligible = {
        name
        for name, mean, prev in zip(features, mean_ra, prevalence)
        if mean > 1e-5 and prev >= 0.10
    }

    organisms = json.loads((NJC_ROOT / "NJC19_organism.json").read_text(encoding="utf-8"))
    network = json.loads((NJC_ROOT / "NJC19_network.json").read_text(encoding="utf-8"))
    if level == "genus":
        external_name = {species: njc_genus(species) for species in organisms}
        exact_external = eligible & set(external_name.values())
    else:
        external_name = {species: species for species in organisms}
        exact_external = eligible & set(organisms)

    producers: dict[str, set[str]] = defaultdict(set)
    consumers: dict[str, set[str]] = defaultdict(set)
    evidence_refs: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    activity_counts: Counter[str] = Counter()
    for row in network.values():
        projected = external_name.get(row["Species"], "")
        activity = row["Metabolic activity"]
        if projected not in exact_external or "(-)" in activity:
            continue
        compound = row["Small-molecule metabolite or macromolecule"]
        references = {str(value) for value in row.get("Ref. #", [])}
        activity_counts[activity] += 1
        if "Production" in activity:
            producers[compound].add(projected)
            evidence_refs[(projected, compound, "production")].update(references)
        if "Consumption" in activity:
            consumers[compound].add(projected)
            evidence_refs[(projected, compound, "consumption")].update(references)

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

    threshold_rows: list[dict[str, object]] = []
    graphs: dict[int, nx.Graph] = {}
    for threshold in range(1, 8):
        graph = nx.Graph()
        graph.add_nodes_from(sorted(exact_external))
        graph.add_edges_from(
            edge for edge, compounds in undirected_support.items() if len(compounds) >= threshold
        )
        graphs[threshold] = graph
        components = sorted(
            (len(component) for component in nx.connected_components(graph)), reverse=True
        )
        largest = max(nx.connected_components(graph), key=len)
        lcc = graph.subgraph(largest)
        degrees = np.asarray([degree for _, degree in graph.degree()], dtype=int)
        threshold_rows.append(
            {
                "level": level,
                "minimum_distinct_metabolic_channels": threshold,
                "eligible_abundance_features": len(eligible),
                "exact_NJC19_matches": len(exact_external),
                "edges_before_LCC": graph.number_of_edges(),
                "components": len(components),
                "largest_component_nodes": lcc.number_of_nodes(),
                "largest_component_edges": lcc.number_of_edges(),
                "largest_component_density": nx.density(lcc),
                "isolates": int(np.sum(degrees == 0)),
            }
        )

    graph_all = graphs[SUPPORT_THRESHOLD]
    component = max(nx.connected_components(graph_all), key=len)
    graph = graph_all.subgraph(component).copy()
    nodes = sorted(graph)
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
                "distinct_metabolic_channels": len(support),
                "source_to_target_channels": len(forward),
                "target_to_source_channels": len(reverse),
                "bidirectional": int(bool(forward) and bool(reverse)),
                "compounds": " | ".join(sorted(support)),
                "NJC19_reference_numbers": "|".join(sorted(undirected_refs[(source, target)])),
            }
        )

    feature_position = {name: i for i, name in enumerate(features)}
    node_counts = counts[:, [feature_position[name] for name in nodes]]
    node_rows: list[dict[str, object]] = []
    for i, name in enumerate(features):
        node_rows.append(
            {
                "level": level,
                "feature": name,
                "mean_relative_abundance_all_130": float(mean_ra[i]),
                "prevalence_all_130": float(prevalence[i]),
                "passes_abundance_filter": int(name in eligible),
                "exact_NJC19_match": int(name in exact_external),
                "included_threshold4_LCC": int(name in component),
                "degree_threshold4_LCC": int(graph.degree(name)) if name in component else 0,
            }
        )
    return FixedTopology(
        level=level,
        all_features=features,
        all_counts=counts,
        mean_relative_abundance=mean_ra,
        prevalence=prevalence,
        eligible=eligible,
        exact_external=exact_external,
        nodes=nodes,
        node_counts=node_counts,
        adjacency=adjacency,
        edge_indices=edge_indices,
        edge_rows=edge_rows,
        node_rows=node_rows,
        threshold_rows=threshold_rows,
        activity_counts=dict(activity_counts),
        directed_edges_all_supports=len(directed_support),
    )


def robust_center_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - center[None, :]), axis=0)
    fallback = np.std(values, axis=0, ddof=1)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    return center, scale


def clr(values: np.ndarray) -> np.ndarray:
    logged = np.log(values + 0.5)
    return logged - np.mean(logged, axis=1, keepdims=True)


def crossfit_node_z(data: Hospital16S, topology: FixedTopology) -> np.ndarray:
    values = clr(topology.node_counts)
    output = np.full_like(values, np.nan)
    normal_by_fold: dict[str, list[int]] = defaultdict(list)
    patients_by_fold: dict[str, list[PatientPair]] = defaultdict(list)
    for pair in data.pairs:
        fold = data.fold_by_patient[pair.patient_id]
        normal_by_fold[fold].append(pair.normal_position)
        patients_by_fold[fold].append(pair)
    references = {
        fold: robust_center_scale(values[np.asarray(positions, dtype=int)])
        for fold, positions in normal_by_fold.items()
    }
    for fold, pairs in patients_by_fold.items():
        opposite = "B" if fold == "A" else "A"
        center, scale = references[opposite]
        for pair in pairs:
            for position in (pair.normal_position, pair.tumor_position):
                output[position] = (values[position] - center) / scale
    return output


def node_incident(edge_values: np.ndarray, edges: Sequence[tuple[int, int]], n_nodes: int) -> np.ndarray:
    output = np.zeros(n_nodes, dtype=float)
    degree = np.zeros(n_nodes, dtype=float)
    for value, (left, right) in zip(edge_values, edges, strict=True):
        output[left] += value
        output[right] += value
        degree[left] += 1
        degree[right] += 1
    return output / degree


def make_design(
    pairs: Sequence[PatientPair], fold_by_patient: dict[str, str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    mmr = np.asarray([pair.mmr == "dMMR" for pair in pairs], dtype=float)
    onset = np.asarray([pair.patient_id.startswith("E") for pair in pairs], dtype=float)
    stage = [pair.stratum.split("|", 1)[1] for pair in pairs]
    levels = sorted(set(stage))
    fold_b = np.asarray([fold_by_patient[pair.patient_id] == "B" for pair in pairs], dtype=float)
    columns = [np.ones(len(pairs)), mmr, onset]
    names = ["intercept", "dMMR", "EO"]
    for level in levels[1:]:
        columns.append(np.asarray([value == level for value in stage], dtype=float))
        names.append(f"Tstage_{level}")
    columns.append(fold_b)
    names.append("reference_fold_B")
    full = np.column_stack(columns)
    reduced = np.delete(full, 1, axis=1)
    strata = onset * 2 + fold_b
    return full, reduced, strata, names


def leave_one_out_beta(y: np.ndarray, design: np.ndarray) -> np.ndarray:
    if y.ndim == 1:
        y = y[:, None]
    output = np.empty((y.shape[0], y.shape[1]), dtype=float)
    for omitted in range(y.shape[0]):
        keep = np.arange(y.shape[0]) != omitted
        output[omitted] = fit_linear_stats(y[keep], design[keep]).beta
    return output


def family_tests(
    values: np.ndarray,
    pairs: Sequence[PatientPair],
    fold_by_patient: dict[str, str],
    permutations: np.ndarray,
) -> dict[str, np.ndarray | object]:
    full, reduced, _, _ = make_design(pairs, fold_by_patient)
    statistics = fit_linear_stats(values, full)
    p_value, max_t = freedman_lane(
        values, full, reduced, permutations, statistics.t_ols
    )
    loo = leave_one_out_beta(values, full)
    sign = np.sign(statistics.beta)
    stability = np.mean(np.sign(loo) == sign[None, :], axis=0)
    return {
        "statistics": statistics,
        "p": p_value,
        "q": benjamini_hochberg(p_value),
        "maxT": max_t,
        "loo_stability": stability,
        "loo_min": np.min(loo, axis=0),
        "loo_max": np.max(loo, axis=0),
    }


def result_rows(
    names: Sequence[tuple[str, str] | str],
    delta: np.ndarray,
    tests: dict[str, np.ndarray | object],
    pairs: Sequence[PatientPair],
    extra: Sequence[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    stats = tests["statistics"]
    d_mask = np.asarray([pair.mmr == "dMMR" for pair in pairs])
    p_mask = ~d_mask
    rows: list[dict[str, object]] = []
    for i, name in enumerate(names):
        row: dict[str, object] = {
            "feature": " -- ".join(name) if isinstance(name, tuple) else name,
            "n_dMMR": int(np.sum(d_mask)),
            "n_pMMR": int(np.sum(p_mask)),
            "mean_delta_dMMR": float(np.mean(delta[d_mask, i])),
            "mean_delta_pMMR": float(np.mean(delta[p_mask, i])),
            "beta_MMR_adjusted": float(stats.beta[i]),
            "se_HC3": float(stats.se_hc3[i]),
            "ci95_low_HC3": float(stats.ci_low[i]),
            "ci95_high_HC3": float(stats.ci_high[i]),
            "p_Freedman_Lane": float(tests["p"][i]),
            "q_BH_family": float(tests["q"][i]),
            "p_maxT_FWER": float(tests["maxT"][i]),
            "loo_beta_min": float(tests["loo_min"][i]),
            "loo_beta_max": float(tests["loo_max"][i]),
            "loo_sign_stability": float(tests["loo_stability"][i]),
        }
        if extra is not None:
            row.update(extra[i])
        rows.append(row)
    rows.sort(key=lambda row: float(row["p_Freedman_Lane"]))
    for rank, row in enumerate(rows, start=1):
        row["rank_p"] = rank
    return rows


def calculate_level(
    data: Hospital16S,
    topology: FixedTopology,
    output: Path,
    permutation_count: int,
) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "node_mapping_and_filter_audit.csv", topology.node_rows)
    write_csv(output / "topology_threshold_sensitivity.csv", topology.threshold_rows)
    write_csv(output / "fixed_topology_edges.csv", topology.edge_rows)
    write_csv(
        output / "patient_reference_folds.csv",
        [
            {
                "PatientID": pair.patient_id,
                "MMR": pair.mmr,
                "Onset": "EO" if pair.patient_id.startswith("E") else "LO",
                "Tstage": pair.stratum.split("|", 1)[1],
                "patient_fold": data.fold_by_patient[pair.patient_id],
                "reference_fold": "B" if data.fold_by_patient[pair.patient_id] == "A" else "A",
            }
            for pair in data.pairs
        ],
    )

    node_z = crossfit_node_z(data, topology)
    pair_count = len(data.pairs)
    edge_count = len(topology.edge_indices)
    node_count = len(topology.nodes)
    hop_geodesic = moa.sample_metric(topology.adjacency, np.ones(node_count), "hop")[1]
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for name, _, _ in VARIANTS:
        arrays[name] = {
            "normal_edge": np.empty((pair_count, edge_count)),
            "tumor_edge": np.empty((pair_count, edge_count)),
            "normal_node": np.empty((pair_count, node_count)),
            "tumor_node": np.empty((pair_count, node_count)),
            "normal_global": np.empty(pair_count),
            "tumor_global": np.empty(pair_count),
        }

    for i, pair in enumerate(data.pairs):
        for tissue, sample_position in (("normal", pair.normal_position), ("tumor", pair.tumor_position)):
            weights = np.exp(np.clip(node_z[sample_position], -3.0, 3.0))
            orco_geodesic = moa.sample_metric(topology.adjacency, weights, "orco")[1]
            for name, mode, alpha in VARIANTS:
                geodesic = orco_geodesic if mode == "orco" else hop_geodesic
                edge = ext.exact_orc_pot(
                    topology.adjacency,
                    weights,
                    alpha,
                    geodesic,
                    topology.edge_indices,
                )
                node = node_incident(edge, topology.edge_indices, node_count)
                arrays[name][f"{tissue}_edge"][i] = edge
                arrays[name][f"{tissue}_node"][i] = node
                arrays[name][f"{tissue}_global"][i] = np.mean(edge)
        if (i + 1) % 8 == 0 or i + 1 == pair_count:
            print(f"[{topology.level}] ORCO pairs {i + 1}/{pair_count}", flush=True)

    full, reduced, strata, design_names = make_design(data.pairs, data.fold_by_patient)
    permutation_index = make_stratified_permutations(
        strata, permutation_count, SEED + sum(topology.level.encode("utf-8"))
    )
    global_delta = np.column_stack(
        [arrays[name]["tumor_global"] - arrays[name]["normal_global"] for name, _, _ in VARIANTS]
    )
    global_tests = family_tests(
        global_delta, data.pairs, data.fold_by_patient, permutation_index
    )
    global_rows = result_rows(
        [name for name, _, _ in VARIANTS], global_delta, global_tests, data.pairs
    )
    for row in global_rows:
        row["design"] = "|".join(design_names)
    write_csv(output / "global_definition_tests.csv", global_rows)

    for name, mode, alpha in VARIANTS:
        variant_output = output / name
        variant_output.mkdir(exist_ok=True)
        edge_delta = arrays[name]["tumor_edge"] - arrays[name]["normal_edge"]
        node_delta = arrays[name]["tumor_node"] - arrays[name]["normal_node"]
        edge_tests = family_tests(
            edge_delta, data.pairs, data.fold_by_patient, permutation_index
        )
        node_tests = family_tests(
            node_delta, data.pairs, data.fold_by_patient, permutation_index
        )
        edge_extra = [
            {
                "source": row["source"],
                "target": row["target"],
                "distinct_metabolic_channels": row["distinct_metabolic_channels"],
                "bidirectional": row["bidirectional"],
                "compounds": row["compounds"],
                "distance_mode": mode,
                "alpha": alpha,
            }
            for row in topology.edge_rows
        ]
        edge_names = [(row["source"], row["target"]) for row in topology.edge_rows]
        write_csv(
            variant_output / "edge_tests.csv",
            result_rows(edge_names, edge_delta, edge_tests, data.pairs, edge_extra),
        )
        node_extra = [{"node": node, "distance_mode": mode, "alpha": alpha} for node in topology.nodes]
        write_csv(
            variant_output / "node_incident_curvature_tests.csv",
            result_rows(topology.nodes, node_delta, node_tests, data.pairs, node_extra),
        )
        patient_rows: list[dict[str, object]] = []
        for i, pair in enumerate(data.pairs):
            patient_rows.append(
                {
                    "PatientID": pair.patient_id,
                    "MMR": pair.mmr,
                    "Onset": "EO" if pair.patient_id.startswith("E") else "LO",
                    "Tstage": pair.stratum.split("|", 1)[1],
                    "patient_fold": data.fold_by_patient[pair.patient_id],
                    "reference_fold": "B" if data.fold_by_patient[pair.patient_id] == "A" else "A",
                    "kappa_N_all_edges_mean": float(arrays[name]["normal_global"][i]),
                    "kappa_T_all_edges_mean": float(arrays[name]["tumor_global"][i]),
                    "delta_all_edges_mean": float(global_delta[i, [v[0] for v in VARIANTS].index(name)]),
                }
            )
        write_csv(variant_output / "patient_global_curvature.csv", patient_rows)

        edge_labels = [f"N:{u}--{v}" for u, v in edge_names] + [f"T:{u}--{v}" for u, v in edge_names] + [f"Delta:{u}--{v}" for u, v in edge_names]
        write_wide_gzip(
            variant_output / "patient_edge_curvature_wide.csv.gz",
            data.pairs,
            edge_labels,
            arrays[name]["normal_edge"],
            arrays[name]["tumor_edge"],
            data.fold_by_patient,
        )
        node_labels = [f"N:{node}" for node in topology.nodes] + [f"T:{node}" for node in topology.nodes] + [f"Delta:{node}" for node in topology.nodes]
        write_wide_gzip(
            variant_output / "patient_node_curvature_wide.csv.gz",
            data.pairs,
            node_labels,
            arrays[name]["normal_node"],
            arrays[name]["tumor_node"],
            data.fold_by_patient,
        )
        np.savez_compressed(
            variant_output / "curvature_arrays.npz",
            normal_edge=arrays[name]["normal_edge"],
            tumor_edge=arrays[name]["tumor_edge"],
            normal_node=arrays[name]["normal_node"],
            tumor_node=arrays[name]["tumor_node"],
            patient_id=np.asarray([pair.patient_id for pair in data.pairs]),
            nodes=np.asarray(topology.nodes),
            edge_u=np.asarray([edge[0] for edge in topology.edge_indices]),
            edge_v=np.asarray([edge[1] for edge in topology.edge_indices]),
        )

    primary_edges = read_csv_dict(output / "orco_alpha0" / "edge_tests.csv")
    primary_nodes = read_csv_dict(output / "orco_alpha0" / "node_incident_curvature_tests.csv")
    manifest = {
        "analysis": "hospital paired 16S on fixed NJC19 topology",
        "level": topology.level,
        "seed": SEED,
        "permutations": permutation_count,
        "raw_samples": len(data.sample_ids),
        "complete_pairs": len(data.pairs),
        "dMMR_pairs": sum(pair.mmr == "dMMR" for pair in data.pairs),
        "pMMR_pairs": sum(pair.mmr == "pMMR" for pair in data.pairs),
        "aggregated_features": len(topology.all_features),
        "passes_abundance_filter": len(topology.eligible),
        "exact_NJC19_matches": len(topology.exact_external),
        "threshold": SUPPORT_THRESHOLD,
        "nodes_LCC": len(topology.nodes),
        "edges": len(topology.edge_indices),
        "primary_BH_edges": sum(float(row["q_BH_family"]) < 0.05 for row in primary_edges),
        "primary_maxT_edges": sum(float(row["p_maxT_FWER"]) < 0.05 for row in primary_edges),
        "primary_BH_nodes": sum(float(row["q_BH_family"]) < 0.05 for row in primary_nodes),
        "primary_maxT_nodes": sum(float(row["p_maxT_FWER"]) < 0.05 for row in primary_nodes),
        "design": "|".join(design_names),
        "hashes": {
            "workbook": sha256(DEFAULT_XLSX),
            "NJC19_network": sha256(NJC_ROOT / "NJC19_network.json"),
            "NJC19_organism": sha256(NJC_ROOT / "NJC19_organism.json"),
            "protocol": sha256(PROTOCOL),
            "analysis_code": sha256(Path(__file__)),
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


def read_csv_dict(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_overall_summary(output: Path, manifests: Sequence[dict[str, object]]) -> None:
    genus = next(item for item in manifests if item["level"] == "genus")
    species = next(item for item in manifests if item["level"] == "species")
    global_rows = read_csv_dict(output / "genus_primary" / "global_definition_tests.csv")
    primary = next(row for row in global_rows if row["feature"] == "orco_alpha0")
    edge_rows = read_csv_dict(output / "genus_primary" / "orco_alpha0" / "edge_tests.csv")
    top = edge_rows[:10]
    lines = [
        "# 医院 16S：NJC19 固定网络患者级 ORCO",
        "",
        "## 设计",
        "",
        "- 同一医院工作簿的 130 份组织 16S 与 N/T、MMR、RNA、蛋白和代谢组样本标识对应。",
        "- 64 位完整 N/T 配对患者进入微生物主分析：13 dMMR、51 pMMR。",
        f"- 属水平主图：{genus['nodes_LCC']} 个属、{genus['edges']} 条 NJC19 投影边；物种敏感性图：{species['nodes_LCC']} 个物种、{species['edges']} 条边。",
        "- 主效应是患者内曲率变化 delta=kappa_T-kappa_N 的协变量调整 dMMR 系数。",
        "",
        "## 主结果",
        "",
        f"- 属水平全局 ORCO alpha=0：beta={float(primary['beta_MMR_adjusted']):.6g}，95% CI [{float(primary['ci95_low_HC3']):.6g}, {float(primary['ci95_high_HC3']):.6g}]，置换 p={float(primary['p_Freedman_Lane']):.6g}，BH q={float(primary['q_BH_family']):.6g}，maxT p={float(primary['p_maxT_FWER']):.6g}。",
        f"- 属水平 {genus['edges']} 条边中 BH 显著 {genus['primary_BH_edges']} 条，maxT 显著 {genus['primary_maxT_edges']} 条；{genus['nodes_LCC']} 个节点中 BH 显著 {genus['primary_BH_nodes']} 个，maxT 显著 {genus['primary_maxT_nodes']} 个。",
        "",
        "## 名义排序前十边",
        "",
        "|边|beta|p|BH q|maxT|",
        "|---|---:|---:|---:|---:|",
    ]
    for row in top:
        lines.append(
            f"|{row['source']} -- {row['target']}|{float(row['beta_MMR_adjusted']):.4g}|{float(row['p_Freedman_Lane']):.4g}|{float(row['q_BH_family']):.4g}|{float(row['p_maxT_FWER']):.4g}|"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "NJC19 是外部固定知识拓扑，但患者仍来自同一家医院；本结果是内部患者级微生物网络分析，不是独立队列验证。属水平边是物种证据向属的投影，不证明两个属在这些组织中发生了真实代谢交换。",
        ]
    )
    (output / "RESULTS_SUMMARY_ZH.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    args = parser.parse_args()
    started = time.time()
    if sha256(args.xlsx.resolve()) != "E29F1D45917345AFEB74A9A645ACAA48E8197E20AFD50D8F7B2AE4D2FF4303BC":
        raise ValueError("Hospital workbook SHA-256 does not match the frozen input")
    data = load_hospital_16s(args.xlsx.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    manifests = []
    for level, folder in (("genus", "genus_primary"), ("species", "species_sensitivity")):
        topology = build_topology(data, level)
        manifests.append(
            calculate_level(data, topology, args.output / folder, args.permutations)
        )
    write_overall_summary(args.output, manifests)
    run = {
        "elapsed_seconds": time.time() - started,
        "levels": manifests,
        "status": "complete",
    }
    (args.output / "run_manifest.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Complete in {run['elapsed_seconds']:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
