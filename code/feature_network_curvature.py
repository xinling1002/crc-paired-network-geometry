#!/usr/bin/env python
"""MMR-centred RNA/protein feature-network curvature analysis.

The topology is fixed before looking at MMR labels: a radius-2 induced
subnetwork around MLH1, MSH2, MSH6 and PMS2 in the measured-protein Reactome
network.  Group labels affect node weights only.  Results are exploratory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from curvature_pilot import MinimalXlsxReader, augment_metadata


REACTOME_SHA256 = "A5ED8376D7DA82B0DBFC6F0D243B422B2635482025B74E434D3B9BE48CB55E5D"
SEED_GENES = ("MLH1", "MSH2", "MSH6", "PMS2")


@dataclass
class EdgeAnnotation:
    interaction_types: set[str] = field(default_factory=set)
    contexts: set[str] = field(default_factory=set)
    pubmed_ids: set[str] = field(default_factory=set)
    source_rows: int = 0


@dataclass
class NetworkData:
    edges: dict[tuple[str, str], EdgeAnnotation]
    adjacency: dict[str, set[str]]
    ensembl_by_uniprot: dict[str, set[str]]
    source_rows: int
    self_rows: int


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def strip_prefix(value: str, prefix: str) -> str:
    return value[len(prefix) :] if value.startswith(prefix) else value


def parse_reactome(path: Path, measured_proteins: set[str]) -> NetworkData:
    edges: dict[tuple[str, str], EdgeAnnotation] = {}
    adjacency: dict[str, set[str]] = defaultdict(set)
    ensembl_by_uniprot: dict[str, set[str]] = defaultdict(set)
    source_rows = 0
    self_rows = 0
    with path.open(encoding="utf-8") as stream:
        header = next(stream).rstrip("\n").split("\t")
        if len(header) < 9 or "Interactor 1 uniprot id" not in header[0]:
            raise ValueError("Unexpected Reactome interaction header")
        for line in stream:
            source_rows += 1
            columns = line.rstrip("\n").split("\t")
            if len(columns) < 9:
                continue
            left = strip_prefix(columns[0], "uniprotkb:")
            right = strip_prefix(columns[3], "uniprotkb:")
            if left in measured_proteins:
                ensembl_by_uniprot[left].update(
                    strip_prefix(identifier, "ENSEMBL:")
                    for identifier in columns[1].split("|")
                    if "ENSG" in identifier
                )
            if right in measured_proteins:
                ensembl_by_uniprot[right].update(
                    strip_prefix(identifier, "ENSEMBL:")
                    for identifier in columns[4].split("|")
                    if "ENSG" in identifier
                )
            if left == right:
                self_rows += 1
                continue
            if left not in measured_proteins or right not in measured_proteins:
                continue
            edge = tuple(sorted((left, right)))
            annotation = edges.setdefault(edge, EdgeAnnotation())
            annotation.interaction_types.add(columns[6])
            annotation.contexts.update(x for x in columns[7].split("|") if x)
            annotation.pubmed_ids.update(x for x in columns[8].split("|") if x)
            annotation.source_rows += 1
            adjacency[left].add(right)
            adjacency[right].add(left)
    return NetworkData(edges, adjacency, ensembl_by_uniprot, source_rows, self_rows)


def nodes_within_radius(
    adjacency: dict[str, set[str]], seeds: Sequence[str], radius: int
) -> set[str]:
    distance = {seed: 0 for seed in seeds}
    queue = deque(seeds)
    while queue:
        node = queue.popleft()
        if distance[node] >= radius:
            continue
        for neighbor in adjacency.get(node, set()):
            if neighbor not in distance:
                distance[neighbor] = distance[node] + 1
                queue.append(neighbor)
    return set(distance)


def seed_component(
    nodes: set[str], adjacency: dict[str, set[str]], seeds: Sequence[str]
) -> set[str]:
    seen = {seeds[0]}
    queue = deque([seeds[0]])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency.get(node, set()) & nodes:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    missing = set(seeds) - seen
    if missing:
        raise ValueError(f"Quality filtering disconnected MMR seeds: {sorted(missing)}")
    return seen


def reindex_feature_columns(
    matrix: np.ndarray,
    modality_ids: Sequence[str],
    metadata: Sequence[dict[str, str]],
    metadata_field: str,
) -> np.ndarray:
    canonical_ids = [record["Sample"] for record in metadata]
    canonical_position = {sample_id: i for i, sample_id in enumerate(canonical_ids)}
    modality_to_canonical = {
        record[metadata_field]: record["Sample"]
        for record in metadata
        if record.get(metadata_field) and record[metadata_field] != "NA"
    }
    result = np.full((matrix.shape[0], len(canonical_ids)), np.nan, dtype=float)
    for source_position, modality_id in enumerate(modality_ids):
        canonical = modality_to_canonical[modality_id]
        result[:, canonical_position[canonical]] = matrix[:, source_position]
    return result


def robust_zscore_rows(matrix: np.ndarray) -> np.ndarray:
    median = np.nanmedian(matrix, axis=1, keepdims=True)
    q1 = np.nanquantile(matrix, 0.25, axis=1, keepdims=True)
    q3 = np.nanquantile(matrix, 0.75, axis=1, keepdims=True)
    scale = (q3 - q1) / 1.349
    standard_deviation = np.nanstd(matrix, axis=1, ddof=1, keepdims=True)
    scale = np.where(scale > 1e-8, scale, standard_deviation)
    scale = np.where(scale > 1e-8, scale, 1.0)
    z_scores = (matrix - median) / scale
    return np.clip(z_scores, -4.0, 4.0)


def preprocess_protein(
    matrix: np.ndarray, zero_mode: str = "missing"
) -> tuple[np.ndarray, np.ndarray]:
    observed = np.isfinite(matrix) & (matrix > 0)
    prevalence = np.mean(observed, axis=1)
    transformed = np.full(matrix.shape, np.nan, dtype=float)
    transformed[observed] = np.log2(matrix[observed])
    if zero_mode == "floor":
        positive_floor = np.nanmin(
            np.where(observed, matrix, np.nan), axis=1
        ) / 2.0
        finite_nonpositive = np.isfinite(matrix) & (matrix <= 0)
        floor_rows, floor_columns = np.where(finite_nonpositive)
        transformed[floor_rows, floor_columns] = np.log2(
            positive_floor[floor_rows]
        )
    elif zero_mode != "missing":
        raise ValueError(f"Unknown protein zero mode: {zero_mode}")
    row_medians = np.nanmedian(transformed, axis=1)
    missing_rows, missing_columns = np.where(~np.isfinite(transformed))
    transformed[missing_rows, missing_columns] = row_medians[missing_rows]
    return robust_zscore_rows(transformed), prevalence


def preprocess_rna_count(matrix: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(matrix.astype(float), nan=0.0)
    library_size = np.sum(values, axis=0)
    if np.any(library_size <= 0):
        raise ValueError("RNA matrix has an empty sequenced library")
    cpm = values * (1_000_000.0 / library_size[None, :])
    return robust_zscore_rows(np.log2(cpm + 1.0))


def build_matrix_graph(
    nodes: Sequence[str],
    edge_annotations: dict[tuple[str, str], EdgeAnnotation],
) -> tuple[np.ndarray, list[tuple[int, int]], dict[str, int]]:
    position = {node: index for index, node in enumerate(nodes)}
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=bool)
    edges: list[tuple[int, int]] = []
    for left, right in sorted(edge_annotations):
        if left not in position or right not in position:
            continue
        i, j = position[left], position[right]
        if i > j:
            i, j = j, i
        adjacency[i, j] = adjacency[j, i] = True
        edges.append((i, j))
    return adjacency, edges, position


def weighted_orc(
    adjacency: np.ndarray,
    node_weights: np.ndarray,
    alpha: float,
    geodesic: np.ndarray,
    edges: Sequence[tuple[int, int]],
) -> np.ndarray:
    if np.any(~np.isfinite(node_weights)) or np.any(node_weights <= 0):
        raise ValueError("ORCO node weights must be finite and positive")
    output = np.empty(len(edges), dtype=float)
    for edge_index, (left, right) in enumerate(edges):
        left_neighbors = np.flatnonzero(adjacency[left])
        right_neighbors = np.flatnonzero(adjacency[right])
        left_neighbor_mass = node_weights[left_neighbors]
        right_neighbor_mass = node_weights[right_neighbors]
        left_neighbor_mass /= np.sum(left_neighbor_mass)
        right_neighbor_mass /= np.sum(right_neighbor_mass)
        if alpha > 0:
            left_support = np.concatenate(([left], left_neighbors))
            right_support = np.concatenate(([right], right_neighbors))
            left_mass = np.concatenate(
                ([alpha], (1.0 - alpha) * left_neighbor_mass)
            )
            right_mass = np.concatenate(
                ([alpha], (1.0 - alpha) * right_neighbor_mass)
            )
        else:
            left_support = left_neighbors
            right_support = right_neighbors
            left_mass = left_neighbor_mass
            right_mass = right_neighbor_mass
        costs = geodesic[np.ix_(left_support, right_support)]
        row_count, column_count = costs.shape
        equality = np.zeros(
            (row_count + column_count - 1, row_count * column_count), dtype=float
        )
        for row in range(row_count):
            equality[row, row * column_count : (row + 1) * column_count] = 1.0
        for column in range(column_count - 1):
            equality[row_count + column, column::column_count] = 1.0
        constraints = np.concatenate((left_mass, right_mass[:-1]))
        solution = linprog(
            costs.ravel(),
            A_eq=equality,
            b_eq=constraints,
            bounds=(0.0, None),
            method="highs",
        )
        if not solution.success:
            raise RuntimeError(
                f"Transport failed for edge {(left, right)}: {solution.message}"
            )
        output[edge_index] = 1.0 - solution.fun / geodesic[left, right]
    return output


def orco_weighted_geodesic(
    adjacency: np.ndarray, node_weights: np.ndarray
) -> np.ndarray:
    """ORCO edge lengths and weighted all-pairs shortest paths.

    p(i,j)=w(j)/sum_{k~i}w(k), affinity(i,j)=(p(i,j)+p(j,i))/2,
    and edge length is the reciprocal square root of affinity.
    """
    neighbor_totals = adjacency.astype(float) @ node_weights
    transition = (
        adjacency.astype(float)
        * node_weights[None, :]
        / neighbor_totals[:, None]
    )
    affinity = 0.5 * (transition + transition.T)
    lengths = np.zeros(adjacency.shape, dtype=float)
    lengths[adjacency] = 1.0 / np.sqrt(affinity[adjacency])
    return shortest_path(csr_matrix(lengths), directed=False, unweighted=False)


def group_log_weights(z_scores: np.ndarray, positions: Sequence[int]) -> np.ndarray:
    result = np.nanmean(z_scores[:, np.asarray(positions, dtype=int)], axis=1)
    if np.any(~np.isfinite(result)):
        raise ValueError("A node has no usable values in a group")
    return result


def integrated_weights(
    protein_z: np.ndarray,
    rna_z: np.ndarray,
    positions: Sequence[int],
) -> np.ndarray:
    protein_log_weight = group_log_weights(protein_z, positions)
    rna_log_weight = group_log_weights(rna_z, positions)
    combined = 0.5 * (protein_log_weight + rna_log_weight)
    return np.exp(np.clip(combined, -3.0, 3.0))


def modality_weights(
    z_scores: np.ndarray, positions: Sequence[int]
) -> np.ndarray:
    return np.exp(np.clip(group_log_weights(z_scores, positions), -3.0, 3.0))


@dataclass(frozen=True)
class PatientPair:
    patient_id: str
    mmr: str
    stratum: str
    tumor_position: int
    normal_position: int


def complete_pairs(metadata: Sequence[dict[str, str]]) -> list[PatientPair]:
    by_patient: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    for position, record in enumerate(metadata):
        by_patient[record["PatientID_inferred"]].append((position, record))
    pairs: list[PatientPair] = []
    for patient_id, records in sorted(by_patient.items()):
        if len(records) != 2:
            continue
        if {record["SampleType"] for _, record in records} != {"T", "N"}:
            continue
        mmr_values = {record["MMR"] for _, record in records}
        stage_values = {record["Tstage"] for _, record in records}
        if len(mmr_values) != 1 or len(stage_values) != 1:
            continue
        tumor_position = next(
            position
            for position, record in records
            if record["SampleType"] == "T"
        )
        normal_position = next(
            position
            for position, record in records
            if record["SampleType"] == "N"
        )
        record = records[0][1]
        pairs.append(
            PatientPair(
                patient_id,
                next(iter(mmr_values)),
                f"{record['CohortPrefix']}|{next(iter(stage_values))}",
                tumor_position,
                normal_position,
            )
        )
    return pairs


def target_strata(pairs: Sequence[PatientPair]) -> Counter[str]:
    return Counter(pair.stratum for pair in pairs if pair.mmr == "dMMR")


def standardized_positions(
    pairs: Sequence[PatientPair], mmr: str, tissue: str, target: Counter[str]
) -> tuple[list[list[int]], list[int]]:
    """Return positions by stratum and their dMMR-standardization weights."""
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for pair in pairs:
        if pair.mmr != mmr:
            continue
        position = pair.tumor_position if tissue == "T" else pair.normal_position
        by_stratum[pair.stratum].append(position)
    position_groups: list[list[int]] = []
    weights: list[int] = []
    for stratum in sorted(target):
        if not by_stratum[stratum]:
            raise ValueError(f"{mmr} has no samples in required stratum {stratum}")
        position_groups.append(by_stratum[stratum])
        weights.append(target[stratum])
    return position_groups, weights


def standardized_group_log_weights(
    z_scores: np.ndarray,
    position_groups: Sequence[Sequence[int]],
    target_counts: Sequence[int],
) -> np.ndarray:
    stratum_means = np.column_stack(
        [group_log_weights(z_scores, positions) for positions in position_groups]
    )
    weights = np.asarray(target_counts, dtype=float)
    weights /= np.sum(weights)
    return stratum_means @ weights


def standardized_modality_weights(
    z_scores: np.ndarray,
    position_groups: Sequence[Sequence[int]],
    target_counts: Sequence[int],
) -> np.ndarray:
    log_weight = standardized_group_log_weights(
        z_scores, position_groups, target_counts
    )
    return np.exp(np.clip(log_weight, -3.0, 3.0))


def standardized_integrated_weights(
    protein_z: np.ndarray,
    rna_z: np.ndarray,
    position_groups: Sequence[Sequence[int]],
    target_counts: Sequence[int],
) -> np.ndarray:
    protein = standardized_group_log_weights(
        protein_z, position_groups, target_counts
    )
    rna = standardized_group_log_weights(rna_z, position_groups, target_counts)
    return np.exp(np.clip(0.5 * (protein + rna), -3.0, 3.0))


def bootstrap_positions(
    pairs: Sequence[PatientPair],
    mmr: str,
    target: Counter[str],
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    by_stratum: dict[str, list[PatientPair]] = defaultdict(list)
    for pair in pairs:
        if pair.mmr == mmr:
            by_stratum[pair.stratum].append(pair)
    selected: list[PatientPair] = []
    for stratum in sorted(target):
        candidates = by_stratum[stratum]
        choices = rng.integers(0, len(candidates), size=target[stratum])
        selected.extend(candidates[index] for index in choices)
    return (
        [pair.tumor_position for pair in selected],
        [pair.normal_position for pair in selected],
    )


def edge_delta_fields(
    curvature: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    d_t = curvature["dMMR_T"]
    d_n = curvature["dMMR_N"]
    p_t = curvature["pMMR_T"]
    p_n = curvature["pMMR_N"]
    return {
        "primary_dT_minus_pT": d_t - p_t,
        "normal_dN_minus_pN": d_n - p_n,
        "dMMR_T_minus_N": d_t - d_n,
        "pMMR_T_minus_N": p_t - p_n,
        "interaction": (d_t - d_n) - (p_t - p_n),
    }


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def min_seed_distances(adjacency: np.ndarray, seed_positions: Sequence[int]) -> np.ndarray:
    distance = shortest_path(
        csr_matrix(adjacency.astype(float)), directed=False, unweighted=True
    )
    return np.min(distance[np.asarray(seed_positions)], axis=0)


def write_candidate_svg(path: Path, candidates: Sequence[dict[str, object]]) -> None:
    display = list(candidates[:15])[::-1]
    width, height = 1050, 80 + 35 * len(display)
    values = [float(row["interaction_integrated_alpha0"]) for row in display]
    maximum = max(max(abs(value) for value in values), 1e-8)
    center = 500
    scale = 400 / maximum
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="525" y="28" text-anchor="middle" font-family="Arial" font-size="19">MMR-centred network: curvature interaction candidates</text>',
        f'<line x1="{center}" y1="48" x2="{center}" y2="{height-20}" stroke="#555"/>',
    ]
    for index, (row, value) in enumerate(zip(display, values, strict=True)):
        y = 65 + index * 35
        gene_pair = f"{row['gene_u']}—{row['gene_v']}"
        x = center if value >= 0 else center + value * scale
        bar_width = abs(value) * scale
        color = "#0072B2" if value >= 0 else "#D55E00"
        parts.append(
            f'<rect x="{x:.2f}" y="{y-10}" width="{bar_width:.2f}" height="18" fill="{color}" fill-opacity="0.8"/>'
        )
        parts.append(
            f'<text x="80" y="{y+3}" font-family="Arial" font-size="13">{gene_pair}</text>'
        )
        parts.append(
            f'<text x="{center + (410 if value >= 0 else -410)}" y="{y+3}" text-anchor="{("end" if value < 0 else "start")}" font-family="Arial" font-size="12">{value:.4f}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def self_test() -> None:
    triangle = np.ones((3, 3), dtype=bool)
    np.fill_diagonal(triangle, False)
    geodesic = shortest_path(
        csr_matrix(triangle.astype(float)), directed=False, unweighted=True
    )
    edges = [(0, 1), (0, 2), (1, 2)]
    uniform = np.ones(3)
    alpha_zero = weighted_orc(triangle, uniform, 0.0, geodesic, edges)
    alpha_half = weighted_orc(triangle, uniform, 0.5, geodesic, edges)
    assert np.allclose(alpha_zero, 0.5)
    assert np.allclose(alpha_half, 0.75)
    scaled = weighted_orc(triangle, 37.0 * uniform, 0.0, geodesic, edges)
    assert np.allclose(alpha_zero, scaled)
    weighted_geodesic = orco_weighted_geodesic(triangle, uniform)
    assert np.allclose(
        weighted_orc(triangle, uniform, 0.0, weighted_geodesic, edges), 0.5
    )
    scaled_geodesic = orco_weighted_geodesic(triangle, 37.0 * uniform)
    assert np.allclose(weighted_geodesic, scaled_geodesic)
    toy = {"A": {"B"}, "B": {"A", "C"}, "C": {"B", "D"}, "D": {"C"}}
    assert nodes_within_radius(toy, ["A"], 2) == {"A", "B", "C"}
    print("Self-tests passed: weighted ORC analytic values, scale invariance, radius extraction")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", type=Path, default=Path("SampleID_Group.xlsx"))
    parser.add_argument(
        "--reactome",
        type=Path,
        default=Path(
            "references/reactome/reactome.homo_sapiens.interactions.tab-delimited.txt"
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/feature_network_curvature")
    )
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument(
        "--protein-zero-mode", choices=("missing", "floor"), default="missing"
    )
    parser.add_argument(
        "--clamp-seed-weights",
        action="store_true",
        help="Set MLH1/MSH2/MSH6/PMS2 node weights to 1 in every condition",
    )
    parser.add_argument(
        "--distance-mode",
        choices=("orco", "hop"),
        default="orco",
        help="ORCO expression-weighted geodesic (primary) or fixed unweighted hop distance",
    )
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.skip_hash_check:
        observed_hash = file_sha256(args.reactome)
        if observed_hash != REACTOME_SHA256:
            raise ValueError(
                f"Reactome SHA-256 mismatch: {observed_hash} != {REACTOME_SHA256}"
            )
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("Reading metadata, proteomics and RNA counts", flush=True)
    with MinimalXlsxReader(args.xlsx) as workbook:
        metadata = workbook.read_metadata()
        augment_metadata(metadata)
        protein_sample_ids, protein_labels, protein_raw = workbook.read_numeric_matrix(
            "Proteomics", 2
        )
        rna_sample_ids, rna_labels, rna_raw = workbook.read_numeric_matrix(
            "RNASeq-Count", 1
        )
    protein_ids = [label[0] for label in protein_labels]
    gene_by_protein = {label[0]: label[1] for label in protein_labels}
    protein_position = {protein: index for index, protein in enumerate(protein_ids)}
    rna_ids = [label[0] for label in rna_labels]
    rna_position = {ensembl: index for index, ensembl in enumerate(rna_ids)}
    protein_full = reindex_feature_columns(
        protein_raw, protein_sample_ids, metadata, "Protein_ID"
    )
    rna_z_source = preprocess_rna_count(rna_raw)
    rna_z_full = reindex_feature_columns(
        rna_z_source, rna_sample_ids, metadata, "RNASeq_ID"
    )
    protein_z_full, protein_prevalence = preprocess_protein(
        protein_full, args.protein_zero_mode
    )
    del protein_raw, rna_raw, rna_z_source, protein_full

    print("Parsing and intersecting Reactome topology", flush=True)
    network = parse_reactome(args.reactome, set(protein_ids))
    gene_to_protein = {
        gene: protein for protein, gene in gene_by_protein.items() if gene
    }
    missing_seeds = [gene for gene in SEED_GENES if gene not in gene_to_protein]
    if missing_seeds:
        raise ValueError(f"Missing measured MMR seed proteins: {missing_seeds}")
    seeds = [gene_to_protein[gene] for gene in SEED_GENES]
    radius_nodes = nodes_within_radius(network.adjacency, seeds, args.radius)
    quality_nodes = {
        protein
        for protein in radius_nodes
        if protein_prevalence[protein_position[protein]] >= 0.50
        and bool(network.ensembl_by_uniprot.get(protein, set()) & set(rna_ids))
    }
    quality_nodes.update(seeds)
    selected_nodes = seed_component(quality_nodes, network.adjacency, seeds)
    nodes = sorted(selected_nodes, key=lambda protein: (gene_by_protein[protein], protein))
    selected_edge_annotations = {
        edge: annotation
        for edge, annotation in network.edges.items()
        if edge[0] in selected_nodes and edge[1] in selected_nodes
    }
    adjacency, edges, node_position = build_matrix_graph(
        nodes, selected_edge_annotations
    )
    geodesic = shortest_path(
        csr_matrix(adjacency.astype(float)), directed=False, unweighted=True
    )
    if not np.all(np.isfinite(geodesic)):
        raise ValueError("Selected MMR network is disconnected")
    seed_positions = [node_position[seed] for seed in seeds]
    seed_distance = min_seed_distances(adjacency, seed_positions)
    print(
        f"Selected fixed network: {len(nodes)} nodes, {len(edges)} edges",
        flush=True,
    )

    protein_z = np.vstack(
        [protein_z_full[protein_position[protein]] for protein in nodes]
    )
    node_rna_rows: list[np.ndarray] = []
    mapped_ensembl: dict[str, list[str]] = {}
    for protein in nodes:
        identifiers = sorted(
            network.ensembl_by_uniprot.get(protein, set()) & set(rna_ids)
        )
        if not identifiers:
            raise ValueError(f"No RNA mapping for selected protein {protein}")
        mapped_ensembl[protein] = identifiers
        mapped_rows = np.vstack(
            [rna_z_full[rna_position[item]] for item in identifiers]
        )
        aggregated = np.full(mapped_rows.shape[1], np.nan, dtype=float)
        usable_columns = np.any(np.isfinite(mapped_rows), axis=0)
        aggregated[usable_columns] = np.nanmedian(
            mapped_rows[:, usable_columns], axis=0
        )
        node_rna_rows.append(aggregated)
    rna_z = np.vstack(node_rna_rows)

    pairs = complete_pairs(metadata)
    if Counter(pair.mmr for pair in pairs) != Counter({"pMMR": 51, "dMMR": 13}):
        raise ValueError("Confirmed pair counts no longer match 13 dMMR / 51 pMMR")
    target = target_strata(pairs)
    condition_positions: dict[str, tuple[list[list[int]], list[int]]] = {}
    for mmr in ("dMMR", "pMMR"):
        for tissue in ("T", "N"):
            condition_positions[f"{mmr}_{tissue}"] = standardized_positions(
                pairs, mmr, tissue, target
            )

    modalities = {"protein": protein_z, "rna": rna_z}
    observed: dict[tuple[str, float], dict[str, np.ndarray]] = {}
    observed_node_log_weights: dict[str, dict[str, np.ndarray]] = {
        "protein": {},
        "rna": {},
        "integrated": {},
    }
    for modality in ("protein", "rna", "integrated"):
        for alpha in (0.0, 0.5):
            condition_curvature: dict[str, np.ndarray] = {}
            for condition, (position_groups, target_counts) in condition_positions.items():
                if modality == "integrated":
                    protein_log = standardized_group_log_weights(
                        protein_z, position_groups, target_counts
                    )
                    rna_log = standardized_group_log_weights(
                        rna_z, position_groups, target_counts
                    )
                    log_weights = 0.5 * (protein_log + rna_log)
                else:
                    log_weights = standardized_group_log_weights(
                        modalities[modality], position_groups, target_counts
                    )
                if args.clamp_seed_weights:
                    log_weights = log_weights.copy()
                    log_weights[seed_positions] = 0.0
                observed_node_log_weights[modality][condition] = log_weights
                weights = np.exp(np.clip(log_weights, -3.0, 3.0))
                condition_geodesic = (
                    orco_weighted_geodesic(adjacency, weights)
                    if args.distance_mode == "orco"
                    else geodesic
                )
                condition_curvature[condition] = weighted_orc(
                    adjacency, weights, alpha, condition_geodesic, edges
                )
            observed[(modality, alpha)] = condition_curvature
            print(f"Computed {modality} ORC alpha={alpha}", flush=True)

    deltas = {
        key: edge_delta_fields(curvature) for key, curvature in observed.items()
    }
    node_log_deltas = {
        modality: edge_delta_fields(condition_values)
        for modality, condition_values in observed_node_log_weights.items()
    }
    integrated_interaction = deltas[("integrated", 0.0)]["interaction"]
    integrated_primary = deltas[("integrated", 0.0)]["primary_dT_minus_pT"]
    interaction_order = np.argsort(np.abs(integrated_interaction))[::-1]
    candidate_indices = interaction_order[: min(args.candidates, len(edges))]

    print(
        f"Balanced onset-group (E/L) x Tstage bootstrap on {len(candidate_indices)} candidate edges",
        flush=True,
    )
    bootstrap_interaction = np.empty((args.bootstrap, len(candidate_indices)))
    bootstrap_primary = np.empty((args.bootstrap, len(candidate_indices)))
    candidate_edges_local = [edges[index] for index in candidate_indices]
    for bootstrap_index in range(args.bootstrap):
        d_t, d_n = bootstrap_positions(pairs, "dMMR", target, rng)
        p_t, p_n = bootstrap_positions(pairs, "pMMR", target, rng)
        condition_curvature: dict[str, np.ndarray] = {}
        for condition, positions in (
            ("dMMR_T", d_t),
            ("dMMR_N", d_n),
            ("pMMR_T", p_t),
            ("pMMR_N", p_n),
        ):
            weights = integrated_weights(protein_z, rna_z, positions)
            if args.clamp_seed_weights:
                weights[seed_positions] = 1.0
            condition_geodesic = (
                orco_weighted_geodesic(adjacency, weights)
                if args.distance_mode == "orco"
                else geodesic
            )
            condition_curvature[condition] = weighted_orc(
                adjacency,
                weights,
                0.0,
                condition_geodesic,
                candidate_edges_local,
            )
        current = edge_delta_fields(condition_curvature)
        bootstrap_interaction[bootstrap_index] = current["interaction"]
        bootstrap_primary[bootstrap_index] = current["primary_dT_minus_pT"]
        if (bootstrap_index + 1) % 50 == 0:
            print(f"  bootstrap {bootstrap_index + 1}/{args.bootstrap}", flush=True)

    edge_rows: list[dict[str, object]] = []
    candidate_lookup = {
        int(edge_index): position
        for position, edge_index in enumerate(candidate_indices)
    }
    interaction_rank = np.empty(len(edges), dtype=int)
    interaction_rank[interaction_order] = np.arange(1, len(edges) + 1)
    primary_order = np.argsort(np.abs(integrated_primary))[::-1]
    primary_rank = np.empty(len(edges), dtype=int)
    primary_rank[primary_order] = np.arange(1, len(edges) + 1)
    for edge_index, (left_index, right_index) in enumerate(edges):
        left = nodes[left_index]
        right = nodes[right_index]
        annotation = selected_edge_annotations[tuple(sorted((left, right)))]
        row: dict[str, object] = {
            "uniprot_u": left,
            "gene_u": gene_by_protein[left],
            "uniprot_v": right,
            "gene_v": gene_by_protein[right],
            "seed_distance_u": int(seed_distance[left_index]),
            "seed_distance_v": int(seed_distance[right_index]),
            "interaction_types": "|".join(sorted(annotation.interaction_types)),
            "reactome_context_count": len(annotation.contexts),
            "pubmed_count": len(annotation.pubmed_ids),
            "reactome_source_rows": annotation.source_rows,
            "interaction_rank_abs_integrated_alpha0": int(
                interaction_rank[edge_index]
            ),
            "primary_rank_abs_integrated_alpha0": int(primary_rank[edge_index]),
        }
        for modality in ("protein", "rna", "integrated"):
            for alpha in (0.0, 0.5):
                suffix = f"{modality}_alpha{str(alpha).replace('.', '_')}"
                for condition, values in observed[(modality, alpha)].items():
                    row[f"orc_{condition}_{suffix}"] = values[edge_index]
                for comparison, values in deltas[(modality, alpha)].items():
                    row[f"{comparison}_{suffix}"] = values[edge_index]
        row["alpha_direction_stable_interaction"] = (
            np.sign(deltas[("integrated", 0.0)]["interaction"][edge_index])
            == np.sign(deltas[("integrated", 0.5)]["interaction"][edge_index])
        )
        row["protein_rna_direction_concordant_interaction"] = (
            np.sign(deltas[("protein", 0.0)]["interaction"][edge_index])
            == np.sign(deltas[("rna", 0.0)]["interaction"][edge_index])
        )
        edge_rows.append(row)
    write_csv(args.out / "all_edges.csv", edge_rows)

    candidate_rows: list[dict[str, object]] = []
    for rank, edge_index in enumerate(candidate_indices, start=1):
        base = edge_rows[int(edge_index)]
        bootstrap_position = candidate_lookup[int(edge_index)]
        interaction_values = bootstrap_interaction[:, bootstrap_position]
        primary_values = bootstrap_primary[:, bootstrap_position]
        observed_interaction = integrated_interaction[edge_index]
        observed_primary = integrated_primary[edge_index]
        candidate_rows.append(
            {
                "rank_abs_interaction": rank,
                "gene_u": base["gene_u"],
                "gene_v": base["gene_v"],
                "uniprot_u": base["uniprot_u"],
                "uniprot_v": base["uniprot_v"],
                "interaction_integrated_alpha0": observed_interaction,
                "interaction_integrated_alpha0_5": deltas[("integrated", 0.5)][
                    "interaction"
                ][edge_index],
                "interaction_protein_alpha0": deltas[("protein", 0.0)][
                    "interaction"
                ][edge_index],
                "interaction_rna_alpha0": deltas[("rna", 0.0)]["interaction"][
                    edge_index
                ],
                "orc_dMMR_T_integrated_alpha0": observed[("integrated", 0.0)][
                    "dMMR_T"
                ][edge_index],
                "orc_dMMR_N_integrated_alpha0": observed[("integrated", 0.0)][
                    "dMMR_N"
                ][edge_index],
                "orc_pMMR_T_integrated_alpha0": observed[("integrated", 0.0)][
                    "pMMR_T"
                ][edge_index],
                "orc_pMMR_N_integrated_alpha0": observed[("integrated", 0.0)][
                    "pMMR_N"
                ][edge_index],
                "node_u_logweight_interaction_integrated": node_log_deltas[
                    "integrated"
                ]["interaction"][edges[edge_index][0]],
                "node_v_logweight_interaction_integrated": node_log_deltas[
                    "integrated"
                ]["interaction"][edges[edge_index][1]],
                "interaction_bootstrap_median": float(
                    np.median(interaction_values)
                ),
                "interaction_bootstrap_ci_low": float(
                    np.quantile(interaction_values, 0.025)
                ),
                "interaction_bootstrap_ci_high": float(
                    np.quantile(interaction_values, 0.975)
                ),
                "interaction_bootstrap_sign_stability": float(
                    np.mean(np.sign(interaction_values) == np.sign(observed_interaction))
                ),
                "primary_integrated_alpha0": observed_primary,
                "primary_bootstrap_ci_low": float(
                    np.quantile(primary_values, 0.025)
                ),
                "primary_bootstrap_ci_high": float(
                    np.quantile(primary_values, 0.975)
                ),
                "primary_bootstrap_sign_stability": float(
                    np.mean(np.sign(primary_values) == np.sign(observed_primary))
                ),
                "alpha_direction_stable_interaction": base[
                    "alpha_direction_stable_interaction"
                ],
                "protein_rna_direction_concordant_interaction": base[
                    "protein_rna_direction_concordant_interaction"
                ],
                "interaction_types": base["interaction_types"],
                "reactome_context_count": base["reactome_context_count"],
                "pubmed_count": base["pubmed_count"],
            }
        )
    write_csv(args.out / "candidate_edges.csv", candidate_rows)

    node_rows: list[dict[str, object]] = []
    degrees = np.sum(adjacency, axis=1)
    for node_index, protein in enumerate(nodes):
        incident = [
            edge_index
            for edge_index, edge in enumerate(edges)
            if node_index in edge
        ]
        interaction_values = integrated_interaction[incident]
        primary_values = integrated_primary[incident]
        node_rows.append(
            row := {
                "uniprot": protein,
                "gene": gene_by_protein[protein],
                "ensembl_ids": "|".join(mapped_ensembl[protein]),
                "is_mmr_seed": protein in seeds,
                "seed_distance": int(seed_distance[node_index]),
                "degree": int(degrees[node_index]),
                "protein_positive_prevalence": protein_prevalence[
                    protein_position[protein]
                ],
                "mean_incident_interaction_integrated_alpha0": float(
                    np.mean(interaction_values)
                ),
                "max_abs_incident_interaction_integrated_alpha0": float(
                    np.max(np.abs(interaction_values))
                ),
                "mean_incident_primary_integrated_alpha0": float(
                    np.mean(primary_values)
                ),
            }
        )
        for modality in ("protein", "rna", "integrated"):
            for condition, values in observed_node_log_weights[modality].items():
                row[f"logweight_{condition}_{modality}"] = values[node_index]
            for comparison, values in node_log_deltas[modality].items():
                row[f"logweight_{comparison}_{modality}"] = values[node_index]
    node_rows.sort(
        key=lambda row: float(
            row["max_abs_incident_interaction_integrated_alpha0"]
        ),
        reverse=True,
    )
    write_csv(args.out / "nodes.csv", node_rows)

    qc_rows = [
        {
            "reactome_sha256": file_sha256(args.reactome),
            "reactome_source_rows": network.source_rows,
            "reactome_self_rows_excluded": network.self_rows,
            "measured_proteins": len(protein_ids),
            "radius_initial_nodes": len(radius_nodes),
            "quality_connected_nodes": len(nodes),
            "fixed_edges": len(edges),
            "dmmr_pairs": 13,
            "pmmr_pairs": 51,
            "target_strata": ";".join(
                f"{stratum}:{count}" for stratum, count in sorted(target.items())
            ),
            "bootstrap_replicates": args.bootstrap,
            "protein_zero_mode": args.protein_zero_mode,
            "clamp_seed_weights": args.clamp_seed_weights,
            "distance_mode": args.distance_mode,
            "seed": args.seed,
        }
    ]
    write_csv(args.out / "network_qc.csv", qc_rows)
    write_candidate_svg(args.out / "candidate_interactions.svg", candidate_rows)

    stable_candidates = [
        row
        for row in candidate_rows
        if float(row["interaction_bootstrap_sign_stability"]) >= 0.90
        and bool(row["alpha_direction_stable_interaction"])
        and bool(row["protein_rna_direction_concordant_interaction"])
    ]
    endpoint_frequency = Counter(
        gene
        for row in candidate_rows
        for gene in (str(row["gene_u"]), str(row["gene_v"]))
    )
    repeated_endpoints = ", ".join(
        f"{gene} ({count}/{len(candidate_rows)})"
        for gene, count in endpoint_frequency.most_common(5)
    )
    summary = [
        "# MMR 核心特征网络曲率摘要",
        "",
        "**证据等级：`experimental`。候选边来自同一数据集的探索性排序与稳定性分析，不能视为确认性生物标志物或靶点。**",
        "",
        "## 固定拓扑与数据",
        "",
        f"- Reactome 人类交互表与实测蛋白相交后，以 MLH1/MSH2/MSH6/PMS2 为种子取半径 {args.radius} 的诱导子网。",
        f"- 质量过滤及种子连通限制后：{len(nodes)} 个 RNA–蛋白共同映射节点、{len(edges)} 条固定边。",
        f"- 只使用已由研究者确认的 64 个完整患者对（dMMR 13，pMMR 51）。",
        f"- pMMR 按 dMMR 的早/晚发组(E/L)×Tstage 分布标准化；稳定性分析进行 {args.bootstrap} 次分层、等样本量患者 bootstrap。",
        f"- 蛋白零值处理模式：`{args.protein_zero_mode}`。",
        f"- MMR 四个种子节点权固定为 1：`{args.clamp_seed_weights}`。",
        f"- 图距离模式：`{args.distance_mode}`。`orco` 表示由节点权产生转移概率、边长和加权最短路；`hop` 表示固定无权最短路。",
        "",
        "## 曲率定义",
        "",
        "- 节点权重由逐特征稳健标准化后的组均值指数化得到；整合权重是 RNA 与蛋白 log-weight 的等权平均。",
        f"- 主定义使用 ORCO 式邻居质量作用测度、{'表达加权边长与最短路' if args.distance_mode == 'orco' else '固定图 hop distance'}、alpha=0；alpha=0.5 作为惰性参数敏感性分析。",
        "- 主要效应是配对肿瘤变化交互 `(dMMR T-N) - (pMMR T-N)`，而非仅比较两个肿瘤组。",
        "",
        "## 稳定候选概况",
        "",
        f"- 前 {len(candidate_rows)} 条绝对交互曲率候选中，同时满足 bootstrap 方向稳定性≥0.90、alpha 方向一致、RNA/蛋白方向一致者：{len(stable_candidates)} 条。",
        f"- 候选边重复端点：{repeated_endpoints}。重复端点提示局部传播或枢纽效应，不能把多条边视为相互独立证据。",
        "- 该筛选没有独立验证集，bootstrap 区间受候选选择影响，故不报告为显著性检验。",
        "",
        "| 排名 | 边 | 交互曲率 | bootstrap 95%区间 | 方向稳定性 | alpha稳定 | RNA/蛋白同向 |",
        "|---:|---|---:|---:|---:|---|---|",
    ]
    for row in candidate_rows[:15]:
        summary.append(
            "| {rank_abs_interaction} | {gene_u}—{gene_v} | {interaction_integrated_alpha0:.5f} | "
            "[{interaction_bootstrap_ci_low:.5f}, {interaction_bootstrap_ci_high:.5f}] | "
            "{interaction_bootstrap_sign_stability:.3f} | {alpha_direction_stable_interaction} | "
            "{protein_rna_direction_concordant_interaction} |".format(**row)
        )
    summary.extend(
        [
            "",
            "## 解释边界",
            "",
            "- Reactome 的“interaction”可表示同一复合体、同一反应或相关反应，不都等同于已实验证明的直接结合。",
            "- 当前网络只整合 RNA 与蛋白；代谢物缺少 ChEBI/HMDB 标识，16S 缺少可审计的宿主–菌群固定边，因此尚不能形成可靠的四层轴。",
            "- 下一步应核对稳定候选的 Reactome 上下文与文献，并取得代谢物标准 ID 后再扩展跨组学网络。",
            "",
        ]
    )
    (args.out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    print(f"Completed feature network analysis: {args.out}", flush=True)


if __name__ == "__main__":
    main()
