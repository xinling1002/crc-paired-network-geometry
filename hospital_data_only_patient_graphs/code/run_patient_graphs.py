#!/usr/bin/env python
"""Build and audit two hospital-data-only patient graphs.

1. A paired RNA/protein SNF graph on patient T-N changes.
2. An N/T multiplex patient graph with explicit paired inter-layer edges.

No biological label is accepted by any graph-construction function. Labels are
used only after geometry has been frozen. Evidence level: experimental.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import fitz
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, shortest_path
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from curvature_pilot import MinimalXlsxReader, augment_metadata  # noqa: E402
from feature_network_curvature import (  # noqa: E402
    PatientPair,
    complete_pairs,
    preprocess_protein,
    preprocess_rna_count,
    reindex_feature_columns,
    robust_zscore_rows,
)
from patient_omnipath_directed_curvature import (  # noqa: E402
    block_permutations,
    fit_model,
    freedman_lane,
    make_design,
    sign_flip_test,
)


XLSX = ROOT / "SampleID_Group.xlsx"
EXPECTED_XLSX_HASH = "E29F1D45917345AFEB74A9A645ACAA48E8197E20AFD50D8F7B2AE4D2FF4303BC"
SNF_ROOT = STUDY / "snf_patient_graph"
MULTIPLEX_ROOT = STUDY / "nt_multiplex_graph"
PRIMARY_FEATURES = 2000
PRIMARY_COMPONENTS = 10
PRIMARY_K = 8
PRIMARY_ALPHA = 0.5
PRIMARY_GAMMA = 1.0
SNF_ITERATIONS = 20


@dataclass
class PreparedData:
    metadata: list[dict[str, str]]
    pairs: list[PatientPair]
    rna_names: list[str]
    protein_names: list[str]
    rna_normal: np.ndarray
    rna_tumor: np.ndarray
    protein_normal: np.ndarray
    protein_tumor: np.ndarray
    qc: dict[str, object]


@dataclass
class GraphGeometry:
    affinity: np.ndarray
    weights: np.ndarray
    edges: list[tuple[int, int]]
    mst_added: int
    edge_curvature: np.ndarray
    node_curvature: np.ndarray
    geodesic: np.ndarray


@dataclass
class SNFBuild:
    graph: GraphGeometry
    rna_features: list[tuple[int, float]]
    protein_features: list[tuple[int, float]]
    rna_scores: np.ndarray | None
    protein_scores: np.ndarray | None
    fused_affinity: np.ndarray


@dataclass
class MultiplexBuild:
    graph: GraphGeometry
    rna_features: list[tuple[int, float]]
    protein_features: list[tuple[int, float]]
    normal_affinity: np.ndarray
    tumor_affinity: np.ndarray
    normal_edges: list[tuple[int, int]]
    tumor_edges: list[tuple[int, int]]
    pair_edge_indices: np.ndarray
    inter_weight: float


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def write_csv(path: Path, rows: Iterable[dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_data(path: Path) -> PreparedData:
    with MinimalXlsxReader(path) as workbook:
        metadata = workbook.read_metadata()
        augment_metadata(metadata)
        protein_samples, protein_labels, protein_raw = workbook.read_numeric_matrix(
            "Proteomics", 2
        )
        rna_samples, rna_labels, rna_raw = workbook.read_numeric_matrix(
            "RNASeq-Count", 1
        )

    protein_full = reindex_feature_columns(
        protein_raw, protein_samples, metadata, "Protein_ID"
    )
    protein_z_rows, protein_prevalence = preprocess_protein(protein_full, "missing")

    # RNA prevalence is label-free and is computed on all sequenced libraries.
    raw_rna = np.nan_to_num(rna_raw.astype(float), nan=0.0)
    library = np.sum(raw_rna, axis=0)
    cpm = raw_rna * (1_000_000.0 / library[None, :])
    rna_prevalence = np.sum(cpm >= 1.0, axis=1)
    rna_z_source = preprocess_rna_count(rna_raw)
    rna_z_full = reindex_feature_columns(rna_z_source, rna_samples, metadata, "RNASeq_ID")

    all_pairs = complete_pairs(metadata)
    available_rna = set(rna_samples)
    pairs = [
        pair
        for pair in all_pairs
        if metadata[pair.normal_position]["RNASeq_ID"] in available_rna
        and metadata[pair.tumor_position]["RNASeq_ID"] in available_rna
    ]
    if len(metadata) != 130 or len(all_pairs) != 64 or len(pairs) != 62:
        raise ValueError(
            f"Pair audit changed: samples={len(metadata)}, pairs={len(all_pairs)}, usable={len(pairs)}"
        )
    normal_positions = np.asarray([pair.normal_position for pair in pairs], dtype=int)
    tumor_positions = np.asarray([pair.tumor_position for pair in pairs], dtype=int)

    # Aggregate qualifying protein rows by the hospital-provided gene symbol.
    protein_groups: dict[str, list[int]] = defaultdict(list)
    for index, (_, gene) in enumerate(protein_labels):
        if gene and protein_prevalence[index] >= 0.50:
            protein_groups[gene].append(index)
    protein_names = sorted(protein_groups)
    protein_gene_z = np.vstack(
        [
            np.nanmedian(protein_z_rows[np.asarray(protein_groups[gene], dtype=int)], axis=0)
            for gene in protein_names
        ]
    )
    protein_normal = protein_gene_z[:, normal_positions]
    protein_tumor = protein_gene_z[:, tumor_positions]

    eligible_rna = np.flatnonzero(rna_prevalence >= 10)
    rna_names = [rna_labels[index][0].split(".", 1)[0] for index in eligible_rna]
    rna_normal = rna_z_full[eligible_rna][:, normal_positions]
    rna_tumor = rna_z_full[eligible_rna][:, tumor_positions]

    arrays = (protein_normal, protein_tumor, rna_normal, rna_tumor)
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("Non-finite value remains in included patient matrices")

    qc = {
        "samples": len(metadata),
        "complete_pairs": len(all_pairs),
        "usable_pairs": len(pairs),
        "dMMR": sum(pair.mmr == "dMMR" for pair in pairs),
        "pMMR": sum(pair.mmr == "pMMR" for pair in pairs),
        "protein_rows_raw": len(protein_labels),
        "protein_genes_prevalence50": len(protein_names),
        "rna_rows_raw": len(rna_labels),
        "rna_genes_cpm1_in10": len(rna_names),
    }
    return PreparedData(
        metadata,
        pairs,
        rna_names,
        protein_names,
        rna_normal,
        rna_tumor,
        protein_normal,
        protein_tumor,
        qc,
    )


def variability_score(matrix: np.ndarray) -> np.ndarray:
    q1 = np.quantile(matrix, 0.25, axis=1)
    q3 = np.quantile(matrix, 0.75, axis=1)
    score = (q3 - q1) / 1.349
    return np.where(np.isfinite(score), score, 0.0)


def select_and_embed(
    normal: np.ndarray,
    tumor: np.ndarray,
    feature_count: int,
    components: int,
    mode: str,
) -> tuple[np.ndarray, list[tuple[int, float]]]:
    if mode == "delta":
        matrix = tumor - normal
    elif mode == "combined":
        matrix = np.concatenate([normal, tumor], axis=1)
    else:
        raise ValueError(mode)
    score = variability_score(matrix)
    valid = np.flatnonzero(score > 1e-8)
    order = valid[np.argsort(-score[valid], kind="stable")]
    chosen = order[: min(feature_count, len(order))]
    if len(chosen) < components + 1:
        raise ValueError("Too few variable features for requested PCA")
    standardized = robust_zscore_rows(matrix[chosen])
    x = standardized.T
    x -= np.mean(x, axis=0, keepdims=True)
    u, singular, _ = np.linalg.svd(x, full_matrices=False)
    dimension = min(components, len(singular), x.shape[0] - 1)
    embedding = u[:, :dimension] * singular[:dimension]
    if not np.isfinite(embedding).all():
        raise ValueError("Non-finite PCA embedding")
    return embedding, [(int(index), float(score[index])) for index in chosen]


def pairwise_distance(scores: np.ndarray) -> np.ndarray:
    gram = scores @ scores.T
    norm = np.diag(gram)
    squared = norm[:, None] + norm[None, :] - 2.0 * gram
    np.maximum(squared, 0.0, out=squared)
    distance = np.sqrt(squared)
    np.fill_diagonal(distance, 0.0)
    return distance


def local_affinity(scores: np.ndarray, k: int, mu: float = 0.5) -> np.ndarray:
    distance = pairwise_distance(scores)
    n = len(distance)
    current_k = min(k, n - 1)
    nearest = np.argsort(distance, axis=1)[:, 1 : current_k + 1]
    local = np.mean(np.take_along_axis(distance, nearest, axis=1), axis=1)
    epsilon = (local[:, None] + local[None, :] + distance) / 3.0
    epsilon = np.maximum(epsilon, 1e-10)
    affinity = np.exp(-(distance * distance) / (mu * epsilon * epsilon))
    np.fill_diagonal(affinity, 0.0)
    affinity = 0.5 * (affinity + affinity.T)
    return affinity


def probability_matrix(affinity: np.ndarray) -> np.ndarray:
    row = np.sum(affinity, axis=1)
    if np.any(row <= 0):
        raise ValueError("Affinity has an empty row")
    output = affinity / (2.0 * row[:, None])
    np.fill_diagonal(output, 0.5)
    return output


def knn_kernel(affinity: np.ndarray, k: int) -> np.ndarray:
    n = len(affinity)
    current_k = min(k, n - 1)
    output = np.zeros_like(affinity)
    nearest = np.argsort(-affinity, axis=1)[:, :current_k]
    for i in range(n):
        output[i, nearest[i]] = affinity[i, nearest[i]]
    row = np.sum(output, axis=1)
    output /= row[:, None]
    return output


def snf(affinities: Sequence[np.ndarray], k: int, iterations: int) -> np.ndarray:
    if len(affinities) == 1:
        result = affinities[0].copy()
        np.fill_diagonal(result, 0.0)
        return result
    p = [probability_matrix(item) for item in affinities]
    kernels = [knn_kernel(item, k) for item in affinities]
    for _ in range(iterations):
        updated: list[np.ndarray] = []
        for index, kernel in enumerate(kernels):
            other = sum(p[j] for j in range(len(p)) if j != index) / (len(p) - 1)
            candidate = kernel @ other @ kernel.T
            candidate = 0.5 * (candidate + candidate.T)
            updated.append(probability_matrix(candidate))
        p = updated
    result = sum(p) / len(p)
    result = 0.5 * (result + result.T)
    np.fill_diagonal(result, 0.0)
    return result


def affinity_to_edges(affinity: np.ndarray, k: int) -> tuple[np.ndarray, list[tuple[int, int]], int]:
    n = len(affinity)
    normalized = affinity.copy()
    maximum = float(np.max(normalized))
    if maximum <= 0:
        raise ValueError("Degenerate fused affinity")
    normalized /= maximum
    nearest = np.argsort(-normalized, axis=1)[:, : min(k, n - 1)]
    edge_set: set[tuple[int, int]] = set()
    for i in range(n):
        for j in nearest[i]:
            if i == int(j):
                continue
            edge_set.add(tuple(sorted((i, int(j)))))
    cost = 1.0 / np.maximum(normalized, 1e-12)
    np.fill_diagonal(cost, 0.0)
    tree = minimum_spanning_tree(csr_matrix(cost)).tocoo()
    before = len(edge_set)
    for i, j in zip(tree.row, tree.col, strict=True):
        edge_set.add(tuple(sorted((int(i), int(j)))))
    edges = sorted(edge_set)
    weights = np.zeros_like(normalized)
    for i, j in edges:
        value = max(float(normalized[i, j]), 1e-8)
        weights[i, j] = weights[j, i] = value
    components, _ = connected_components(csr_matrix(weights), directed=False)
    if components != 1:
        raise AssertionError("MST-augmented graph is disconnected")
    return weights, edges, len(edge_set) - before


def transport_cost(cost: np.ndarray, supply: np.ndarray, demand: np.ndarray) -> float:
    rows, columns = cost.shape
    matrix = np.zeros((rows + columns - 1, rows * columns), dtype=float)
    for i in range(rows):
        matrix[i, i * columns : (i + 1) * columns] = 1.0
    for j in range(columns - 1):
        matrix[rows + j, j::columns] = 1.0
    marginals = np.concatenate([supply, demand[:-1]])
    result = linprog(
        cost.ravel(), A_eq=matrix, b_eq=marginals, bounds=(0.0, None), method="highs"
    )
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.fun)


def compute_orc(weights: np.ndarray, edges: Sequence[tuple[int, int]], alpha: float) -> GraphGeometry:
    if not 0 <= alpha < 1:
        raise ValueError("alpha must lie in [0,1)")
    adjacency = weights > 0
    normalized = weights / np.max(weights)
    lengths = np.zeros_like(weights)
    lengths[adjacency] = 1.0 / np.sqrt(normalized[adjacency])
    geodesic = shortest_path(csr_matrix(lengths), directed=False, unweighted=False)
    if not np.isfinite(geodesic).all():
        raise ValueError("Non-finite geodesic")
    curvature = np.empty(len(edges), dtype=float)
    for index, (left, right) in enumerate(edges):
        left_neighbors = np.flatnonzero(adjacency[left])
        right_neighbors = np.flatnonzero(adjacency[right])
        left_neighbor_mass = weights[left, left_neighbors]
        right_neighbor_mass = weights[right, right_neighbors]
        left_neighbor_mass /= np.sum(left_neighbor_mass)
        right_neighbor_mass /= np.sum(right_neighbor_mass)
        if alpha > 0:
            left_support = np.concatenate(([left], left_neighbors))
            right_support = np.concatenate(([right], right_neighbors))
            left_mass = np.concatenate(([alpha], (1.0 - alpha) * left_neighbor_mass))
            right_mass = np.concatenate(([alpha], (1.0 - alpha) * right_neighbor_mass))
        else:
            left_support = left_neighbors
            right_support = right_neighbors
            left_mass = left_neighbor_mass
            right_mass = right_neighbor_mass
        cost = geodesic[np.ix_(left_support, right_support)]
        wasserstein = transport_cost(cost, left_mass, right_mass)
        curvature[index] = 1.0 - wasserstein / geodesic[left, right]
    if not np.isfinite(curvature).all():
        raise ValueError("Non-finite ORC")
    node_numerator = np.zeros(len(weights), dtype=float)
    node_denominator = np.zeros(len(weights), dtype=float)
    for value, (left, right) in zip(curvature, edges, strict=True):
        edge_weight = weights[left, right]
        node_numerator[left] += edge_weight * value
        node_numerator[right] += edge_weight * value
        node_denominator[left] += edge_weight
        node_denominator[right] += edge_weight
    node_curvature = node_numerator / node_denominator
    return GraphGeometry(
        np.zeros_like(weights), weights, list(edges), 0, curvature, node_curvature, geodesic
    )


def finalize_graph(affinity: np.ndarray, k: int, alpha: float) -> GraphGeometry:
    weights, edges, mst_added = affinity_to_edges(affinity, k)
    geometry = compute_orc(weights, edges, alpha)
    geometry.affinity = affinity
    geometry.mst_added = mst_added
    return geometry


def build_snf_patient_graph(
    data: PreparedData,
    feature_count: int,
    components: int,
    k: int,
    alpha: float,
    modality: str = "integrated",
) -> SNFBuild:
    affinities: list[np.ndarray] = []
    rna_selected: list[tuple[int, float]] = []
    protein_selected: list[tuple[int, float]] = []
    rna_scores: np.ndarray | None = None
    protein_scores: np.ndarray | None = None
    if modality in {"integrated", "rna"}:
        rna_scores, rna_selected = select_and_embed(
            data.rna_normal, data.rna_tumor, feature_count, components, "delta"
        )
        affinities.append(local_affinity(rna_scores, k))
    if modality in {"integrated", "protein"}:
        protein_scores, protein_selected = select_and_embed(
            data.protein_normal, data.protein_tumor, feature_count, components, "delta"
        )
        affinities.append(local_affinity(protein_scores, k))
    fused = snf(affinities, k, SNF_ITERATIONS)
    graph = finalize_graph(fused, k, alpha)
    return SNFBuild(graph, rna_selected, protein_selected, rna_scores, protein_scores, fused)


def build_multiplex_graph(
    data: PreparedData,
    feature_count: int,
    components: int,
    k: int,
    alpha: float,
    gamma: float,
    modality: str = "integrated",
) -> MultiplexBuild:
    normal_affinities: list[np.ndarray] = []
    tumor_affinities: list[np.ndarray] = []
    rna_selected: list[tuple[int, float]] = []
    protein_selected: list[tuple[int, float]] = []
    n = len(data.pairs)
    if modality in {"integrated", "rna"}:
        embedding, rna_selected = select_and_embed(
            data.rna_normal, data.rna_tumor, feature_count, components, "combined"
        )
        normal_affinities.append(local_affinity(embedding[:n], k))
        tumor_affinities.append(local_affinity(embedding[n:], k))
    if modality in {"integrated", "protein"}:
        embedding, protein_selected = select_and_embed(
            data.protein_normal, data.protein_tumor, feature_count, components, "combined"
        )
        normal_affinities.append(local_affinity(embedding[:n], k))
        tumor_affinities.append(local_affinity(embedding[n:], k))
    normal_fused = snf(normal_affinities, k, SNF_ITERATIONS)
    tumor_fused = snf(tumor_affinities, k, SNF_ITERATIONS)
    normal_weights, normal_edges, normal_mst = affinity_to_edges(normal_fused, k)
    tumor_weights, tumor_edges, tumor_mst = affinity_to_edges(tumor_fused, k)
    supra = np.zeros((2 * n, 2 * n), dtype=float)
    supra[:n, :n] = normal_weights
    supra[n:, n:] = tumor_weights
    layer_values = np.concatenate(
        [
            np.asarray([normal_weights[i, j] for i, j in normal_edges]),
            np.asarray([tumor_weights[i, j] for i, j in tumor_edges]),
        ]
    )
    inter_weight = float(gamma * np.median(layer_values))
    edges: list[tuple[int, int]] = []
    edges.extend(normal_edges)
    edges.extend((i + n, j + n) for i, j in tumor_edges)
    for i in range(n):
        supra[i, i + n] = supra[i + n, i] = inter_weight
        edges.append((i, i + n))
    edges = sorted(edges)
    geometry = compute_orc(supra, edges, alpha)
    geometry.affinity = np.block(
        [
            [normal_fused, np.zeros((n, n))],
            [np.zeros((n, n)), tumor_fused],
        ]
    )
    geometry.mst_added = normal_mst + tumor_mst
    pair_lookup = {edge: index for index, edge in enumerate(edges)}
    pair_indices = np.asarray([pair_lookup[(i, i + n)] for i in range(n)], dtype=int)
    return MultiplexBuild(
        geometry,
        rna_selected,
        protein_selected,
        normal_fused,
        tumor_fused,
        normal_edges,
        tumor_edges,
        pair_indices,
        inter_weight,
    )


def scalar_models(
    values: np.ndarray, pairs: Sequence[PatientPair], count: int, seed: int
) -> dict[str, float]:
    y = np.asarray(values, dtype=float)[:, None]
    design, names = make_design(pairs)
    if names[:3] != ["intercept", "dMMR", "EO"]:
        raise AssertionError(names)
    mmr = fit_model(y, design, 1)
    onset = fit_model(y, design, 2)
    onset_blocks = ["EO" if pair.patient_id.startswith("E") else "LO" for pair in pairs]
    mmr_blocks = [pair.mmr for pair in pairs]
    mmr_perm = block_permutations(onset_blocks, count, seed + 1)
    onset_perm = block_permutations(mmr_blocks, count, seed + 2)
    mmr_p, _ = freedman_lane(y, design, 1, mmr_perm, mmr.t_ols)
    onset_p, _ = freedman_lane(y, design, 2, onset_perm, onset.t_ols)
    return {
        "mmr_beta": float(mmr.beta[0]),
        "mmr_se_hc3": float(mmr.se_hc3[0]),
        "mmr_ci_low": float(mmr.ci_low[0]),
        "mmr_ci_high": float(mmr.ci_high[0]),
        "mmr_p": float(mmr_p[0]),
        "onset_beta": float(onset.beta[0]),
        "onset_se_hc3": float(onset.se_hc3[0]),
        "onset_ci_low": float(onset.ci_low[0]),
        "onset_ci_high": float(onset.ci_high[0]),
        "onset_p": float(onset_p[0]),
    }


def paired_test(values: np.ndarray, count: int, seed: int) -> dict[str, float]:
    observed, p, _ = sign_flip_test(np.asarray(values)[:, None], count, seed)
    n = len(values)
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / math.sqrt(n))
    # The report labels this normal-approximation interval as descriptive.
    return {
        "mean": mean,
        "se": se,
        "ci_low_descriptive": mean - 1.96 * se,
        "ci_high_descriptive": mean + 1.96 * se,
        "t": float(observed[0]),
        "p_signflip": float(p[0]),
    }


def edge_homophily(
    graph: GraphGeometry,
    labels: Sequence[str],
    blocks: Sequence[str],
    count: int,
    seed: int,
) -> dict[str, float]:
    label_array = np.asarray(labels)
    left = np.asarray([edge[0] for edge in graph.edges], dtype=int)
    right = np.asarray([edge[1] for edge in graph.edges], dtype=int)
    edge_weight = graph.weights[left, right]

    def statistic(current: np.ndarray) -> float:
        same = (current[left] == current[right]).astype(float)
        return float(np.dot(edge_weight, same) / np.sum(edge_weight))

    observed = statistic(label_array)
    permutations = block_permutations(blocks, count, seed)
    permuted = label_array[permutations]
    null = (permuted[:, left] == permuted[:, right]) @ edge_weight / np.sum(edge_weight)
    center = float(np.mean(null))
    spread = float(np.std(null, ddof=1))
    p = (1.0 + float(np.sum(np.abs(null - center) >= abs(observed - center) - 1e-12))) / (
        count + 1.0
    )
    return {
        "observed_same_weight_fraction": observed,
        "permutation_mean": center,
        "permutation_sd": spread,
        "z": (observed - center) / spread if spread > 0 else 0.0,
        "p_two_sided": p,
    }


def leave_one_out_beta(
    values: np.ndarray, pairs: Sequence[PatientPair], coefficient: int = 1
) -> dict[str, float]:
    design, _ = make_design(pairs)
    beta: list[float] = []
    for index in range(len(values)):
        reduced_y = np.delete(values, index)[:, None]
        reduced_design = np.delete(design, index, axis=0)
        current = fit_model(reduced_y, reduced_design, coefficient)
        beta.append(float(current.beta[0]))
    full = float(fit_model(values[:, None], design, coefficient).beta[0])
    full_sign = np.sign(full)
    return {
        "full_beta": full,
        "loo_min": min(beta),
        "loo_max": max(beta),
        "loo_sign_stability": float(np.mean(np.sign(beta) == full_sign)),
    }


def edge_jaccard(left: Sequence[tuple[int, int]], right: Sequence[tuple[int, int]]) -> float:
    a, b = set(left), set(right)
    return len(a & b) / len(a | b)


def safe_spearman(left: np.ndarray, right: np.ndarray) -> float:
    result = spearmanr(left, right)
    value = float(result.statistic)
    return value if np.isfinite(value) else 0.0


def snf_variants() -> list[dict[str, object]]:
    return [
        {"variant": "primary", "features": 2000, "components": 10, "k": 8, "alpha": 0.5, "modality": "integrated"},
        {"variant": "features_500", "features": 500, "components": 10, "k": 8, "alpha": 0.5, "modality": "integrated"},
        {"variant": "features_1000", "features": 1000, "components": 10, "k": 8, "alpha": 0.5, "modality": "integrated"},
        {"variant": "components_5", "features": 2000, "components": 5, "k": 8, "alpha": 0.5, "modality": "integrated"},
        {"variant": "components_15", "features": 2000, "components": 15, "k": 8, "alpha": 0.5, "modality": "integrated"},
        {"variant": "k_5", "features": 2000, "components": 10, "k": 5, "alpha": 0.5, "modality": "integrated"},
        {"variant": "k_12", "features": 2000, "components": 10, "k": 12, "alpha": 0.5, "modality": "integrated"},
        {"variant": "alpha_0", "features": 2000, "components": 10, "k": 8, "alpha": 0.0, "modality": "integrated"},
        {"variant": "alpha_075", "features": 2000, "components": 10, "k": 8, "alpha": 0.75, "modality": "integrated"},
        {"variant": "rna_only", "features": 2000, "components": 10, "k": 8, "alpha": 0.5, "modality": "rna"},
        {"variant": "protein_only", "features": 2000, "components": 10, "k": 8, "alpha": 0.5, "modality": "protein"},
    ]


def multiplex_variants() -> list[dict[str, object]]:
    base = {"features": 2000, "components": 10, "k": 8, "alpha": 0.5, "gamma": 1.0, "modality": "integrated"}
    variants = [{"variant": "primary", **base}]
    for name, key, value in [
        ("features_500", "features", 500),
        ("features_1000", "features", 1000),
        ("components_5", "components", 5),
        ("components_15", "components", 15),
        ("k_5", "k", 5),
        ("k_12", "k", 12),
        ("alpha_0", "alpha", 0.0),
        ("alpha_075", "alpha", 0.75),
        ("gamma_05", "gamma", 0.5),
        ("gamma_2", "gamma", 2.0),
        ("rna_only", "modality", "rna"),
        ("protein_only", "modality", "protein"),
    ]:
        current = dict(base)
        current[key] = value
        variants.append({"variant": name, **current})
    return variants


def selected_feature_rows(
    selected: Sequence[tuple[int, float]], names: Sequence[str], modality: str
) -> list[dict[str, object]]:
    return [
        {"modality": modality, "rank": rank, "feature": names[index], "variability_score": score}
        for rank, (index, score) in enumerate(selected, 1)
    ]


def spectral_layout(weights: np.ndarray) -> np.ndarray:
    degree = np.sum(weights, axis=1)
    inv = np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    laplacian = np.eye(len(weights)) - inv[:, None] * weights * inv[None, :]
    values, vectors = np.linalg.eigh(laplacian)
    order = np.argsort(values)
    if len(weights) >= 3:
        coordinates = vectors[:, order[1:3]]
    else:
        coordinates = np.column_stack([vectors[:, order[1]], np.zeros(len(weights))])
    return coordinates


def scale_points(points: np.ndarray, x: float, y: float, width: float, height: float) -> np.ndarray:
    minimum = np.min(points, axis=0)
    maximum = np.max(points, axis=0)
    span = np.maximum(maximum - minimum, 1e-9)
    normalized = (points - minimum) / span
    return np.column_stack([x + normalized[:, 0] * width, y + normalized[:, 1] * height])


def svg_text(x: float, y: float, value: str, size: int = 15, color: str = "#243447", anchor: str = "start", bold: bool = False) -> str:
    weight = "700" if bold else "400"
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="Microsoft YaHei,Arial" font-size="{size}" font-weight="{weight}" fill="{color}">{html.escape(value)}</text>'


def write_snf_svg(path: Path, graph: GraphGeometry, data: PreparedData, stats: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    points = scale_points(spectral_layout(graph.weights), 70, 110, 660, 500)
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="680" viewBox="0 0 1200 680">', '<rect width="1200" height="680" fill="white"/>']
    pieces.append(svg_text(45, 42, "本院配对 RNA–蛋白 SNF 患者图", 27, bold=True))
    pieces.append(svg_text(45, 70, "节点=患者；距离来自 T−N 多组学变化；颜色仅用于建图后的标注", 15, "#68727D"))
    for i, j in graph.edges:
        opacity = 0.08 + 0.28 * graph.weights[i, j]
        pieces.append(f'<line x1="{points[i,0]:.1f}" y1="{points[i,1]:.1f}" x2="{points[j,0]:.1f}" y2="{points[j,1]:.1f}" stroke="#7A8793" stroke-width="{0.4+1.5*graph.weights[i,j]:.2f}" opacity="{opacity:.2f}"/>')
    node_min, node_max = float(np.min(graph.node_curvature)), float(np.max(graph.node_curvature))
    for index, pair in enumerate(data.pairs):
        color = "#D73027" if pair.mmr == "dMMR" else "#4575B4"
        stroke = "#111827" if pair.patient_id.startswith("E") else "#FFFFFF"
        pieces.append(f'<circle cx="{points[index,0]:.1f}" cy="{points[index,1]:.1f}" r="7" fill="{color}" stroke="{stroke}" stroke-width="1.4"/>')
        if pair.mmr == "dMMR":
            pieces.append(svg_text(points[index,0]+9, points[index,1]-7, pair.patient_id, 10, color))
    pieces.append(svg_text(800, 130, "主要节点曲率模型", 21, bold=True))
    pieces.append(svg_text(800, 180, f"dMMR系数 β = {stats['mmr_beta']:+.4f}", 19))
    pieces.append(svg_text(800, 215, f"HC3 95% CI [{stats['mmr_ci_low']:+.4f}, {stats['mmr_ci_high']:+.4f}]", 16))
    pieces.append(svg_text(800, 250, f"分层置换 p = {stats['mmr_p']:.4f}", 18, "#D55E00", bold=True))
    pieces.append(svg_text(800, 310, f"节点曲率范围 [{node_min:+.3f}, {node_max:+.3f}]", 16, "#68727D"))
    pieces.append(svg_text(800, 360, "红=dMMR，蓝=pMMR", 15))
    pieces.append(svg_text(800, 390, "黑边框=EO，白边框=LO", 15))
    pieces.append(svg_text(45, 655, "图位置为谱布局，仅用于显示；MMR/EO标签未参与构图。", 13, "#68727D"))
    pieces.append('</svg>')
    path.write_text("".join(pieces), encoding="utf-8")


def write_multiplex_svg(path: Path, build: MultiplexBuild, data: PreparedData, delta: np.ndarray, stats: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(data.pairs)
    normal_points = scale_points(spectral_layout(build.graph.weights[:n, :n]), 70, 135, 420, 440)
    tumor_points = scale_points(spectral_layout(build.graph.weights[n:, n:]), 670, 135, 420, 440)
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="700" viewBox="0 0 1200 700">', '<rect width="1200" height="700" fill="white"/>']
    pieces.append(svg_text(45, 42, "本院 N/T 双层患者图", 27, bold=True))
    pieces.append(svg_text(280, 100, "癌旁 N 层", 21, "#0072B2", "middle", True))
    pieces.append(svg_text(880, 100, "肿瘤 T 层", 21, "#D55E00", "middle", True))
    for i, j in build.normal_edges:
        pieces.append(f'<line x1="{normal_points[i,0]:.1f}" y1="{normal_points[i,1]:.1f}" x2="{normal_points[j,0]:.1f}" y2="{normal_points[j,1]:.1f}" stroke="#7A8793" stroke-width="0.8" opacity="0.25"/>')
    for i, j in build.tumor_edges:
        pieces.append(f'<line x1="{tumor_points[i,0]:.1f}" y1="{tumor_points[i,1]:.1f}" x2="{tumor_points[j,0]:.1f}" y2="{tumor_points[j,1]:.1f}" stroke="#7A8793" stroke-width="0.8" opacity="0.25"/>')
    for index, pair in enumerate(data.pairs):
        pieces.append(f'<line x1="{normal_points[index,0]:.1f}" y1="{normal_points[index,1]:.1f}" x2="{tumor_points[index,0]:.1f}" y2="{tumor_points[index,1]:.1f}" stroke="#B0B7BE" stroke-width="0.7" stroke-dasharray="3,4" opacity="0.18"/>')
        color = "#D73027" if pair.mmr == "dMMR" else "#4575B4"
        for points in (normal_points, tumor_points):
            pieces.append(f'<circle cx="{points[index,0]:.1f}" cy="{points[index,1]:.1f}" r="5.5" fill="{color}" stroke="white" stroke-width="0.8"/>')
        if pair.mmr == "dMMR":
            pieces.append(svg_text(tumor_points[index,0]+7, tumor_points[index,1]-6, pair.patient_id, 9, color))
    pieces.append(svg_text(600, 610, f"平均 ΔK=T−N：{np.mean(delta):+.5f}，配对置换 p={stats['paired_p']:.4f}", 18, "#243447", "middle", True))
    pieces.append(svg_text(600, 642, f"dMMR 对 ΔK 的调整系数：{stats['mmr_beta']:+.5f}，p={stats['mmr_p']:.4f}", 17, "#D55E00", "middle"))
    pieces.append(svg_text(45, 680, "虚线仅表示同一患者的 N/T 配对；它不是时间因果边。", 13, "#68727D"))
    pieces.append('</svg>')
    path.write_text("".join(pieces), encoding="utf-8")


def render_svg(svg: Path, png: Path) -> None:
    png.parent.mkdir(parents=True, exist_ok=True)
    document = fitz.open(stream=svg.read_bytes(), filetype="svg")
    pixmap = document[0].get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False)
    pixmap.save(png)
    document.close()


def snf_analysis(data: PreparedData, permutations: int, seed: int) -> dict[str, object]:
    result_root = SNF_ROOT / "results"
    qc_root = SNF_ROOT / "qc"
    result_root.mkdir(parents=True, exist_ok=True)
    primary: SNFBuild | None = None
    primary_stats: dict[str, float] | None = None
    primary_homophily_mmr: dict[str, float] | None = None
    primary_homophily_onset: dict[str, float] | None = None
    onset = ["EO" if pair.patient_id.startswith("E") else "LO" for pair in data.pairs]
    mmr = [pair.mmr for pair in data.pairs]
    rows: list[dict[str, object]] = []
    for specification in snf_variants():
        build = build_snf_patient_graph(
            data,
            int(specification["features"]),
            int(specification["components"]),
            int(specification["k"]),
            float(specification["alpha"]),
            str(specification["modality"]),
        )
        model = scalar_models(build.graph.node_curvature, data.pairs, permutations, seed)
        homophily_mmr = edge_homophily(build.graph, mmr, onset, permutations, seed + 20)
        homophily_onset = edge_homophily(build.graph, onset, mmr, permutations, seed + 21)
        if specification["variant"] == "primary":
            primary = build
            primary_stats = model
            primary_homophily_mmr = homophily_mmr
            primary_homophily_onset = homophily_onset
        assert primary is not None
        row = dict(specification)
        row.update(model)
        row.update(
            {
                "nodes": len(data.pairs),
                "edges": len(build.graph.edges),
                "mst_added": build.graph.mst_added,
                "mean_edge_curvature": float(np.mean(build.graph.edge_curvature)),
                "mean_node_curvature": float(np.mean(build.graph.node_curvature)),
                "mmr_homophily": homophily_mmr["observed_same_weight_fraction"],
                "mmr_homophily_p": homophily_mmr["p_two_sided"],
                "onset_homophily": homophily_onset["observed_same_weight_fraction"],
                "onset_homophily_p": homophily_onset["p_two_sided"],
                "edge_jaccard_vs_primary": edge_jaccard(primary.graph.edges, build.graph.edges),
                "node_curvature_spearman_vs_primary": safe_spearman(
                    primary.graph.node_curvature, build.graph.node_curvature
                ),
            }
        )
        rows.append(row)
    assert (
        primary is not None
        and primary_stats is not None
        and primary_homophily_mmr is not None
        and primary_homophily_onset is not None
    )

    # Deterministic construction self-audit.
    repeat = build_snf_patient_graph(data, 2000, 10, 8, 0.5, "integrated")
    if not np.array_equal(primary.graph.weights, repeat.graph.weights) or not np.allclose(
        primary.graph.edge_curvature, repeat.graph.edge_curvature, atol=1e-12
    ):
        raise AssertionError("SNF primary reconstruction is not deterministic")

    homophily_mmr = primary_homophily_mmr
    homophily_onset = primary_homophily_onset
    loo = leave_one_out_beta(primary.graph.node_curvature, data.pairs)

    patient_rows = []
    degree = np.sum(primary.graph.weights > 0, axis=1)
    weighted_degree = np.sum(primary.graph.weights, axis=1)
    for index, pair in enumerate(data.pairs):
        patient_rows.append(
            {
                "patient_id": pair.patient_id,
                "MMR": pair.mmr,
                "onset": "EO" if pair.patient_id.startswith("E") else "LO",
                "Tstage": pair.stratum.split("|", 1)[1],
                "degree": int(degree[index]),
                "weighted_degree": float(weighted_degree[index]),
                "node_curvature": float(primary.graph.node_curvature[index]),
            }
        )
    edge_rows = [
        {
            "patient_u": data.pairs[i].patient_id,
            "patient_v": data.pairs[j].patient_id,
            "weight": float(primary.graph.weights[i, j]),
            "length": float(1.0 / math.sqrt(primary.graph.weights[i, j] / np.max(primary.graph.weights))),
            "orc": float(primary.graph.edge_curvature[index]),
            "same_MMR": int(data.pairs[i].mmr == data.pairs[j].mmr),
            "same_onset": int(data.pairs[i].patient_id[0] == data.pairs[j].patient_id[0]),
        }
        for index, (i, j) in enumerate(primary.graph.edges)
    ]
    write_csv(result_root / "patient_nodes.csv", patient_rows, list(patient_rows[0]))
    write_csv(result_root / "graph_edges.csv", edge_rows, list(edge_rows[0]))
    write_csv(result_root / "sensitivity.csv", rows, list(rows[0]))
    feature_rows = selected_feature_rows(primary.rna_features, data.rna_names, "RNA")
    feature_rows += selected_feature_rows(primary.protein_features, data.protein_names, "protein")
    write_csv(result_root / "selected_features.csv", feature_rows, list(feature_rows[0]))
    np.savez_compressed(
        result_root / "graph_arrays.npz",
        affinity=primary.fused_affinity,
        weights=primary.graph.weights,
        edge_curvature=primary.graph.edge_curvature,
        node_curvature=primary.graph.node_curvature,
        patient_ids=np.asarray([pair.patient_id for pair in data.pairs]),
    )
    statistics = {
        **primary_stats,
        "mmr_homophily": homophily_mmr,
        "onset_homophily": homophily_onset,
        "leave_one_out_mmr": loo,
    }
    (result_root / "statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_snf_svg(qc_root / "snf_patient_graph.svg", primary.graph, data, primary_stats)
    render_svg(qc_root / "snf_patient_graph.svg", qc_root / "snf_patient_graph.png")

    lines = [
        "# SNF 患者图自动结果摘要",
        "",
        "证据等级：`experimental / single-centre / data-derived topology`。",
        "",
        f"主图含 {len(data.pairs)} 个患者节点、{len(primary.graph.edges)} 条边；MST 补连 {primary.graph.mst_added} 条。",
        f"节点曲率 dMMR 调整系数为 {primary_stats['mmr_beta']:+.6f}，HC3 95% CI "
        f"[{primary_stats['mmr_ci_low']:+.6f},{primary_stats['mmr_ci_high']:+.6f}]，分层置换 p={primary_stats['mmr_p']:.6f}。",
        f"EO 调整系数为 {primary_stats['onset_beta']:+.6f}，p={primary_stats['onset_p']:.6f}。",
        f"MMR 同配边权比例 {homophily_mmr['observed_same_weight_fraction']:.6f}，置换 p={homophily_mmr['p_two_sided']:.6f}。",
        f"逐患者留一 dMMR beta 范围 [{loo['loo_min']:+.6f},{loo['loo_max']:+.6f}]，方向稳定率 {loo['loo_sign_stability']:.3f}。",
        "",
        "完整参数审计见 `sensitivity.csv`。这里的曲率描述患者变化模式，不是分子调控曲率。",
    ]
    (result_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "primary": primary,
        "stats": primary_stats,
        "homophily_mmr": homophily_mmr,
        "homophily_onset": homophily_onset,
        "loo": loo,
        "sensitivity": rows,
    }


def multiplex_analysis(data: PreparedData, permutations: int, seed: int) -> dict[str, object]:
    result_root = MULTIPLEX_ROOT / "results"
    qc_root = MULTIPLEX_ROOT / "qc"
    result_root.mkdir(parents=True, exist_ok=True)
    primary: MultiplexBuild | None = None
    primary_delta: np.ndarray | None = None
    primary_stats: dict[str, float] | None = None
    rows: list[dict[str, object]] = []
    n = len(data.pairs)
    for specification in multiplex_variants():
        build = build_multiplex_graph(
            data,
            int(specification["features"]),
            int(specification["components"]),
            int(specification["k"]),
            float(specification["alpha"]),
            float(specification["gamma"]),
            str(specification["modality"]),
        )
        delta = build.graph.node_curvature[n:] - build.graph.node_curvature[:n]
        paired = paired_test(delta, permutations, seed + 30)
        model = scalar_models(delta, data.pairs, permutations, seed + 31)
        pair_model = scalar_models(
            build.graph.edge_curvature[build.pair_edge_indices], data.pairs, permutations, seed + 32
        )
        if specification["variant"] == "primary":
            primary, primary_delta, primary_stats = build, delta, model
        assert primary is not None and primary_delta is not None
        row = dict(specification)
        row.update(model)
        row.update(
            {
                "paired_mean_deltaK": paired["mean"],
                "paired_p": paired["p_signflip"],
                "pair_edge_mmr_beta": pair_model["mmr_beta"],
                "pair_edge_mmr_p": pair_model["mmr_p"],
                "nodes": 2 * n,
                "edges": len(build.graph.edges),
                "normal_edges": len(build.normal_edges),
                "tumor_edges": len(build.tumor_edges),
                "mst_added": build.graph.mst_added,
                "inter_weight": build.inter_weight,
                "edge_jaccard_vs_primary": edge_jaccard(primary.graph.edges, build.graph.edges),
                "deltaK_spearman_vs_primary": safe_spearman(primary_delta, delta),
            }
        )
        rows.append(row)
    assert primary is not None and primary_delta is not None and primary_stats is not None

    repeat = build_multiplex_graph(data, 2000, 10, 8, 0.5, 1.0, "integrated")
    if not np.array_equal(primary.graph.weights, repeat.graph.weights) or not np.allclose(
        primary.graph.edge_curvature, repeat.graph.edge_curvature, atol=1e-12
    ):
        raise AssertionError("Multiplex primary reconstruction is not deterministic")

    overall = paired_test(primary_delta, permutations, seed + 30)
    pair_curvature = primary.graph.edge_curvature[primary.pair_edge_indices]
    pair_stats = scalar_models(pair_curvature, data.pairs, permutations, seed + 32)
    loo = leave_one_out_beta(primary_delta, data.pairs)

    patient_rows = []
    for index, pair in enumerate(data.pairs):
        patient_rows.append(
            {
                "patient_id": pair.patient_id,
                "MMR": pair.mmr,
                "onset": "EO" if pair.patient_id.startswith("E") else "LO",
                "Tstage": pair.stratum.split("|", 1)[1],
                "node_curvature_N": float(primary.graph.node_curvature[index]),
                "node_curvature_T": float(primary.graph.node_curvature[index + n]),
                "deltaK_T_minus_N": float(primary_delta[index]),
                "pair_edge_curvature": float(pair_curvature[index]),
            }
        )
    edge_type = []
    pair_index_set = set(primary.pair_edge_indices.tolist())
    normal_set = {tuple(sorted(edge)) for edge in primary.normal_edges}
    tumor_set = {tuple(sorted((i + n, j + n))) for i, j in primary.tumor_edges}
    for index, (i, j) in enumerate(primary.graph.edges):
        if index in pair_index_set:
            kind = "pair"
        elif (i, j) in normal_set:
            kind = "N_layer"
        elif (i, j) in tumor_set:
            kind = "T_layer"
        else:
            raise AssertionError((i, j))
        edge_type.append(
            {
                "edge_type": kind,
                "node_u": f"{data.pairs[i if i < n else i-n].patient_id}-{'N' if i < n else 'T'}",
                "node_v": f"{data.pairs[j if j < n else j-n].patient_id}-{'N' if j < n else 'T'}",
                "weight": float(primary.graph.weights[i, j]),
                "orc": float(primary.graph.edge_curvature[index]),
            }
        )
    write_csv(result_root / "patient_pair_metrics.csv", patient_rows, list(patient_rows[0]))
    write_csv(result_root / "graph_edges.csv", edge_type, list(edge_type[0]))
    write_csv(result_root / "sensitivity.csv", rows, list(rows[0]))
    feature_rows = selected_feature_rows(primary.rna_features, data.rna_names, "RNA")
    feature_rows += selected_feature_rows(primary.protein_features, data.protein_names, "protein")
    write_csv(result_root / "selected_features.csv", feature_rows, list(feature_rows[0]))
    np.savez_compressed(
        result_root / "graph_arrays.npz",
        weights=primary.graph.weights,
        edge_curvature=primary.graph.edge_curvature,
        node_curvature=primary.graph.node_curvature,
        normal_affinity=primary.normal_affinity,
        tumor_affinity=primary.tumor_affinity,
        deltaK=primary_delta,
        pair_edge_curvature=pair_curvature,
        patient_ids=np.asarray([pair.patient_id for pair in data.pairs]),
    )
    statistics = {
        "overall_deltaK": overall,
        "deltaK_models": primary_stats,
        "pair_edge_models": pair_stats,
        "leave_one_out_mmr": loo,
        "mean_pair_edge_curvature": float(np.mean(pair_curvature)),
        "mean_N_node_curvature": float(np.mean(primary.graph.node_curvature[:n])),
        "mean_T_node_curvature": float(np.mean(primary.graph.node_curvature[n:])),
    }
    (result_root / "statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_stats = dict(primary_stats)
    plot_stats["paired_p"] = overall["p_signflip"]
    write_multiplex_svg(qc_root / "nt_multiplex_graph.svg", primary, data, primary_delta, plot_stats)
    render_svg(qc_root / "nt_multiplex_graph.svg", qc_root / "nt_multiplex_graph.png")

    lines = [
        "# N/T 双层患者图自动结果摘要",
        "",
        "证据等级：`experimental / single-centre / data-derived topology`。",
        "",
        f"主图含 {2*n} 个组织节点、{len(primary.graph.edges)} 条边，其中 N 层 {len(primary.normal_edges)}、T 层 {len(primary.tumor_edges)}、配对边 {n}。",
        f"平均 ΔK=T−N 为 {overall['mean']:+.6f}，描述性95%区间 [{overall['ci_low_descriptive']:+.6f},{overall['ci_high_descriptive']:+.6f}]，配对符号翻转 p={overall['p_signflip']:.6f}。",
        f"ΔK 的 dMMR 调整系数为 {primary_stats['mmr_beta']:+.6f}，HC3 95% CI [{primary_stats['mmr_ci_low']:+.6f},{primary_stats['mmr_ci_high']:+.6f}]，分层置换 p={primary_stats['mmr_p']:.6f}。",
        f"配对边曲率的 dMMR 系数为 {pair_stats['mmr_beta']:+.6f}，p={pair_stats['mmr_p']:.6f}。",
        f"逐患者留一 ΔK dMMR beta 范围 [{loo['loo_min']:+.6f},{loo['loo_max']:+.6f}]，方向稳定率 {loo['loo_sign_stability']:.3f}。",
        "",
        "完整参数审计见 `sensitivity.csv`。跨层边只表示同一患者配对，不表示时间因果。",
    ]
    (result_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "primary": primary,
        "delta": primary_delta,
        "overall": overall,
        "stats": primary_stats,
        "pair_stats": pair_stats,
        "loo": loo,
        "sensitivity": rows,
    }


def self_test() -> None:
    scores = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    affinity = local_affinity(scores, 2)
    assert np.allclose(affinity, affinity.T) and np.all(np.diag(affinity) == 0)
    fused = snf([affinity, affinity], 2, 3)
    assert np.allclose(fused, fused.T)
    weights = np.asarray([[0.0, 1.0], [1.0, 0.0]])
    geometry = compute_orc(weights, [(0, 1)], 0.5)
    if abs(geometry.edge_curvature[0] - 1.0) > 1e-10:
        raise AssertionError(geometry.edge_curvature)
    # Deterministic blocked permutations.
    first = block_permutations(["A", "A", "B", "B"], 50, 123)
    second = block_permutations(["A", "A", "B", "B"], 50, 123)
    assert np.array_equal(first, second)
    print("All patient-graph, SNF, ORC and permutation self-tests passed.")


def write_global_manifest(
    data: PreparedData,
    snf_result: dict[str, object],
    multiplex_result: dict[str, object],
    permutations: int,
    seed: int,
    runtime: float,
    input_hash: str,
) -> None:
    manifest = {
        "status": "experimental",
        "labels_used_in_graph_construction": False,
        "input_xlsx_sha256": input_hash,
        "data_qc": data.qc,
        "primary_parameters": {
            "features_per_modality": 2000,
            "pca_components": 10,
            "k": 8,
            "alpha": 0.5,
            "snf_iterations": 20,
            "multiplex_gamma": 1.0,
        },
        "permutations": permutations,
        "seed": seed,
        "analysis_seeds": {
            "snf_base": seed,
            "multiplex_base": seed + 100,
        },
        "snf": {
            "nodes": len(data.pairs),
            "edges": len(snf_result["primary"].graph.edges),
            "stats": snf_result["stats"],
        },
        "multiplex": {
            "nodes": 2 * len(data.pairs),
            "edges": len(multiplex_result["primary"].graph.edges),
            "overall": multiplex_result["overall"],
            "stats": multiplex_result["stats"],
        },
        "runtime_seconds": runtime,
        "python": sys.version,
        "numpy": np.__version__,
    }
    (STUDY / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", type=Path, default=XLSX)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260827)
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.test_only:
        return
    observed_hash = sha256(args.xlsx)
    if not args.skip_hash_check and observed_hash != EXPECTED_XLSX_HASH:
        raise ValueError(f"XLSX hash mismatch: {observed_hash}")
    if args.permutations < 999:
        raise ValueError("At least 999 permutations required")
    start = time.perf_counter()
    print("Preparing paired RNA/protein matrices", flush=True)
    data = prepare_data(args.xlsx)
    print(f"Usable pairs={len(data.pairs)}; data QC={data.qc}", flush=True)
    print("Running SNF patient graph and sensitivity audit", flush=True)
    snf_result = snf_analysis(data, args.permutations, args.seed)
    print("Running N/T multiplex graph and sensitivity audit", flush=True)
    multiplex_result = multiplex_analysis(data, args.permutations, args.seed + 100)
    runtime = time.perf_counter() - start
    write_global_manifest(
        data,
        snf_result,
        multiplex_result,
        args.permutations,
        args.seed,
        runtime,
        observed_hash,
    )
    print(f"Completed in {runtime:.1f}s; outputs: {STUDY}", flush=True)


if __name__ == "__main__":
    main()
