#!/usr/bin/env python
"""Patient-level paired molecular-network Ollivier--Ricci analysis.

The frozen protocol is notes/formal_analysis_protocol.md.  This script keeps a
single Reactome topology for every tissue, computes one weighted graph per
patient tissue, forms within-patient T-N curvature changes, and tests the MMR
coefficient with covariate adjustment and Freedman--Lane permutations.

All results are exploratory until independently replicated.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.stats import t as student_t

from curvature_pilot import MinimalXlsxReader, augment_metadata
from feature_network_curvature import (
    REACTOME_SHA256,
    SEED_GENES,
    PatientPair,
    build_matrix_graph,
    complete_pairs,
    file_sha256,
    min_seed_distances,
    nodes_within_radius,
    orco_weighted_geodesic,
    parse_reactome,
    preprocess_protein,
    preprocess_rna_count,
    reindex_feature_columns,
    seed_component,
    self_test as feature_self_test,
    weighted_orc,
)


@dataclass(frozen=True)
class Variant:
    name: str
    modality: str
    alpha: float
    distance_mode: str


VARIANTS = {
    item.name: item
    for item in (
        Variant("integrated_orco_a0", "integrated", 0.0, "orco"),
        Variant("integrated_orco_a05", "integrated", 0.5, "orco"),
        Variant("integrated_hop_a0", "integrated", 0.0, "hop"),
        Variant("protein_orco_a0", "protein", 0.0, "orco"),
        Variant("rna_orco_a0", "rna", 0.0, "orco"),
    )
}


@dataclass
class PreparedData:
    metadata: list[dict[str, str]]
    nodes: list[str]
    gene_by_protein: dict[str, str]
    mapped_ensembl: dict[str, list[str]]
    adjacency: np.ndarray
    edges: list[tuple[int, int]]
    seed_positions: list[int]
    seed_distance: np.ndarray
    protein_z: np.ndarray
    rna_z: np.ndarray
    pairs: list[PatientPair]
    protein_prevalence: np.ndarray
    protein_position: dict[str, int]
    reactome_source_rows: int


@dataclass
class LinearStats:
    beta: np.ndarray
    se_hc3: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    t_ols: np.ndarray
    dof: int
    rank: int


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_csv_gz(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    output = np.full(p.shape, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(p))
    if finite.size == 0:
        return output
    order = finite[np.argsort(p[finite])]
    ranked = p[order] * finite.size / np.arange(1, finite.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    output[order] = np.minimum(ranked, 1.0)
    return output


def prepare_data(
    xlsx: Path,
    reactome_path: Path,
    radius: int,
    protein_zero_mode: str,
    skip_hash_check: bool,
) -> PreparedData:
    if not skip_hash_check:
        observed_hash = file_sha256(reactome_path)
        if observed_hash != REACTOME_SHA256:
            raise ValueError(
                f"Reactome SHA-256 mismatch: {observed_hash} != {REACTOME_SHA256}"
            )

    print("Reading metadata, proteomics and RNA counts", flush=True)
    with MinimalXlsxReader(xlsx) as workbook:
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
        protein_full, protein_zero_mode
    )
    del protein_raw, rna_raw, rna_z_source, protein_full

    print("Freezing the measured Reactome MMR-radius topology", flush=True)
    network = parse_reactome(reactome_path, set(protein_ids))
    gene_to_protein = {
        gene: protein for protein, gene in gene_by_protein.items() if gene
    }
    missing_seeds = [gene for gene in SEED_GENES if gene not in gene_to_protein]
    if missing_seeds:
        raise ValueError(f"Missing measured MMR seed proteins: {missing_seeds}")
    seeds = [gene_to_protein[gene] for gene in SEED_GENES]
    radius_nodes = nodes_within_radius(network.adjacency, seeds, radius)
    quality_nodes = {
        protein
        for protein in radius_nodes
        if protein_prevalence[protein_position[protein]] >= 0.50
        and bool(network.ensembl_by_uniprot.get(protein, set()) & set(rna_ids))
    }
    quality_nodes.update(seeds)
    selected_nodes = seed_component(quality_nodes, network.adjacency, seeds)
    nodes = sorted(
        selected_nodes, key=lambda protein: (gene_by_protein[protein], protein)
    )
    selected_annotations = {
        edge: annotation
        for edge, annotation in network.edges.items()
        if edge[0] in selected_nodes and edge[1] in selected_nodes
    }
    adjacency, edges, node_position = build_matrix_graph(nodes, selected_annotations)
    hop_geodesic = shortest_path(
        csr_matrix(adjacency.astype(float)), directed=False, unweighted=True
    )
    if not np.all(np.isfinite(hop_geodesic)):
        raise ValueError("Frozen Reactome topology is disconnected")
    seed_positions = [node_position[seed] for seed in seeds]
    seed_distance = min_seed_distances(adjacency, seed_positions)

    protein_z = np.vstack(
        [protein_z_full[protein_position[protein]] for protein in nodes]
    )
    node_rna_rows: list[np.ndarray] = []
    mapped_ensembl: dict[str, list[str]] = {}
    rna_id_set = set(rna_ids)
    for protein in nodes:
        identifiers = sorted(
            network.ensembl_by_uniprot.get(protein, set()) & rna_id_set
        )
        if not identifiers:
            raise ValueError(f"No RNA mapping for selected protein {protein}")
        mapped_ensembl[protein] = identifiers
        rows = np.vstack([rna_z_full[rna_position[item]] for item in identifiers])
        aggregated = np.full(rows.shape[1], np.nan, dtype=float)
        usable = np.any(np.isfinite(rows), axis=0)
        aggregated[usable] = np.nanmedian(rows[:, usable], axis=0)
        node_rna_rows.append(aggregated)
    rna_z = np.vstack(node_rna_rows)

    pairs = complete_pairs(metadata)
    labels = {pair.mmr for pair in pairs}
    counts = {label: sum(pair.mmr == label for pair in pairs) for label in labels}
    if counts != {"pMMR": 51, "dMMR": 13}:
        raise ValueError(f"Unexpected complete-pair MMR counts: {counts}")
    if len(metadata) != 130 or len(pairs) != 64:
        raise ValueError(
            f"Pairing audit changed: metadata={len(metadata)}, complete pairs={len(pairs)}"
        )
    print(
        f"Frozen topology: {len(nodes)} nodes, {len(edges)} edges; "
        f"complete pairs: {len(pairs)}",
        flush=True,
    )
    return PreparedData(
        metadata=metadata,
        nodes=nodes,
        gene_by_protein=gene_by_protein,
        mapped_ensembl=mapped_ensembl,
        adjacency=adjacency,
        edges=edges,
        seed_positions=seed_positions,
        seed_distance=seed_distance,
        protein_z=protein_z,
        rna_z=rna_z,
        pairs=pairs,
        protein_prevalence=protein_prevalence,
        protein_position=protein_position,
        reactome_source_rows=network.source_rows,
    )


def sample_is_usable(data: PreparedData, pair: PatientPair, modality: str) -> bool:
    if modality == "protein":
        return True
    positions = (pair.normal_position, pair.tumor_position)
    return all(np.all(np.isfinite(data.rna_z[:, position])) for position in positions)


def sample_node_weights(
    data: PreparedData, position: int, modality: str
) -> np.ndarray:
    if modality == "integrated":
        log_weight = 0.5 * (
            data.protein_z[:, position] + data.rna_z[:, position]
        )
    elif modality == "protein":
        log_weight = data.protein_z[:, position]
    elif modality == "rna":
        log_weight = data.rna_z[:, position]
    else:
        raise ValueError(f"Unknown modality: {modality}")
    if not np.all(np.isfinite(log_weight)):
        raise ValueError(f"Non-finite {modality} node values at sample position {position}")
    return np.exp(np.clip(log_weight, -3.0, 3.0))


def compute_sample_curvature(
    data: PreparedData,
    position: int,
    variant: Variant,
    hop_geodesic: np.ndarray,
) -> np.ndarray:
    weights = sample_node_weights(data, position, variant.modality)
    geodesic = (
        orco_weighted_geodesic(data.adjacency, weights)
        if variant.distance_mode == "orco"
        else hop_geodesic
    )
    result = weighted_orc(
        data.adjacency, weights, variant.alpha, geodesic, data.edges
    )
    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite curvature produced")
    return result


def make_design(
    pairs: Sequence[PatientPair],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    mmr = np.asarray([pair.mmr == "dMMR" for pair in pairs], dtype=float)
    onset = np.asarray([pair.patient_id.startswith("E") for pair in pairs], dtype=float)
    stages = [pair.stratum.split("|", 1)[1] for pair in pairs]
    stage_levels = sorted(set(stages))
    columns = [np.ones(len(pairs)), mmr, onset]
    names = ["intercept", "dMMR", "EO"]
    for level in stage_levels[1:]:
        columns.append(np.asarray([stage == level for stage in stages], dtype=float))
        names.append(f"Tstage_{level}")
    full = np.column_stack(columns)
    reduced = np.delete(full, 1, axis=1)
    return full, reduced, onset, names


def fit_linear_stats(y: np.ndarray, full: np.ndarray) -> LinearStats:
    if y.ndim == 1:
        y = y[:, None]
    rank = int(np.linalg.matrix_rank(full))
    dof = full.shape[0] - rank
    if dof <= 0:
        raise ValueError("No residual degrees of freedom")
    pinv = np.linalg.pinv(full)
    coefficients = pinv @ y
    fitted = full @ coefficients
    residual = y - fitted
    xtx_inv = np.linalg.pinv(full.T @ full)
    sigma2 = np.sum(residual * residual, axis=0) / dof
    se_classic = np.sqrt(np.maximum(sigma2 * xtx_inv[1, 1], 0.0))
    t_ols = np.divide(
        coefficients[1],
        se_classic,
        out=np.zeros_like(coefficients[1]),
        where=se_classic > 0,
    )

    leverage = np.sum(full * (full @ xtx_inv), axis=1)
    safe = np.maximum(1.0 - leverage, 1e-8)
    influence = pinv[1]
    se_hc3 = np.sqrt(
        np.sum(
            (influence[:, None] ** 2) * (residual / safe[:, None]) ** 2,
            axis=0,
        )
    )
    critical = float(student_t.ppf(0.975, dof))
    beta = coefficients[1]
    return LinearStats(
        beta=beta,
        se_hc3=se_hc3,
        ci_low=beta - critical * se_hc3,
        ci_high=beta + critical * se_hc3,
        t_ols=t_ols,
        dof=dof,
        rank=rank,
    )


def make_stratified_permutations(
    onset: np.ndarray, count: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    output = np.empty((count, onset.size), dtype=np.int16)
    strata = [np.flatnonzero(onset == value) for value in sorted(set(onset))]
    base = np.arange(onset.size, dtype=np.int16)
    for index in range(count):
        current = base.copy()
        for positions in strata:
            current[positions] = rng.permutation(positions)
        output[index] = current
    return output


def freedman_lane(
    y: np.ndarray,
    full: np.ndarray,
    reduced: np.ndarray,
    permutations: np.ndarray,
    observed_t: np.ndarray,
    batch_size: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided edgewise and maxT Freedman--Lane p values."""
    if y.ndim == 1:
        y = y[:, None]
    reduced_pinv = np.linalg.pinv(reduced)
    reduced_fit = reduced @ (reduced_pinv @ y)
    reduced_residual = y - reduced_fit
    full_pinv = np.linalg.pinv(full)
    xtx_inv = np.linalg.pinv(full.T @ full)
    rank = int(np.linalg.matrix_rank(full))
    dof = full.shape[0] - rank
    exceed = np.zeros(y.shape[1], dtype=np.int64)
    max_exceed = np.zeros(y.shape[1], dtype=np.int64)
    observed_abs = np.abs(observed_t)

    for start in range(0, len(permutations), batch_size):
        index = permutations[start : start + batch_size]
        pseudo = reduced_fit[None, :, :] + reduced_residual[index, :]
        coefficients = np.einsum("pn,bne->bpe", full_pinv, pseudo, optimize=True)
        fitted = np.einsum("np,bpe->bne", full, coefficients, optimize=True)
        residual = pseudo - fitted
        sigma2 = np.sum(residual * residual, axis=1) / dof
        standard_error = np.sqrt(np.maximum(sigma2 * xtx_inv[1, 1], 0.0))
        t_values = np.divide(
            coefficients[:, 1, :],
            standard_error,
            out=np.zeros_like(standard_error),
            where=standard_error > 0,
        )
        absolute = np.abs(t_values)
        exceed += np.sum(absolute >= observed_abs[None, :] - 1e-12, axis=0)
        maxima = np.max(absolute, axis=1)
        max_exceed += np.sum(
            maxima[:, None] >= observed_abs[None, :] - 1e-12, axis=0
        )
    denominator = len(permutations) + 1.0
    return (exceed + 1.0) / denominator, (max_exceed + 1.0) / denominator


def leave_one_out_beta(y: np.ndarray, pairs: Sequence[PatientPair]) -> np.ndarray:
    output = np.empty((len(pairs), y.shape[1]), dtype=float)
    for omitted in range(len(pairs)):
        keep = np.arange(len(pairs)) != omitted
        full, _, _, _ = make_design([pair for i, pair in enumerate(pairs) if keep[i]])
        output[omitted] = fit_linear_stats(y[keep], full).beta
    return output


def group_mean(values: np.ndarray, pairs: Sequence[PatientPair], mmr: str) -> np.ndarray:
    positions = [index for index, pair in enumerate(pairs) if pair.mmr == mmr]
    return np.mean(values[np.asarray(positions, dtype=int)], axis=0)


def analyze_variant(
    data: PreparedData,
    variant: Variant,
    output_root: Path,
    permutation_count: int,
    seed: int,
    xlsx_hash: str,
    reactome_hash: str,
) -> dict[str, object]:
    pairs = [pair for pair in data.pairs if sample_is_usable(data, pair, variant.modality)]
    d_count = sum(pair.mmr == "dMMR" for pair in pairs)
    p_count = sum(pair.mmr == "pMMR" for pair in pairs)
    if d_count < 2 or p_count < 2:
        raise ValueError(f"Insufficient groups for {variant.name}: d={d_count}, p={p_count}")

    output = output_root / variant.name
    output.mkdir(parents=True, exist_ok=True)
    hop_geodesic = shortest_path(
        csr_matrix(data.adjacency.astype(float)), directed=False, unweighted=True
    )
    normal = np.empty((len(pairs), len(data.edges)), dtype=float)
    tumor = np.empty_like(normal)
    print(
        f"[{variant.name}] computing {len(pairs) * 2} patient-tissue graphs ",
        f"({len(data.edges)} edges each)",
        flush=True,
    )
    for patient_index, pair in enumerate(pairs):
        normal[patient_index] = compute_sample_curvature(
            data, pair.normal_position, variant, hop_geodesic
        )
        tumor[patient_index] = compute_sample_curvature(
            data, pair.tumor_position, variant, hop_geodesic
        )
        if (patient_index + 1) % 5 == 0 or patient_index + 1 == len(pairs):
            print(
                f"  [{variant.name}] pairs {patient_index + 1}/{len(pairs)}",
                flush=True,
            )
    delta = tumor - normal

    full, reduced, onset, design_names = make_design(pairs)
    statistics = fit_linear_stats(delta, full)
    variant_seed = seed + sum(variant.name.encode("utf-8"))
    permutations = make_stratified_permutations(onset, permutation_count, variant_seed)
    print(
        f"[{variant.name}] {permutation_count} stratified Freedman--Lane permutations",
        flush=True,
    )
    p_perm, p_max = freedman_lane(
        delta, full, reduced, permutations, statistics.t_ols
    )
    q_bh = benjamini_hochberg(p_perm)
    loo = leave_one_out_beta(delta, pairs)
    beta_sign = np.sign(statistics.beta)
    loo_sign_stability = np.mean(np.sign(loo) == beta_sign[None, :], axis=0)

    d_mean = group_mean(delta, pairs, "dMMR")
    p_mean = group_mean(delta, pairs, "pMMR")
    edge_rows: list[dict[str, object]] = []
    for edge_index, (left, right) in enumerate(data.edges):
        edge_rows.append(
            {
                "edge_index": edge_index,
                "uniprot_u": data.nodes[left],
                "gene_u": data.gene_by_protein[data.nodes[left]],
                "uniprot_v": data.nodes[right],
                "gene_v": data.gene_by_protein[data.nodes[right]],
                "seed_distance_u": int(data.seed_distance[left]),
                "seed_distance_v": int(data.seed_distance[right]),
                "n_dMMR": d_count,
                "n_pMMR": p_count,
                "mean_delta_dMMR": float(d_mean[edge_index]),
                "mean_delta_pMMR": float(p_mean[edge_index]),
                "beta_MMR_adjusted": float(statistics.beta[edge_index]),
                "se_HC3": float(statistics.se_hc3[edge_index]),
                "ci95_low_HC3": float(statistics.ci_low[edge_index]),
                "ci95_high_HC3": float(statistics.ci_high[edge_index]),
                "t_OLS": float(statistics.t_ols[edge_index]),
                "p_Freedman_Lane": float(p_perm[edge_index]),
                "q_BH_640": float(q_bh[edge_index]),
                "p_maxT_FWER": float(p_max[edge_index]),
                "loo_beta_min": float(np.min(loo[:, edge_index])),
                "loo_beta_max": float(np.max(loo[:, edge_index])),
                "loo_sign_stability": float(loo_sign_stability[edge_index]),
            }
        )
    edge_rows.sort(key=lambda row: float(row["p_Freedman_Lane"]))
    for rank, row in enumerate(edge_rows, start=1):
        row["rank_p"] = rank
    write_csv(output / "edge_tests.csv", edge_rows)

    patient_edge_rows: list[dict[str, object]] = []
    for patient_index, pair in enumerate(pairs):
        for edge_index, (left, right) in enumerate(data.edges):
            patient_edge_rows.append(
                {
                    "PatientID": pair.patient_id,
                    "MMR": pair.mmr,
                    "Onset": "EO" if pair.patient_id.startswith("E") else "LO",
                    "Tstage": pair.stratum.split("|", 1)[1],
                    "edge_index": edge_index,
                    "gene_u": data.gene_by_protein[data.nodes[left]],
                    "gene_v": data.gene_by_protein[data.nodes[right]],
                    "kappa_N": float(normal[patient_index, edge_index]),
                    "kappa_T": float(tumor[patient_index, edge_index]),
                    "delta_T_minus_N": float(delta[patient_index, edge_index]),
                }
            )
    write_csv_gz(output / "patient_edge_curvature.csv.gz", patient_edge_rows)

    seed_set = set(data.seed_positions)
    core_mask = np.asarray(
        [left in seed_set or right in seed_set for left, right in data.edges],
        dtype=bool,
    )
    radius1_mask = np.asarray(
        [
            data.seed_distance[left] <= 1 and data.seed_distance[right] <= 1
            for left, right in data.edges
        ],
        dtype=bool,
    )
    if not np.any(core_mask) or not np.any(radius1_mask):
        raise ValueError("A predeclared global edge set is empty")
    summary_names = ["all_edges_mean", "seed_incident_mean", "radius1_induced_mean"]
    normal_summary = np.column_stack(
        [
            np.mean(normal, axis=1),
            np.mean(normal[:, core_mask], axis=1),
            np.mean(normal[:, radius1_mask], axis=1),
        ]
    )
    tumor_summary = np.column_stack(
        [
            np.mean(tumor, axis=1),
            np.mean(tumor[:, core_mask], axis=1),
            np.mean(tumor[:, radius1_mask], axis=1),
        ]
    )
    delta_summary = tumor_summary - normal_summary
    global_stats = fit_linear_stats(delta_summary, full)
    global_p, global_max = freedman_lane(
        delta_summary, full, reduced, permutations, global_stats.t_ols
    )
    global_q = benjamini_hochberg(global_p)
    global_rows: list[dict[str, object]] = []
    for index, name in enumerate(summary_names):
        global_rows.append(
            {
                "summary": name,
                "edge_count": int(
                    len(data.edges)
                    if index == 0
                    else np.sum(core_mask if index == 1 else radius1_mask)
                ),
                "n_dMMR": d_count,
                "n_pMMR": p_count,
                "mean_delta_dMMR": float(
                    group_mean(delta_summary, pairs, "dMMR")[index]
                ),
                "mean_delta_pMMR": float(
                    group_mean(delta_summary, pairs, "pMMR")[index]
                ),
                "beta_MMR_adjusted": float(global_stats.beta[index]),
                "se_HC3": float(global_stats.se_hc3[index]),
                "ci95_low_HC3": float(global_stats.ci_low[index]),
                "ci95_high_HC3": float(global_stats.ci_high[index]),
                "p_Freedman_Lane": float(global_p[index]),
                "q_BH_3": float(global_q[index]),
                "p_maxT_3": float(global_max[index]),
            }
        )
    write_csv(output / "global_tests.csv", global_rows)

    patient_rows: list[dict[str, object]] = []
    for index, pair in enumerate(pairs):
        row: dict[str, object] = {
            "PatientID": pair.patient_id,
            "MMR": pair.mmr,
            "Onset": "EO" if pair.patient_id.startswith("E") else "LO",
            "Tstage": pair.stratum.split("|", 1)[1],
        }
        for column, name in enumerate(summary_names):
            row[f"kappa_N_{name}"] = float(normal_summary[index, column])
            row[f"kappa_T_{name}"] = float(tumor_summary[index, column])
            row[f"delta_{name}"] = float(delta_summary[index, column])
        patient_rows.append(row)
    write_csv(output / "patient_global_curvature.csv", patient_rows)

    np.savez_compressed(
        output / "curvature_arrays.npz",
        normal=normal,
        tumor=tumor,
        delta=delta,
        patient_id=np.asarray([pair.patient_id for pair in pairs]),
        mmr=np.asarray([pair.mmr for pair in pairs]),
        onset=np.asarray(
            ["EO" if pair.patient_id.startswith("E") else "LO" for pair in pairs]
        ),
        stage=np.asarray([pair.stratum.split("|", 1)[1] for pair in pairs]),
        edge_u=np.asarray([edge[0] for edge in data.edges]),
        edge_v=np.asarray([edge[1] for edge in data.edges]),
        nodes=np.asarray(data.nodes),
    )

    significant_bh = sum(float(row["q_BH_640"]) < 0.05 for row in edge_rows)
    significant_max = sum(float(row["p_maxT_FWER"]) < 0.05 for row in edge_rows)
    top = edge_rows[:15]
    summary = [
        f"# 患者级曲率：{variant.name}",
        "",
        "**证据等级：`experimental`。这是冻结后的内部发现分析，不是外部确认。**",
        "",
        "## 定义与样本",
        "",
        f"- 模态：`{variant.modality}`；距离：`{variant.distance_mode}`；alpha={variant.alpha}。",
        f"- 固定 Reactome 拓扑：{len(data.nodes)} 节点、{len(data.edges)} 边。",
        f"- 患者完整 N/T 对：{len(pairs)}；dMMR={d_count}，pMMR={p_count}。",
        f"- 主要效应：患者内 `delta=kappa_T-kappa_N` 的协变量调整 dMMR 系数。",
        f"- Freedman--Lane 残差置换：{permutation_count} 次，在 EO/LO 内置换；调整 Tstage。",
        "",
        "## 多重比较结果",
        "",
        f"- 640 边 BH q<0.05：{significant_bh} 条。",
        f"- maxT FWER p<0.05：{significant_max} 条。",
        "",
        "## 预先定义全局汇总",
        "",
        "| 汇总 | 边数 | 调整 MMR 效应 | 95% HC3 区间 | 置换 p | q |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in global_rows:
        summary.append(
            f"| {row['summary']} | {row['edge_count']} | "
            f"{float(row['beta_MMR_adjusted']):.6f} | "
            f"[{float(row['ci95_low_HC3']):.6f}, {float(row['ci95_high_HC3']):.6f}] | "
            f"{float(row['p_Freedman_Lane']):.6f} | {float(row['q_BH_3']):.6f} |"
        )
    summary.extend(
        [
            "",
            "## 按置换 p 排名前 15 条边",
            "",
            "| 边 | MMR效应 | 95% HC3区间 | p | q | maxT p | LOO方向稳定 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in top:
        summary.append(
            f"| {row['gene_u']}—{row['gene_v']} | "
            f"{float(row['beta_MMR_adjusted']):.6f} | "
            f"[{float(row['ci95_low_HC3']):.6f}, {float(row['ci95_high_HC3']):.6f}] | "
            f"{float(row['p_Freedman_Lane']):.6f} | {float(row['q_BH_640']):.6f} | "
            f"{float(row['p_maxT_FWER']):.6f} | {float(row['loo_sign_stability']):.3f} |"
        )
    summary.extend(
        [
            "",
            "## 解释边界",
            "",
            "- 曲率效应是固定先验网络上由患者表达权重诱导的几何效应，不是直接因果效应。",
            "- 癌旁组织不是健康组织；bulk RNA/蛋白还混合了癌细胞、免疫细胞和间质细胞比例变化。",
            "- 若主定义与 hop、alpha 或单模态敏感性方向不一致，必须标记 `definition-sensitive`。",
            "- 外部队列复现前，任何具体边只能称为内部候选。",
            "",
        ]
    )
    (output / "summary.md").write_text("\n".join(summary), encoding="utf-8")

    qc = [
        {
            "variant": variant.name,
            "modality": variant.modality,
            "alpha": variant.alpha,
            "distance_mode": variant.distance_mode,
            "xlsx_sha256": xlsx_hash,
            "reactome_sha256": reactome_hash,
            "nodes": len(data.nodes),
            "edges": len(data.edges),
            "complete_pairs_used": len(pairs),
            "dMMR_pairs": d_count,
            "pMMR_pairs": p_count,
            "permutations": permutation_count,
            "seed": seed,
            "design_rank": statistics.rank,
            "residual_dof": statistics.dof,
            "design_columns": "|".join(design_names),
            "seed_incident_edges": int(np.sum(core_mask)),
            "radius1_induced_edges": int(np.sum(radius1_mask)),
            "BH_significant_edges": significant_bh,
            "maxT_significant_edges": significant_max,
        }
    ]
    write_csv(output / "qc.csv", qc)
    print(f"[{variant.name}] complete: {output}", flush=True)
    return {
        "variant": variant.name,
        "pairs": len(pairs),
        "dMMR": d_count,
        "pMMR": p_count,
        "significant_bh": significant_bh,
        "significant_maxT": significant_max,
        "min_edge_p": min(float(row["p_Freedman_Lane"]) for row in edge_rows),
        "min_edge_q": min(float(row["q_BH_640"]) for row in edge_rows),
    }


def self_test() -> None:
    feature_self_test()
    assert np.allclose(
        benjamini_hochberg(np.asarray([0.01, 0.04, 0.03])),
        np.asarray([0.03, 0.04, 0.04]),
    )
    pairs = [
        PatientPair(
            patient_id=("E" if i % 2 == 0 else "L") + f"{i:03d}",
            mmr="dMMR" if i >= 12 else "pMMR",
            stratum=("E" if i % 2 == 0 else "L") + "|T2",
            tumor_position=2 * i + 1,
            normal_position=2 * i,
        )
        for i in range(24)
    ]
    full, reduced, onset, _ = make_design(pairs)
    mmr = full[:, 1]
    y = np.column_stack((2.0 * mmr + 0.3 * onset, -mmr + 0.1 * onset))
    stats = fit_linear_stats(y, full)
    assert np.allclose(stats.beta, np.asarray([2.0, -1.0]), atol=1e-10)
    permutations = make_stratified_permutations(onset, 19, 7)
    p, pmax = freedman_lane(y, full, reduced, permutations, stats.t_ols, 5)
    assert np.all((p > 0) & (p <= 1))
    assert np.all((pmax > 0) & (pmax <= 1))
    print("Patient-level self-tests passed", flush=True)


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
        "--out", type=Path, default=Path("results/patient_level_curvature")
    )
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument(
        "--variants",
        default="integrated_orco_a0",
        help="Comma-separated names or 'all': " + ",".join(VARIANTS),
    )
    parser.add_argument(
        "--protein-zero-mode", choices=("missing", "floor"), default="missing"
    )
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    requested = list(VARIANTS) if args.variants == "all" else args.variants.split(",")
    unknown = [name for name in requested if name not in VARIANTS]
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}; choices={list(VARIANTS)}")
    args.out.mkdir(parents=True, exist_ok=True)
    xlsx_hash = file_sha256(args.xlsx)
    reactome_hash = file_sha256(args.reactome)
    data = prepare_data(
        args.xlsx,
        args.reactome,
        args.radius,
        args.protein_zero_mode,
        args.skip_hash_check,
    )
    rows = [
        analyze_variant(
            data,
            VARIANTS[name],
            args.out,
            args.permutations,
            args.seed,
            xlsx_hash,
            reactome_hash,
        )
        for name in requested
    ]
    write_csv(args.out / "run_summary.csv", rows)
    print(f"All requested variants complete: {args.out}", flush=True)


if __name__ == "__main__":
    main()
