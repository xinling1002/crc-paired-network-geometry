#!/usr/bin/env python
"""Patient-level signed curvature on a frozen IDOPnet-derived topology.

The available IDOPnet exports are four group-level directed signed graphs and
cannot be decomposed into subject networks.  This script therefore constructs a
conservative common topology and projects each patient's paired RNA/protein
measurements onto it.  The result is an IDOPnet-anchored patient-specific graph,
not an independently re-estimated IDOPnet for one bulk sample.

Protocol: notes/patient_idopnet_projection_protocol.md
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from curvature_pilot import MinimalXlsxReader, augment_metadata  # noqa: E402
from feature_network_curvature import (  # noqa: E402
    PatientPair,
    complete_pairs,
    preprocess_protein,
    preprocess_rna_count,
    reindex_feature_columns,
)
from patient_level_curvature import (  # noqa: E402
    benjamini_hochberg,
    fit_linear_stats,
    freedman_lane,
    group_mean,
    leave_one_out_beta,
    make_design,
    make_stratified_permutations,
)


XLSX_PATH = ROOT / "SampleID_Group.xlsx"
ENSEMBL_PATH = ROOT / "references" / "ensembl" / "ensembl116_hsapiens_gene_map.tsv"
OUTPUT_ROOT = ROOT / "results" / "patient_idopnet_projection"
PROTOCOL_PATH = ROOT / "notes" / "patient_idopnet_projection_protocol.md"

IDOP_INPUTS = {
    "bulk": ROOT
    / "07_network_edge_tables_export"
    / "07_network_edge_tables_export"
    / "02_internal"
    / "internal_edges_ALL_MODULES_ALL_GROUPS.csv",
    "singlecell": ROOT
    / "Singlecell_IDOP_network_edge_tables_export"
    / "Singlecell_IDOP_network_edge_tables_export"
    / "02_internal"
    / "internal_edges_ALL_MODULES_ALL_GROUPS.csv",
}

GROUPS = ("dMMR-N", "dMMR-T", "pMMR-N", "pMMR-T")
TARGET_GENES = (
    "RIF1",
    "UBE2N",
    "MLH1",
    "MSH2",
    "MSH6",
    "PMS2",
    "DDB1",
    "XPA",
    "ARIH1",
    "SUMO1",
    "PIAS1",
    "LYN",
    "PIK3C3",
)


@dataclass(frozen=True)
class EvidenceEdge:
    module: str
    source: str
    target: str
    sign: int
    groups_present: int
    median_abs_group_weight: float


@dataclass
class EvidenceCollection:
    path: Path
    grouped_weights: dict[tuple[str, str, str], dict[str, float]]
    raw_rows: int
    duplicate_group_arcs: int
    self_loops: int
    invalid_rows: int
    sign_label_mismatches: int


@dataclass
class Measurements:
    metadata: list[dict[str, str]]
    pairs: list[PatientPair]
    genes: list[str]
    gene_position: dict[str, int]
    protein_ids: dict[str, list[str]]
    ensembl_ids: dict[str, str]
    protein_z: np.ndarray
    rna_z: np.ndarray
    protein_prevalence: dict[str, float]
    xlsx_hash: str
    ensembl_hash: str


@dataclass
class Topology:
    dataset: str
    name: str
    min_groups: int
    edges: list[EvidenceEdge]
    modules: list[str]
    node_keys: list[tuple[str, str]]
    node_gene_position: np.ndarray
    source_node: np.ndarray
    target_node: np.ndarray
    edge_sign: np.ndarray
    edge_module: np.ndarray
    module_edge_indices: dict[str, np.ndarray]
    candidate_edges_before_measurement: int
    sign_conflicts_excluded: int
    insufficient_presence_excluded: int


@dataclass(frozen=True)
class Variant:
    name: str
    topology_name: str
    modality: str
    affinity: str


VARIANTS = (
    Variant("consensus4_integrated_geometric", "consensus4", "integrated", "geometric"),
    Variant("consensus4_rna_geometric", "consensus4", "rna", "geometric"),
    Variant("consensus4_protein_geometric", "consensus4", "protein", "geometric"),
    Variant("consensus4_integrated_unit", "consensus4", "integrated", "unit"),
    Variant("consensus3_integrated_geometric", "consensus3", "integrated", "geometric"),
    Variant("consensus3_rna_geometric", "consensus3", "rna", "geometric"),
    Variant("consensus3_protein_geometric", "consensus3", "protein", "geometric"),
    Variant("consensus3_integrated_unit", "consensus3", "integrated", "unit"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def safe_float(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_csv_gz(path: Path, rows: Iterable[dict[str, object]]) -> None:
    iterator = iter(rows)
    try:
        first = next(iterator)
    except StopIteration:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(iterator)


def read_symbol_to_ensembl(path: Path) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            stable = row["Gene stable ID"].split(".", 1)[0].strip()
            if not stable:
                continue
            for symbol in {
                row.get("HGNC symbol", "").strip(),
                row.get("Gene name", "").strip(),
            }:
                if symbol:
                    mapping[symbol].add(stable)
    return mapping


def read_evidence(path: Path) -> EvidenceCollection:
    raw: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    raw_rows = 0
    self_loops = 0
    invalid_rows = 0
    sign_label_mismatches = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            raw_rows += 1
            module = str(row.get("module", "")).strip()
            group = str(row.get("group", "")).strip()
            source = str(row.get("source", "")).strip()
            target = str(row.get("target", "")).strip()
            weight = safe_float(row.get("weight"))
            if (
                not module
                or group not in GROUPS
                or not source
                or not target
                or not math.isfinite(weight)
                or weight == 0
            ):
                invalid_rows += 1
                continue
            if source == target:
                self_loops += 1
                continue
            label = str(row.get("sign", "")).strip().lower()
            expected = "positive" if weight > 0 else "negative"
            if label and label != expected:
                sign_label_mismatches += 1
            raw[(module, source, target)][group].append(weight)

    grouped: dict[tuple[str, str, str], dict[str, float]] = {}
    duplicate_group_arcs = 0
    for key, by_group in raw.items():
        grouped[key] = {}
        for group, values in by_group.items():
            duplicate_group_arcs += max(0, len(values) - 1)
            mean = float(np.mean(values))
            if mean != 0 and math.isfinite(mean):
                grouped[key][group] = mean
    return EvidenceCollection(
        path,
        grouped,
        raw_rows,
        duplicate_group_arcs,
        self_loops,
        invalid_rows,
        sign_label_mismatches,
    )


def consensus_candidates(
    evidence: EvidenceCollection, min_groups: int
) -> tuple[list[EvidenceEdge], dict[str, int]]:
    retained: list[EvidenceEdge] = []
    sign_conflicts = 0
    insufficient = 0
    for (module, source, target), by_group in sorted(evidence.grouped_weights.items()):
        if len(by_group) < min_groups:
            insufficient += 1
            continue
        signs = {1 if value > 0 else -1 for value in by_group.values()}
        if len(signs) != 1:
            sign_conflicts += 1
            continue
        retained.append(
            EvidenceEdge(
                module,
                source,
                target,
                next(iter(signs)),
                len(by_group),
                float(np.median([abs(value) for value in by_group.values()])),
            )
        )
    return retained, {
        "unique_directed_module_arcs": len(evidence.grouped_weights),
        "candidate_edges": len(retained),
        "sign_conflicts_excluded": sign_conflicts,
        "insufficient_presence_excluded": insufficient,
    }


def prepare_measurements(
    xlsx: Path,
    ensembl_path: Path,
    candidate_genes: set[str],
    protein_prevalence_threshold: float,
) -> Measurements:
    print("Reading hospital metadata, protein and RNA matrices", flush=True)
    with MinimalXlsxReader(xlsx) as workbook:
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
    protein_z_full, protein_prevalence_rows = preprocess_protein(
        protein_full, "missing"
    )
    rna_z_source = preprocess_rna_count(rna_raw)
    rna_z_full = reindex_feature_columns(
        rna_z_source, rna_samples, metadata, "RNASeq_ID"
    )
    del protein_raw, protein_full, rna_raw, rna_z_source

    protein_rows: dict[str, list[int]] = defaultdict(list)
    protein_ids: dict[str, list[str]] = defaultdict(list)
    prevalence_by_gene: dict[str, list[float]] = defaultdict(list)
    for index, label in enumerate(protein_labels):
        protein_id = label[0].strip()
        gene = label[1].strip()
        if not gene or gene not in candidate_genes:
            continue
        prevalence_by_gene[gene].append(float(protein_prevalence_rows[index]))
        if protein_prevalence_rows[index] >= protein_prevalence_threshold:
            protein_rows[gene].append(index)
            protein_ids[gene].append(protein_id)

    symbol_map = read_symbol_to_ensembl(ensembl_path)
    rna_ids = [label[0].split(".", 1)[0].strip() for label in rna_labels]
    rna_position = {identifier: index for index, identifier in enumerate(rna_ids)}
    rna_id_set = set(rna_ids)
    ensembl_ids: dict[str, str] = {}
    for gene in candidate_genes:
        candidates = symbol_map.get(gene, set()) & rna_id_set
        if len(candidates) == 1:
            ensembl_ids[gene] = next(iter(candidates))

    genes = sorted(set(protein_rows) & set(ensembl_ids) & candidate_genes)
    if not genes:
        raise ValueError("No IDOPnet genes have both usable protein and RNA data")
    gene_position = {gene: index for index, gene in enumerate(genes)}
    protein_z_rows: list[np.ndarray] = []
    rna_z_rows: list[np.ndarray] = []
    for gene in genes:
        indices = np.asarray(protein_rows[gene], dtype=int)
        protein_z_rows.append(np.nanmedian(protein_z_full[indices], axis=0))
        rna_z_rows.append(rna_z_full[rna_position[ensembl_ids[gene]]])
    protein_z = np.vstack(protein_z_rows)
    rna_z = np.vstack(rna_z_rows)
    del protein_z_full, rna_z_full

    all_pairs = complete_pairs(metadata)
    available_rna = set(rna_samples)
    pairs = [
        pair
        for pair in all_pairs
        if metadata[pair.normal_position]["RNASeq_ID"] in available_rna
        and metadata[pair.tumor_position]["RNASeq_ID"] in available_rna
    ]
    used_positions = np.asarray(
        [position for pair in pairs for position in (pair.normal_position, pair.tumor_position)],
        dtype=int,
    )
    if len(metadata) != 130 or len(all_pairs) != 64 or len(pairs) != 62:
        raise ValueError(
            f"Pairing audit changed: samples={len(metadata)}, complete={len(all_pairs)}, "
            f"RNA-usable={len(pairs)}"
        )
    counts = Counter(pair.mmr for pair in pairs)
    if counts != {"pMMR": 49, "dMMR": 13}:
        raise ValueError(f"Unexpected usable MMR counts: {dict(counts)}")
    if not np.all(np.isfinite(protein_z[:, used_positions])):
        raise ValueError("Non-finite protein z scores in included samples")
    if not np.all(np.isfinite(rna_z[:, used_positions])):
        raise ValueError("Non-finite RNA z scores in included samples")

    return Measurements(
        metadata,
        pairs,
        genes,
        gene_position,
        {gene: sorted(protein_ids[gene]) for gene in genes},
        ensembl_ids,
        protein_z,
        rna_z,
        {
            gene: max(prevalence_by_gene.get(gene, [math.nan]))
            for gene in genes
        },
        sha256(xlsx),
        sha256(ensembl_path),
    )


def build_topology(
    dataset: str,
    name: str,
    min_groups: int,
    candidates: Sequence[EvidenceEdge],
    measurements: Measurements,
    qc: dict[str, int],
) -> Topology:
    available = set(measurements.genes)
    edges = [
        edge
        for edge in candidates
        if edge.source in available and edge.target in available
    ]
    if not edges:
        raise ValueError(f"No measured edges for {dataset}/{name}")
    node_keys = sorted(
        {(edge.module, edge.source) for edge in edges}
        | {(edge.module, edge.target) for edge in edges}
    )
    node_position = {node: index for index, node in enumerate(node_keys)}
    source_node = np.asarray(
        [node_position[(edge.module, edge.source)] for edge in edges], dtype=int
    )
    target_node = np.asarray(
        [node_position[(edge.module, edge.target)] for edge in edges], dtype=int
    )
    modules = sorted({edge.module for edge in edges}, key=lambda value: int(value[1:]))
    module_position = {module: index for index, module in enumerate(modules)}
    edge_module = np.asarray([module_position[edge.module] for edge in edges], dtype=int)
    module_edge_indices = {
        module: np.flatnonzero(edge_module == index)
        for module, index in module_position.items()
    }
    return Topology(
        dataset,
        name,
        min_groups,
        edges,
        modules,
        node_keys,
        np.asarray(
            [measurements.gene_position[gene] for _, gene in node_keys], dtype=int
        ),
        source_node,
        target_node,
        np.asarray([edge.sign for edge in edges], dtype=float),
        edge_module,
        module_edge_indices,
        qc["candidate_edges"],
        qc["sign_conflicts_excluded"],
        qc["insufficient_presence_excluded"],
    )


def sample_gene_masses(
    measurements: Measurements, sample_position: int, modality: str
) -> np.ndarray:
    if modality == "integrated":
        log_mass = 0.5 * (
            measurements.protein_z[:, sample_position]
            + measurements.rna_z[:, sample_position]
        )
    elif modality == "protein":
        log_mass = measurements.protein_z[:, sample_position]
    elif modality == "rna":
        log_mass = measurements.rna_z[:, sample_position]
    else:
        raise ValueError(f"Unknown modality: {modality}")
    mass = np.exp(np.clip(log_mass, -3.0, 3.0))
    if np.any(~np.isfinite(mass)) or np.any(mass <= 0):
        raise ValueError("Patient node masses must be finite and positive")
    return mass


def signed_control_forman(
    topology: Topology,
    gene_masses: np.ndarray,
    affinity_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted signed-control Forman curvature for one patient tissue."""
    unique_genes = np.unique(topology.node_gene_position)
    scale = float(np.median(gene_masses[unique_genes]))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid within-sample node-mass median")
    normalized_gene_mass = gene_masses / scale
    node_mass = normalized_gene_mass[topology.node_gene_position]
    source_mass = node_mass[topology.source_node]
    target_mass = node_mass[topology.target_node]
    if affinity_mode == "geometric":
        affinity = np.sqrt(source_mass * target_mass)
    elif affinity_mode == "unit":
        affinity = np.ones(len(topology.edges), dtype=float)
    else:
        raise ValueError(f"Unknown affinity mode: {affinity_mode}")
    inverse_sqrt = topology.edge_sign / np.sqrt(affinity)
    incoming_signed = np.bincount(
        topology.target_node,
        weights=inverse_sqrt,
        minlength=len(topology.node_keys),
    )
    outgoing_signed = np.bincount(
        topology.source_node,
        weights=inverse_sqrt,
        minlength=len(topology.node_keys),
    )
    signed_neighbor_term = topology.edge_sign * np.sqrt(affinity) * (
        source_mass * incoming_signed[topology.source_node]
        + target_mass * outgoing_signed[topology.target_node]
    )
    curvature = source_mass + target_mass - signed_neighbor_term
    if np.any(~np.isfinite(curvature)):
        raise ValueError("Non-finite patient signed-control Forman curvature")
    return curvature, normalized_gene_mass, affinity


def compute_patient_curvature(
    topology: Topology,
    measurements: Measurements,
    modality: str,
    affinity: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    normal = np.empty((len(measurements.pairs), len(topology.edges)), dtype=float)
    tumor = np.empty_like(normal)
    graph_rows: list[dict[str, object]] = []
    print(
        f"[{topology.dataset}/{topology.name}/{modality}/{affinity}] "
        f"{len(measurements.pairs) * 2} patient-tissue graphs, "
        f"{len(topology.edges)} arcs",
        flush=True,
    )
    for patient_index, pair in enumerate(measurements.pairs):
        per_tissue: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for tissue, position in (
            ("N", pair.normal_position),
            ("T", pair.tumor_position),
        ):
            masses = sample_gene_masses(measurements, position, modality)
            result = signed_control_forman(topology, masses, affinity)
            per_tissue[tissue] = result
            curvature, normalized_mass, edge_affinity = result
            graph_rows.append(
                {
                    "PatientID": pair.patient_id,
                    "MMR": pair.mmr,
                    "Onset": "EO" if pair.patient_id.startswith("E") else "LO",
                    "Tstage": pair.stratum.split("|", 1)[1],
                    "Tissue": tissue,
                    "nodes": len(topology.node_keys),
                    "directed_edges": len(topology.edges),
                    "mean_node_mass": float(
                        np.mean(normalized_mass[np.unique(topology.node_gene_position)])
                    ),
                    "median_node_mass": float(
                        np.median(normalized_mass[np.unique(topology.node_gene_position)])
                    ),
                    "mean_edge_affinity": float(np.mean(edge_affinity)),
                    "mean_curvature": float(np.mean(curvature)),
                }
            )
        normal[patient_index] = per_tissue["N"][0]
        tumor[patient_index] = per_tissue["T"][0]
    return normal, tumor, graph_rows


def compute_endpoint_expression(
    topology: Topology,
    measurements: Measurements,
    modality: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple two-endpoint activity baseline for every retained arc."""
    source = np.asarray(
        [measurements.gene_position[edge.source] for edge in topology.edges],
        dtype=int,
    )
    target = np.asarray(
        [measurements.gene_position[edge.target] for edge in topology.edges],
        dtype=int,
    )
    normal = np.empty((len(measurements.pairs), len(topology.edges)), dtype=float)
    tumor = np.empty_like(normal)
    for patient_index, pair in enumerate(measurements.pairs):
        for tissue, position, destination in (
            ("N", pair.normal_position, normal),
            ("T", pair.tumor_position, tumor),
        ):
            del tissue
            if modality == "integrated":
                activity = 0.5 * (
                    measurements.protein_z[:, position]
                    + measurements.rna_z[:, position]
                )
            elif modality == "protein":
                activity = measurements.protein_z[:, position]
            elif modality == "rna":
                activity = measurements.rna_z[:, position]
            else:
                raise ValueError(f"Unknown modality: {modality}")
            destination[patient_index] = 0.5 * (
                activity[source] + activity[target]
            )
    return normal, tumor


def summarize_modules(
    topology: Topology, values: np.ndarray
) -> tuple[list[str], np.ndarray, list[int]]:
    modules = list(topology.modules)
    counts = [len(topology.module_edge_indices[module]) for module in modules]
    matrix = np.column_stack(
        [np.mean(values[:, topology.module_edge_indices[module]], axis=1) for module in modules]
    )
    return modules, matrix, counts


def summarize_targets(
    topology: Topology, values: np.ndarray
) -> tuple[list[str], np.ndarray, list[int]]:
    names: list[str] = []
    columns: list[np.ndarray] = []
    counts: list[int] = []
    for gene in TARGET_GENES:
        indices = np.asarray(
            [
                index
                for index, edge in enumerate(topology.edges)
                if edge.source == gene or edge.target == gene
            ],
            dtype=int,
        )
        if len(indices) == 0:
            continue
        names.append(gene)
        columns.append(np.mean(values[:, indices], axis=1))
        counts.append(len(indices))
    if not columns:
        return [], np.empty((values.shape[0], 0), dtype=float), []
    return names, np.column_stack(columns), counts


def inference_rows(
    delta: np.ndarray,
    names: Sequence[str],
    counts: Sequence[int],
    measurements: Measurements,
    permutations: np.ndarray,
    name_field: str,
) -> list[dict[str, object]]:
    if delta.ndim == 1:
        delta = delta[:, None]
    if delta.shape[1] == 0:
        return []
    full, reduced, _, design_names = make_design(measurements.pairs)
    statistics = fit_linear_stats(delta, full)
    p_perm, p_max = freedman_lane(
        delta,
        full,
        reduced,
        permutations,
        statistics.t_ols,
        batch_size=10,
    )
    q_bh = benjamini_hochberg(p_perm)
    loo = leave_one_out_beta(delta, measurements.pairs)
    d_mean = group_mean(delta, measurements.pairs, "dMMR")
    p_mean = group_mean(delta, measurements.pairs, "pMMR")
    rows: list[dict[str, object]] = []
    for index, name in enumerate(names):
        beta = float(statistics.beta[index])
        rows.append(
            {
                name_field: name,
                "edge_count": int(counts[index]),
                "n_dMMR": sum(pair.mmr == "dMMR" for pair in measurements.pairs),
                "n_pMMR": sum(pair.mmr == "pMMR" for pair in measurements.pairs),
                "mean_delta_dMMR": float(d_mean[index]),
                "mean_delta_pMMR": float(p_mean[index]),
                "beta_MMR_adjusted": beta,
                "se_HC3": float(statistics.se_hc3[index]),
                "ci95_low_HC3": float(statistics.ci_low[index]),
                "ci95_high_HC3": float(statistics.ci_high[index]),
                "t_OLS": float(statistics.t_ols[index]),
                "p_Freedman_Lane": float(p_perm[index]),
                "q_BH_family": float(q_bh[index]),
                "p_maxT_FWER": float(p_max[index]),
                "loo_beta_min": float(np.min(loo[:, index])),
                "loo_beta_max": float(np.max(loo[:, index])),
                "loo_sign_stability": float(
                    np.mean(np.sign(loo[:, index]) == np.sign(beta))
                ),
                "design_columns": "|".join(design_names),
            }
        )
    rows.sort(key=lambda row: float(row["p_Freedman_Lane"]))
    for rank, row in enumerate(rows, start=1):
        row["rank_p"] = rank
    return rows


def incremental_endpoint_adjustment(
    topology: Topology,
    curvature_delta: np.ndarray,
    endpoint_delta: np.ndarray,
    selected_edge_ids: Sequence[str],
    measurements: Measurements,
    permutations: np.ndarray,
) -> list[dict[str, object]]:
    """Post-selection diagnostic controlling each edge's endpoint activity."""
    edge_position = {
        f"{edge.module}:{edge.source}->{edge.target}": index
        for index, edge in enumerate(topology.edges)
    }
    base_full, _, _, base_names = make_design(measurements.pairs)
    rows: list[dict[str, object]] = []
    for edge_id in selected_edge_ids:
        index = edge_position[edge_id]
        y = curvature_delta[:, index]
        baseline = endpoint_delta[:, index]
        full = np.column_stack((base_full, baseline))
        reduced = np.delete(full, 1, axis=1)
        statistics = fit_linear_stats(y, full)
        p_value, _ = freedman_lane(
            y,
            full,
            reduced,
            permutations,
            statistics.t_ols,
            batch_size=25,
        )
        loo = np.empty(len(measurements.pairs), dtype=float)
        for omitted in range(len(measurements.pairs)):
            keep = np.arange(len(measurements.pairs)) != omitted
            pair_subset = [
                pair
                for patient_index, pair in enumerate(measurements.pairs)
                if keep[patient_index]
            ]
            subset_base, _, _, _ = make_design(pair_subset)
            subset_full = np.column_stack((subset_base, baseline[keep]))
            loo[omitted] = fit_linear_stats(y[keep], subset_full).beta[0]
        beta = float(statistics.beta[0])
        correlation = float(np.corrcoef(y, baseline)[0, 1])
        rows.append(
            {
                "edge_id": edge_id,
                "endpoint_delta_correlation": correlation,
                "beta_MMR_adjusted_for_endpoint": beta,
                "se_HC3": float(statistics.se_hc3[0]),
                "ci95_low_HC3": float(statistics.ci_low[0]),
                "ci95_high_HC3": float(statistics.ci_high[0]),
                "p_Freedman_Lane_nominal_postselection": float(p_value[0]),
                "loo_beta_min": float(np.min(loo)),
                "loo_beta_max": float(np.max(loo)),
                "loo_sign_stability": float(np.mean(np.sign(loo) == np.sign(beta))),
                "design_columns": "|".join((*base_names, "endpoint_expression_delta")),
                "scope": "post-selection diagnostic; p value is not selection-adjusted",
            }
        )
    return rows


def module_top_genes(topology: Topology, module: str, limit: int = 10) -> str:
    counts: Counter[str] = Counter()
    for index in topology.module_edge_indices[module]:
        edge = topology.edges[int(index)]
        counts[edge.source] += 1
        counts[edge.target] += 1
    return ";".join(gene for gene, _ in counts.most_common(limit))


def target_incident_edges(topology: Topology, gene: str) -> str:
    return ";".join(
        f"{edge.module}:{edge.source}->{edge.target}[sign={edge.sign:+d}]"
        for edge in topology.edges
        if edge.source == gene or edge.target == gene
    )


def edge_patient_rows(
    topology: Topology,
    measurements: Measurements,
    normal: np.ndarray,
    tumor: np.ndarray,
) -> Iterable[dict[str, object]]:
    for patient_index, pair in enumerate(measurements.pairs):
        for edge_index, edge in enumerate(topology.edges):
            yield {
                "PatientID": pair.patient_id,
                "MMR": pair.mmr,
                "Onset": "EO" if pair.patient_id.startswith("E") else "LO",
                "Tstage": pair.stratum.split("|", 1)[1],
                "edge_index": edge_index,
                "module": edge.module,
                "source": edge.source,
                "target": edge.target,
                "sign": edge.sign,
                "curvature_N": float(normal[patient_index, edge_index]),
                "curvature_T": float(tumor[patient_index, edge_index]),
                "delta_T_minus_N": float(
                    tumor[patient_index, edge_index] - normal[patient_index, edge_index]
                ),
            }


def module_patient_rows(
    names: Sequence[str],
    counts: Sequence[int],
    measurements: Measurements,
    normal: np.ndarray,
    tumor: np.ndarray,
) -> Iterable[dict[str, object]]:
    for patient_index, pair in enumerate(measurements.pairs):
        for index, name in enumerate(names):
            yield {
                "PatientID": pair.patient_id,
                "MMR": pair.mmr,
                "Onset": "EO" if pair.patient_id.startswith("E") else "LO",
                "Tstage": pair.stratum.split("|", 1)[1],
                "module": name,
                "edge_count": counts[index],
                "curvature_N": float(normal[patient_index, index]),
                "curvature_T": float(tumor[patient_index, index]),
                "delta_T_minus_N": float(tumor[patient_index, index] - normal[patient_index, index]),
            }


def topology_rows(topology: Topology) -> Iterable[dict[str, object]]:
    for index, edge in enumerate(topology.edges):
        yield {
            "edge_index": index,
            "module": edge.module,
            "source": edge.source,
            "target": edge.target,
            "sign": edge.sign,
            "groups_present": edge.groups_present,
            "median_abs_group_weight_audit_only": edge.median_abs_group_weight,
        }


def write_bar_svg(path: Path, rows: Sequence[dict[str, object]], title: str) -> None:
    display = list(rows[:15])[::-1]
    if not display:
        return
    width = 1100
    height = 75 + 34 * len(display)
    center = 660
    values = [float(row["beta_MMR_adjusted"]) for row in display]
    maximum = max(max(abs(value) for value in values), 1e-9)
    scale = 330.0 / maximum
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="550" y="28" text-anchor="middle" font-family="Arial" font-size="19">{title}</text>',
        f'<line x1="{center}" y1="45" x2="{center}" y2="{height-15}" stroke="#555"/>',
    ]
    for index, (row, value) in enumerate(zip(display, values, strict=True)):
        y = 62 + 34 * index
        label = str(row.get("module", row.get("target_gene", "")))
        left = center + min(0.0, value * scale)
        bar_width = abs(value) * scale
        color = "#2F6B9A" if value >= 0 else "#B85C4B"
        parts.append(
            f'<rect x="{left:.2f}" y="{y-10}" width="{bar_width:.2f}" height="18" fill="{color}"/>'
        )
        parts.append(
            f'<text x="20" y="{y+3}" font-family="Arial" font-size="12">{label}</text>'
        )
        parts.append(
            f'<text x="{center + (340 if value >= 0 else -340)}" y="{y+3}" '
            f'text-anchor="{("start" if value >= 0 else "end")}" font-family="Arial" font-size="12">'
            f'{value:.4f} (q={float(row["q_BH_family"]):.3g})</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def analyze_primary(
    topology: Topology,
    measurements: Measurements,
    permutations: np.ndarray,
    output: Path,
) -> dict[str, object]:
    normal, tumor, graph_rows = compute_patient_curvature(
        topology, measurements, "integrated", "geometric"
    )
    delta = tumor - normal
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "patient_graph_summary.csv", graph_rows)
    write_csv_gz(output / "topology_edges.csv.gz", topology_rows(topology))
    write_csv_gz(
        output / "patient_edge_curvature.csv.gz",
        edge_patient_rows(topology, measurements, normal, tumor),
    )
    np.savez_compressed(
        output / "primary_curvature_arrays.npz",
        normal=normal,
        tumor=tumor,
        delta=delta,
        patient_id=np.asarray([pair.patient_id for pair in measurements.pairs]),
        mmr=np.asarray([pair.mmr for pair in measurements.pairs]),
        edge_module=np.asarray([edge.module for edge in topology.edges]),
        edge_source=np.asarray([edge.source for edge in topology.edges]),
        edge_target=np.asarray([edge.target for edge in topology.edges]),
        edge_sign=np.asarray([edge.sign for edge in topology.edges]),
    )

    edge_names = [
        f"{edge.module}:{edge.source}->{edge.target}" for edge in topology.edges
    ]
    edge_rows = inference_rows(
        delta,
        edge_names,
        [1] * len(edge_names),
        measurements,
        permutations,
        "edge_id",
    )
    edge_lookup = {
        f"{edge.module}:{edge.source}->{edge.target}": edge for edge in topology.edges
    }
    for row in edge_rows:
        edge = edge_lookup[str(row["edge_id"])]
        row["module"] = edge.module
        row["source"] = edge.source
        row["target"] = edge.target
        row["sign"] = edge.sign
    write_csv_gz(output / "edge_tests.csv.gz", edge_rows)

    module_names, module_normal, module_counts = summarize_modules(topology, normal)
    _, module_tumor, _ = summarize_modules(topology, tumor)
    write_csv(
        output / "module_topology_summary.csv",
        [
            {
                "module": module,
                "edge_count": count,
                "eligible_ge20": count >= 20,
                "top_incident_genes": module_top_genes(topology, module),
            }
            for module, count in zip(module_names, module_counts, strict=True)
        ],
    )
    eligible = [index for index, count in enumerate(module_counts) if count >= 20]
    eligible_names = [module_names[index] for index in eligible]
    eligible_counts = [module_counts[index] for index in eligible]
    module_rows = inference_rows(
        module_tumor[:, eligible] - module_normal[:, eligible],
        eligible_names,
        eligible_counts,
        measurements,
        permutations,
        "module",
    )
    for row in module_rows:
        row["top_incident_genes"] = module_top_genes(topology, str(row["module"]))
    write_csv(output / "module_tests.csv", module_rows)
    write_csv_gz(
        output / "patient_module_curvature.csv.gz",
        module_patient_rows(
            eligible_names,
            eligible_counts,
            measurements,
            module_normal[:, eligible],
            module_tumor[:, eligible],
        ),
    )

    target_names, target_normal, target_counts = summarize_targets(topology, normal)
    _, target_tumor, _ = summarize_targets(topology, tumor)
    target_rows = inference_rows(
        target_tumor - target_normal,
        target_names,
        target_counts,
        measurements,
        permutations,
        "target_gene",
    )
    for row in target_rows:
        row["incident_edges"] = target_incident_edges(
            topology, str(row["target_gene"])
        )
    write_csv(output / "target_node_tests.csv", target_rows)

    global_rows = inference_rows(
        np.mean(delta, axis=1),
        ["all_edges_mean"],
        [len(topology.edges)],
        measurements,
        permutations,
        "summary",
    )
    write_csv(output / "global_test.csv", global_rows)
    write_bar_svg(
        output / "module_effects.svg",
        sorted(module_rows, key=lambda row: float(row["p_Freedman_Lane"])),
        f"{topology.dataset} patient-level IDOPnet projection: module effects",
    )

    return {
        "normal": normal,
        "tumor": tumor,
        "module_rows": module_rows,
        "target_rows": target_rows,
        "global_rows": global_rows,
        "edge_rows": edge_rows,
        "eligible_modules": len(eligible_names),
        "module_count": len(module_names),
    }


def analyze_sensitivity(
    dataset: str,
    topologies: dict[str, Topology],
    measurements: Measurements,
    permutations: np.ndarray,
    output_root: Path,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    module_output: list[dict[str, object]] = []
    target_output: list[dict[str, object]] = []
    global_output: list[dict[str, object]] = []
    edge_output: list[dict[str, object]] = []
    for variant in VARIANTS[1:]:
        topology = topologies[variant.topology_name]
        normal, tumor, graph_rows = compute_patient_curvature(
            topology, measurements, variant.modality, variant.affinity
        )
        module_names, module_normal, module_counts = summarize_modules(topology, normal)
        _, module_tumor, _ = summarize_modules(topology, tumor)
        eligible = [index for index, count in enumerate(module_counts) if count >= 20]
        rows = inference_rows(
            module_tumor[:, eligible] - module_normal[:, eligible],
            [module_names[index] for index in eligible],
            [module_counts[index] for index in eligible],
            measurements,
            permutations,
            "module",
        )
        for row in rows:
            row["dataset"] = dataset
            row["variant"] = variant.name
            row["top_incident_genes"] = module_top_genes(
                topology, str(row["module"])
            )
        module_output.extend(rows)
        variant_module_rows = rows

        target_names, target_normal, target_counts = summarize_targets(topology, normal)
        _, target_tumor, _ = summarize_targets(topology, tumor)
        rows = inference_rows(
            target_tumor - target_normal,
            target_names,
            target_counts,
            measurements,
            permutations,
            "target_gene",
        )
        for row in rows:
            row["dataset"] = dataset
            row["variant"] = variant.name
            row["incident_edges"] = target_incident_edges(
                topology, str(row["target_gene"])
            )
        target_output.extend(rows)
        variant_target_rows = rows

        rows = inference_rows(
            np.mean(tumor - normal, axis=1),
            ["all_edges_mean"],
            [len(topology.edges)],
            measurements,
            permutations,
            "summary",
        )
        for row in rows:
            row["dataset"] = dataset
            row["variant"] = variant.name
        global_output.extend(rows)
        variant_global_rows = rows

        if variant.topology_name == "consensus3":
            variant_output = output_root / variant.name
            variant_output.mkdir(parents=True, exist_ok=True)
            write_csv_gz(
                variant_output / "topology_edges.csv.gz", topology_rows(topology)
            )
            write_csv(variant_output / "module_tests.csv", variant_module_rows)
            write_csv(variant_output / "target_node_tests.csv", variant_target_rows)
            write_csv(variant_output / "global_test.csv", variant_global_rows)
            edge_names = [
                f"{edge.module}:{edge.source}->{edge.target}"
                for edge in topology.edges
            ]
            variant_edge_rows = inference_rows(
                tumor - normal,
                edge_names,
                [1] * len(edge_names),
                measurements,
                permutations,
                "edge_id",
            )
            edge_lookup = {
                f"{edge.module}:{edge.source}->{edge.target}": edge
                for edge in topology.edges
            }
            for row in variant_edge_rows:
                edge = edge_lookup[str(row["edge_id"])]
                row["dataset"] = dataset
                row["variant"] = variant.name
                row["module"] = edge.module
                row["source"] = edge.source
                row["target"] = edge.target
                row["sign"] = edge.sign
                row["groups_present"] = edge.groups_present
                row["endpoint_expression_beta"] = ""
                row["endpoint_expression_p"] = ""
                row["endpoint_expression_q"] = ""
                row["endpoint_expression_maxT"] = ""
                row["incremental_beta_adjusted_endpoint"] = ""
                row["incremental_ci95_low"] = ""
                row["incremental_ci95_high"] = ""
                row["incremental_p_nominal_postselection"] = ""
                row["curvature_endpoint_delta_correlation"] = ""
            if variant.name == "consensus3_integrated_geometric":
                baseline_normal, baseline_tumor = compute_endpoint_expression(
                    topology, measurements, "integrated"
                )
                baseline_rows = inference_rows(
                    baseline_tumor - baseline_normal,
                    edge_names,
                    [1] * len(edge_names),
                    measurements,
                    permutations,
                    "edge_id",
                )
                baseline_lookup = {
                    str(row["edge_id"]): row for row in baseline_rows
                }
                for row in variant_edge_rows:
                    baseline = baseline_lookup[str(row["edge_id"])]
                    row["endpoint_expression_beta"] = baseline[
                        "beta_MMR_adjusted"
                    ]
                    row["endpoint_expression_p"] = baseline[
                        "p_Freedman_Lane"
                    ]
                    row["endpoint_expression_q"] = baseline["q_BH_family"]
                    row["endpoint_expression_maxT"] = baseline[
                        "p_maxT_FWER"
                    ]
                write_csv_gz(
                    variant_output / "endpoint_expression_tests.csv.gz",
                    baseline_rows,
                )
                selected_ids = [
                    str(row["edge_id"])
                    for row in variant_edge_rows
                    if float(row["p_maxT_FWER"]) < 0.05
                ]
                incremental_rows = incremental_endpoint_adjustment(
                    topology,
                    tumor - normal,
                    baseline_tumor - baseline_normal,
                    selected_ids,
                    measurements,
                    permutations,
                )
                incremental_lookup = {
                    str(row["edge_id"]): row for row in incremental_rows
                }
                for row in variant_edge_rows:
                    incremental = incremental_lookup.get(str(row["edge_id"]))
                    if incremental is None:
                        continue
                    row["incremental_beta_adjusted_endpoint"] = incremental[
                        "beta_MMR_adjusted_for_endpoint"
                    ]
                    row["incremental_ci95_low"] = incremental["ci95_low_HC3"]
                    row["incremental_ci95_high"] = incremental["ci95_high_HC3"]
                    row["incremental_p_nominal_postselection"] = incremental[
                        "p_Freedman_Lane_nominal_postselection"
                    ]
                    row["curvature_endpoint_delta_correlation"] = incremental[
                        "endpoint_delta_correlation"
                    ]
                write_csv(
                    variant_output / "postselection_incremental_tests.csv",
                    incremental_rows,
                )
            edge_output.extend(variant_edge_rows)
            write_csv_gz(
                variant_output / "edge_tests.csv.gz", variant_edge_rows
            )
            write_bar_svg(
                variant_output / "module_effects.svg",
                variant_module_rows,
                f"{dataset} {variant.name} module effects",
            )
            if variant.name == "consensus3_integrated_geometric":
                write_csv(
                    variant_output / "patient_graph_summary.csv", graph_rows
                )
                write_csv_gz(
                    variant_output / "patient_edge_curvature.csv.gz",
                    edge_patient_rows(topology, measurements, normal, tumor),
                )
                write_csv_gz(
                    variant_output / "patient_module_curvature.csv.gz",
                    module_patient_rows(
                        [module_names[index] for index in eligible],
                        [module_counts[index] for index in eligible],
                        measurements,
                        module_normal[:, eligible],
                        module_tumor[:, eligible],
                    ),
                )
                np.savez_compressed(
                    variant_output / "curvature_arrays.npz",
                    normal=normal,
                    tumor=tumor,
                    delta=tumor - normal,
                    patient_id=np.asarray(
                        [pair.patient_id for pair in measurements.pairs]
                    ),
                    mmr=np.asarray([pair.mmr for pair in measurements.pairs]),
                    edge_module=np.asarray([edge.module for edge in topology.edges]),
                    edge_source=np.asarray([edge.source for edge in topology.edges]),
                    edge_target=np.asarray([edge.target for edge in topology.edges]),
                    edge_sign=np.asarray([edge.sign for edge in topology.edges]),
                )
    return module_output, target_output, global_output, edge_output


def format_effect(row: dict[str, object]) -> str:
    return (
        f"beta={float(row['beta_MMR_adjusted']):.4f}, "
        f"95% HC3 CI [{float(row['ci95_low_HC3']):.4f}, "
        f"{float(row['ci95_high_HC3']):.4f}], "
        f"p={float(row['p_Freedman_Lane']):.4g}, "
        f"q={float(row['q_BH_family']):.4g}, "
        f"maxT={float(row['p_maxT_FWER']):.4g}, "
        f"LOO={float(row['loo_sign_stability']):.3f}"
    )


def write_report(
    output: Path,
    measurements: Measurements,
    topologies: dict[str, dict[str, Topology]],
    primary: dict[str, dict[str, object]],
    sensitivity_modules: Sequence[dict[str, object]],
    sensitivity_targets: Sequence[dict[str, object]],
    sensitivity_edges: Sequence[dict[str, object]],
) -> None:
    lines = [
        "# 患者级 IDOPnet 骨架投影曲率：结果与审计",
        "",
        "## 结论先行",
        "",
        "本分析确实为每位可用患者生成了一张癌旁图和一张肿瘤图，但准确名称是“固定 IDOPnet 共识骨架上的患者特异加权投影”，不是用一个 bulk 样本独立重建完整 IDOPnet。所有结果仍属于同队列探索性分析。",
        "",
        f"- 患者：{len(measurements.pairs)} 对；dMMR={sum(p.mmr == 'dMMR' for p in measurements.pairs)}，pMMR={sum(p.mmr == 'pMMR' for p in measurements.pairs)}。",
        "- 主拓扑：四组 IDOPnet 中都存在且四组符号一致的有向边；不使用组别系数大小。",
        "- 主节点权：患者 RNA 与蛋白 robust-z 的均值，经指数变换和样本内中位数归一化。",
        "- 主曲率：患者特异加权 signed-control Forman 曲率。",
        "- 统计：患者内 T-N；调整 EO/LO 与 T 分期；10,000 次分层 Freedman--Lane 置换；BH 与 maxT；逐患者删除。",
        "",
        "## 主结果",
        "",
    ]
    for dataset in ("bulk", "singlecell"):
        topology = topologies[dataset]["consensus4"]
        result = primary[dataset]
        module_rows = result["module_rows"]
        target_rows = result["target_rows"]
        edge_rows = result["edge_rows"]
        global_row = result["global_rows"][0]
        module_bh = [row for row in module_rows if float(row["q_BH_family"]) < 0.05]
        module_max = [row for row in module_rows if float(row["p_maxT_FWER"]) < 0.05]
        edge_bh = [row for row in edge_rows if float(row["q_BH_family"]) < 0.05]
        edge_max = [row for row in edge_rows if float(row["p_maxT_FWER"]) < 0.05]
        lines.extend(
            [
                f"### {dataset}",
                "",
                f"- 共识图：{len(topology.node_keys)} 个模块内节点实例，{len(topology.edges)} 条有向边，{len(topology.modules)} 个非空模块；其中 {result['eligible_modules']} 个模块达到至少20条边的推断门槛。",
                f"- 全网平均：{format_effect(global_row)}。",
                f"- 模块：BH q<0.05 有 {len(module_bh)} 个；maxT<0.05 有 {len(module_max)} 个。",
                f"- 单边：BH q<0.05 有 {len(edge_bh)} 条；maxT<0.05 有 {len(edge_max)} 条。",
                "",
                "按置换 p 排名前10的模块：",
                "",
                "|模块|边数|调整后效应|95% HC3区间|p|q|maxT|LOO方向|高连接节点|",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in module_rows[:10]:
            lines.append(
                f"|{row['module']}|{row['edge_count']}|{float(row['beta_MMR_adjusted']):.4f}|"
                f"[{float(row['ci95_low_HC3']):.4f}, {float(row['ci95_high_HC3']):.4f}]|"
                f"{float(row['p_Freedman_Lane']):.4g}|{float(row['q_BH_family']):.4g}|"
                f"{float(row['p_maxT_FWER']):.4g}|{float(row['loo_sign_stability']):.3f}|"
                f"{row['top_incident_genes']}|"
            )
        lines.extend(["", "预设目标基因的节点邻域：", ""])
        if target_rows:
            lines.extend(
                [
                    "|基因|相关边数|调整后效应|95% HC3区间|p|q|maxT|LOO方向|",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in target_rows:
                lines.append(
                    f"|{row['target_gene']}|{row['edge_count']}|{float(row['beta_MMR_adjusted']):.4f}|"
                    f"[{float(row['ci95_low_HC3']):.4f}, {float(row['ci95_high_HC3']):.4f}]|"
                    f"{float(row['p_Freedman_Lane']):.4g}|{float(row['q_BH_family']):.4g}|"
                    f"{float(row['p_maxT_FWER']):.4g}|{float(row['loo_sign_stability']):.3f}|"
                )
        else:
            lines.append("共识测量图中没有预设目标基因的可用相关边。")
        lines.append("")

    lines.extend(
        [
            "## 放宽共识后的可分析模块",
            "",
            "严格 consensus4 图用于主检验，但它没有任何模块保留至少20条可测边。以下列出预先规定的 consensus3（至少三组出现、所有出现组符号一致）整合组学敏感性结果。它可以用于判断候选方向，不能替代严格主检验。",
            "",
            "|数据层|模块|边数|效应|95% HC3区间|p|q|maxT|LOO方向|高连接节点|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    relaxed = [
        row
        for row in sensitivity_modules
        if row["variant"] == "consensus3_integrated_geometric"
    ]
    for dataset in ("bulk", "singlecell"):
        for row in [item for item in relaxed if item["dataset"] == dataset][:10]:
            lines.append(
                f"|{dataset}|{row['module']}|{row['edge_count']}|"
                f"{float(row['beta_MMR_adjusted']):.4f}|"
                f"[{float(row['ci95_low_HC3']):.4f}, {float(row['ci95_high_HC3']):.4f}]|"
                f"{float(row['p_Freedman_Lane']):.4g}|{float(row['q_BH_family']):.4g}|"
                f"{float(row['p_maxT_FWER']):.4g}|{float(row['loo_sign_stability']):.3f}|"
                f"{row['top_incident_genes']}|"
            )
    lines.extend(
        [
            "",
            "## consensus3 全边扫描",
            "",
            "consensus3 是放宽后的敏感性拓扑，因此本节属于探索性全边扫描。下表列出 integrated-geometric 定义中通过 maxT 的边。RNA-only、protein-only 和 unit-affinity 版本用于判断这些候选对定义是否敏感。",
            "",
            "|数据层|有向边|曲率效应|曲率p|曲率q|曲率maxT|端点表达q|端点表达maxT|控制端点后效应|控制端点后p*|LOO方向|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    integrated_edges = [
        row
        for row in sensitivity_edges
        if row["variant"] == "consensus3_integrated_geometric"
        and float(row["p_maxT_FWER"]) < 0.05
    ]
    for row in integrated_edges:
        lines.append(
            f"|{row['dataset']}|{row['edge_id']}|{float(row['beta_MMR_adjusted']):.4f}|"
            f"{float(row['p_Freedman_Lane']):.4g}|{float(row['q_BH_family']):.4g}|"
            f"{float(row['p_maxT_FWER']):.4g}|{float(row['endpoint_expression_q']):.4g}|"
            f"{float(row['endpoint_expression_maxT']):.4g}|"
            f"{float(row['incremental_beta_adjusted_endpoint']):.4f}|"
            f"{float(row['incremental_p_nominal_postselection']):.4g}|"
            f"{float(row['loo_sign_stability']):.3f}|"
        )
    lines.extend(
        [
            "",
            "这些边均不属于 consensus4 严格主拓扑，不能升级为确认性结果。",
            "",
            "`*` 控制端点表达后的 p 值属于候选选择后的诊断值，没有校正先选择再检验的过程，只用于判断曲率是否可能超出端点表达。",
        ]
    )
    lines.extend(
        [
            "",
            "## 定义敏感性",
            "",
            "下表列出在各变体共识测量图中实际保留下来的预设目标基因。每个变体内部单独进行多重校正；不同变体之间的 q 值不能合并当作一次确认检验。",
            "",
            "|数据层|变体|基因|实际相关边|效应|p|q|maxT|LOO方向|",
            "|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sensitivity_targets:
        lines.append(
            f"|{row['dataset']}|{row['variant']}|{row['target_gene']}|{row['incident_edges']}|"
            f"{float(row['beta_MMR_adjusted']):.4f}|{float(row['p_Freedman_Lane']):.4g}|"
            f"{float(row['q_BH_family']):.4g}|{float(row['p_maxT_FWER']):.4g}|"
            f"{float(row['loo_sign_stability']):.3f}|"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "1. 这是患者级统计，但拓扑仍来自同一研究的四组 IDOPnet 汇总图，因此不是外部验证。",
            "2. 曲率正负表示带符号有向邻域在患者表达赋权后的几何变化，不能直接翻译成激活、抑制、稳健性或药物敏感性。",
            "3. bulk 信号可能受到肿瘤纯度、免疫细胞和间质细胞比例影响。",
            "4. 如果主结果不能在 RNA-only、protein-only、unit affinity 和 consensus3 中保持方向，应标记为定义敏感。",
            "5. 任何模块或边在独立患者队列复现前都只能称为候选。",
            "",
            "## 输出说明",
            "",
            "每个数据层目录包含共识拓扑、逐患者逐边曲率、患者图汇总、边检验、模块检验、目标节点检验、全局检验和压缩数值数组。",
        ]
    )
    (output / "patient_idopnet_projection_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def self_test() -> None:
    measurements = Measurements(
        [],
        [],
        ["A", "B", "C", "D"],
        {gene: index for index, gene in enumerate("ABCD")},
        {},
        {},
        np.empty((4, 0)),
        np.empty((4, 0)),
        {},
        "",
        "",
    )
    base_edges = [
        EvidenceEdge("M1", "C", "A", 1, 4, 1.0),
        EvidenceEdge("M1", "A", "B", 1, 4, 1.0),
        EvidenceEdge("M1", "B", "D", 1, 4, 1.0),
    ]
    qc = {
        "candidate_edges": 3,
        "sign_conflicts_excluded": 0,
        "insufficient_presence_excluded": 0,
    }
    topology = build_topology("toy", "consensus4", 4, base_edges, measurements, qc)
    curvature, _, _ = signed_control_forman(topology, np.ones(4), "unit")
    central = next(
        index
        for index, edge in enumerate(topology.edges)
        if edge.source == "A" and edge.target == "B"
    )
    assert math.isclose(curvature[central], 0.0)
    opposite = [
        EvidenceEdge("M1", "C", "A", -1, 4, 1.0),
        EvidenceEdge("M1", "A", "B", 1, 4, 1.0),
        EvidenceEdge("M1", "B", "D", -1, 4, 1.0),
    ]
    topology = build_topology("toy", "consensus4", 4, opposite, measurements, qc)
    curvature, _, _ = signed_control_forman(topology, np.ones(4), "unit")
    central = next(
        index
        for index, edge in enumerate(topology.edges)
        if edge.source == "A" and edge.target == "B"
    )
    assert math.isclose(curvature[central], 4.0)
    print("Patient IDOPnet projection self-tests passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", type=Path, default=XLSX_PATH)
    parser.add_argument("--ensembl", type=Path, default=ENSEMBL_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--protein-prevalence", type=float, default=0.50)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.permutations < 99:
        raise ValueError("At least 99 permutations are required")
    if not 0 < args.protein_prevalence <= 1:
        raise ValueError("Protein prevalence must be in (0,1]")

    args.out.mkdir(parents=True, exist_ok=True)
    evidence = {dataset: read_evidence(path) for dataset, path in IDOP_INPUTS.items()}
    candidate_sets: dict[str, dict[str, list[EvidenceEdge]]] = {}
    consensus_qc: dict[str, dict[str, dict[str, int]]] = {}
    all_candidate_genes: set[str] = set()
    for dataset, collection in evidence.items():
        candidate_sets[dataset] = {}
        consensus_qc[dataset] = {}
        for name, minimum in (("consensus4", 4), ("consensus3", 3)):
            candidates, qc = consensus_candidates(collection, minimum)
            candidate_sets[dataset][name] = candidates
            consensus_qc[dataset][name] = qc
            all_candidate_genes.update(edge.source for edge in candidates)
            all_candidate_genes.update(edge.target for edge in candidates)

    measurements = prepare_measurements(
        args.xlsx,
        args.ensembl,
        all_candidate_genes,
        args.protein_prevalence,
    )
    topologies: dict[str, dict[str, Topology]] = {}
    for dataset in IDOP_INPUTS:
        topologies[dataset] = {}
        for name, minimum in (("consensus4", 4), ("consensus3", 3)):
            topologies[dataset][name] = build_topology(
                dataset,
                name,
                minimum,
                candidate_sets[dataset][name],
                measurements,
                consensus_qc[dataset][name],
            )

    topology_qc_rows: list[dict[str, object]] = []
    for dataset, collection in evidence.items():
        for name, topology in topologies[dataset].items():
            topology_qc_rows.append(
                {
                    "dataset": dataset,
                    "topology": name,
                    "source_file": str(collection.path.relative_to(ROOT)),
                    "source_sha256": sha256(collection.path),
                    "raw_rows": collection.raw_rows,
                    "unique_directed_module_arcs": len(collection.grouped_weights),
                    "duplicate_group_arcs": collection.duplicate_group_arcs,
                    "self_loops_removed": collection.self_loops,
                    "invalid_rows": collection.invalid_rows,
                    "sign_label_mismatches": collection.sign_label_mismatches,
                    "candidate_edges_before_measurement": topology.candidate_edges_before_measurement,
                    "sign_conflicts_excluded": topology.sign_conflicts_excluded,
                    "insufficient_presence_excluded": topology.insufficient_presence_excluded,
                    "measured_edges": len(topology.edges),
                    "module_node_instances": len(topology.node_keys),
                    "measured_unique_genes": len(
                        {gene for _, gene in topology.node_keys}
                    ),
                    "nonempty_modules": len(topology.modules),
                    "modules_ge20_edges": sum(
                        len(indices) >= 20
                        for indices in topology.module_edge_indices.values()
                    ),
                }
            )
    write_csv(args.out / "topology_qc.csv", topology_qc_rows)

    onset = np.asarray(
        [pair.patient_id.startswith("E") for pair in measurements.pairs], dtype=float
    )
    permutations = make_stratified_permutations(onset, args.permutations, args.seed)
    primary: dict[str, dict[str, object]] = {}
    sensitivity_modules: list[dict[str, object]] = []
    sensitivity_targets: list[dict[str, object]] = []
    sensitivity_global: list[dict[str, object]] = []
    sensitivity_edges: list[dict[str, object]] = []
    for dataset in ("bulk", "singlecell"):
        primary[dataset] = analyze_primary(
            topologies[dataset]["consensus4"],
            measurements,
            permutations,
            args.out / dataset,
        )
        modules, targets, global_rows, edge_rows = analyze_sensitivity(
            dataset,
            topologies[dataset],
            measurements,
            permutations,
            args.out / dataset,
        )
        sensitivity_modules.extend(modules)
        sensitivity_targets.extend(targets)
        sensitivity_global.extend(global_rows)
        sensitivity_edges.extend(edge_rows)
    write_csv(args.out / "sensitivity_module_tests.csv", sensitivity_modules)
    write_csv(args.out / "sensitivity_target_tests.csv", sensitivity_targets)
    write_csv(args.out / "sensitivity_global_tests.csv", sensitivity_global)
    write_csv_gz(args.out / "sensitivity_edge_tests.csv.gz", sensitivity_edges)

    measured_gene_rows = [
        {
            "gene": gene,
            "ensembl_id": measurements.ensembl_ids[gene],
            "protein_ids": ";".join(measurements.protein_ids[gene]),
            "max_protein_prevalence": measurements.protein_prevalence[gene],
        }
        for gene in measurements.genes
    ]
    write_csv(args.out / "measured_gene_map.csv", measured_gene_rows)
    write_report(
        args.out,
        measurements,
        topologies,
        primary,
        sensitivity_modules,
        sensitivity_targets,
        sensitivity_edges,
    )

    manifest = {
        "analysis": "patient-level IDOPnet-anchored weighted signed-control Forman curvature",
        "protocol": str(PROTOCOL_PATH.relative_to(ROOT)),
        "evidence_scope": "exploratory within-cohort projection; not independently re-estimated patient IDOPnet",
        "patients": len(measurements.pairs),
        "dMMR": sum(pair.mmr == "dMMR" for pair in measurements.pairs),
        "pMMR": sum(pair.mmr == "pMMR" for pair in measurements.pairs),
        "permutations": args.permutations,
        "seed": args.seed,
        "protein_prevalence_threshold": args.protein_prevalence,
        "xlsx_sha256": measurements.xlsx_hash,
        "ensembl_sha256": measurements.ensembl_hash,
        "node_mass": "exp(clip((robust_z_protein+robust_z_log2CPM_RNA)/2,-3,3)); sample-median normalized",
        "edge_affinity": "sqrt(node_mass_source*node_mass_target)",
        "topology_rule_primary": "arc present in 4/4 group exports with unanimous sign; group coefficient magnitude unused",
        "topology_rule_sensitivity": "arc present in >=3/4 group exports with unanimous observed sign",
        "statistics": "paired T-N; dMMR coefficient adjusted EO/LO and T stage; HC3 CI; stratified Freedman-Lane; BH and maxT; LOO",
        "topologies": {
            dataset: {
                name: {
                    "edges": len(topology.edges),
                    "module_node_instances": len(topology.node_keys),
                    "unique_genes": len({gene for _, gene in topology.node_keys}),
                    "modules": len(topology.modules),
                }
                for name, topology in by_name.items()
            }
            for dataset, by_name in topologies.items()
        },
    }
    (args.out / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Complete: {args.out}", flush=True)


if __name__ == "__main__":
    main()
