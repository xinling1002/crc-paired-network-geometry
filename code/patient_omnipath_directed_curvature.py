#!/usr/bin/env python
"""Patient-level directed ORC on a frozen, measured OmniPath prior graph.

Evidence level: experimental.  The graph is fixed without using N/T, MMR or
EO/LO outcomes.  For an edge u->v, mass on predecessors of u is transported
to mass on successors of v using fixed directed hop distance.  Sample-specific
positive node weights come from integrated protein/RNA robust z scores.

This uses the Eidi--Jost in-to-out support convention with project-specific
expression-weighted probability measures.  It has no idleness alpha.
Activation/inhibition signs are annotations and never negative masses.
"""

from __future__ import annotations

import argparse
import csv
import gzip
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

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy.stats import spearmanr
from scipy.stats import t as student_t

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


XLSX_PATH = ROOT / "SampleID_Group.xlsx"
PKN_PATH = ROOT / "jingyan" / "step2b_i_frozen_signaling_pkn.gz"
ENSEMBL_PATH = (
    ROOT / "references" / "ensembl" / "ensembl116_hsapiens_gene_map.tsv"
)
OUTPUT_ROOT = ROOT / "results" / "patient_omnipath_directed_curvature"

EXPECTED_HASHES = {
    "xlsx": "E29F1D45917345AFEB74A9A645ACAA48E8197E20AFD50D8F7B2AE4D2FF4303BC",
    "pkn": "DA30E057C4BDC6BF0EC3153C89A319459060B9154EC60D9C6EA4495217064FA8",
    "ensembl": "D567D578F1CCF752B7F5AF5CB874A30926EF05174BD1940AF4112A099A83A412",
}


@dataclass(frozen=True)
class DirectedEdge:
    edge_id: str
    source: str
    target: str
    sign: int
    context_status: str
    evidence_tier: str
    n_references: int
    n_resources: int
    resources: str
    references: str


@dataclass
class TransportProblem:
    source_support: np.ndarray
    target_support: np.ndarray
    cost: np.ndarray
    equality: csr_matrix | None


@dataclass
class DirectedTopology:
    name: str
    nodes: list[str]
    node_position: dict[str, int]
    edges: list[DirectedEdge]
    indegree: np.ndarray
    outdegree: np.ndarray
    problems: list[TransportProblem]
    component_sizes: list[int]


@dataclass
class PreparedData:
    metadata: list[dict[str, str]]
    pairs: list[PatientPair]
    genes: list[str]
    protein_ids: dict[str, list[str]]
    ensembl_id: dict[str, str]
    protein_z: np.ndarray
    rna_z: np.ndarray
    selected_gene_count: int
    pkn_input_nodes: int
    pkn_input_edges: int
    full: DirectedTopology
    supported: DirectedTopology


@dataclass
class ModelStats:
    beta: np.ndarray
    se_hc3: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    t_ols: np.ndarray


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def check_hash(path: Path, key: str, skip: bool) -> str:
    observed = sha256(path)
    expected = EXPECTED_HASHES[key]
    if not skip and observed != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {observed} != {expected}")
    return observed


def read_pkn(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    seen_pairs: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()
    for row in rows:
        pair = (row["source"], row["target"])
        if row["source"] == row["target"]:
            raise ValueError(f"Self-loop outside definition: {pair}")
        if pair in seen_pairs or row["edge_id"] in seen_ids:
            raise ValueError(f"Duplicate PKN edge: {pair}/{row['edge_id']}")
        if row["sign"] not in {"1", "-1"}:
            raise ValueError(f"Unexpected biological sign: {row['sign']}")
        seen_pairs.add(pair)
        seen_ids.add(row["edge_id"])
    return rows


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


def weak_components(edges: Sequence[DirectedEdge]) -> list[int]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
    seen: set[str] = set()
    sizes: list[int] = []
    for start in adjacency:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for neighbor in adjacency[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        sizes.append(size)
    return sorted(sizes, reverse=True)


def directed_cost_matrix(
    predecessors: np.ndarray,
    successors: np.ndarray,
    outgoing: Sequence[set[int]],
    incoming: Sequence[set[int]],
) -> np.ndarray:
    """Directed hop costs; the central route guarantees costs at most three."""
    cost = np.full((len(predecessors), len(successors)), 3.0, dtype=float)
    for i, predecessor in enumerate(predecessors):
        predecessor_out = outgoing[int(predecessor)]
        for j, successor in enumerate(successors):
            successor_int = int(successor)
            if int(predecessor) == successor_int:
                cost[i, j] = 0.0
            elif successor_int in predecessor_out:
                cost[i, j] = 1.0
            elif predecessor_out.intersection(incoming[successor_int]):
                cost[i, j] = 2.0
    return cost


def transport_equality(rows: int, columns: int) -> csr_matrix | None:
    if rows <= 2 or columns <= 2:
        return None
    variable_count = rows * columns
    supply_rows = np.repeat(np.arange(rows, dtype=int), columns)
    supply_columns = np.arange(variable_count, dtype=int)
    demand_rows = np.repeat(
        np.arange(rows, rows + columns - 1, dtype=int), rows
    )
    demand_columns = np.concatenate(
        [np.arange(j, variable_count, columns, dtype=int) for j in range(columns - 1)]
    )
    return coo_matrix(
        (
            np.ones(variable_count + rows * (columns - 1)),
            (
                np.concatenate([supply_rows, demand_rows]),
                np.concatenate([supply_columns, demand_columns]),
            ),
        ),
        shape=(rows + columns - 1, variable_count),
    ).tocsr()


def build_topology(name: str, rows: Sequence[dict[str, str]]) -> DirectedTopology:
    edges = [
        DirectedEdge(
            row["edge_id"],
            row["source"],
            row["target"],
            int(row["sign"]),
            row["context_status"],
            row["evidence_tier"],
            int(row["n_references"]),
            int(row["n_resources"]),
            row["resources"],
            row["references"],
        )
        for row in rows
    ]
    nodes = sorted({edge.source for edge in edges} | {edge.target for edge in edges})
    position = {node: index for index, node in enumerate(nodes)}
    incoming: list[set[int]] = [set() for _ in nodes]
    outgoing: list[set[int]] = [set() for _ in nodes]
    for edge in edges:
        u, v = position[edge.source], position[edge.target]
        outgoing[u].add(v)
        incoming[v].add(u)
    problems: list[TransportProblem] = []
    for edge in edges:
        u, v = position[edge.source], position[edge.target]
        predecessors = np.asarray(sorted(incoming[u]) or [u], dtype=int)
        successors = np.asarray(sorted(outgoing[v]) or [v], dtype=int)
        cost = directed_cost_matrix(predecessors, successors, outgoing, incoming)
        problems.append(
            TransportProblem(
                predecessors,
                successors,
                cost,
                transport_equality(*cost.shape),
            )
        )
    return DirectedTopology(
        name,
        nodes,
        position,
        edges,
        np.asarray([len(item) for item in incoming], dtype=int),
        np.asarray([len(item) for item in outgoing], dtype=int),
        problems,
        weak_components(edges),
    )


def prepare_data(
    xlsx: Path,
    pkn_path: Path,
    ensembl_path: Path,
    protein_prevalence_threshold: float,
) -> PreparedData:
    print("Reading metadata, protein and RNA count matrices", flush=True)
    with MinimalXlsxReader(xlsx) as workbook:
        metadata = workbook.read_metadata()
        augment_metadata(metadata)
        protein_samples, protein_labels, protein_raw = workbook.read_numeric_matrix(
            "Proteomics", 2
        )
        rna_samples, rna_labels, rna_raw = workbook.read_numeric_matrix(
            "RNASeq-Count", 1
        )
    pkn = read_pkn(pkn_path)
    pkn_nodes = {row["source"] for row in pkn} | {row["target"] for row in pkn}
    symbol_map = read_symbol_to_ensembl(ensembl_path)
    rna_ids = [label[0].split(".", 1)[0] for label in rna_labels]
    rna_position = {identifier: index for index, identifier in enumerate(rna_ids)}
    rna_id_set = set(rna_ids)

    protein_full = reindex_feature_columns(
        protein_raw, protein_samples, metadata, "Protein_ID"
    )
    protein_z_full, protein_prevalence = preprocess_protein(protein_full, "missing")
    rna_z_source = preprocess_rna_count(rna_raw)
    rna_z_full = reindex_feature_columns(
        rna_z_source, rna_samples, metadata, "RNASeq_ID"
    )
    del protein_raw, protein_full, rna_raw, rna_z_source

    protein_rows: dict[str, list[int]] = defaultdict(list)
    protein_ids: dict[str, list[str]] = defaultdict(list)
    for index, (protein_id, gene) in enumerate(protein_labels):
        if gene and protein_prevalence[index] >= protein_prevalence_threshold:
            protein_rows[gene].append(index)
            protein_ids[gene].append(protein_id)

    ensembl_id: dict[str, str] = {}
    for gene in pkn_nodes:
        candidates = symbol_map.get(gene, set()) & rna_id_set
        if len(candidates) == 1:
            ensembl_id[gene] = next(iter(candidates))
    selected = sorted(set(protein_rows) & set(ensembl_id) & pkn_nodes)
    selected_set = set(selected)
    full_rows = [
        row
        for row in pkn
        if row["source"] in selected_set and row["target"] in selected_set
    ]
    supported_rows = [row for row in full_rows if row["context_status"] == "supported"]
    if len(selected) != 2353 or len(full_rows) != 4011 or len(supported_rows) != 627:
        raise ValueError(
            "Frozen graph audit changed: "
            f"genes={len(selected)}, full={len(full_rows)}, supported={len(supported_rows)}"
        )

    genes = sorted({row["source"] for row in full_rows} | {row["target"] for row in full_rows})
    protein_z_rows: list[np.ndarray] = []
    rna_z_rows: list[np.ndarray] = []
    for gene in genes:
        p_rows = protein_z_full[np.asarray(protein_rows[gene], dtype=int)]
        protein_z_rows.append(np.nanmedian(p_rows, axis=0))
        rna_z_rows.append(rna_z_full[rna_position[ensembl_id[gene]]])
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
    if len(metadata) != 130 or len(all_pairs) != 64 or len(pairs) != 62:
        raise ValueError(
            f"Pairing audit changed: samples={len(metadata)}, complete={len(all_pairs)}, usable={len(pairs)}"
        )
    if not np.all(np.isfinite(protein_z)):
        raise ValueError("Non-finite protein z score after gene aggregation")
    used_positions = np.asarray(
        [item for pair in pairs for item in (pair.normal_position, pair.tumor_position)],
        dtype=int,
    )
    if not np.all(np.isfinite(rna_z[:, used_positions])):
        raise ValueError("Non-finite RNA z score in an included patient")

    print(
        f"Frozen measurable graph: {len(genes)} on-edge genes, "
        f"{len(full_rows)} full edges, {len(supported_rows)} supported edges; "
        f"usable pairs={len(pairs)}",
        flush=True,
    )
    return PreparedData(
        metadata,
        pairs,
        genes,
        {gene: sorted(protein_ids[gene]) for gene in selected},
        ensembl_id,
        protein_z,
        rna_z,
        len(selected),
        len(pkn_nodes),
        len(pkn),
        build_topology("full", full_rows),
        build_topology("supported", supported_rows),
    )


def normalized(values: np.ndarray) -> np.ndarray:
    total = float(np.sum(values))
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Probability measure has non-positive mass")
    return values / total


def two_row_transport(cost: np.ndarray, supply: np.ndarray, demand: np.ndarray) -> float:
    """Exact 2-by-n transportation solver by reduced-cost sorting."""
    remaining = float(supply[0])
    allocation = np.zeros(len(demand), dtype=float)
    differences = cost[0] - cost[1]
    for index in np.argsort(differences, kind="stable"):
        amount = min(remaining, float(demand[index]))
        allocation[index] = amount
        remaining -= amount
        if remaining <= 1e-13:
            break
    if abs(remaining) > 1e-9:
        raise AssertionError("Two-row transportation mass mismatch")
    return float(np.dot(demand, cost[1]) + np.dot(allocation, differences))


def transport_cost(
    problem: TransportProblem,
    supply: np.ndarray,
    demand: np.ndarray,
    force_lp: bool = False,
) -> float:
    cost = problem.cost
    rows, columns = cost.shape
    if not force_lp:
        if rows == 1:
            return float(np.dot(demand, cost[0]))
        if columns == 1:
            return float(np.dot(supply, cost[:, 0]))
        additive_error = cost - cost[:, [0]] - cost[[0], :] + cost[0, 0]
        if np.all(np.abs(additive_error) < 1e-12):
            return float(np.dot(supply, cost[:, 0]) + np.dot(demand, cost[0] - cost[0, 0]))
        if rows == 2:
            return two_row_transport(cost, supply, demand)
        if columns == 2:
            return two_row_transport(cost.T, demand, supply)
    equality = problem.equality
    if equality is None:
        equality = transport_equality(rows, columns)
        if equality is None:
            # force_lp is only used in tests for small problems.
            variable_count = rows * columns
            matrix = np.zeros((rows + columns - 1, variable_count), dtype=float)
            for i in range(rows):
                matrix[i, i * columns : (i + 1) * columns] = 1.0
            for j in range(columns - 1):
                matrix[rows + j, j::columns] = 1.0
            equality = csr_matrix(matrix)
    marginals = np.concatenate([supply, demand[:-1]])
    result = linprog(
        cost.ravel(),
        A_eq=equality,
        b_eq=marginals,
        bounds=(0.0, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Optimal transport failed: {result.message}")
    return float(result.fun)


def sample_weights(
    data: PreparedData, metadata_position: int, modality: str = "integrated"
) -> np.ndarray:
    if modality == "integrated":
        log_weight = 0.5 * (
            data.protein_z[:, metadata_position] + data.rna_z[:, metadata_position]
        )
    elif modality == "protein":
        log_weight = data.protein_z[:, metadata_position]
    elif modality == "rna":
        log_weight = data.rna_z[:, metadata_position]
    else:
        raise ValueError(f"Unknown modality: {modality}")
    return np.exp(np.clip(log_weight, -3.0, 3.0))


def topology_weights(
    data: PreparedData,
    topology: DirectedTopology,
    metadata_position: int,
    modality: str = "integrated",
) -> np.ndarray:
    all_weights = sample_weights(data, metadata_position, modality)
    position = {gene: index for index, gene in enumerate(data.genes)}
    return np.asarray([all_weights[position[node]] for node in topology.nodes])


def compute_curvature(topology: DirectedTopology, weights: np.ndarray) -> np.ndarray:
    output = np.empty(len(topology.edges), dtype=float)
    for index, problem in enumerate(topology.problems):
        supply = normalized(weights[problem.source_support])
        demand = normalized(weights[problem.target_support])
        output[index] = 1.0 - transport_cost(problem, supply, demand)
    if np.min(output) < -2.0 - 1e-8 or np.max(output) > 1.0 + 1e-8:
        raise AssertionError("Directed ORC outside theoretical [-2,1] range")
    return output


def compute_all(
    data: PreparedData,
    topology: DirectedTopology,
) -> tuple[np.ndarray, np.ndarray]:
    normal = np.empty((len(data.pairs), len(topology.edges)), dtype=float)
    tumor = np.empty_like(normal)
    start = time.perf_counter()
    for index, pair in enumerate(data.pairs):
        normal[index] = compute_curvature(
            topology, topology_weights(data, topology, pair.normal_position)
        )
        tumor[index] = compute_curvature(
            topology, topology_weights(data, topology, pair.tumor_position)
        )
        if (index + 1) % 5 == 0 or index + 1 == len(data.pairs):
            elapsed = time.perf_counter() - start
            print(
                f"  [{topology.name}] pairs {index + 1}/{len(data.pairs)} "
                f"({elapsed:.1f}s)",
                flush=True,
            )
    return normal, tumor


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    output = np.full(values.shape, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0:
        return output
    order = finite[np.argsort(values[finite])]
    adjusted = values[order] * finite.size / np.arange(1, finite.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    output[order] = np.minimum(adjusted, 1.0)
    return output


def safe_t_statistic(values: np.ndarray) -> np.ndarray:
    n = values.shape[0]
    means = np.mean(values, axis=0)
    standard_error = np.std(values, axis=0, ddof=1) / math.sqrt(n)
    return np.divide(
        means,
        standard_error,
        out=np.zeros_like(means),
        where=standard_error > 1e-15,
    )


def sign_flip_test(
    delta: np.ndarray,
    count: int,
    seed: int,
    batch_size: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-sided paired randomization p, BH q is computed separately, and maxT p."""
    observed = safe_t_statistic(delta)
    observed_abs = np.abs(observed)
    exceed = np.zeros(delta.shape[1], dtype=np.int64)
    max_exceed = np.zeros(delta.shape[1], dtype=np.int64)
    sum_squares = np.sum(delta * delta, axis=0)
    rng = np.random.default_rng(seed)
    n = delta.shape[0]
    for start in range(0, count, batch_size):
        current = min(batch_size, count - start)
        signs = 2.0 * rng.integers(0, 2, size=(current, n)) - 1.0
        means = signs @ delta / n
        variances = np.maximum((sum_squares[None, :] - n * means * means) / (n - 1), 0.0)
        standard_error = np.sqrt(variances / n)
        t_values = np.divide(
            means,
            standard_error,
            out=np.zeros_like(means),
            where=standard_error > 1e-15,
        )
        absolute = np.abs(t_values)
        exceed += np.sum(absolute >= observed_abs[None, :] - 1e-12, axis=0)
        maxima = np.max(absolute, axis=1)
        max_exceed += np.sum(maxima[:, None] >= observed_abs[None, :] - 1e-12, axis=0)
    denominator = count + 1.0
    return observed, (exceed + 1.0) / denominator, (max_exceed + 1.0) / denominator


def make_design(pairs: Sequence[PatientPair]) -> tuple[np.ndarray, list[str]]:
    mmr = np.asarray([pair.mmr == "dMMR" for pair in pairs], dtype=float)
    onset = np.asarray([pair.patient_id.startswith("E") for pair in pairs], dtype=float)
    stages = [pair.stratum.split("|", 1)[1] for pair in pairs]
    levels = sorted(set(stages))
    columns = [np.ones(len(pairs)), mmr, onset]
    names = ["intercept", "dMMR", "EO"]
    for level in levels[1:]:
        columns.append(np.asarray([stage == level for stage in stages], dtype=float))
        names.append(f"Tstage_{level}")
    return np.column_stack(columns), names


def fit_model(y: np.ndarray, design: np.ndarray, coefficient: int) -> ModelStats:
    if y.ndim == 1:
        y = y[:, None]
    rank = int(np.linalg.matrix_rank(design))
    dof = design.shape[0] - rank
    pinv = np.linalg.pinv(design)
    coefficients = pinv @ y
    fitted = design @ coefficients
    residual = y - fitted
    xtx_inv = np.linalg.pinv(design.T @ design)
    sigma2 = np.sum(residual * residual, axis=0) / dof
    se_classic = np.sqrt(np.maximum(sigma2 * xtx_inv[coefficient, coefficient], 0.0))
    t_ols = np.divide(
        coefficients[coefficient],
        se_classic,
        out=np.zeros_like(se_classic),
        where=se_classic > 1e-15,
    )
    leverage = np.sum(design * (design @ xtx_inv), axis=1)
    safe = np.maximum(1.0 - leverage, 1e-8)
    influence = pinv[coefficient]
    se_hc3 = np.sqrt(
        np.sum((influence[:, None] ** 2) * (residual / safe[:, None]) ** 2, axis=0)
    )
    critical = float(student_t.ppf(0.975, dof))
    beta = coefficients[coefficient]
    return ModelStats(beta, se_hc3, beta - critical * se_hc3, beta + critical * se_hc3, t_ols)


def block_permutations(labels: Sequence[str], count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    labels_array = np.asarray(labels)
    groups = [np.flatnonzero(labels_array == value) for value in sorted(set(labels))]
    base = np.arange(len(labels), dtype=np.int16)
    output = np.empty((count, len(labels)), dtype=np.int16)
    for index in range(count):
        current = base.copy()
        for group in groups:
            current[group] = rng.permutation(group)
        output[index] = current
    return output


def freedman_lane(
    y: np.ndarray,
    design: np.ndarray,
    coefficient: int,
    permutations: np.ndarray,
    observed_t: np.ndarray,
    batch_size: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    reduced = np.delete(design, coefficient, axis=1)
    reduced_fit = reduced @ (np.linalg.pinv(reduced) @ y)
    reduced_residual = y - reduced_fit
    full_pinv = np.linalg.pinv(design)
    xtx_inv = np.linalg.pinv(design.T @ design)
    dof = design.shape[0] - int(np.linalg.matrix_rank(design))
    exceed = np.zeros(y.shape[1], dtype=np.int64)
    max_exceed = np.zeros(y.shape[1], dtype=np.int64)
    observed_abs = np.abs(observed_t)
    for start in range(0, len(permutations), batch_size):
        index = permutations[start : start + batch_size]
        pseudo = reduced_fit[None, :, :] + reduced_residual[index, :]
        coefficients = np.einsum("pn,bne->bpe", full_pinv, pseudo, optimize=True)
        fitted = np.einsum("np,bpe->bne", design, coefficients, optimize=True)
        residual = pseudo - fitted
        sigma2 = np.sum(residual * residual, axis=1) / dof
        standard_error = np.sqrt(np.maximum(sigma2 * xtx_inv[coefficient, coefficient], 0.0))
        t_values = np.divide(
            coefficients[:, coefficient, :],
            standard_error,
            out=np.zeros_like(standard_error),
            where=standard_error > 1e-15,
        )
        absolute = np.abs(t_values)
        exceed += np.sum(absolute >= observed_abs[None, :] - 1e-12, axis=0)
        maxima = np.max(absolute, axis=1)
        max_exceed += np.sum(maxima[:, None] >= observed_abs[None, :] - 1e-12, axis=0)
    denominator = len(permutations) + 1.0
    return (exceed + 1.0) / denominator, (max_exceed + 1.0) / denominator


def analyze_statistics(
    delta: np.ndarray,
    pairs: Sequence[PatientPair],
    permutation_count: int,
    seed: int,
) -> dict[str, np.ndarray]:
    paired_t, paired_p, paired_max = sign_flip_test(delta, permutation_count, seed)
    design, names = make_design(pairs)
    if names[:3] != ["intercept", "dMMR", "EO"]:
        raise AssertionError("Unexpected design order")
    mmr_stats = fit_model(delta, design, 1)
    onset_stats = fit_model(delta, design, 2)
    onset_labels = ["EO" if pair.patient_id.startswith("E") else "LO" for pair in pairs]
    mmr_labels = [pair.mmr for pair in pairs]
    mmr_permutations = block_permutations(onset_labels, permutation_count, seed + 1)
    onset_permutations = block_permutations(mmr_labels, permutation_count, seed + 2)
    mmr_p, mmr_max = freedman_lane(
        delta, design, 1, mmr_permutations, mmr_stats.t_ols
    )
    onset_p, onset_max = freedman_lane(
        delta, design, 2, onset_permutations, onset_stats.t_ols
    )
    return {
        "paired_t": paired_t,
        "paired_p": paired_p,
        "paired_q": benjamini_hochberg(paired_p),
        "paired_maxT": paired_max,
        "mmr_beta": mmr_stats.beta,
        "mmr_se_hc3": mmr_stats.se_hc3,
        "mmr_ci_low": mmr_stats.ci_low,
        "mmr_ci_high": mmr_stats.ci_high,
        "mmr_p": mmr_p,
        "mmr_q": benjamini_hochberg(mmr_p),
        "mmr_maxT": mmr_max,
        "onset_beta": onset_stats.beta,
        "onset_se_hc3": onset_stats.se_hc3,
        "onset_ci_low": onset_stats.ci_low,
        "onset_ci_high": onset_stats.ci_high,
        "onset_p": onset_p,
        "onset_q": benjamini_hochberg(onset_p),
        "onset_maxT": onset_max,
    }


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_patient_edges(
    path: Path,
    data: PreparedData,
    results: Sequence[tuple[DirectedTopology, np.ndarray, np.ndarray]],
) -> None:
    fields = [
        "topology", "patient_id", "mmr", "onset", "tstage", "edge_id",
        "source", "target", "sign", "kappa_N", "kappa_T", "delta_T_minus_N",
    ]
    with gzip.open(path, "wt", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for topology, normal, tumor in results:
            for patient_index, pair in enumerate(data.pairs):
                for edge_index, edge in enumerate(topology.edges):
                    writer.writerow(
                        {
                            "topology": topology.name,
                            "patient_id": pair.patient_id,
                            "mmr": pair.mmr,
                            "onset": "EO" if pair.patient_id.startswith("E") else "LO",
                            "tstage": pair.stratum.split("|", 1)[1],
                            "edge_id": edge.edge_id,
                            "source": edge.source,
                            "target": edge.target,
                            "sign": edge.sign,
                            "kappa_N": normal[patient_index, edge_index],
                            "kappa_T": tumor[patient_index, edge_index],
                            "delta_T_minus_N": tumor[patient_index, edge_index] - normal[patient_index, edge_index],
                        }
                    )


def edge_stat_rows(
    topology: DirectedTopology,
    normal: np.ndarray,
    tumor: np.ndarray,
    stats: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    delta = tumor - normal
    rows: list[dict[str, object]] = []
    for index, edge in enumerate(topology.edges):
        u, v = topology.node_position[edge.source], topology.node_position[edge.target]
        row: dict[str, object] = {
            "topology": topology.name,
            "edge_id": edge.edge_id,
            "source": edge.source,
            "target": edge.target,
            "sign": edge.sign,
            "context_status": edge.context_status,
            "evidence_tier": edge.evidence_tier,
            "n_references": edge.n_references,
            "n_resources": edge.n_resources,
            "source_indegree": int(topology.indegree[u]),
            "target_outdegree": int(topology.outdegree[v]),
            "directed_forman_fixed": int(2 - topology.indegree[u] - topology.outdegree[v]),
            "mean_kappa_N": float(np.mean(normal[:, index])),
            "mean_kappa_T": float(np.mean(tumor[:, index])),
            "mean_delta": float(np.mean(delta[:, index])),
            "median_delta": float(np.median(delta[:, index])),
            "sd_delta": float(np.std(delta[:, index], ddof=1)),
        }
        for key, values in stats.items():
            row[key] = float(values[index])
        rows.append(row)
    return rows


def write_subject_summary(
    path: Path,
    data: PreparedData,
    results: Sequence[tuple[DirectedTopology, np.ndarray, np.ndarray]],
) -> None:
    fields = [
        "topology", "patient_id", "mmr", "onset", "tstage", "mean_kappa_N",
        "mean_kappa_T", "mean_edge_delta", "median_edge_delta", "mean_abs_edge_delta",
    ]
    rows: list[dict[str, object]] = []
    for topology, normal, tumor in results:
        delta = tumor - normal
        for index, pair in enumerate(data.pairs):
            rows.append(
                {
                    "topology": topology.name,
                    "patient_id": pair.patient_id,
                    "mmr": pair.mmr,
                    "onset": "EO" if pair.patient_id.startswith("E") else "LO",
                    "tstage": pair.stratum.split("|", 1)[1],
                    "mean_kappa_N": float(np.mean(normal[index])),
                    "mean_kappa_T": float(np.mean(tumor[index])),
                    "mean_edge_delta": float(np.mean(delta[index])),
                    "median_edge_delta": float(np.median(delta[index])),
                    "mean_abs_edge_delta": float(np.mean(np.abs(delta[index]))),
                }
            )
    write_csv(path, rows, fields)


def write_graph_tables(data: PreparedData, output: Path) -> None:
    all_genes = sorted(data.protein_ids)
    full_nodes = set(data.full.nodes)
    supported_nodes = set(data.supported.nodes)
    node_fields = [
        "gene", "ensembl_id", "protein_ids", "selected_multimodal", "in_full_graph",
        "in_supported_graph", "full_indegree", "full_outdegree", "supported_indegree",
        "supported_outdegree",
    ]
    node_rows: list[dict[str, object]] = []
    for gene in all_genes:
        full_i = data.full.node_position.get(gene)
        supported_i = data.supported.node_position.get(gene)
        node_rows.append(
            {
                "gene": gene,
                "ensembl_id": data.ensembl_id[gene],
                "protein_ids": ";".join(data.protein_ids[gene]),
                "selected_multimodal": 1,
                "in_full_graph": int(gene in full_nodes),
                "in_supported_graph": int(gene in supported_nodes),
                "full_indegree": int(data.full.indegree[full_i]) if full_i is not None else 0,
                "full_outdegree": int(data.full.outdegree[full_i]) if full_i is not None else 0,
                "supported_indegree": int(data.supported.indegree[supported_i]) if supported_i is not None else 0,
                "supported_outdegree": int(data.supported.outdegree[supported_i]) if supported_i is not None else 0,
            }
        )
    write_csv(output / "frozen_graph_nodes.csv", node_rows, node_fields)
    edge_fields = [
        "topology", "edge_id", "source", "target", "sign", "context_status",
        "evidence_tier", "n_references", "n_resources", "resources", "references",
    ]
    with gzip.open(output / "frozen_graph_edges.csv.gz", "wt", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=edge_fields)
        writer.writeheader()
        for topology in (data.full, data.supported):
            for edge in topology.edges:
                writer.writerow(
                    {
                        "topology": topology.name,
                        "edge_id": edge.edge_id,
                        "source": edge.source,
                        "target": edge.target,
                        "sign": edge.sign,
                        "context_status": edge.context_status,
                        "evidence_tier": edge.evidence_tier,
                        "n_references": edge.n_references,
                        "n_resources": edge.n_resources,
                        "resources": edge.resources,
                        "references": edge.references,
                    }
                )


def global_test(delta: np.ndarray, count: int, seed: int) -> dict[str, float]:
    subject_mean = np.mean(delta, axis=1)[:, None]
    t_value, p_value, max_value = sign_flip_test(subject_mean, count, seed)
    mean = float(np.mean(subject_mean))
    se = float(np.std(subject_mean, ddof=1) / math.sqrt(len(subject_mean)))
    critical = float(student_t.ppf(0.975, len(subject_mean) - 1))
    return {
        "mean": mean,
        "ci_low": mean - critical * se,
        "ci_high": mean + critical * se,
        "t": float(t_value[0]),
        "p_signflip": float(p_value[0]),
        "p_maxT": float(max_value[0]),
    }


def cross_topology_stability(
    full_rows: Sequence[dict[str, object]],
    supported_rows: Sequence[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Compare each supported central edge after recomputing both neighborhoods."""
    full = {str(row["edge_id"]): row for row in full_rows}
    output: list[dict[str, object]] = []
    for supported in supported_rows:
        edge_id = str(supported["edge_id"])
        primary = full[edge_id]
        full_delta = float(primary["mean_delta"])
        supported_delta = float(supported["mean_delta"])
        both_nonzero = abs(full_delta) > 1e-12 and abs(supported_delta) > 1e-12
        same_direction = both_nonzero and np.sign(full_delta) == np.sign(supported_delta)
        both_bh = (
            same_direction
            and float(primary["paired_q"]) < 0.05
            and float(supported["paired_q"]) < 0.05
        )
        both_maxt = (
            same_direction
            and float(primary["paired_maxT"]) < 0.05
            and float(supported["paired_maxT"]) < 0.05
        )
        output.append(
            {
                "edge_id": edge_id,
                "source": primary["source"],
                "target": primary["target"],
                "sign": primary["sign"],
                "full_mean_delta": full_delta,
                "supported_mean_delta": supported_delta,
                "both_nonzero": int(both_nonzero),
                "same_direction_when_nonzero": int(same_direction),
                "full_paired_q": primary["paired_q"],
                "supported_paired_q": supported["paired_q"],
                "full_paired_maxT": primary["paired_maxT"],
                "supported_paired_maxT": supported["paired_maxT"],
                "robust_bh_same_direction": int(both_bh),
                "robust_maxT_same_direction": int(both_maxt),
                "robust_both_adjustments": int(both_bh and both_maxt),
            }
        )
    x = np.asarray([float(row["full_mean_delta"]) for row in output])
    y = np.asarray([float(row["supported_mean_delta"]) for row in output])
    informative = np.asarray([bool(int(row["both_nonzero"])) for row in output])
    same = np.asarray(
        [bool(int(row["same_direction_when_nonzero"])) for row in output]
    )
    correlation = spearmanr(x, y)
    summary: dict[str, object] = {
        "shared_edges": len(output),
        "spearman_rho": float(correlation.statistic),
        "spearman_p": float(correlation.pvalue),
        "both_nonzero_edges": int(np.sum(informative)),
        "same_direction_edges": int(np.sum(same)),
        "same_direction_fraction_among_both_nonzero": (
            float(np.mean(same[informative])) if np.any(informative) else math.nan
        ),
        "robust_bh_same_direction": sum(
            int(row["robust_bh_same_direction"]) for row in output
        ),
        "robust_maxT_same_direction": sum(
            int(row["robust_maxT_same_direction"]) for row in output
        ),
        "robust_both_adjustments": sum(
            int(row["robust_both_adjustments"]) for row in output
        ),
    }
    return output, summary


def candidate_modality_sensitivity(
    data: PreparedData,
    robust_rows: Sequence[dict[str, object]],
    permutation_count: int,
    seed: int,
) -> list[dict[str, object]]:
    """Protein/RNA checks for already selected cross-topology candidates.

    These p values are diagnostic and do not redo discovery-family control.
    """
    candidate_ids = [
        str(row["edge_id"])
        for row in robust_rows
        if int(row["robust_both_adjustments"])
    ]
    output: list[dict[str, object]] = []
    for topology in (data.full, data.supported):
        edge_position = {edge.edge_id: index for index, edge in enumerate(topology.edges)}
        available = [edge_id for edge_id in candidate_ids if edge_id in edge_position]
        positions = [edge_position[edge_id] for edge_id in available]
        for modality in ("integrated", "protein", "rna"):
            normal = np.empty((len(data.pairs), len(positions)), dtype=float)
            tumor = np.empty_like(normal)
            for patient_index, pair in enumerate(data.pairs):
                for destination, metadata_position in (
                    (normal, pair.normal_position),
                    (tumor, pair.tumor_position),
                ):
                    weights = topology_weights(
                        data, topology, metadata_position, modality
                    )
                    for column, edge_index in enumerate(positions):
                        problem = topology.problems[edge_index]
                        supply = normalized(weights[problem.source_support])
                        demand = normalized(weights[problem.target_support])
                        destination[patient_index, column] = 1.0 - transport_cost(
                            problem, supply, demand
                        )
            delta = tumor - normal
            _, p_values, max_values = sign_flip_test(
                delta, permutation_count, seed + 100 + len(output)
            )
            q_values = benjamini_hochberg(p_values)
            for column, edge_id in enumerate(available):
                edge = topology.edges[edge_position[edge_id]]
                mean = float(np.mean(delta[:, column]))
                se = float(np.std(delta[:, column], ddof=1) / math.sqrt(len(data.pairs)))
                critical = float(student_t.ppf(0.975, len(data.pairs) - 1))
                output.append(
                    {
                        "topology": topology.name,
                        "modality": modality,
                        "edge_id": edge.edge_id,
                        "source": edge.source,
                        "target": edge.target,
                        "sign": edge.sign,
                        "mean_delta": mean,
                        "ci_low": mean - critical * se,
                        "ci_high": mean + critical * se,
                        "diagnostic_p_signflip": float(p_values[column]),
                        "diagnostic_q_within_5": float(q_values[column]),
                        "diagnostic_maxT_within_5": float(max_values[column]),
                    }
                )
    return output


def write_stability_svg(
    path: Path,
    rows: Sequence[dict[str, object]],
    stability: dict[str, object],
) -> None:
    width, height = 820, 760
    plot_left, plot_top, plot_size = 100, 100, 570
    x_values = np.asarray([float(row["full_mean_delta"]) for row in rows])
    y_values = np.asarray([float(row["supported_mean_delta"]) for row in rows])
    limit = max(float(np.max(np.abs(x_values))), float(np.max(np.abs(y_values))), 1e-8)
    scale = plot_size / (2.0 * limit)
    center = plot_left + plot_size / 2.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,"Microsoft YaHei",sans-serif}.title{font-size:22px;font-weight:bold}.label{font-size:14px}.note{font-size:13px}</style>',
        '<text x="410" y="35" text-anchor="middle" class="title">Full vs context-supported topology sensitivity</text>',
        f'<rect x="{plot_left}" y="{plot_top}" width="{plot_size}" height="{plot_size}" fill="#fafafa" stroke="#555"/>',
        f'<line x1="{plot_left}" y1="{plot_top + plot_size}" x2="{plot_left + plot_size}" y2="{plot_top}" stroke="#aaa" stroke-dasharray="5 5"/>',
        f'<line x1="{center}" y1="{plot_top}" x2="{center}" y2="{plot_top + plot_size}" stroke="#bbb"/>',
        f'<line x1="{plot_left}" y1="{center}" x2="{plot_left + plot_size}" y2="{center}" stroke="#bbb"/>',
    ]
    robust_rows: list[dict[str, object]] = []
    for row in rows:
        x = center + float(row["full_mean_delta"]) * scale
        y = center - float(row["supported_mean_delta"]) * scale
        robust = bool(int(row["robust_both_adjustments"]))
        color = "#d73027" if robust else "#4575b4"
        radius = 5 if robust else 2.2
        opacity = 0.95 if robust else 0.35
        parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" opacity="{opacity}"/>'
        )
        if robust:
            robust_rows.append(row)
    for index, row in enumerate(
        sorted(
            robust_rows,
            key=lambda item: min(
                abs(float(item["full_mean_delta"])),
                abs(float(item["supported_mean_delta"])),
            ),
            reverse=True,
        )
    ):
        x = center + float(row["full_mean_delta"]) * scale
        y = center - float(row["supported_mean_delta"]) * scale
        label = xml_escape(f"{row['source']}→{row['target']}")
        offset_y = -10 if index % 2 == 0 else 16
        parts.append(f'<text x="{x+7:.2f}" y="{y+offset_y:.2f}" class="note" fill="#9b1c1c">{label}</text>')
    parts.extend(
        [
            f'<text x="{plot_left + plot_size/2}" y="705" text-anchor="middle" class="label">full 图平均 Δκ</text>',
            f'<text x="30" y="{plot_top + plot_size/2}" text-anchor="middle" class="label" transform="rotate(-90 30 {plot_top + plot_size/2})">supported 图平均 Δκ</text>',
            f'<text x="410" y="733" text-anchor="middle" class="note">Spearman ρ={float(stability["spearman_rho"]):.3f}; 红点=方向一致且 BH、maxT 均在两图通过</text>',
            '</svg>',
        ]
    )
    path.write_text("\n".join(parts), encoding="utf-8")


def xml_escape(value: object) -> str:
    return html.escape(str(value))


def write_overview_svg(
    path: Path,
    data: PreparedData,
    full_delta: np.ndarray,
    full_rows: Sequence[dict[str, object]],
) -> None:
    subject_values = np.mean(full_delta, axis=1)
    order = np.argsort(subject_values)
    top = sorted(full_rows, key=lambda row: abs(float(row["mean_delta"])), reverse=True)[:12]
    width, height = 1200, 760
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,"Microsoft YaHei",sans-serif}.title{font-size:24px;font-weight:bold}.head{font-size:18px;font-weight:bold}.small{font-size:12px}.axis{stroke:#555;stroke-width:1}.zero{stroke:#999;stroke-dasharray:4 4}</style>',
        '<text x="600" y="34" text-anchor="middle" class="title">Patient-level OmniPath directed curvature overview</text>',
        '<text x="300" y="75" text-anchor="middle" class="head">每位患者：全网平均 Δκ = T − N</text>',
        '<text x="900" y="75" text-anchor="middle" class="head">|平均 Δκ| 最大的 12 条边</text>',
    ]
    max_subject = max(float(np.max(np.abs(subject_values))), 1e-12)
    center_x = 300
    parts.append(f'<line x1="{center_x}" y1="95" x2="{center_x}" y2="690" class="zero"/>')
    for rank, index in enumerate(order):
        y = 105 + rank * (570 / max(len(order) - 1, 1))
        value = float(subject_values[index])
        x2 = center_x + 235 * value / max_subject
        color = "#d73027" if data.pairs[index].mmr == "dMMR" else "#4575b4"
        parts.append(f'<line x1="{center_x:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<circle cx="{x2:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
    parts.extend([
        '<rect x="80" y="710" width="12" height="12" fill="#d73027"/><text x="98" y="721" class="small">dMMR</text>',
        '<rect x="155" y="710" width="12" height="12" fill="#4575b4"/><text x="173" y="721" class="small">pMMR</text>',
        f'<text x="300" y="742" text-anchor="middle" class="small">横轴范围 ±{max_subject:.4g}</text>',
    ])
    max_edge = max(abs(float(row["mean_delta"])) for row in top) if top else 1.0
    center = 900
    parts.append(f'<line x1="{center}" y1="98" x2="{center}" y2="690" class="zero"/>')
    for rank, row in enumerate(reversed(top)):
        y = 125 + rank * 45
        value = float(row["mean_delta"])
        x2 = center + 245 * value / max_edge
        left = min(center, x2)
        bar_width = abs(x2 - center)
        color = "#d95f02" if int(row["sign"]) < 0 else "#1b9e77"
        label = xml_escape(f"{row['source']}→{row['target']}")
        parts.append(f'<rect x="{left:.1f}" y="{y-10:.1f}" width="{bar_width:.1f}" height="18" fill="{color}" opacity="0.8"/>')
        anchor = "end" if value >= 0 else "start"
        label_x = 895 if value >= 0 else 905
        parts.append(f'<text x="{label_x}" y="{y+3}" text-anchor="{anchor}" class="small">{label}</text>')
    parts.extend([
        '<rect x="720" y="710" width="12" height="12" fill="#1b9e77"/><text x="738" y="721" class="small">activation prior</text>',
        '<rect x="850" y="710" width="12" height="12" fill="#d95f02"/><text x="868" y="721" class="small">inhibition prior</text>',
        '<text x="900" y="742" text-anchor="middle" class="small">边级显著性须查看置换 p、BH q 与 maxT；条形仅为效应量排序</text>',
        '</svg>',
    ])
    path.write_text("\n".join(parts), encoding="utf-8")


def make_summary(
    data: PreparedData,
    output: Path,
    results: Sequence[tuple[DirectedTopology, np.ndarray, np.ndarray, list[dict[str, object]]]],
    globals_by_topology: dict[str, dict[str, float]],
    stability_rows: Sequence[dict[str, object]],
    stability: dict[str, object],
    modality_rows: Sequence[dict[str, object]],
    permutation_count: int,
) -> None:
    full_topology, full_normal, full_tumor, full_rows = results[0]
    full_delta = full_tumor - full_normal
    paired_q = np.asarray([float(row["paired_q"]) for row in full_rows])
    paired_max = np.asarray([float(row["paired_maxT"]) for row in full_rows])
    mmr_q = np.asarray([float(row["mmr_q"]) for row in full_rows])
    onset_q = np.asarray([float(row["onset_q"]) for row in full_rows])
    supported_q = np.asarray(
        [float(row["paired_q"]) for row in results[1][3]]
    )
    supported_max = np.asarray(
        [float(row["paired_maxT"]) for row in results[1][3]]
    )
    top = sorted(full_rows, key=lambda row: abs(float(row["mean_delta"])), reverse=True)[:15]
    supported_lookup = {
        row["edge_id"]: row for row in results[1][3]
    }
    overlap = [row for row in top if row["edge_id"] in supported_lookup]
    robust = sorted(
        [row for row in stability_rows if int(row["robust_both_adjustments"])],
        key=lambda row: min(
            abs(float(row["full_mean_delta"])),
            abs(float(row["supported_mean_delta"])),
        ),
        reverse=True,
    )
    full_variable = int(np.sum(np.max(np.abs(full_delta), axis=0) > 1e-12))
    supported_delta = results[1][2] - results[1][1]
    supported_variable = int(
        np.sum(np.max(np.abs(supported_delta), axis=0) > 1e-12)
    )
    lines = [
        "# 患者级 OmniPath 有向曲率结果",
        "",
        "**证据等级：`experimental / single-centre / topology-sensitive`。**",
        "",
        "## 一句话结论",
        "",
        (
            f"在 {len(data.pairs)} 对患者匹配的癌旁(N)/肿瘤(T)样本上，固定的可测 OmniPath "
            f"主图含 {len(full_topology.nodes):,} 个实际入图基因和 {len(full_topology.edges):,} 条有向边。"
            f"每位患者的全网平均曲率变化为 {globals_by_topology['full']['mean']:+.6g} "
            f"(95% CI {globals_by_topology['full']['ci_low']:+.6g} 到 "
            f"{globals_by_topology['full']['ci_high']:+.6g}; 配对符号翻转 "
            f"p={globals_by_topology['full']['p_signflip']:.4g})。边级 BH-FDR<0.05 有 "
            f"{int(np.sum(paired_q < 0.05))} 条，maxT<0.05 有 {int(np.sum(paired_max < 0.05))} 条。"
        ),
        "",
        "这回答的是“肿瘤相对同一患者癌旁组织，局部上游输入到下游输出的有向运输几何是否重排”，不是普通差异表达，也不能单独证明因果机制。",
        "",
        (
            f"**决定性敏感性结果：** supported 图的全网平均 Δκ 为 "
            f"{globals_by_topology['supported']['mean']:+.6g} "
            f"(p={globals_by_topology['supported']['p_signflip']:.4g})，与 full 图方向相反。"
            f"同一批 {int(stability['shared_edges'])} 条中心边在两种邻域拓扑中重算后的 "
            f"Spearman ρ={float(stability['spearman_rho']):.4f}；只有 "
            f"{int(stability['both_nonzero_edges'])} 条在两图中都产生非零平均变化，其中 "
            f"{int(stability['same_direction_edges'])} 条方向一致。"
        ),
        "",
        "## 精确定义",
        "",
        "对固定图中的边 `u→v`，样本 s 的正节点权为",
        "",
        "`w_s(g)=exp(clip((z_protein,s(g)+z_RNA,s(g))/2, -3, 3))`。",
        "",
        "若 u 有入邻居，起始概率在入邻居上按其节点权归一化；否则为 δ_u。若 v 有出邻居，目标概率在出邻居上按其节点权归一化；否则为 δ_v。费用是固定有向图最短路，中心路径 `a→u→v→b` 保证费用属于 0、1、2、3。",
        "",
        "`κ_s(u→v)=1-W1(μ_in,s,u, ν_out,s,v)`，且 `Δκ=κ_T−κ_N`。",
        "",
        "本分析沿用 Eidi–Jost 的 in-to-out 有向支持约定，并明确加入项目自定义的表达节点权测度；这不是把文献中的其他加权版本原样照搬。定义没有惰性参数 α。激活/抑制 sign 只分层解释，不进入概率质量。固定拓扑上的无权 directed Forman 值也输出，但它在 N/T 间恒定，不能承担患者级主检验。",
        "",
        "## 图如何冻结",
        "",
        f"- OmniPath 冻结输入：{data.pkn_input_nodes:,} 节点、{data.pkn_input_edges:,} 边。",
        f"- 蛋白检出率至少 50%、且 RNA 能唯一映射的候选：{data.selected_gene_count:,} 基因。",
        f"- 去掉没有任何保留边的孤立点后，full 图：{len(data.full.nodes):,} 节点、{len(data.full.edges):,} 边、{len(data.full.component_sizes)} 个弱连通分量。",
        f"- `context_status=supported` 敏感性图：{len(data.supported.nodes):,} 节点、{len(data.supported.edges):,} 边、{len(data.supported.component_sizes)} 个弱连通分量。",
        f"- 实际随患者/组织权重改变的边：full 为 {full_variable:,}/{len(data.full.edges):,}，supported 仅 {supported_variable}/{len(data.supported.edges)}；后者的稀疏入/出邻域使多数边曲率退化为常数。",
        "- 节点和边筛选不使用 N/T、MMR 或 EO/LO 标签；所有患者共享同一拓扑。",
        "",
        "## 患者与统计模型",
        "",
        f"- 64 对完整 N/T 中，RNA 同时可用者 {len(data.pairs)} 对；dMMR={sum(p.mmr == 'dMMR' for p in data.pairs)}，pMMR={sum(p.mmr == 'pMMR' for p in data.pairs)}。",
        f"- 主检验：每条边对 {len(data.pairs)} 个 `Δκ` 做双侧配对符号翻转，共 {permutation_count:,} 次；同时给 BH-FDR 与全边 maxT。",
        "- 次要检验：`Δκ ~ dMMR + EO + Tstage`，分别检验 dMMR 与 EO 系数；效应区间用 HC3，p 值用 Freedman–Lane 置换。",
        f"- dMMR 交互 BH-FDR<0.05：{int(np.sum(mmr_q < 0.05))} 条；EO/LO 交互 BH-FDR<0.05：{int(np.sum(onset_q < 0.05))} 条。",
        f"- supported 图主效应：BH-FDR<0.05 有 {int(np.sum(supported_q < 0.05))} 条，maxT<0.05 有 {int(np.sum(supported_max < 0.05))} 条。",
        "",
        "## full 图按 |平均 Δκ| 的探索性前 15",
        "",
        "|排名|有向边|sign|平均 Δκ|配对 p|BH q|maxT p|supported 中也存在|",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(top, 1):
        lines.append(
            f"|{rank}|{row['source']}→{row['target']}|{row['sign']}|"
            f"{float(row['mean_delta']):+.6f}|{float(row['paired_p']):.4g}|"
            f"{float(row['paired_q']):.4g}|{float(row['paired_maxT']):.4g}|"
            f"{'是' if row['edge_id'] in supported_lookup else '否'}|"
        )
    lines.extend(
        [
            "",
            f"前 15 中只有 {len(overlap)} 条属于 supported 子图；即使中心边相同，删去 prior-only 邻接边也会改变运输支持与曲率，因此必须以 supported 重算结果核对，而不能只看字段标签。",
            "",
            "## 跨拓扑稳健候选",
            "",
            (
                f"以下 {len(robust)} 条边在 full 与 supported 中平均 Δκ 方向一致，且两种图下均同时通过 "
                "BH-FDR<0.05 和 maxT<0.05。它们是统计与拓扑双重筛选后的候选，但仍不是因果机制。"
            ),
            "",
            "|有向边|sign|full 平均 Δκ|supported 平均 Δκ|full q|supported q|",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in robust:
        lines.append(
            f"|{row['source']}→{row['target']}|{row['sign']}|"
            f"{float(row['full_mean_delta']):+.6f}|"
            f"{float(row['supported_mean_delta']):+.6f}|"
            f"{float(row['full_paired_q']):.4g}|"
            f"{float(row['supported_paired_q']):.4g}|"
        )
    lines.extend(
        [
            "",
            "这五条边分别落在干扰素 STAT1/STAT2、EZH2–E-cadherin 表观遗传/黏附、HER2/HER3 受体、CHEK2–AURKB DNA 损伤/有丝分裂、GSK3B–BCL2 生存/凋亡模块。已有 CRC 文献只能说明这些模块值得检查，不能验证本队列的曲率结果。特别地，Δκ>0 表示最优运输距离下降，Δκ<0 表示上游—下游支持更分离；它们都不等于中心边激活增强或减弱。",
        ]
    )
    modality_lookup = {
        (str(row["edge_id"]), str(row["topology"]), str(row["modality"])): row
        for row in modality_rows
    }
    lines.extend(
        [
            "",
            "## 五条稳健候选的单组学方向检查",
            "",
            "下表只用于判断整合效应由蛋白、RNA 还是二者共同驱动；候选已经由整合分析选出，因此这里的 p/q 是选择后的诊断值，不能当作新的独立发现检验。",
            "",
            "|有向边|full 蛋白 Δκ|full RNA Δκ|supported 蛋白 Δκ|supported RNA Δκ|四项是否与整合方向一致|",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in robust:
        edge_id = str(row["edge_id"])
        entries = [
            modality_lookup[(edge_id, topology, modality)]
            for topology, modality in (
                ("full", "protein"),
                ("full", "rna"),
                ("supported", "protein"),
                ("supported", "rna"),
            )
        ]
        integrated_sign = np.sign(float(row["full_mean_delta"]))
        concordant = all(
            np.sign(float(item["mean_delta"])) == integrated_sign for item in entries
        )
        lines.append(
            f"|{row['source']}→{row['target']}|"
            + "|".join(f"{float(item['mean_delta']):+.6f}" for item in entries)
            + f"|{'是' if concordant else '否'}|"
        )
    lines.extend(
        [
            "",
            "## 主要障碍",
            "",
            "1. 单中心、样本量有限；dMMR 尤其只有 13 对，次要分层检验功效低。",
            "2. OmniPath 是跨细胞/组织汇总的先验，不是结直肠癌患者专属因果图；表达加权只能做上下文化，不能确认边在该患者中真实活跃。",
            "3. bulk RNA/蛋白混合了肿瘤细胞、免疫细胞和基质，曲率变化可能来自细胞组成。",
            "4. 方向和 sign 来自知识库；sign 不是负质量，当前曲率只量化运输几何，不量化逻辑激活/抑制传播。",
            "5. 大量边共享邻域，边检验不独立；BH 与 maxT 已控制筛选风险，但外部队列和功能实验仍不可替代。",
            "",
            "## 产物",
            "",
            "- `edge_statistics.csv`：full 与 supported 的边级效应、置换 p、BH q、maxT、MMR/EO 次要模型。",
            "- `patient_edge_curvature.csv.gz`：逐患者、逐组织、逐边曲率与 Δκ。",
            "- `subject_global_summary.csv`：每位患者的全网汇总。",
            "- `frozen_graph_nodes.csv` / `frozen_graph_edges.csv.gz`：冻结图与 ID 映射。",
            "- `cross_topology_stability.csv` / `topology_stability.svg`：同一边在 full/supported 邻域中重算后的稳定性。",
            "- `candidate_modality_sensitivity.csv`：五条跨拓扑候选的蛋白/RNA 单组学方向诊断。",
            "- `curvature_arrays.npz`：数值数组缓存；`run_manifest.json`：哈希、参数和 QC。",
            "- `overview.svg`：患者全局变化与边效应量概览。",
            "",
            "## 复现",
            "",
            "```powershell",
            "python code\\patient_omnipath_directed_curvature.py --test-only",
            f"python code\\patient_omnipath_directed_curvature.py --permutations {permutation_count}",
            "```",
        ]
    )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def self_test() -> None:
    # Source->sink central edge: delta_u to delta_v costs one, curvature zero.
    cost = np.asarray([[1.0]])
    problem = TransportProblem(np.asarray([0]), np.asarray([1]), cost, None)
    assert abs(1.0 - transport_cost(problem, np.asarray([1.0]), np.asarray([1.0]))) < 1e-12

    # A pure four-node directed chain transports distance three, curvature -2.
    chain_cost = np.asarray([[3.0]])
    chain = TransportProblem(np.asarray([0]), np.asarray([3]), chain_cost, None)
    assert abs((1.0 - transport_cost(chain, np.asarray([1.0]), np.asarray([1.0]))) + 2.0) < 1e-12

    # Shared predecessor/successor mass can move at distance zero, curvature one.
    shared_cost = np.asarray([[0.0]])
    shared = TransportProblem(np.asarray([0]), np.asarray([0]), shared_cost, None)
    assert abs(1.0 - transport_cost(shared, np.asarray([1.0]), np.asarray([1.0])) - 1.0) < 1e-12

    # Fast 2-by-n solver agrees with a generic LP over randomized marginals/costs.
    rng = np.random.default_rng(20260825)
    for rows, columns in [(2, 2), (2, 5), (5, 2)]:
        for _ in range(30):
            random_cost = rng.integers(0, 4, size=(rows, columns)).astype(float)
            supply = rng.dirichlet(np.ones(rows))
            demand = rng.dirichlet(np.ones(columns))
            candidate = TransportProblem(
                np.arange(rows), np.arange(columns), random_cost, transport_equality(rows, columns)
            )
            fast = transport_cost(candidate, supply, demand)
            reference = transport_cost(candidate, supply, demand, force_lp=True)
            if abs(fast - reference) > 2e-9:
                raise AssertionError(f"Fast transport mismatch: {fast} != {reference}")

    # Paired sign flip is deterministic for a fixed seed and bounded.
    delta = rng.normal(size=(12, 8))
    first = sign_flip_test(delta, 99, 7)
    second = sign_flip_test(delta, 99, 7)
    for left, right in zip(first, second, strict=True):
        assert np.array_equal(left, right)
    assert np.all((first[1] > 0) & (first[1] <= 1))
    print("All directed ORC, transport and permutation self-tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", type=Path, default=XLSX_PATH)
    parser.add_argument("--pkn", type=Path, default=PKN_PATH)
    parser.add_argument("--ensembl-map", type=Path, default=ENSEMBL_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--protein-prevalence", type=float, default=0.50)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.test_only:
        return
    if not 0 < args.protein_prevalence <= 1:
        raise ValueError("Protein prevalence must lie in (0,1]")
    if args.permutations < 99:
        raise ValueError("At least 99 permutations are required")

    hashes = {
        "xlsx": check_hash(args.xlsx, "xlsx", args.skip_hash_check),
        "pkn": check_hash(args.pkn, "pkn", args.skip_hash_check),
        "ensembl": check_hash(args.ensembl_map, "ensembl", args.skip_hash_check),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    data = prepare_data(
        args.xlsx, args.pkn, args.ensembl_map, args.protein_prevalence
    )
    write_graph_tables(data, args.output)

    computed: list[tuple[DirectedTopology, np.ndarray, np.ndarray]] = []
    for topology in (data.full, data.supported):
        print(f"Computing patient curves on {topology.name} topology", flush=True)
        normal, tumor = compute_all(data, topology)
        computed.append((topology, normal, tumor))
    np.savez_compressed(
        args.output / "curvature_arrays.npz",
        patient_ids=np.asarray([pair.patient_id for pair in data.pairs]),
        full_edge_ids=np.asarray([edge.edge_id for edge in data.full.edges]),
        full_normal=computed[0][1],
        full_tumor=computed[0][2],
        supported_edge_ids=np.asarray([edge.edge_id for edge in data.supported.edges]),
        supported_normal=computed[1][1],
        supported_tumor=computed[1][2],
    )

    analyzed: list[tuple[DirectedTopology, np.ndarray, np.ndarray, list[dict[str, object]]]] = []
    global_results: dict[str, dict[str, float]] = {}
    for topology, normal, tumor in computed:
        delta = tumor - normal
        print(f"Permutation inference on {topology.name}", flush=True)
        statistics = analyze_statistics(delta, data.pairs, args.permutations, args.seed)
        rows = edge_stat_rows(topology, normal, tumor, statistics)
        analyzed.append((topology, normal, tumor, rows))
        global_results[topology.name] = global_test(delta, args.permutations, args.seed + 10)

    stability_rows, stability = cross_topology_stability(
        analyzed[0][3], analyzed[1][3]
    )
    modality_rows = candidate_modality_sensitivity(
        data, stability_rows, args.permutations, args.seed
    )

    edge_fields = list(analyzed[0][3][0])
    write_csv(
        args.output / "edge_statistics.csv",
        [row for _, _, _, rows in analyzed for row in rows],
        edge_fields,
    )
    write_patient_edges(args.output / "patient_edge_curvature.csv.gz", data, computed)
    write_subject_summary(args.output / "subject_global_summary.csv", data, computed)
    write_csv(
        args.output / "cross_topology_stability.csv",
        stability_rows,
        list(stability_rows[0]),
    )
    write_csv(
        args.output / "candidate_modality_sensitivity.csv",
        modality_rows,
        list(modality_rows[0]),
    )
    write_overview_svg(
        args.output / "overview.svg",
        data,
        computed[0][2] - computed[0][1],
        analyzed[0][3],
    )
    write_stability_svg(
        args.output / "topology_stability.svg", stability_rows, stability
    )
    make_summary(
        data,
        args.output,
        analyzed,
        global_results,
        stability_rows,
        stability,
        modality_rows,
        args.permutations,
    )

    runtime = time.perf_counter() - start
    manifest = {
        "status": "experimental",
        "definition": "Eidi-Jost-style in-to-out support with project-specific expression-weighted measures; kappa=1-W1; fixed directed hop metric; no alpha",
        "node_weight": "exp(clip((robust_z_protein + robust_z_log2_CPM_RNA)/2,-3,3))",
        "protein_prevalence_threshold": args.protein_prevalence,
        "permutations": args.permutations,
        "seed": args.seed,
        "hashes_sha256": hashes,
        "samples": len(data.metadata),
        "usable_pairs": len(data.pairs),
        "pair_counts": dict(Counter(pair.mmr for pair in data.pairs)),
        "selected_multimodal_genes": data.selected_gene_count,
        "full": {
            "nodes": len(data.full.nodes),
            "edges": len(data.full.edges),
            "weak_components": len(data.full.component_sizes),
            "largest_weak_component": max(data.full.component_sizes),
            "global_test": global_results["full"],
        },
        "supported": {
            "nodes": len(data.supported.nodes),
            "edges": len(data.supported.edges),
            "weak_components": len(data.supported.component_sizes),
            "largest_weak_component": max(data.supported.component_sizes),
            "global_test": global_results["supported"],
        },
        "cross_topology_stability": stability,
        "variable_curvature_edges": {
            "full": int(
                np.sum(np.max(np.abs(computed[0][2] - computed[0][1]), axis=0) > 1e-12)
            ),
            "supported": int(
                np.sum(np.max(np.abs(computed[1][2] - computed[1][1]), axis=0) > 1e-12)
            ),
        },
        "runtime_seconds": runtime,
        "python": sys.version,
        "numpy": np.__version__,
    }
    (args.output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Completed in {runtime:.1f}s; outputs: {args.output}", flush=True)


if __name__ == "__main__":
    main()
