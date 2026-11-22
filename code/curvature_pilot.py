#!/usr/bin/env python
"""Pilot graph-curvature analysis for SampleID_Group.xlsx.

The implementation deliberately uses only the Python standard library, NumPy,
and SciPy because openpyxl/pandas/networkx are not installed in this workspace.

Evidence level: experimental.  Labels are never used to construct the graphs.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator, Sequence
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr


XML_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
XML_OFFICE_REL = (
    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
)
XML_PACKAGE_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def column_index(cell_reference: str) -> int:
    letters = "".join(ch for ch in cell_reference if ch.isalpha()).upper()
    value = 0
    for letter in letters:
        value = value * 26 + ord(letter) - 64
    return value - 1


class MinimalXlsxReader:
    """Streaming reader for the simple cell types used by this workbook."""

    def __init__(self, path: Path):
        self.path = path
        self.archive = ZipFile(path)
        self.shared_strings = self._read_shared_strings()
        self.sheets = self._read_sheet_paths()

    def close(self) -> None:
        self.archive.close()

    def __enter__(self) -> "MinimalXlsxReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _read_shared_strings(self) -> list[str]:
        if "xl/sharedStrings.xml" not in self.archive.namelist():
            return []
        root = ET.fromstring(self.archive.read("xl/sharedStrings.xml"))
        return [
            "".join(text.text or "" for text in item.iter(XML_MAIN + "t"))
            for item in root.findall(XML_MAIN + "si")
        ]

    def _read_sheet_paths(self) -> dict[str, str]:
        workbook = ET.fromstring(self.archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(
            self.archive.read("xl/_rels/workbook.xml.rels")
        )
        targets = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in relationships.findall(XML_PACKAGE_REL + "Relationship")
        }
        result: dict[str, str] = {}
        sheet_elements = workbook.find(XML_MAIN + "sheets")
        if sheet_elements is None:
            raise ValueError("Workbook has no sheets collection")
        for sheet in sheet_elements:
            target = targets[sheet.attrib[XML_OFFICE_REL + "id"]]
            normalized = str(PurePosixPath("xl") / target.lstrip("/"))
            if target.startswith("xl/"):
                normalized = target
            result[sheet.attrib["name"]] = normalized
        return result

    def iter_rows(self, sheet_name: str) -> Iterator[list[str]]:
        if sheet_name not in self.sheets:
            raise KeyError(f"Missing worksheet: {sheet_name}")
        width: int | None = None
        with self.archive.open(self.sheets[sheet_name]) as stream:
            for _, element in ET.iterparse(stream, events=("end",)):
                if element.tag != XML_MAIN + "row":
                    continue
                values: dict[int, str] = {}
                for cell in element.findall(XML_MAIN + "c"):
                    index = column_index(cell.attrib.get("r", "A1"))
                    cell_type = cell.attrib.get("t")
                    value_node = cell.find(XML_MAIN + "v")
                    if cell_type == "inlineStr":
                        value = "".join(
                            text.text or "" for text in cell.iter(XML_MAIN + "t")
                        )
                    elif value_node is None:
                        value = ""
                    elif cell_type == "s":
                        value = self.shared_strings[int(value_node.text or "0")]
                    else:
                        value = value_node.text or ""
                    values[index] = value
                if width is None:
                    width = max(values, default=-1) + 1
                yield [values.get(index, "") for index in range(width)]
                element.clear()

    def read_metadata(self) -> list[dict[str, str]]:
        rows = self.iter_rows("sampleid_group")
        header = next(rows)
        return [dict(zip(header, row)) for row in rows]

    def read_numeric_matrix(
        self, sheet_name: str, feature_columns: int
    ) -> tuple[list[str], list[tuple[str, ...]], np.ndarray]:
        rows = self.iter_rows(sheet_name)
        header = next(rows)
        sample_ids = header[feature_columns:]
        labels: list[tuple[str, ...]] = []
        vectors: list[np.ndarray] = []
        for row in rows:
            labels.append(tuple(row[:feature_columns]))
            numeric = np.empty(len(sample_ids), dtype=np.float32)
            for index, value in enumerate(row[feature_columns:]):
                try:
                    numeric[index] = float(value) if value != "" else np.nan
                except ValueError:
                    numeric[index] = np.nan
            vectors.append(numeric)
        if not vectors:
            matrix = np.empty((0, len(sample_ids)), dtype=np.float32)
        else:
            matrix = np.vstack(vectors)
        return sample_ids, labels, matrix


def infer_patient_id(sample_id: str) -> str:
    """Return a compact EO/LO patient key (E### or L###).

    EO denotes early-onset and LO late-onset colorectal cancer; N/T is the
    tissue role and must not be part of the patient key.
    """
    match = re.fullmatch(r"([EL])O[NT](\d+)", sample_id)
    if not match:
        return sample_id
    return match.group(1) + match.group(2)


def augment_metadata(records: list[dict[str, str]]) -> None:
    by_patient: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        record["PatientID_inferred"] = infer_patient_id(record["Sample"])
        record["CohortPrefix"] = record["PatientID_inferred"][:1]
        by_patient[record["PatientID_inferred"]].append(record)
    for patient_records in by_patient.values():
        complete = (
            len(patient_records) == 2
            and {record["SampleType"] for record in patient_records} == {"T", "N"}
            and len({record["MMR"] for record in patient_records}) == 1
        )
        status = "complete-concordant" if complete else "incomplete-or-discordant"
        for record in patient_records:
            record["PairStatus"] = status


def safe_feature_zscore(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = np.mean(matrix, axis=1, keepdims=True)
    standard_deviations = np.std(matrix, axis=1, ddof=1, keepdims=True)
    valid = np.isfinite(standard_deviations[:, 0]) & (
        standard_deviations[:, 0] > 1e-10
    )
    z_scores = (matrix[valid] - means[valid]) / standard_deviations[valid]
    return z_scores.astype(np.float64, copy=False), valid


def feature_matrix_distance(z_scores: np.ndarray) -> np.ndarray:
    if z_scores.shape[0] == 0:
        raise ValueError("No features remain after preprocessing")
    gram = z_scores.T @ z_scores / z_scores.shape[0]
    squared_norms = np.diag(gram)
    squared_distances = (
        squared_norms[:, None] + squared_norms[None, :] - 2.0 * gram
    )
    np.maximum(squared_distances, 0.0, out=squared_distances)
    distances = np.sqrt(squared_distances)
    np.fill_diagonal(distances, 0.0)
    return distances


@dataclass
class PreprocessResult:
    distance: np.ndarray
    qc: dict[str, object]


def preprocess_rna_count(matrix: np.ndarray) -> PreprocessResult:
    values = np.nan_to_num(matrix.astype(np.float64), nan=0.0)
    library_sizes = np.sum(values, axis=0)
    if np.any(library_sizes <= 0):
        raise ValueError("RNA count matrix contains an empty sample library")
    values *= 1_000_000.0 / library_sizes[None, :]
    prevalence = np.sum(values >= 1.0, axis=1)
    retained = prevalence >= 10
    transformed = np.log2(values[retained] + 1.0)
    variances = np.var(transformed, axis=1, ddof=1)
    selected_count = min(5000, transformed.shape[0])
    selection = np.argsort(variances)[-selected_count:]
    selected = transformed[selection]
    z_scores, nonconstant = safe_feature_zscore(selected)
    qc = {
        "modality": "RNA_count",
        "features_input": matrix.shape[0],
        "features_prevalence_filter": int(np.sum(retained)),
        "features_selected": int(np.sum(nonconstant)),
        "samples": matrix.shape[1],
        "transform": "log2(CPM+1); CPM>=1 in >=10 samples; top 5000 variable; feature z-score",
    }
    return PreprocessResult(feature_matrix_distance(z_scores), qc)


def preprocess_intensity(
    matrix: np.ndarray, modality: str, maximum_features: int, minimum_fraction: float
) -> PreprocessResult:
    values = matrix.astype(np.float64)
    observed = np.isfinite(values) & (values > 0)
    retained = np.sum(observed, axis=1) >= math.ceil(minimum_fraction * values.shape[1])
    filtered = values[retained]
    observed_filtered = observed[retained]
    transformed = np.full_like(filtered, np.nan, dtype=np.float64)
    transformed[observed_filtered] = np.log2(filtered[observed_filtered])
    row_medians = np.nanmedian(transformed, axis=1)
    missing_rows, missing_columns = np.where(~np.isfinite(transformed))
    transformed[missing_rows, missing_columns] = row_medians[missing_rows]
    variances = np.var(transformed, axis=1, ddof=1)
    finite_variance = np.isfinite(variances) & (variances > 1e-10)
    transformed = transformed[finite_variance]
    variances = variances[finite_variance]
    selected_count = min(maximum_features, transformed.shape[0])
    selection = np.argsort(variances)[-selected_count:]
    selected = transformed[selection]
    z_scores, nonconstant = safe_feature_zscore(selected)
    qc = {
        "modality": modality,
        "features_input": matrix.shape[0],
        "features_prevalence_filter": int(np.sum(retained)),
        "features_selected": int(np.sum(nonconstant)),
        "samples": matrix.shape[1],
        "transform": (
            f"positive in >={minimum_fraction:.0%} samples; log2; row-median imputation; "
            f"top {maximum_features} variable; feature z-score"
        ),
    }
    return PreprocessResult(feature_matrix_distance(z_scores), qc)


def preprocess_16s(
    taxonomy: Sequence[tuple[str, ...]], matrix: np.ndarray
) -> PreprocessResult:
    aggregated: dict[str, np.ndarray] = {}
    for taxon, counts in zip(taxonomy, matrix, strict=True):
        genus = taxon[5].strip() if len(taxon) > 5 else ""
        family = taxon[4].strip() if len(taxon) > 4 else ""
        if not genus or genus.lower().startswith("unknown"):
            key = f"{family}|{genus or 'Unknown genus'}"
        else:
            key = genus
        numeric = np.nan_to_num(counts.astype(np.float64), nan=0.0)
        if key in aggregated:
            aggregated[key] += numeric
        else:
            aggregated[key] = numeric.copy()
    genus_matrix = np.vstack(list(aggregated.values()))
    prevalence = np.sum(genus_matrix > 0, axis=1)
    retained = prevalence >= math.ceil(0.10 * genus_matrix.shape[1])
    selected = genus_matrix[retained]
    if selected.shape[0] == 0:
        raise ValueError("No 16S genera remain after prevalence filtering")
    # Aitchison geometry: Euclidean distance after centered log-ratio transform.
    clr = np.log(selected + 0.5)
    clr -= np.mean(clr, axis=0, keepdims=True)
    distance = feature_matrix_distance(clr)
    qc = {
        "modality": "16S_genus",
        "features_input": matrix.shape[0],
        "features_prevalence_filter": len(aggregated),
        "features_selected": selected.shape[0],
        "samples": matrix.shape[1],
        "transform": "aggregate genus; prevalence >=10%; CLR with pseudocount 0.5; Aitchison distance",
    }
    return PreprocessResult(distance, qc)


def reindex_distance(
    distance: np.ndarray, source_ids: Sequence[str], target_ids: Sequence[str]
) -> np.ndarray:
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Duplicate sample IDs in modality matrix")
    target_lookup = {sample_id: index for index, sample_id in enumerate(target_ids)}
    result = np.full((len(target_ids), len(target_ids)), np.nan, dtype=np.float64)
    positions = [target_lookup[sample_id] for sample_id in source_ids]
    result[np.ix_(positions, positions)] = distance
    for position in positions:
        result[position, position] = 0.0
    return result


def median_scale_distance(distance: np.ndarray) -> tuple[np.ndarray, float]:
    upper = distance[np.triu_indices(distance.shape[0], 1)]
    usable = upper[np.isfinite(upper) & (upper > 0)]
    scale = float(np.median(usable))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Distance matrix has no positive finite median")
    return distance / scale, scale


def integrate_distances(distances: Sequence[np.ndarray]) -> np.ndarray:
    stacked = np.stack(distances)
    finite = np.isfinite(stacked)
    totals = np.nansum(stacked, axis=0)
    counts = np.sum(finite, axis=0)
    integrated = np.divide(
        totals,
        counts,
        out=np.full_like(totals, np.nan),
        where=counts > 0,
    )
    np.fill_diagonal(integrated, 0.0)
    return integrated


def knn_union_graph(distance: np.ndarray, k: int) -> np.ndarray:
    if distance.shape[0] != distance.shape[1]:
        raise ValueError("Distance matrix must be square")
    n = distance.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"k must lie in [1, {n - 1}]")
    working = distance.copy()
    np.fill_diagonal(working, np.inf)
    adjacency = np.zeros((n, n), dtype=bool)
    for row in range(n):
        candidates = np.flatnonzero(np.isfinite(working[row]))
        if candidates.size < k:
            raise ValueError(f"Sample {row} has fewer than k finite neighbors")
        nearest = candidates[np.argsort(working[row, candidates], kind="stable")[:k]]
        adjacency[row, nearest] = True
    adjacency |= adjacency.T
    np.fill_diagonal(adjacency, False)
    return adjacency


def graph_edges(adjacency: np.ndarray) -> list[tuple[int, int]]:
    rows, columns = np.where(np.triu(adjacency, 1))
    return list(zip(rows.tolist(), columns.tolist(), strict=True))


def augmented_forman_curvature(
    adjacency: np.ndarray,
) -> tuple[dict[tuple[int, int], float], np.ndarray]:
    degrees = np.sum(adjacency, axis=1)
    edge_values: dict[tuple[int, int], float] = {}
    incident: list[list[float]] = [[] for _ in range(adjacency.shape[0])]
    for u, v in graph_edges(adjacency):
        triangles = int(np.sum(adjacency[u] & adjacency[v]))
        curvature = float(4 - degrees[u] - degrees[v] + 3 * triangles)
        edge_values[(u, v)] = curvature
        incident[u].append(curvature)
        incident[v].append(curvature)
    node_values = np.array(
        [np.mean(values) if values else np.nan for values in incident], dtype=float
    )
    return edge_values, node_values


def ollivier_ricci_curvature(
    adjacency: np.ndarray, alpha: float = 0.5
) -> tuple[dict[tuple[int, int], float], np.ndarray]:
    """Exact unweighted Ollivier-Ricci curvature via small transport LPs."""
    if not 0 <= alpha < 1:
        raise ValueError("alpha must lie in [0, 1)")
    n = adjacency.shape[0]
    degrees = np.sum(adjacency, axis=1)
    if np.any(degrees == 0):
        raise ValueError("Ollivier-Ricci curvature is undefined at isolated nodes")
    geodesic = shortest_path(
        csr_matrix(adjacency.astype(np.float64)), directed=False, unweighted=True
    )
    edge_values: dict[tuple[int, int], float] = {}
    incident: list[list[float]] = [[] for _ in range(n)]
    for u, v in graph_edges(adjacency):
        neighbors_u = np.flatnonzero(adjacency[u])
        neighbors_v = np.flatnonzero(adjacency[v])
        support_u = np.concatenate(([u], neighbors_u))
        support_v = np.concatenate(([v], neighbors_v))
        mass_u = np.concatenate(
            ([alpha], np.full(neighbors_u.size, (1.0 - alpha) / neighbors_u.size))
        )
        mass_v = np.concatenate(
            ([alpha], np.full(neighbors_v.size, (1.0 - alpha) / neighbors_v.size))
        )
        costs = geodesic[np.ix_(support_u, support_v)]
        rows = support_u.size
        columns = support_v.size
        variables = rows * columns
        equality = np.zeros((rows + columns - 1, variables), dtype=float)
        for row in range(rows):
            equality[row, row * columns : (row + 1) * columns] = 1.0
        for column in range(columns - 1):
            equality[rows + column, column::columns] = 1.0
        constraints = np.concatenate((mass_u, mass_v[:-1]))
        solution = linprog(
            costs.ravel(),
            A_eq=equality,
            b_eq=constraints,
            bounds=(0.0, None),
            method="highs",
        )
        if not solution.success:
            raise RuntimeError(
                f"Optimal transport failed on edge {(u, v)}: {solution.message}"
            )
        center_distance = geodesic[u, v]
        curvature = float(1.0 - solution.fun / center_distance)
        edge_values[(u, v)] = curvature
        incident[u].append(curvature)
        incident[v].append(curvature)
    node_values = np.array(
        [np.mean(values) if values else np.nan for values in incident], dtype=float
    )
    return edge_values, node_values


@dataclass
class GraphResult:
    valid_global_indices: np.ndarray
    adjacency: np.ndarray
    degree_global: np.ndarray
    orc_edge: dict[tuple[int, int], float]
    orc_node_global: np.ndarray
    afr_edge: dict[tuple[int, int], float]
    afr_node_global: np.ndarray


def analyze_distance_graph(distance: np.ndarray, k: int, label: str) -> GraphResult:
    valid = np.flatnonzero(np.sum(np.isfinite(distance), axis=1) >= k + 1)
    subdistance = distance[np.ix_(valid, valid)]
    adjacency = knn_union_graph(subdistance, k)
    print(
        f"[{label}] k={k}: {valid.size} nodes, {len(graph_edges(adjacency))} edges; computing curvature",
        flush=True,
    )
    afr_edge, afr_node = augmented_forman_curvature(adjacency)
    orc_edge, orc_node = ollivier_ricci_curvature(adjacency, alpha=0.5)
    degree_global = np.full(distance.shape[0], np.nan)
    orc_node_global = np.full(distance.shape[0], np.nan)
    afr_node_global = np.full(distance.shape[0], np.nan)
    degree_global[valid] = np.sum(adjacency, axis=1)
    orc_node_global[valid] = orc_node
    afr_node_global[valid] = afr_node
    return GraphResult(
        valid,
        adjacency,
        degree_global,
        orc_edge,
        orc_node_global,
        afr_edge,
        afr_node_global,
    )


def permutation_unpaired(
    values: np.ndarray,
    is_first_group: np.ndarray,
    strata: Sequence[str],
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    finite = np.isfinite(values)
    values = values[finite]
    groups = is_first_group[finite].copy()
    strata_array = np.asarray(strata, dtype=object)[finite]
    if np.sum(groups) == 0 or np.sum(~groups) == 0:
        return np.nan, np.nan
    observed = float(np.mean(values[groups]) - np.mean(values[~groups]))
    exceedances = 0
    unique_strata = np.unique(strata_array)
    for _ in range(permutations):
        permuted = groups.copy()
        for stratum in unique_strata:
            positions = np.flatnonzero(strata_array == stratum)
            permuted[positions] = rng.permutation(permuted[positions])
        statistic = np.mean(values[permuted]) - np.mean(values[~permuted])
        exceedances += abs(statistic) >= abs(observed) - 1e-15
    return observed, (exceedances + 1.0) / (permutations + 1.0)


def permutation_paired(
    differences: np.ndarray, permutations: int, rng: np.random.Generator
) -> tuple[float, float]:
    differences = differences[np.isfinite(differences)]
    if differences.size == 0:
        return np.nan, np.nan
    observed = float(np.mean(differences))
    exceedances = 0
    for _ in range(permutations):
        signs = rng.choice(np.array([-1.0, 1.0]), size=differences.size)
        statistic = float(np.mean(signs * differences))
        exceedances += abs(statistic) >= abs(observed) - 1e-15
    return observed, (exceedances + 1.0) / (permutations + 1.0)


def freedman_lane_tumor_mmr(
    values: np.ndarray,
    metadata: Sequence[dict[str, str]],
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float, int]:
    """Tumor-only dMMR coefficient adjusted for cohort prefix and T stage.

    This is a sensitivity analysis. Residuals from the nuisance-only model are
    permuted within E/L cohort and added back to its fitted values.
    """
    tumor_positions = np.array(
        [index for index, record in enumerate(metadata) if record["SampleType"] == "T"]
    )
    finite = np.isfinite(values[tumor_positions])
    positions = tumor_positions[finite]
    response = values[positions]
    records = [metadata[index] for index in positions]
    dmmr = np.array([record["MMR"] == "dMMR" for record in records], dtype=float)
    cohort_l = np.array(
        [record["CohortPrefix"] == "L" for record in records], dtype=float
    )
    stages = np.array([record["Tstage"] for record in records], dtype=object)
    stage_levels = sorted(set(stages.tolist()))
    nuisance_columns = [np.ones(response.size), cohort_l]
    for level in stage_levels[1:]:
        nuisance_columns.append((stages == level).astype(float))
    nuisance = np.column_stack(nuisance_columns)
    full = np.column_stack((nuisance, dmmr))
    if np.linalg.matrix_rank(full) < full.shape[1]:
        return np.nan, np.nan, response.size
    observed = float(np.linalg.lstsq(full, response, rcond=None)[0][-1])
    nuisance_beta = np.linalg.lstsq(nuisance, response, rcond=None)[0]
    fitted = nuisance @ nuisance_beta
    residuals = response - fitted
    cohorts = np.array([record["CohortPrefix"] for record in records], dtype=object)
    exceedances = 0
    for _ in range(permutations):
        permuted_residuals = residuals.copy()
        for cohort in np.unique(cohorts):
            cohort_positions = np.flatnonzero(cohorts == cohort)
            permuted_residuals[cohort_positions] = rng.permutation(
                residuals[cohort_positions]
            )
        permuted_response = fitted + permuted_residuals
        statistic = float(
            np.linalg.lstsq(full, permuted_response, rcond=None)[0][-1]
        )
        exceedances += abs(statistic) >= abs(observed) - 1e-15
    p_value = (exceedances + 1.0) / (permutations + 1.0)
    return observed, p_value, response.size


def bh_adjust(p_values: Sequence[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    result = np.full(values.shape, np.nan)
    finite_positions = np.flatnonzero(np.isfinite(values))
    if finite_positions.size == 0:
        return result
    finite_values = values[finite_positions]
    order = np.argsort(finite_values)
    ranked = finite_values[order]
    adjusted = ranked * ranked.size / np.arange(1, ranked.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    result[finite_positions] = adjusted[inverse]
    return result


def build_pair_differences(
    values: np.ndarray,
    metadata: Sequence[dict[str, str]],
    required_mmr: str | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    sample_position = {
        record["Sample"]: index for index, record in enumerate(metadata)
    }
    by_patient: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in metadata:
        by_patient[record["PatientID_inferred"]].append(record)
    differences: list[float] = []
    is_dmmr: list[bool] = []
    cohorts: list[str] = []
    for patient_id, records in sorted(by_patient.items()):
        if len(records) != 2 or {record["SampleType"] for record in records} != {"T", "N"}:
            continue
        if len({record["MMR"] for record in records}) != 1:
            continue
        mmr = records[0]["MMR"]
        if required_mmr is not None and mmr != required_mmr:
            continue
        tumor = next(record for record in records if record["SampleType"] == "T")
        normal = next(record for record in records if record["SampleType"] == "N")
        difference = values[sample_position[tumor["Sample"]]] - values[
            sample_position[normal["Sample"]]
        ]
        if not np.isfinite(difference):
            continue
        differences.append(float(difference))
        is_dmmr.append(mmr == "dMMR")
        cohorts.append(patient_id[:1])
    return np.asarray(differences), np.asarray(is_dmmr), cohorts


def run_group_tests(
    values: np.ndarray,
    metadata: Sequence[dict[str, str]],
    modality: str,
    curvature: str,
    permutations: int,
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    sample_type = np.array([record["SampleType"] for record in metadata])
    mmr = np.array([record["MMR"] for record in metadata])
    cohort = [record["CohortPrefix"] for record in metadata]
    tumor = sample_type == "T"
    tumor_values = values[tumor]
    tumor_dmmr = mmr[tumor] == "dMMR"
    tumor_cohort = np.asarray(cohort, dtype=object)[tumor].tolist()
    effect, p_value = permutation_unpaired(
        tumor_values, tumor_dmmr, tumor_cohort, permutations, rng
    )
    results: list[dict[str, object]] = [
        {
            "modality": modality,
            "curvature": curvature,
            "comparison": "dMMR-T minus pMMR-T",
            "effect": effect,
            "p_value": p_value,
            "n_first": int(np.sum(np.isfinite(tumor_values) & tumor_dmmr)),
            "n_second": int(np.sum(np.isfinite(tumor_values) & ~tumor_dmmr)),
            "permutation": "MMR labels permuted within E/L cohort",
        }
    ]
    for required_mmr in ("dMMR", "pMMR"):
        differences, _, _ = build_pair_differences(values, metadata, required_mmr)
        effect, p_value = permutation_paired(differences, permutations, rng)
        results.append(
            {
                "modality": modality,
                "curvature": curvature,
                "comparison": f"{required_mmr}: T minus paired N",
                "effect": effect,
                "p_value": p_value,
                "n_first": differences.size,
                "n_second": differences.size,
                "permutation": "T/N sign-flip within complete patient pairs",
            }
        )
    differences, is_dmmr, pair_cohorts = build_pair_differences(values, metadata)
    effect, p_value = permutation_unpaired(
        differences, is_dmmr, pair_cohorts, permutations, rng
    )
    results.append(
        {
            "modality": modality,
            "curvature": curvature,
            "comparison": "interaction: (T-N)dMMR minus (T-N)pMMR",
            "effect": effect,
            "p_value": p_value,
            "n_first": int(np.sum(is_dmmr)),
            "n_second": int(np.sum(~is_dmmr)),
            "permutation": "patient MMR labels permuted within E/L cohort",
        }
    )
    return results


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def svg_boxplot(
    path: Path,
    values: np.ndarray,
    metadata: Sequence[dict[str, str]],
    title: str,
) -> None:
    group_order = ["dMMR-T", "pMMR-T", "dMMR-N", "pMMR-N"]
    grouped = {
        group: np.array(
            [
                value
                for value, record in zip(values, metadata, strict=True)
                if record["Group"] == group and np.isfinite(value)
            ]
        )
        for group in group_order
    }
    all_values = np.concatenate([array for array in grouped.values() if array.size])
    y_min = float(np.min(all_values))
    y_max = float(np.max(all_values))
    margin = max((y_max - y_min) * 0.08, 0.02)
    y_min -= margin
    y_max += margin
    width, height = 900, 520
    left, right, top, bottom = 85, 25, 55, 80

    def y_position(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * (height - top - bottom)

    colors = ["#D55E00", "#0072B2", "#E69F00", "#56B4E9"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="20" font-family="Arial">{title}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
    ]
    for tick in np.linspace(y_min, y_max, 6):
        y = y_position(float(tick))
        parts.append(
            f'<line x1="{left-5}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#ddd"/>'
        )
        parts.append(
            f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end" font-size="12" font-family="Arial">{tick:.3f}</text>'
        )
    plot_width = width - left - right
    for group_index, group in enumerate(group_order):
        array = grouped[group]
        x = left + (group_index + 0.5) * plot_width / len(group_order)
        q1, median, q3 = np.quantile(array, [0.25, 0.5, 0.75])
        low, high = np.min(array), np.max(array)
        box_width = 90
        parts.extend(
            [
                f'<line x1="{x}" y1="{y_position(low):.2f}" x2="{x}" y2="{y_position(high):.2f}" stroke="{colors[group_index]}"/>',
                f'<rect x="{x-box_width/2:.2f}" y="{y_position(q3):.2f}" width="{box_width}" height="{y_position(q1)-y_position(q3):.2f}" fill="{colors[group_index]}" fill-opacity="0.22" stroke="{colors[group_index]}" stroke-width="2"/>',
                f'<line x1="{x-box_width/2:.2f}" y1="{y_position(median):.2f}" x2="{x+box_width/2:.2f}" y2="{y_position(median):.2f}" stroke="{colors[group_index]}" stroke-width="3"/>',
            ]
        )
        for value_index, value in enumerate(array):
            jitter = ((value_index * 37) % 31 - 15) / 15 * 32
            parts.append(
                f'<circle cx="{x+jitter:.2f}" cy="{y_position(float(value)):.2f}" r="3" fill="{colors[group_index]}" fill-opacity="0.65"/>'
            )
        parts.append(
            f'<text x="{x}" y="{height-bottom+30}" text-anchor="middle" font-size="14" font-family="Arial">{group}</text>'
        )
        parts.append(
            f'<text x="{x}" y="{height-bottom+50}" text-anchor="middle" font-size="12" font-family="Arial">n={array.size}</text>'
        )
    parts.append(
        f'<text transform="translate(22 {height/2}) rotate(-90)" text-anchor="middle" font-size="14" font-family="Arial">Mean incident OR curvature</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def audit_metadata(metadata: Sequence[dict[str, str]]) -> dict[str, object]:
    by_patient: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in metadata:
        by_patient[record["PatientID_inferred"]].append(record)
    complete = [
        records
        for records in by_patient.values()
        if len(records) == 2
        and {record["SampleType"] for record in records} == {"T", "N"}
        and len({record["MMR"] for record in records}) == 1
    ]
    incomplete = {
        patient_id: [record["Sample"] for record in records]
        for patient_id, records in by_patient.items()
        if records not in complete
    }
    return {
        "samples": len(metadata),
        "inferred_patients": len(by_patient),
        "complete_pairs": len(complete),
        "incomplete": incomplete,
        "groups": dict(Counter(record["Group"] for record in metadata)),
        "paired_mmr": dict(Counter(records[0]["MMR"] for records in complete)),
    }


def graph_summary(
    result: GraphResult, metadata: Sequence[dict[str, str]]
) -> dict[str, object]:
    edges = graph_edges(result.adjacency)
    global_ids = result.valid_global_indices
    components = shortest_path(
        csr_matrix(result.adjacency.astype(float)), directed=False, unweighted=True
    )
    finite_eccentricity = np.max(np.where(np.isfinite(components), components, 0), axis=1)
    same_tissue = []
    same_mmr = []
    same_cohort = []
    paired = []
    for u, v in edges:
        left = metadata[global_ids[u]]
        right = metadata[global_ids[v]]
        same_tissue.append(left["SampleType"] == right["SampleType"])
        same_mmr.append(left["MMR"] == right["MMR"])
        same_cohort.append(left["CohortPrefix"] == right["CohortPrefix"])
        paired.append(left["PatientID_inferred"] == right["PatientID_inferred"])
    return {
        "nodes": len(global_ids),
        "edges": len(edges),
        "degree_mean": float(np.mean(np.sum(result.adjacency, axis=1))),
        "degree_min": int(np.min(np.sum(result.adjacency, axis=1))),
        "degree_max": int(np.max(np.sum(result.adjacency, axis=1))),
        "diameter_max_componentwise": float(np.max(finite_eccentricity)),
        "edge_same_tissue_fraction": float(np.mean(same_tissue)),
        "edge_same_mmr_fraction": float(np.mean(same_mmr)),
        "edge_same_cohort_fraction": float(np.mean(same_cohort)),
        "edge_patient_pair_fraction": float(np.mean(paired)),
        "orc_edge_mean": float(np.mean(list(result.orc_edge.values()))),
        "afr_edge_mean": float(np.mean(list(result.afr_edge.values()))),
    }


def self_test() -> None:
    triangle = np.ones((3, 3), dtype=bool)
    np.fill_diagonal(triangle, False)
    orc_edge, orc_node = ollivier_ricci_curvature(triangle, alpha=0.5)
    assert np.allclose(list(orc_edge.values()), 0.75, atol=1e-9)
    assert np.allclose(orc_node, 0.75, atol=1e-9)
    afr_edge, afr_node = augmented_forman_curvature(triangle)
    assert np.allclose(list(afr_edge.values()), 3.0)
    assert np.allclose(afr_node, 3.0)
    complete_four = np.ones((4, 4), dtype=bool)
    np.fill_diagonal(complete_four, False)
    edge_four, _ = ollivier_ricci_curvature(complete_four, alpha=0.5)
    assert np.allclose(list(edge_four.values()), 2.0 / 3.0, atol=1e-9)
    simple_distance = np.abs(np.arange(7)[:, None] - np.arange(7)[None, :])
    graph = knn_union_graph(simple_distance.astype(float), 2)
    assert np.array_equal(graph, graph.T)
    assert not np.any(np.diag(graph))
    adjusted = bh_adjust([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adjusted[:3], [0.03, 0.04, 0.04])
    print("Self-tests passed: ORC canonical graphs, augmented Forman, kNN symmetry, BH-FDR")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", type=Path, default=Path("SampleID_Group.xlsx"))
    parser.add_argument(
        "--out", type=Path, default=Path("results/curvature_pilot")
    )
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    with MinimalXlsxReader(args.xlsx) as workbook:
        metadata = workbook.read_metadata()
        augment_metadata(metadata)
        canonical_ids = [record["Sample"] for record in metadata]
        audit = audit_metadata(metadata)
        print(f"Metadata audit: {audit}", flush=True)

        matrices = [
            ("RNA", "RNASeq-Count", 1, "RNASeq_ID"),
            ("Proteomics", "Proteomics", 2, "Protein_ID"),
            ("Metabolism", "metabolism", 1, "Metabolome_ID"),
            ("16S", "16S", 7, "16S_ID"),
        ]
        scaled_distances: dict[str, np.ndarray] = {}
        distance_scales: dict[str, float] = {}
        qc_rows: list[dict[str, object]] = []
        for modality, sheet, feature_columns, metadata_id_field in matrices:
            print(f"Reading {sheet} ...", flush=True)
            sample_ids, labels, matrix = workbook.read_numeric_matrix(
                sheet, feature_columns
            )
            expected_ids = [
                record[metadata_id_field]
                for record in metadata
                if record[metadata_id_field] and record[metadata_id_field] != "NA"
            ]
            if set(sample_ids) != set(expected_ids):
                raise ValueError(
                    f"{sheet} sample IDs disagree with sampleid_group: "
                    f"missing={set(expected_ids)-set(sample_ids)}, extra={set(sample_ids)-set(expected_ids)}"
                )
            modality_to_canonical = {
                record[metadata_id_field]: record["Sample"]
                for record in metadata
                if record[metadata_id_field] and record[metadata_id_field] != "NA"
            }
            if modality == "RNA":
                preprocessed = preprocess_rna_count(matrix)
            elif modality == "Proteomics":
                preprocessed = preprocess_intensity(
                    matrix, "Proteomics", maximum_features=3000, minimum_fraction=0.50
                )
            elif modality == "Metabolism":
                preprocessed = preprocess_intensity(
                    matrix, "Metabolism", maximum_features=1500, minimum_fraction=0.80
                )
            else:
                preprocessed = preprocess_16s(labels, matrix)
            del matrix, labels
            full_distance = reindex_distance(
                preprocessed.distance,
                [modality_to_canonical[sample_id] for sample_id in sample_ids],
                canonical_ids,
            )
            scaled, scale = median_scale_distance(full_distance)
            scaled_distances[modality] = scaled
            distance_scales[modality] = scale
            qc_row = dict(preprocessed.qc)
            qc_row["distance_median_before_scaling"] = scale
            qc_rows.append(qc_row)
            print(f"{modality} QC: {qc_row}", flush=True)

    integrated = integrate_distances(list(scaled_distances.values()))
    scaled_distances["Integrated"] = integrated
    np.savez_compressed(
        args.out / "distance_matrices.npz",
        sample_ids=np.asarray(canonical_ids),
        **scaled_distances,
    )
    write_csv(args.out / "modality_qc.csv", qc_rows)

    graph_results: dict[str, GraphResult] = {}
    graph_summaries: list[dict[str, object]] = []
    for modality, distance in scaled_distances.items():
        result = analyze_distance_graph(distance, args.k, modality)
        graph_results[modality] = result
        summary = graph_summary(result, metadata)
        summary["modality"] = modality
        summary["k"] = args.k
        graph_summaries.append(summary)
    write_csv(args.out / "graph_qc.csv", graph_summaries)

    sample_rows: list[dict[str, object]] = []
    for index, record in enumerate(metadata):
        row: dict[str, object] = {
            "Sample": record["Sample"],
            "PatientID_inferred": record["PatientID_inferred"],
            "PairStatus": record["PairStatus"],
            "CohortPrefix": record["CohortPrefix"],
            "MMR": record["MMR"],
            "Tstage": record["Tstage"],
            "SampleType": record["SampleType"],
            "Group": record["Group"],
        }
        for modality, result in graph_results.items():
            slug = modality.lower()
            row[f"degree_{slug}"] = result.degree_global[index]
            row[f"orc_{slug}"] = result.orc_node_global[index]
            row[f"afr_{slug}"] = result.afr_node_global[index]
        sample_rows.append(row)
    write_csv(args.out / "sample_curvature.csv", sample_rows)

    test_rows: list[dict[str, object]] = []
    for modality, result in graph_results.items():
        test_rows.extend(
            run_group_tests(
                result.orc_node_global,
                metadata,
                modality,
                "ORC alpha=0.5",
                args.permutations,
                rng,
            )
        )
        test_rows.extend(
            run_group_tests(
                result.afr_node_global,
                metadata,
                modality,
                "augmented Forman",
                args.permutations,
                rng,
            )
        )
    adjusted = bh_adjust([float(row["p_value"]) for row in test_rows])
    for row, q_value in zip(test_rows, adjusted, strict=True):
        row["q_value_BH_all_primary_tests"] = q_value
        row["permutations"] = args.permutations
        row["seed"] = args.seed
    write_csv(args.out / "group_tests.csv", test_rows)

    adjusted_tumor_rows: list[dict[str, object]] = []
    for modality, result in graph_results.items():
        for curvature, values in (
            ("ORC alpha=0.5", result.orc_node_global),
            ("augmented Forman", result.afr_node_global),
        ):
            effect, p_value, sample_count = freedman_lane_tumor_mmr(
                values, metadata, args.permutations, rng
            )
            adjusted_tumor_rows.append(
                {
                    "modality": modality,
                    "curvature": curvature,
                    "comparison": "tumor dMMR coefficient adjusted for E/L cohort and T stage",
                    "adjusted_effect": effect,
                    "p_value": p_value,
                    "n_tumor": sample_count,
                    "method": "Freedman-Lane residual permutation within E/L cohort",
                    "permutations": args.permutations,
                    "seed": args.seed,
                }
            )
    adjusted_q = bh_adjust(
        [float(row["p_value"]) for row in adjusted_tumor_rows]
    )
    for row, q_value in zip(adjusted_tumor_rows, adjusted_q, strict=True):
        row["q_value_BH_sensitivity_tests"] = q_value
    write_csv(
        args.out / "covariate_adjusted_tumor_tests.csv", adjusted_tumor_rows
    )

    primary = graph_results["Integrated"]
    edge_rows: list[dict[str, object]] = []
    for local_u, local_v in graph_edges(primary.adjacency):
        global_u = int(primary.valid_global_indices[local_u])
        global_v = int(primary.valid_global_indices[local_v])
        left = metadata[global_u]
        right = metadata[global_v]
        edge_rows.append(
            {
                "sample_u": left["Sample"],
                "sample_v": right["Sample"],
                "integrated_scaled_distance": integrated[global_u, global_v],
                "orc_alpha_0_5": primary.orc_edge[(local_u, local_v)],
                "augmented_forman": primary.afr_edge[(local_u, local_v)],
                "same_tissue": left["SampleType"] == right["SampleType"],
                "same_mmr": left["MMR"] == right["MMR"],
                "same_cohort_prefix": left["CohortPrefix"]
                == right["CohortPrefix"],
                "same_inferred_patient": left["PatientID_inferred"]
                == right["PatientID_inferred"],
            }
        )
    write_csv(args.out / "integrated_edges_k8.csv", edge_rows)

    sensitivity_rows: list[dict[str, object]] = []
    sensitivity_test_rows: list[dict[str, object]] = []
    primary_orc = primary.orc_node_global
    for k in (6, 8, 10, 12):
        result = primary if k == args.k else analyze_distance_graph(
            integrated, k, f"Integrated sensitivity"
        )
        finite = np.isfinite(primary_orc) & np.isfinite(result.orc_node_global)
        correlation = float(spearmanr(primary_orc[finite], result.orc_node_global[finite]).statistic)
        for index, record in enumerate(metadata):
            sensitivity_rows.append(
                {
                    "Sample": record["Sample"],
                    "k": k,
                    "orc": result.orc_node_global[index],
                    "augmented_forman": result.afr_node_global[index],
                    "spearman_orc_vs_primary_k8": correlation,
                }
            )
        for curvature, values in (
            ("ORC alpha=0.5", result.orc_node_global),
            ("augmented Forman", result.afr_node_global),
        ):
            current = run_group_tests(
                values,
                metadata,
                "Integrated",
                curvature,
                args.permutations,
                rng,
            )
            for row in current:
                row["k"] = k
            sensitivity_test_rows.extend(current)
    write_csv(args.out / "sensitivity_nodes.csv", sensitivity_rows)
    write_csv(args.out / "sensitivity_tests.csv", sensitivity_test_rows)

    svg_boxplot(
        args.out / "integrated_orc_by_group.svg",
        primary.orc_node_global,
        metadata,
        f"Integrated sample-graph Ollivier-Ricci curvature (k={args.k}, alpha=0.5)",
    )

    primary_tests = [
        row
        for row in test_rows
        if row["modality"] == "Integrated"
    ]
    primary_adjusted_tests = [
        row
        for row in adjusted_tumor_rows
        if row["modality"] == "Integrated"
    ]
    summary_lines = [
        "# 曲率初步分析摘要",
        "",
        "**证据等级：`experimental`。曲率差异是探索性关联，不是生物学因果或治疗靶点证据。**",
        "",
        "## 数据审计",
        "",
        f"- 输入样本：{audit['samples']}；按 `EO/LO发病年龄组 + 数字` 推断患者：{audit['inferred_patients']}。",
        f"- 完整且 MMR 一致的 T–N 配对：{audit['complete_pairs']}；配对患者构成：{audit['paired_mmr']}。",
        f"- 不完整患者：{audit['incomplete']}。因此不能把 130 个样本视为 65 个完整患者对。",
        "- Excel 中没有 PPT 所列的单细胞表达矩阵；本次整合使用 RNA count、蛋白质组、代谢组和 16S 四层。",
        "",
        "## 定义与主分析",
        "",
        f"- 各组学预处理后计算样本间距离；每层距离除以其中位数，再按可用模态等权平均。",
        f"- 在整合距离上构造对称 union-kNN 图，预注册主参数 `k={args.k}`。",
        "- Ollivier–Ricci：惰性随机游走 `alpha=0.5`、无权图最短路、Wasserstein-1 由线性规划精确求解。",
        "- 增广 Forman：`F#(uv)=4-deg(u)-deg(v)+3×共同三角形数`，作为计算便宜的拓扑敏感性指标。",
        f"- 标签未参与建图；统计使用 {args.permutations:,} 次置换、配对符号翻转，并对全部主检验做 BH-FDR。",
        "",
        "## 整合图检验",
        "",
        "| 曲率 | 比较 | 效应（前者减后者） | p | 全部主检验 BH q | n1/n2 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in primary_tests:
        summary_lines.append(
            "| {curvature} | {comparison} | {effect:.6g} | {p_value:.4g} | "
            "{q_value_BH_all_primary_tests:.4g} | {n_first}/{n_second} |".format(
                **row
            )
        )
    summary_lines.extend(
        [
            "",
            "### 肿瘤样本的分期/队列调整敏感性",
            "",
            "| 曲率 | dMMR 调整后效应 | Freedman–Lane p | 10 个敏感性检验 BH q | n |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in primary_adjusted_tests:
        summary_lines.append(
            "| {curvature} | {adjusted_effect:.6g} | {p_value:.4g} | "
            "{q_value_BH_sensitivity_tests:.4g} | {n_tumor} |".format(**row)
        )
    significant = [
        row
        for row in test_rows
        if np.isfinite(float(row["q_value_BH_all_primary_tests"]))
        and float(row["q_value_BH_all_primary_tests"]) < 0.05
    ]
    summary_lines.extend(
        [
            "",
            "## 多重检验结论",
            "",
            (
                f"- 共 {len(test_rows)} 个主检验中，BH-FDR q<0.05 的检验数为 {len(significant)}。"
            ),
            "- 无论显著与否，均需结合 `sensitivity_tests.csv` 检查 k=6/8/10/12 的方向稳定性。",
            "",
            "## 关键限制",
            "",
            "- 样本图曲率回答的是‘样本在多组学几何中的局部稠密/桥接位置是否不同’，不能直接给出分子机制。",
            "- E/L 分别代表早发/晚发性结直肠癌；本次 MMR 置换在发病年龄组内进行。确切年龄、分组阈值和平台批次仍未知，仍可能残留混杂。",
            "- 蛋白/代谢零值按缺失处理并行中位数填补；16S 使用 CLR；这些选择必须结合原始平台说明复核。",
            "- 没有免疫治疗响应或预后信息，不能从本队列验证 PPT 中的治疗敏感性问题。",
            "",
            "## 下一阶段",
            "",
            "只有在样本曲率信号经参数与批次敏感性检查后，才进入固定拓扑的特征网络：以可靠 PPI/代谢/菌群关联为骨架，比较 dMMR-T 与 pMMR-T 的边曲率变化，并回溯候选跨组学模块。",
            "",
        ]
    )
    (args.out / "summary.md").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )
    print(f"Analysis complete. Outputs: {args.out}", flush=True)


if __name__ == "__main__":
    main()
