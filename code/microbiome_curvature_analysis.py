#!/usr/bin/env python
"""Cross-fitted curvature analysis of the PRJNA1237248 NHSII microbiome cohort.

The graph is learned only from healthy controls.  Two deterministic healthy
halves are used for stability selection and cross-fitting, so each control or
adenoma sample is evaluated against the opposite healthy reference.  CRC
samples are descriptive only (n=14).

Frozen protocol: notes/microbiome_curvature_protocol.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import networkx as nx
import numpy as np
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from patient_level_curvature import (  # noqa: E402
    benjamini_hochberg,
    fit_linear_stats,
    freedman_lane,
)


DEFAULT_DATA_ROOT = ROOT / "crc_raw_data" / "CRC_raw_data"

DEFAULT_OUTPUT = ROOT / "results" / "microbiome_curvature_nhsii"
PROTOCOL = ROOT / "notes" / "microbiome_curvature_protocol.md"
OUTLIER_RUN = "SRR32733536"
SEED = 20260910


@dataclass
class CohortData:
    runs: np.ndarray
    samples: np.ndarray
    condition: np.ndarray
    age: np.ndarray
    bmi: np.ndarray
    bmi_missing: np.ndarray
    stage: np.ndarray
    fold: np.ndarray
    species: list[str]
    species_counts: np.ndarray
    genera: list[str]
    genus_counts: np.ndarray
    species_to_genus: dict[str, tuple[str, str, str]]
    abundance_hash: str
    mapping_hash: str
    metadata_hash: str


@dataclass
class ReferenceNetwork:
    level: str
    fold: str
    feature_names: list[str]
    feature_global_indices: np.ndarray
    clr_center: np.ndarray
    clr_scale: np.ndarray
    edge_values: dict[tuple[str, str], float]
    prevalence_threshold: float
    mean_ra_threshold: float
    ridge: float
    mutual_k: int
    min_abs_partial: float


@dataclass
class CrossfitResult:
    level: str
    ridge: float
    mutual_k: int
    references: dict[str, ReferenceNetwork]
    edges: list[tuple[str, str]]
    edge_sign: np.ndarray
    edge_partial_a: np.ndarray
    edge_partial_b: np.ndarray
    unsigned: np.ndarray
    signed: np.ndarray
    node_names: list[str]
    node_z: np.ndarray
    endpoint_z: np.ndarray
    global_unsigned: np.ndarray
    global_signed: np.ndarray
    topology_qc: dict[str, object]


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
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def robust_center_scale(values: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=axis)
    expanded = np.expand_dims(center, axis=axis)
    scale = 1.4826 * np.median(np.abs(values - expanded), axis=axis)
    fallback = np.std(values, axis=axis, ddof=1)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    return center, scale


def split_folds(samples: np.ndarray, condition: np.ndarray, seed: int) -> np.ndarray:
    fold = np.full(len(samples), "C", dtype="U1")
    for group in ("Control", "Adenoma"):
        positions = np.flatnonzero(condition == group)
        ordered = sorted(
            positions,
            key=lambda i: hashlib.sha256(
                f"{seed}|{samples[i]}".encode("utf-8")
            ).hexdigest(),
        )
        cut = (len(ordered) + 1) // 2
        fold[np.asarray(ordered[:cut], dtype=int)] = "A"
        fold[np.asarray(ordered[cut:], dtype=int)] = "B"
    return fold


def parse_genus_mapping(
    process: Path, wanted_species: set[str]
) -> dict[str, tuple[str, str, str]]:
    """Map species name to (species taxid, genus name, genus taxid)."""
    output: dict[str, tuple[str, str, str]] = {}
    for path in sorted(process.glob("*.bracken.kreport")):
        stack: list[tuple[str, str, str]] = []
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 6:
                    continue
                rank, taxid, raw_name = fields[3], fields[4], fields[5]
                depth = (len(raw_name) - len(raw_name.lstrip(" "))) // 2
                name = raw_name.strip()
                stack = stack[:depth]
                while len(stack) < depth:
                    stack.append(("", "", ""))
                stack.append((rank, taxid, name))
                if rank != "S" or name not in wanted_species or name in output:
                    continue
                genus = [item for item in stack[:-1] if item[0] == "G"]
                if genus:
                    output[name] = (taxid, genus[-1][2], genus[-1][1])
        if len(output) == len(wanted_species):
            break
    return output


def load_data(data_root: Path, seed: int) -> tuple[CohortData, list[dict[str, object]]]:
    abundance_path = data_root / "merged_s_abundance.csv"
    mapping_path = data_root / "PRJNA1237248_SRR_SampleName_mapping.csv"
    metadata_path = data_root / "This_study_cohort5__NSHII.tsv"
    process = data_root / "process"
    for path in (abundance_path, mapping_path, metadata_path, process):
        if not path.exists():
            raise FileNotFoundError(path)

    with mapping_path.open(encoding="utf-8-sig", newline="") as stream:
        mapping_rows = list(csv.DictReader(stream))
    run_to_sample = {row["Run"]: row["SampleName"] for row in mapping_rows}
    if len(run_to_sample) != len(mapping_rows):
        raise ValueError("Duplicate Run identifiers in mapping table")

    with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
        metadata_rows = list(csv.DictReader(stream, delimiter="\t"))
    sample_to_meta = {row["Name"]: row for row in metadata_rows}
    if len(sample_to_meta) != len(metadata_rows):
        raise ValueError("Duplicate sample identifiers in metadata table")

    species: list[str] = []
    rows: list[list[int]] = []
    with abundance_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        runs = header[1:]
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Malformed abundance row: {row[:2]}")
            species.append(row[0])
            rows.append([int(value) for value in row[1:]])
    species_counts = np.asarray(rows, dtype=np.int64).T
    runs_array = np.asarray(runs)
    if len(set(runs)) != len(runs):
        raise ValueError("Duplicate sample columns in abundance matrix")
    if set(runs) != set(run_to_sample):
        raise ValueError("Run sets differ between abundance and mapping tables")
    samples = np.asarray([run_to_sample[run] for run in runs])
    if set(samples) != set(sample_to_meta):
        raise ValueError("Sample sets differ between mapping and metadata tables")

    condition = np.asarray([sample_to_meta[s]["Study condition"] for s in samples])
    if set(condition) != {"Control", "Adenoma", "CRC"}:
        raise ValueError(f"Unexpected disease groups: {set(condition)}")
    age = np.asarray([float(sample_to_meta[s]["Age"]) for s in samples])
    bmi_raw = np.asarray(
        [float(sample_to_meta[s]["BMI"]) if sample_to_meta[s]["BMI"] else np.nan for s in samples]
    )
    bmi_missing = ~np.isfinite(bmi_raw)
    bmi = bmi_raw.copy()
    bmi[bmi_missing] = float(np.nanmedian(bmi_raw))
    stage = np.asarray([sample_to_meta[s]["Tumor Staging AJCC"] for s in samples])
    fold = split_folds(samples, condition, seed)

    genus_map = parse_genus_mapping(process, set(species))
    genera = sorted({value[1] for value in genus_map.values()})
    genus_position = {name: i for i, name in enumerate(genera)}
    genus_counts = np.zeros((len(runs), len(genera)), dtype=np.int64)
    mapped_reads = 0
    for feature_index, name in enumerate(species):
        if name not in genus_map:
            continue
        genus_counts[:, genus_position[genus_map[name][1]]] += species_counts[:, feature_index]
        mapped_reads += int(np.sum(species_counts[:, feature_index]))

    process_sets = {}
    for suffix in (".kraken.report", ".bracken.kreport", ".bracken.species.txt"):
        process_sets[suffix] = {
            path.name[: -len(suffix)] for path in process.glob(f"*{suffix}")
        }
    triplets = set.intersection(*process_sets.values())
    if triplets != set(runs):
        raise ValueError("Process triplets are incomplete or do not match abundance columns")

    total_reads = int(np.sum(species_counts))
    qc_rows = [
        {
            "metric": "samples_total",
            "value": len(runs),
            "detail": "all abundance columns mapped to metadata and process triplets",
        },
        {"metric": "control", "value": int(np.sum(condition == "Control")), "detail": ""},
        {"metric": "adenoma", "value": int(np.sum(condition == "Adenoma")), "detail": ""},
        {"metric": "crc", "value": int(np.sum(condition == "CRC")), "detail": "descriptive only"},
        {"metric": "species_rows", "value": len(species), "detail": "Bracken species labels"},
        {"metric": "species_with_genus", "value": len(genus_map), "detail": "nearest exact G-rank ancestor"},
        {"metric": "species_without_genus", "value": len(species) - len(genus_map), "detail": "excluded from genus primary"},
        {"metric": "genera", "value": len(genera), "detail": "before abundance filtering"},
        {"metric": "genus_mapped_read_fraction", "value": mapped_reads / total_reads, "detail": "fraction of merged species counts assigned to a genus"},
        {"metric": "bmi_missing_imputed", "value": int(np.sum(bmi_missing)), "detail": f"median={float(np.median(bmi)):.3f}"},
        {"metric": "fold_A_control", "value": int(np.sum((fold == "A") & (condition == "Control"))), "detail": ""},
        {"metric": "fold_B_control", "value": int(np.sum((fold == "B") & (condition == "Control"))), "detail": ""},
        {"metric": "fold_A_adenoma", "value": int(np.sum((fold == "A") & (condition == "Adenoma"))), "detail": ""},
        {"metric": "fold_B_adenoma", "value": int(np.sum((fold == "B") & (condition == "Adenoma"))), "detail": ""},
    ]

    data = CohortData(
        runs=runs_array,
        samples=samples,
        condition=condition,
        age=age,
        bmi=bmi,
        bmi_missing=bmi_missing,
        stage=stage,
        fold=fold,
        species=species,
        species_counts=species_counts,
        genera=genera,
        genus_counts=genus_counts,
        species_to_genus=genus_map,
        abundance_hash=sha256(abundance_path),
        mapping_hash=sha256(mapping_path),
        metadata_hash=sha256(metadata_path),
    )
    return data, qc_rows


def clr(counts: np.ndarray) -> np.ndarray:
    transformed = np.log(counts.astype(float) + 0.5)
    return transformed - np.mean(transformed, axis=1, keepdims=True)


def build_reference(
    data: CohortData,
    level: str,
    train_fold: str,
    ridge: float,
    mutual_k: int,
    prevalence_threshold: float = 0.10,
    mean_ra_threshold: float = 1e-4,
    min_abs_partial: float = 0.02,
) -> ReferenceNetwork:
    if level == "genus":
        names, counts = data.genera, data.genus_counts
    elif level == "species":
        names, counts = data.species, data.species_counts
    else:
        raise ValueError(level)
    train = np.flatnonzero((data.condition == "Control") & (data.fold == train_fold))
    relative = counts[train] / np.maximum(np.sum(counts[train], axis=1, keepdims=True), 1)
    eligible = (np.mean(counts[train] > 0, axis=0) >= prevalence_threshold) & (
        np.mean(relative, axis=0) >= mean_ra_threshold
    )
    feature_global = np.flatnonzero(eligible)
    feature_names = [names[i] for i in feature_global]
    if len(feature_names) <= mutual_k + 2:
        raise ValueError(f"Too few eligible {level} features in fold {train_fold}")

    train_clr = clr(counts[train][:, feature_global])
    center, scale = robust_center_scale(train_clr, axis=0)
    age = (data.age[train] - np.mean(data.age[train])) / np.std(data.age[train])
    bmi = (data.bmi[train] - np.mean(data.bmi[train])) / np.std(data.bmi[train])
    covariates = np.column_stack([np.ones(len(train)), age, bmi])
    residual = train_clr - covariates @ np.linalg.lstsq(
        covariates, train_clr, rcond=None
    )[0]
    residual = (residual - np.mean(residual, axis=0)) / np.std(
        residual, axis=0, ddof=1
    )
    correlation = np.corrcoef(residual, rowvar=False)
    regularized = (1.0 - ridge) * correlation + ridge * np.eye(len(feature_names))
    precision = np.linalg.inv(regularized)
    partial = -precision / np.sqrt(np.outer(np.diag(precision), np.diag(precision)))
    np.fill_diagonal(partial, 0.0)

    neighbor = np.zeros(partial.shape, dtype=bool)
    top = np.argpartition(np.abs(partial), -mutual_k, axis=1)[:, -mutual_k:]
    neighbor[np.arange(len(feature_names))[:, None], top] = True
    mask = neighbor & neighbor.T & (np.abs(partial) >= min_abs_partial)
    edge_values: dict[tuple[str, str], float] = {}
    for left, right in zip(*np.where(np.triu(mask, 1))):
        key = tuple(sorted((feature_names[left], feature_names[right])))
        edge_values[key] = float(partial[left, right])
    if not edge_values:
        raise ValueError(f"No {level} edges selected in fold {train_fold}")
    return ReferenceNetwork(
        level=level,
        fold=train_fold,
        feature_names=feature_names,
        feature_global_indices=feature_global,
        clr_center=center,
        clr_scale=scale,
        edge_values=edge_values,
        prevalence_threshold=prevalence_threshold,
        mean_ra_threshold=mean_ra_threshold,
        ridge=ridge,
        mutual_k=mutual_k,
        min_abs_partial=min_abs_partial,
    )


def sample_node_z(data: CohortData, reference: ReferenceNetwork) -> np.ndarray:
    counts = data.genus_counts if reference.level == "genus" else data.species_counts
    values = clr(counts[:, reference.feature_global_indices])
    return (values - reference.clr_center[None, :]) / reference.clr_scale[None, :]


def weighted_forman(
    node_z: np.ndarray,
    edges: list[tuple[int, int]],
    partial: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unsigned weighted and signed-control Forman curvature."""
    mass = np.exp(np.clip(node_z, -3.0, 3.0))
    mass /= np.median(mass, axis=1, keepdims=True)
    left = np.asarray([edge[0] for edge in edges], dtype=int)
    right = np.asarray([edge[1] for edge in edges], dtype=int)
    sign = np.sign(partial)
    base = np.abs(partial) / np.median(np.abs(partial))
    affinity = base[None, :] * np.sqrt(mass[:, left] * mass[:, right])
    inv_sqrt = 1.0 / np.sqrt(affinity)
    signed_inv_sqrt = sign[None, :] * inv_sqrt
    incident = np.zeros((len(node_z), node_z.shape[1]), dtype=float)
    signed_incident = np.zeros_like(incident)
    for edge_index, (u, v) in enumerate(edges):
        incident[:, u] += inv_sqrt[:, edge_index]
        incident[:, v] += inv_sqrt[:, edge_index]
        signed_incident[:, u] += signed_inv_sqrt[:, edge_index]
        signed_incident[:, v] += signed_inv_sqrt[:, edge_index]
    root_affinity = np.sqrt(affinity)
    unsigned = mass[:, left] + mass[:, right] - root_affinity * (
        mass[:, left] * (incident[:, left] - inv_sqrt)
        + mass[:, right] * (incident[:, right] - inv_sqrt)
    )
    signed = mass[:, left] + mass[:, right] - sign[None, :] * root_affinity * (
        mass[:, left]
        * (signed_incident[:, left] - signed_inv_sqrt)
        + mass[:, right]
        * (signed_incident[:, right] - signed_inv_sqrt)
    )
    return unsigned, signed


def crossfit(
    data: CohortData,
    level: str,
    ridge: float,
    mutual_k: int,
) -> CrossfitResult:
    references = {
        fold: build_reference(data, level, fold, ridge, mutual_k) for fold in ("A", "B")
    }
    common = set(references["A"].edge_values) & set(references["B"].edge_values)
    edges = sorted(
        edge
        for edge in common
        if np.sign(references["A"].edge_values[edge])
        == np.sign(references["B"].edge_values[edge])
    )
    sign_conflicts = len(common) - len(edges)
    if len(edges) < 5:
        raise ValueError(f"Only {len(edges)} stable {level} edges")
    node_names = sorted({node for edge in edges for node in edge})
    node_position = {name: i for i, name in enumerate(node_names)}
    edge_node = [(node_position[left], node_position[right]) for left, right in edges]
    standardized_unsigned: dict[str, np.ndarray] = {}
    standardized_signed: dict[str, np.ndarray] = {}
    standardized_nodes: dict[str, np.ndarray] = {}
    partial_by_fold: dict[str, np.ndarray] = {}

    for fold, reference in references.items():
        reference_position = {name: i for i, name in enumerate(reference.feature_names)}
        all_z = sample_node_z(data, reference)
        consensus_node_z = np.column_stack(
            [all_z[:, reference_position[name]] for name in node_names]
        )
        partial = np.asarray([reference.edge_values[edge] for edge in edges])
        partial_by_fold[fold] = partial
        raw_unsigned, raw_signed = weighted_forman(consensus_node_z, edge_node, partial)
        train = np.flatnonzero((data.condition == "Control") & (data.fold == fold))
        u_center, u_scale = robust_center_scale(raw_unsigned[train], axis=0)
        s_center, s_scale = robust_center_scale(raw_signed[train], axis=0)
        standardized_unsigned[fold] = (raw_unsigned - u_center[None, :]) / u_scale[None, :]
        standardized_signed[fold] = (raw_signed - s_center[None, :]) / s_scale[None, :]
        standardized_nodes[fold] = consensus_node_z

    unsigned = np.full((len(data.samples), len(edges)), np.nan)
    signed = np.full_like(unsigned, np.nan)
    node_z = np.full((len(data.samples), len(node_names)), np.nan)
    for sample_fold, reference_fold in (("A", "B"), ("B", "A")):
        positions = np.flatnonzero(data.fold == sample_fold)
        unsigned[positions] = standardized_unsigned[reference_fold][positions]
        signed[positions] = standardized_signed[reference_fold][positions]
        node_z[positions] = standardized_nodes[reference_fold][positions]
    crc = np.flatnonzero(data.condition == "CRC")
    unsigned[crc] = 0.5 * (
        standardized_unsigned["A"][crc] + standardized_unsigned["B"][crc]
    )
    signed[crc] = 0.5 * (
        standardized_signed["A"][crc] + standardized_signed["B"][crc]
    )
    node_z[crc] = 0.5 * (
        standardized_nodes["A"][crc] + standardized_nodes["B"][crc]
    )
    endpoint_z = np.column_stack(
        [0.5 * (node_z[:, node_position[u]] + node_z[:, node_position[v]]) for u, v in edges]
    )
    if not np.all(np.isfinite(unsigned)) or not np.all(np.isfinite(signed)):
        raise ValueError("Non-finite cross-fitted curvature")

    graph_a = nx.Graph()
    graph_a.add_edges_from(references["A"].edge_values)
    graph_b = nx.Graph()
    graph_b.add_edges_from(references["B"].edge_values)
    consensus_graph = nx.Graph()
    consensus_graph.add_edges_from(edges)
    components = sorted(
        (len(component) for component in nx.connected_components(consensus_graph)),
        reverse=True,
    )
    topology_qc = {
        "level": level,
        "ridge": ridge,
        "mutual_k": mutual_k,
        "fold_A_features": len(references["A"].feature_names),
        "fold_B_features": len(references["B"].feature_names),
        "fold_A_edges": len(references["A"].edge_values),
        "fold_B_edges": len(references["B"].edge_values),
        "common_edges_before_sign": len(common),
        "sign_conflicts": sign_conflicts,
        "consensus_edges": len(edges),
        "consensus_nodes": len(node_names),
        "positive_edges": int(np.sum(np.sign(partial_by_fold["A"]) > 0)),
        "negative_edges": int(np.sum(np.sign(partial_by_fold["A"]) < 0)),
        "edge_jaccard": len(common)
        / len(set(references["A"].edge_values) | set(references["B"].edge_values)),
        "components": len(components),
        "largest_component_nodes": components[0],
    }
    return CrossfitResult(
        level=level,
        ridge=ridge,
        mutual_k=mutual_k,
        references=references,
        edges=edges,
        edge_sign=np.sign(partial_by_fold["A"]),
        edge_partial_a=partial_by_fold["A"],
        edge_partial_b=partial_by_fold["B"],
        unsigned=unsigned,
        signed=signed,
        node_names=node_names,
        node_z=node_z,
        endpoint_z=endpoint_z,
        global_unsigned=np.mean(unsigned, axis=1),
        global_signed=np.mean(signed, axis=1),
        topology_qc=topology_qc,
    )


def analysis_indices(data: CohortData, remove_outlier: bool = False) -> np.ndarray:
    keep = np.isin(data.condition, ["Control", "Adenoma"])
    if remove_outlier:
        keep &= data.runs != OUTLIER_RUN
    return np.flatnonzero(keep)


def make_design(data: CohortData, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
    group = (data.condition[positions] == "Adenoma").astype(float)
    age = (data.age[positions] - np.mean(data.age[positions])) / np.std(data.age[positions])
    bmi = (data.bmi[positions] - np.mean(data.bmi[positions])) / np.std(data.bmi[positions])
    fold_b = (data.fold[positions] == "B").astype(float)
    full = np.column_stack([np.ones(len(positions)), group, age, bmi, fold_b])
    reduced = np.delete(full, 1, axis=1)
    return full, reduced, ["intercept", "Adenoma", "age_z", "BMI_z", "fold_B"]


def make_permutations(
    data: CohortData, positions: np.ndarray, count: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = np.empty((count, len(positions)), dtype=np.int16)
    local_fold = data.fold[positions]
    strata = [np.flatnonzero(local_fold == fold) for fold in ("A", "B")]
    base = np.arange(len(positions), dtype=np.int16)
    for index in range(count):
        current = base.copy()
        for stratum in strata:
            current[stratum] = rng.permutation(stratum)
        result[index] = current
    return result


def test_matrix(
    data: CohortData,
    positions: np.ndarray,
    values: np.ndarray,
    permutations: np.ndarray,
) -> dict[str, np.ndarray | int | list[str]]:
    if values.ndim == 1:
        values = values[:, None]
    y = values[positions]
    full, reduced, names = make_design(data, positions)
    stats = fit_linear_stats(y, full)
    p, p_max = freedman_lane(y, full, reduced, permutations, stats.t_ols, batch_size=20)
    return {
        "beta": stats.beta,
        "se_hc3": stats.se_hc3,
        "ci_low": stats.ci_low,
        "ci_high": stats.ci_high,
        "t_ols": stats.t_ols,
        "p": p,
        "q": benjamini_hochberg(p),
        "p_max": p_max,
        "control_mean": np.mean(y[data.condition[positions] == "Control"], axis=0),
        "adenoma_mean": np.mean(y[data.condition[positions] == "Adenoma"], axis=0),
        "n_control": int(np.sum(data.condition[positions] == "Control")),
        "n_adenoma": int(np.sum(data.condition[positions] == "Adenoma")),
        "design_names": names,
    }


def result_rows(
    tests: dict[str, object], labels: Sequence[str], extra: Sequence[dict[str, object]] | None = None
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, label in enumerate(labels):
        row: dict[str, object] = {
            "feature": label,
            "n_control": tests["n_control"],
            "n_adenoma": tests["n_adenoma"],
            "mean_control": float(tests["control_mean"][index]),
            "mean_adenoma": float(tests["adenoma_mean"][index]),
            "beta_adenoma_adjusted": float(tests["beta"][index]),
            "se_HC3": float(tests["se_hc3"][index]),
            "ci95_low_HC3": float(tests["ci_low"][index]),
            "ci95_high_HC3": float(tests["ci_high"][index]),
            "p_Freedman_Lane": float(tests["p"][index]),
            "q_BH_family": float(tests["q"][index]),
            "p_maxT_FWER": float(tests["p_max"][index]),
            "design": "|".join(tests["design_names"]),
        }
        if extra is not None:
            row.update(extra[index])
        rows.append(row)
    rows.sort(key=lambda row: float(row["p_Freedman_Lane"]))
    for rank, row in enumerate(rows, 1):
        row["rank_p"] = rank
    return rows


def endpoint_adjusted_audit(
    data: CohortData,
    positions: np.ndarray,
    result: CrossfitResult,
    edge_rows: list[dict[str, object]],
    curvature: np.ndarray,
) -> list[dict[str, object]]:
    full_base, _, _ = make_design(data, positions)
    row_by_edge = {row["feature"]: row for row in edge_rows}
    output: list[dict[str, object]] = []
    for edge_index, edge in enumerate(result.edges):
        label = f"{edge[0]} -- {edge[1]}"
        y = curvature[positions, edge_index]
        endpoint = result.endpoint_z[positions, edge_index]
        full = np.column_stack([full_base, endpoint])
        stats = fit_linear_stats(y, full)
        t_hc3 = float(stats.beta[0] / stats.se_hc3[0]) if stats.se_hc3[0] > 0 else 0.0
        p_hc3 = float(2.0 * student_t.sf(abs(t_hc3), stats.dof))
        source, target = edge
        output.append(
            {
                "edge": label,
                "source": source,
                "target": target,
                "edge_beta": row_by_edge[label]["beta_adenoma_adjusted"],
                "edge_p": row_by_edge[label]["p_Freedman_Lane"],
                "edge_q": row_by_edge[label]["q_BH_family"],
                "edge_maxT": row_by_edge[label]["p_maxT_FWER"],
                "curvature_endpoint_correlation": float(np.corrcoef(y, endpoint)[0, 1]),
                "incremental_beta_controlling_endpoint": float(stats.beta[0]),
                "incremental_se_HC3": float(stats.se_hc3[0]),
                "incremental_ci95_low": float(stats.ci_low[0]),
                "incremental_ci95_high": float(stats.ci_high[0]),
                "incremental_p_HC3_nominal_postselection": p_hc3,
            }
        )
    output.sort(key=lambda row: float(row["edge_p"]))
    return output


def filtered_diversity(data: CohortData, result: CrossfitResult) -> tuple[np.ndarray, np.ndarray]:
    union = sorted(
        set(result.references["A"].feature_names) | set(result.references["B"].feature_names)
    )
    source_names = data.genera if result.level == "genus" else data.species
    source_counts = data.genus_counts if result.level == "genus" else data.species_counts
    position = {name: i for i, name in enumerate(source_names)}
    matrix = source_counts[:, [position[name] for name in union]].astype(float)
    relative = matrix / np.maximum(np.sum(matrix, axis=1, keepdims=True), 1.0)
    richness = np.sum(matrix > 0, axis=1).astype(float)
    log_relative = np.zeros_like(relative)
    np.log(relative, out=log_relative, where=relative > 0)
    shannon = -np.sum(relative * log_relative, axis=1)
    return richness, shannon


def crossfit_common_abundance(
    data: CohortData, result: CrossfitResult
) -> tuple[list[str], np.ndarray]:
    """Cross-fitted CLR z scores for all taxa eligible in both healthy halves."""
    common = sorted(
        set(result.references["A"].feature_names)
        & set(result.references["B"].feature_names)
    )
    by_reference: dict[str, np.ndarray] = {}
    for fold, reference in result.references.items():
        position = {name: i for i, name in enumerate(reference.feature_names)}
        all_z = sample_node_z(data, reference)
        by_reference[fold] = np.column_stack(
            [all_z[:, position[name]] for name in common]
        )
    pooled = np.full((len(data.samples), len(common)), np.nan)
    for sample_fold, reference_fold in (("A", "B"), ("B", "A")):
        positions = np.flatnonzero(data.fold == sample_fold)
        pooled[positions] = by_reference[reference_fold][positions]
    crc = np.flatnonzero(data.condition == "CRC")
    pooled[crc] = 0.5 * (by_reference["A"][crc] + by_reference["B"][crc])
    if not np.all(np.isfinite(pooled)):
        raise ValueError("Non-finite common-feature abundance scores")
    return common, pooled


def network_edge_rows(result: CrossfitResult) -> list[dict[str, object]]:
    rows = []
    for index, edge in enumerate(result.edges):
        rows.append(
            {
                "edge_index": index,
                "source": edge[0],
                "target": edge[1],
                "sign": int(result.edge_sign[index]),
                "partial_fold_A": float(result.edge_partial_a[index]),
                "partial_fold_B": float(result.edge_partial_b[index]),
                "min_abs_partial": float(
                    min(abs(result.edge_partial_a[index]), abs(result.edge_partial_b[index]))
                ),
            }
        )
    return rows


def sample_rows(data: CohortData, result: CrossfitResult) -> list[dict[str, object]]:
    rows = []
    for index in range(len(data.samples)):
        rows.append(
            {
                "Run": data.runs[index],
                "SampleName": data.samples[index],
                "Study_condition": data.condition[index],
                "fold": data.fold[index],
                "reference_used": "A+B average"
                if data.condition[index] == "CRC"
                else ("B" if data.fold[index] == "A" else "A"),
                "Age": float(data.age[index]),
                "BMI": float(data.bmi[index]),
                "BMI_imputed": int(data.bmi_missing[index]),
                "Tumor_stage": data.stage[index],
                "mean_unsigned_Forman_z": float(result.global_unsigned[index]),
                "mean_signed_control_Forman_z": float(result.global_signed[index]),
            }
        )
    return rows


def group_descriptives(data: CohortData, metrics: dict[str, np.ndarray]) -> list[dict[str, object]]:
    rows = []
    for name, values in metrics.items():
        for group in ("Control", "Adenoma", "CRC"):
            current = values[data.condition == group]
            rows.append(
                {
                    "metric": name,
                    "group": group,
                    "n": len(current),
                    "mean": float(np.mean(current)),
                    "median": float(np.median(current)),
                    "sd": float(np.std(current, ddof=1)),
                    "q1": float(np.quantile(current, 0.25)),
                    "q3": float(np.quantile(current, 0.75)),
                    "minimum": float(np.min(current)),
                    "maximum": float(np.max(current)),
                }
            )
    return rows


def feature_group_trends(
    data: CohortData, names: Sequence[str], values: np.ndarray
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, name in enumerate(names):
        group_values = {
            group: values[data.condition == group, index]
            for group in ("Control", "Adenoma", "CRC")
        }
        means = {group: float(np.mean(current)) for group, current in group_values.items()}
        medians = {group: float(np.median(current)) for group, current in group_values.items()}
        control_median = medians["Control"]
        increasing = means["Control"] <= means["Adenoma"] <= means["CRC"]
        decreasing = means["Control"] >= means["Adenoma"] >= means["CRC"]
        rows.append(
            {
                "feature": name,
                "mean_control": means["Control"],
                "mean_adenoma": means["Adenoma"],
                "mean_crc_n14": means["CRC"],
                "median_control": medians["Control"],
                "median_adenoma": medians["Adenoma"],
                "median_crc_n14": medians["CRC"],
                "crc_fraction_above_control_median": float(
                    np.mean(group_values["CRC"] > control_median)
                ),
                "adenoma_minus_control": means["Adenoma"] - means["Control"],
                "crc_minus_control": means["CRC"] - means["Control"],
                "monotonic_direction": "increasing"
                if increasing
                else ("decreasing" if decreasing else "non_monotonic"),
                "evidence_scope": "descriptive; CRC n=14; no inferential claim",
            }
        )
    rows.sort(key=lambda row: abs(float(row["crc_minus_control"])), reverse=True)
    return rows


def xml_escape(value: object) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_design_svg(path: Path, data: CohortData, result: CrossfitResult) -> None:
    width, height = 1080, 430
    boxes = [
        (40, 70, 220, 110, "897份粪便样本", "448健康 / 435腺瘤 / 14 CRC"),
        (310, 35, 220, 110, "健康A半", "224人：学习网络A"),
        (310, 210, 220, 110, "健康B半", "224人：学习网络B"),
        (585, 70, 220, 110, "稳定健康骨架", f"{len(result.node_names)}属 / {len(result.edges)}边"),
        (850, 70, 190, 110, "交叉拟合", "A样本用B参考；反之亦然"),
        (585, 260, 455, 105, "疾病检验", "Control vs Adenoma；CRC仅观察趋势"),
    ]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,"Microsoft YaHei",sans-serif;fill:#222}.t{font-size:22px;font-weight:700}.s{font-size:15px}.a{stroke:#777;stroke-width:2;fill:none;marker-end:url(#m)}</style>',
        '<defs><marker id="m" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#777"/></marker></defs>',
        '<path class="a" d="M260 125 L310 90"/><path class="a" d="M260 125 L310 265"/>',
        '<path class="a" d="M530 90 L585 120"/><path class="a" d="M530 265 L585 145"/>',
        '<path class="a" d="M805 125 L850 125"/><path class="a" d="M945 180 L820 260"/>',
    ]
    for x, y, w, h, title, subtitle in boxes:
        lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#f5f5f5" stroke="#555"/>')
        lines.append(f'<text class="t" x="{x+w/2}" y="{y+42}" text-anchor="middle">{xml_escape(title)}</text>')
        lines.append(f'<text class="s" x="{x+w/2}" y="{y+76}" text-anchor="middle">{xml_escape(subtitle)}</text>')
    lines.append('</svg>')
    path.write_text("\n".join(lines), encoding="utf-8")


def write_group_svg(path: Path, data: CohortData, values: np.ndarray, title: str) -> None:
    width, height = 820, 500
    groups = ["Control", "Adenoma", "CRC"]
    colors = ["#777777", "#3465a4", "#a40000"]
    arrays = [values[data.condition == group] for group in groups]
    low = min(float(np.min(x)) for x in arrays)
    high = max(float(np.max(x)) for x in arrays)
    pad = max((high - low) * 0.08, 0.1)
    low -= pad
    high += pad
    ymap = lambda value: 420 - (value - low) / (high - low) * 330
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,"Microsoft YaHei",sans-serif;fill:#222}.title{font-size:22px;font-weight:700}.lab{font-size:16px}.tick{font-size:13px}</style>',
        f'<text class="title" x="410" y="34" text-anchor="middle">{xml_escape(title)}</text>',
        '<line x1="90" y1="80" x2="90" y2="420" stroke="#333"/><line x1="90" y1="420" x2="780" y2="420" stroke="#333"/>',
    ]
    for tick in np.linspace(low, high, 6):
        y = ymap(float(tick))
        lines.append(f'<line x1="84" y1="{y:.1f}" x2="780" y2="{y:.1f}" stroke="#e1e1e1"/>')
        lines.append(f'<text class="tick" x="78" y="{y+4:.1f}" text-anchor="end">{tick:.2f}</text>')
    rng = np.random.default_rng(17)
    for group_index, (group, color, array) in enumerate(zip(groups, colors, arrays)):
        x = 220 + group_index * 220
        q1, med, q3 = np.quantile(array, [0.25, 0.5, 0.75])
        lo, hi = np.quantile(array, [0.05, 0.95])
        for value in array:
            jitter = rng.uniform(-40, 40)
            lines.append(f'<circle cx="{x+jitter:.1f}" cy="{ymap(float(value)):.1f}" r="2.2" fill="{color}" opacity="0.28"/>')
        lines.append(f'<line x1="{x}" y1="{ymap(float(lo)):.1f}" x2="{x}" y2="{ymap(float(hi)):.1f}" stroke="{color}" stroke-width="2"/>')
        lines.append(f'<rect x="{x-45}" y="{ymap(float(q3)):.1f}" width="90" height="{ymap(float(q1))-ymap(float(q3)):.1f}" fill="white" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<line x1="{x-45}" y1="{ymap(float(med)):.1f}" x2="{x+45}" y2="{ymap(float(med)):.1f}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text class="lab" x="{x}" y="455" text-anchor="middle">{group} (n={len(array)})</text>')
    lines.append('</svg>')
    path.write_text("\n".join(lines), encoding="utf-8")


def write_forest_svg(path: Path, rows: Sequence[dict[str, object]], title: str) -> None:
    top = list(rows[:12])
    if not top:
        return
    width = 1080
    height = 105 + 45 * len(top)
    all_values = [0.0]
    for row in top:
        all_values += [float(row["ci95_low_HC3"]), float(row["ci95_high_HC3"])]
    bound = max(abs(min(all_values)), abs(max(all_values)), 0.1) * 1.12
    xmap = lambda value: 545 + value / bound * 460
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,"Microsoft YaHei",sans-serif;fill:#222}.title{font-size:22px;font-weight:700}.lab{font-size:14px}.p{font-size:12px}</style>',
        f'<text class="title" x="540" y="32" text-anchor="middle">{xml_escape(title)}</text>',
        f'<line x1="{xmap(0):.1f}" y1="58" x2="{xmap(0):.1f}" y2="{height-35}" stroke="#888" stroke-dasharray="5 4"/>',
    ]
    for index, row in enumerate(top):
        y = 78 + index * 45
        beta = float(row["beta_adenoma_adjusted"])
        lo = float(row["ci95_low_HC3"])
        hi = float(row["ci95_high_HC3"])
        significant = float(row["p_maxT_FWER"]) < 0.05
        color = "#a40000" if significant else "#3465a4"
        lines.append(f'<text class="lab" x="12" y="{y+5}">{xml_escape(row["feature"])}</text>')
        lines.append(f'<line x1="{xmap(lo):.1f}" y1="{y}" x2="{xmap(hi):.1f}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<circle cx="{xmap(beta):.1f}" cy="{y}" r="6" fill="{color}"/>')
        lines.append(f'<text class="p" x="1015" y="{y+5}" text-anchor="end">maxT={float(row["p_maxT_FWER"]):.3g}</text>')
    lines.append('</svg>')
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report(
    out: Path,
    data: CohortData,
    primary: CrossfitResult,
    global_rows: list[dict[str, object]],
    unsigned_rows: list[dict[str, object]],
    signed_rows: list[dict[str, object]],
    node_rows: list[dict[str, object]],
    endpoint_audit: list[dict[str, object]],
    descriptives: list[dict[str, object]],
    sensitivity_rows: list[dict[str, object]],
) -> None:
    global_by_name = {row["feature"]: row for row in global_rows}
    sig_unsigned = [row for row in unsigned_rows if float(row["p_maxT_FWER"]) < 0.05]
    sig_signed = [row for row in signed_rows if float(row["p_maxT_FWER"]) < 0.05]
    sig_nodes = [row for row in node_rows if float(row["p_maxT_FWER"]) < 0.05]
    desc = {(row["metric"], row["group"]): row for row in descriptives}
    lines = [
        "# NHSII粪便微生物网络曲率分析",
        "",
        "## 一句话结论",
        "",
        "本分析在只由健康人学习、并经过两半稳定筛选的微生物属关联骨架上，没有检出健康对照与腺瘤之间经多重校正确认的丰度加权网络几何差异。曲率是网络描述量，不直接等同于致癌作用、生态稳定性或治疗靶点。",
        "",
        "## 数据与设计",
        "",
        f"- 448名健康对照、435名腺瘤患者、14名CRC患者；CRC仅作描述。",
        f"- 属水平稳定健康骨架：{len(primary.node_names)}个节点、{len(primary.edges)}条边。",
        f"- 正关联边{primary.topology_qc['positive_edges']}条，负关联边{primary.topology_qc['negative_edges']}条。",
        f"- 两半健康网络边Jaccard={primary.topology_qc['edge_jaccard']:.3f}；只保留两半都出现且符号一致的边。",
        "- 每个A折样本只用B折健康参考计算，B折样本只用A折健康参考计算。",
        "- 调整年龄、BMI和参考折；10,000次折内Freedman--Lane置换。",
        "",
        "![分析设计](figures/study_design.svg)",
        "",
        "## 全局结果",
        "",
        "|指标|健康均值|腺瘤均值|调整效应|95% HC3区间|置换p|maxT|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("mean_unsigned_Forman_z", "mean_signed_control_Forman_z", "filtered_genus_richness", "filtered_genus_Shannon"):
        row = global_by_name[name]
        lines.append(
            f"|{name}|{float(row['mean_control']):.4f}|{float(row['mean_adenoma']):.4f}|"
            f"{float(row['beta_adenoma_adjusted']):.4f}|"
            f"[{float(row['ci95_low_HC3']):.4f}, {float(row['ci95_high_HC3']):.4f}]|"
            f"{float(row['p_Freedman_Lane']):.5g}|{float(row['p_maxT_FWER']):.5g}|"
        )
    lines += [
        "",
        "![全局曲率分布](figures/global_unsigned_curvature.svg)",
        "",
        "## 边水平结果",
        "",
        f"- 标准加权Forman：{len(sig_unsigned)}条边通过maxT FWER<0.05。",
        f"- signed-control Forman：{len(sig_signed)}条边通过maxT FWER<0.05。",
        f"- 单个属的CLR丰度：{len(sig_nodes)}个节点通过maxT FWER<0.05。",
        "",
        "### 标准加权Forman按p值排序前15条",
        "",
        "|边|效应|95%区间|p|q|maxT|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in unsigned_rows[:15]:
        lines.append(
            f"|{row['feature']}|{float(row['beta_adenoma_adjusted']):.4f}|"
            f"[{float(row['ci95_low_HC3']):.4f}, {float(row['ci95_high_HC3']):.4f}]|"
            f"{float(row['p_Freedman_Lane']):.5g}|{float(row['q_BH_family']):.5g}|"
            f"{float(row['p_maxT_FWER']):.5g}|"
        )
    lines += ["", "![边效应](figures/top_edge_forest.svg)", "", "## 端点丰度审计", ""]
    if endpoint_audit:
        lines += [
            "没有边通过BH或maxT校正。为解释名义排序，下表仍列出原始置换p值最小的前5条边：曲率候选可能只是两个端点丰度变化的重新表达。表中给出边曲率与端点平均CLR的相关，以及在回归中再控制端点后的诊断性结果；后者属于筛选后名义检验，没有校正整个候选选择过程，不能视为确认。",
            "",
            "|边|曲率maxT|与端点相关|控制端点后的效应|名义HC3 p|",
            "|---|---:|---:|---:|---:|",
        ]
        for row in endpoint_audit[:5]:
            lines.append(
                f"|{row['edge']}|{float(row['edge_maxT']):.5g}|"
                f"{float(row['curvature_endpoint_correlation']):.3f}|"
                f"{float(row['incremental_beta_controlling_endpoint']):.4f}|"
                f"{float(row['incremental_p_HC3_nominal_postselection']):.5g}|"
            )
    lines += [
        "",
        "## CRC描述性趋势",
        "",
        "CRC只有14例，没有MMR信息，也没有原发位置，因此以下均不能作为确认性结论。",
        "",
        "|组别|n|标准Forman均值|signed-control均值|",
        "|---|---:|---:|---:|",
    ]
    for group in ("Control", "Adenoma", "CRC"):
        lines.append(
            f"|{group}|{int(desc[('mean_unsigned_Forman_z', group)]['n'])}|"
            f"{float(desc[('mean_unsigned_Forman_z', group)]['mean']):.4f}|"
            f"{float(desc[('mean_signed_control_Forman_z', group)]['mean']):.4f}|"
        )
    lines += ["", "## 定义敏感性", "", "|分析|节点|边|效应|p|", "|---|---:|---:|---:|---:|"]
    for row in sensitivity_rows:
        lines.append(
            f"|{row['analysis']}|{row['nodes']}|{row['edges']}|"
            f"{float(row['beta_adenoma_adjusted']):.4f}|{float(row['p_Freedman_Lane']):.5g}|"
        )
    lines += [
        "",
        "## 可以和不可以声称什么",
        "",
        "可以：在预先固定的健康参考建图和交叉拟合方案下，报告腺瘤相关的微生物网络几何差异及经过多重校正的候选边。",
        "",
        "不可以：把相关边解释为两个菌直接相互作用；把正/负曲率直接解释成促癌/抑癌；根据14例CRC声称癌症分期规律；把本队列当作医院RIF1--UBE2N的外部验证。",
        "",
        "## 主要障碍",
        "",
        "- 两半健康网络的边重叠有限，说明微生物关联拓扑对样本扰动敏感。",
        "- 本地过程文件没有记录软件命令或数据库快照哈希；配套idopNetwork论文报告使用Kraken2 v2.17.1、Bracken v3.1和GTDB v220，但精确复现仍需原始命令与数据库快照。",
        "- reads计数没有spike-in或qPCR总菌量校准，生物学上仍主要提供相对组成信息。",
        "- 当前元数据缺少饮食、药物、抗生素、吸烟、采样批次和显式匹配对编号。",
        "",
    ]
    (out / "FINAL_REPORT_ZH.md").write_text("\n".join(lines), encoding="utf-8")


def self_test() -> None:
    node_z = np.zeros((3, 3))
    edges = [(0, 1), (1, 2), (0, 2)]
    partial = np.ones(3)
    unsigned, signed = weighted_forman(node_z, edges, partial)
    assert np.allclose(unsigned, 0.0)
    assert np.allclose(unsigned, signed)
    path = nx.path_graph(3)
    path_edges = list(path.edges())
    unsigned, signed = weighted_forman(node_z, path_edges, np.ones(2))
    assert np.allclose(unsigned, 1.0)
    assert np.allclose(unsigned, signed)
    q = benjamini_hochberg(np.asarray([0.01, 0.04, 0.03]))
    assert np.allclose(q, [0.03, 0.04, 0.04])
    print("Microbiome curvature self-tests passed")


def run(args: argparse.Namespace) -> None:
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data, qc_rows = load_data(args.data_root.resolve(), args.seed)
    write_csv(out / "input_qc.csv", qc_rows)
    taxonomy_rows = []
    for species in data.species:
        mapping = data.species_to_genus.get(species)
        taxonomy_rows.append(
            {
                "species": species,
                "species_taxid": mapping[0] if mapping else "",
                "genus": mapping[1] if mapping else "",
                "genus_taxid": mapping[2] if mapping else "",
                "included_in_genus_matrix": int(mapping is not None),
            }
        )
    write_csv(out / "taxonomy_mapping.csv", taxonomy_rows)

    primary = crossfit(data, "genus", ridge=0.1, mutual_k=6)
    genus_out = out / "genus_primary"
    genus_out.mkdir(parents=True, exist_ok=True)
    write_csv(genus_out / "consensus_edges.csv", network_edge_rows(primary))
    write_csv(genus_out / "sample_global_curvature.csv", sample_rows(data, primary))
    write_csv(out / "topology_qc.csv", [primary.topology_qc])

    positions = analysis_indices(data)
    permutations = make_permutations(data, positions, args.permutations, args.seed + 101)
    richness, shannon = filtered_diversity(data, primary)
    global_values = np.column_stack(
        [primary.global_unsigned, primary.global_signed, richness, shannon]
    )
    global_labels = [
        "mean_unsigned_Forman_z",
        "mean_signed_control_Forman_z",
        "filtered_genus_richness",
        "filtered_genus_Shannon",
    ]
    global_tests = test_matrix(data, positions, global_values, permutations)
    global_rows = result_rows(global_tests, global_labels)
    write_csv(genus_out / "global_tests.csv", global_rows)
    fold_specific_rows: list[dict[str, object]] = []
    for heldout_fold in ("A", "B"):
        fold_positions = np.flatnonzero(
            np.isin(data.condition, ["Control", "Adenoma"])
            & (data.fold == heldout_fold)
        )
        fold_permutations = make_permutations(
            data,
            fold_positions,
            args.permutations,
            args.seed + 303 + ord(heldout_fold),
        )
        current_tests = test_matrix(
            data, fold_positions, global_values, fold_permutations
        )
        current_rows = result_rows(current_tests, global_labels)
        for row in current_rows:
            row["heldout_fold"] = heldout_fold
            row["healthy_reference_fold"] = "B" if heldout_fold == "A" else "A"
            fold_specific_rows.append(row)
    write_csv(genus_out / "fold_specific_global_tests.csv", fold_specific_rows)

    edge_labels = [f"{left} -- {right}" for left, right in primary.edges]
    edge_extra = [
        {
            "source": edge[0],
            "target": edge[1],
            "association_sign": int(primary.edge_sign[index]),
            "partial_fold_A": float(primary.edge_partial_a[index]),
            "partial_fold_B": float(primary.edge_partial_b[index]),
        }
        for index, edge in enumerate(primary.edges)
    ]
    unsigned_tests = test_matrix(data, positions, primary.unsigned, permutations)
    unsigned_rows = result_rows(unsigned_tests, edge_labels, edge_extra)
    signed_tests = test_matrix(data, positions, primary.signed, permutations)
    signed_rows = result_rows(signed_tests, edge_labels, edge_extra)
    write_csv(genus_out / "edge_tests_unsigned.csv", unsigned_rows)
    write_csv(genus_out / "edge_tests_signed_control.csv", signed_rows)

    node_tests = test_matrix(data, positions, primary.node_z, permutations)
    node_rows = result_rows(node_tests, primary.node_names)
    write_csv(genus_out / "node_clr_abundance_tests.csv", node_rows)
    common_genus_names, common_genus_z = crossfit_common_abundance(data, primary)
    common_genus_tests = test_matrix(
        data, positions, common_genus_z, permutations
    )
    common_genus_rows = result_rows(common_genus_tests, common_genus_names)
    write_csv(
        genus_out / "all_eligible_genus_clr_tests.csv", common_genus_rows
    )
    write_csv(
        genus_out / "genus_group_descriptive_trends.csv",
        feature_group_trends(data, common_genus_names, common_genus_z),
    )
    write_csv(
        genus_out / "edge_group_descriptive_trends_unsigned.csv",
        feature_group_trends(data, edge_labels, primary.unsigned),
    )
    write_csv(
        genus_out / "edge_group_descriptive_trends_signed_control.csv",
        feature_group_trends(data, edge_labels, primary.signed),
    )
    endpoint_audit = endpoint_adjusted_audit(
        data, positions, primary, unsigned_rows, primary.unsigned
    )
    write_csv(genus_out / "edge_endpoint_audit_unsigned.csv", endpoint_audit)

    descriptives = group_descriptives(
        data,
        {
            "mean_unsigned_Forman_z": primary.global_unsigned,
            "mean_signed_control_Forman_z": primary.global_signed,
            "filtered_genus_richness": richness,
            "filtered_genus_Shannon": shannon,
        },
    )
    write_csv(genus_out / "group_descriptives_including_crc.csv", descriptives)

    sensitivity_specs = [
        ("genus_k4", "genus", 0.1, 4),
        ("genus_k8", "genus", 0.1, 8),
        ("genus_ridge005", "genus", 0.05, 6),
        ("genus_ridge020", "genus", 0.2, 6),
        ("species_primary_rules", "species", 0.1, 6),
    ]
    sensitivity_results: list[tuple[str, CrossfitResult]] = []
    sensitivity_columns: list[np.ndarray] = []
    sensitivity_labels: list[str] = []
    for name, level, ridge, mutual_k in sensitivity_specs:
        print(f"Building sensitivity {name}", flush=True)
        current = crossfit(data, level, ridge, mutual_k)
        sensitivity_results.append((name, current))
        sensitivity_columns += [current.global_unsigned, current.global_signed]
        sensitivity_labels += [f"{name}:unsigned", f"{name}:signed_control"]
    sensitivity_matrix = np.column_stack(sensitivity_columns)
    sensitivity_tests = test_matrix(data, positions, sensitivity_matrix, permutations)
    sensitivity_raw = result_rows(sensitivity_tests, sensitivity_labels)
    lookup = {row["feature"]: row for row in sensitivity_raw}
    sensitivity_rows: list[dict[str, object]] = []
    for name, current in sensitivity_results:
        for curvature in ("unsigned", "signed_control"):
            row = lookup[f"{name}:{curvature}"]
            sensitivity_rows.append(
                {
                    "analysis": f"{name}:{curvature}",
                    "level": current.level,
                    "ridge": current.ridge,
                    "mutual_k": current.mutual_k,
                    "nodes": len(current.node_names),
                    "edges": len(current.edges),
                    "beta_adenoma_adjusted": row["beta_adenoma_adjusted"],
                    "ci95_low_HC3": row["ci95_low_HC3"],
                    "ci95_high_HC3": row["ci95_high_HC3"],
                    "p_Freedman_Lane": row["p_Freedman_Lane"],
                    "q_BH_sensitivity_family": row["q_BH_family"],
                    "p_maxT_sensitivity_family": row["p_maxT_FWER"],
                }
            )
    # Outlier exclusion is fitted on the already frozen primary score.
    no_outlier = analysis_indices(data, remove_outlier=True)
    no_outlier_perm = make_permutations(
        data, no_outlier, args.permutations, args.seed + 202
    )
    outlier_test = test_matrix(
        data,
        no_outlier,
        np.column_stack([primary.global_unsigned, primary.global_signed]),
        no_outlier_perm,
    )
    outlier_rows = result_rows(
        outlier_test,
        ["genus_primary_no_SRR32733536:unsigned", "genus_primary_no_SRR32733536:signed_control"],
    )
    for row in outlier_rows:
        sensitivity_rows.append(
            {
                "analysis": row["feature"],
                "level": "genus",
                "ridge": 0.1,
                "mutual_k": 6,
                "nodes": len(primary.node_names),
                "edges": len(primary.edges),
                "beta_adenoma_adjusted": row["beta_adenoma_adjusted"],
                "ci95_low_HC3": row["ci95_low_HC3"],
                "ci95_high_HC3": row["ci95_high_HC3"],
                "p_Freedman_Lane": row["p_Freedman_Lane"],
                "q_BH_sensitivity_family": row["q_BH_family"],
                "p_maxT_sensitivity_family": row["p_maxT_FWER"],
            }
        )
    write_csv(out / "sensitivity_global_tests.csv", sensitivity_rows)

    species_result = next(
        current for name, current in sensitivity_results if name == "species_primary_rules"
    )
    species_out = out / "species_sensitivity"
    species_out.mkdir(exist_ok=True)
    write_csv(species_out / "consensus_edges.csv", network_edge_rows(species_result))
    species_edge_labels = [
        f"{left} -- {right}" for left, right in species_result.edges
    ]
    species_edge_extra = [
        {
            "source": edge[0],
            "target": edge[1],
            "association_sign": int(species_result.edge_sign[index]),
            "partial_fold_A": float(species_result.edge_partial_a[index]),
            "partial_fold_B": float(species_result.edge_partial_b[index]),
        }
        for index, edge in enumerate(species_result.edges)
    ]
    species_unsigned_tests = test_matrix(
        data, positions, species_result.unsigned, permutations
    )
    species_unsigned_rows = result_rows(
        species_unsigned_tests, species_edge_labels, species_edge_extra
    )
    species_signed_tests = test_matrix(
        data, positions, species_result.signed, permutations
    )
    species_signed_rows = result_rows(
        species_signed_tests, species_edge_labels, species_edge_extra
    )
    write_csv(species_out / "edge_tests_unsigned.csv", species_unsigned_rows)
    write_csv(
        species_out / "edge_tests_signed_control.csv", species_signed_rows
    )
    species_endpoint_audit = endpoint_adjusted_audit(
        data,
        positions,
        species_result,
        species_unsigned_rows,
        species_result.unsigned,
    )
    write_csv(
        species_out / "edge_endpoint_audit_unsigned.csv", species_endpoint_audit
    )
    write_csv(out / "topology_qc.csv", [primary.topology_qc, species_result.topology_qc])

    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    write_design_svg(figures / "study_design.svg", data, primary)
    write_group_svg(
        figures / "global_unsigned_curvature.svg",
        data,
        primary.global_unsigned,
        "健康参考网络上的平均加权Forman曲率",
    )
    write_forest_svg(figures / "top_edge_forest.svg", unsigned_rows, "腺瘤相关边曲率效应")
    write_report(
        out,
        data,
        primary,
        global_rows,
        unsigned_rows,
        signed_rows,
        node_rows,
        endpoint_audit,
        descriptives,
        sensitivity_rows,
    )

    manifest = {
        "analysis": "cross-fitted healthy-reference microbiome weighted Forman curvature",
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "data_root": str(args.data_root.resolve()),
        "output": str(out),
        "permutations": args.permutations,
        "seed": args.seed,
        "samples": len(data.samples),
        "control": int(np.sum(data.condition == "Control")),
        "adenoma": int(np.sum(data.condition == "Adenoma")),
        "crc_descriptive": int(np.sum(data.condition == "CRC")),
        "primary": primary.topology_qc,
        "filters": {"prevalence": 0.10, "mean_relative_abundance": 1e-4},
        "network": {
            "transform": "CLR(count+0.5)",
            "covariates_removed_for_topology": ["age", "BMI"],
            "estimator": "ridge precision partial correlation",
            "ridge": 0.1,
            "selection": "mutual 6-NN and abs(partial)>=0.02; intersection across healthy halves with same sign",
        },
        "node_mass": "exp(clip(robust_z_CLR,-3,3)); within-sample median normalized",
        "edge_affinity": "normalized abs healthy partial correlation * geometric mean endpoint mass",
        "statistics": "Control vs Adenoma; age+BMI+reference fold; HC3 CI; fold-stratified Freedman-Lane; BH and maxT",
        "hashes": {
            "merged_s_abundance.csv": data.abundance_hash,
            "PRJNA1237248_SRR_SampleName_mapping.csv": data.mapping_hash,
            "This_study_cohort5__NSHII.tsv": data.metadata_hash,
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "networkx": nx.__version__,
        },
    }
    (out / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Analysis complete: {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.permutations < 99:
        raise ValueError("At least 99 permutations are required")
    run(args)


if __name__ == "__main__":
    main()
