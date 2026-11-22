#!/usr/bin/env python
"""Metabolome and 16S extension analysis for the hospital CRC workbook.

This script keeps the extension separate from the primary Reactome/RIF1 result.
It uses labels only for testing, not for graph construction.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from curvature_pilot import (  # noqa: E402
    MinimalXlsxReader,
    analyze_distance_graph,
    augment_metadata,
    bh_adjust,
    build_pair_differences,
    freedman_lane_tumor_mmr,
    graph_edges,
    integrate_distances,
    median_scale_distance,
    preprocess_16s,
    preprocess_intensity,
    run_group_tests,
    write_csv,
)


def canonical_sample_order(metadata: list[dict[str, str]]) -> list[str]:
    return [record["Sample"] for record in metadata]


def resolve_modality_ids(
    source_ids: list[str], metadata: list[dict[str, str]], id_column: str
) -> list[str]:
    """Map assay-specific IDs back to canonical Sample IDs when possible."""
    lookup = {}
    for record in metadata:
        lookup[record["Sample"]] = record["Sample"]
        assay_id = record.get(id_column, "")
        if assay_id:
            lookup[assay_id] = record["Sample"]
    return [lookup.get(sample_id, sample_id) for sample_id in source_ids]


def reindex_feature_matrix(
    sample_ids: list[str],
    matrix: np.ndarray,
    target_ids: list[str],
) -> tuple[np.ndarray, list[str]]:
    lookup = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    positions = [lookup[sample_id] for sample_id in target_ids if sample_id in lookup]
    kept_ids = [sample_ids[index] for index in positions]
    aligned = matrix[:, positions]
    return aligned, kept_ids


def log2_impute_feature_matrix(matrix: np.ndarray) -> np.ndarray:
    values = matrix.astype(float)
    values[~np.isfinite(values) | (values <= 0)] = np.nan
    transformed = np.log2(values)
    medians = np.nanmedian(transformed, axis=1)
    rows, cols = np.where(~np.isfinite(transformed))
    transformed[rows, cols] = medians[rows]
    return transformed


def complete_pair_indices(
    metadata: list[dict[str, str]], available_ids: set[str]
) -> list[tuple[str, int, int, str, str, str]]:
    by_patient: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    for index, record in enumerate(metadata):
        if record["Sample"] in available_ids:
            by_patient[record["PatientID_inferred"]].append((index, record))
    pairs = []
    for patient, rows in sorted(by_patient.items()):
        if len(rows) != 2:
            continue
        records = [record for _, record in rows]
        if {record["SampleType"] for record in records} != {"T", "N"}:
            continue
        if len({record["MMR"] for record in records}) != 1:
            continue
        tumor_index = next(index for index, record in rows if record["SampleType"] == "T")
        normal_index = next(index for index, record in rows if record["SampleType"] == "N")
        mmr = records[0]["MMR"]
        cohort = records[0]["CohortPrefix"]
        stage = next(record["Tstage"] for record in records if record["SampleType"] == "T")
        pairs.append((patient, tumor_index, normal_index, mmr, cohort, stage))
    return pairs


def permutation_one_sample(
    values: np.ndarray, permutations: int, rng: np.random.Generator
) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return math.nan, math.nan
    observed = float(np.mean(values))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(permutations, values.size))
    stats = np.mean(signs * values[None, :], axis=1)
    p_value = (np.sum(np.abs(stats) >= abs(observed) - 1e-15) + 1.0) / (
        permutations + 1.0
    )
    return observed, float(p_value)


def permutation_two_group_stratified(
    values: np.ndarray,
    groups: np.ndarray,
    strata: list[str],
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    finite = np.isfinite(values)
    values = values[finite]
    groups = groups[finite].copy()
    strata_array = np.asarray(strata, dtype=object)[finite]
    if np.sum(groups) == 0 or np.sum(~groups) == 0:
        return math.nan, math.nan
    observed = float(np.mean(values[groups]) - np.mean(values[~groups]))
    exceedances = 0
    for _ in range(permutations):
        permuted = groups.copy()
        for stratum in np.unique(strata_array):
            positions = np.flatnonzero(strata_array == stratum)
            permuted[positions] = rng.permutation(permuted[positions])
        stat = float(np.mean(values[permuted]) - np.mean(values[~permuted]))
        exceedances += abs(stat) >= abs(observed) - 1e-15
    return observed, (exceedances + 1.0) / (permutations + 1.0)


def metabolite_feature_tests(
    labels: list[tuple[str, ...]],
    matrix: np.ndarray,
    sample_ids: list[str],
    metadata: list[dict[str, str]],
    permutations: int,
    rng: np.random.Generator,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    target_ids = canonical_sample_order(metadata)
    aligned, kept_ids = reindex_feature_matrix(sample_ids, matrix, target_ids)
    kept_lookup = {sample_id: i for i, sample_id in enumerate(kept_ids)}
    available = set(kept_ids)
    pairs = complete_pair_indices(metadata, available)
    transformed = log2_impute_feature_matrix(aligned)
    meta_pos = {record["Sample"]: i for i, record in enumerate(metadata)}
    sample_to_aligned = {
        sample_id: kept_lookup[sample_id]
        for sample_id in kept_ids
    }
    tumor_cols = []
    normal_cols = []
    is_dmmr = []
    cohorts = []
    patient_ids = []
    for patient, tumor_meta, normal_meta, mmr, cohort, _stage in pairs:
        tumor_sample = metadata[tumor_meta]["Sample"]
        normal_sample = metadata[normal_meta]["Sample"]
        tumor_cols.append(sample_to_aligned[tumor_sample])
        normal_cols.append(sample_to_aligned[normal_sample])
        is_dmmr.append(mmr == "dMMR")
        cohorts.append(cohort)
        patient_ids.append(patient)
    tumor_cols_arr = np.asarray(tumor_cols)
    normal_cols_arr = np.asarray(normal_cols)
    diff = transformed[:, tumor_cols_arr] - transformed[:, normal_cols_arr]
    is_dmmr_arr = np.asarray(is_dmmr, dtype=bool)
    rows = []
    for idx, label in enumerate(labels):
        name = label[0] if label else f"metabolite_{idx + 1}"
        mean_all, p_all = permutation_one_sample(diff[idx], permutations, rng)
        mean_dmmr, p_dmmr = permutation_one_sample(
            diff[idx, is_dmmr_arr], permutations, rng
        )
        mean_pmmr, p_pmmr = permutation_one_sample(
            diff[idx, ~is_dmmr_arr], permutations, rng
        )
        interaction, p_interaction = permutation_two_group_stratified(
            diff[idx], is_dmmr_arr, cohorts, permutations, rng
        )
        rows.append(
            {
                "metabolite": name,
                "mean_log2_T_minus_N_all": mean_all,
                "p_T_minus_N_all": p_all,
                "mean_log2_T_minus_N_dMMR": mean_dmmr,
                "p_T_minus_N_dMMR": p_dmmr,
                "mean_log2_T_minus_N_pMMR": mean_pmmr,
                "p_T_minus_N_pMMR": p_pmmr,
                "interaction_dMMR_minus_pMMR": interaction,
                "p_interaction": p_interaction,
                "n_pairs": len(pairs),
                "n_dMMR": int(np.sum(is_dmmr_arr)),
                "n_pMMR": int(np.sum(~is_dmmr_arr)),
            }
        )
    for column in ("p_T_minus_N_all", "p_T_minus_N_dMMR", "p_T_minus_N_pMMR", "p_interaction"):
        q_values = bh_adjust([float(row[column]) for row in rows])
        for row, q_value in zip(rows, q_values, strict=True):
            row["q_" + column[2:]] = q_value
    top = sorted(
        rows,
        key=lambda row: (
            float(row["q_interaction"])
            if np.isfinite(float(row["q_interaction"]))
            else 999.0
        ),
    )[:30]
    return rows, top


def write_summary(
    out_dir: Path,
    qc_rows: list[dict[str, object]],
    graph_rows: list[dict[str, object]],
    group_rows: list[dict[str, object]],
    covariate_rows: list[dict[str, object]],
    top_metabolites: list[dict[str, object]],
) -> None:
    sig_group = [
        row for row in group_rows if float(row["q_value_BH_extension_tests"]) < 0.05
    ]
    sig_met = [
        row for row in top_metabolites if float(row["q_interaction"]) < 0.05
    ]
    lines = [
        "# Metabolome and 16S extension audit",
        "",
        "Evidence level: exploratory extension. The primary Reactome RIF1-UBE2N result is not redefined here.",
        "",
        "## What was added",
        "",
        "- Hospital workbook sheet `metabolism`: metabolite intensities.",
        "- Hospital workbook sheet `16S`: microbial abundance table aggregated to genus-like taxa.",
        "- Graph construction used sample distances only; MMR, N/T and E/L labels were used after graph construction for testing.",
        "",
        "## Modality preprocessing",
        "",
        "| modality | input features | selected features | samples | transform |",
        "|---|---:|---:|---:|---|",
    ]
    for row in qc_rows:
        lines.append(
            "| {modality} | {features_input} | {features_selected} | {samples} | {transform} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Sample graph curvature",
            "",
            "| modality | nodes | edges | mean ORC | mean augmented Forman | MMR homophily |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in graph_rows:
        lines.append(
            "| {modality} | {nodes} | {edges} | {mean_orc:.6g} | {mean_forman:.6g} | {mmr_homophily:.6g} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Curvature group tests",
            "",
            f"- Number of BH-significant extension tests: {len(sig_group)}.",
            "- These tests ask whether the sample-graph geometry differs by MMR or by paired tumor-normal status in the added modalities.",
            "",
            "## Top metabolite MMR-interaction candidates",
            "",
            "| metabolite | interaction log2(T/N) dMMR-pMMR | p | BH q |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in top_metabolites[:10]:
        lines.append(
            "| {metabolite} | {interaction_dMMR_minus_pMMR:.6g} | {p_interaction:.4g} | {q_interaction:.4g} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If no metabolite interaction survives BH correction, the metabolome should be described as supportive/exploratory rather than a second confirmed mechanism.",
            "- If metabolite candidates survive correction, they can be used to ask whether DNA repair/MMR-related geometry is accompanied by metabolic remodeling.",
            "- Metabolites do not directly prove RIF1-UBE2N biology; they can strengthen the paper by showing whether the hospital cohort contains a broader multi-modal phenotype.",
            "",
            "## Files",
            "",
            "- `data_audit.csv`: coverage and preprocessing details.",
            "- `graph_qc.csv`: graph size and homophily checks.",
            "- `curvature_group_tests.csv`: MMR and paired N/T curvature tests.",
            "- `metabolite_feature_tests.csv`: all metabolite-level paired tests.",
            "- `top_metabolite_interactions.csv`: top MMR-specific metabolite shifts.",
        ]
    )
    (out_dir / "extension_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def graph_summary(result, metadata: list[dict[str, str]], modality: str) -> dict[str, object]:
    edges = graph_edges(result.adjacency)
    valid = result.valid_global_indices
    same_mmr = 0
    for u, v in edges:
        ru = metadata[int(valid[u])]
        rv = metadata[int(valid[v])]
        same_mmr += ru["MMR"] == rv["MMR"]
    return {
        "modality": modality,
        "nodes": int(valid.size),
        "edges": int(len(edges)),
        "mean_orc": float(np.nanmean(result.orc_node_global)),
        "mean_forman": float(np.nanmean(result.afr_node_global)),
        "mmr_homophily": float(same_mmr / len(edges)) if edges else math.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("SampleID_Group.xlsx"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("metabolome_microbiome_extension"),
    )
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=20260901)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    with MinimalXlsxReader(args.input) as reader:
        metadata = reader.read_metadata()
        augment_metadata(metadata)
        canonical_ids = canonical_sample_order(metadata)
        met_ids, met_labels, met_matrix = reader.read_numeric_matrix("metabolism", 1)
        s16_ids, s16_taxa, s16_matrix = reader.read_numeric_matrix("16S", 7)
    met_ids = resolve_modality_ids(met_ids, metadata, "Metabolome_ID")
    s16_ids = resolve_modality_ids(s16_ids, metadata, "16S_ID")

    met_pre = preprocess_intensity(
        met_matrix, "Metabolome", maximum_features=2025, minimum_fraction=0.70
    )
    s16_pre = preprocess_16s(s16_taxa, s16_matrix)

    modality_distances = {}
    qc_rows = []
    for modality, ids, pre in (
        ("Metabolome", met_ids, met_pre),
        ("16S", s16_ids, s16_pre),
    ):
        scaled, scale = median_scale_distance(pre.distance)
        modality_distances[modality] = (scaled, ids)
        qc = dict(pre.qc)
        qc["distance_median_scale"] = scale
        qc_rows.append(qc)
    write_csv(args.out / "data_audit.csv", qc_rows)

    full_distances = []
    for modality, (distance, ids) in modality_distances.items():
        target_lookup = {sample_id: index for index, sample_id in enumerate(canonical_ids)}
        full = np.full((len(canonical_ids), len(canonical_ids)), np.nan)
        positions = [target_lookup[sample_id] for sample_id in ids if sample_id in target_lookup]
        source_positions = [i for i, sample_id in enumerate(ids) if sample_id in target_lookup]
        full[np.ix_(positions, positions)] = distance[np.ix_(source_positions, source_positions)]
        np.fill_diagonal(full, 0.0)
        full_distances.append(full)
        modality_distances[modality] = (full, canonical_ids)
    integrated = integrate_distances(full_distances)
    modality_distances["Metabolome_16S_integrated"] = (integrated, canonical_ids)

    graph_rows = []
    sample_rows = []
    group_rows = []
    covariate_rows = []
    for modality, (distance, _ids) in modality_distances.items():
        result = analyze_distance_graph(distance, args.k, modality)
        graph_rows.append(graph_summary(result, metadata, modality))
        for index, record in enumerate(metadata):
            sample_rows.append(
                {
                    "modality": modality,
                    "Sample": record["Sample"],
                    "PatientID_inferred": record["PatientID_inferred"],
                    "MMR": record["MMR"],
                    "Tstage": record["Tstage"],
                    "SampleType": record["SampleType"],
                    "CohortPrefix": record["CohortPrefix"],
                    "degree": result.degree_global[index],
                    "orc_alpha_0_5": result.orc_node_global[index],
                    "augmented_forman": result.afr_node_global[index],
                }
            )
        for curvature, values in (
            ("ORC alpha=0.5", result.orc_node_global),
            ("augmented Forman", result.afr_node_global),
        ):
            group_rows.extend(
                run_group_tests(values, metadata, modality, curvature, args.permutations, rng)
            )
            effect, p_value, n_tumor = freedman_lane_tumor_mmr(
                values, metadata, args.permutations, rng
            )
            covariate_rows.append(
                {
                    "modality": modality,
                    "curvature": curvature,
                    "comparison": "tumor dMMR coefficient adjusted for E/L cohort and T stage",
                    "adjusted_effect": effect,
                    "p_value": p_value,
                    "n_tumor": n_tumor,
                }
            )
    q_values = bh_adjust([float(row["p_value"]) for row in group_rows])
    for row, q_value in zip(group_rows, q_values, strict=True):
        row["q_value_BH_extension_tests"] = q_value
        row["permutations"] = args.permutations
        row["seed"] = args.seed
    cov_q = bh_adjust([float(row["p_value"]) for row in covariate_rows])
    for row, q_value in zip(covariate_rows, cov_q, strict=True):
        row["q_value_BH_covariate_tests"] = q_value
        row["permutations"] = args.permutations
        row["seed"] = args.seed
    write_csv(args.out / "graph_qc.csv", graph_rows)
    write_csv(args.out / "sample_curvature.csv", sample_rows)
    write_csv(args.out / "curvature_group_tests.csv", group_rows)
    write_csv(args.out / "curvature_covariate_tests.csv", covariate_rows)

    metabolite_rows, top_metabolites = metabolite_feature_tests(
        met_labels, met_matrix, met_ids, metadata, args.permutations, rng
    )
    write_csv(args.out / "metabolite_feature_tests.csv", metabolite_rows)
    write_csv(args.out / "top_metabolite_interactions.csv", top_metabolites)
    write_summary(args.out, qc_rows, graph_rows, group_rows, covariate_rows, top_metabolites)
    print(f"Extension complete: {args.out}", flush=True)


if __name__ == "__main__":
    main()
