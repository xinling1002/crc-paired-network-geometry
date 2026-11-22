#!/usr/bin/env python
"""Strict same-patient host--microbiome and metabolite bridge audit.

The host endpoint is frozen to the Reactome 2-hop integrated ORCO alpha=0
RIF1--UBE2N paired change.  Microbial inputs come from the hospital 16S
analysis on the fixed NJC19 topology.  This script tests association, not
causal mediation.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from curvature_pilot import MinimalXlsxReader, augment_metadata  # noqa: E402
from hospital_16s_external_njc19_orc import (  # noqa: E402
    DEFAULT_XLSX,
    SEED,
    sha256,
    write_csv,
)
from patient_level_curvature import benjamini_hochberg, fit_linear_stats  # noqa: E402


PERMUTATIONS = 10_000
PROTOCOL = ROOT / "notes" / "hospital_16s_network_curvature_protocol.md"
EXTERNAL = ROOT / "results" / "hospital_16s_network_curvature" / "external_njc19" / "genus_primary"
HOST = ROOT / "results" / "patient_level_curvature" / "integrated_orco_a0" / "patient_edge_curvature.csv.gz"
DEFAULT_OUTPUT = ROOT / "results" / "hospital_16s_network_curvature" / "host_microbe_bridge"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def host_endpoint(path: Path) -> tuple[list[str], np.ndarray]:
    rows: list[dict[str, str]] = []
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if {row["gene_u"], row["gene_v"]} == {"RIF1", "UBE2N"}:
                rows.append(row)
    if len(rows) != 62 or len({row["PatientID"] for row in rows}) != 62:
        raise AssertionError(f"Expected 62 unique RIF1--UBE2N patient rows, found {len(rows)}")
    rows.sort(key=lambda row: row["PatientID"])
    return [row["PatientID"] for row in rows], np.asarray(
        [float(row["delta_T_minus_N"]) for row in rows], dtype=float
    )


def patient_metadata() -> dict[str, dict[str, str]]:
    rows = read_csv(EXTERNAL / "orco_alpha0" / "patient_global_curvature.csv")
    return {row["PatientID"]: row for row in rows}


def covariate_design(
    patient_ids: Sequence[str], metadata: dict[str, dict[str, str]]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    records = [metadata[patient] for patient in patient_ids]
    mmr = np.asarray([row["MMR"] == "dMMR" for row in records], dtype=float)
    onset = np.asarray([row["Onset"] == "EO" for row in records], dtype=float)
    stages = [row["Tstage"] for row in records]
    stage_levels = sorted(set(stages))
    fold_b = np.asarray([row["reference_fold"] == "B" for row in records], dtype=float)
    columns = [np.ones(len(records)), mmr, onset]
    names = ["intercept", "dMMR", "EO"]
    for level in stage_levels[1:]:
        columns.append(np.asarray([stage == level for stage in stages], dtype=float))
        names.append(f"Tstage_{level}")
    columns.append(fold_b)
    names.append("reference_fold_B")
    design = np.column_stack(columns)
    strata = onset * 2 + fold_b
    return design, strata, names


def stratified_permutations(strata: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.arange(len(strata), dtype=np.int16)
    groups = [np.flatnonzero(strata == value) for value in sorted(set(strata))]
    output = np.empty((count, len(strata)), dtype=np.int16)
    for i in range(count):
        current = base.copy()
        for positions in groups:
            current[positions] = rng.permutation(positions)
        output[i] = current
    return output


def association_family(
    response: np.ndarray,
    features: np.ndarray,
    covariates: np.ndarray,
    permutations: np.ndarray,
) -> dict[str, np.ndarray]:
    """Covariate-adjusted partial correlation with Freedman--Lane maxT."""
    if features.ndim == 1:
        features = features[:, None]
    if not np.all(np.isfinite(response)) or not np.all(np.isfinite(features)):
        raise ValueError("Association inputs must be finite")
    cpinv = np.linalg.pinv(covariates)
    response_fit = covariates @ (cpinv @ response)
    response_residual = response - response_fit
    feature_residual = features - covariates @ (cpinv @ features)
    feature_norm = np.sqrt(np.sum(feature_residual * feature_residual, axis=0))
    response_norm = math.sqrt(float(np.sum(response_residual * response_residual)))
    valid = feature_norm > 1e-12
    observed = np.zeros(features.shape[1], dtype=float)
    observed[valid] = (
        response_residual @ feature_residual[:, valid]
    ) / (response_norm * feature_norm[valid])

    exceed = np.zeros(features.shape[1], dtype=np.int64)
    max_exceed = np.zeros(features.shape[1], dtype=np.int64)
    observed_abs = np.abs(observed)
    for start in range(0, len(permutations), 100):
        index = permutations[start : start + 100]
        pseudo = response_fit[None, :] + response_residual[index]
        coefficient = pseudo @ cpinv.T
        residual = pseudo - coefficient @ covariates.T
        residual_norm = np.sqrt(np.sum(residual * residual, axis=1))
        correlations = np.zeros((len(index), features.shape[1]), dtype=float)
        correlations[:, valid] = (residual @ feature_residual[:, valid]) / (
            residual_norm[:, None] * feature_norm[None, valid]
        )
        absolute = np.abs(correlations)
        exceed += np.sum(absolute >= observed_abs[None, :] - 1e-12, axis=0)
        maxima = np.max(absolute[:, valid], axis=1) if np.any(valid) else np.zeros(len(index))
        max_exceed += np.sum(maxima[:, None] >= observed_abs[None, :] - 1e-12, axis=0)

    p_value = (exceed + 1.0) / (len(permutations) + 1.0)
    max_t = (max_exceed + 1.0) / (len(permutations) + 1.0)
    p_value[~valid] = 1.0
    max_t[~valid] = 1.0

    beta = np.zeros(features.shape[1])
    se = np.full(features.shape[1], np.nan)
    ci_low = np.full(features.shape[1], np.nan)
    ci_high = np.full(features.shape[1], np.nan)
    for i in range(features.shape[1]):
        if not valid[i]:
            continue
        sd = np.std(features[:, i], ddof=1)
        standardized = (features[:, i] - np.mean(features[:, i])) / sd
        full = np.column_stack([covariates[:, 0], standardized, covariates[:, 1:]])
        stats = fit_linear_stats(response, full)
        beta[i] = float(stats.beta[0])
        se[i] = float(stats.se_hc3[0])
        ci_low[i] = float(stats.ci_low[0])
        ci_high[i] = float(stats.ci_high[0])
    return {
        "partial_r": observed,
        "beta_per_SD": beta,
        "se_HC3": se,
        "ci95_low_HC3": ci_low,
        "ci95_high_HC3": ci_high,
        "p_Freedman_Lane": p_value,
        "q_BH_family": benjamini_hochberg(p_value),
        "p_maxT_FWER": max_t,
        "response_residual": response_residual,
        "feature_residual": feature_residual,
    }


def rows_from_tests(
    labels: Sequence[str], tests: dict[str, np.ndarray], extras: Sequence[dict[str, object]] | None = None
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, label in enumerate(labels):
        row: dict[str, object] = {
            "feature": label,
            "partial_r_adjusted": float(tests["partial_r"][i]),
            "host_delta_change_per_1SD_feature": float(tests["beta_per_SD"][i]),
            "se_HC3": float(tests["se_HC3"][i]),
            "ci95_low_HC3": float(tests["ci95_low_HC3"][i]),
            "ci95_high_HC3": float(tests["ci95_high_HC3"][i]),
            "p_Freedman_Lane": float(tests["p_Freedman_Lane"][i]),
            "q_BH_family": float(tests["q_BH_family"][i]),
            "p_maxT_FWER": float(tests["p_maxT_FWER"][i]),
        }
        if extras is not None:
            row.update(extras[i])
        rows.append(row)
    rows.sort(key=lambda row: float(row["p_Freedman_Lane"]))
    for rank, row in enumerate(rows, start=1):
        row["rank_nominal_p"] = rank
    return rows


def load_external_features(
    patient_ids: Sequence[str], variant: str, kind: str
) -> tuple[list[str], np.ndarray, list[dict[str, object]]]:
    root = EXTERNAL / variant
    arrays = np.load(root / "curvature_arrays.npz")
    source_ids = [str(value) for value in arrays["patient_id"]]
    order = np.asarray([source_ids.index(patient) for patient in patient_ids], dtype=int)
    if kind == "edge":
        delta = arrays["tumor_edge"] - arrays["normal_edge"]
        nodes = [str(value) for value in arrays["nodes"]]
        labels = [f"{nodes[int(u)]} -- {nodes[int(v)]}" for u, v in zip(arrays["edge_u"], arrays["edge_v"])]
        fixed = read_csv(EXTERNAL / "fixed_topology_edges.csv")
        extra = [
            {
                "source": row["source"],
                "target": row["target"],
                "distinct_metabolic_channels": int(row["distinct_metabolic_channels"]),
                "compounds": row["compounds"],
            }
            for row in fixed
        ]
    elif kind == "node":
        delta = arrays["tumor_node"] - arrays["normal_node"]
        labels = [str(value) for value in arrays["nodes"]]
        extra = [{"node": label} for label in labels]
    elif kind == "global":
        delta = np.mean(arrays["tumor_edge"] - arrays["normal_edge"], axis=1)[:, None]
        labels = [variant]
        extra = [{"curvature_definition": variant}]
    else:
        raise ValueError(kind)
    return labels, delta[order], extra


def load_metabolite_deltas(patient_ids: Sequence[str]) -> tuple[list[str], list[str], np.ndarray, dict[str, object]]:
    with MinimalXlsxReader(DEFAULT_XLSX) as reader:
        metadata = reader.read_metadata()
        augment_metadata(metadata)
        assay_ids, labels, raw = reader.read_numeric_matrix("metabolism", 1)
    assay_lookup: dict[str, str] = {}
    for row in metadata:
        assay_lookup[row["Sample"]] = row["Sample"]
        if row.get("Metabolome_ID", ""):
            assay_lookup[row["Metabolome_ID"]] = row["Sample"]
    mapped = [assay_lookup.get(value, "") for value in assay_ids]
    if "" in mapped or len(set(mapped)) != len(mapped):
        raise ValueError("Metabolome sample identifiers are not one-to-one")
    sample_position = {sample: i for i, sample in enumerate(mapped)}

    values = raw.astype(float)
    observed = np.isfinite(values) & (values > 0)
    prevalence_keep = np.sum(observed, axis=1) >= math.ceil(0.70 * values.shape[1])
    original_indices = np.flatnonzero(prevalence_keep)
    filtered = values[prevalence_keep]
    filtered_observed = observed[prevalence_keep]
    transformed = np.full_like(filtered, np.nan)
    transformed[filtered_observed] = np.log2(filtered[filtered_observed])
    medians = np.nanmedian(transformed, axis=1)
    rr, cc = np.where(~np.isfinite(transformed))
    transformed[rr, cc] = medians[rr]
    variance = np.var(transformed, axis=1, ddof=1)
    variance_keep = np.isfinite(variance) & (variance > 1e-10)
    transformed = transformed[variance_keep]
    original_indices = original_indices[variance_keep]
    variance = variance[variance_keep]
    selected_count = min(2025, transformed.shape[0])
    selection = np.argsort(variance)[-selected_count:]
    transformed = transformed[selection]
    original_indices = original_indices[selection]

    metadata_by_patient: dict[str, dict[str, dict[str, str]]] = {}
    for row in metadata:
        metadata_by_patient.setdefault(row["PatientID_inferred"], {})[row["SampleType"]] = row
    tumor_columns = [sample_position[metadata_by_patient[p]["T"]["Sample"]] for p in patient_ids]
    normal_columns = [sample_position[metadata_by_patient[p]["N"]["Sample"]] for p in patient_ids]
    delta = transformed[:, tumor_columns] - transformed[:, normal_columns]
    raw_names = [labels[int(index)][0] if labels[int(index)] else f"metabolite_{int(index)+1}" for index in original_indices]
    unique_names = [f"{name} [row {int(index)+2}]" for name, index in zip(raw_names, original_indices)]
    audit = {
        "features_input": int(values.shape[0]),
        "positive_in_at_least_70_percent": int(np.sum(prevalence_keep)),
        "finite_nonconstant_after_imputation": int(np.sum(variance_keep)),
        "selected_top_variable": int(selected_count),
        "transform": "positive>=70%; log2; feature-median imputation; top 2025 variance; paired T-N",
    }
    return unique_names, raw_names, delta.T, audit


def plot_residual_scatter(
    output: Path, host_residual: np.ndarray, microbial_residual: np.ndarray, row: dict[str, object]
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.scatter(microbial_residual, host_residual, s=34, color="#356A96", alpha=0.78)
    if np.std(microbial_residual) > 0:
        slope, intercept = np.polyfit(microbial_residual, host_residual, 1)
        x = np.linspace(np.min(microbial_residual), np.max(microbial_residual), 100)
        ax.plot(x, intercept + slope * x, color="#A54B3F", linewidth=2)
    ax.axhline(0, color="#888888", linewidth=0.7)
    ax.axvline(0, color="#888888", linewidth=0.7)
    ax.set_xlabel("NJC19 microbial global ORCO delta\n(residual after covariates)")
    ax.set_ylabel("RIF1–UBE2N ORCO delta\n(residual after covariates)")
    ax.set_title(
        "Adjusted same-patient association\n"
        f"partial r={float(row['partial_r_adjusted']):.3f}; permutation p={float(row['p_Freedman_Lane']):.3g}"
    )
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(output / "host_microbe_global_residual_scatter.png", dpi=240)
    plt.close(fig)


def plot_local_candidates(output: Path, rows: Sequence[dict[str, object]]) -> None:
    selected = list(rows[:12])[::-1]
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    colors = ["#A54B3F" if float(row["partial_r_adjusted"]) > 0 else "#356A96" for row in selected]
    ax.barh([row["feature"] for row in selected], [float(row["partial_r_adjusted"]) for row in selected], color=colors)
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.set_xlabel("Covariate-adjusted partial correlation with RIF1–UBE2N delta")
    ax.set_title("Top nominal microbial-edge associations (not multiplicity-confirmed unless marked)")
    ax.grid(axis="x", alpha=0.18)
    fig.tight_layout()
    fig.savefig(output / "host_microbe_top_edge_associations.png", dpi=240)
    plt.close(fig)


def run(output: Path, permutation_count: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)
    patient_ids, host_delta = host_endpoint(HOST)
    metadata = patient_metadata()
    covariates, strata, design_names = covariate_design(patient_ids, metadata)
    permutations = stratified_permutations(strata, permutation_count, SEED + 991)

    global_labels: list[str] = []
    global_columns: list[np.ndarray] = []
    global_extras: list[dict[str, object]] = []
    for variant in ("orco_alpha0", "orco_alpha0_5", "hop_alpha0"):
        labels, values, extras = load_external_features(patient_ids, variant, "global")
        global_labels.extend(labels)
        global_columns.append(values)
        global_extras.extend(extras)
    global_matrix = np.column_stack(global_columns)
    global_tests = association_family(host_delta, global_matrix, covariates, permutations)
    global_rows = rows_from_tests(global_labels, global_tests, global_extras)
    write_csv(output / "host_vs_microbe_global_definitions.csv", global_rows)

    edge_labels, edge_matrix, edge_extra = load_external_features(patient_ids, "orco_alpha0", "edge")
    edge_tests = association_family(host_delta, edge_matrix, covariates, permutations)
    edge_rows = rows_from_tests(edge_labels, edge_tests, edge_extra)
    write_csv(output / "host_vs_microbe_edges.csv", edge_rows)

    node_labels, node_matrix, node_extra = load_external_features(patient_ids, "orco_alpha0", "node")
    node_tests = association_family(host_delta, node_matrix, covariates, permutations)
    node_rows = rows_from_tests(node_labels, node_tests, node_extra)
    write_csv(output / "host_vs_microbe_nodes.csv", node_rows)

    patient_rows = []
    for i, patient in enumerate(patient_ids):
        row = metadata[patient]
        patient_rows.append(
            {
                "PatientID": patient,
                "MMR": row["MMR"],
                "Onset": row["Onset"],
                "Tstage": row["Tstage"],
                "reference_fold": row["reference_fold"],
                "RIF1_UBE2N_delta": float(host_delta[i]),
                "NJC19_genus_global_ORCO_alpha0_delta": float(global_matrix[i, 0]),
            }
        )
    write_csv(output / "same_patient_primary_bridge_values.csv", patient_rows)

    metabolite_labels, metabolite_raw, metabolite_matrix, metabolite_audit = load_metabolite_deltas(patient_ids)
    met_host_tests = association_family(host_delta, metabolite_matrix, covariates, permutations)
    met_micro_tests = association_family(global_matrix[:, 0], metabolite_matrix, covariates, permutations)
    metabolite_rows: list[dict[str, object]] = []
    for i, (label, raw_name) in enumerate(zip(metabolite_labels, metabolite_raw)):
        metabolite_rows.append(
            {
                "metabolite_unique_label": label,
                "metabolite_name_as_supplied": raw_name,
                "partial_r_with_RIF1_UBE2N": float(met_host_tests["partial_r"][i]),
                "p_host_Freedman_Lane": float(met_host_tests["p_Freedman_Lane"][i]),
                "q_host_BH": float(met_host_tests["q_BH_family"][i]),
                "p_host_maxT_FWER": float(met_host_tests["p_maxT_FWER"][i]),
                "partial_r_with_microbe_global_ORCO": float(met_micro_tests["partial_r"][i]),
                "p_microbe_Freedman_Lane": float(met_micro_tests["p_Freedman_Lane"][i]),
                "q_microbe_BH": float(met_micro_tests["q_BH_family"][i]),
                "p_microbe_maxT_FWER": float(met_micro_tests["p_maxT_FWER"][i]),
                "BH_bridge_candidate_both_sides": int(
                    met_host_tests["q_BH_family"][i] < 0.05
                    and met_micro_tests["q_BH_family"][i] < 0.05
                ),
                "maxT_bridge_candidate_both_sides": int(
                    met_host_tests["p_maxT_FWER"][i] < 0.05
                    and met_micro_tests["p_maxT_FWER"][i] < 0.05
                ),
            }
        )
    metabolite_rows.sort(key=lambda row: min(float(row["p_host_Freedman_Lane"]), float(row["p_microbe_Freedman_Lane"])))
    write_csv(output / "metabolite_bridge_tests.csv", metabolite_rows)
    (output / "metabolite_filter_audit.json").write_text(
        json.dumps(metabolite_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    primary_global = next(row for row in global_rows if row["feature"] == "orco_alpha0")
    plot_residual_scatter(
        figure_dir,
        global_tests["response_residual"],
        global_tests["feature_residual"][:, 0],
        primary_global,
    )
    plot_local_candidates(figure_dir, edge_rows)

    significant_edges = [row for row in edge_rows if float(row["q_BH_family"]) < 0.05 or float(row["p_maxT_FWER"]) < 0.05]
    significant_nodes = [row for row in node_rows if float(row["q_BH_family"]) < 0.05 or float(row["p_maxT_FWER"]) < 0.05]
    bridge_candidates = [row for row in metabolite_rows if row["BH_bridge_candidate_both_sides"] or row["maxT_bridge_candidate_both_sides"]]
    top_edge = edge_rows[0]
    top_node = node_rows[0]
    top_host_met = min(metabolite_rows, key=lambda row: float(row["p_host_Freedman_Lane"]))
    top_micro_met = min(metabolite_rows, key=lambda row: float(row["p_microbe_Freedman_Lane"]))
    manifest = {
        "analysis": "same-patient RIF1--UBE2N / fixed-NJC19-microbiome curvature bridge with metabolite audit",
        "patients": len(patient_ids),
        "dMMR": sum(metadata[p]["MMR"] == "dMMR" for p in patient_ids),
        "pMMR": sum(metadata[p]["MMR"] == "pMMR" for p in patient_ids),
        "permutations": permutation_count,
        "design": design_names,
        "permutation_strata": "EO/LO x reference_fold",
        "global_primary": primary_global,
        "significant_microbe_edges_BH_or_maxT": len(significant_edges),
        "significant_microbe_nodes_BH_or_maxT": len(significant_nodes),
        "metabolites_tested": len(metabolite_rows),
        "metabolite_bridge_candidates_both_sides": len(bridge_candidates),
        "hashes": {
            "workbook": sha256(DEFAULT_XLSX),
            "host_patient_edges": sha256(HOST),
            "external_primary_arrays": sha256(EXTERNAL / "orco_alpha0" / "curvature_arrays.npz"),
            "protocol": sha256(PROTOCOL),
            "code": sha256(Path(__file__)),
        },
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 同一患者的宿主—微生物曲率与代谢物桥接审计",
        "",
        "## 问题与样本",
        "",
        "把 62 位同时有宿主 RNA+蛋白曲率和 16S 曲率的患者逐一对齐。宿主端只使用预先固定的 RIF1–UBE2N Reactome 2-hop、integrated ORCO alpha=0 的 T-N 差值；微生物端使用固定 NJC19 属水平网络的 T-N 曲率差值。这里检验的是同一患者内两类变化是否一起升降，不是因果关系。",
        "",
        "## 主桥接结果",
        "",
        f"- 调整 MMR、早/晚发、T 分期和交叉拟合参考折后，RIF1–UBE2N 与微生物全局 ORCO alpha=0 的 partial r={float(primary_global['partial_r_adjusted']):.4f}，Freedman–Lane p={float(primary_global['p_Freedman_Lane']):.4g}，三定义家族 BH q={float(primary_global['q_BH_family']):.4g}，maxT FWER p={float(primary_global['p_maxT_FWER']):.4g}。",
        f"- 119 条微生物边中，BH 或 maxT 通过者 {len(significant_edges)} 条；32 个微生物节点中通过者 {len(significant_nodes)} 个。",
        f"- nominal 最靠前的边为 {top_edge['feature']}（partial r={float(top_edge['partial_r_adjusted']):.4f}, p={float(top_edge['p_Freedman_Lane']):.4g}, q={float(top_edge['q_BH_family']):.4g}, maxT={float(top_edge['p_maxT_FWER']):.4g}）。",
        f"- nominal 最靠前的节点为 {top_node['feature']}（partial r={float(top_node['partial_r_adjusted']):.4f}, p={float(top_node['p_Freedman_Lane']):.4g}, q={float(top_node['q_BH_family']):.4g}, maxT={float(top_node['p_maxT_FWER']):.4g}）。",
        "",
        "![同一患者全局桥接散点](figures/host_microbe_global_residual_scatter.png)",
        "",
        "## 代谢物是否形成桥梁",
        "",
        f"- 依冻结质控共检验 {len(metabolite_rows)} 个代谢特征；同时在宿主端和微生物端通过 BH 或 maxT 的桥接候选有 {len(bridge_candidates)} 个。",
        f"- 宿主端 nominal 最小 p：{top_host_met['metabolite_unique_label']}，p={float(top_host_met['p_host_Freedman_Lane']):.4g}，q={float(top_host_met['q_host_BH']):.4g}，maxT={float(top_host_met['p_host_maxT_FWER']):.4g}。",
        f"- 微生物端 nominal 最小 p：{top_micro_met['metabolite_unique_label']}，p={float(top_micro_met['p_microbe_Freedman_Lane']):.4g}，q={float(top_micro_met['q_microbe_BH']):.4g}，maxT={float(top_micro_met['p_microbe_maxT_FWER']):.4g}。",
        "",
        "## 解释边界",
        "",
        "即使出现相关，也只能说两种网络几何变化在同一患者中共同出现。横断面的肿瘤/癌旁配对不能证明菌群导致宿主 DNA 修复改变，也不能证明代谢物是中介，更不能直接推出治疗靶点。校正未通过的 nominal 候选只用于后续假设生成。",
    ]
    (output / "RESULTS_SUMMARY_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    args = parser.parse_args()
    run(args.output.resolve(), args.permutations)


if __name__ == "__main__":
    main()
