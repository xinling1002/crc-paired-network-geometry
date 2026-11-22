"""Run the frozen CPTAC paired-proteome RIF1--UBE2N confirmation.

Only the prespecified edge is confirmatory.  The fixed 17-edge MMR radius-one
summary, endpoint abundance models, and neutral-missing analysis are secondary.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "external_validation_cptac_pdc000116"
RESULT = BASE / "results" / "rif1_ube2n"
AUDIT = BASE / "results" / "audit"
QUANT = BASE / "input" / "quant"
META = BASE / "input" / "metadata"
TOPOLOGY = ROOT / "reference" / "frozen_topology_93_640.npz"
EDGE_TABLE = ROOT / "results" / "patient_level_curvature" / "integrated_orco_a0" / "edge_tests.csv"
TCGA_RNA = ROOT / "external_validation_tcga" / "input" / "rna"

TUMOR = QUANT / "COAD_proteomics_gene_abundance_log2_reference_intensity_normalized_Tumor.txt"
NORMAL = QUANT / "COAD_proteomics_gene_abundance_log2_reference_intensity_normalized_Normal.txt"
PHENOTYPE = META / "COAD_phenotype.txt"
CLINICAL = META / "COAD_meta.txt"
PROTOCOL = BASE / "CPTAC_PROTEOME_RIF1_UBE2N_FROZEN_PROTOCOL.md"
DECISION = BASE / "CPTAC_PRE_CURVATURE_IMPLEMENTATION_DECISION.md"

ALPHA = 0.0
PERMUTATIONS = 10_000
SEED = 20_260_911
TARGET_INDEX = 506
TARGET = frozenset(("RIF1", "UBE2N"))
SEEDS = ("MLH1", "MSH2", "MSH6", "PMS2")

sys.path.insert(0, str(ROOT / "code"))
from feature_network_curvature import orco_weighted_geodesic, weighted_orc  # noqa: E402
from patient_level_curvature import fit_linear_stats  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    fieldnames = list(rows[0])
    for row in rows[1:]:
        fieldnames.extend(key for key in row if key not in fieldnames)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def gene_mapping() -> dict[str, str]:
    """Read the frozen public GDC annotation subset used in the original run."""
    source = ROOT / "reference" / "frozen_gene_to_ensembl.tsv"
    with source.open("r", encoding="utf-8", newline="") as handle:
        return {row["gene"]: row["ensembl_gene_id"]
                for row in csv.DictReader(handle, delimiter="\t")
                if row["ensembl_gene_id"]}


def topology_and_gene_names() -> tuple[np.ndarray, list[tuple[int, int]], list[str], list[str]]:
    payload = np.load(TOPOLOGY, allow_pickle=False)
    nodes = payload["nodes"].astype(str).tolist()
    edges = list(zip(payload["edge_u"].astype(int).tolist(), payload["edge_v"].astype(int).tolist()))
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=bool)
    for left, right in edges:
        adjacency[left, right] = adjacency[right, left] = True
    table = pd.read_csv(EDGE_TABLE)
    by_uniprot: dict[str, str] = {}
    for row in table.itertuples(index=False):
        for protein, gene in ((row.uniprot_u, row.gene_u), (row.uniprot_v, row.gene_v)):
            prior = by_uniprot.setdefault(str(protein), str(gene))
            if prior != str(gene):
                raise ValueError(f"Inconsistent gene mapping for {protein}")
    genes = [by_uniprot[node] for node in nodes]
    if adjacency.shape != (93, 93) or len(edges) != 640:
        raise ValueError(f"Frozen topology changed: {adjacency.shape}, {len(edges)} edges")
    target_genes = frozenset((genes[edges[TARGET_INDEX][0]], genes[edges[TARGET_INDEX][1]]))
    if target_genes != TARGET:
        raise ValueError(f"Target edge index changed: {target_genes}")
    return adjacency, edges, nodes, genes


def radius_one_edge_indices(adjacency: np.ndarray, edges: list[tuple[int, int]], genes: list[str]) -> list[int]:
    seed_positions = [genes.index(gene) for gene in SEEDS]
    distance = np.full(len(genes), np.inf)
    frontier = set(seed_positions)
    for seed in seed_positions:
        distance[seed] = 0
    for node in frontier:
        for neighbor in np.flatnonzero(adjacency[node]):
            distance[neighbor] = min(distance[neighbor], 1)
    indices = [i for i, (u, v) in enumerate(edges) if distance[u] <= 1 and distance[v] <= 1]
    if len(indices) != 17:
        raise ValueError(f"Expected fixed 17-edge seed radius-one set, found {len(indices)}")
    if TARGET_INDEX in indices:
        raise ValueError("RIF1--UBE2N unexpectedly belongs to the 17-edge seed radius-one set")
    return indices


def robust_z_observed(matrix: np.ndarray) -> np.ndarray:
    output = np.full_like(matrix, np.nan, dtype=float)
    for row_index, row in enumerate(matrix):
        observed = row[np.isfinite(row)]
        if observed.size == 0:
            continue
        median = float(np.median(observed))
        q1, q3 = np.quantile(observed, [0.25, 0.75])
        scale = float((q3 - q1) / 1.349)
        if not np.isfinite(scale) or scale <= 1e-8:
            scale = float(np.std(observed, ddof=1)) if observed.size > 1 else 1.0
        if not np.isfinite(scale) or scale <= 1e-8:
            scale = 1.0
        output[row_index] = (row - median) / scale
    return np.clip(output, -3.0, 3.0)


def build_node_matrices(genes: list[str]) -> tuple[list[str], np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    tumor = pd.read_csv(TUMOR, sep="\t", index_col=0, na_values=["NA"])
    normal = pd.read_csv(NORMAL, sep="\t", index_col=0, na_values=["NA"])
    tumor.index = tumor.index.str.split(".").str[0]
    normal.index = normal.index.str.split(".").str[0]
    phenotype = pd.read_csv(PHENOTYPE, sep="\t", index_col=0, na_values=["NA"])
    clinical = pd.read_csv(CLINICAL, sep="\t", index_col=0, na_values=["NA"])
    cases = sorted(
        case
        for case in set(tumor.columns).intersection(normal.columns)
        if case in phenotype.index and phenotype.at[case, "MSI_H"] in {"Yes", "No"}
    )
    if len(cases) != 94:
        raise ValueError(f"Expected 94 labeled protein pairs, found {len(cases)}")
    gencode = gene_mapping()
    normal_nodes = np.full((len(genes), len(cases)), np.nan, dtype=float)
    tumor_nodes = np.full((len(genes), len(cases)), np.nan, dtype=float)
    for node_index, gene in enumerate(genes):
        stable = gencode.get(gene)
        if stable and stable in normal.index and stable in tumor.index:
            normal_nodes[node_index] = normal.loc[stable, cases].to_numpy(dtype=float)
            tumor_nodes[node_index] = tumor.loc[stable, cases].to_numpy(dtype=float)
    return cases, normal_nodes, tumor_nodes, phenotype, clinical


def make_weights(normal: np.ndarray, tumor: np.ndarray, missing_z: float) -> tuple[np.ndarray, np.ndarray]:
    combined = np.concatenate((normal, tumor), axis=1)
    z = robust_z_observed(combined)
    z = np.where(np.isfinite(z), z, missing_z)
    weights = np.exp(np.clip(z, -3.0, 3.0))
    count = normal.shape[1]
    return weights[:, :count], weights[:, count:]


def compute_curvature(
    adjacency: np.ndarray,
    edges: list[tuple[int, int]],
    selected_indices: list[int],
    normal_weights: np.ndarray,
    tumor_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    selected = [edges[index] for index in selected_indices]
    normal_curvature = np.empty((normal_weights.shape[1], len(selected)), dtype=float)
    tumor_curvature = np.empty_like(normal_curvature)
    for case_index in range(normal_weights.shape[1]):
        nw = normal_weights[:, case_index]
        tw = tumor_weights[:, case_index]
        normal_curvature[case_index] = weighted_orc(
            adjacency, nw, ALPHA, orco_weighted_geodesic(adjacency, nw), selected
        )
        tumor_curvature[case_index] = weighted_orc(
            adjacency, tw, ALPHA, orco_weighted_geodesic(adjacency, tw), selected
        )
        if (case_index + 1) % 10 == 0:
            print(f"Computed {case_index + 1}/{normal_weights.shape[1]} patient pairs", flush=True)
    return normal_curvature, tumor_curvature


def design_table(cases: list[str], phenotype: pd.DataFrame, clinical: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case in cases:
        rows.append(
            {
                "case_id": case,
                "MSI_H": phenotype.at[case, "MSI_H"],
                "age": pd.to_numeric(clinical.at[case, "Age"], errors="coerce"),
                "sex": clinical.at[case, "Sex"],
                "Tstage": clinical.at[case, "Path_Stage_pT"],
            }
        )
    return pd.DataFrame(rows)


def build_design(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if frame[["age", "sex", "Tstage"]].isna().any().any():
        raise ValueError("Primary design received missing covariates")
    age_center = float(frame["age"].median())
    columns = [
        np.ones(len(frame)),
        (frame["MSI_H"] == "Yes").to_numpy(dtype=float),
        (frame["age"].to_numpy(dtype=float) - age_center) / 10.0,
        (frame["sex"] == "Male").to_numpy(dtype=float),
        (frame["Tstage"] == "pT3").to_numpy(dtype=float),
        (frame["Tstage"] == "pT4").to_numpy(dtype=float),
    ]
    names = ["intercept", "MSI_H", "age_per_10y_centered", "Male", "Tstage_pT3", "Tstage_pT4"]
    full = np.column_stack(columns)
    if np.linalg.matrix_rank(full) != full.shape[1]:
        raise ValueError("Primary design matrix is rank deficient")
    return full, np.delete(full, 1, axis=1), names


def permutation_indices(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    base = np.arange(n, dtype=np.int16)
    return np.vstack([rng.permutation(base) for _ in range(PERMUTATIONS)])


def freedman_lane(
    y: np.ndarray, full: np.ndarray, reduced: np.ndarray, indices: np.ndarray, observed_t: float
) -> tuple[float, float, float, float]:
    y2 = y[:, None]
    reduced_fit = reduced @ (np.linalg.pinv(reduced) @ y2)
    reduced_residual = y2 - reduced_fit
    full_pinv = np.linalg.pinv(full)
    xtx_inv = np.linalg.pinv(full.T @ full)
    dof = full.shape[0] - np.linalg.matrix_rank(full)
    one_exceed = two_exceed = 0
    minimum = float("inf")
    maximum = float("-inf")
    for start in range(0, len(indices), 250):
        current = indices[start : start + 250]
        pseudo = reduced_fit[None, :, :] + reduced_residual[current, :]
        coefficient = np.einsum("pn,bne->bpe", full_pinv, pseudo, optimize=True)
        fitted = np.einsum("np,bpe->bne", full, coefficient, optimize=True)
        residual = pseudo - fitted
        sigma2 = np.sum(residual * residual, axis=1) / dof
        se = np.sqrt(np.maximum(sigma2 * xtx_inv[1, 1], 0.0))
        t_values = np.divide(coefficient[:, 1, 0], se[:, 0], out=np.zeros(len(current)), where=se[:, 0] > 0)
        one_exceed += int(np.sum(t_values <= observed_t + 1e-12))
        two_exceed += int(np.sum(np.abs(t_values) >= abs(observed_t) - 1e-12))
        minimum = min(minimum, float(np.min(t_values)))
        maximum = max(maximum, float(np.max(t_values)))
    denominator = PERMUTATIONS + 1.0
    return (one_exceed + 1.0) / denominator, (two_exceed + 1.0) / denominator, minimum, maximum


def fit_endpoint(
    name: str,
    y: np.ndarray,
    frame: pd.DataFrame,
    indices: np.ndarray,
    do_loo: bool,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    full, reduced, names = build_design(frame)
    stats = fit_linear_stats(y, full)
    p_one, p_two, perm_min, perm_max = freedman_lane(y, full, reduced, indices, float(stats.t_ols[0]))
    loo_rows: list[dict[str, object]] = []
    if do_loo:
        for omitted in range(len(frame)):
            keep = np.arange(len(frame)) != omitted
            loo_full, _, _ = build_design(frame.iloc[keep].reset_index(drop=True))
            beta = float(fit_linear_stats(y[keep], loo_full).beta[0])
            loo_rows.append(
                {
                    "endpoint": name,
                    "omitted_case_id": frame.iloc[omitted]["case_id"],
                    "omitted_MSI_H": frame.iloc[omitted]["MSI_H"],
                    "beta_MSI_H": beta,
                    "negative_direction": beta < 0,
                }
            )
    labels = frame["MSI_H"].to_numpy()
    msi = y[labels == "Yes"]
    mss = y[labels == "No"]
    result = {
        "endpoint": name,
        "n": len(y),
        "n_MSI_H": int(len(msi)),
        "n_MSS": int(len(mss)),
        "mean_MSI_H": float(np.mean(msi)),
        "median_MSI_H": float(np.median(msi)),
        "sd_MSI_H": float(np.std(msi, ddof=1)),
        "mean_MSS": float(np.mean(mss)),
        "median_MSS": float(np.median(mss)),
        "sd_MSS": float(np.std(mss, ddof=1)),
        "raw_mean_difference": float(np.mean(msi) - np.mean(mss)),
        "model_columns": names,
        "design_rank": int(stats.rank),
        "residual_dof": int(stats.dof),
        "beta_MSI_H": float(stats.beta[0]),
        "se_HC3": float(stats.se_hc3[0]),
        "ci95_low_HC3": float(stats.ci_low[0]),
        "ci95_high_HC3": float(stats.ci_high[0]),
        "t_OLS": float(stats.t_ols[0]),
        "p_one_sided_prespecified_negative": p_one,
        "p_two_sided": p_two,
        "permuted_t_min": perm_min,
        "permuted_t_max": perm_max,
        "loo_negative_fraction": float(np.mean([row["negative_direction"] for row in loo_rows])) if loo_rows else None,
    }
    return result, loo_rows


def confirmation_svg(path: Path, frame: pd.DataFrame, delta: np.ndarray, loo: list[dict[str, object]]) -> None:
    msi = delta[frame["MSI_H"].to_numpy() == "Yes"]
    mss = delta[frame["MSI_H"].to_numpy() == "No"]
    loo_beta = np.asarray([float(row["beta_MSI_H"]) for row in loo])
    all_values = np.concatenate((delta, loo_beta))
    lo, hi = float(np.min(all_values)), float(np.max(all_values))
    pad = max((hi - lo) * 0.12, 0.02)
    lo -= pad
    hi += pad

    def sy(value: float) -> float:
        return 360 - (value - lo) / (hi - lo) * 290

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="430" viewBox="0 0 920 430">',
        '<rect width="920" height="430" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}.title{font-size:18px;font-weight:bold}.label{font-size:13px}.small{font-size:11px}</style>',
        '<text class="title" x="460" y="28" text-anchor="middle">CPTAC paired-proteome RIF1–UBE2N curvature</text>',
        '<line x1="70" y1="70" x2="70" y2="360" stroke="#555"/>',
        '<line x1="70" y1="360" x2="430" y2="360" stroke="#555"/>',
        f'<line x1="70" y1="{sy(0):.1f}" x2="430" y2="{sy(0):.1f}" stroke="#aaa" stroke-dasharray="4 4"/>',
    ]
    for x, values, color, label in ((175, mss, "#707070", "MSS"), (325, msi, "#b6453d", "MSI-H")):
        for i, value in enumerate(values):
            jitter = ((i % 7) - 3) * 4
            parts.append(f'<circle cx="{x+jitter}" cy="{sy(float(value)):.1f}" r="3.2" fill="{color}" opacity="0.72"/>')
        mean = float(np.mean(values))
        parts.append(f'<line x1="{x-30}" y1="{sy(mean):.1f}" x2="{x+30}" y2="{sy(mean):.1f}" stroke="black" stroke-width="3"/>')
        parts.append(f'<text class="label" x="{x}" y="385" text-anchor="middle">{label} (n={len(values)})</text>')
    parts.extend([
        '<text class="label" x="20" y="220" transform="rotate(-90 20 220)" text-anchor="middle">κ(tumor) − κ(normal)</text>',
        '<line x1="500" y1="70" x2="500" y2="360" stroke="#555"/>',
        '<line x1="500" y1="360" x2="860" y2="360" stroke="#555"/>',
        f'<line x1="500" y1="{sy(0):.1f}" x2="860" y2="{sy(0):.1f}" stroke="#aaa" stroke-dasharray="4 4"/>',
    ])
    for i, value in enumerate(loo_beta):
        x = 515 + i * 335 / max(len(loo_beta) - 1, 1)
        parts.append(f'<circle cx="{x:.1f}" cy="{sy(float(value)):.1f}" r="2.6" fill="#2b6f9f"/>')
    parts.extend([
        '<text class="label" x="680" y="385" text-anchor="middle">Leave-one-patient-out MSI-H coefficient</text>',
        '<text class="small" x="680" y="405" text-anchor="middle">Every point should remain below zero for complete direction stability</text>',
        '</svg>',
    ])
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    for required in (PROTOCOL, DECISION, TUMOR, NORMAL, PHENOTYPE, CLINICAL, TOPOLOGY, EDGE_TABLE):
        if not required.exists():
            raise FileNotFoundError(required)
    adjacency, edges, nodes, genes = topology_and_gene_names()
    radius_one_indices = radius_one_edge_indices(adjacency, edges, genes)
    selected_indices = [TARGET_INDEX] + radius_one_indices
    cases, normal_raw, tumor_raw, phenotype, clinical = build_node_matrices(genes)
    design = design_table(cases, phenotype, clinical)
    primary_mask = design[["age", "sex", "Tstage"]].notna().all(axis=1).to_numpy()
    primary_frame = design.loc[primary_mask].reset_index(drop=True)
    if len(primary_frame) != 92:
        raise ValueError(f"Expected 92 complete-covariate pairs, found {len(primary_frame)}")

    variants: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for variant, missing_z in (("floor_z_minus_3", -3.0), ("neutral_z_0", 0.0)):
        nw, tw = make_weights(normal_raw, tumor_raw, missing_z)
        print(f"Computing {variant}", flush=True)
        variants[variant] = compute_curvature(adjacency, edges, selected_indices, nw, tw)

    permutation = permutation_indices(len(primary_frame))
    endpoint_results: list[dict[str, object]] = []
    all_loo: list[dict[str, object]] = []
    patient_rows: list[dict[str, object]] = []
    for case_index, case in enumerate(cases):
        row: dict[str, object] = {
            **design.iloc[case_index].to_dict(),
            "included_primary_model": bool(primary_mask[case_index]),
        }
        for variant, (normal_curv, tumor_curv) in variants.items():
            row[f"kappa_N_{variant}"] = float(normal_curv[case_index, 0])
            row[f"kappa_T_{variant}"] = float(tumor_curv[case_index, 0])
            row[f"delta_RIF1_UBE2N_{variant}"] = float(tumor_curv[case_index, 0] - normal_curv[case_index, 0])
            row[f"delta_radius1_mean17_{variant}"] = float(np.mean(tumor_curv[case_index, 1:] - normal_curv[case_index, 1:]))
        patient_rows.append(row)
    write_tsv(RESULT / "patient_curvature.tsv", patient_rows)

    patient_frame = pd.DataFrame(patient_rows)
    primary_patient_frame = patient_frame.loc[patient_frame["included_primary_model"]].reset_index(drop=True)
    for variant in variants:
        name = f"RIF1--UBE2N curvature; {variant}"
        y = primary_patient_frame[f"delta_RIF1_UBE2N_{variant}"].to_numpy(dtype=float)
        result, loo = fit_endpoint(name, y, primary_frame, permutation, do_loo=True)
        result["analysis_role"] = "confirmatory" if variant == "floor_z_minus_3" else "missingness sensitivity"
        endpoint_results.append(result)
        all_loo.extend(loo)
        radius_y = primary_patient_frame[f"delta_radius1_mean17_{variant}"].to_numpy(dtype=float)
        radius_result, _ = fit_endpoint(
            f"MMR seed radius-one mean over 17 edges; {variant}",
            radius_y,
            primary_frame,
            permutation,
            do_loo=False,
        )
        radius_result["analysis_role"] = "secondary network summary"
        endpoint_results.append(radius_result)

    gencode = gene_mapping()
    for gene in ("RIF1", "UBE2N"):
        node_index = genes.index(gene)
        abundance_delta = tumor_raw[node_index, primary_mask] - normal_raw[node_index, primary_mask]
        baseline_result, _ = fit_endpoint(
            f"{gene} endpoint log2 protein abundance",
            abundance_delta,
            primary_frame,
            permutation,
            do_loo=False,
        )
        baseline_result["analysis_role"] = "secondary endpoint-abundance baseline"
        baseline_result["stable_ensembl_id"] = gencode[gene]
        endpoint_results.append(baseline_result)

    write_tsv(RESULT / "endpoint_tests.tsv", endpoint_results)
    write_tsv(RESULT / "leave_one_patient_out.tsv", all_loo)

    primary = next(row for row in endpoint_results if row["analysis_role"] == "confirmatory")
    loo_stability = float(primary["loo_negative_fraction"])
    success_flags = {
        "adjusted_beta_negative": float(primary["beta_MSI_H"]) < 0,
        "one_sided_permutation_p_lt_0_05": float(primary["p_one_sided_prespecified_negative"]) < 0.05,
        "hc3_ci_excludes_zero": float(primary["ci95_high_HC3"]) < 0,
        "loo_negative_direction_at_least_0_80": loo_stability >= 0.80,
    }
    success = all(success_flags.values())
    if success:
        interpretation_class = "independent paired-proteome directional support"
        interpretation_zh = "达到冻结的独立配对蛋白质组方向支持标准"
    elif float(primary["beta_MSI_H"]) < 0:
        interpretation_class = "direction-consistent but uncertain"
        interpretation_zh = "方向与医院发现一致，但未达到完整外部支持标准"
    else:
        interpretation_class = "prespecified direction not supported"
        interpretation_zh = "未支持预设的负方向"

    final = {
        "analysis": "CPTAC prospective colon paired-proteome prespecified RIF1--UBE2N ORCO confirmation",
        "data": {
            "source": "LinkedOmics CPTAC pan-cancer COAD data freeze v1.2; PDC000116 cohort",
            "protein_pairs_with_MSI_label": 94,
            "primary_complete_covariate_pairs": 92,
            "primary_n_MSI_H": int((primary_frame["MSI_H"] == "Yes").sum()),
            "primary_n_MSS": int((primary_frame["MSI_H"] == "No").sum()),
            "measured_fixed_graph_nodes": int(np.sum(np.any(np.isfinite(np.concatenate((normal_raw, tumor_raw), axis=1)), axis=1))),
            "fully_unmeasured_fixed_graph_nodes": [genes[i] for i in range(len(genes)) if not np.any(np.isfinite(np.concatenate((normal_raw, tumor_raw), axis=1)[i]))],
        },
        "curvature": {
            "definition": "ORCO-style weighted Ollivier--Ricci curvature",
            "alpha": ALPHA,
            "transport": "exact Wasserstein-1 linear program",
            "topology_nodes": len(nodes),
            "topology_edges": len(edges),
            "target_edge_index_zero_based": TARGET_INDEX,
            "node_weight": "exp(clip(robust_z(log2 protein intensity),-3,3))",
            "primary_missing_rule": "missing z=-3; fixed 93-node topology retained",
            "response": "kappa_tumor - kappa_normal",
        },
        "primary_result": primary,
        "frozen_success_flags": success_flags,
        "frozen_success_criterion_met": success,
        "interpretation_class": interpretation_class,
        "interpretation_zh": interpretation_zh,
        "secondary_and_sensitivity_results": [row for row in endpoint_results if row is not primary],
    }
    RESULT.mkdir(parents=True, exist_ok=True)
    (RESULT / "confirmatory_result.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_tsv(RESULT / "confirmatory_test.tsv", [
        {
            "edge": "RIF1--UBE2N",
            "n": primary["n"],
            "n_MSI_H": primary["n_MSI_H"],
            "n_MSS": primary["n_MSS"],
            "mean_delta_MSI_H": primary["mean_MSI_H"],
            "mean_delta_MSS": primary["mean_MSS"],
            "beta_MSI_H": primary["beta_MSI_H"],
            "se_HC3": primary["se_HC3"],
            "ci95_low_HC3": primary["ci95_low_HC3"],
            "ci95_high_HC3": primary["ci95_high_HC3"],
            "p_one_sided_negative": primary["p_one_sided_prespecified_negative"],
            "p_two_sided": primary["p_two_sided"],
            "loo_negative_fraction": primary["loo_negative_fraction"],
            "success": success,
            "interpretation": interpretation_class,
        }
    ])
    confirmation_svg(
        RESULT / "cptac_rif1_ube2n_confirmation.svg",
        primary_frame,
        primary_patient_frame["delta_RIF1_UBE2N_floor_z_minus_3"].to_numpy(dtype=float),
        [row for row in all_loo if row["endpoint"] == "RIF1--UBE2N curvature; floor_z_minus_3"],
    )

    manifest_files = [
        Path(__file__), PROTOCOL, DECISION, TUMOR, NORMAL, PHENOTYPE, CLINICAL,
        TOPOLOGY, EDGE_TABLE, AUDIT / "input_audit.json",
    ]
    manifest = {
        "parameters": {"alpha": ALPHA, "permutations": PERMUTATIONS, "seed": SEED},
        "files": [
            {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(path), "bytes": path.stat().st_size}
            for path in manifest_files
        ],
    }
    (RESULT / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = f"""# CPTAC配对蛋白质组RIF1--UBE2N外部方向检验

## 一句话结论

**{interpretation_zh}。**

这是一项预先只检验RIF1--UBE2N一条边的独立CPTAC配对蛋白质组分析，不是重新扫描640条边。

## 样本与方法

- 公开队列中96位患者同时有肿瘤和癌旁蛋白矩阵；94位有明确MSI-H/MSS标签。
- 主模型进一步要求年龄、性别和T分期完整，共{primary['n']}位：MSI-H {primary['n_MSI_H']}位，MSS {primary['n_MSS']}位。
- 图固定为医院主分析的93节点、640边Reactome MMR二跳图。
- 曲率固定为ORCO式Ollivier--Ricci曲率，`alpha=0`，精确Wasserstein-1。
- 患者响应为`肿瘤曲率 - 癌旁曲率`。
- 固定图只有82个蛋白被外部矩阵测到；11个完全未测蛋白及样本内缺失值在主分析中固定为`z=-3`。RIF1和UBE2N本身在全部患者对中均有测量。

## 主结果

- MSI-H平均曲率变化：{float(primary['mean_MSI_H']):.6f}。
- MSS平均曲率变化：{float(primary['mean_MSS']):.6f}。
- 调整后MSI-H系数：{float(primary['beta_MSI_H']):.6f}。
- HC3 95%置信区间：[{float(primary['ci95_low_HC3']):.6f}, {float(primary['ci95_high_HC3']):.6f}]。
- 预设负方向单侧置换p：{float(primary['p_one_sided_prespecified_negative']):.6f}；双侧p：{float(primary['p_two_sided']):.6f}。
- 留一法负方向稳定率：{loo_stability:.3f}。
- 冻结的四项成功条件：{json.dumps(success_flags, ensure_ascii=False)}。

## 正确解释

`{interpretation_class}`。这项分析只回答独立蛋白质组中患者级网络几何方向是否一致。即使达到标准，也不能单独证明RIF1与UBE2N之间存在新的物理相互作用、因果机制、药物敏感性或临床生物标志物。

## 主要限制

外部蛋白矩阵未覆盖固定图的全部93个蛋白，而且可测蛋白中也有不同程度缺失。因此必须同时查看`neutral_z_0`敏感性结果。如果结论随缺失规则翻转，应写作定义敏感，不能称为可靠的蛋白质组验证。
"""
    (RESULT / "external_validation_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
