#!/usr/bin/env python
"""Descriptive ORCO coefficient attenuation against fixed conventional scores."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "external_validation_cptac_pdc000116" / "code"))
from feature_network_curvature import PatientPair  # noqa: E402
from patient_level_curvature import (  # noqa: E402
    fit_linear_stats, freedman_lane, make_design,
    make_stratified_permutations, write_csv,
)
from run_rif1_ube2n_confirmation import (  # noqa: E402
    build_design, build_node_matrices, design_table,
    permutation_indices, topology_and_gene_names,
)


BASE = ROOT / "results" / "conventional_multiomics_benchmark_20261024"
HOSPITAL_ORC = ROOT / "results" / "patient_level_curvature" / "integrated_orco_a0"
CPTAC = ROOT / "external_validation_cptac_pdc000116"
PRIMARY_SEED = 20260820 + sum("integrated_orco_a0".encode("utf-8"))
FEATURES = (
    "node_RIF1",
    "node_UBE2N",
    "mean_RIF1_UBE2N",
    "mean_RIF1_UBE2N_union_onehop_28",
    "Reactome_DNA Repair",
    "Reactome_DNA Double-Strand Break Repair",
    "Reactome_Mismatch Repair",
    "Reactome_Termination of translesion DNA synthesis",
    "Reactome_ISG15 antiviral mechanism",
    "heat_edge_mean_RIF1_UBE2N",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def calculate(
    cohort: str,
    curvature: np.ndarray,
    design: np.ndarray,
    permutations: np.ndarray,
    feature_values: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    output = []
    baseline_beta = None
    for name in ("clinical_covariates_only", *FEATURES):
        if name == "clinical_covariates_only":
            full = design
            correlation = float("nan")
        else:
            added = np.asarray(feature_values[name], dtype=float)
            if added.shape != curvature.shape:
                raise ValueError(f"Feature shape mismatch for {cohort}: {name}")
            correlation = float(np.corrcoef(curvature, added)[0, 1])
            full = np.column_stack((design, added))
        if np.linalg.matrix_rank(full) != full.shape[1]:
            raise ValueError(f"Rank-deficient conditional model: {cohort}, {name}")
        reduced = np.delete(full, 1, axis=1)
        stats = fit_linear_stats(curvature, full)
        p, _ = freedman_lane(curvature, full, reduced, permutations, stats.t_ols)
        beta = float(stats.beta[0])
        if baseline_beta is None:
            baseline_beta = beta
        output.append({
            "cohort": cohort,
            "analysis_status": "posthoc_descriptive_conditional_attenuation",
            "added_conventional_response": name,
            "n_pairs": len(curvature),
            "beta_MMR_for_ORCO": beta,
            "ci95_low_HC3": float(stats.ci_low[0]),
            "ci95_high_HC3": float(stats.ci_high[0]),
            "p_two_sided_Freedman_Lane_unadjusted": float(p[0]),
            "MMR_coefficient_shift_from_unadjusted": beta - baseline_beta,
            "Pearson_corr_conventional_response_vs_ORCO_delta": correlation,
            "model_rank": int(stats.rank),
            "residual_dof": int(stats.dof),
        })
    return output


def hospital() -> tuple[list[dict[str, object]], float]:
    current = np.load(HOSPITAL_ORC / "curvature_arrays.npz", allow_pickle=False)
    inputs = np.load(BASE / "benchmark_arrays.npz", allow_pickle=False)
    ids = current["patient_id"].astype(str).tolist()
    if ids != inputs["patient_id"].astype(str).tolist():
        raise ValueError("Hospital benchmark and ORCO patient orders differ")
    pairs = [
        PatientPair(
            patient_id=case,
            mmr=str(current["mmr"][i]),
            stratum=f"{case[0]}|{str(current['stage'][i])}",
            normal_position=0,
            tumor_position=0,
        )
        for i, case in enumerate(ids)
    ]
    full, _, onset, _ = make_design(pairs)
    permutations = make_stratified_permutations(onset, 10000, PRIMARY_SEED)
    curvature = current["delta"][:, 506]
    delta = inputs["integrated_delta"]
    genes = inputs["gene"].astype(str).tolist()
    index = {gene: j for j, gene in enumerate(genes)}
    pathway = {row["pathway_name"]: row for row in read_csv(BASE / "reactome_pathway_paired_scores.csv")}
    local = read_csv(BASE / "postselected_neighborhood_descriptive.csv")[0]["genes"].split("|")
    values = {
        "node_RIF1": delta[:, index["RIF1"]],
        "node_UBE2N": delta[:, index["UBE2N"]],
        "mean_RIF1_UBE2N": 0.5 * (delta[:, index["RIF1"]] + delta[:, index["UBE2N"]]),
        "mean_RIF1_UBE2N_union_onehop_28": delta[:, [index[g] for g in local]].mean(axis=1),
        "heat_edge_mean_RIF1_UBE2N": inputs["propagated_edge_delta"][:, 506],
    }
    for name in FEATURES:
        if name.startswith("Reactome_"):
            members = pathway[name.removeprefix("Reactome_")]["overlap_genes"].split("|")
            values[name] = delta[:, [index[g] for g in members]].mean(axis=1)
    results = calculate("hospital_integrated_62", curvature, full, permutations, values)
    expected = next(row for row in read_csv(HOSPITAL_ORC / "edge_tests.csv") if row["edge_index"] == "506")
    if not np.isclose(results[0]["beta_MMR_for_ORCO"], float(expected["beta_MMR_adjusted"]), atol=1e-12):
        raise AssertionError("Hospital ORCO coefficient was not reproduced")
    if not np.isclose(results[0]["p_two_sided_Freedman_Lane_unadjusted"], float(expected["p_Freedman_Lane"]), atol=1e-12):
        raise AssertionError("Hospital ORCO edge-wise p was not reproduced")
    return results, float(expected["p_maxT_FWER"])


def cptac() -> tuple[list[dict[str, object]], float]:
    _, _, _, genes = topology_and_gene_names()
    cases, _, _, phenotype, clinical = build_node_matrices(genes)
    frame_all = design_table(cases, phenotype, clinical)
    mask = frame_all[["age", "sex", "Tstage"]].notna().all(axis=1).to_numpy()
    frame = frame_all.loc[mask].reset_index(drop=True)
    full, _, _ = build_design(frame)
    permutations = permutation_indices(len(frame))
    array = np.load(BASE / "cptac_posthoc_feature_arrays.npz", allow_pickle=False)
    if frame["case_id"].astype(str).tolist() != array["case_id"].astype(str).tolist():
        raise ValueError("CPTAC comparator and ORCO case orders differ")
    names = array["feature_name"].astype(str).tolist()
    values = {name: array["feature_delta"][:, i] for i, name in enumerate(names)}
    if set(FEATURES) != set(values):
        raise ValueError("CPTAC feature family differs from the fixed conditional audit")
    original = pd.read_csv(CPTAC / "results" / "rif1_ube2n" / "patient_curvature.tsv", sep="\t")
    original = original.set_index("case_id").loc[frame["case_id"]]
    curvature = original["delta_RIF1_UBE2N_floor_z_minus_3"].to_numpy(dtype=float)
    results = calculate("CPTAC_protein_92", curvature, full, permutations, values)
    expected = json.loads((CPTAC / "results" / "rif1_ube2n" / "confirmatory_result.json").read_text(encoding="utf-8"))
    target = expected["primary_result"]
    if not np.isclose(results[0]["beta_MMR_for_ORCO"], float(target["beta_MSI_H"]), atol=1e-12):
        raise AssertionError("CPTAC ORCO coefficient was not reproduced")
    if not np.isclose(results[0]["p_two_sided_Freedman_Lane_unadjusted"], float(target["p_two_sided"]), atol=1e-12):
        raise AssertionError("CPTAC ORCO p was not reproduced")
    return results, float(target["p_two_sided"])


def main() -> None:
    hospital_rows, primary_pmax = hospital()
    cptac_rows, external_p = cptac()
    write_csv(BASE / "posthoc_conditional_ORCO_attenuation.csv", hospital_rows + cptac_rows)
    (BASE / "conditional_audit_qc.json").write_text(
        json.dumps({
            "status": "posthoc_descriptive_conditional_attenuation",
            "hospital_frozen_maxT_FWER_p": primary_pmax,
            "CPTAC_frozen_ORCO_two_sided_p": external_p,
            "hospital_models": len(hospital_rows),
            "CPTAC_models": len(cptac_rows),
            "interpretation": "Conditioning on a response derived from the same omics input is descriptive and cannot establish causal mediation or expression independence.",
        }, indent=2) + "\n", encoding="utf-8"
    )
    print("Conditional audit complete", flush=True)


if __name__ == "__main__":
    main()
