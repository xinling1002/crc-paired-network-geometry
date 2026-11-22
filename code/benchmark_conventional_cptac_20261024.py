#!/usr/bin/env python
"""Post hoc fixed-target conventional comparator audit in the CPTAC cohort.

The separately frozen CPTAC ORCO confirmation is only read and checked here;
its original results and protocol are never rewritten.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_validation_cptac_pdc000116" / "code"))
sys.path.insert(0, str(ROOT / "code"))

from run_rif1_ube2n_confirmation import (  # noqa: E402
    build_design,
    build_node_matrices,
    design_table,
    make_weights,
    permutation_indices,
    topology_and_gene_names,
)
from patient_level_curvature import (  # noqa: E402
    benjamini_hochberg,
    file_sha256,
    fit_linear_stats,
    freedman_lane,
    write_csv,
)


BASE = ROOT / "results" / "conventional_multiomics_benchmark_20261024"
EXTERNAL = ROOT / "external_validation_cptac_pdc000116"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    adjacency, edges, _, genes = topology_and_gene_names()
    source = np.load(BASE / "benchmark_arrays.npz", allow_pickle=False)
    if genes != source["gene"].astype(str).tolist():
        raise ValueError("External fixed graph gene order differs from hospital benchmark")
    gene_index = {gene: i for i, gene in enumerate(genes)}
    cases, normal_raw, tumor_raw, phenotype, clinical = build_node_matrices(genes)
    frame_all = design_table(cases, phenotype, clinical)
    complete_mask = frame_all[["age", "sex", "Tstage"]].notna().all(axis=1).to_numpy()
    frame = frame_all.loc[complete_mask].reset_index(drop=True)
    if len(frame) != 92 or int((frame["MSI_H"] == "Yes").sum()) != 19:
        raise ValueError("Frozen CPTAC analysis cohort changed")
    full, reduced, design_names = build_design(frame)
    normal_weights, tumor_weights = make_weights(normal_raw, tumor_raw, -3.0)
    normal_z = np.log(normal_weights[:, complete_mask]).T
    tumor_z = np.log(tumor_weights[:, complete_mask]).T
    delta = tumor_z - normal_z
    measured = np.any(np.isfinite(np.concatenate((normal_raw, tumor_raw), axis=1)), axis=1)
    if int(measured.sum()) != 82:
        raise ValueError("Measured fixed-graph CPTAC protein count changed")

    pathway_lookup = {row["pathway_name"]: row for row in rows(BASE / "reactome_pathway_paired_scores.csv")}
    pathway_names = (
        "DNA Repair",
        "DNA Double-Strand Break Repair",
        "Mismatch Repair",
        "Termination of translesion DNA synthesis",
        "ISG15 antiviral mechanism",
    )
    features: list[tuple[str, np.ndarray, int, int]] = []
    for gene in ("RIF1", "UBE2N"):
        position = gene_index[gene]
        features.append((f"node_{gene}", delta[:, position], 1, int(measured[position])))
    rif1, ube2n = gene_index["RIF1"], gene_index["UBE2N"]
    features.append(("mean_RIF1_UBE2N", 0.5 * (delta[:, rif1] + delta[:, ube2n]), 2, 2))

    local = sorted(set(np.flatnonzero(adjacency[rif1])) | set(np.flatnonzero(adjacency[ube2n])))
    if len(local) != 28:
        raise ValueError("Local post-selected neighborhood size changed")
    features.append(("mean_RIF1_UBE2N_union_onehop_28", delta[:, local].mean(axis=1), len(local), int(measured[local].sum())))
    for pathway in pathway_names:
        if pathway not in pathway_lookup:
            raise ValueError(f"Pathway not retained in hospital benchmark: {pathway}")
        members = [gene_index[gene] for gene in pathway_lookup[pathway]["overlap_genes"].split("|")]
        features.append((f"Reactome_{pathway}", delta[:, members].mean(axis=1), len(members), int(measured[members].sum())))

    adjacency_float = adjacency.astype(float)
    degree = adjacency_float.sum(axis=1)
    inverse_sqrt = np.diag(1.0 / np.sqrt(degree))
    heat = expm(-(np.eye(len(genes)) - inverse_sqrt @ adjacency_float @ inverse_sqrt))
    propagated_delta = delta @ heat.T
    features.append((
        "heat_edge_mean_RIF1_UBE2N",
        0.5 * (propagated_delta[:, rif1] + propagated_delta[:, ube2n]),
        93, int(measured.sum()),
    ))
    if len(features) != 10:
        raise AssertionError(f"Expected 10 fixed external comparator responses, got {len(features)}")

    y = np.column_stack([feature[1] for feature in features])
    np.savez_compressed(
        BASE / "cptac_posthoc_feature_arrays.npz",
        case_id=np.asarray(frame["case_id"].astype(str).tolist(), dtype=str),
        feature_name=np.asarray([feature[0] for feature in features]),
        feature_delta=y,
        graph_gene=np.asarray(genes),
        measured_graph_node=measured,
    )
    stats = fit_linear_stats(y, full)
    permutations = permutation_indices(len(frame))
    p, pmax = freedman_lane(y, full, reduced, permutations, stats.t_ols)
    q = benjamini_hochberg(p)
    labels = (frame["MSI_H"] == "Yes").to_numpy()
    output = []
    for j, (name, _, n_members, measured_members) in enumerate(features):
        output.append({
            "feature": name,
            "analysis_status": "posthoc_fixed_target_comparator",
            "n_pairs": len(frame),
            "n_MSI_H": int(labels.sum()),
            "n_MSS": int((~labels).sum()),
            "n_graph_genes_in_score": n_members,
            "n_proteins_measured_in_CPTAC": measured_members,
            "mean_delta_MSI_H": float(y[labels, j].mean()),
            "mean_delta_MSS": float(y[~labels, j].mean()),
            "beta_MSI_H_adjusted": float(stats.beta[j]),
            "ci95_low_HC3": float(stats.ci_low[j]),
            "ci95_high_HC3": float(stats.ci_high[j]),
            "p_two_sided_Freedman_Lane": float(p[j]),
            "q_BH_10_posthoc_family": float(q[j]),
            "p_maxT_10_posthoc_family": float(pmax[j]),
        })
    write_csv(BASE / "cptac_posthoc_fixed_target_comparators.csv", output)

    # The frozen ORCO result is a numerical control for case order, design and
    # permutation semantics. It is not added to the post hoc comparator family.
    original = pd.read_csv(EXTERNAL / "results" / "rif1_ube2n" / "patient_curvature.tsv", sep="\t")
    original = original.set_index("case_id").loc[frame["case_id"]]
    curvature = original["delta_RIF1_UBE2N_floor_z_minus_3"].to_numpy(dtype=float)
    curvature_stats = fit_linear_stats(curvature, full)
    curvature_p, _ = freedman_lane(curvature, full, reduced, permutations, curvature_stats.t_ols)
    expected = json.loads((EXTERNAL / "results" / "rif1_ube2n" / "confirmatory_result.json").read_text(encoding="utf-8"))
    original_beta = float(expected["primary_result"]["beta_MSI_H"])
    original_two_sided_p = float(expected["primary_result"]["p_two_sided"])
    if not np.isclose(float(curvature_stats.beta[0]), original_beta, atol=1e-12, rtol=0.0):
        raise AssertionError("Could not reproduce frozen CPTAC ORCO coefficient")
    if not np.isclose(float(curvature_p[0]), original_two_sided_p, atol=1e-12, rtol=0.0):
        raise AssertionError("Could not reproduce frozen CPTAC ORCO two-sided p")

    qc = {
        "status": "posthoc_external_conventional_comparators",
        "frozen_ORCO_result_unchanged": True,
        "original_ORCO_beta": original_beta,
        "reproduced_ORCO_beta": float(curvature_stats.beta[0]),
        "original_ORCO_two_sided_p": original_two_sided_p,
        "reproduced_ORCO_two_sided_p": float(curvature_p[0]),
        "patients": len(frame), "MSI_H": int(labels.sum()), "MSS": int((~labels).sum()),
        "graph_nodes": len(genes), "measured_nodes": int(measured.sum()),
        "posthoc_comparators": len(features),
        "permutations": len(permutations),
        "design_columns": design_names,
        "source": "LinkedOmics CPTAC COAD paired protein matrices already used for separately frozen ORCO test",
        "source_normal_sha256": file_sha256(EXTERNAL / "input" / "quant" / "COAD_proteomics_gene_abundance_log2_reference_intensity_normalized_Normal.txt"),
        "source_tumor_sha256": file_sha256(EXTERNAL / "input" / "quant" / "COAD_proteomics_gene_abundance_log2_reference_intensity_normalized_Tumor.txt"),
    }
    (BASE / "cptac_posthoc_fixed_target_qc.json").write_text(
        json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"CPTAC post hoc comparator audit complete: {BASE}", flush=True)


if __name__ == "__main__":
    main()
