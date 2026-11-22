"""Exploratory endpoint-expression controls for the TCGA confirmation.

The single-edge curvature test remains the only frozen confirmatory endpoint.
This script asks whether RIF1--UBE2N curvature is a restatement of RIF1 or
UBE2N expression change.  Four expression summaries are tested together with
two-sided Freedman--Lane, BH, and maxT correction.  An incremental curvature
model adjusting for both endpoint changes is explicitly post hoc.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent
RESULT = BASE / "results" / "tcga_rna_rif1_ube2n"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(BASE / "code"))

from patient_level_curvature import (  # noqa: E402
    benjamini_hochberg,
    fit_linear_stats,
    freedman_lane,
)
from run_rif1_ube2n_confirmation import (  # noqa: E402
    PERMUTATIONS,
    SEED,
    build_design,
    freedman_lane_one_edge,
    permutation_indices,
)


SAMPLE_FILE = RESULT / "sample_rif1_ube2n_curvature.tsv"
PATIENT_FILE = RESULT / "patient_rif1_ube2n_delta.tsv"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    sample_rows = read_tsv(SAMPLE_FILE)
    patient_rows = {
        row["patient_id"]: row
        for row in read_tsv(PATIENT_FILE)
        if row["analysis_included"] == "True"
    }
    by_patient: dict[str, dict[str, dict[str, str]]] = {}
    for row in sample_rows:
        if row["analysis_included"] == "True":
            by_patient.setdefault(row["patient_id"], {})[row["tissue"]] = row
    if set(by_patient) != set(patient_rows):
        raise ValueError("Expression and curvature patient sets differ")

    records: list[dict[str, object]] = []
    patient_values: list[dict[str, object]] = []
    for patient_id in sorted(by_patient):
        pair = by_patient[patient_id]
        if set(pair) != {"N", "T"}:
            raise ValueError(f"Incomplete expression pair for {patient_id}")
        metadata = patient_rows[patient_id]
        rif1 = float(pair["T"]["rif1_z"]) - float(pair["N"]["rif1_z"])
        ube2n = float(pair["T"]["ube2n_z"]) - float(pair["N"]["ube2n_z"])
        mean_endpoints = 0.5 * (rif1 + ube2n)
        contrast = rif1 - ube2n
        curvature = float(metadata["delta_kappa_T_minus_N"])
        record = {
            "patient_id": patient_id,
            "project": metadata["project"],
            "label": metadata["msi_label"],
            "onset": metadata["onset"],
            "t_stage": metadata["t_stage"],
            "delta": curvature,
        }
        records.append(record)
        patient_values.append(
            {
                **record,
                "delta_z_RIF1": rif1,
                "delta_z_UBE2N": ube2n,
                "delta_z_endpoint_mean": mean_endpoints,
                "delta_z_RIF1_minus_UBE2N": contrast,
                "delta_kappa_RIF1_UBE2N": curvature,
            }
        )
    write_tsv(RESULT / "expression_baseline_patient_values.tsv", patient_values)

    endpoints = [
        ("RIF1", "delta_z_RIF1"),
        ("UBE2N", "delta_z_UBE2N"),
        ("endpoint_mean", "delta_z_endpoint_mean"),
        ("RIF1_minus_UBE2N", "delta_z_RIF1_minus_UBE2N"),
    ]
    y = np.column_stack(
        [[float(row[column]) for row in patient_values] for _, column in endpoints]
    )
    curvature = np.asarray([float(row["delta_kappa_RIF1_UBE2N"]) for row in patient_values])
    full, reduced, design_names, dropped = build_design(records)
    strata = [f"{r['project']}|{r['onset']}" for r in records]
    indices = permutation_indices(strata)
    statistics = fit_linear_stats(y, full)
    p_two, p_max = freedman_lane(
        y, full, reduced, indices, statistics.t_ols, batch_size=250
    )
    q_bh = benjamini_hochberg(p_two)
    is_msi = np.asarray([r["label"] == "MSI-H" for r in records])

    result_rows: list[dict[str, object]] = []
    for i, (name, _) in enumerate(endpoints):
        result_rows.append(
            {
                "endpoint": name,
                "n_MSI_H": int(np.sum(is_msi)),
                "n_MSS": int(np.sum(~is_msi)),
                "mean_delta_MSI_H": float(np.mean(y[is_msi, i])),
                "mean_delta_MSS": float(np.mean(y[~is_msi, i])),
                "beta_MSI_H_adjusted": float(statistics.beta[i]),
                "se_HC3": float(statistics.se_hc3[i]),
                "ci95_low_HC3": float(statistics.ci_low[i]),
                "ci95_high_HC3": float(statistics.ci_high[i]),
                "t_OLS": float(statistics.t_ols[i]),
                "p_Freedman_Lane_two_sided": float(p_two[i]),
                "q_BH_4": float(q_bh[i]),
                "p_maxT_4": float(p_max[i]),
                "pearson_r_with_delta_kappa": float(np.corrcoef(y[:, i], curvature)[0, 1]),
            }
        )
    write_tsv(RESULT / "expression_baseline_tests.tsv", result_rows)

    # Explicitly post-hoc: add both endpoint changes to the curvature model.
    expanded = np.column_stack((full, y[:, 0], y[:, 1]))
    expanded_names = design_names + ["delta_z_RIF1", "delta_z_UBE2N"]
    if np.linalg.matrix_rank(expanded) != expanded.shape[1]:
        raise ValueError("Incremental expression-adjusted model is rank deficient")
    expanded_reduced = np.delete(expanded, 1, axis=1)
    incremental_stats = fit_linear_stats(curvature, expanded)
    p_one, p_two_incremental, perm_range = freedman_lane_one_edge(
        curvature,
        expanded,
        expanded_reduced,
        indices,
        float(incremental_stats.t_ols[0]),
    )
    incremental = {
        "status": "post-hoc explanatory analysis; not a confirmatory endpoint",
        "model_columns": expanded_names,
        "rank": int(np.linalg.matrix_rank(expanded)),
        "residual_dof": int(len(records) - np.linalg.matrix_rank(expanded)),
        "beta_MSI_H": float(incremental_stats.beta[0]),
        "se_HC3": float(incremental_stats.se_hc3[0]),
        "ci95_low_HC3": float(incremental_stats.ci_low[0]),
        "ci95_high_HC3": float(incremental_stats.ci_high[0]),
        "t_OLS": float(incremental_stats.t_ols[0]),
        "p_one_sided_prespecified_curvature_direction": float(p_one),
        "p_two_sided": float(p_two_incremental),
        **perm_range,
    }
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_status": "exploratory expression baseline run after the frozen curvature result",
        "cohort": {"n": len(records), "n_MSI_H": int(np.sum(is_msi)), "n_MSS": int(np.sum(~is_msi))},
        "preprocessing": "tumor-minus-normal robust z score from the same 100-tissue RNA normalization",
        "design_columns": design_names,
        "dropped_columns": dropped,
        "permutation": {
            "method": "two-sided Freedman--Lane residual permutation within project x onset strata",
            "count": PERMUTATIONS,
            "seed": SEED,
            "multiplicity": "BH and maxT across four expression endpoints",
        },
        "expression_endpoints": result_rows,
        "incremental_curvature_model": incremental,
    }
    (RESULT / "expression_baseline_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "# TCGA RIF1--UBE2N expression baseline",
        "",
        "This is an exploratory control performed after the frozen curvature result; it is not a second confirmatory endpoint.",
        "",
        "| Endpoint | Adjusted MSI-H beta | HC3 95% CI | Two-sided p | BH q | maxT p | Correlation with delta kappa |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result_rows:
        lines.append(
            f"| {row['endpoint']} | {row['beta_MSI_H_adjusted']:.4f} | "
            f"[{row['ci95_low_HC3']:.4f}, {row['ci95_high_HC3']:.4f}] | "
            f"{row['p_Freedman_Lane_two_sided']:.4f} | {row['q_BH_4']:.4f} | "
            f"{row['p_maxT_4']:.4f} | {row['pearson_r_with_delta_kappa']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Post-hoc incremental curvature model",
            "",
            f"After adding both endpoint expression changes, the MSI-H coefficient was {incremental['beta_MSI_H']:.4f} "
            f"(HC3 95% CI [{incremental['ci95_low_HC3']:.4f}, {incremental['ci95_high_HC3']:.4f}]; "
            f"two-sided p={incremental['p_two_sided']:.4f}).",
            "",
            "This model cannot establish that curvature contains independent biological information; it only checks whether the observed coefficient is immediately removed by two measured endpoint changes.",
        ]
    )
    (RESULT / "expression_baseline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
