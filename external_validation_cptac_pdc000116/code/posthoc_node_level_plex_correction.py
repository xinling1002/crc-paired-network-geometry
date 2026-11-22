"""Recompute the target curvature after protein-wise TMT plex correction.

This is a post hoc technical stress test.  For every measured fixed-graph
protein, plex effects are estimated jointly with tissue, MSI-H, and their
interaction.  Only the fitted plex component is removed, so the biological
tissue-by-MSI contrast under investigation is protected rather than regressed
away.  Sparse proteins are handled with rank-safe dummy selection and audited.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
RESULT = BASE / "results" / "rif1_ube2n"
AUDIT = BASE / "results" / "audit"
CODE = BASE / "code"
sys.path.insert(0, str(CODE))

from run_rif1_ube2n_confirmation import (  # noqa: E402
    TARGET_INDEX,
    build_node_matrices,
    compute_curvature,
    design_table,
    fit_endpoint,
    make_weights,
    permutation_indices,
    topology_and_gene_names,
)


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = list(rows[0])
    for row in rows[1:]:
        fields.extend(key for key in row if key not in fields)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def rank_safe_columns(base: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, list[int]]:
    matrix = base.copy()
    retained: list[int] = []
    rank = int(np.linalg.matrix_rank(matrix))
    for index in range(candidates.shape[1]):
        candidate = np.column_stack((matrix, candidates[:, index]))
        new_rank = int(np.linalg.matrix_rank(candidate))
        if new_rank > rank:
            matrix = candidate
            retained.append(index)
            rank = new_rank
    return matrix, retained


def correct_matrix(
    matrix: np.ndarray,
    tissue: np.ndarray,
    msi: np.ndarray,
    plex: np.ndarray,
    genes: list[str],
) -> tuple[np.ndarray, list[dict[str, object]]]:
    corrected = matrix.copy()
    levels = sorted(set(plex.tolist()))
    dummy_all = np.column_stack([(plex == level).astype(float) for level in levels[1:]])
    audit_rows: list[dict[str, object]] = []
    for node, gene in enumerate(genes):
        observed = np.isfinite(matrix[node])
        n_observed = int(np.sum(observed))
        if n_observed == 0:
            audit_rows.append(
                {
                    "gene": gene,
                    "observed_tissues": 0,
                    "biological_design_rank": 0,
                    "retained_plex_dummy_count": 0,
                    "correction_applied": False,
                    "reason": "protein absent from public matrix",
                }
            )
            continue
        biological = np.column_stack(
            (
                np.ones(n_observed),
                tissue[observed],
                msi[observed],
                tissue[observed] * msi[observed],
            )
        )
        biological_rank = int(np.linalg.matrix_rank(biological))
        matrix_fit, retained = rank_safe_columns(biological, dummy_all[observed])
        if not retained:
            audit_rows.append(
                {
                    "gene": gene,
                    "observed_tissues": n_observed,
                    "biological_design_rank": biological_rank,
                    "retained_plex_dummy_count": 0,
                    "correction_applied": False,
                    "reason": "no estimable plex contrast after biological terms",
                }
            )
            continue
        coefficients = np.linalg.pinv(matrix_fit) @ matrix[node, observed]
        plex_component = dummy_all[observed][:, retained] @ coefficients[biological.shape[1] :]
        corrected[node, observed] = (
            matrix[node, observed] - plex_component + float(np.mean(plex_component))
        )
        audit_rows.append(
            {
                "gene": gene,
                "observed_tissues": n_observed,
                "biological_design_rank": biological_rank,
                "retained_plex_dummy_count": len(retained),
                "correction_applied": True,
                "reason": "protein-wise plex component removed; tissue-by-MSI term protected",
            }
        )
    return corrected, audit_rows


def main() -> None:
    adjacency, edges, _, genes = topology_and_gene_names()
    cases, normal, tumor, phenotype, clinical = build_node_matrices(genes)
    design = design_table(cases, phenotype, clinical)
    pair_map = pd.read_csv(AUDIT / "pdc_tmt_paired_case_map.tsv", sep="\t").set_index("case_id")
    if not set(cases).issubset(pair_map.index):
        raise ValueError("Not all labeled pairs map to the PDC TMT design")

    tissue = np.concatenate((np.zeros(len(cases)), np.ones(len(cases))))
    msi_patient = (design["MSI_H"] == "Yes").to_numpy(dtype=float)
    msi = np.concatenate((msi_patient, msi_patient))
    plex = np.asarray(
        [pair_map.at[case, "normal_plex"] for case in cases]
        + [pair_map.at[case, "tumor_plex"] for case in cases]
    )
    raw = np.concatenate((normal, tumor), axis=1)
    corrected, node_audit = correct_matrix(raw, tissue, msi, plex, genes)
    write_tsv(AUDIT / "node_level_plex_correction_audit.tsv", node_audit)
    normal_corrected = corrected[:, : len(cases)]
    tumor_corrected = corrected[:, len(cases) :]

    primary_mask = design[["age", "sex", "Tstage"]].notna().all(axis=1).to_numpy()
    primary_frame = design.loc[primary_mask].reset_index(drop=True)
    permutations = permutation_indices(len(primary_frame))
    results: list[dict[str, object]] = []
    patient_rows: list[dict[str, object]] = []
    for variant, missing_z in (("floor_z_minus_3", -3.0), ("neutral_z_0", 0.0)):
        normal_weight, tumor_weight = make_weights(normal_corrected, tumor_corrected, missing_z)
        normal_curv, tumor_curv = compute_curvature(
            adjacency, edges, [TARGET_INDEX], normal_weight, tumor_weight
        )
        delta = tumor_curv[:, 0] - normal_curv[:, 0]
        fitted, loo = fit_endpoint(
            f"node-level plex-corrected RIF1--UBE2N; {variant}",
            delta[primary_mask],
            primary_frame,
            permutations,
            do_loo=True,
        )
        fitted["variant"] = variant
        fitted["analysis_role"] = "post hoc node-level TMT plex sensitivity"
        results.append(fitted)
        for index, case in enumerate(cases):
            patient_rows.append(
                {
                    "case_id": case,
                    "MSI_H": design.iloc[index]["MSI_H"],
                    "included_primary_model": bool(primary_mask[index]),
                    "variant": variant,
                    "kappa_normal": float(normal_curv[index, 0]),
                    "kappa_tumor": float(tumor_curv[index, 0]),
                    "delta_kappa": float(delta[index]),
                }
            )
        write_tsv(RESULT / f"node_level_plex_corrected_loo_{variant}.tsv", loo)
    write_tsv(RESULT / "node_level_plex_corrected_patient_curvature.tsv", patient_rows)
    write_tsv(RESULT / "node_level_plex_corrected_models.tsv", results)

    primary = results[0]
    summary = {
        "analysis_role": "post hoc technical sensitivity; frozen result remains primary",
        "method": (
            "protein-wise OLS removal of estimable TMT plex dummy components while protecting "
            "tissue, MSI-H, and tissue-by-MSI-H terms; curvature then recomputed from corrected inputs"
        ),
        "measured_nodes_corrected": sum(bool(row["correction_applied"]) for row in node_audit),
        "fully_unmeasured_nodes": sum(row["observed_tissues"] == 0 for row in node_audit),
        "primary_beta_MSI_H": primary["beta_MSI_H"],
        "primary_ci95_HC3": [primary["ci95_low_HC3"], primary["ci95_high_HC3"]],
        "primary_p_one_sided_negative": primary["p_one_sided_prespecified_negative"],
        "primary_p_two_sided": primary["p_two_sided"],
        "primary_loo_negative_fraction": primary["loo_negative_fraction"],
        "guardrail": (
            "This correction was designed after seeing the frozen result and is therefore a "
            "robustness analysis, not a second confirmatory test."
        ),
        "variants": results,
    }
    (RESULT / "node_level_plex_correction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = f"""# CPTAC蛋白节点层TMT plex校正后重算曲率

这是冻结分析完成后的技术压力测试。对每个被测蛋白，在保留组织类型、MSI-H及二者交互项的同时，只移除可估计的TMT plex分量，然后从校正后的蛋白矩阵重新计算RIF1--UBE2N曲率。

- 完成plex校正的固定图节点：{summary['measured_nodes_corrected']}；完全未测节点：{summary['fully_unmeasured_nodes']}。
- 主缺失规则下MSI-H系数：{float(primary['beta_MSI_H']):.6f}。
- HC3 95% CI：[{float(primary['ci95_low_HC3']):.6f}, {float(primary['ci95_high_HC3']):.6f}]。
- 预设负方向单侧置换p：{float(primary['p_one_sided_prespecified_negative']):.6f}；双侧p：{float(primary['p_two_sided']):.6f}。
- 留一患者负方向稳定率：{float(primary['loo_negative_fraction']):.3f}。

该结果只用于判断冻结结果是否明显依赖TMT plex。由于校正方案是在看到冻结结果后制定的，不能把它当作新的独立确认。
"""
    (RESULT / "node_level_plex_correction_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
