"""Post hoc interpretation checks for the frozen CPTAC edge result.

These analyses are deliberately separated from the prespecified confirmation.
They ask whether the MSI-H coefficient is attenuated after conditioning on the
two endpoint abundance changes and whether it is fragile to TMT plex structure.
Because endpoint abundance is part of the curvature construction, those models
are descriptive decompositions, not causal confounder-adjusted estimates.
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
    build_design,
    build_node_matrices,
    fit_linear_stats,
    freedman_lane,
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


def append_rank_safe(
    base: np.ndarray, base_names: list[str], extras: list[tuple[str, np.ndarray]]
) -> tuple[np.ndarray, list[str], list[str]]:
    matrix = base.copy()
    names = list(base_names)
    dropped: list[str] = []
    rank = np.linalg.matrix_rank(matrix)
    for name, values in extras:
        candidate = np.column_stack((matrix, np.asarray(values, dtype=float)))
        new_rank = np.linalg.matrix_rank(candidate)
        if new_rank > rank:
            matrix = candidate
            names.append(name)
            rank = new_rank
        else:
            dropped.append(name)
    return matrix, names, dropped


def model_result(
    model: str,
    variant: str,
    y: np.ndarray,
    base: np.ndarray,
    base_names: list[str],
    extras: list[tuple[str, np.ndarray]],
    permutations: np.ndarray,
) -> dict[str, object]:
    full, names, dropped = append_rank_safe(base, base_names, extras)
    reduced = np.delete(full, 1, axis=1)
    stats = fit_linear_stats(y, full)
    p_one, p_two, perm_min, perm_max = freedman_lane(
        y, full, reduced, permutations, float(stats.t_ols[0])
    )
    xtx_inv = np.linalg.pinv(full.T @ full)
    leverage = np.sum(full * (full @ xtx_inv), axis=1)
    return {
        "variant": variant,
        "model": model,
        "analysis_role": "post hoc descriptive sensitivity",
        "n": len(y),
        "column_count": full.shape[1],
        "rank": stats.rank,
        "residual_dof": stats.dof,
        "maximum_leverage": float(np.max(leverage)),
        "beta_MSI_H": float(stats.beta[0]),
        "se_HC3": float(stats.se_hc3[0]),
        "ci95_low_HC3": float(stats.ci_low[0]),
        "ci95_high_HC3": float(stats.ci_high[0]),
        "t_OLS": float(stats.t_ols[0]),
        "p_one_sided_negative_Freedman_Lane": p_one,
        "p_two_sided_Freedman_Lane": p_two,
        "permuted_t_min": perm_min,
        "permuted_t_max": perm_max,
        "retained_columns": "|".join(names),
        "rank_redundant_columns_dropped": "|".join(dropped),
    }


def main() -> None:
    patient = pd.read_csv(RESULT / "patient_curvature.tsv", sep="\t")
    primary = patient.loc[patient["included_primary_model"]].reset_index(drop=True)
    _, _, _, genes = topology_and_gene_names()
    cases, normal, tumor, _, _ = build_node_matrices(genes)
    case_position = {case: index for index, case in enumerate(cases)}
    ordered_positions = np.asarray([case_position[case] for case in primary["case_id"]], dtype=int)
    delta_rif1 = (
        tumor[genes.index("RIF1"), ordered_positions]
        - normal[genes.index("RIF1"), ordered_positions]
    )
    delta_ube2n = (
        tumor[genes.index("UBE2N"), ordered_positions]
        - normal[genes.index("UBE2N"), ordered_positions]
    )
    if not np.all(np.isfinite(delta_rif1)) or not np.all(np.isfinite(delta_ube2n)):
        raise ValueError("RIF1/UBE2N abundance deltas unexpectedly contain missing values")

    primary["delta_log2_RIF1_protein"] = delta_rif1
    primary["delta_log2_UBE2N_protein"] = delta_ube2n
    pair_map = pd.read_csv(AUDIT / "pdc_tmt_paired_case_map.tsv", sep="\t")
    pair_map = pair_map.loc[pair_map["included_primary_model"]].set_index("case_id")
    if set(primary["case_id"]) != set(pair_map.index):
        raise ValueError("PDC TMT map and primary analysis case sets differ")
    primary["tumor_plex"] = [pair_map.at[case, "tumor_plex"] for case in primary["case_id"]]
    primary["normal_plex"] = [pair_map.at[case, "normal_plex"] for case in primary["case_id"]]
    write_tsv(
        RESULT / "posthoc_endpoint_and_plex_patient_data.tsv",
        primary.to_dict(orient="records"),
    )

    base, _, base_names = build_design(primary)
    permutations = permutation_indices(len(primary))
    endpoint_extras = {
        "frozen_covariates_only": [],
        "plus_RIF1_abundance_delta": [("delta_log2_RIF1_protein", delta_rif1)],
        "plus_UBE2N_abundance_delta": [("delta_log2_UBE2N_protein", delta_ube2n)],
        "plus_both_endpoint_abundance_deltas": [
            ("delta_log2_RIF1_protein", delta_rif1),
            ("delta_log2_UBE2N_protein", delta_ube2n),
        ],
    }
    tumor_dummies = pd.get_dummies(primary["tumor_plex"], prefix="tumor_plex", drop_first=True, dtype=float)
    normal_dummies = pd.get_dummies(primary["normal_plex"], prefix="normal_plex", drop_first=True, dtype=float)
    plex_extras = [(name, tumor_dummies[name].to_numpy()) for name in tumor_dummies]
    plex_extras += [(name, normal_dummies[name].to_numpy()) for name in normal_dummies]
    all_models = dict(endpoint_extras)
    all_models["plus_tumor_and_normal_plex_fixed_effects"] = plex_extras
    all_models["plus_both_endpoints_and_plex_fixed_effects"] = (
        endpoint_extras["plus_both_endpoint_abundance_deltas"] + plex_extras
    )

    rows: list[dict[str, object]] = []
    for variant in ("floor_z_minus_3", "neutral_z_0"):
        y = primary[f"delta_RIF1_UBE2N_{variant}"].to_numpy(dtype=float)
        for model, extras in all_models.items():
            rows.append(model_result(model, variant, y, base, base_names, extras, permutations))
    write_tsv(RESULT / "posthoc_endpoint_and_plex_models.tsv", rows)

    leave_plex_rows: list[dict[str, object]] = []
    all_plexes = sorted(set(primary["tumor_plex"]) | set(primary["normal_plex"]))
    for variant in ("floor_z_minus_3", "neutral_z_0"):
        y_all = primary[f"delta_RIF1_UBE2N_{variant}"].to_numpy(dtype=float)
        for plex in all_plexes:
            keep = ((primary["tumor_plex"] != plex) & (primary["normal_plex"] != plex)).to_numpy()
            subset = primary.loc[keep].reset_index(drop=True)
            full, _, _ = build_design(subset)
            beta = float(fit_linear_stats(y_all[keep], full).beta[0])
            leave_plex_rows.append(
                {
                    "variant": variant,
                    "omitted_plex": plex,
                    "n_retained": int(np.sum(keep)),
                    "beta_MSI_H": beta,
                    "negative_direction": beta < 0,
                }
            )
    write_tsv(RESULT / "leave_one_plex_out.tsv", leave_plex_rows)

    def get(variant: str, model: str) -> dict[str, object]:
        return next(row for row in rows if row["variant"] == variant and row["model"] == model)

    frozen = get("floor_z_minus_3", "frozen_covariates_only")
    both = get("floor_z_minus_3", "plus_both_endpoint_abundance_deltas")
    plex = get("floor_z_minus_3", "plus_tumor_and_normal_plex_fixed_effects")
    both_plex = get("floor_z_minus_3", "plus_both_endpoints_and_plex_fixed_effects")
    floor_loo = [row for row in leave_plex_rows if row["variant"] == "floor_z_minus_3"]
    summary = {
        "analysis_role": "post hoc descriptive sensitivity; does not replace frozen confirmation",
        "frozen_beta": frozen["beta_MSI_H"],
        "both_endpoint_adjusted_beta": both["beta_MSI_H"],
        "both_endpoint_adjusted_ci95": [both["ci95_low_HC3"], both["ci95_high_HC3"]],
        "both_endpoint_adjusted_p_one_sided": both["p_one_sided_negative_Freedman_Lane"],
        "plex_fixed_effect_beta": plex["beta_MSI_H"],
        "plex_fixed_effect_ci95": [plex["ci95_low_HC3"], plex["ci95_high_HC3"]],
        "plex_fixed_effect_p_one_sided": plex["p_one_sided_negative_Freedman_Lane"],
        "both_endpoint_and_plex_beta": both_plex["beta_MSI_H"],
        "both_endpoint_and_plex_ci95": [both_plex["ci95_low_HC3"], both_plex["ci95_high_HC3"]],
        "both_endpoint_and_plex_p_one_sided": both_plex["p_one_sided_negative_Freedman_Lane"],
        "leave_one_plex_out_negative_fraction": float(np.mean([row["negative_direction"] for row in floor_loo])),
        "leave_one_plex_out_beta_range": [
            float(min(row["beta_MSI_H"] for row in floor_loo)),
            float(max(row["beta_MSI_H"] for row in floor_loo)),
        ],
        "interpretation_guardrail": (
            "Endpoint-conditioned estimates are descriptive because RIF1 and UBE2N abundances "
            "are inputs to the curvature. Plex fixed-effect models have many parameters and are "
            "stress tests, not replacements for the prespecified HC3/Freedman-Lane analysis."
        ),
    }
    (RESULT / "posthoc_sensitivity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    attenuation = 100.0 * (1.0 - abs(float(both["beta_MSI_H"])) / abs(float(frozen["beta_MSI_H"])))
    report = f"""# CPTAC端点蛋白与TMT plex事后敏感性分析

## 目的与边界

冻结检验已经完成，本文件不改变其阳性/阴性判定。这里回答两个解释问题：曲率差异能否被RIF1或UBE2N自身丰度变化解释，以及结果是否由某一个TMT plex驱动。

## 端点蛋白条件模型

- 原冻结模型MSI-H系数：{float(frozen['beta_MSI_H']):.6f}。
- 同时加入RIF1和UBE2N的肿瘤减癌旁蛋白变化后：{float(both['beta_MSI_H']):.6f}，HC3 95% CI [{float(both['ci95_low_HC3']):.6f}, {float(both['ci95_high_HC3']):.6f}]，单侧置换p={float(both['p_one_sided_negative_Freedman_Lane']):.6f}。
- 系数绝对值相对变化约{attenuation:.1f}%。

这不是通常意义上的“校正混杂”：两个端点丰度本来就是曲率计算的输入。它只能说明命名边的几何差异中，有多少与端点丰度变化共同出现，不能证明或否定因果机制。

## TMT plex压力测试

- 同时加入肿瘤plex和癌旁plex固定效应后，MSI-H系数为{float(plex['beta_MSI_H']):.6f}，HC3 95% CI [{float(plex['ci95_low_HC3']):.6f}, {float(plex['ci95_high_HC3']):.6f}]，单侧置换p={float(plex['p_one_sided_negative_Freedman_Lane']):.6f}。
- 每次剔除一个plex及其涉及的患者，负方向保持率为{float(summary['leave_one_plex_out_negative_fraction']):.3f}；系数范围[{summary['leave_one_plex_out_beta_range'][0]:.6f}, {summary['leave_one_plex_out_beta_range'][1]:.6f}]。

固定效应模型参数很多、剩余自由度较少，只是压力测试。论文中应把冻结检验作为主结果，把本分析用于限定解释。
"""
    (RESULT / "posthoc_endpoint_and_plex_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
