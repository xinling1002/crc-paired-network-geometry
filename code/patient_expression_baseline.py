#!/usr/bin/env python
"""Matched expression baselines for the frozen patient-level curvature analysis.

This is an exploratory incremental-value audit.  It applies the same patient
pairing, nuisance model and Freedman--Lane permutations to (i) node log weights
and (ii) the mean log-weight change of each edge's two endpoints.  It then
compares these ordinary expression effects with the frozen primary curvature
effects.  It does not claim that endpoint averaging is a complete alternative
biological model.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from patient_level_curvature import (
    benjamini_hochberg,
    file_sha256,
    fit_linear_stats,
    freedman_lane,
    group_mean,
    leave_one_out_beta,
    make_design,
    make_stratified_permutations,
    prepare_data,
    sample_is_usable,
    write_csv,
)


PRIMARY = "integrated_orco_a0"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def analyze_matrix(
    y: np.ndarray,
    pairs,
    permutation_index: np.ndarray,
) -> tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    full, reduced, _, _ = make_design(pairs)
    statistics = fit_linear_stats(y, full)
    p_value, p_max = freedman_lane(
        y, full, reduced, permutation_index, statistics.t_ols
    )
    q_value = benjamini_hochberg(p_value)
    loo = leave_one_out_beta(y, pairs)
    sign_stability = np.mean(
        np.sign(loo) == np.sign(statistics.beta)[None, :], axis=0
    )
    return statistics, p_value, q_value, p_max, sign_stability


def scatter_svg(
    path: Path,
    expression_beta: np.ndarray,
    curvature_beta: np.ndarray,
    genes: list[tuple[str, str]],
) -> None:
    width, height = 760, 650
    margin = 75
    x_limit = float(np.max(np.abs(expression_beta))) * 1.08
    y_limit = float(np.max(np.abs(curvature_beta))) * 1.08

    def x_position(value: float) -> float:
        return margin + (value + x_limit) * (width - 2 * margin) / (2 * x_limit)

    def y_position(value: float) -> float:
        return height - margin - (value + y_limit) * (height - 2 * margin) / (2 * y_limit)

    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="380" y="30" text-anchor="middle" font-family="Arial" font-size="19">MMR effect: endpoint expression versus ORC change</text>',
        f'<line x1="{x_position(0):.2f}" y1="{margin}" x2="{x_position(0):.2f}" y2="{height-margin}" stroke="#aaa"/>',
        f'<line x1="{margin}" y1="{y_position(0):.2f}" x2="{width-margin}" y2="{y_position(0):.2f}" stroke="#aaa"/>',
    ]
    target = next(
        (index for index, pair in enumerate(genes) if set(pair) == {"RIF1", "UBE2N"}),
        None,
    )
    for index, (left, right) in enumerate(genes):
        color = "#d62728" if index == target else "#4c78a8"
        radius = 5 if index == target else 2
        items.append(
            f'<circle cx="{x_position(float(expression_beta[index])):.2f}" '
            f'cy="{y_position(float(curvature_beta[index])):.2f}" r="{radius}" '
            f'fill="{color}" fill-opacity="0.68"/>'
        )
        if index == target:
            items.append(
                f'<text x="{x_position(float(expression_beta[index])) + 8:.2f}" '
                f'y="{y_position(float(curvature_beta[index])) - 8:.2f}" '
                f'font-family="Arial" font-size="12">{left}-{right}</text>'
            )
    items.extend(
        [
            f'<text x="{width/2}" y="{height-20}" text-anchor="middle" font-family="Arial" font-size="14">endpoint mean log-weight beta</text>',
            f'<text x="20" y="{height/2}" transform="rotate(-90 20 {height/2})" text-anchor="middle" font-family="Arial" font-size="14">curvature beta</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(items), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", type=Path, default=Path("SampleID_Group.xlsx"))
    parser.add_argument(
        "--reactome",
        type=Path,
        default=Path(
            "references/reactome/reactome.homo_sapiens.interactions.tab-delimited.txt"
        ),
    )
    parser.add_argument(
        "--curvature-root",
        type=Path,
        default=Path("results/patient_level_curvature"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/patient_level_curvature/expression_baseline"),
    )
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260820)
    args = parser.parse_args()

    data = prepare_data(args.xlsx, args.reactome, 2, "missing", False)
    pairs = [pair for pair in data.pairs if sample_is_usable(data, pair, "integrated")]
    archive = np.load(args.curvature_root / PRIMARY / "curvature_arrays.npz")
    expected_patients = archive["patient_id"].astype(str).tolist()
    observed_patients = [pair.patient_id for pair in pairs]
    if observed_patients != expected_patients:
        raise ValueError("Expression and primary-curvature patient order differs")
    curvature_delta = archive["delta"]

    normal_node = np.column_stack(
        [
            np.clip(
                0.5
                * (
                    data.protein_z[:, pair.normal_position]
                    + data.rna_z[:, pair.normal_position]
                ),
                -3.0,
                3.0,
            )
            for pair in pairs
        ]
    ).T
    tumor_node = np.column_stack(
        [
            np.clip(
                0.5
                * (
                    data.protein_z[:, pair.tumor_position]
                    + data.rna_z[:, pair.tumor_position]
                ),
                -3.0,
                3.0,
            )
            for pair in pairs
        ]
    ).T
    node_delta = tumor_node - normal_node
    edge_delta = np.column_stack(
        [0.5 * (node_delta[:, left] + node_delta[:, right]) for left, right in data.edges]
    )

    _, _, onset, design_names = make_design(pairs)
    permutation_index = make_stratified_permutations(
        onset, args.permutations, args.seed + sum(b"expression_baseline")
    )
    node_stats, node_p, node_q, node_max, node_loo = analyze_matrix(
        node_delta, pairs, permutation_index
    )
    edge_stats, edge_p, edge_q, edge_max, edge_loo = analyze_matrix(
        edge_delta, pairs, permutation_index
    )

    node_d = group_mean(node_delta, pairs, "dMMR")
    node_p_mean = group_mean(node_delta, pairs, "pMMR")
    node_rows: list[dict[str, object]] = []
    for index, protein in enumerate(data.nodes):
        node_rows.append(
            {
                "node_index": index,
                "uniprot": protein,
                "gene": data.gene_by_protein[protein],
                "seed_distance": int(data.seed_distance[index]),
                "mean_delta_dMMR": float(node_d[index]),
                "mean_delta_pMMR": float(node_p_mean[index]),
                "beta_MMR_adjusted": float(node_stats.beta[index]),
                "ci95_low_HC3": float(node_stats.ci_low[index]),
                "ci95_high_HC3": float(node_stats.ci_high[index]),
                "p_Freedman_Lane": float(node_p[index]),
                "q_BH_93": float(node_q[index]),
                "p_maxT_FWER": float(node_max[index]),
                "loo_sign_stability": float(node_loo[index]),
            }
        )
    node_rows.sort(key=lambda row: float(row["p_Freedman_Lane"]))
    write_csv(args.out / "node_tests.csv", node_rows)

    primary_rows = {
        int(row["edge_index"]): row
        for row in read_rows(args.curvature_root / PRIMARY / "edge_tests.csv")
    }
    edge_d = group_mean(edge_delta, pairs, "dMMR")
    edge_p_mean = group_mean(edge_delta, pairs, "pMMR")
    edge_rows: list[dict[str, object]] = []
    patient_correlations = np.empty(len(data.edges), dtype=float)
    for index, (left, right) in enumerate(data.edges):
        correlation = float(
            np.corrcoef(edge_delta[:, index], curvature_delta[:, index])[0, 1]
        )
        patient_correlations[index] = correlation
        curvature = primary_rows[index]
        edge_rows.append(
            {
                "edge_index": index,
                "gene_u": data.gene_by_protein[data.nodes[left]],
                "gene_v": data.gene_by_protein[data.nodes[right]],
                "mean_delta_dMMR": float(edge_d[index]),
                "mean_delta_pMMR": float(edge_p_mean[index]),
                "beta_MMR_adjusted": float(edge_stats.beta[index]),
                "ci95_low_HC3": float(edge_stats.ci_low[index]),
                "ci95_high_HC3": float(edge_stats.ci_high[index]),
                "p_Freedman_Lane": float(edge_p[index]),
                "q_BH_640": float(edge_q[index]),
                "p_maxT_FWER": float(edge_max[index]),
                "loo_sign_stability": float(edge_loo[index]),
                "patient_corr_expression_curvature_delta": correlation,
                "curvature_beta_MMR_adjusted": float(curvature["beta_MMR_adjusted"]),
                "curvature_q_BH_640": float(curvature["q_BH_640"]),
                "curvature_p_maxT_FWER": float(curvature["p_maxT_FWER"]),
            }
        )
    edge_rows.sort(key=lambda row: float(row["p_Freedman_Lane"]))
    write_csv(args.out / "edge_activity_tests.csv", edge_rows)

    curvature_beta = np.asarray(
        [float(primary_rows[index]["beta_MMR_adjusted"]) for index in range(len(data.edges))]
    )
    beta_correlation = float(spearmanr(edge_stats.beta, curvature_beta).statistic)
    target_index = next(
        index
        for index, (left, right) in enumerate(data.edges)
        if {data.gene_by_protein[data.nodes[left]], data.gene_by_protein[data.nodes[right]]}
        == {"RIF1", "UBE2N"}
    )
    target = next(row for row in edge_rows if int(row["edge_index"]) == target_index)
    node_bh = int(np.sum(node_q < 0.05))
    edge_bh = int(np.sum(edge_q < 0.05))
    node_fwer = int(np.sum(node_max < 0.05))
    edge_fwer = int(np.sum(edge_max < 0.05))
    summary = [
        "# 普通表达量基线与曲率增量价值审计",
        "",
        "**状态：`exploratory / experimental`。端点平均表达是一个透明基线，不是完整替代模型。**",
        "",
        "## 方法",
        "",
        "- 使用与主要曲率分析完全相同的 62 个患者 N/T 对、EO/LO 与 Tstage 协变量和 10,000 次 Freedman--Lane 置换。",
        "- 节点响应是与 ORCO 权重完全配套的 integrated clipped log-weight 的患者内 T-N 差。",
        "- 边基线是两个端点节点响应的等权平均，不使用图距离、最优运输或曲率。",
        "",
        "## 结果",
        "",
        f"- 93 个节点：BH q<0.05 为 {node_bh} 个；maxT p<0.05 为 {node_fwer} 个。",
        f"- 640 个端点表达边基线：BH q<0.05 为 {edge_bh} 条；maxT p<0.05 为 {edge_fwer} 条。",
        f"- 端点表达 MMR beta 与曲率 MMR beta 的跨边 Spearman 相关为 {beta_correlation:.3f}。",
        f"- 每条边在患者层面的表达变化--曲率变化相关系数：中位数 {float(np.nanmedian(patient_correlations)):.3f}；中位绝对值 {float(np.nanmedian(np.abs(patient_correlations))):.3f}。",
        "",
        "## RIF1--UBE2N",
        "",
        f"- 普通端点表达 beta={float(target['beta_MMR_adjusted']):.6f}，p={float(target['p_Freedman_Lane']):.6f}，q={float(target['q_BH_640']):.6f}，maxT p={float(target['p_maxT_FWER']):.6f}。",
        f"- 同一患者的端点表达 T-N 与曲率 T-N 相关 r={float(target['patient_corr_expression_curvature_delta']):.3f}。",
        f"- 主要曲率 beta={float(target['curvature_beta_MMR_adjusted']):.6f}，q={float(target['curvature_q_BH_640']):.6f}，maxT p={float(target['curvature_p_maxT_FWER']):.6f}。",
        "",
        "## 解释",
        "",
        "若该边的普通端点表达不显著而曲率显著，只说明曲率捕捉到不等同于两个端点平均值的邻域重分配；它仍可能由周围节点表达、细胞组成或技术因素造成，不能直接称为独立机制。正式增量价值还需外部队列和患者级交叉验证。",
        "",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    np.savez_compressed(
        args.out / "expression_arrays.npz",
        normal_node=normal_node,
        tumor_node=tumor_node,
        node_delta=node_delta,
        edge_delta=edge_delta,
        patient_id=np.asarray(observed_patients),
        edge_u=np.asarray([edge[0] for edge in data.edges]),
        edge_v=np.asarray([edge[1] for edge in data.edges]),
        nodes=np.asarray(data.nodes),
    )
    write_csv(
        args.out / "qc.csv",
        [
            {
                "xlsx_sha256": file_sha256(args.xlsx),
                "reactome_sha256": file_sha256(args.reactome),
                "patients": len(pairs),
                "dMMR": sum(pair.mmr == "dMMR" for pair in pairs),
                "pMMR": sum(pair.mmr == "pMMR" for pair in pairs),
                "nodes": len(data.nodes),
                "edges": len(data.edges),
                "permutations": args.permutations,
                "seed": args.seed,
                "design_columns": "|".join(design_names),
            }
        ],
    )
    scatter_svg(
        args.out / "expression_vs_curvature_beta.svg",
        edge_stats.beta,
        curvature_beta,
        [
            (
                data.gene_by_protein[data.nodes[left]],
                data.gene_by_protein[data.nodes[right]],
            )
            for left, right in data.edges
        ],
    )
    print(f"Wrote expression baseline audit to {args.out}")


if __name__ == "__main__":
    main()
