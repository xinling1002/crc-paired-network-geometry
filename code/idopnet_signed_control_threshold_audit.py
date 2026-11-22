"""Threshold audit for IDOPnet signed-control Forman curvature.

Near-zero IDOPnet coefficients have numerically unstable signs and cause the
weighted Forman formula to explode through strength ratios.  This audit
recomputes the exact directed signed-control construction after fixed absolute
weight cutoffs and records whether coarse and target-node conclusions persist.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from idopnet_signed_control_forman import (
    DATASETS,
    DEFAULT_OUTPUT,
    GROUPS,
    TARGET_GENES,
    Edge,
    curvature_rows,
    iter_graph_files,
    read_edges,
    safe_float,
    write_csv,
)


THRESHOLDS = (0.0, 1e-6, 1e-3, 1e-2, 1e-1)


def renormalize(edges: list[Edge], threshold: float) -> list[Edge]:
    retained = [edge for edge in edges if abs(edge.raw_weight) >= threshold]
    if not retained:
        return []
    median = float(np.median([abs(edge.raw_weight) for edge in retained]))
    return [
        Edge(
            edge.source,
            edge.target,
            edge.raw_weight,
            abs(edge.raw_weight) / median,
            edge.sign,
        )
        for edge in retained
    ]


def mean(rows: list[dict[str, object]], metric: str) -> float:
    return float(np.mean([float(row[metric]) for row in rows])) if rows else math.nan


def build_comparisons(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metrics = (
        "directed_edges",
        "mean_signed_control_forman_unweighted",
        "mean_signed_control_forman_weighted",
        "mean_directed_forman_unweighted",
    )
    indexed = {
        (
            str(row["dataset"]),
            str(row["level"]),
            str(row["module"]),
            float(row["threshold"]),
            str(row["group"]),
        ): row
        for row in rows
    }
    keys = sorted({key[:4] for key in indexed})
    output: list[dict[str, object]] = []
    for dataset, level, module, threshold in keys:
        group_rows = {
            group: indexed.get((dataset, level, module, threshold, group))
            for group in GROUPS
        }
        if any(row is None for row in group_rows.values()):
            continue
        for metric in metrics:
            values = {group: float(group_rows[group][metric]) for group in GROUPS}  # type: ignore[index]
            d_delta = values["dMMR-T"] - values["dMMR-N"]
            p_delta = values["pMMR-T"] - values["pMMR-N"]
            output.append(
                {
                    "dataset": dataset,
                    "level": level,
                    "module": module,
                    "threshold": threshold,
                    "metric": metric,
                    **values,
                    "dMMR_T_minus_N": d_delta,
                    "pMMR_T_minus_N": p_delta,
                    "interaction": d_delta - p_delta,
                }
            )
    return output


def build_target_comparisons(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metrics = (
        "incident_degree",
        "mean_signed_control_forman_unweighted",
        "mean_signed_control_forman_weighted",
    )
    indexed = {
        (
            str(row["dataset"]),
            str(row["level"]),
            str(row["module"]),
            float(row["threshold"]),
            str(row["group"]),
            str(row["node"]),
        ): row
        for row in rows
    }
    keys = sorted({(key[0], key[1], key[2], key[3], key[5]) for key in indexed})
    output: list[dict[str, object]] = []
    for dataset, level, module, threshold, node in keys:
        if node not in TARGET_GENES:
            continue
        group_rows = {
            group: indexed.get((dataset, level, module, threshold, group, node))
            for group in GROUPS
        }
        for metric in metrics:
            values = {
                group: (
                    float(group_rows[group][metric])
                    if group_rows[group] is not None
                    else math.nan
                )
                for group in GROUPS
            }
            complete = all(math.isfinite(value) for value in values.values())
            d_delta = values["dMMR-T"] - values["dMMR-N"] if complete else math.nan
            p_delta = values["pMMR-T"] - values["pMMR-N"] if complete else math.nan
            output.append(
                {
                    "dataset": dataset,
                    "level": level,
                    "module": module,
                    "threshold": threshold,
                    "node": node,
                    "metric": metric,
                    **values,
                    "complete_four_groups": complete,
                    "dMMR_T_minus_N": d_delta,
                    "pMMR_T_minus_N": p_delta,
                    "interaction": d_delta - p_delta if complete else math.nan,
                }
            )
    return output


def fmt(value: object) -> str:
    number = safe_float(value)
    return "NA" if not math.isfinite(number) else f"{number:.4f}"


def build_report(
    output: Path,
    comparisons: list[dict[str, object]],
    target_comparisons: list[dict[str, object]],
) -> None:
    coarse = [
        row
        for row in comparisons
        if row["level"] == "coarse"
        and row["metric"] == "mean_signed_control_forman_unweighted"
    ]
    targets = [
        row
        for row in target_comparisons
        if row["metric"] == "mean_signed_control_forman_unweighted"
        and bool(row["complete_four_groups"])
        and row["node"] in {"RIF1", "UBE2N", "MLH1", "MSH2", "MSH6", "PMS2"}
    ]
    lines = [
        "# IDOPnet signed-control Forman 阈值敏感性审计\n",
        "IDOPnet 边权呈明显双峰：一部分边的绝对权重只有约 `1e-10` 到 `1e-6`。"
        "这些边的正负号容易受数值误差影响，并会让加权 Forman 中的强度比值异常放大。"
        "因此在绝对权重阈值 `0, 1e-6, 1e-3, 1e-2, 1e-1` 下重复计算。\n",
        "## coarse 网络：无权 signed-control Forman\n",
        "| dataset | threshold | dMMR T-N | pMMR T-N | interaction |\n",
        "|---|---:|---:|---:|---:|\n",
    ]
    for row in sorted(coarse, key=lambda item: (str(item["dataset"]), float(item["threshold"]))):
        lines.append(
            f"| {row['dataset']} | {float(row['threshold']):g} | "
            f"{fmt(row['dMMR_T_minus_N'])} | {fmt(row['pMMR_T_minus_N'])} | "
            f"{fmt(row['interaction'])} |\n"
        )
    lines.extend(
        [
            "\n## RIF1、UBE2N与MMR核心节点：无权 signed-control Forman\n",
            "| dataset | module | node | threshold | interaction |\n",
            "|---|---|---|---:|---:|\n",
        ]
    )
    for row in sorted(
        targets,
        key=lambda item: (
            str(item["node"]),
            str(item["dataset"]),
            str(item["module"]),
            float(item["threshold"]),
        ),
    ):
        lines.append(
            f"| {row['dataset']} | {row['module']} | {row['node']} | "
            f"{float(row['threshold']):g} | {fmt(row['interaction'])} |\n"
        )
    lines.extend(
        [
            "\n## 审计结论\n",
            "- 无权版本保留方向和符号，是当前最可解释的 signed-control 主结果。\n",
            "- 原始加权版本的绝对值可达极大数量级，说明 IDOPnet 近零系数不适合未经剪枝直接代入加权 Forman。\n",
            "- 如果某个结论随阈值频繁变号，应视为边筛选敏感，不应作生物学主张。\n",
            "- 所有结果仍为 group-level 描述，不能产生患者级显著性。\n",
        ]
    )
    (output / "threshold_sensitivity_report.md").write_text("".join(lines), encoding="utf-8")


def run(output: Path = DEFAULT_OUTPUT) -> None:
    graph_rows: list[dict[str, object]] = []
    target_node_rows: list[dict[str, object]] = []
    for dataset, dataset_root in DATASETS.items():
        for level, module, group, path in iter_graph_files(dataset_root):
            original, _ = read_edges(path)
            for threshold in THRESHOLDS:
                edges = renormalize(original, threshold)
                if not edges:
                    continue
                edge_rows, node_rows = curvature_rows(edges)
                prefix = {
                    "dataset": dataset,
                    "level": level,
                    "module": module,
                    "group": group,
                    "threshold": threshold,
                }
                graph_rows.append(
                    {
                        **prefix,
                        "directed_edges": len(edges),
                        "mean_signed_control_forman_unweighted": mean(
                            edge_rows, "signed_control_forman_unweighted"
                        ),
                        "mean_signed_control_forman_weighted": mean(
                            edge_rows, "signed_control_forman_weighted"
                        ),
                        "mean_directed_forman_unweighted": mean(
                            edge_rows, "directed_forman_unweighted"
                        ),
                    }
                )
                target_node_rows.extend(
                    {**prefix, **row}
                    for row in node_rows
                    if str(row["node"]) in TARGET_GENES
                )
    comparisons = build_comparisons(graph_rows)
    target_comparisons = build_target_comparisons(target_node_rows)
    write_csv(output / "threshold_graph_summary.csv", graph_rows)
    write_csv(output / "threshold_group_comparisons.csv", comparisons)
    write_csv(output / "threshold_target_comparisons.csv", target_comparisons)
    build_report(output, comparisons, target_comparisons)
    print(f"wrote threshold audit to {output.resolve()}")


if __name__ == "__main__":
    run()
