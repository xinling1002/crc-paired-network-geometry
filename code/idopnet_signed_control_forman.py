"""Signed-control Forman--Ricci curvature for exported IDOPnet networks.

The implementation follows the directed signed-control construction in
Pouryahya, Mathews, and Tannenbaum (arXiv:1712.02943).  For an edge e=u->v,
only edges entering u and edges leaving v are directionally consistent.
The contribution of a consistent neighbor f is multiplied by s(e)s(f):
neighbors with the same control sign retain the ordinary negative Forman
term, whereas neighbors with opposite control signs reverse that term.

IDOPnet ``weight`` signs are treated as positive/negative control labels only
for a mathematical sensitivity analysis.  They are data-derived signed
associations and must not be reported as experimentally established
activation or inhibition.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "idopnet_signed_control_forman"

DATASETS = {
    "bulk": ROOT
    / "07_network_edge_tables_export"
    / "07_network_edge_tables_export",
    "singlecell": ROOT
    / "Singlecell_IDOP_network_edge_tables_export"
    / "Singlecell_IDOP_network_edge_tables_export",
}

GROUPS = ("dMMR-N", "dMMR-T", "pMMR-N", "pMMR-T")
TARGET_GENES = (
    "RIF1",
    "UBE2N",
    "MLH1",
    "MSH2",
    "MSH6",
    "PMS2",
    "DDB1",
    "XPA",
    "ARIH1",
    "SUMO1",
    "PIAS1",
    "LYN",
    "PIK3C3",
)


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    raw_weight: float
    strength: float
    sign: int


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_float(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def read_edges(path: Path) -> tuple[list[Edge], dict[str, int | float]]:
    """Read, validate, and collapse duplicate directed arcs by mean weight."""
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    raw_rows = 0
    self_loops = 0
    sign_mismatches = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_rows += 1
            source = str(row.get("source", "")).strip()
            target = str(row.get("target", "")).strip()
            weight = safe_float(row.get("weight"))
            if not source or not target or not math.isfinite(weight) or weight == 0:
                continue
            if source == target:
                self_loops += 1
                continue
            label = str(row.get("sign", "")).strip().lower()
            expected = 1 if weight > 0 else -1
            if label and label not in ({"positive"} if expected > 0 else {"negative"}):
                sign_mismatches += 1
            grouped[(source, target)].append(weight)

    collapsed: list[tuple[str, str, float]] = []
    zero_after_collapse = 0
    for (source, target), values in sorted(grouped.items()):
        weight = float(np.mean(values))
        if weight == 0 or not math.isfinite(weight):
            zero_after_collapse += 1
            continue
        collapsed.append((source, target, weight))

    strengths = np.asarray([abs(weight) for _, _, weight in collapsed], dtype=float)
    median_strength = float(np.median(strengths)) if len(strengths) else math.nan
    if not math.isfinite(median_strength) or median_strength <= 0:
        raise ValueError(f"No positive finite median strength in {path}")

    edges = [
        Edge(source, target, weight, abs(weight) / median_strength, 1 if weight > 0 else -1)
        for source, target, weight in collapsed
    ]
    pairs = {(edge.source, edge.target) for edge in edges}
    reciprocal_arcs = sum((target, source) in pairs for source, target in pairs)
    nodes = {node for edge in edges for node in (edge.source, edge.target)}
    qc: dict[str, int | float] = {
        "raw_rows": raw_rows,
        "directed_edges": len(edges),
        "nodes": len(nodes),
        "duplicate_rows": raw_rows - len(grouped) - self_loops,
        "self_loops_removed": self_loops,
        "zero_after_collapse": zero_after_collapse,
        "sign_label_mismatches": sign_mismatches,
        "positive_edges": sum(edge.sign > 0 for edge in edges),
        "negative_edges": sum(edge.sign < 0 for edge in edges),
        "reciprocal_arcs": reciprocal_arcs,
        "median_abs_weight_raw": median_strength,
    }
    return edges, qc


def curvature_rows(edges: list[Edge]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Return edge and node signed-control Forman summaries."""
    incoming: dict[str, list[int]] = defaultdict(list)
    outgoing: dict[str, list[int]] = defaultdict(list)
    incident: dict[str, list[int]] = defaultdict(list)
    for index, edge in enumerate(edges):
        outgoing[edge.source].append(index)
        incoming[edge.target].append(index)
        incident[edge.source].append(index)
        incident[edge.target].append(index)

    node_weight: dict[str, float] = {}
    for node, indices in incident.items():
        node_weight[node] = float(np.mean([edges[index].strength for index in indices]))

    edge_rows: list[dict[str, object]] = []
    for index, edge in enumerate(edges):
        entering_source = incoming.get(edge.source, [])
        leaving_target = outgoing.get(edge.target, [])
        n_consistent = len(entering_source) + len(leaving_target)

        same_sign = sum(
            edge.sign == edges[other].sign
            for other in (*entering_source, *leaving_target)
        )
        opposite_sign = n_consistent - same_sign

        # With unit vertex/edge weights, the signed-control formula reduces to
        # 2 - sum_f s(e)s(f) over directionally consistent neighboring arcs.
        directed_unweighted = 2.0 - n_consistent
        signed_unweighted = 2.0 - same_sign + opposite_sign

        wu = node_weight[edge.source]
        wv = node_weight[edge.target]
        we = edge.strength
        directed_weighted = wu + wv
        signed_weighted = wu + wv
        for other in entering_source:
            neighbor = edges[other]
            contribution = wu * math.sqrt(we / neighbor.strength)
            directed_weighted -= contribution
            signed_weighted -= edge.sign * neighbor.sign * contribution
        for other in leaving_target:
            neighbor = edges[other]
            contribution = wv * math.sqrt(we / neighbor.strength)
            directed_weighted -= contribution
            signed_weighted -= edge.sign * neighbor.sign * contribution

        edge_rows.append(
            {
                "source": edge.source,
                "target": edge.target,
                "raw_weight": edge.raw_weight,
                "normalized_strength": edge.strength,
                "sign": "positive" if edge.sign > 0 else "negative",
                "source_indegree": len(entering_source),
                "target_outdegree": len(leaving_target),
                "consistent_neighbors": n_consistent,
                "same_sign_neighbors": same_sign,
                "opposite_sign_neighbors": opposite_sign,
                "directed_forman_unweighted": directed_unweighted,
                "signed_control_forman_unweighted": signed_unweighted,
                "directed_forman_weighted": directed_weighted,
                "signed_control_forman_weighted": signed_weighted,
                "signed_minus_directed_unweighted": signed_unweighted
                - directed_unweighted,
                "signed_minus_directed_weighted": signed_weighted
                - directed_weighted,
            }
        )

    node_rows: list[dict[str, object]] = []
    for node in sorted(incident):
        indices = incident[node]
        node_edge_rows = [edge_rows[index] for index in indices]
        row: dict[str, object] = {
            "node": node,
            "in_degree": len(incoming.get(node, [])),
            "out_degree": len(outgoing.get(node, [])),
            "incident_degree": len(indices),
            "node_weight_mean_incident_strength": node_weight[node],
        }
        for metric in (
            "directed_forman_unweighted",
            "signed_control_forman_unweighted",
            "directed_forman_weighted",
            "signed_control_forman_weighted",
        ):
            values = np.asarray([float(edge_row[metric]) for edge_row in node_edge_rows])
            row[f"sum_{metric}"] = float(np.sum(values))
            row[f"mean_{metric}"] = float(np.mean(values))
        node_rows.append(row)
    return edge_rows, node_rows


def describe(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=float)
    if len(array) == 0:
        return {"mean": math.nan, "median": math.nan, "sd": math.nan}
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "sd": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
    }


def graph_summary(
    dataset: str,
    level: str,
    module: str,
    group: str,
    path: Path,
    qc: dict[str, int | float],
    edge_rows: list[dict[str, object]],
) -> dict[str, object]:
    row: dict[str, object] = {
        "dataset": dataset,
        "level": level,
        "module": module,
        "group": group,
        "input_file": str(path.relative_to(ROOT)),
        "input_sha256": sha256(path),
        **qc,
    }
    for metric in (
        "directed_forman_unweighted",
        "signed_control_forman_unweighted",
        "directed_forman_weighted",
        "signed_control_forman_weighted",
        "signed_minus_directed_unweighted",
        "signed_minus_directed_weighted",
    ):
        stats = describe(float(edge_row[metric]) for edge_row in edge_rows)
        row[f"mean_{metric}"] = stats["mean"]
        row[f"median_{metric}"] = stats["median"]
        row[f"sd_{metric}"] = stats["sd"]
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    if path.suffix == ".gz":
        handle_context = gzip.open(path, mode="wt", encoding="utf-8", newline="")
    else:
        handle_context = path.open(mode="w", encoding="utf-8", newline="")
    with handle_context as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def comparison_rows(summary_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    indexed = {
        (str(row["dataset"]), str(row["level"]), str(row["module"]), str(row["group"])): row
        for row in summary_rows
    }
    graph_keys = sorted({key[:3] for key in indexed})
    metrics = (
        "directed_edges",
        "positive_edges",
        "negative_edges",
        "mean_directed_forman_unweighted",
        "mean_signed_control_forman_unweighted",
        "mean_directed_forman_weighted",
        "mean_signed_control_forman_weighted",
        "mean_signed_minus_directed_unweighted",
        "mean_signed_minus_directed_weighted",
    )
    output: list[dict[str, object]] = []
    for dataset, level, module in graph_keys:
        group_rows = {
            group: indexed.get((dataset, level, module, group)) for group in GROUPS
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
                    "metric": metric,
                    **values,
                    "dMMR_T_minus_N": d_delta,
                    "pMMR_T_minus_N": p_delta,
                    "interaction": d_delta - p_delta,
                }
            )
    return output


def node_comparison_rows(node_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metrics = (
        "incident_degree",
        "mean_signed_control_forman_unweighted",
        "mean_signed_control_forman_weighted",
        "sum_signed_control_forman_unweighted",
        "sum_signed_control_forman_weighted",
    )
    indexed = {
        (
            str(row["dataset"]),
            str(row["level"]),
            str(row["module"]),
            str(row["group"]),
            str(row["node"]),
        ): row
        for row in node_rows
    }
    keys = sorted({(key[0], key[1], key[2], key[4]) for key in indexed})
    output: list[dict[str, object]] = []
    for dataset, level, module, node in keys:
        if node not in TARGET_GENES:
            continue
        group_rows = {
            group: indexed.get((dataset, level, module, group, node)) for group in GROUPS
        }
        for metric in metrics:
            values: dict[str, float] = {}
            complete = True
            for group in GROUPS:
                row = group_rows[group]
                if row is None:
                    complete = False
                    values[group] = math.nan
                else:
                    values[group] = float(row[metric])
            d_delta = values["dMMR-T"] - values["dMMR-N"] if complete else math.nan
            p_delta = values["pMMR-T"] - values["pMMR-N"] if complete else math.nan
            output.append(
                {
                    "dataset": dataset,
                    "level": level,
                    "module": module,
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


def fmt(value: object, digits: int = 4) -> str:
    number = safe_float(value)
    return "NA" if not math.isfinite(number) else f"{number:.{digits}f}"


def build_report(
    output: Path,
    summary_rows: list[dict[str, object]],
    comparisons: list[dict[str, object]],
    target_comparisons: list[dict[str, object]],
) -> None:
    # The unweighted special case is primary for these exports because a
    # sizeable near-zero coefficient mode makes raw weighted ratios unstable.
    metric = "mean_signed_control_forman_unweighted"
    coarse = [row for row in comparisons if row["level"] == "coarse" and row["metric"] == metric]
    internal = [row for row in comparisons if row["level"] == "internal" and row["metric"] == metric]
    top_internal = sorted(internal, key=lambda row: abs(float(row["interaction"])), reverse=True)[:20]
    target_primary = [
        row
        for row in target_comparisons
        if row["metric"] == "mean_signed_control_forman_unweighted"
        and bool(row["complete_four_groups"])
    ]
    target_primary.sort(key=lambda row: abs(float(row["interaction"])), reverse=True)

    lines = [
        "# IDOPnet signed-control Forman--Ricci curvature 分析\n",
        "## 1. 这次计算与上一版有什么不同？\n",
        "上一版增强型 Forman 只使用无向拓扑，正负号只做计数，没有进入曲率公式。"
        "本次按 Pouryahya、Mathews 与 Tannenbaum 提出的 directed signed-control Forman 构造，"
        "同时使用 `source -> target` 的方向和 `sign` 的正负控制标签。\n",
        "必须注意：IDOPnet 的符号来自数据驱动边权。除非原始建模文档另有因果识别依据，"
        "这里的 positive/negative 只能解释为正/负方向关联，不能直接称为实验确认的激活/抑制。\n",
        "## 2. 精确定义\n",
        "对中心边 `e = u -> v`，只考虑两类方向一致邻边：进入 `u` 的边，以及离开 `v` 的边。"
        "设控制符号 `s(e) in {+1,-1}`。若邻边 `f` 与 `e` 同号，`s(e)s(f)=+1`，保留普通 Forman 的负贡献；"
        "若异号，`s(e)s(f)=-1`，该贡献反号。\n",
        "无权 signed-control 版本为：\n",
        "`F_SC(e)=2-s(e)*sum_{f enters u}s(f)-s(e)*sum_{g leaves v}s(g)`.\n",
        "加权版本把 `abs(weight)` 作为正的控制强度，并除以每张图的非零强度中位数。"
        "节点权定义为该节点所有入边和出边归一化强度的平均值。这样保留相对强弱，同时降低四组整体尺度差异。\n",
        "本数据的边权另有明显的近零数值层，未经剪枝的加权公式会被强度比放大；"
        "因此正文以无权 signed-control 版本为主，加权版只作数值诊断，另用阈值审计。\n",
        "比较量始终是：\n",
        "`interaction = (dMMR-T - dMMR-N) - (pMMR-T - pMMR-N)`.\n",
        "## 3. coarse 模块网络结果（无权 signed-control）\n",
        "| dataset | dMMR T-N | pMMR T-N | interaction |\n",
        "|---|---:|---:|---:|\n",
    ]
    for row in coarse:
        lines.append(
            f"| {row['dataset']} | {fmt(row['dMMR_T_minus_N'])} | "
            f"{fmt(row['pMMR_T_minus_N'])} | {fmt(row['interaction'])} |\n"
        )

    lines.extend(
        [
            "\n正 interaction 表示 dMMR 的肿瘤相关 signed-control curvature 变化比 pMMR 更正；"
            "负值表示更负。它描述方向与符号组成的局部控制几何变化，不自动等价于功能增强、稳健性或治疗反应。\n",
            "## 4. internal 模块中变化最大的结果\n",
            "| rank | dataset | module | dMMR T-N | pMMR T-N | interaction |\n",
            "|---:|---|---|---:|---:|---:|\n",
        ]
    )
    for rank, row in enumerate(top_internal, 1):
        lines.append(
            f"| {rank} | {row['dataset']} | {row['module']} | "
            f"{fmt(row['dMMR_T_minus_N'])} | {fmt(row['pMMR_T_minus_N'])} | "
            f"{fmt(row['interaction'])} |\n"
        )

    lines.extend(
        [
            "\n## 5. RIF1、UBE2N 与MMR相关节点\n",
            "下表使用节点相邻边 signed-control 曲率的平均值。只有节点在四组对应模块中均出现时才计算 interaction。\n",
            "| dataset | module | node | dMMR T-N | pMMR T-N | interaction |\n",
            "|---|---|---|---:|---:|---:|\n",
        ]
    )
    for row in target_primary:
        lines.append(
            f"| {row['dataset']} | {row['module']} | {row['node']} | "
            f"{fmt(row['dMMR_T_minus_N'])} | {fmt(row['pMMR_T_minus_N'])} | "
            f"{fmt(row['interaction'])} |\n"
        )

    lines.extend(
        [
            "\n## 6. 统计与解释边界\n",
            "- 这些是四张 group-level 网络的描述性对比，不是 62 位患者逐人的曲率，因此没有患者级标准误、置信区间或置换 p 值。\n",
            "- `source -> target` 被按导出方向使用；但目前边表本身没有附带证明该方向为因果调控方向的元数据。\n",
            "- 正负 weight 被当作 signed-control 标签是一项合理的数学敏感性分析，不足以把负边称为抑制、正边称为激活。\n",
            "- weighted signed-control Forman 对极弱边与边筛选规则敏感，因此同时输出无权版本和普通 directed Forman 作为审计对照。\n",
            "- 未剪枝加权版出现异常大数量级，不应据其排名作生物学解释；请以 `threshold_sensitivity_report.md` 为准。\n",
            "- 本结果不能替代 Reactome 2-hop 患者级 ORCO 的严格统计主分析。\n",
            "## 7. 输出文件\n",
            "- `graph_summary.csv`：每张图的规模、符号、方向与四种 Forman 汇总。\n",
            "- `group_comparisons.csv`：所有 coarse/internal 模块的 T-N 与交互效应。\n",
            "- `target_node_comparisons.csv`：RIF1、UBE2N、MMR及相关节点。\n",
            "- `edge_curvature_all.csv.gz`：全部边级曲率。\n",
            "- `node_curvature_all.csv.gz`：全部节点级曲率。\n",
            "- `run_manifest.json`：输入哈希、定义和运行参数。\n",
        ]
    )
    (output / "signed_control_forman_report.md").write_text("".join(lines), encoding="utf-8")


def iter_graph_files(dataset_root: Path) -> Iterable[tuple[str, str, str, Path]]:
    for group in GROUPS:
        path = dataset_root / "01_coarse" / f"{group}_coarse_edges.csv"
        if path.exists():
            yield "coarse", "ALL", group, path
    internal_root = dataset_root / "02_internal"
    for module_dir in sorted(internal_root.glob("M*"), key=lambda path: int(path.name[1:])):
        if not module_dir.is_dir():
            continue
        module = module_dir.name
        for group in GROUPS:
            path = module_dir / f"{group}_{module}_edges.csv"
            if path.exists():
                yield "internal", module, group, path


def self_test() -> None:
    single = [Edge("u", "v", 1.0, 1.0, 1)]
    edge_rows, _ = curvature_rows(single)
    assert edge_rows[0]["directed_forman_unweighted"] == 2
    assert edge_rows[0]["signed_control_forman_unweighted"] == 2
    assert abs(float(edge_rows[0]["signed_control_forman_weighted"]) - 2.0) < 1e-12

    positive_chain = [
        Edge("a", "u", 1.0, 1.0, 1),
        Edge("u", "v", 1.0, 1.0, 1),
        Edge("v", "b", 1.0, 1.0, 1),
    ]
    rows, _ = curvature_rows(positive_chain)
    center = next(row for row in rows if row["source"] == "u" and row["target"] == "v")
    assert center["directed_forman_unweighted"] == 0
    assert center["signed_control_forman_unweighted"] == 0
    assert abs(float(center["signed_control_forman_weighted"])) < 1e-12

    mixed_chain = [
        Edge("a", "u", -1.0, 1.0, -1),
        Edge("u", "v", 1.0, 1.0, 1),
        Edge("v", "b", 1.0, 1.0, 1),
    ]
    rows, _ = curvature_rows(mixed_chain)
    center = next(row for row in rows if row["source"] == "u" and row["target"] == "v")
    assert center["directed_forman_unweighted"] == 0
    assert center["signed_control_forman_unweighted"] == 2
    assert abs(float(center["signed_control_forman_weighted"]) - 2.0) < 1e-12


def run(output: Path) -> None:
    self_test()
    output.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    all_edge_rows: list[dict[str, object]] = []
    all_node_rows: list[dict[str, object]] = []
    input_manifest: list[dict[str, object]] = []

    for dataset, dataset_root in DATASETS.items():
        if not dataset_root.exists():
            raise FileNotFoundError(dataset_root)
        for level, module, group, path in iter_graph_files(dataset_root):
            edges, qc = read_edges(path)
            edge_rows, node_rows = curvature_rows(edges)
            summary_rows.append(
                graph_summary(dataset, level, module, group, path, qc, edge_rows)
            )
            prefix = {
                "dataset": dataset,
                "level": level,
                "module": module,
                "group": group,
            }
            all_edge_rows.extend({**prefix, **row} for row in edge_rows)
            all_node_rows.extend({**prefix, **row} for row in node_rows)
            input_manifest.append(
                {
                    **prefix,
                    "path": str(path.relative_to(ROOT)),
                    "sha256": sha256(path),
                    **qc,
                }
            )

    comparisons = comparison_rows(summary_rows)
    target_comparisons = node_comparison_rows(all_node_rows)
    write_csv(output / "graph_summary.csv", summary_rows)
    write_csv(output / "group_comparisons.csv", comparisons)
    write_csv(output / "target_node_comparisons.csv", target_comparisons)
    write_csv(output / "edge_curvature_all.csv.gz", all_edge_rows)
    write_csv(output / "node_curvature_all.csv.gz", all_node_rows)
    build_report(output, summary_rows, comparisons, target_comparisons)

    manifest = {
        "analysis": "IDOPnet directed signed-control Forman--Ricci curvature",
        "definition_source": "Pouryahya, Mathews, Tannenbaum, arXiv:1712.02943",
        "direction_assumption": "CSV source is treated as regulator/source and target as affected/target",
        "sign_assumption": "sign(weight) is used as a positive/negative control label for sensitivity analysis",
        "strength": "abs(weight) divided by within-graph median positive abs(weight)",
        "node_weight": "mean normalized strength over all incident incoming and outgoing arcs",
        "comparison": "(dMMR-T - dMMR-N) - (pMMR-T - pMMR-N)",
        "statistical_scope": "descriptive group-level; no patient-level p-values",
        "graph_count": len(summary_rows),
        "edge_output_rows": len(all_edge_rows),
        "node_output_rows": len(all_node_rows),
        "inputs": input_manifest,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--test-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    self_test()
    if args.test_only:
        print("signed-control Forman self-tests passed")
    else:
        run(args.output.resolve())
        print(f"wrote signed-control Forman outputs to {args.output.resolve()}")
