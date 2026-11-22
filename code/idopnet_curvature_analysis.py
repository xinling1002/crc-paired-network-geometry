"""Curvature analysis for exported IDOPnet edge tables.

This script treats the exported IDOPnet CSV files as already constructed
group-level networks.  It does not use patient-level paired samples, so the
outputs are descriptive topology/geometry summaries rather than patient-level
inference.

Definitions used here:
- undirected graph from source--target edge tables;
- signed edge weights are preserved for summaries;
- ORC uses absolute edge weight as connection strength;
- edge length = 1/sqrt(strength / median_positive_strength);
- local random-walk mass uses strength-proportional neighbor probabilities;
- alpha=0.5 for group-level IDOPnet graphs;
- augmented Forman curvature uses the unweighted topology formula
  F#(u,v)=4-deg(u)-deg(v)+3*triangles(u,v).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path


GROUP_ORDER = ["dMMR-T", "dMMR-N", "pMMR-T", "pMMR-N"]
TARGET_GENES = {
    "MLH1",
    "MSH2",
    "MSH6",
    "PMS2",
    "RIF1",
    "UBE2N",
    "DDB1",
    "XPA",
    "ARIH1",
    "BNIP2",
    "MAPK14",
    "CTNNB1",
    "PIAS1",
    "SUMO1",
    "LYN",
    "VAV2",
    "VAV3",
    "BECN1",
    "PIK3C3",
}


@dataclass
class GraphData:
    nodes: list[str]
    node_index: dict[str, int]
    edges: list[tuple[int, int]]
    signed_weight: np.ndarray
    strength: np.ndarray
    sign: list[str]
    duplicate_pairs: int
    self_loops: int
    zero_strength: int


def clean_name(value: str) -> str:
    return str(value).strip()


def read_edge_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_graph(rows: Iterable[dict[str, str]]) -> GraphData:
    pair_weights: dict[tuple[str, str], list[float]] = defaultdict(list)
    pair_signs: dict[tuple[str, str], Counter] = defaultdict(Counter)
    self_loops = 0
    for row in rows:
        source = clean_name(row["source"])
        target = clean_name(row["target"])
        if not source or not target:
            continue
        if source == target:
            self_loops += 1
            continue
        left, right = sorted((source, target))
        try:
            weight = float(row["weight"])
        except ValueError:
            continue
        key = (left, right)
        pair_weights[key].append(weight)
        pair_signs[key][clean_name(row.get("sign", ""))] += 1

    duplicate_pairs = sum(1 for values in pair_weights.values() if len(values) > 1)
    nodes = sorted({node for pair in pair_weights for node in pair})
    node_index = {node: index for index, node in enumerate(nodes)}

    edges: list[tuple[int, int]] = []
    signed_weight: list[float] = []
    strength: list[float] = []
    sign: list[str] = []
    zero_strength = 0
    for left, right in sorted(pair_weights):
        weights = pair_weights[(left, right)]
        mean_weight = float(np.mean(weights))
        edge_strength = abs(mean_weight)
        if edge_strength <= 0 or not math.isfinite(edge_strength):
            zero_strength += 1
            continue
        u, v = node_index[left], node_index[right]
        edges.append((u, v))
        signed_weight.append(mean_weight)
        strength.append(edge_strength)
        if mean_weight > 0:
            sign.append("positive")
        elif mean_weight < 0:
            sign.append("negative")
        else:
            sign.append(pair_signs[(left, right)].most_common(1)[0][0] or "zero")

    return GraphData(
        nodes=nodes,
        node_index=node_index,
        edges=edges,
        signed_weight=np.asarray(signed_weight, dtype=float),
        strength=np.asarray(strength, dtype=float),
        sign=sign,
        duplicate_pairs=duplicate_pairs,
        self_loops=self_loops,
        zero_strength=zero_strength,
    )


def adjacency_sets(graph: GraphData) -> list[set[int]]:
    neighbors = [set() for _ in graph.nodes]
    for u, v in graph.edges:
        neighbors[u].add(v)
        neighbors[v].add(u)
    return neighbors


def augmented_forman(graph: GraphData) -> np.ndarray:
    neighbors = adjacency_sets(graph)
    values = np.empty(len(graph.edges), dtype=float)
    for index, (u, v) in enumerate(graph.edges):
        triangles = len(neighbors[u] & neighbors[v])
        values[index] = 4.0 - len(neighbors[u]) - len(neighbors[v]) + 3.0 * triangles
    return values


def graph_components(graph: GraphData) -> tuple[int, float]:
    n = len(graph.nodes)
    if n == 0:
        return 0, float("nan")
    rows: list[int] = []
    cols: list[int] = []
    for u, v in graph.edges:
        rows.extend([u, v])
        cols.extend([v, u])
    matrix = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    count, labels = connected_components(matrix, directed=False)
    component_sizes = Counter(labels)
    largest = max(component_sizes.values()) if component_sizes else 0
    return int(count), float(largest / n)


def weighted_orc_from_edges(graph: GraphData, alpha: float = 0.5) -> np.ndarray:
    """Exact weighted ORC from signed IDOPnet edge strengths."""
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0,1)")
    n = len(graph.nodes)
    if n == 0 or not graph.edges:
        return np.asarray([], dtype=float)

    finite_strength = graph.strength[np.isfinite(graph.strength) & (graph.strength > 0)]
    if finite_strength.size == 0:
        raise ValueError("No positive edge strengths")
    median_strength = float(np.median(finite_strength))
    if median_strength <= 0:
        median_strength = 1.0
    scaled_strength = np.maximum(graph.strength / median_strength, 1e-8)

    rows: list[int] = []
    cols: list[int] = []
    lengths: list[float] = []
    strength_matrix = np.zeros((n, n), dtype=float)
    adjacency = np.zeros((n, n), dtype=bool)
    for (u, v), value in zip(graph.edges, scaled_strength, strict=True):
        length = 1.0 / math.sqrt(float(value))
        rows.extend([u, v])
        cols.extend([v, u])
        lengths.extend([length, length])
        strength_matrix[u, v] = strength_matrix[v, u] = float(value)
        adjacency[u, v] = adjacency[v, u] = True

    geodesic = shortest_path(
        csr_matrix((lengths, (rows, cols)), shape=(n, n)),
        directed=False,
        unweighted=False,
    )
    if np.any(~np.isfinite(geodesic[np.asarray(rows), np.asarray(cols)])):
        raise ValueError("Non-finite edge geodesic")

    output = np.empty(len(graph.edges), dtype=float)
    for edge_index, (left, right) in enumerate(graph.edges):
        left_neighbors = np.flatnonzero(adjacency[left])
        right_neighbors = np.flatnonzero(adjacency[right])
        left_mass_neighbors = strength_matrix[left, left_neighbors]
        right_mass_neighbors = strength_matrix[right, right_neighbors]
        left_mass_neighbors = left_mass_neighbors / left_mass_neighbors.sum()
        right_mass_neighbors = right_mass_neighbors / right_mass_neighbors.sum()

        if alpha > 0:
            left_support = np.concatenate(([left], left_neighbors))
            right_support = np.concatenate(([right], right_neighbors))
            left_mass = np.concatenate(
                ([alpha], (1.0 - alpha) * left_mass_neighbors)
            )
            right_mass = np.concatenate(
                ([alpha], (1.0 - alpha) * right_mass_neighbors)
            )
        else:
            left_support = left_neighbors
            right_support = right_neighbors
            left_mass = left_mass_neighbors
            right_mass = right_mass_neighbors
        left_mass = left_mass / left_mass.sum()
        right_mass = right_mass / right_mass.sum()

        costs = geodesic[np.ix_(left_support, right_support)]
        if np.any(~np.isfinite(costs)):
            raise ValueError(f"Non-finite support distance for edge {left}-{right}")
        row_count, column_count = costs.shape
        equality = np.zeros(
            (row_count + column_count, row_count * column_count), dtype=float
        )
        for row in range(row_count):
            equality[row, row * column_count : (row + 1) * column_count] = 1.0
        for column in range(column_count):
            equality[row_count + column, column::column_count] = 1.0
        constraints = np.concatenate((left_mass, right_mass))
        solution = linprog(
            costs.ravel(),
            A_eq=equality,
            b_eq=constraints,
            bounds=(0.0, None),
            method="highs",
            options={"presolve": False},
        )
        if not solution.success:
            raise RuntimeError(
                f"Transport failed for edge {(left, right)}: {solution.message}"
            )
        output[edge_index] = 1.0 - solution.fun / geodesic[left, right]
    return output


def safe_mean(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size else float("nan")


def safe_median(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def summarize_graph(
    dataset: str,
    level: str,
    module: str,
    group: str,
    path: Path,
    graph: GraphData,
    forman_values: np.ndarray,
    orc_values: np.ndarray | None,
    orc_status: str,
    elapsed_seconds: float,
) -> dict[str, object]:
    n = len(graph.nodes)
    m = len(graph.edges)
    signs = Counter(graph.sign)
    components, largest_fraction = graph_components(graph)
    density = (2.0 * m / (n * (n - 1))) if n > 1 else float("nan")
    row: dict[str, object] = {
        "dataset": dataset,
        "level": level,
        "module": module,
        "group": group,
        "source_file": str(path),
        "nodes": n,
        "edges": m,
        "density": density,
        "components": components,
        "largest_component_fraction": largest_fraction,
        "positive_edges": signs.get("positive", 0),
        "negative_edges": signs.get("negative", 0),
        "mean_abs_weight": safe_mean(graph.strength),
        "median_abs_weight": safe_median(graph.strength),
        "mean_signed_weight": safe_mean(graph.signed_weight),
        "duplicate_pairs": graph.duplicate_pairs,
        "self_loops_dropped": graph.self_loops,
        "zero_strength_dropped": graph.zero_strength,
        "mean_forman": safe_mean(forman_values),
        "median_forman": safe_median(forman_values),
        "mean_forman_positive_edges": safe_mean(
            forman_values[np.asarray(graph.sign) == "positive"]
        )
        if m
        else float("nan"),
        "mean_forman_negative_edges": safe_mean(
            forman_values[np.asarray(graph.sign) == "negative"]
        )
        if m
        else float("nan"),
        "orc_status": orc_status,
        "orc_elapsed_seconds": elapsed_seconds,
    }
    if orc_values is None:
        row.update(
            {
                "mean_orc": float("nan"),
                "median_orc": float("nan"),
                "mean_orc_positive_edges": float("nan"),
                "mean_orc_negative_edges": float("nan"),
            }
        )
    else:
        row.update(
            {
                "mean_orc": safe_mean(orc_values),
                "median_orc": safe_median(orc_values),
                "mean_orc_positive_edges": safe_mean(
                    orc_values[np.asarray(graph.sign) == "positive"]
                )
                if m
                else float("nan"),
                "mean_orc_negative_edges": safe_mean(
                    orc_values[np.asarray(graph.sign) == "negative"]
                )
                if m
                else float("nan"),
            }
        )
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_gzip_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with gzip.open(path, "wt", encoding="utf-8-sig", newline="") as handle:
            handle.write("")
        return
    fieldnames = list(rows[0].keys())
    with gzip.open(path, "wt", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def graph_edge_rows(
    dataset: str,
    level: str,
    module: str,
    group: str,
    graph: GraphData,
    forman_values: np.ndarray,
    orc_values: np.ndarray | None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, (u, v) in enumerate(graph.edges):
        rows.append(
            {
                "dataset": dataset,
                "level": level,
                "module": module,
                "group": group,
                "source": graph.nodes[u],
                "target": graph.nodes[v],
                "weight": graph.signed_weight[index],
                "abs_weight": graph.strength[index],
                "sign": graph.sign[index],
                "forman": forman_values[index],
                "orc_alpha_0_5": float(orc_values[index])
                if orc_values is not None
                else float("nan"),
            }
        )
    return rows


def compare_groups(summary_rows: list[dict[str, object]], level: str) -> list[dict[str, object]]:
    metrics = [
        "mean_forman",
        "median_forman",
        "mean_orc",
        "median_orc",
        "mean_forman_positive_edges",
        "mean_forman_negative_edges",
        "mean_orc_positive_edges",
        "mean_orc_negative_edges",
        "edges",
        "positive_edges",
        "negative_edges",
        "mean_abs_weight",
        "mean_signed_weight",
    ]
    output: list[dict[str, object]] = []
    keys = sorted(
        {
            (str(row["dataset"]), str(row["module"]))
            for row in summary_rows
            if row["level"] == level
        }
    )
    for dataset, module in keys:
        rows = {
            str(row["group"]): row
            for row in summary_rows
            if row["dataset"] == dataset and row["module"] == module and row["level"] == level
        }
        if not all(group in rows for group in GROUP_ORDER):
            continue
        for metric in metrics:
            values = {group: float(rows[group][metric]) for group in GROUP_ORDER}
            if any(not math.isfinite(value) for value in values.values()):
                continue
            d_tn = values["dMMR-T"] - values["dMMR-N"]
            p_tn = values["pMMR-T"] - values["pMMR-N"]
            interaction = d_tn - p_tn
            output.append(
                {
                    "dataset": dataset,
                    "level": level,
                    "module": module,
                    "metric": metric,
                    "dMMR_T_minus_N": d_tn,
                    "pMMR_T_minus_N": p_tn,
                    "interaction_difference": interaction,
                    "dMMR_T": values["dMMR-T"],
                    "dMMR_N": values["dMMR-N"],
                    "pMMR_T": values["pMMR-T"],
                    "pMMR_N": values["pMMR-N"],
                    "_abs_interaction_rank_key": abs(interaction),
                }
            )
    by_metric: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in output:
        by_metric[str(row["metric"])].append(row)
    for metric_rows in by_metric.values():
        metric_rows.sort(
            key=lambda row: (
                -float(row["_abs_interaction_rank_key"]),
                str(row["dataset"]),
                str(row["module"]),
            )
        )
        for index, row in enumerate(metric_rows, start=1):
            row["rank_abs_interaction"] = index
    output.sort(
        key=lambda row: (
            str(row["level"]),
            str(row["metric"]),
            int(row["rank_abs_interaction"]),
            str(row["dataset"]),
            str(row["module"]),
        )
    )
    for row in output:
        del row["_abs_interaction_rank_key"]
    return output


def scan_target_genes(
    dataset: str, level: str, module: str, group: str, graph: GraphData
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    present = sorted(set(graph.nodes) & TARGET_GENES)
    if present:
        rows.append(
            {
                "dataset": dataset,
                "level": level,
                "module": module,
                "group": group,
                "kind": "node_present",
                "source": "",
                "target": "",
                "genes": "|".join(present),
                "count": len(present),
                "weight": "",
                "sign": "",
            }
        )
    for index, (u, v) in enumerate(graph.edges):
        left, right = graph.nodes[u], graph.nodes[v]
        if left in TARGET_GENES or right in TARGET_GENES:
            rows.append(
                {
                    "dataset": dataset,
                    "level": level,
                    "module": module,
                    "group": group,
                    "kind": "target_edge",
                    "source": left,
                    "target": right,
                    "genes": "|".join(sorted(set((left, right)) & TARGET_GENES)),
                    "count": len(set((left, right)) & TARGET_GENES),
                    "weight": graph.signed_weight[index],
                    "sign": graph.sign[index],
                }
            )
        if set((left, right)) == {"RIF1", "UBE2N"}:
            rows.append(
                {
                    "dataset": dataset,
                    "level": level,
                    "module": module,
                    "group": group,
                    "kind": "exact_RIF1_UBE2N_edge",
                    "source": left,
                    "target": right,
                    "genes": "RIF1|UBE2N",
                    "count": 2,
                    "weight": graph.signed_weight[index],
                    "sign": graph.sign[index],
                }
            )
    return rows


def collect_graph_specs(root: Path) -> list[tuple[str, str, Path]]:
    specs: list[tuple[str, str, Path]] = []
    coarse = root / "01_coarse"
    for group in GROUP_ORDER:
        path = coarse / f"{group}_coarse_edges.csv"
        if path.exists():
            specs.append(("", group, path))
    internal = root / "02_internal"
    for module_dir in sorted(
        [item for item in internal.iterdir() if item.is_dir()],
        key=lambda path: int(path.name.replace("M", "")),
    ):
        for group in GROUP_ORDER:
            path = module_dir / f"{group}_{module_dir.name}_edges.csv"
            if path.exists():
                specs.append((module_dir.name, group, path))
    return specs


def analyze_dataset(
    name: str,
    root: Path,
    out: Path,
    internal_orc_edge_limit: int,
    internal_orc_node_limit: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    summary_rows: list[dict[str, object]] = []
    edge_rows_coarse: list[dict[str, object]] = []
    edge_rows_internal_orc: list[dict[str, object]] = []
    target_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []

    specs = collect_graph_specs(root)
    total = len(specs)
    for spec_index, (module, group, path) in enumerate(specs, start=1):
        level = "coarse" if module == "" else "internal"
        rows = read_edge_rows(path)
        graph = build_graph(rows)
        forman_values = augmented_forman(graph)
        should_orc = level == "coarse" or (
            len(graph.edges) <= internal_orc_edge_limit
            and len(graph.nodes) <= internal_orc_node_limit
        )
        orc_values: np.ndarray | None = None
        orc_status = "not_requested"
        elapsed = 0.0
        if should_orc:
            start = time.perf_counter()
            try:
                orc_values = weighted_orc_from_edges(graph, alpha=0.5)
                orc_status = "computed"
            except Exception as exc:  # noqa: BLE001 - audit needs exact message
                orc_status = f"failed:{type(exc).__name__}:{exc}"
            elapsed = time.perf_counter() - start
        else:
            orc_status = (
                f"skipped_internal_limit:"
                f"edges>{internal_orc_edge_limit} or nodes>{internal_orc_node_limit}"
            )
            skipped_rows.append(
                {
                    "dataset": name,
                    "level": level,
                    "module": module,
                    "group": group,
                    "nodes": len(graph.nodes),
                    "edges": len(graph.edges),
                    "reason": orc_status,
                }
            )

        summary_rows.append(
            summarize_graph(
                name,
                level,
                module,
                group,
                path,
                graph,
                forman_values,
                orc_values,
                orc_status,
                elapsed,
            )
        )
        target_rows.extend(scan_target_genes(name, level, module, group, graph))
        if level == "coarse":
            edge_rows_coarse.extend(
                graph_edge_rows(name, level, module, group, graph, forman_values, orc_values)
            )
        elif orc_values is not None:
            edge_rows_internal_orc.extend(
                graph_edge_rows(name, level, module, group, graph, forman_values, orc_values)
            )

        if spec_index % 25 == 0 or spec_index == total:
            print(
                f"[{name}] processed {spec_index}/{total} graph tables",
                flush=True,
            )

    dataset_out = out / name
    write_csv(dataset_out / "graph_curvature_summary.csv", summary_rows)
    write_csv(dataset_out / "coarse_edge_curvature.csv", edge_rows_coarse)
    write_gzip_csv(dataset_out / "internal_edge_curvature_orc_subset.csv.gz", edge_rows_internal_orc)
    write_csv(dataset_out / "target_gene_scan.csv", target_rows)
    write_csv(dataset_out / "internal_orc_skipped.csv", skipped_rows)
    return summary_rows, target_rows, skipped_rows


def top_rows(rows: list[dict[str, object]], n: int = 10) -> list[dict[str, object]]:
    return rows[: min(n, len(rows))]


def fmt(value: object, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "NA"
    return f"{number:.{digits}f}"


def write_report(
    out: Path,
    all_summary: list[dict[str, object]],
    coarse_comparisons: list[dict[str, object]],
    internal_comparisons: list[dict[str, object]],
    target_rows: list[dict[str, object]],
    skipped_rows: list[dict[str, object]],
    internal_orc_edge_limit: int,
    internal_orc_node_limit: int,
) -> None:
    lines: list[str] = []
    lines.append("# IDOPnet 曲率分析报告\n")
    lines.append("生成日期：2026-09-07\n")
    lines.append("## 1. 本次做了什么\n")
    lines.append(
        "本分析读取两个已经构造好的 IDOPnet 边表导出目录，分别计算 coarse 模块图和 internal 模块内部图的网络曲率。"
        "这些表是 group-level 网络，不是患者级网络，因此这里不做患者配对回归，也不报告置换 p 值。"
        "它的定位是补充网络层证据，用来观察 dMMR-T、dMMR-N、pMMR-T、pMMR-N 四类网络的几何差异。\n"
    )
    lines.append("## 2. 曲率定义\n")
    lines.append(
        "- 图：把 `source--target` 边表视为无向图。\n"
        "- 边权：原始 `weight` 保留正负号；曲率计算时用 `abs(weight)` 作为连接强度。\n"
        "- 距离：边长取 `1/sqrt(abs(weight) / median_abs_weight)`。\n"
        "- ORC：边强度加权的 Ollivier--Ricci curvature，`alpha=0.5`，精确 Wasserstein-1。\n"
        "- Forman：增强 Forman 曲率，使用 `4-deg(u)-deg(v)+3*triangles(u,v)`。\n"
        "- 正负号：正边和负边分开做平均曲率汇总，但负权本身不直接作为负距离。\n"
    )
    lines.append(
        f"internal 模块 ORC 为避免计算失控，先对 `edges <= {internal_orc_edge_limit}` 且 "
        f"`nodes <= {internal_orc_node_limit}` 的模块组图计算 exact ORC；所有模块均计算 Forman。\n"
    )
    lines.append("## 3. 图规模与 ORC 完成情况\n")
    lines.append("| dataset | level | graph tables | nodes median | edges median | ORC computed | ORC skipped |\n")
    lines.append("|---|---|---:|---:|---:|---:|---:|\n")
    for dataset in sorted({str(row["dataset"]) for row in all_summary}):
        for level in ["coarse", "internal"]:
            rows = [
                row
                for row in all_summary
                if row["dataset"] == dataset and row["level"] == level
            ]
            if not rows:
                continue
            nodes = np.asarray([float(row["nodes"]) for row in rows])
            edges = np.asarray([float(row["edges"]) for row in rows])
            computed = sum(str(row["orc_status"]) == "computed" for row in rows)
            skipped = sum(str(row["orc_status"]).startswith("skipped") for row in rows)
            lines.append(
                f"| {dataset} | {level} | {len(rows)} | {fmt(np.median(nodes), 1)} | "
                f"{fmt(np.median(edges), 1)} | {computed} | {skipped} |\n"
            )
    lines.append("\n## 4. Coarse 模块图的 T-N 对照\n")
    lines.append(
        "下面是 coarse 图中最重要的几个汇总指标。`interaction_difference` 表示 "
        "`(dMMR-T - dMMR-N) - (pMMR-T - pMMR-N)`。它是描述性差异，不是患者级显著性检验。\n"
    )
    coarse_focus = [
        row
        for row in coarse_comparisons
        if row["metric"] in {"mean_orc", "mean_forman", "edges", "mean_abs_weight"}
    ]
    coarse_focus.sort(
        key=lambda row: (str(row["dataset"]), str(row["metric"]), -abs(float(row["interaction_difference"])))
    )
    lines.append("| dataset | metric | dMMR T-N | pMMR T-N | interaction |\n")
    lines.append("|---|---|---:|---:|---:|\n")
    for row in coarse_focus:
        lines.append(
            f"| {row['dataset']} | {row['metric']} | {fmt(row['dMMR_T_minus_N'])} | "
            f"{fmt(row['pMMR_T_minus_N'])} | {fmt(row['interaction_difference'])} |\n"
        )
    lines.append("\n## 5. Internal 模块中 interaction 最大的模块\n")
    lines.append("这里只列 Forman 和 ORC 平均曲率排名靠前的模块。Forman 为全量；ORC 是满足规模阈值的模块子集。\n")
    for metric in ["mean_forman", "mean_orc"]:
        lines.append(f"\n### {metric}\n\n")
        rows = [row for row in internal_comparisons if row["metric"] == metric]
        rows.sort(key=lambda row: -abs(float(row["interaction_difference"])))
        lines.append("| dataset | module | dMMR T-N | pMMR T-N | interaction | rank |\n")
        lines.append("|---|---|---:|---:|---:|---:|\n")
        for row in top_rows(rows, 12):
            lines.append(
                f"| {row['dataset']} | {row['module']} | {fmt(row['dMMR_T_minus_N'])} | "
                f"{fmt(row['pMMR_T_minus_N'])} | {fmt(row['interaction_difference'])} | "
                f"{row['rank_abs_interaction']} |\n"
            )
    lines.append("\n## 6. RIF1 / UBE2N / MMR / DNA 修复相关扫描\n")
    exact = [row for row in target_rows if row["kind"] == "exact_RIF1_UBE2N_edge"]
    present = [row for row in target_rows if row["kind"] == "node_present"]
    target_edges = [row for row in target_rows if row["kind"] == "target_edge"]
    lines.append(f"- 发现 RIF1--UBE2N 精确边记录数：{len(exact)}。\n")
    lines.append(f"- 含目标基因节点的图记录数：{len(present)}。\n")
    lines.append(f"- 涉及目标基因的边记录数：{len(target_edges)}。\n")
    if exact:
        lines.append("\n### RIF1--UBE2N 精确边\n\n")
        lines.append("| dataset | level | module | group | source | target | weight | sign |\n")
        lines.append("|---|---|---|---|---|---|---:|---|\n")
        for row in exact[:20]:
            lines.append(
                f"| {row['dataset']} | {row['level']} | {row['module']} | {row['group']} | "
                f"{row['source']} | {row['target']} | {fmt(row['weight'])} | {row['sign']} |\n"
            )
    else:
        lines.append(
            "没有在 IDOPnet edge tables 中发现精确的 RIF1--UBE2N 直接边。"
            "这不推翻 Reactome 主分析，因为两者使用的是不同的先验/构图方法。\n"
        )
    lines.append("\n## 7. 初步解释\n")
    lines.append(
        "IDOPnet 给出的信息和 Reactome ORCO 不在同一层级。Reactome 主分析是患者级、先验固定、配对统计严格；"
        "IDOPnet 是已经按组构造出的网络，更适合看模块层面的结构变化。"
        "如果 IDOPnet 中出现 UBE2N、RIF1、MMR 种子或 DNA 修复相关节点/模块，可以作为外部构图方式下的生物学补充；"
        "如果没有出现精确 RIF1--UBE2N 边，也不能说主发现错误，只能说 IDOPnet 的数据驱动网络没有把这条边作为直接关系保留下来。\n"
    )
    lines.append("## 8. 输出文件\n")
    lines.append(
        "- `bulk/graph_curvature_summary.csv`\n"
        "- `bulk/coarse_edge_curvature.csv`\n"
        "- `bulk/internal_edge_curvature_orc_subset.csv.gz`\n"
        "- `bulk/target_gene_scan.csv`\n"
        "- `singlecell/graph_curvature_summary.csv`\n"
        "- `singlecell/coarse_edge_curvature.csv`\n"
        "- `singlecell/internal_edge_curvature_orc_subset.csv.gz`\n"
        "- `singlecell/target_gene_scan.csv`\n"
        "- `coarse_group_comparisons.csv`\n"
        "- `internal_module_comparisons.csv`\n"
        "- `idopnet_curvature_report.md`\n"
    )
    if skipped_rows:
        lines.append(
            f"\n共有 {len(skipped_rows)} 个 internal 模块组图因超过 ORC 阈值而只计算了 Forman，详见各 dataset 的 "
            "`internal_orc_skipped.csv`。\n"
        )
    (out / "idopnet_curvature_report.md").write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bulk-root",
        type=Path,
        default=Path("07_network_edge_tables_export/07_network_edge_tables_export"),
    )
    parser.add_argument(
        "--singlecell-root",
        type=Path,
        default=Path(
            "Singlecell_IDOP_network_edge_tables_export/"
            "Singlecell_IDOP_network_edge_tables_export"
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/idopnet_curvature_analysis")
    )
    parser.add_argument("--internal-orc-edge-limit", type=int, default=1500)
    parser.add_argument("--internal-orc-node-limit", type=int, default=800)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    all_summary: list[dict[str, object]] = []
    all_targets: list[dict[str, object]] = []
    all_skipped: list[dict[str, object]] = []
    for name, root in [("bulk", args.bulk_root), ("singlecell", args.singlecell_root)]:
        print(f"Analyzing {name}: {root}", flush=True)
        summary, targets, skipped = analyze_dataset(
            name,
            root,
            args.out,
            args.internal_orc_edge_limit,
            args.internal_orc_node_limit,
        )
        all_summary.extend(summary)
        all_targets.extend(targets)
        all_skipped.extend(skipped)

    write_csv(args.out / "all_graph_curvature_summary.csv", all_summary)
    coarse_comparisons = compare_groups(all_summary, "coarse")
    internal_comparisons = compare_groups(all_summary, "internal")
    write_csv(args.out / "coarse_group_comparisons.csv", coarse_comparisons)
    write_csv(args.out / "internal_module_comparisons.csv", internal_comparisons)
    write_csv(args.out / "target_gene_scan_all.csv", all_targets)
    write_csv(args.out / "internal_orc_skipped_all.csv", all_skipped)
    write_report(
        args.out,
        all_summary,
        coarse_comparisons,
        internal_comparisons,
        all_targets,
        all_skipped,
        args.internal_orc_edge_limit,
        args.internal_orc_node_limit,
    )
    print(f"Complete: {args.out}", flush=True)


if __name__ == "__main__":
    main()
