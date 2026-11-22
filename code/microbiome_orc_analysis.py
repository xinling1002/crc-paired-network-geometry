#!/usr/bin/env python
"""Exact cross-fitted patient-level ORC analysis of the NHSII microbiome cohort.

The topology and abundance preprocessing are imported from the frozen Forman
analysis.  ORCO-style weighted geodesics with alpha=0 are primary; alpha=0.5,
alpha=0.9 and fixed-hop alpha=0 are definition sensitivities.

Frozen protocol: notes/microbiome_orc_protocol.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr, t as student_t


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from feature_network_curvature import (  # noqa: E402
    orco_weighted_geodesic as reference_orco_geodesic,
    weighted_orc as reference_weighted_orc,
)
from microbiome_curvature_analysis import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    CrossfitResult,
    CohortData,
    analysis_indices,
    crossfit,
    feature_group_trends,
    group_descriptives,
    load_data,
    make_design,
    make_permutations,
    network_edge_rows,
    result_rows,
    robust_center_scale,
    sample_node_z,
    sha256,
    test_matrix,
    write_csv,
    write_design_svg,
    write_forest_svg,
    write_group_svg,
)
from patient_level_curvature import benjamini_hochberg, fit_linear_stats  # noqa: E402


DEFAULT_OUTPUT = ROOT / "results" / "microbiome_orc_nhsii"
PROTOCOL = ROOT / "notes" / "microbiome_orc_protocol.md"
SEED = 20260910
VARIANTS = (
    ("orco_alpha0", "orco", 0.0),
    ("orco_alpha0_5", "orco", 0.5),
    ("orco_alpha0_9", "orco", 0.9),
    ("hop_alpha0", "hop", 0.0),
)


@dataclass(frozen=True)
class ComponentPlan:
    nodes: tuple[int, ...]
    is_tree: bool
    root: int
    parent: tuple[int, ...]
    order: tuple[int, ...]


@dataclass
class TransportAudit:
    tree_transport_calls: int = 0
    lp_transport_calls: int = 0


@dataclass
class ORCBundle:
    standardized: dict[str, np.ndarray]
    raw: dict[str, np.ndarray]
    evaluated_edge_indices: np.ndarray
    centers: dict[str, dict[str, np.ndarray]]
    scales: dict[str, dict[str, np.ndarray]]
    informative: dict[str, dict[str, np.ndarray]]
    audit: TransportAudit


def graph_arrays(result: CrossfitResult) -> tuple[np.ndarray, list[tuple[int, int]]]:
    position = {name: index for index, name in enumerate(result.node_names)}
    edges = [(position[left], position[right]) for left, right in result.edges]
    adjacency = np.zeros((len(result.node_names), len(result.node_names)), dtype=bool)
    for left, right in edges:
        adjacency[left, right] = adjacency[right, left] = True
    return adjacency, edges


def component_plans(
    adjacency: np.ndarray,
) -> tuple[list[ComponentPlan], list[ComponentPlan]]:
    graph = nx.from_numpy_array(adjacency)
    plans: list[ComponentPlan] = []
    by_node: list[ComponentPlan | None] = [None] * len(adjacency)
    for component in sorted(nx.connected_components(graph), key=lambda x: min(x)):
        nodes = tuple(sorted(component))
        subgraph = graph.subgraph(nodes)
        tree = nx.is_tree(subgraph)
        root = nodes[0]
        parent = [-2] * len(adjacency)
        parent[root] = -1
        order: list[int] = []
        stack = [root]
        while stack:
            node = stack.pop()
            order.append(node)
            for neighbor in sorted(graph.neighbors(node), reverse=True):
                if neighbor not in component or neighbor == parent[node]:
                    continue
                if parent[neighbor] != -2:
                    continue
                parent[neighbor] = node
                stack.append(neighbor)
        plan = ComponentPlan(nodes, tree, root, tuple(parent), tuple(order))
        plans.append(plan)
        for node in nodes:
            by_node[node] = plan
    if any(plan is None for plan in by_node):
        raise AssertionError("A topology node was not assigned to a component")
    return plans, [plan for plan in by_node if plan is not None]


@lru_cache(maxsize=None)
def transport_equality(rows: int, columns: int) -> np.ndarray:
    equality = np.zeros((rows + columns - 1, rows * columns), dtype=float)
    for row in range(rows):
        equality[row, row * columns : (row + 1) * columns] = 1.0
    for column in range(columns - 1):
        equality[rows + column, column::columns] = 1.0
    return equality


def lp_transport(costs: np.ndarray, supply: np.ndarray, demand: np.ndarray) -> float:
    rows, columns = costs.shape
    if rows == 1:
        return float(costs[0] @ demand)
    if columns == 1:
        return float(supply @ costs[:, 0])
    constraints = np.concatenate((supply, demand[:-1]))
    solution = linprog(
        costs.ravel(),
        A_eq=transport_equality(rows, columns),
        b_eq=constraints,
        bounds=(0.0, None),
        method="highs",
    )
    if not solution.success:
        raise RuntimeError(f"Exact transport failed: {solution.message}")
    return float(solution.fun)


def tree_transport(
    plan: ComponentPlan,
    lengths: np.ndarray,
    left_support: np.ndarray,
    left_mass: np.ndarray,
    right_support: np.ndarray,
    right_mass: np.ndarray,
) -> float:
    imbalance = np.zeros(lengths.shape[0], dtype=float)
    np.add.at(imbalance, left_support, left_mass)
    np.add.at(imbalance, right_support, -right_mass)
    cost = 0.0
    for node in reversed(plan.order[1:]):
        parent = plan.parent[node]
        cost += float(lengths[node, parent]) * abs(float(imbalance[node]))
        imbalance[parent] += imbalance[node]
    if abs(float(imbalance[plan.root])) > 1e-8:
        raise AssertionError("Tree transport mass did not balance")
    return cost


def local_measure(
    node: int, adjacency: np.ndarray, weights: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    neighbors = np.flatnonzero(adjacency[node])
    neighbor_mass = weights[neighbors].astype(float, copy=True)
    neighbor_mass /= np.sum(neighbor_mass)
    if alpha == 0.0:
        return neighbors, neighbor_mass
    support = np.concatenate(([node], neighbors))
    mass = np.concatenate(([alpha], (1.0 - alpha) * neighbor_mass))
    return support, mass


def sample_metric(
    adjacency: np.ndarray, weights: np.ndarray, distance_mode: str
) -> tuple[np.ndarray, np.ndarray]:
    if distance_mode == "hop":
        lengths = adjacency.astype(float)
        geodesic = shortest_path(
            csr_matrix(lengths), directed=False, unweighted=True
        )
        return lengths, geodesic
    if distance_mode != "orco":
        raise ValueError(distance_mode)
    neighbor_totals = adjacency.astype(float) @ weights
    transition = adjacency.astype(float) * weights[None, :] / neighbor_totals[:, None]
    affinity = 0.5 * (transition + transition.T)
    lengths = np.zeros(adjacency.shape, dtype=float)
    lengths[adjacency] = 1.0 / np.sqrt(affinity[adjacency])
    geodesic = shortest_path(csr_matrix(lengths), directed=False, unweighted=False)
    return lengths, geodesic


def exact_orc(
    adjacency: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    lengths: np.ndarray,
    geodesic: np.ndarray,
    edges: Sequence[tuple[int, int]],
    plan_by_node: Sequence[ComponentPlan],
    audit: TransportAudit | None = None,
) -> np.ndarray:
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must lie in [0,1)")
    measures = [local_measure(i, adjacency, weights, alpha) for i in range(len(weights))]
    output = np.empty(len(edges), dtype=float)
    for edge_index, (left, right) in enumerate(edges):
        left_support, left_mass = measures[left]
        right_support, right_mass = measures[right]
        plan = plan_by_node[left]
        if plan is not plan_by_node[right]:
            raise AssertionError("Edge endpoints lie in different components")
        if plan.is_tree:
            wasserstein = tree_transport(
                plan,
                lengths,
                left_support,
                left_mass,
                right_support,
                right_mass,
            )
            if audit is not None:
                audit.tree_transport_calls += 1
        else:
            costs = geodesic[np.ix_(left_support, right_support)]
            wasserstein = lp_transport(costs, left_mass, right_mass)
            if audit is not None:
                audit.lp_transport_calls += 1
        denominator = float(geodesic[left, right])
        output[edge_index] = 1.0 - wasserstein / denominator
    if not np.all(np.isfinite(output)):
        raise ValueError("Non-finite ORC produced")
    return output


def raw_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    mad = 1.4826 * np.median(np.abs(values - center[None, :]), axis=0)
    standard = np.std(values, axis=0, ddof=1)
    informative = (np.isfinite(mad) & (mad > 1e-8)) | (
        np.isfinite(standard) & (standard > 1e-8)
    )
    scale = np.where(np.isfinite(mad) & (mad > 1e-8), mad, standard)
    scale = np.where(informative, scale, 1.0)
    return center, scale, informative


def compute_crossfitted_orc(
    data: CohortData, result: CrossfitResult
) -> ORCBundle:
    adjacency, edges = graph_arrays(result)
    plans, plan_by_node = component_plans(adjacency)
    hop_lengths, hop_geodesic = sample_metric(
        adjacency, np.ones(len(adjacency)), "hop"
    )
    audit = TransportAudit()
    raw_by_reference: dict[str, dict[str, np.ndarray]] = {}
    centers: dict[str, dict[str, np.ndarray]] = {}
    scales: dict[str, dict[str, np.ndarray]] = {}
    informative: dict[str, dict[str, np.ndarray]] = {}

    for reference_fold, reference in result.references.items():
        reference_position = {name: i for i, name in enumerate(reference.feature_names)}
        all_z = sample_node_z(data, reference)
        node_z = np.column_stack(
            [all_z[:, reference_position[name]] for name in result.node_names]
        )
        target_fold = "B" if reference_fold == "A" else "A"
        training = np.flatnonzero(
            (data.condition == "Control") & (data.fold == reference_fold)
        )
        target = np.flatnonzero(
            np.isin(data.condition, ["Control", "Adenoma"])
            & (data.fold == target_fold)
        )
        crc = np.flatnonzero(data.condition == "CRC")
        needed = np.unique(np.concatenate((training, target, crc)))
        raw_by_reference[reference_fold] = {
            name: np.full((len(data.samples), len(edges)), np.nan)
            for name, _, _ in VARIANTS
        }
        for count, sample_index in enumerate(needed, 1):
            weights = np.exp(np.clip(node_z[sample_index], -3.0, 3.0))
            orco_lengths, orco_geodesic = sample_metric(adjacency, weights, "orco")
            for name, _, alpha in VARIANTS[:3]:
                raw_by_reference[reference_fold][name][sample_index] = exact_orc(
                    adjacency,
                    weights,
                    alpha,
                    orco_lengths,
                    orco_geodesic,
                    edges,
                    plan_by_node,
                    audit,
                )
            raw_by_reference[reference_fold]["hop_alpha0"][sample_index] = exact_orc(
                adjacency,
                weights,
                0.0,
                hop_lengths,
                hop_geodesic,
                edges,
                plan_by_node,
                audit,
            )
            if count % 150 == 0:
                print(
                    f"Reference {reference_fold}: computed {count}/{len(needed)} samples",
                    flush=True,
                )
        centers[reference_fold] = {}
        scales[reference_fold] = {}
        informative[reference_fold] = {}
        for name, _, _ in VARIANTS:
            center, scale, valid = raw_scale(
                raw_by_reference[reference_fold][name][training]
            )
            centers[reference_fold][name] = center
            scales[reference_fold][name] = scale
            informative[reference_fold][name] = valid

    primary_valid = (
        informative["A"]["orco_alpha0"] & informative["B"]["orco_alpha0"]
    )
    evaluated = np.flatnonzero(primary_valid)
    if len(evaluated) < 5:
        raise ValueError(f"Only {len(evaluated)} non-constant primary ORC edges")

    standardized: dict[str, np.ndarray] = {}
    pooled_raw: dict[str, np.ndarray] = {}
    for name, _, _ in VARIANTS:
        standardized[name] = np.full((len(data.samples), len(evaluated)), np.nan)
        pooled_raw[name] = np.full_like(standardized[name], np.nan)
        standard_by_reference: dict[str, np.ndarray] = {}
        for reference_fold in ("A", "B"):
            raw = raw_by_reference[reference_fold][name][:, evaluated]
            standard_by_reference[reference_fold] = (
                raw - centers[reference_fold][name][evaluated][None, :]
            ) / scales[reference_fold][name][evaluated][None, :]
        for sample_fold, reference_fold in (("A", "B"), ("B", "A")):
            positions = np.flatnonzero(
                np.isin(data.condition, ["Control", "Adenoma"])
                & (data.fold == sample_fold)
            )
            standardized[name][positions] = standard_by_reference[reference_fold][positions]
            pooled_raw[name][positions] = raw_by_reference[reference_fold][name][
                np.ix_(positions, evaluated)
            ]
        crc = np.flatnonzero(data.condition == "CRC")
        standardized[name][crc] = 0.5 * (
            standard_by_reference["A"][crc] + standard_by_reference["B"][crc]
        )
        pooled_raw[name][crc] = 0.5 * (
            raw_by_reference["A"][name][np.ix_(crc, evaluated)]
            + raw_by_reference["B"][name][np.ix_(crc, evaluated)]
        )
        definition_informative = (
            informative["A"][name][evaluated]
            & informative["B"][name][evaluated]
        )
        # Some topology edges are variable for primary alpha=0 but are
        # theoretically constant under a sensitivity definition (especially
        # fixed-hop leaf edges).  Replace sub-machine floating noise by exact
        # zero so it cannot create a meaningless t statistic.
        standardized[name][:, ~definition_informative] = 0.0
        if not np.all(np.isfinite(standardized[name])):
            raise ValueError(f"Non-finite cross-fitted values for {name}")
    return ORCBundle(
        standardized=standardized,
        raw=pooled_raw,
        evaluated_edge_indices=evaluated,
        centers=centers,
        scales=scales,
        informative=informative,
        audit=audit,
    )


def endpoint_audit(
    data: CohortData,
    positions: np.ndarray,
    topology: CrossfitResult,
    evaluated: np.ndarray,
    edge_rows: list[dict[str, object]],
    curvature: np.ndarray,
) -> list[dict[str, object]]:
    full_base, _, _ = make_design(data, positions)
    row_by_edge = {row["feature"]: row for row in edge_rows}
    output: list[dict[str, object]] = []
    for local_index, original_index in enumerate(evaluated):
        source, target = topology.edges[original_index]
        label = f"{source} -- {target}"
        y = curvature[positions, local_index]
        endpoint = topology.endpoint_z[positions, original_index]
        full = np.column_stack([full_base, endpoint])
        stats = fit_linear_stats(y, full)
        t_hc3 = float(stats.beta[0] / stats.se_hc3[0]) if stats.se_hc3[0] > 0 else 0.0
        p_hc3 = float(2.0 * student_t.sf(abs(t_hc3), stats.dof))
        source_row = row_by_edge[label]
        output.append(
            {
                "edge": label,
                "source": source,
                "target": target,
                "edge_beta": source_row["beta_adenoma_adjusted"],
                "edge_p": source_row["p_Freedman_Lane"],
                "edge_q": source_row["q_BH_family"],
                "edge_maxT": source_row["p_maxT_FWER"],
                "curvature_endpoint_correlation": float(np.corrcoef(y, endpoint)[0, 1]),
                "incremental_beta_controlling_endpoint": float(stats.beta[0]),
                "incremental_se_HC3": float(stats.se_hc3[0]),
                "incremental_ci95_low": float(stats.ci_low[0]),
                "incremental_ci95_high": float(stats.ci_high[0]),
                "incremental_p_HC3_nominal_postselection": p_hc3,
            }
        )
    output.sort(key=lambda row: float(row["edge_p"]))
    return output


def sample_global_rows(
    data: CohortData,
    standardized: dict[str, np.ndarray],
    raw: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(len(data.samples)):
        row: dict[str, object] = {
            "Run": data.runs[index],
            "SampleName": data.samples[index],
            "Study_condition": data.condition[index],
            "fold": data.fold[index],
            "reference_used": "A+B average"
            if data.condition[index] == "CRC"
            else ("B" if data.fold[index] == "A" else "A"),
            "Age": float(data.age[index]),
            "BMI": float(data.bmi[index]),
        }
        for name, _, _ in VARIANTS:
            row[f"mean_{name}_z"] = float(np.mean(standardized[name][index]))
            row[f"mean_{name}_raw"] = float(np.mean(raw[name][index]))
        rows.append(row)
    return rows


def wide_primary_edge_rows(
    data: CohortData,
    labels: Sequence[str],
    values: np.ndarray,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(len(data.samples)):
        row: dict[str, object] = {
            "Run": data.runs[index],
            "SampleName": data.samples[index],
            "Study_condition": data.condition[index],
            "fold": data.fold[index],
        }
        row.update({label: float(values[index, j]) for j, label in enumerate(labels)})
        rows.append(row)
    return rows


def write_report(
    output: Path,
    topology: CrossfitResult,
    bundle: ORCBundle,
    global_rows: list[dict[str, object]],
    primary_rows: list[dict[str, object]],
    endpoint_rows: list[dict[str, object]],
    descriptives: list[dict[str, object]],
    correlations: list[dict[str, object]],
) -> None:
    global_by_name = {row["feature"]: row for row in global_rows}
    desc = {(row["metric"], row["group"]): row for row in descriptives}
    primary_sig_q = sum(float(row["q_BH_family"]) < 0.05 for row in primary_rows)
    primary_sig_max = sum(float(row["p_maxT_FWER"]) < 0.05 for row in primary_rows)
    lines = [
        "# NHSII 微生物患者级 Ollivier--Ricci 曲率分析",
        "",
        "## 一句话结论",
        "",
        "在与 Forman 分析完全相同的健康参考稳定拓扑上，ORCO 式 alpha=0 患者级 ORC 没有检出经多重校正确认的腺瘤相关几何变化。alpha=0.5、0.9 和固定-hop 也均为阴性；这些定义只用于敏感性，不能择优替代主分析。",
        "",
        "## 图与定义",
        "",
        f"- 健康共识图：{len(topology.node_names)}个属、{len(topology.edges)}条拓扑边。",
        f"- 有信息、进入ORC检验的边：{len(bundle.evaluated_edge_indices)}条；其余边在健康参考中ORC为常数。",
        "- 主定义：ORCO abundance-weighted geodesic、alpha=0、exact W1。",
        "- 局部偏相关的正负号不进入概率质量；边仍是统计关联，不是直接生态作用。",
        "- A折样本用B折健康参考，B折样本用A折健康参考；CRC对两个参考分别算完再平均。",
        "",
        "![分析设计](figures/study_design.svg)",
        "",
        "## 全局结果",
        "",
        "|定义|对照均值|腺瘤均值|调整效应|95% HC3区间|置换p|BH q|maxT|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _, _ in VARIANTS:
        row = global_by_name[name]
        lines.append(
            f"|{name}|{float(row['mean_control']):.4f}|{float(row['mean_adenoma']):.4f}|"
            f"{float(row['beta_adenoma_adjusted']):.4f}|"
            f"[{float(row['ci95_low_HC3']):.4f},{float(row['ci95_high_HC3']):.4f}]|"
            f"{float(row['p_Freedman_Lane']):.5g}|{float(row['q_BH_family']):.5g}|"
            f"{float(row['p_maxT_FWER']):.5g}|"
        )
    lines += [
        "",
        "![主ORC分布](figures/global_orco_alpha0.svg)",
        "",
        "## 主 alpha=0 单边结果",
        "",
        f"- BH q<0.05：{primary_sig_q}条。",
        f"- maxT FWER<0.05：{primary_sig_max}条。",
        "",
        "|边|调整效应|95%区间|p|q|maxT|跨alpha同向|",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    comparison = {row["edge"]: row for row in correlations}
    for row in primary_rows[:15]:
        stable = comparison[row["feature"]]["same_direction_all_orco_alphas"]
        lines.append(
            f"|{row['feature']}|{float(row['beta_adenoma_adjusted']):.4f}|"
            f"[{float(row['ci95_low_HC3']):.4f},{float(row['ci95_high_HC3']):.4f}]|"
            f"{float(row['p_Freedman_Lane']):.5g}|{float(row['q_BH_family']):.5g}|"
            f"{float(row['p_maxT_FWER']):.5g}|{stable}|"
        )
    lines += [
        "",
        "![主ORC边效应](figures/top_primary_edges.svg)",
        "",
        "## 端点丰度诊断",
        "",
        "以下为主定义原始p最小的前5条边。控制端点丰度后的p属于筛选后名义诊断，不能代替多重校正。",
        "",
        "|边|曲率-端点相关|控制端点后效应|95%区间|名义p|",
        "|---|---:|---:|---:|---:|",
    ]
    for row in endpoint_rows[:5]:
        lines.append(
            f"|{row['edge']}|{float(row['curvature_endpoint_correlation']):.3f}|"
            f"{float(row['incremental_beta_controlling_endpoint']):.4f}|"
            f"[{float(row['incremental_ci95_low']):.4f},{float(row['incremental_ci95_high']):.4f}]|"
            f"{float(row['incremental_p_HC3_nominal_postselection']):.5g}|"
        )
    lines += [
        "",
        "## CRC仅描述",
        "",
        "CRC只有14例，缺少MMR和部位信息，不进行确认性检验。",
        "",
        "|组别|n|主alpha=0标准化全局ORC均值|中位数|",
        "|---|---:|---:|---:|",
    ]
    metric = "mean_orco_alpha0_z"
    for group in ("Control", "Adenoma", "CRC"):
        row = desc[(metric, group)]
        lines.append(
            f"|{group}|{int(row['n'])}|{float(row['mean']):.4f}|{float(row['median']):.4f}|"
        )
    lines += [
        "",
        "## 边界",
        "",
        "ORC比较邻域概率质量的最优运输收缩。它不是直接相互作用、因果关系、促癌/抑癌标签、生态稳健性实测或治疗建议。alpha越接近1并不代表模型越好；中心质量越多时原始曲率会趋向退化极限。",
        "",
        "完整精确定义、统计层级和限制见 `notes/microbiome_orc_protocol.md`。",
    ]
    (output / "FINAL_REPORT_ZH.md").write_text("\n".join(lines), encoding="utf-8")


def self_test() -> None:
    for adjacency in (
        np.ones((3, 3), dtype=bool) ^ np.eye(3, dtype=bool),
        np.asarray(
            [[False, True, False], [True, False, True], [False, True, False]]
        ),
        np.asarray(
            [
                [False, True, False, True],
                [True, False, True, False],
                [False, True, False, True],
                [True, False, True, False],
            ]
        ),
    ):
        edges = [tuple(map(int, edge)) for edge in zip(*np.where(np.triu(adjacency, 1)))]
        _, by_node = component_plans(adjacency)
        weights = np.arange(1, len(adjacency) + 1, dtype=float)
        lengths, geodesic = sample_metric(adjacency, weights, "orco")
        for alpha in (0.0, 0.5, 0.9):
            observed = exact_orc(
                adjacency, weights, alpha, lengths, geodesic, edges, by_node
            )
            expected = reference_weighted_orc(
                adjacency, weights.copy(), alpha, geodesic, edges
            )
            assert np.allclose(observed, expected, atol=1e-9)
        scaled_lengths, scaled_geodesic = sample_metric(
            adjacency, 7.3 * weights, "orco"
        )
        scaled = exact_orc(
            adjacency,
            7.3 * weights,
            0.0,
            scaled_lengths,
            scaled_geodesic,
            edges,
            by_node,
        )
        assert np.allclose(
            scaled,
            exact_orc(adjacency, weights, 0.0, lengths, geodesic, edges, by_node),
            atol=1e-9,
        )
        assert np.allclose(geodesic, reference_orco_geodesic(adjacency, weights))
    triangle = np.ones((3, 3), dtype=bool) ^ np.eye(3, dtype=bool)
    triangle_edges = [(0, 1), (0, 2), (1, 2)]
    _, triangle_by_node = component_plans(triangle)
    lengths, geodesic = sample_metric(triangle, np.ones(3), "orco")
    assert np.allclose(
        exact_orc(
            triangle,
            np.ones(3),
            0.0,
            lengths,
            geodesic,
            triangle_edges,
            triangle_by_node,
        ),
        0.5,
    )
    print("Microbiome ORC self-tests passed")


def run(data_root: Path, output: Path, permutations_count: int, seed: int) -> None:
    started = time.time()
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    data, input_qc = load_data(data_root, seed)
    topology = crossfit(data, "genus", ridge=0.1, mutual_k=6)
    bundle = compute_crossfitted_orc(data, topology)
    evaluated = bundle.evaluated_edge_indices
    topology_rows = network_edge_rows(topology)
    selected_topology_rows = [topology_rows[index] for index in evaluated]
    edge_labels = [
        f"{topology.edges[index][0]} -- {topology.edges[index][1]}"
        for index in evaluated
    ]
    excluded_rows = []
    evaluated_set = set(map(int, evaluated))
    for index, row in enumerate(topology_rows):
        excluded_rows.append(
            {
                **row,
                "evaluated_primary_orc": int(index in evaluated_set),
                "reason_if_excluded": ""
                if index in evaluated_set
                else "constant primary ORC in at least one healthy reference",
            }
        )
    write_csv(output / "input_qc.csv", input_qc)
    write_csv(output / "topology_edges_and_orc_eligibility.csv", excluded_rows)

    positions = analysis_indices(data)
    permutations = make_permutations(data, positions, permutations_count, seed + 701)
    global_standardized = {
        name: np.mean(bundle.standardized[name], axis=1) for name, _, _ in VARIANTS
    }
    global_raw = {name: np.mean(bundle.raw[name], axis=1) for name, _, _ in VARIANTS}
    variant_names = [name for name, _, _ in VARIANTS]
    global_tests = test_matrix(
        data,
        positions,
        np.column_stack([global_standardized[name] for name in variant_names]),
        permutations,
    )
    global_rows = result_rows(global_tests, variant_names)
    write_csv(output / "global_definition_tests.csv", global_rows)
    raw_global_tests = test_matrix(
        data,
        positions,
        np.column_stack([global_raw[name] for name in variant_names]),
        permutations,
    )
    raw_global_rows = result_rows(raw_global_tests, variant_names)
    write_csv(output / "global_raw_definition_tests.csv", raw_global_rows)

    definition_edge_rows: dict[str, list[dict[str, object]]] = {}
    all_definition_rows: list[dict[str, object]] = []
    for name, mode, alpha in VARIANTS:
        tests = test_matrix(
            data, positions, bundle.standardized[name], permutations
        )
        extras = []
        definition_informative = (
            bundle.informative["A"][name][evaluated]
            & bundle.informative["B"][name][evaluated]
        )
        for local_index, topology_row in enumerate(selected_topology_rows):
            extras.append(
                {
                    "source": topology_row["source"],
                    "target": topology_row["target"],
                    "association_sign": topology_row["sign"],
                    "partial_fold_A": topology_row["partial_fold_A"],
                    "partial_fold_B": topology_row["partial_fold_B"],
                    "distance_mode": mode,
                    "alpha": alpha,
                    "definition_informative_both_references": int(
                        definition_informative[local_index]
                    ),
                }
            )
        rows = result_rows(tests, edge_labels, extras)
        definition_edge_rows[name] = rows
        for row in rows:
            row["definition"] = name
            all_definition_rows.append(row)
        variant_output = output / name
        variant_output.mkdir(exist_ok=True)
        write_csv(variant_output / "edge_tests.csv", rows)
    across_q = benjamini_hochberg(
        np.asarray([float(row["p_Freedman_Lane"]) for row in all_definition_rows])
    )
    for row, q_value in zip(all_definition_rows, across_q):
        row["q_BH_across_all_edge_definitions"] = float(q_value)
    write_csv(output / "all_edge_definition_tests.csv", all_definition_rows)

    row_maps = {
        name: {row["feature"]: row for row in rows}
        for name, rows in definition_edge_rows.items()
    }
    comparison_rows: list[dict[str, object]] = []
    for label in edge_labels:
        alpha_betas = [
            float(row_maps[name][label]["beta_adenoma_adjusted"])
            for name in ("orco_alpha0", "orco_alpha0_5", "orco_alpha0_9")
        ]
        signs = np.sign(alpha_betas)
        comparison_rows.append(
            {
                "edge": label,
                "beta_orco_alpha0": alpha_betas[0],
                "p_orco_alpha0": row_maps["orco_alpha0"][label]["p_Freedman_Lane"],
                "q_orco_alpha0": row_maps["orco_alpha0"][label]["q_BH_family"],
                "maxT_orco_alpha0": row_maps["orco_alpha0"][label]["p_maxT_FWER"],
                "beta_orco_alpha0_5": alpha_betas[1],
                "beta_orco_alpha0_9": alpha_betas[2],
                "beta_hop_alpha0": float(
                    row_maps["hop_alpha0"][label]["beta_adenoma_adjusted"]
                ),
                "same_direction_all_orco_alphas": bool(
                    np.all(signs == signs[0]) and signs[0] != 0
                ),
                "same_direction_orco_and_hop_alpha0": bool(
                    np.sign(alpha_betas[0])
                    == np.sign(
                        float(row_maps["hop_alpha0"][label]["beta_adenoma_adjusted"])
                    )
                ),
            }
        )
    comparison_rows.sort(
        key=lambda row: float(row["p_orco_alpha0"])
    )
    write_csv(output / "edge_definition_comparison.csv", comparison_rows)

    beta_vectors = {
        name: np.asarray(
            [float(row_maps[name][label]["beta_adenoma_adjusted"]) for label in edge_labels]
        )
        for name in variant_names
    }
    correlation_rows: list[dict[str, object]] = []
    for left_index, left_name in enumerate(variant_names):
        for right_name in variant_names[left_index + 1 :]:
            rho = float(spearmanr(beta_vectors[left_name], beta_vectors[right_name]).statistic)
            correlation_rows.append(
                {
                    "definition_1": left_name,
                    "definition_2": right_name,
                    "spearman_edge_beta": rho,
                }
            )
    write_csv(output / "definition_edge_beta_correlations.csv", correlation_rows)

    primary_rows = definition_edge_rows["orco_alpha0"]
    endpoint_rows = endpoint_audit(
        data,
        positions,
        topology,
        evaluated,
        primary_rows,
        bundle.standardized["orco_alpha0"],
    )
    write_csv(output / "orco_alpha0" / "edge_endpoint_audit.csv", endpoint_rows)
    write_csv(
        output / "orco_alpha0" / "edge_crc_descriptive_trends.csv",
        feature_group_trends(
            data, edge_labels, bundle.standardized["orco_alpha0"]
        ),
    )

    sample_rows = sample_global_rows(data, bundle.standardized, bundle.raw)
    write_csv(output / "sample_global_orc.csv", sample_rows)
    write_csv(
        output / "orco_alpha0" / "sample_edge_orc_z.csv",
        wide_primary_edge_rows(
            data, edge_labels, bundle.standardized["orco_alpha0"]
        ),
    )
    descriptive_metrics = {}
    for name in variant_names:
        descriptive_metrics[f"mean_{name}_z"] = global_standardized[name]
        descriptive_metrics[f"mean_{name}_raw"] = global_raw[name]
    descriptives = group_descriptives(data, descriptive_metrics)
    write_csv(output / "group_descriptives_including_crc.csv", descriptives)

    fold_rows: list[dict[str, object]] = []
    for fold in ("A", "B"):
        fold_positions = np.flatnonzero(
            np.isin(data.condition, ["Control", "Adenoma"])
            & (data.fold == fold)
        )
        fold_permutations = make_permutations(
            data, fold_positions, permutations_count, seed + 801 + ord(fold)
        )
        tests = test_matrix(
            data,
            fold_positions,
            global_standardized["orco_alpha0"],
            fold_permutations,
        )
        row = result_rows(tests, ["orco_alpha0"])[0]
        row["heldout_fold"] = fold
        row["healthy_reference_fold"] = "B" if fold == "A" else "A"
        fold_rows.append(row)
    write_csv(output / "fold_specific_primary_global_tests.csv", fold_rows)

    no_outlier_positions = analysis_indices(data, remove_outlier=True)
    no_outlier_permutations = make_permutations(
        data, no_outlier_positions, permutations_count, seed + 901
    )
    no_outlier_tests = test_matrix(
        data,
        no_outlier_positions,
        global_standardized["orco_alpha0"],
        no_outlier_permutations,
    )
    write_csv(
        output / "outlier_exclusion_primary_global_test.csv",
        result_rows(no_outlier_tests, ["orco_alpha0_no_SRR32733536"]),
    )

    write_design_svg(figures / "study_design.svg", data, topology)
    write_group_svg(
        figures / "global_orco_alpha0.svg",
        data,
        global_standardized["orco_alpha0"],
        "Global ORCO-style curvature (alpha=0; healthy-reference z scale)",
    )
    write_forest_svg(
        figures / "top_primary_edges.svg",
        primary_rows,
        "Top primary ORCO alpha=0 edge effects: Adenoma versus Control",
    )
    write_forest_svg(
        figures / "global_definition_effects.svg",
        global_rows,
        "Global ORC definition sensitivity",
    )
    write_report(
        output,
        topology,
        bundle,
        global_rows,
        primary_rows,
        endpoint_rows,
        descriptives,
        comparison_rows,
    )

    manifest = {
        "analysis": "NHSII cross-fitted patient-level microbiome Ollivier-Ricci curvature",
        "date": "2026-09-10",
        "protocol": str(PROTOCOL),
        "protocol_sha256": sha256(PROTOCOL),
        "analysis_script": str(Path(__file__).resolve()),
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "input_root": str(data_root),
        "input_hashes": {
            "merged_s_abundance.csv": data.abundance_hash,
            "PRJNA1237248_SRR_SampleName_mapping.csv": data.mapping_hash,
            "This_study_cohort5__NSHII.tsv": data.metadata_hash,
        },
        "sample_counts": {
            group: int(np.sum(data.condition == group))
            for group in ("Control", "Adenoma", "CRC")
        },
        "topology": topology.topology_qc,
        "topology_edges": len(topology.edges),
        "primary_evaluable_edges": len(evaluated),
        "constant_primary_edges_excluded": len(topology.edges) - len(evaluated),
        "informative_edges_by_definition_within_primary_family": {
            name: int(
                np.sum(
                    bundle.informative["A"][name][evaluated]
                    & bundle.informative["B"][name][evaluated]
                )
            )
            for name, _, _ in VARIANTS
        },
        "variants": [
            {"name": name, "distance_mode": mode, "alpha": alpha}
            for name, mode, alpha in VARIANTS
        ],
        "primary": "orco_alpha0",
        "permutations": permutations_count,
        "seed": seed,
        "exact_transport": {
            "tree_edge_cut_calls": bundle.audit.tree_transport_calls,
            "cyclic_component_lp_calls": bundle.audit.lp_transport_calls,
        },
        "elapsed_seconds": time.time() - started,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"ORC analysis complete: {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    run(args.data_root, args.output, args.permutations, args.seed)


if __name__ == "__main__":
    main()
