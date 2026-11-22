#!/usr/bin/env python
"""Compare frozen patient-level curvature variants and audit cached statistics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from feature_network_curvature import PatientPair
from patient_level_curvature import (
    VARIANTS,
    benjamini_hochberg,
    fit_linear_stats,
    freedman_lane,
    make_design,
    make_stratified_permutations,
    write_csv,
)


PRIMARY = "integrated_orco_a0"
ORDER = [
    PRIMARY,
    "integrated_orco_a05",
    "integrated_hop_a0",
    "protein_orco_a0",
    "rna_orco_a0",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_edges(root: Path, variant: str) -> dict[int, dict[str, str]]:
    return {
        int(row["edge_index"]): row
        for row in read_rows(root / variant / "edge_tests.csv")
    }


def top_set(rows: dict[int, dict[str, str]], count: int) -> set[int]:
    order = sorted(rows, key=lambda index: float(rows[index]["p_Freedman_Lane"]))
    return set(order[:count])


def scatter_svg(
    path: Path,
    tables: dict[str, dict[int, dict[str, str]]],
    primary_significant: set[int],
) -> None:
    comparisons = ORDER[1:]
    width, height = 1040, 850
    panel_width, panel_height = 470, 330
    origins = [(70, 80), (560, 80), (70, 470), (560, 470)]
    all_values = [
        abs(float(row["beta_MMR_adjusted"]))
        for table in tables.values()
        for row in table.values()
    ]
    limit = max(all_values) * 1.08

    def position(value: float, origin: float, span: float) -> float:
        return origin + (value + limit) * span / (2.0 * limit)

    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="520" y="30" text-anchor="middle" font-family="Arial" font-size="20">Patient-level MMR effects: primary versus sensitivity definitions</text>',
    ]
    primary = tables[PRIMARY]
    for comparison, (x0, y0) in zip(comparisons, origins):
        xspan, yspan = panel_width - 55, panel_height - 55
        items.extend(
            [
                f'<rect x="{x0}" y="{y0}" width="{panel_width}" height="{panel_height}" fill="#fafafa" stroke="#777"/>',
                f'<line x1="{position(0, x0 + 35, xspan)}" y1="{y0 + 10}" x2="{position(0, x0 + 35, xspan)}" y2="{y0 + 10 + yspan}" stroke="#bbb"/>',
                f'<line x1="{x0 + 35}" y1="{position(0, y0 + 10 + yspan, -yspan)}" x2="{x0 + 35 + xspan}" y2="{position(0, y0 + 10 + yspan, -yspan)}" stroke="#bbb"/>',
                f'<text x="{x0 + panel_width / 2}" y="{y0 + 23}" text-anchor="middle" font-family="Arial" font-size="15">{comparison}</text>',
                f'<text x="{x0 + panel_width / 2}" y="{y0 + panel_height - 8}" text-anchor="middle" font-family="Arial" font-size="12">primary beta</text>',
            ]
        )
        common = sorted(set(primary) & set(tables[comparison]))
        for edge_index in common:
            x = position(
                float(primary[edge_index]["beta_MMR_adjusted"]), x0 + 35, xspan
            )
            y = position(
                float(tables[comparison][edge_index]["beta_MMR_adjusted"]),
                y0 + 10 + yspan,
                -yspan,
            )
            color = "#d62728" if edge_index in primary_significant else "#4c78a8"
            radius = 2.8 if edge_index in primary_significant else 1.5
            items.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" fill-opacity="0.68"/>'
            )
    items.extend(
        [
            '<circle cx="760" cy="43" r="4" fill="#d62728"/><text x="770" y="47" font-family="Arial" font-size="12">primary BH q&lt;0.05</text>',
            '<circle cx="900" cy="43" r="3" fill="#4c78a8"/><text x="910" y="47" font-family="Arial" font-size="12">other edges</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(items), encoding="utf-8")


def audit_primary(root: Path, permutations: int, seed: int) -> list[dict[str, object]]:
    variant = VARIANTS[PRIMARY]
    archive = np.load(root / PRIMARY / "curvature_arrays.npz")
    y = archive["delta"]
    patients = archive["patient_id"].astype(str)
    mmr = archive["mmr"].astype(str)
    stages = archive["stage"].astype(str)
    pairs = [
        PatientPair(
            patient_id=patients[index],
            mmr=mmr[index],
            stratum=("E" if patients[index].startswith("E") else "L")
            + "|"
            + stages[index],
            tumor_position=2 * index + 1,
            normal_position=2 * index,
        )
        for index in range(len(patients))
    ]
    full, reduced, onset, _ = make_design(pairs)
    stats = fit_linear_stats(y, full)
    variant_seed = seed + sum(variant.name.encode("utf-8"))
    permutation_index = make_stratified_permutations(onset, permutations, variant_seed)
    p_value, p_max = freedman_lane(
        y, full, reduced, permutation_index, stats.t_ols
    )
    q_value = benjamini_hochberg(p_value)
    expected = load_edges(root, PRIMARY)
    expected_beta = np.asarray(
        [float(expected[index]["beta_MMR_adjusted"]) for index in range(y.shape[1])]
    )
    expected_p = np.asarray(
        [float(expected[index]["p_Freedman_Lane"]) for index in range(y.shape[1])]
    )
    expected_q = np.asarray(
        [float(expected[index]["q_BH_640"]) for index in range(y.shape[1])]
    )
    expected_max = np.asarray(
        [float(expected[index]["p_maxT_FWER"]) for index in range(y.shape[1])]
    )
    return [
        {
            "quantity": "beta_MMR_adjusted",
            "max_abs_difference": float(np.max(np.abs(stats.beta - expected_beta))),
            "exact_within_1e-12": bool(
                np.max(np.abs(stats.beta - expected_beta)) <= 1e-12
            ),
        },
        {
            "quantity": "p_Freedman_Lane",
            "max_abs_difference": float(np.max(np.abs(p_value - expected_p))),
            "exact_within_1e-12": bool(np.max(np.abs(p_value - expected_p)) <= 1e-12),
        },
        {
            "quantity": "q_BH_640",
            "max_abs_difference": float(np.max(np.abs(q_value - expected_q))),
            "exact_within_1e-12": bool(np.max(np.abs(q_value - expected_q)) <= 1e-12),
        },
        {
            "quantity": "p_maxT_FWER",
            "max_abs_difference": float(np.max(np.abs(p_max - expected_max))),
            "exact_within_1e-12": bool(np.max(np.abs(p_max - expected_max)) <= 1e-12),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("results/patient_level_curvature")
    )
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260820)
    args = parser.parse_args()
    missing = [name for name in ORDER if not (args.root / name / "edge_tests.csv").exists()]
    if missing:
        raise FileNotFoundError(f"Missing completed variants: {missing}")

    tables = {name: load_edges(args.root, name) for name in ORDER}
    variant_rows = [read_rows(args.root / name / "qc.csv")[0] for name in ORDER]
    write_csv(args.root / "variant_summary.csv", variant_rows)
    primary = tables[PRIMARY]
    edge_indices = sorted(primary)
    primary_significant = {
        index for index in edge_indices if float(primary[index]["q_BH_640"]) < 0.05
    }
    primary_fwer = {
        index for index in edge_indices if float(primary[index]["p_maxT_FWER"]) < 0.05
    }

    comparison_rows: list[dict[str, object]] = []
    primary_beta = np.asarray(
        [float(primary[index]["beta_MMR_adjusted"]) for index in edge_indices]
    )
    primary_top = top_set(primary, args.top)
    for name in ORDER[1:]:
        table = tables[name]
        common = sorted(set(edge_indices) & set(table))
        left = np.asarray([float(primary[index]["beta_MMR_adjusted"]) for index in common])
        right = np.asarray([float(table[index]["beta_MMR_adjusted"]) for index in common])
        correlation = float(spearmanr(left, right).statistic)
        same_direction = float(np.mean(np.sign(left) == np.sign(right)))
        current_top = top_set(table, args.top)
        current_bh = {
            index for index in common if float(table[index]["q_BH_640"]) < 0.05
        }
        current_fwer = {
            index for index in common if float(table[index]["p_maxT_FWER"]) < 0.05
        }
        comparison_rows.append(
            {
                "primary": PRIMARY,
                "comparison": name,
                "common_edges": len(common),
                "spearman_beta": correlation,
                "direction_agreement_all": same_direction,
                f"top{args.top}_overlap": len(primary_top & current_top),
                "primary_BH_count": len(primary_significant),
                "comparison_BH_count": len(current_bh),
                "BH_intersection": len(primary_significant & current_bh),
                "primary_maxT_count": len(primary_fwer),
                "comparison_maxT_count": len(current_fwer),
                "maxT_intersection": len(primary_fwer & current_fwer),
            }
        )
    write_csv(args.root / "definition_comparison.csv", comparison_rows)

    candidate_rows: list[dict[str, object]] = []
    primary_order = sorted(
        edge_indices, key=lambda index: float(primary[index]["p_Freedman_Lane"])
    )
    for index in primary_order:
        if index not in primary_significant:
            continue
        base = primary[index]
        row: dict[str, object] = {
            "edge_index": index,
            "gene_u": base["gene_u"],
            "gene_v": base["gene_v"],
            "primary_beta": float(base["beta_MMR_adjusted"]),
            "primary_p": float(base["p_Freedman_Lane"]),
            "primary_q": float(base["q_BH_640"]),
            "primary_maxT_p": float(base["p_maxT_FWER"]),
            "primary_LOO_sign_stability": float(base["loo_sign_stability"]),
        }
        primary_direction = np.sign(float(base["beta_MMR_adjusted"]))
        q_support = 1
        sign_support = 1
        for name in ORDER[1:]:
            other = tables[name][index]
            beta = float(other["beta_MMR_adjusted"])
            q = float(other["q_BH_640"])
            row[f"beta_{name}"] = beta
            row[f"q_{name}"] = q
            row[f"maxT_p_{name}"] = float(other["p_maxT_FWER"])
            same = np.sign(beta) == primary_direction
            row[f"same_direction_{name}"] = bool(same)
            sign_support += int(same)
            q_support += int(q < 0.05)
        row["sign_support_count_of_5"] = sign_support
        row["BH_support_count_of_5"] = q_support
        row["all_five_same_direction"] = sign_support == 5
        candidate_rows.append(row)
    candidate_rows.sort(
        key=lambda row: (
            -int(row["all_five_same_direction"]),
            -int(row["BH_support_count_of_5"]),
            float(row["primary_p"]),
        )
    )
    write_csv(args.root / "primary_candidate_sensitivity.csv", candidate_rows)

    audit_rows = audit_primary(args.root, args.permutations, args.seed)
    write_csv(args.root / "reproducibility_audit.csv", audit_rows)
    scatter_svg(args.root / "definition_effect_scatter.svg", tables, primary_significant)

    all_same = [row for row in candidate_rows if bool(row["all_five_same_direction"])]
    supported_three = [
        row for row in candidate_rows if int(row["BH_support_count_of_5"]) >= 3
    ]
    summary = [
        "# 患者级曲率跨定义审计",
        "",
        "**状态：`experimental / definition-sensitive`。**",
        "",
        "## 整体一致性",
        "",
        f"主要定义 `{PRIMARY}` 有 {len(primary_significant)} 条 BH q<0.05 边、{len(primary_fwer)} 条 maxT p<0.05 边。",
        "",
        f"| 比较定义 | beta Spearman | 全边方向一致率 | 前{args.top}重合 | BH数 | 与主要BH交集 | maxT数 | 与主要maxT交集 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        summary.append(
            f"| {row['comparison']} | {float(row['spearman_beta']):.3f} | "
            f"{float(row['direction_agreement_all']):.3f} | {row[f'top{args.top}_overlap']} | "
            f"{row['comparison_BH_count']} | {row['BH_intersection']} | "
            f"{row['comparison_maxT_count']} | {row['maxT_intersection']} |"
        )
    summary.extend(
        [
            "",
            "## 主要候选的交叉支持",
            "",
            f"- 主要 BH 候选中，五个定义全部同方向：{len(all_same)}/{len(candidate_rows)}。",
            f"- 五个定义中至少三个达到各自 BH q<0.05：{len(supported_three)}/{len(candidate_rows)}。",
            "- ‘全部同方向’不等于独立复现，因为五个版本使用同一队列和部分相同数据。",
            "",
            "| 边 | primary beta | primary q | primary maxT p | 同向定义数/5 | BH支持数/5 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in candidate_rows[:20]:
        summary.append(
            f"| {row['gene_u']}—{row['gene_v']} | {float(row['primary_beta']):.5f} | "
            f"{float(row['primary_q']):.5f} | {float(row['primary_maxT_p']):.5f} | "
            f"{row['sign_support_count_of_5']} | {row['BH_support_count_of_5']} |"
        )
    summary.extend(
        [
            "",
            "## 重复性审计",
            "",
        ]
    )
    for row in audit_rows:
        summary.append(
            f"- `{row['quantity']}` 缓存数组独立复算最大绝对差："
            f"{float(row['max_abs_difference']):.3e}；1e-12 内一致：{row['exact_within_1e-12']}。"
        )
    summary.extend(
        [
            "",
            "## 结论边界",
            "",
            "候选的局部方向有一部分跨定义保持，但显著边数和全局汇总对距离、alpha 与模态明显敏感。外部队列和生物学正交验证前，只能报告为定义审计后的内部候选。",
            "",
        ]
    )
    (args.root / "sensitivity_summary.md").write_text(
        "\n".join(summary), encoding="utf-8"
    )
    print(f"Wrote comparison and reproducibility audit to {args.root}")


if __name__ == "__main__":
    main()
