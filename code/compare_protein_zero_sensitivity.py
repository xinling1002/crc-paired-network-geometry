#!/usr/bin/env python
"""Compare primary missing-value and half-minimum protein-zero treatments."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from patient_level_curvature import write_csv


def read_rows(path: Path) -> dict[int, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {int(row["edge_index"]): row for row in csv.DictReader(stream)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--primary",
        type=Path,
        default=Path("results/patient_level_curvature/integrated_orco_a0/edge_tests.csv"),
    )
    parser.add_argument(
        "--floor",
        type=Path,
        default=Path("results/patient_level_curvature_floor/integrated_orco_a0/edge_tests.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/patient_level_curvature/protein_zero_sensitivity"),
    )
    args = parser.parse_args()
    primary = read_rows(args.primary)
    floor = read_rows(args.floor)
    common = sorted(set(primary) & set(floor))
    left = np.asarray([float(primary[index]["beta_MMR_adjusted"]) for index in common])
    right = np.asarray([float(floor[index]["beta_MMR_adjusted"]) for index in common])
    primary_bh = {index for index in common if float(primary[index]["q_BH_640"]) < 0.05}
    floor_bh = {index for index in common if float(floor[index]["q_BH_640"]) < 0.05}
    primary_fwer = {
        index for index in common if float(primary[index]["p_maxT_FWER"]) < 0.05
    }
    floor_fwer = {
        index for index in common if float(floor[index]["p_maxT_FWER"]) < 0.05
    }
    primary_top = set(
        sorted(common, key=lambda index: float(primary[index]["p_Freedman_Lane"]))[:30]
    )
    floor_top = set(
        sorted(common, key=lambda index: float(floor[index]["p_Freedman_Lane"]))[:30]
    )
    candidate_rows: list[dict[str, object]] = []
    for index in sorted(primary_bh):
        one = primary[index]
        two = floor[index]
        candidate_rows.append(
            {
                "edge_index": index,
                "gene_u": one["gene_u"],
                "gene_v": one["gene_v"],
                "primary_beta": float(one["beta_MMR_adjusted"]),
                "primary_q": float(one["q_BH_640"]),
                "primary_maxT_p": float(one["p_maxT_FWER"]),
                "floor_beta": float(two["beta_MMR_adjusted"]),
                "floor_q": float(two["q_BH_640"]),
                "floor_maxT_p": float(two["p_maxT_FWER"]),
                "same_direction": bool(
                    np.sign(float(one["beta_MMR_adjusted"]))
                    == np.sign(float(two["beta_MMR_adjusted"]))
                ),
                "floor_BH_support": bool(float(two["q_BH_640"]) < 0.05),
            }
        )
    candidate_rows.sort(key=lambda row: float(row["primary_q"]))
    write_csv(args.out / "primary_candidate_comparison.csv", candidate_rows)
    correlation = float(spearmanr(left, right).statistic)
    direction = float(np.mean(np.sign(left) == np.sign(right)))
    write_csv(
        args.out / "summary.csv",
        [
            {
                "common_edges": len(common),
                "spearman_beta": correlation,
                "direction_agreement": direction,
                "top30_overlap": len(primary_top & floor_top),
                "primary_BH": len(primary_bh),
                "floor_BH": len(floor_bh),
                "BH_intersection": len(primary_bh & floor_bh),
                "primary_maxT": len(primary_fwer),
                "floor_maxT": len(floor_fwer),
                "maxT_intersection": len(primary_fwer & floor_fwer),
            }
        ],
    )
    target = next(
        row for row in candidate_rows if {row["gene_u"], row["gene_v"]} == {"RIF1", "UBE2N"}
    )
    summary = [
        "# 蛋白零值处理敏感性",
        "",
        "**状态：`experimental`。主要分析把非正值视为未检出并作特征中位数填补；本分析改用特征半最小正值。**",
        "",
        f"- 640 边 beta Spearman：{correlation:.3f}。",
        f"- 全边方向一致率：{direction:.3f}。",
        f"- 前 30 名重合：{len(primary_top & floor_top)}/30。",
        f"- BH q<0.05：主要处理 {len(primary_bh)} 条，floor 处理 {len(floor_bh)} 条，交集 {len(primary_bh & floor_bh)} 条。",
        f"- maxT p<0.05：主要处理 {len(primary_fwer)} 条，floor 处理 {len(floor_fwer)} 条，交集 {len(primary_fwer & floor_fwer)} 条。",
        "",
        "## RIF1--UBE2N",
        "",
        f"- 主要处理：beta={float(target['primary_beta']):.6f}，q={float(target['primary_q']):.6f}，maxT p={float(target['primary_maxT_p']):.6f}。",
        f"- floor 处理：beta={float(target['floor_beta']):.6f}，q={float(target['floor_q']):.6f}，maxT p={float(target['floor_maxT_p']):.6f}。",
        "",
        "该候选的方向和严格显著性不依赖这两种蛋白零值机制；但平台对零值含义的说明仍应从医院或检测方追回。",
        "",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    print(f"Wrote protein-zero comparison to {args.out}")


if __name__ == "__main__":
    main()
