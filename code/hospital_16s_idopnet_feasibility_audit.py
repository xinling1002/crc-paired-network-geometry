#!/usr/bin/env python
"""Audit the frozen hospital-16S IDOPnet clustering feasibility gate."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CLUSTER = ROOT / "results" / "hospital_16s_network_curvature" / "idopnet" / "clustering"
UPSTREAM = ROOT / "references" / "CRC_adenoma_code" / "CRC_adenoma_code-main" / "binary-function-cluster.py"
PROTOCOL = ROOT / "notes" / "hospital_16s_network_curvature_protocol.md"
WORKBOOK = ROOT / "SampleID_Group.xlsx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest.upper()


def main() -> None:
    rows = []
    sizes_by_k: dict[int, np.ndarray] = {}
    for k in range(5, 13):
        path = CLUSTER / f"k{k}_result_arrays.npz"
        arrays = np.load(path)
        assignments = arrays["assignments"].astype(int)
        sizes = np.bincount(assignments, minlength=k + 1)[1:]
        sizes_by_k[k] = sizes
        rows.append(
            {
                "k": k,
                "module_sizes": "|".join(str(int(value)) for value in sizes),
                "minimum_module_size": int(np.min(sizes)),
                "maximum_module_size": int(np.max(sizes)),
                "empty_modules": int(np.sum(sizes == 0)),
                "modules_below_5": int(np.sum(sizes < 5)),
                "passes_frozen_all_modules_at_least_5": int(np.all(sizes >= 5)),
                "array_sha256": sha256(path),
            }
        )
    with (CLUSTER / "feasibility_gate_audit.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure_dir = CLUSTER.parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.plot([row["k"] for row in rows], [row["minimum_module_size"] for row in rows], marker="o", color="#356A96", linewidth=2)
    ax.axhline(5, color="#A54B3F", linestyle="--", linewidth=1.5, label="Frozen minimum = 5")
    ax.set_xticks(range(5, 13))
    ax.set_xlabel("Candidate module count k")
    ax.set_ylabel("Smallest fitted module (genera)")
    ax.set_title("Hospital 16S IDOPnet feasibility gate")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_dir / "idopnet_module_size_feasibility.png", dpi=240)
    plt.close(fig)

    valid = [row for row in rows if row["passes_frozen_all_modules_at_least_5"] == 1]
    manifest = {
        "analysis": "hospital 16S IDOPnet frozen clustering feasibility audit",
        "candidate_k": [5, 12],
        "input_genera": 102,
        "samples": 130,
        "normal": 65,
        "tumor": 65,
        "seed": 20260910,
        "iter_max": 250,
        "frozen_gate": "every module must contain at least five genera",
        "valid_solutions": len(valid),
        "decision": "stop_before_network_and_curvature" if not valid else "continue_with_minimum_BIC_valid_solution",
        "reason": "all k=5..12 fits contain at least one module smaller than five genera" if not valid else "gate passed",
        "important_distinction": "this is a model-feasibility failure, not a negative biological curvature result",
        "hashes": {
            "workbook": sha256(WORKBOOK),
            "upstream_author_code": sha256(UPSTREAM),
            "protocol": sha256(PROTOCOL),
            "audit_code": sha256(Path(__file__)),
        },
    }
    (CLUSTER.parent / "feasibility_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 医院 16S 的 IDOPnet 可行性审计",
        "",
        "## 结论",
        "",
        "按照事先冻结的规则，医院 16S 的 IDOPnet 路线停在模块聚类阶段，没有继续制造一张患者级 IDOP 网络，也没有计算其 ORC/Forman 曲率。原因不是曲率结果不显著，而是建图前的稳定性门槛没有通过。",
        "",
        "- 输入：130 份组织（65 N、65 T），经标签无关过滤后 102 个有明确属名的菌属。",
        "- 候选模块数：k=5..12；固定随机种子 20260910；每个模型最多 250 次迭代。",
        "- 预设门槛：每个模块至少含 5 个菌属。",
        f"- 通过门槛的候选数：{len(valid)}。",
        "- 每个 k 都出现了小于 5 个菌属的模块，有的拟合还产生空模块或单菌属模块。",
        "",
        "![模块稳定性门槛](figures/idopnet_module_size_feasibility.png)",
        "",
        "## 为什么必须停",
        "",
        "IDOPnet 先把具有相似 abundance–Habitat Index 曲线的菌属压缩成模块，再在模块之间估计 qdODE 有向作用。如果模块为空、只有一个菌属或过小，后面的方向、正负号和曲率会高度依赖一次聚类分配。继续选择某个失败模型，会把算法不稳定误写成生物网络重构。",
        "",
        "## 这不等于什么",
        "",
        "这不等于‘医院微生物没有网络变化’，也不等于‘IDOPnet 方法无效’。它只说明：在本院 102 个通过过滤的属、当前样本量和冻结参数下，无法得到满足本研究稳定性要求的 IDOPnet 模块划分。若将来放宽门槛、改用物种/ASV 输入或扩大样本量，只能作为新的探索性协议重新运行，不能冒充本次预设分析。",
    ]
    (CLUSTER.parent / "RESULTS_SUMMARY_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
