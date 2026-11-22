"""Audit paired CPTAC colon protein matrices before curvature computation."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "external_validation_cptac_pdc000116"
QUANT = BASE / "input" / "quant"
META = BASE / "input" / "metadata"
OUT = BASE / "results" / "audit"
EDGE_TABLE = ROOT / "results" / "patient_level_curvature" / "integrated_orco_a0" / "edge_tests.csv"
TCGA_RNA = ROOT / "external_validation_tcga" / "input" / "rna"

TUMOR = QUANT / "COAD_proteomics_gene_abundance_log2_reference_intensity_normalized_Tumor.txt"
NORMAL = QUANT / "COAD_proteomics_gene_abundance_log2_reference_intensity_normalized_Normal.txt"
PHENOTYPE = META / "COAD_phenotype.txt"
CLINICAL = META / "COAD_meta.txt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def first_star_file() -> Path:
    files = sorted(TCGA_RNA.rglob("*.rna_seq.augmented_star_gene_counts.tsv"))
    if not files:
        raise FileNotFoundError("No TCGA STAR-count file is available for GENCODE mapping")
    return files[0]


def read_gencode_map(path: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    stable_to_gene: dict[str, str] = {}
    gene_to_stable: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if fields[0] == "gene_id" or len(fields) < 3 or not fields[0].startswith("ENSG"):
                continue
            stable = fields[0].split(".", 1)[0]
            gene = fields[1]
            stable_to_gene[stable] = gene
            gene_to_stable.setdefault(gene, []).append(stable)
    return stable_to_gene, gene_to_stable


def fixed_genes() -> list[str]:
    table = pd.read_csv(EDGE_TABLE)
    genes = sorted(set(table["gene_u"]).union(table["gene_v"]))
    if len(genes) != 93:
        raise ValueError(f"Expected 93 fixed graph genes, found {len(genes)}")
    return genes


def write_tsv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)


def main() -> None:
    tumor = pd.read_csv(TUMOR, sep="\t", index_col=0, na_values=["NA"])
    normal = pd.read_csv(NORMAL, sep="\t", index_col=0, na_values=["NA"])
    phenotype = pd.read_csv(PHENOTYPE, sep="\t", index_col=0, na_values=["NA"])
    clinical = pd.read_csv(CLINICAL, sep="\t", index_col=0, na_values=["NA"])

    tumor.index = tumor.index.str.split(".").str[0]
    normal.index = normal.index.str.split(".").str[0]
    if tumor.index.duplicated().any() or normal.index.duplicated().any():
        raise ValueError("Stable Ensembl IDs are not unique after version removal")

    paired = sorted(set(tumor.columns).intersection(normal.columns))
    star = first_star_file()
    stable_to_gene, gene_to_stable = read_gencode_map(star)
    genes = fixed_genes()
    tumor_ids = set(tumor.index)
    normal_ids = set(normal.index)

    mapping_rows: list[dict[str, object]] = []
    selected_stable: dict[str, str] = {}
    for gene in genes:
        candidates = gene_to_stable.get(gene, [])
        present_both = [stable for stable in candidates if stable in tumor_ids and stable in normal_ids]
        selected = present_both[0] if len(present_both) == 1 else ""
        if selected:
            selected_stable[gene] = selected
            tumor_values = tumor.loc[selected, paired]
            normal_values = normal.loc[selected, paired]
            t_missing = int(tumor_values.isna().sum())
            n_missing = int(normal_values.isna().sum())
        else:
            t_missing = len(paired)
            n_missing = len(paired)
        mapping_rows.append(
            {
                "gene": gene,
                "candidate_stable_ensembl_ids": "|".join(candidates),
                "present_in_both_matrix_count": len(present_both),
                "selected_stable_ensembl_id": selected,
                "tumor_missing_of_paired": t_missing,
                "normal_missing_of_paired": n_missing,
                "paired_complete_fraction": (2 * len(paired) - t_missing - n_missing) / (2 * len(paired)),
            }
        )
    mapping = pd.DataFrame(mapping_rows)
    write_tsv(OUT / "fixed_graph_protein_detection.tsv", mapping)

    pair_rows = []
    for case in paired:
        msi = phenotype.at[case, "MSI_H"] if case in phenotype.index else np.nan
        age = clinical.at[case, "Age"] if case in clinical.index else np.nan
        sex = clinical.at[case, "Sex"] if case in clinical.index else np.nan
        t_stage = clinical.at[case, "Path_Stage_pT"] if case in clinical.index else np.nan
        missing_t = 0
        missing_n = 0
        for stable in selected_stable.values():
            missing_t += int(pd.isna(tumor.at[stable, case]))
            missing_n += int(pd.isna(normal.at[stable, case]))
        pair_rows.append(
            {
                "case_id": case,
                "MSI_H": msi,
                "age": age,
                "sex": sex,
                "path_stage_pT": t_stage,
                "mapped_graph_nodes": len(selected_stable),
                "missing_graph_nodes_tumor": missing_t,
                "missing_graph_nodes_normal": missing_n,
                "complete_93_node_pair": len(selected_stable) == 93 and missing_t == 0 and missing_n == 0,
            }
        )
    pair_table = pd.DataFrame(pair_rows)
    write_tsv(OUT / "paired_case_audit.tsv", pair_table)

    labels = pair_table["MSI_H"].fillna("MISSING").value_counts().to_dict()
    rif1 = mapping.loc[mapping["gene"] == "RIF1"].iloc[0].to_dict()
    ube2n = mapping.loc[mapping["gene"] == "UBE2N"].iloc[0].to_dict()
    summary = {
        "data_identity": {
            "cohort": "CPTAC prospective colon; LinkedOmics pan-cancer data freeze v1.2 final matrices",
            "tumor_sha256": sha256(TUMOR),
            "normal_sha256": sha256(NORMAL),
            "phenotype_sha256": sha256(PHENOTYPE),
            "clinical_sha256": sha256(CLINICAL),
            "gencode_mapping_source": str(star.relative_to(ROOT)).replace("\\", "/"),
            "gencode_mapping_sha256": sha256(star),
        },
        "matrix": {
            "tumor_genes_by_samples": list(tumor.shape),
            "normal_genes_by_samples": list(normal.shape),
            "paired_cases": len(paired),
            "tumor_only_cases": sorted(set(tumor.columns) - set(normal.columns)),
            "normal_only_cases": sorted(set(normal.columns) - set(tumor.columns)),
        },
        "labels_in_paired_cases": labels,
        "network_mapping": {
            "fixed_nodes": 93,
            "uniquely_mapped_present_nodes": len(selected_stable),
            "unmapped_or_ambiguous_genes": mapping.loc[
                mapping["selected_stable_ensembl_id"] == "", "gene"
            ].tolist(),
            "complete_93_node_pairs": int(pair_table["complete_93_node_pair"].sum()),
            "RIF1": rif1,
            "UBE2N": ube2n,
        },
        "pre_curvature_decision": "pending",
    }
    (OUT / "input_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = f"""# CPTAC PDC000116公开输入数据审计

此审计在任何CPTAC RIF1--UBE2N曲率计算之前完成。

## 样本

- 肿瘤蛋白矩阵：{tumor.shape[0]}行、{tumor.shape[1]}例。
- 癌旁蛋白矩阵：{normal.shape[0]}行、{normal.shape[1]}例。
- 可按相同病例号直接配对：{len(paired)}例。
- 配对病例MSI标签：{json.dumps(labels, ensure_ascii=False)}。

## 固定图蛋白映射

- 固定图节点：93个。
- 能通过稳定Ensembl ID唯一映射且同时出现在肿瘤与癌旁矩阵：{len(selected_stable)}个。
- 完全没有93节点缺失的患者对：{int(pair_table['complete_93_node_pair'].sum())}例。
- RIF1映射：`{rif1['selected_stable_ensembl_id'] or '未映射'}`；肿瘤缺失{rif1['tumor_missing_of_paired']}/{len(paired)}，癌旁缺失{rif1['normal_missing_of_paired']}/{len(paired)}。
- UBE2N映射：`{ube2n['selected_stable_ensembl_id'] or '未映射'}`；肿瘤缺失{ube2n['tumor_missing_of_paired']}/{len(paired)}，癌旁缺失{ube2n['normal_missing_of_paired']}/{len(paired)}。

## 当前边界

本步骤只判断数据能否支持冻结问题，没有计算目标边曲率。蛋白矩阵已经是log2强度，不再取对数。若93个节点全部能映射但存在零散缺失，主分析按冻结协议将缺失节点权设为标准化下限`z=-3`，并以`z=0`中性插补和完整病例作为敏感性审计；若关键端点缺失或固定图无法映射，则停止主检验。
"""
    (OUT / "input_audit.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
