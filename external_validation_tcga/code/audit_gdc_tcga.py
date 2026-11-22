"""Read-only GDC metadata audit for an external TCGA COAD/READ validation.

This script intentionally downloads no expression matrix.  Its purpose is to
establish, before analysis, whether the GDC metadata can support the planned
external *RNA-only direction validation* and whether it can support the much
stronger paired RNA+protein replication (it cannot establish the latter).
"""

from __future__ import annotations

import json
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)
API = "https://api.gdc.cancer.gov"
PROJECTS = ["TCGA-COAD", "TCGA-READ"]


def post(endpoint: str, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        API + endpoint,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        return json.loads(response.read().decode("utf-8"))


def project_filter(extra=None):
    content = [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": PROJECTS}}
    ]
    if extra:
        content.extend(extra)
    return {"op": "and", "content": content}


def expr_cases(sample_type: str):
    payload = {
        "filters": project_filter([
            {"op": "=", "content": {"field": "files.data_type", "value": "Gene Expression Quantification"}},
            {"op": "=", "content": {"field": "files.experimental_strategy", "value": "RNA-Seq"}},
            {"op": "=", "content": {"field": "cases.samples.sample_type", "value": sample_type}},
        ]),
        "fields": ",".join([
            "file_id", "file_name", "data_type", "experimental_strategy", "analysis.workflow_type",
            "cases.case_id", "cases.submitter_id", "cases.project.project_id",
            "cases.samples.sample_id", "cases.samples.submitter_id", "cases.samples.sample_type",
        ]),
        "format": "JSON",
        "size": "10000",
    }
    data = post("/files", payload)
    hits = data["data"]["hits"]
    case_ids = set()
    by_project = Counter()
    workflow = Counter()
    for hit in hits:
        for case in hit.get("cases", []):
            case_ids.add(case["case_id"])
            project = case.get("project", {}).get("project_id", "unknown")
            by_project[project] += 1
        wf = hit.get("analysis", {}).get("workflow_type", "unknown")
        workflow[wf] += 1
    return {
        "sample_type": sample_type,
        "file_count": len(hits),
        "case_ids": sorted(case_ids),
        "case_count": len(case_ids),
        "files_by_project": dict(by_project),
        "workflow_counts": dict(workflow),
    }


def clinical_metadata():
    payload = {
        "filters": project_filter(),
        "fields": ",".join([
            "case_id", "submitter_id", "project.project_id",
            "demographic.gender", "demographic.year_of_birth",
            "diagnoses.age_at_diagnosis", "diagnoses.ajcc_pathologic_t",
            "diagnoses.tumor_stage", "diagnoses.classification_of_tumor",
            "follow_ups.molecular_tests.test_name", "follow_ups.molecular_tests.test_result",
            "follow_ups.molecular_tests.mismatch_repair_mutation",
            "samples.sample_type", "samples.submitter_id",
        ]),
        "format": "JSON",
        "size": "10000",
    }
    return post("/cases", payload)["data"]["hits"]


def msi_file_metadata():
    """Check whether GDC file metadata itself supplies a populated MSI label."""
    payload = {
        "filters": project_filter(),
        "fields": ",".join([
            "file_id", "data_type", "experimental_strategy", "msi_status",
            "cases.case_id", "cases.submitter_id", "cases.project.project_id",
        ]),
        "format": "JSON",
        "size": "10000",
    }
    hits = post("/files", payload)["data"]["hits"]
    populated = Counter()
    case_ids = set()
    for hit in hits:
        status = hit.get("msi_status")
        if nonempty(status):
            populated[str(status)] += 1
            case_ids.update(c.get("case_id") for c in hit.get("cases", []) if c.get("case_id"))
    return {"file_count_checked": len(hits), "populated_status_counts": dict(populated), "case_count_with_any_file_status": len(case_ids)}


def nonempty(value):
    return value not in (None, "", "not reported", "Not Reported", "'--", "--")


def first_nonempty(records, key):
    for r in records or []:
        if nonempty(r.get(key)):
            return r.get(key)
    return None


def write_report(tumor, normal, clinical, msi_files):
    paired = sorted(set(tumor["case_ids"]) & set(normal["case_ids"]))
    paired_set = set(paired)
    counts = Counter()
    matched_rows = []
    for case in clinical:
        cid = case["case_id"]
        if cid not in paired_set:
            continue
        diagnoses = case.get("diagnoses", [])
        age = first_nonempty(diagnoses, "age_at_diagnosis")
        tstage = first_nonempty(diagnoses, "ajcc_pathologic_t")
        stage = first_nonempty(diagnoses, "tumor_stage")
        project = case.get("project", {}).get("project_id", "unknown")
        counts["paired_rna_cases"] += 1
        counts[f"paired_rna_{project}"] += 1
        counts["age_available"] += int(nonempty(age))
        counts["pathologic_t_available"] += int(nonempty(tstage))
        counts["tumor_stage_available"] += int(nonempty(stage))
        matched_rows.append({
            "case_id": cid,
            "submitter_id": case.get("submitter_id"),
            "project": project,
            "age_at_diagnosis_days": age,
            "ajcc_pathologic_t": tstage,
            "tumor_stage": stage,
        })

    mapping = None
    mapping_error = None
    try:
        req = urllib.request.Request(API + "/cases/_mapping", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as response:
            mapping = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # audit should remain useful if mapping endpoint changes
        mapping_error = repr(exc)

    mapping_blob = json.dumps(mapping, ensure_ascii=False).lower() if mapping else ""
    msi_fields_visible = sorted({term for term in ["msi", "mismatch", "microsatellite"] if term in mapping_blob})
    now = datetime.now(timezone.utc).isoformat()
    result = {
        "audit_timestamp_utc": now,
        "projects": PROJECTS,
        "scope": "metadata-only; no expression or clinical raw files downloaded",
        "tumor_rna": {k: v for k, v in tumor.items() if k != "case_ids"},
        "normal_rna": {k: v for k, v in normal.items() if k != "case_ids"},
        "paired_rna": {
            "case_count": len(paired),
            "by_project": {"TCGA-COAD": counts["paired_rna_TCGA-COAD"], "TCGA-READ": counts["paired_rna_TCGA-READ"]},
            "age_available": counts["age_available"],
            "pathologic_t_available": counts["pathologic_t_available"],
            "tumor_stage_available": counts["tumor_stage_available"],
        },
        "mmr_msi_metadata": {
            "mapping_keyword_hits": msi_fields_visible,
            "file_metadata_audit": msi_files,
            "interpretation": "GDC core case metadata must not be assumed to provide a complete, analysis-ready dMMR/pMMR label. A curated, documented TCGA MSI/MMR source is required before subgroup testing.",
            "status": "CURATION_REQUIRED",
        },
        "protein_layer": {
            "status": "NOT_AUDITED_IN_GDC_TCGA_QUERY",
            "interpretation": "This GDC audit establishes RNA availability only. It does not establish a matched protein layer. A strict reproduction of the hospital RNA+protein protocol therefore cannot be claimed from this audit; CPTAC or another documented proteogenomic cohort must be audited separately.",
        },
        "eligibility": {
            "strict_paired_rna_protein_replication": "NOT_ESTABLISHED",
            "external_paired_rna_only_direction_validation": "CONDITIONALLY_FEASIBLE_IF_CURATED_MMR_MSI_LABELS_ARE_LINKED_AND_PREDECLARED",
            "tcga_tumor_only_support_analysis": "FEASIBLE_BUT_NOT_A_REPLICATION",
        },
    }
    (OUT / "gdc_tcga_availability_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "paired_rna_case_metadata.tsv").write_text(
        "case_id\tsubmitter_id\tproject\tage_at_diagnosis_days\tajcc_pathologic_t\ttumor_stage\n" +
        "\n".join("\t".join(str(row[k] if row[k] is not None else "") for k in [
            "case_id", "submitter_id", "project", "age_at_diagnosis_days", "ajcc_pathologic_t", "tumor_stage"
        ]) for row in matched_rows) + "\n", encoding="utf-8")

    lines = [
        "# TCGA-COAD/READ 外部验证：GDC 可用性审计",
        "",
        f"审计时间（UTC）：{now}",
        "",
        "## 本次审计回答的问题",
        "",
        "在下载表达矩阵之前，核对 GDC 是否能支持：① 配对 N/T RNA；② 诊断年龄与 T 分期协变量；③ 可用于分组的 MMR/MSI 标签；④ 与本院 RNA+蛋白方案相同的严格复现。",
        "",
        "## GDC RNA 元数据结果",
        "",
        f"- Primary Tumor RNA 文件：{tumor['file_count']}；涉及病例：{tumor['case_count']}。",
        f"- Solid Tissue Normal RNA 文件：{normal['file_count']}；涉及病例：{normal['case_count']}。",
        f"- 同时拥有两类 RNA 文件的病例交集：**{len(paired)}**。",
        f"- 该交集中 TCGA-COAD：{counts['paired_rna_TCGA-COAD']}；TCGA-READ：{counts['paired_rna_TCGA-READ']}。",
        f"- 交集中诊断年龄可用：{counts['age_available']}；病理 T 分期可用：{counts['pathologic_t_available']}；总体分期可用：{counts['tumor_stage_available']}。",
        "",
        "## 关键结论",
        "",
        "1. **TCGA GDC 可用于审计配对 RNA 的外部验证可行性。** 但在真正下载数据前，仍需锁定每例选用的一个肿瘤和一个正常 RNA 样本，处理重复 aliquot 和批次。",
        "2. **这不是原样多组学复现。** 本院主分析把 RNA 和蛋白共同放入节点权；本次 GDC 审计只建立 RNA 可用性，不能据此声称已有外部蛋白层。",
        "3. **MMR/MSI 标签仍需外部、可追溯的整理。** 不能仅凭 GDC 常规病例字段假定每例都有 dMMR/pMMR。外部验证必须预先固定标签来源、阈值、冲突处理和缺失处理。",
        "4. **最合适的近期目标：外部配对 RNA-only 方向验证。** 固定 Reactome 93/640 拓扑与 RIF1–UBE2N；将节点权预先定义为 RNA-only；仅检验该边 dMMR/pMMR 的 T−N 效应方向，不重新从 640 边中挑候选。",
        "",
        "## 仍未满足的严格复现条件",
        "",
        "- 与本院一致的患者配对 RNA+蛋白层；",
        "- 完整、可信、预先固定的 dMMR/pMMR 或 MSI 标签；",
        "- 统一的癌旁定义、样本处理和协变量结构；",
        "- 独立 proteogenomic 队列中的重复。",
        "",
        "## 下一步（下载前预注册）",
        "",
        "1. 固定 TCGA 纳入规则：COAD+READ、Primary Tumor 与 Solid Tissue Normal、每例一个 RNA 文件。",
        "2. 固定 MMR/MSI 标签来源及分类规则，并与 TCGA barcode 对齐。",
        "3. 冻结 RNA-only 节点权、距离、α=0、同一 Reactome 93/640 图和统计模型。",
        "4. 主要终点仅为 RIF1–UBE2N 的 dMMR 系数方向；同时报告效应、CI、置换 p 和样本数。",
        "5. 将全 640 边扫描留作明确标记的探索性附录，而不是确认性主要结果。",
    ]
    (OUT / "gdc_tcga_availability_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    tumor = expr_cases("Primary Tumor")
    normal = expr_cases("Solid Tissue Normal")
    clinical = clinical_metadata()
    msi_files = msi_file_metadata()
    write_report(tumor, normal, clinical, msi_files)
