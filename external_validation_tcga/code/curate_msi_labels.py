"""Curate high-confidence MSI labels for paired TCGA COAD/READ cases.

The label rule is intentionally conservative and was fixed before any TCGA
curvature outcome was computed:

* MSI-H proxy: MANTIS > 0.6 and MSIsensor >= 10;
* MSS proxy: MANTIS < 0.4 and MSIsensor < 3;
* all missing, intermediate, or discordant combinations are excluded.

MSI-H/MSS are kept as MSI labels.  They are not silently renamed as pathology
IHC dMMR/pMMR labels.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
PAIRED = BASE / "results" / "paired_rna_case_metadata.tsv"
LABEL_DIR = BASE / "input" / "labels"
SAMPLE_FILE = LABEL_DIR / "cbioportal_coadread_pancan_sample.txt"
PATIENT_FILE = LABEL_DIR / "cbioportal_coadread_pancan_patient.txt"
COMMIT_FILE = LABEL_DIR / "cbioportal_datahub_master_commit.json"
OUT = BASE / "results" / "tcga_rna_rif1_ube2n"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_cbioportal(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        data_lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(data_lines, delimiter="\t"))


def number(value: str | None) -> float:
    try:
        parsed = float(value or "")
    except ValueError:
        return math.nan
    return parsed if math.isfinite(parsed) else math.nan


def classify(mantis: float, msisensor: float) -> tuple[str, str]:
    if not math.isfinite(mantis) or not math.isfinite(msisensor):
        return "EXCLUDE", "missing_score"
    if mantis > 0.6 and msisensor >= 10.0:
        return "MSI-H", "concordant_high"
    if mantis < 0.4 and msisensor < 3.0:
        return "MSS", "concordant_stable"
    if 0.4 <= mantis <= 0.6 or 3.0 <= msisensor < 10.0:
        return "EXCLUDE", "intermediate_score"
    return "EXCLUDE", "discordant_algorithms"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paired_rows = read_tsv(PAIRED)
    paired = {row["submitter_id"]: row for row in paired_rows}
    samples = read_cbioportal(SAMPLE_FILE)
    patients = {
        row["PATIENT_ID"]: row for row in read_cbioportal(PATIENT_FILE)
    }
    primary_by_patient: dict[str, list[dict[str, str]]] = {}
    for row in samples:
        if row.get("SAMPLE_TYPE") == "Primary":
            primary_by_patient.setdefault(row["PATIENT_ID"], []).append(row)

    output: list[dict[str, object]] = []
    for patient_id, metadata in paired.items():
        candidates = primary_by_patient.get(patient_id, [])
        # Deterministic choice only matters if Datahub ever contains multiple
        # primary sample records for one TCGA patient.
        candidates.sort(key=lambda row: row.get("SAMPLE_ID", ""))
        selected = candidates[0] if candidates else {}
        mantis = number(selected.get("MSI_SCORE_MANTIS"))
        msisensor = number(selected.get("MSI_SENSOR_SCORE"))
        label, reason = classify(mantis, msisensor)
        subtype = patients.get(patient_id, {}).get("SUBTYPE", "")
        subtype_class = (
            "MSI"
            if subtype.endswith("_MSI")
            else "NON_MSI"
            if subtype.endswith(("_CIN", "_GS"))
            else "MISSING"
        )
        subtype_concordant = (
            (label == "MSI-H" and subtype_class in {"MSI", "MISSING"})
            or (label == "MSS" and subtype_class in {"NON_MSI", "MISSING"})
            or label == "EXCLUDE"
        )
        output.append(
            {
                **metadata,
                "cbioportal_sample_id": selected.get("SAMPLE_ID", ""),
                "msi_score_mantis": "" if not math.isfinite(mantis) else mantis,
                "msisensor_score": "" if not math.isfinite(msisensor) else msisensor,
                "pancan_subtype": subtype,
                "high_confidence_msi_label": label,
                "label_reason": reason,
                "subtype_concordant_or_missing": subtype_concordant,
                "analysis_included": label in {"MSI-H", "MSS"},
            }
        )

    fieldnames = list(output[0])
    with (OUT / "curated_paired_msi_labels.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(output)

    counts = Counter(str(row["high_confidence_msi_label"]) for row in output)
    reasons = Counter(str(row["label_reason"]) for row in output)
    by_project = Counter(
        (str(row["project"]), str(row["high_confidence_msi_label"]))
        for row in output
    )
    commit = json.loads(COMMIT_FILE.read_text(encoding="utf-8"))
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "curvature_outcome_seen_before_rule": False,
        "label_type": "high-confidence computational MSI proxy; not direct MMR IHC",
        "rule": {
            "MSI-H": "MANTIS > 0.6 AND MSIsensor >= 10",
            "MSS": "MANTIS < 0.4 AND MSIsensor < 3",
            "EXCLUDE": "missing, intermediate, or discordant scores",
        },
        "paired_cases_total": len(output),
        "counts": dict(counts),
        "exclusion_reasons": dict(reasons),
        "counts_by_project": {
            f"{project}|{label}": count
            for (project, label), count in sorted(by_project.items())
        },
        "all_nonexcluded_subtypes_concordant_or_missing": all(
            bool(row["subtype_concordant_or_missing"])
            for row in output
            if bool(row["analysis_included"])
        ),
        "sources": {
            "sample_file": {
                "path": str(SAMPLE_FILE.relative_to(BASE.parent)),
                "sha256": sha256(SAMPLE_FILE),
            },
            "patient_file": {
                "path": str(PATIENT_FILE.relative_to(BASE.parent)),
                "sha256": sha256(PATIENT_FILE),
            },
            "datahub_commit_sha": commit["sha"],
            "paired_metadata_sha256": sha256(PAIRED),
        },
    }
    (OUT / "msi_label_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = [
        "# TCGA配对RNA病例的MSI标签整理",
        "",
        "## 冻结规则",
        "",
        "- MSI-H：MANTIS > 0.6 且 MSIsensor >= 10。",
        "- MSS：MANTIS < 0.4 且 MSIsensor < 3。",
        "- 任一分数缺失、处于中间区间或两算法不一致：排除。",
        "- 标签保持写作 MSI-H/MSS，不把计算标签直接改称dMMR/pMMR。",
        "",
        "该规则在查看任何TCGA曲率结果之前冻结。",
        "",
        "## 结果",
        "",
        f"- 配对RNA病例：{len(output)}。",
        f"- MSI-H：{counts['MSI-H']}。",
        f"- MSS：{counts['MSS']}。",
        f"- 排除：{counts['EXCLUDE']}。",
        "",
        "排除原因：",
        "",
    ]
    report.extend(f"- {reason}: {count}" for reason, count in sorted(reasons.items()) if reason not in {"concordant_high", "concordant_stable"})
    report.extend(
        [
            "",
            "## 解释边界",
            "",
            "MANTIS和MSIsensor是基于DNA测序的计算MSI指标。MSI-H通常与dMMR相关，MSS通常与pMMR相关，"
            "但这不是医院四蛋白IHC结果，论文中必须称作MSI-H/MSS外部方向验证。",
            "",
            "MSI-H只有5例，因此估计精度和置换分辨率有限。不能因样本小而改变标签阈值、扩大终点或重新挑边。",
        ]
    )
    (OUT / "msi_label_audit.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
