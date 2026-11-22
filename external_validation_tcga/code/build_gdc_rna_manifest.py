"""Freeze one TCGA STAR-count RNA file per case and tissue.

Selection is based only on metadata and TCGA barcodes, never expression or
curvature.  For each of the 50 previously audited paired cases, choose one
sample-type 01 Primary Tumor file and one type 11 Solid Tissue Normal file,
preferring vial A and then lexical barcode/file UUID order.
"""

from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
PAIRED = BASE / "results" / "paired_rna_case_metadata.tsv"
OUT = BASE / "results" / "tcga_rna_rif1_ube2n"
API = "https://api.gdc.cancer.gov"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def post(endpoint: str, payload: dict) -> dict:
    request = urllib.request.Request(
        API + endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def sample_code(barcode: str) -> str:
    parts = barcode.split("-")
    if len(parts) >= 4 and len(parts[3]) >= 2:
        return parts[3][:2]
    return ""


def vial(barcode: str) -> str:
    parts = barcode.split("-")
    return parts[3][2:3] if len(parts) >= 4 and len(parts[3]) >= 3 else "Z"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with PAIRED.open("r", encoding="utf-8", newline="") as handle:
        paired_rows = list(csv.DictReader(handle, delimiter="\t"))
    case_by_uuid = {row["case_id"]: row for row in paired_rows}

    filters = {
        "op": "and",
        "content": [
            {
                "op": "in",
                "content": {
                    "field": "cases.case_id",
                    "value": sorted(case_by_uuid),
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "files.data_type",
                    "value": "Gene Expression Quantification",
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "files.experimental_strategy",
                    "value": "RNA-Seq",
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "files.analysis.workflow_type",
                    "value": "STAR - Counts",
                },
            },
            {
                "op": "=",
                "content": {"field": "files.access", "value": "open"},
            },
        ],
    }
    payload = {
        "filters": filters,
        "fields": ",".join(
            [
                "file_id",
                "file_name",
                "md5sum",
                "file_size",
                "access",
                "data_format",
                "analysis.workflow_type",
                "created_datetime",
                "updated_datetime",
                "associated_entities.entity_id",
                "associated_entities.entity_submitter_id",
                "associated_entities.entity_type",
                "cases.case_id",
                "cases.submitter_id",
                "cases.project.project_id",
                "cases.samples.sample_id",
                "cases.samples.submitter_id",
                "cases.samples.sample_type",
            ]
        ),
        "format": "JSON",
        "size": "1000",
    }
    result = post("/files", payload)
    hits = result["data"]["hits"]
    (OUT / "gdc_candidate_rna_files.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    candidates: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    unclassified: list[dict[str, object]] = []
    for hit in hits:
        cases = [case for case in hit.get("cases", []) if case.get("case_id") in case_by_uuid]
        if len(cases) != 1:
            unclassified.append({"reason": "case_count", "file_id": hit.get("file_id"), "cases": cases})
            continue
        case = cases[0]
        entities = hit.get("associated_entities", [])
        barcodes = sorted(
            {
                str(entity.get("entity_submitter_id", ""))
                for entity in entities
                if entity.get("entity_submitter_id")
            }
        )
        classified = [barcode for barcode in barcodes if sample_code(barcode) in {"01", "11"}]
        if len(classified) != 1:
            # Fallback to returned sample barcodes only when the associated
            # entity does not expose a TCGA aliquot barcode.
            sample_barcodes = sorted(
                {
                    str(sample.get("submitter_id", ""))
                    for sample in case.get("samples", [])
                    if sample_code(str(sample.get("submitter_id", ""))) in {"01", "11"}
                }
            )
            classified = sample_barcodes
        if len(classified) != 1:
            unclassified.append(
                {
                    "reason": "sample_barcode_count",
                    "file_id": hit.get("file_id"),
                    "barcodes": barcodes,
                    "classified": classified,
                }
            )
            continue
        barcode = classified[0]
        code = sample_code(barcode)
        tissue = "T" if code == "01" else "N"
        meta = case_by_uuid[case["case_id"]]
        row: dict[str, object] = {
            "case_id": case["case_id"],
            "patient_id": meta["submitter_id"],
            "project": meta["project"],
            "tissue": tissue,
            "sample_type_code": code,
            "associated_entity_submitter_id": barcode,
            "file_id": hit["file_id"],
            "file_name": hit["file_name"],
            "md5sum": hit.get("md5sum", ""),
            "file_size": int(hit.get("file_size", 0)),
            "data_format": hit.get("data_format", ""),
            "workflow_type": hit.get("analysis", {}).get("workflow_type", ""),
            "created_datetime": hit.get("created_datetime", ""),
            "updated_datetime": hit.get("updated_datetime", ""),
            "download_url": f"{API}/data/{hit['file_id']}",
        }
        candidates[(meta["submitter_id"], tissue)].append(row)

    selected: list[dict[str, object]] = []
    selection_counts: Counter[int] = Counter()
    missing: list[str] = []
    for metadata in sorted(paired_rows, key=lambda row: row["submitter_id"]):
        patient_id = metadata["submitter_id"]
        for tissue in ("N", "T"):
            rows = candidates.get((patient_id, tissue), [])
            selection_counts[len(rows)] += 1
            if not rows:
                missing.append(f"{patient_id}|{tissue}")
                continue
            rows.sort(
                key=lambda row: (
                    vial(str(row["associated_entity_submitter_id"])) != "A",
                    str(row["associated_entity_submitter_id"]),
                    str(row["file_id"]),
                )
            )
            chosen = dict(rows[0])
            chosen["candidate_file_count"] = len(rows)
            chosen["selection_rule"] = "vial_A_then_lexical_barcode_then_file_uuid"
            selected.append(chosen)

    if missing or len(selected) != 2 * len(paired_rows):
        raise RuntimeError(
            f"Could not freeze one N/T file for every case: missing={missing}, selected={len(selected)}"
        )
    if unclassified:
        (OUT / "gdc_unclassified_rna_files.json").write_text(
            json.dumps(unclassified, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    fieldnames = list(selected[0])
    manifest_path = OUT / "gdc_rna_manifest.tsv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(selected)

    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gdc_api": API,
        "query_hit_count": len(hits),
        "paired_case_count": len(paired_rows),
        "selected_file_count": len(selected),
        "selected_total_bytes": sum(int(row["file_size"]) for row in selected),
        "selection_candidate_counts": {
            str(count): occurrences for count, occurrences in sorted(selection_counts.items())
        },
        "unclassified_file_count": len(unclassified),
        "missing_patient_tissue": missing,
        "all_files_star_counts": all(row["workflow_type"] == "STAR - Counts" for row in selected),
        "all_sample_codes_expected": all(row["sample_type_code"] in {"01", "11"} for row in selected),
        "manifest_sha256": sha256(manifest_path),
        "paired_metadata_sha256": sha256(PAIRED),
    }
    (OUT / "gdc_rna_manifest_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
