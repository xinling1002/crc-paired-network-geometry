"""Audit the PDC TMT design used by the public CPTAC COAD proteome matrices.

The output is metadata-only.  It checks how tumor and adjacent-normal aliquots
map to TMT10 plexes and attaches MSI labels only after the frozen edge test.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parents[1]
AUDIT = BASE / "results" / "audit"
RESULT = BASE / "results" / "rif1_ube2n"
CHANNELS = (
    "tmt_126", "tmt_127n", "tmt_127c", "tmt_128n", "tmt_128c",
    "tmt_129n", "tmt_129c", "tmt_130n", "tmt_130c", "tmt_131",
)


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = list(rows[0])
    for row in rows[1:]:
        fields.extend(key for key in row if key not in fields)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    biospec_payload = json.loads((AUDIT / "pdc_probe_biospecimen.json").read_text(encoding="utf-8"))
    design_payload = json.loads((AUDIT / "pdc_probe_experimental_design.json").read_text(encoding="utf-8"))
    biospec = biospec_payload["data"]["biospecimenPerStudy"]
    design = design_payload["data"]["studyExperimentalDesign"]
    by_aliquot = {row["aliquot_id"]: row for row in biospec}
    if len(by_aliquot) != len(biospec):
        raise ValueError("PDC biospecimen aliquot IDs are not unique")

    aliquot_rows: list[dict[str, object]] = []
    for plex in design:
        for channel in CHANNELS:
            for aliquot in plex.get(channel) or []:
                aliquot_id = aliquot["aliquot_id"]
                bio = by_aliquot.get(aliquot_id)
                is_reference = aliquot.get("aliquot_submitter_id") == "ColonRef"
                aliquot_rows.append(
                    {
                        "case_id": None if bio is None else bio["case_submitter_id"],
                        "sample_type": "Reference pool" if is_reference else (None if bio is None else bio["sample_type"]),
                        "aliquot_id": aliquot_id,
                        "aliquot_submitter_id": aliquot.get("aliquot_submitter_id"),
                        "plex": plex["plex_dataset_name"],
                        "experiment_number": plex["experiment_number"],
                        "channel": channel,
                        "is_reference_pool": is_reference,
                        "matched_to_biospecimen": bio is not None,
                    }
                )
    write_tsv(AUDIT / "pdc_tmt_aliquot_map.tsv", aliquot_rows)

    non_reference = [row for row in aliquot_rows if not row["is_reference_pool"]]
    by_case: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for row in non_reference:
        if row["case_id"] is None:
            continue
        kind = str(row["sample_type"])
        if kind in by_case[str(row["case_id"])]:
            raise ValueError(f"Duplicate {kind} aliquot for {row['case_id']}")
        by_case[str(row["case_id"])][kind] = row

    patient = pd.read_csv(RESULT / "patient_curvature.tsv", sep="\t")
    patient_by_case = patient.set_index("case_id")
    pair_rows: list[dict[str, object]] = []
    for case in sorted(by_case):
        entries = by_case[case]
        tumor = entries.get("Primary Tumor")
        normal = entries.get("Solid Tissue Normal")
        if tumor is None or normal is None:
            continue
        label = patient_by_case.at[case, "MSI_H"] if case in patient_by_case.index else None
        included = bool(patient_by_case.at[case, "included_primary_model"]) if case in patient_by_case.index else False
        pair_rows.append(
            {
                "case_id": case,
                "MSI_H": label,
                "included_primary_model": included,
                "tumor_plex": tumor["plex"],
                "tumor_experiment_number": tumor["experiment_number"],
                "tumor_channel": tumor["channel"],
                "normal_plex": normal["plex"],
                "normal_experiment_number": normal["experiment_number"],
                "normal_channel": normal["channel"],
                "same_plex": tumor["plex"] == normal["plex"],
            }
        )
    write_tsv(AUDIT / "pdc_tmt_paired_case_map.tsv", pair_rows)

    primary = [row for row in pair_rows if row["included_primary_model"]]
    tumor_plex_counts = defaultdict(lambda: Counter({"Yes": 0, "No": 0}))
    normal_plex_counts = defaultdict(lambda: Counter({"Yes": 0, "No": 0}))
    for row in primary:
        if row["MSI_H"] in {"Yes", "No"}:
            tumor_plex_counts[row["tumor_plex"]][row["MSI_H"]] += 1
            normal_plex_counts[row["normal_plex"]][row["MSI_H"]] += 1
    plex_rows = []
    all_plexes = sorted(set(tumor_plex_counts) | set(normal_plex_counts))
    for plex in all_plexes:
        plex_rows.append(
            {
                "plex": plex,
                "tumor_MSI_H": tumor_plex_counts[plex]["Yes"],
                "tumor_MSS": tumor_plex_counts[plex]["No"],
                "normal_MSI_H": normal_plex_counts[plex]["Yes"],
                "normal_MSS": normal_plex_counts[plex]["No"],
            }
        )
    write_tsv(AUDIT / "pdc_tmt_plex_by_msi.tsv", plex_rows)

    matched_nonreference = sum(bool(row["matched_to_biospecimen"]) for row in non_reference)
    summary = {
        "pdc_study": "PDC000116",
        "plex_count": len(design),
        "experiment_type_counts": dict(Counter(row["experiment_type"] for row in design)),
        "biospecimen_record_count": len(biospec),
        "nonreference_design_aliquot_count": len(non_reference),
        "nonreference_design_aliquots_matched_to_biospecimen": matched_nonreference,
        "reference_pool_channel_count": sum(bool(row["is_reference_pool"]) for row in aliquot_rows),
        "complete_tumor_normal_pairs_in_pdc": len(pair_rows),
        "paired_cases_present_in_linkedomics_labeled_set": sum(row["case_id"] in patient_by_case.index for row in pair_rows),
        "primary_model_pairs_mapped": len(primary),
        "primary_same_plex_pairs": sum(bool(row["same_plex"]) for row in primary),
        "primary_different_plex_pairs": sum(not bool(row["same_plex"]) for row in primary),
        "primary_tumor_plex_count": len({row["tumor_plex"] for row in primary}),
        "primary_normal_plex_count": len({row["normal_plex"] for row in primary}),
        "note": (
            "The public matrices are reference-channel normalized log2 intensities. "
            "Tumor-normal pairing controls patient-level biology but does not automatically "
            "remove a plex contrast when the two aliquots are in different plexes."
        ),
    }
    (AUDIT / "pdc_tmt_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = f"""# PDC000116 TMT批次审计

- PDC返回{summary['plex_count']}个TMT10 plex，{summary['nonreference_design_aliquot_count']}个非参考通道样本。
- 其中{summary['nonreference_design_aliquots_matched_to_biospecimen']}个可唯一映射到PDC biospecimen记录。
- PDC中共有{summary['complete_tumor_normal_pairs_in_pdc']}位患者同时具有肿瘤和癌旁样本；冻结主模型的{summary['primary_model_pairs_mapped']}位全部完成映射。
- 主模型中，同一plex内的肿瘤—癌旁配对为{summary['primary_same_plex_pairs']}对，不同plex为{summary['primary_different_plex_pairs']}对。

配对设计消除了患者之间许多固定差异，但如果同一患者的肿瘤和癌旁位于不同plex，简单作差不能在数学上保证完全消除plex效应。因此，plex信息用于**事后技术敏感性审计**，不能改写冻结主检验。
"""
    (AUDIT / "pdc_tmt_audit.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
