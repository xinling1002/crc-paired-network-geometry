"""Strict consistency audit for the CPTAC PDC000116 validation package."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "external_validation_cptac_pdc000116"
AUDIT = BASE / "results" / "audit"
RESULT = BASE / "results" / "rif1_ube2n"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main() -> None:
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool, evidence: object) -> None:
        checks.append({"check": name, "passed": bool(passed), "evidence": evidence})

    public_manifest = load_json(AUDIT / "public_input_manifest.json")
    for entry in public_manifest["sources"]:
        path = BASE / entry["relative_path"]
        actual = sha256(path) if path.exists() else None
        check(
            f"public input hash: {entry['filename']}",
            actual == entry["sha256"],
            {"expected": entry["sha256"], "actual": actual},
        )

    run_manifest = load_json(RESULT / "run_manifest.json")
    for entry in run_manifest["files"]:
        path = ROOT / entry["path"]
        actual = sha256(path) if path.exists() else None
        check(
            f"frozen run dependency hash: {entry['path']}",
            actual == entry["sha256"],
            {"expected": entry["sha256"], "actual": actual},
        )
    check("frozen alpha is 0", run_manifest["parameters"]["alpha"] == 0.0, run_manifest["parameters"])
    check(
        "frozen permutation count and seed",
        run_manifest["parameters"]["permutations"] == 10_000
        and run_manifest["parameters"]["seed"] == 20_260_911,
        run_manifest["parameters"],
    )

    result = load_json(RESULT / "confirmatory_result.json")
    primary = result["primary_result"]
    check(
        "fixed topology and target index",
        result["curvature"]["topology_nodes"] == 93
        and result["curvature"]["topology_edges"] == 640
        and result["curvature"]["target_edge_index_zero_based"] == 506,
        result["curvature"],
    )
    edge_path = ROOT / "results" / "patient_level_curvature" / "integrated_orco_a0" / "edge_tests.csv"
    with edge_path.open("r", encoding="utf-8-sig", newline="") as handle:
        edge_rows = list(csv.DictReader(handle))
    target_row = next(row for row in edge_rows if int(row["edge_index"]) == 506)
    target_pair = {target_row["gene_u"], target_row["gene_v"]}
    check("edge index 506 is RIF1--UBE2N", target_pair == {"RIF1", "UBE2N"}, target_row)
    check(
        "primary sample counts",
        primary["n"] == 92 and primary["n_MSI_H"] == 19 and primary["n_MSS"] == 73,
        {key: primary[key] for key in ("n", "n_MSI_H", "n_MSS")},
    )
    check("primary coefficient is negative", primary["beta_MSI_H"] < 0, primary["beta_MSI_H"])
    check("primary HC3 interval excludes zero", primary["ci95_high_HC3"] < 0, [primary["ci95_low_HC3"], primary["ci95_high_HC3"]])
    check("primary one-sided permutation p < 0.05", primary["p_one_sided_prespecified_negative"] < 0.05, primary["p_one_sided_prespecified_negative"])
    check("primary leave-one-patient-out stability >= 0.80", primary["loo_negative_fraction"] >= 0.80, primary["loo_negative_fraction"])
    check(
        "all frozen success flags are true",
        result["frozen_success_criterion_met"] is True
        and all(result["frozen_success_flags"].values()),
        result["frozen_success_flags"],
    )

    secondary = result["secondary_and_sensitivity_results"]
    neutral = next(row for row in secondary if row["endpoint"] == "RIF1--UBE2N curvature; neutral_z_0")
    radius = next(row for row in secondary if row["endpoint"] == "MMR seed radius-one mean over 17 edges; floor_z_minus_3")
    rif1 = next(row for row in secondary if row["endpoint"] == "RIF1 endpoint log2 protein abundance")
    ube2n = next(row for row in secondary if row["endpoint"] == "UBE2N endpoint log2 protein abundance")
    check("neutral-missing sensitivity retains negative supported direction", neutral["beta_MSI_H"] < 0 and neutral["ci95_high_HC3"] < 0, neutral)
    check("17-edge MMR seed summary is not significant", radius["ci95_low_HC3"] < 0 < radius["ci95_high_HC3"] and radius["p_two_sided"] >= 0.05, radius)
    check("RIF1 abundance baseline is not significant", rif1["p_two_sided"] >= 0.05 and rif1["ci95_low_HC3"] < 0 < rif1["ci95_high_HC3"], rif1)
    check("UBE2N abundance baseline is significant and negative", ube2n["beta_MSI_H"] < 0 and ube2n["ci95_high_HC3"] < 0 and ube2n["p_two_sided"] < 0.05, ube2n)

    pdc = load_json(AUDIT / "pdc_probe_summary.json")
    check(
        "official PDC API metadata queries returned without GraphQL errors",
        all(pdc[key] is None for key in ("study_errors", "clinical_errors", "biospecimen_errors", "experimental_design_errors")),
        pdc,
    )
    tmt = load_json(AUDIT / "pdc_tmt_audit.json")
    check(
        "all 92 primary pairs map to TMT design",
        tmt["primary_model_pairs_mapped"] == 92,
        tmt,
    )
    check(
        "TMT pairing audit records cross-plex structure",
        tmt["primary_same_plex_pairs"] == 7 and tmt["primary_different_plex_pairs"] == 85,
        {"same": tmt["primary_same_plex_pairs"], "different": tmt["primary_different_plex_pairs"]},
    )

    posthoc = load_json(RESULT / "posthoc_sensitivity_summary.json")
    check(
        "conditioning on both endpoint abundance deltas retains negative coefficient",
        posthoc["both_endpoint_adjusted_beta"] < 0 and posthoc["both_endpoint_adjusted_ci95"][1] < 0,
        posthoc,
    )
    check(
        "leave-one-plex-out retains negative direction",
        posthoc["leave_one_plex_out_negative_fraction"] == 1.0
        and posthoc["leave_one_plex_out_beta_range"][1] < 0,
        posthoc,
    )
    plex_models = load_tsv(RESULT / "posthoc_endpoint_and_plex_models.tsv")
    outcome_plex = next(
        row for row in plex_models
        if row["variant"] == "floor_z_minus_3"
        and row["model"] == "plus_tumor_and_normal_plex_fixed_effects"
    )
    max_leverage = float(outcome_plex["maximum_leverage"])
    check(
        "outcome-level two-way plex fixed-effect inference flagged as unreliable",
        max_leverage >= 0.999,
        {"maximum_leverage": max_leverage, "reason": "at least one observation is perfectly leveraged"},
    )

    node_plex = load_json(RESULT / "node_level_plex_correction_summary.json")
    check(
        "node-level plex correction retains negative supported direction",
        node_plex["primary_beta_MSI_H"] < 0
        and node_plex["primary_ci95_HC3"][1] < 0
        and node_plex["primary_p_one_sided_negative"] < 0.05
        and node_plex["primary_loo_negative_fraction"] >= 0.80,
        node_plex,
    )

    determinism = load_json(AUDIT / "determinism_check.json")
    actual_result_hash = sha256(RESULT / "confirmatory_result.json")
    check(
        "frozen result deterministic rerun",
        determinism["identical"] is True
        and determinism["sha256_before"] == determinism["sha256_after"] == actual_result_hash,
        {**determinism, "current_sha256": actual_result_hash},
    )

    failed = [row for row in checks if not row["passed"]]
    audit_summary = {
        "audit_status": "PASS" if not failed else "FAIL",
        "check_count": len(checks),
        "passed_count": len(checks) - len(failed),
        "failed_count": len(failed),
        "failed_checks": [row["check"] for row in failed],
        "interpretive_warnings": [
            "This is protein-only directional support, not a full RNA-plus-protein replication.",
            "Eleven of 93 fixed-graph proteins are entirely unmeasured; missing-node rules are therefore material.",
            "UBE2N endpoint abundance is itself MSI-associated, although endpoint-conditioned curvature remains negative.",
            "The 17-edge MMR seed summary is null; evidence is localized to the prespecified named edge, not a global MMR-core shift.",
            "Outcome-level two-way plex fixed-effect inference is not relied upon because leverage reaches one; node-level correction and leave-one-plex-out are the usable technical stress tests.",
        ],
        "checks": checks,
    }
    (AUDIT / "strict_audit.json").write_text(
        json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_lines = [
        "# CPTAC外部方向检验严格审计",
        "",
        f"**状态：{audit_summary['audit_status']}（{audit_summary['passed_count']}/{audit_summary['check_count']}项通过）。**",
        "",
        "## 不能省略的解释限制",
        "",
    ]
    report_lines.extend(f"- {item}" for item in audit_summary["interpretive_warnings"])
    report_lines.extend(["", "## 逐项检查", ""])
    report_lines.extend(
        f"- {'PASS' if row['passed'] else 'FAIL'} — {row['check']}" for row in checks
    )
    (AUDIT / "strict_audit.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps({key: audit_summary[key] for key in ("audit_status", "check_count", "passed_count", "failed_count", "failed_checks")}, ensure_ascii=False, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
