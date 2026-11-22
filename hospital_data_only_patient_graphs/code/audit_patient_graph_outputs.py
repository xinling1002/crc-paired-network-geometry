#!/usr/bin/env python
"""Independent structural and numerical audit of both patient-graph outputs."""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


CODE_DIR = Path(__file__).resolve().parent
STUDY = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

import run_patient_graphs as analysis  # noqa: E402


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def graph_checks(weights: np.ndarray, edge_curvature: np.ndarray) -> dict[str, object]:
    upper = np.transpose(np.nonzero(np.triu(weights > 0, 1)))
    component_count, _ = connected_components(csr_matrix(weights), directed=False)
    degree = np.sum(weights > 0, axis=1)
    checks = {
        "square": weights.ndim == 2 and weights.shape[0] == weights.shape[1],
        "finite_weights": bool(np.isfinite(weights).all()),
        "finite_curvature": bool(np.isfinite(edge_curvature).all()),
        "symmetric": bool(np.allclose(weights, weights.T, atol=1e-13)),
        "zero_diagonal": bool(np.allclose(np.diag(weights), 0.0, atol=1e-13)),
        "positive_edges": bool(np.all(weights[upper[:, 0], upper[:, 1]] > 0)),
        "connected": component_count == 1,
        "curvature_le_one": bool(np.all(edge_curvature <= 1.0 + 1e-10)),
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    return {
        "nodes": int(len(weights)),
        "edges": int(len(upper)),
        "components": int(component_count),
        "degree_min": int(np.min(degree)),
        "degree_max": int(np.max(degree)),
        "weight_min": float(np.min(weights[upper[:, 0], upper[:, 1]])),
        "weight_max": float(np.max(weights)),
        "curvature_min": float(np.min(edge_curvature)),
        "curvature_max": float(np.max(edge_curvature)),
        "max_asymmetry": float(np.max(np.abs(weights - weights.T))),
        "checks": checks,
    }


def model_specification_audit(
    values: np.ndarray, rows: list[dict[str, str]], seed: int
) -> dict[str, object]:
    mmr = np.asarray([row["MMR"] == "dMMR" for row in rows], dtype=float)
    onset = np.asarray([row["onset"] == "EO" for row in rows], dtype=float)
    stages = np.asarray([row["Tstage"] for row in rows])
    levels = sorted(set(stages))
    original_columns = [np.ones(len(rows)), mmr, onset]
    for level in levels[1:]:
        original_columns.append((stages == level).astype(float))
    designs = {
        "frozen_categorical_stage": np.column_stack(original_columns),
        "collapsed_advanced_stage_plus_missing": np.column_stack(
            [
                np.ones(len(rows)),
                mmr,
                onset,
                np.isin(stages, ["T3", "T4"]).astype(float),
                (stages == "NA").astype(float),
            ]
        ),
        "without_stage_adjustment": np.column_stack([np.ones(len(rows)), mmr, onset]),
    }
    permutations = analysis.block_permutations(
        ["EO" if value else "LO" for value in onset], 10_000, seed
    )
    y = np.asarray(values, dtype=float)[:, None]
    output: dict[str, object] = {}
    for name, design in designs.items():
        fit = analysis.fit_model(y, design, 1)
        p, _ = analysis.freedman_lane(y, design, 1, permutations, fit.t_ols)
        output[name] = {
            "columns": int(design.shape[1]),
            "rank": int(np.linalg.matrix_rank(design)),
            "condition_number": float(np.linalg.cond(design)),
            "mmr_beta": float(fit.beta[0]),
            "mmr_ci_low_hc3": float(fit.ci_low[0]),
            "mmr_ci_high_hc3": float(fit.ci_high[0]),
            "mmr_p_freedman_lane": float(p[0]),
        }
    return output


def audit_snf() -> dict[str, object]:
    root = STUDY / "snf_patient_graph" / "results"
    arrays = np.load(root / "graph_arrays.npz")
    weights = arrays["weights"]
    edge_curvature = arrays["edge_curvature"]
    node_curvature = arrays["node_curvature"]
    patient_ids = arrays["patient_ids"].astype(str)
    edges = read_csv(root / "graph_edges.csv")
    nodes = read_csv(root / "patient_nodes.csv")
    features = read_csv(root / "selected_features.csv")
    sensitivity = read_csv(root / "sensitivity.csv")
    structural = graph_checks(weights, edge_curvature)

    assert weights.shape == (62, 62)
    assert len(edges) == structural["edges"] == len(edge_curvature) == 296
    assert len(nodes) == len(node_curvature) == len(patient_ids) == 62
    assert [row["patient_id"] for row in nodes] == patient_ids.tolist()
    assert len(set(patient_ids)) == 62
    assert np.allclose([float(row["node_curvature"]) for row in nodes], node_curvature)
    assert np.allclose([float(row["orc"]) for row in edges], edge_curvature)
    assert len(features) == 4000
    assert {row["modality"] for row in features} == {"RNA", "protein"}
    assert all(
        len({row["feature"] for row in features if row["modality"] == modality}) == 2000
        for modality in ("RNA", "protein")
    )
    assert len(sensitivity) == 11
    assert sensitivity[0]["variant"] == "primary"

    mmr_beta = np.asarray([float(row["mmr_beta"]) for row in sensitivity])
    mmr_p = np.asarray([float(row["mmr_p"]) for row in sensitivity])
    homophily_p = np.asarray([float(row["mmr_homophily_p"]) for row in sensitivity])
    nonprimary_jaccard = np.asarray(
        [float(row["edge_jaccard_vs_primary"]) for row in sensitivity[1:]]
    )
    nonprimary_rho = np.asarray(
        [float(row["node_curvature_spearman_vs_primary"]) for row in sensitivity[1:]]
    )
    model_audit = model_specification_audit(node_curvature, nodes, 20260827 + 1)
    saved_statistics = json.loads((root / "statistics.json").read_text(encoding="utf-8"))
    assert np.isclose(
        model_audit["frozen_categorical_stage"]["mmr_p_freedman_lane"],
        saved_statistics["mmr_p"],
    )
    return {
        "structural": structural,
        "node_curvature_finite": bool(np.isfinite(node_curvature).all()),
        "feature_rows": len(features),
        "sensitivity_variants": len(sensitivity),
        "mmr_beta_positive_variants": int(np.sum(mmr_beta > 0)),
        "mmr_beta_negative_variants": int(np.sum(mmr_beta < 0)),
        "mmr_p_min": float(np.min(mmr_p)),
        "mmr_p_max": float(np.max(mmr_p)),
        "mmr_p_below_0_05": int(np.sum(mmr_p < 0.05)),
        "mmr_homophily_p_below_0_05": int(np.sum(homophily_p < 0.05)),
        "mmr_homophily_exception": [
            {"variant": row["variant"], "p": float(row["mmr_homophily_p"])}
            for row in sensitivity
            if float(row["mmr_homophily_p"]) >= 0.05
        ],
        "nonprimary_edge_jaccard_range": [
            float(np.min(nonprimary_jaccard)),
            float(np.max(nonprimary_jaccard)),
        ],
        "nonprimary_node_curvature_spearman_range": [
            float(np.min(nonprimary_rho)),
            float(np.max(nonprimary_rho)),
        ],
        "model_specification_audit": model_audit,
    }


def audit_multiplex() -> dict[str, object]:
    root = STUDY / "nt_multiplex_graph" / "results"
    arrays = np.load(root / "graph_arrays.npz")
    weights = arrays["weights"]
    edge_curvature = arrays["edge_curvature"]
    node_curvature = arrays["node_curvature"]
    delta = arrays["deltaK"]
    pair_curvature = arrays["pair_edge_curvature"]
    patient_ids = arrays["patient_ids"].astype(str)
    edges = read_csv(root / "graph_edges.csv")
    patients = read_csv(root / "patient_pair_metrics.csv")
    features = read_csv(root / "selected_features.csv")
    sensitivity = read_csv(root / "sensitivity.csv")
    structural = graph_checks(weights, edge_curvature)

    assert weights.shape == (124, 124)
    assert len(edges) == structural["edges"] == len(edge_curvature) == 628
    assert len(node_curvature) == 124
    assert len(patient_ids) == len(patients) == len(delta) == len(pair_curvature) == 62
    assert [row["patient_id"] for row in patients] == patient_ids.tolist()
    assert np.allclose(delta, node_curvature[62:] - node_curvature[:62])
    assert np.allclose([float(row["deltaK_T_minus_N"]) for row in patients], delta)
    assert np.allclose([float(row["pair_edge_curvature"]) for row in patients], pair_curvature)
    edge_types = {kind: sum(row["edge_type"] == kind for row in edges) for kind in ("N_layer", "T_layer", "pair")}
    assert edge_types == {"N_layer": 281, "T_layer": 285, "pair": 62}
    assert len(features) == 4000
    assert len(sensitivity) == 13
    assert sensitivity[0]["variant"] == "primary"

    mmr_beta = np.asarray([float(row["mmr_beta"]) for row in sensitivity])
    mmr_p = np.asarray([float(row["mmr_p"]) for row in sensitivity])
    paired_mean = np.asarray([float(row["paired_mean_deltaK"]) for row in sensitivity])
    paired_p = np.asarray([float(row["paired_p"]) for row in sensitivity])
    pair_mmr_p = np.asarray([float(row["pair_edge_mmr_p"]) for row in sensitivity])
    nonprimary_jaccard = np.asarray(
        [float(row["edge_jaccard_vs_primary"]) for row in sensitivity[1:]]
    )
    nonprimary_rho = np.asarray(
        [float(row["deltaK_spearman_vs_primary"]) for row in sensitivity[1:]]
    )
    model_audit = model_specification_audit(delta, patients, 20260827 + 100 + 32)
    saved_statistics = json.loads((root / "statistics.json").read_text(encoding="utf-8"))
    assert np.isclose(
        model_audit["frozen_categorical_stage"]["mmr_p_freedman_lane"],
        saved_statistics["deltaK_models"]["mmr_p"],
    )
    return {
        "structural": structural,
        "edge_type_counts": edge_types,
        "delta_identity_verified": True,
        "feature_rows": len(features),
        "sensitivity_variants": len(sensitivity),
        "mmr_beta_positive_variants": int(np.sum(mmr_beta > 0)),
        "mmr_beta_negative_variants": int(np.sum(mmr_beta < 0)),
        "mmr_p_min": float(np.min(mmr_p)),
        "mmr_p_max": float(np.max(mmr_p)),
        "mmr_p_below_0_05": int(np.sum(mmr_p < 0.05)),
        "paired_mean_positive_variants": int(np.sum(paired_mean > 0)),
        "paired_mean_negative_variants": int(np.sum(paired_mean < 0)),
        "paired_p_below_0_05": int(np.sum(paired_p < 0.05)),
        "paired_nominal_exceptions": [
            {"variant": row["variant"], "mean": float(row["paired_mean_deltaK"]), "p": float(row["paired_p"])}
            for row in sensitivity
            if float(row["paired_p"]) < 0.05
        ],
        "pair_edge_mmr_p_below_0_05": int(np.sum(pair_mmr_p < 0.05)),
        "nonprimary_edge_jaccard_range": [
            float(np.min(nonprimary_jaccard)),
            float(np.max(nonprimary_jaccard)),
        ],
        "nonprimary_deltaK_spearman_range": [
            float(np.min(nonprimary_rho)),
            float(np.max(nonprimary_rho)),
        ],
        "model_specification_audit": model_audit,
    }


def main() -> None:
    manifest = json.loads((STUDY / "run_manifest.json").read_text(encoding="utf-8"))
    construction_source = "\n".join(
        inspect.getsource(function)
        for function in (
            analysis.prepare_data,
            analysis.select_and_embed,
            analysis.local_affinity,
            analysis.snf,
            analysis.affinity_to_edges,
            analysis.compute_orc,
            analysis.build_snf_patient_graph,
            analysis.build_multiplex_graph,
        )
    ).lower()
    snf_signature = set(inspect.signature(analysis.build_snf_patient_graph).parameters)
    multiplex_signature = set(inspect.signature(analysis.build_multiplex_graph).parameters)
    forbidden_label_names = {"mmr", "onset", "tstage", "label", "group"}
    construction_signatures_label_free = not (
        snf_signature & forbidden_label_names or multiplex_signature & forbidden_label_names
    )
    external_topology_absent = (
        "reactome" not in construction_source and "omnipath" not in construction_source
    )
    input_hash = file_sha256(analysis.XLSX)
    assert input_hash == analysis.EXPECTED_XLSX_HASH == manifest["input_xlsx_sha256"]
    assert manifest["labels_used_in_graph_construction"] is False
    assert construction_signatures_label_free
    assert external_topology_absent

    snf = audit_snf()
    multiplex = audit_multiplex()
    snf_ids = np.load(STUDY / "snf_patient_graph" / "results" / "graph_arrays.npz")["patient_ids"].astype(str)
    multiplex_ids = np.load(STUDY / "nt_multiplex_graph" / "results" / "graph_arrays.npz")["patient_ids"].astype(str)
    assert np.array_equal(snf_ids, multiplex_ids)

    report = {
        "audit_status": "PASS",
        "evidence_level": "experimental / single-centre / data-derived topology",
        "input_xlsx_sha256": input_hash,
        "analysis_script_sha256": file_sha256(Path(analysis.__file__)),
        "labels_used_in_graph_construction": False,
        "construction_function_signatures_label_free": construction_signatures_label_free,
        "external_topology_references_absent_from_analysis_code": external_topology_absent,
        "same_62_patients_in_both_analyses": True,
        "self_tests_and_deterministic_reconstruction": "PASS in run_patient_graphs.py",
        "snf_patient_graph": snf,
        "nt_multiplex_graph": multiplex,
        "limitations_not_testable_from_outputs": [
            "No independent hospital cohort is available.",
            "Unmeasured clinical confounding cannot be excluded.",
            "Preprocessing and topology choices remain modeling assumptions, not biological facts.",
            "Nominal sensitivity p-values are diagnostics and were not treated as confirmatory discoveries.",
        ],
    }
    output = STUDY / "audit_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
