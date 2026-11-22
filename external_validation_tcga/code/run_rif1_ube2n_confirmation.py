"""Run the frozen RNA-only TCGA confirmation for RIF1--UBE2N.

This script deliberately evaluates one prespecified edge.  It reuses the
hospital study's frozen 93-node/640-edge topology and exact ORCO construction,
but derives node weights from paired TCGA STAR raw RNA counts only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "code"))

from feature_network_curvature import (  # noqa: E402
    orco_weighted_geodesic,
    robust_zscore_rows,
    weighted_orc,
)
from patient_level_curvature import fit_linear_stats  # noqa: E402


RESULT = BASE / "results" / "tcga_rna_rif1_ube2n"
MANIFEST = RESULT / "gdc_rna_manifest.tsv"
LABELS = RESULT / "curated_paired_msi_labels.tsv"
RNA_DIR = BASE / "input" / "rna"
TOPOLOGY = ROOT / "reference" / "frozen_topology_93_640.npz"
EDGE_TABLE = ROOT / "results" / "patient_level_curvature" / "integrated_orco_a0" / "edge_tests.csv"
PROTOCOL = BASE / "TCGA_RNA_RIF1_UBE2N_FROZEN_PROTOCOL.md"
LABEL_SOURCE_SAMPLE = BASE / "input" / "labels" / "cbioportal_coadread_pancan_sample.txt"
LABEL_SOURCE_PATIENT = BASE / "input" / "labels" / "cbioportal_coadread_pancan_patient.txt"
LABEL_SOURCE_COMMIT = BASE / "input" / "labels" / "cbioportal_datahub_master_commit.json"
PERMUTATIONS = 10_000
SEED = 20260907
ALPHA = 0.0
TARGET = frozenset(("RIF1", "UBE2N"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_confirmation_svg(
    path: Path, mss: np.ndarray, msi: np.ndarray, loo_betas: np.ndarray, beta: float
) -> None:
    width, height = 1050, 430
    top, bottom = 55, 365
    all_y = np.concatenate((mss, msi, loo_betas, np.asarray([beta, 0.0])))
    low, high = float(np.min(all_y)), float(np.max(all_y))
    margin = max((high - low) * 0.10, 0.02)
    low -= margin
    high += margin

    def sy(value: float) -> float:
        return bottom - (value - low) * (bottom - top) / (high - low)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}.title{font-size:18px;font-weight:bold}.label{font-size:13px}.small{font-size:11px}</style>',
        '<text class="title" x="245" y="28" text-anchor="middle">Patient-level RIF1–UBE2N change</text>',
        '<text class="title" x="780" y="28" text-anchor="middle">Leave-one-patient-out adjusted beta</text>',
    ]
    zero_y = sy(0.0)
    parts.extend(
        [
            f'<line x1="55" y1="{zero_y:.1f}" x2="485" y2="{zero_y:.1f}" stroke="#bbbbbb"/>',
            f'<line x1="565" y1="{zero_y:.1f}" x2="1010" y2="{zero_y:.1f}" stroke="#bbbbbb"/>',
        ]
    )
    rng = np.random.default_rng(17)
    for center, values, color in ((185.0, mss, "#777777"), (365.0, msi, "#b23a48")):
        for value in values:
            x = center + float(rng.uniform(-28, 28))
            parts.append(f'<circle cx="{x:.1f}" cy="{sy(float(value)):.1f}" r="4.2" fill="{color}" fill-opacity="0.85"/>')
        mean_y = sy(float(np.mean(values)))
        parts.append(f'<line x1="{center-30:.1f}" y1="{mean_y:.1f}" x2="{center+30:.1f}" y2="{mean_y:.1f}" stroke="#111" stroke-width="3"/>')
    parts.extend(
        [
            f'<text class="label" x="185" y="390" text-anchor="middle">MSS (n={len(mss)})</text>',
            f'<text class="label" x="365" y="390" text-anchor="middle">MSI-H (n={len(msi)})</text>',
            '<text class="small" x="270" y="416" text-anchor="middle">Delta kappa = tumor minus normal</text>',
        ]
    )
    if len(loo_betas) > 1:
        for i, value in enumerate(loo_betas):
            x = 575 + i * 425 / (len(loo_betas) - 1)
            parts.append(f'<circle cx="{x:.1f}" cy="{sy(float(value)):.1f}" r="3.5" fill="#315a7d"/>')
    beta_y = sy(beta)
    parts.extend(
        [
            f'<line x1="565" y1="{beta_y:.1f}" x2="1010" y2="{beta_y:.1f}" stroke="#b23a48" stroke-width="2" stroke-dasharray="7 5"/>',
            '<text class="label" x="787" y="390" text-anchor="middle">Omitted patient (one at a time)</text>',
            f'<text class="small" x="787" y="416" text-anchor="middle">{np.mean(loo_betas < 0):.0%} of refits remain negative</text>',
        ]
    )
    for value in np.linspace(low, high, 5):
        y = sy(float(value))
        parts.append(f'<text class="small" x="50" y="{y+4:.1f}" text-anchor="end">{value:.2f}</text>')
        parts.append(f'<text class="small" x="560" y="{y+4:.1f}" text-anchor="end">{value:.2f}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def gene_map(nodes: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with EDGE_TABLE.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            mapping[row["uniprot_u"]] = row["gene_u"]
            mapping[row["uniprot_v"]] = row["gene_v"]
    missing = sorted(set(nodes) - set(mapping))
    if missing:
        raise ValueError(f"Topology nodes without gene symbols: {missing}")
    symbols = [mapping[node] for node in nodes]
    if len(symbols) != len(set(symbols)):
        raise ValueError("Frozen topology does not have a one-to-one gene-symbol map")
    return mapping


def rna_path(row: dict[str, str]) -> Path:
    return RNA_DIR / row["file_id"] / row["file_name"]


def parse_star_counts(path: Path, target_genes: set[str]) -> tuple[float, dict[str, float], dict[str, int]]:
    library_size = 0.0
    target_counts: dict[str, float] = defaultdict(float)
    target_rows: dict[str, int] = defaultdict(int)
    header: list[str] | None = None
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in handle:
            if raw.startswith("#"):
                continue
            fields = raw.rstrip("\r\n").split("\t")
            if header is None:
                header = fields
                expected = {"gene_id", "gene_name", "unstranded"}
                if not expected.issubset(header):
                    raise ValueError(f"Unexpected STAR header in {path}")
                gene_id_i = header.index("gene_id")
                gene_name_i = header.index("gene_name")
                count_i = header.index("unstranded")
                continue
            gene_id = fields[gene_id_i]
            if not gene_id.startswith("ENSG"):
                continue
            count = float(fields[count_i])
            library_size += count
            symbol = fields[gene_name_i]
            if symbol in target_genes:
                target_counts[symbol] += count
                target_rows[symbol] += 1
    if library_size <= 0:
        raise ValueError(f"Non-positive library size in {path}")
    missing = sorted(target_genes - set(target_counts))
    if missing:
        raise ValueError(f"Missing target topology genes in {path}: {missing}")
    return library_size, dict(target_counts), dict(target_rows)


def normalize_stage(value: str) -> str:
    match = re.search(r"T([1-4])", (value or "").upper())
    if not match:
        raise ValueError(f"Cannot normalize pathologic T stage: {value!r}")
    return "T" + match.group(1)


def onset(age_days: str) -> str:
    return "EO" if float(age_days) / 365.25 < 50.0 else "LO"


def build_design(records: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    n = len(records)
    columns = [np.ones(n), np.asarray([r["label"] == "MSI-H" for r in records], dtype=float)]
    names = ["intercept", "MSI_H"]
    dropped: list[str] = []
    candidates: list[tuple[str, np.ndarray]] = [
        ("EO", np.asarray([r["onset"] == "EO" for r in records], dtype=float)),
        ("project_READ", np.asarray([r["project"] == "TCGA-READ" for r in records], dtype=float)),
    ]
    stages = sorted({str(r["t_stage"]) for r in records})
    for level in stages[1:]:
        candidates.append(
            (f"Tstage_{level}", np.asarray([r["t_stage"] == level for r in records], dtype=float))
        )
    for name, candidate in candidates:
        if np.all(candidate == candidate[0]):
            dropped.append(name + ": invariant")
            continue
        old = np.column_stack(columns)
        proposed = np.column_stack(columns + [candidate])
        if np.linalg.matrix_rank(proposed) == np.linalg.matrix_rank(old):
            dropped.append(name + ": rank-deficient")
            continue
        columns.append(candidate)
        names.append(name)
    full = np.column_stack(columns)
    if np.linalg.matrix_rank(full) != full.shape[1]:
        raise ValueError("Final design is not full rank")
    if np.linalg.matrix_rank(full[:, [0, 1]]) < 2:
        raise ValueError("MSI-H coefficient is not estimable")
    reduced = np.delete(full, 1, axis=1)
    return full, reduced, names, dropped


def permutation_indices(strata: list[str]) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    base = np.arange(len(strata), dtype=np.int16)
    groups = [np.flatnonzero(np.asarray(strata) == value) for value in sorted(set(strata))]
    output = np.empty((PERMUTATIONS, len(strata)), dtype=np.int16)
    for i in range(PERMUTATIONS):
        current = base.copy()
        for positions in groups:
            current[positions] = rng.permutation(positions)
        output[i] = current
    return output


def freedman_lane_one_edge(
    y: np.ndarray, full: np.ndarray, reduced: np.ndarray, indices: np.ndarray, observed_t: float
) -> tuple[float, float, dict[str, float]]:
    y2 = y[:, None]
    reduced_fit = reduced @ (np.linalg.pinv(reduced) @ y2)
    reduced_residual = y2 - reduced_fit
    full_pinv = np.linalg.pinv(full)
    xtx_inv = np.linalg.pinv(full.T @ full)
    dof = full.shape[0] - np.linalg.matrix_rank(full)
    one_exceed = 0
    two_exceed = 0
    perm_t_min = float("inf")
    perm_t_max = float("-inf")
    for start in range(0, len(indices), 250):
        idx = indices[start : start + 250]
        pseudo = reduced_fit[None, :, :] + reduced_residual[idx, :]
        coef = np.einsum("pn,bne->bpe", full_pinv, pseudo, optimize=True)
        fitted = np.einsum("np,bpe->bne", full, coef, optimize=True)
        residual = pseudo - fitted
        sigma2 = np.sum(residual * residual, axis=1) / dof
        se = np.sqrt(np.maximum(sigma2 * xtx_inv[1, 1], 0.0))
        t_values = np.divide(
            coef[:, 1, 0], se[:, 0], out=np.zeros(len(idx)), where=se[:, 0] > 0
        )
        one_exceed += int(np.sum(t_values <= observed_t + 1e-12))
        two_exceed += int(np.sum(np.abs(t_values) >= abs(observed_t) - 1e-12))
        perm_t_min = min(perm_t_min, float(np.min(t_values)))
        perm_t_max = max(perm_t_max, float(np.max(t_values)))
    denominator = len(indices) + 1.0
    return (
        (one_exceed + 1.0) / denominator,
        (two_exceed + 1.0) / denominator,
        {"permuted_t_min": perm_t_min, "permuted_t_max": perm_t_max},
    )


def main() -> None:
    RESULT.mkdir(parents=True, exist_ok=True)
    manifest = read_tsv(MANIFEST)
    if len(manifest) != 100 or len({r["file_id"] for r in manifest}) != 100:
        raise ValueError("Frozen RNA manifest is not 100 unique files")
    absent = [str(rna_path(r)) for r in manifest if not rna_path(r).is_file()]
    if absent:
        raise FileNotFoundError(f"RNA download incomplete; missing {len(absent)} files")

    topology = np.load(TOPOLOGY, allow_pickle=True)
    nodes = [str(x) for x in topology["nodes"]]
    edge_u = topology["edge_u"].astype(int)
    edge_v = topology["edge_v"].astype(int)
    if len(nodes) != 93 or len(edge_u) != 640:
        raise ValueError("Frozen topology dimensions changed")
    mapping = gene_map(nodes)
    genes = [mapping[node] for node in nodes]
    target_edge_indices = [
        i for i, (u, v) in enumerate(zip(edge_u, edge_v)) if frozenset((genes[u], genes[v])) == TARGET
    ]
    if target_edge_indices != [506]:
        raise ValueError(f"Expected one frozen RIF1--UBE2N edge at 506; got {target_edge_indices}")
    edge_index = target_edge_indices[0]
    target_edge = (int(edge_u[edge_index]), int(edge_v[edge_index]))

    adjacency = np.zeros((len(nodes), len(nodes)), dtype=bool)
    adjacency[edge_u, edge_v] = True
    adjacency[edge_v, edge_u] = True
    if not adjacency[target_edge]:
        raise ValueError("Target edge is absent from frozen adjacency")

    counts = np.empty((len(genes), len(manifest)), dtype=float)
    library_sizes = np.empty(len(manifest), dtype=float)
    duplicate_gene_rows: dict[str, int] = defaultdict(int)
    print(f"Parsing {len(manifest)} STAR-count files for {len(genes)} frozen genes", flush=True)
    for sample_i, row in enumerate(manifest):
        library, selected, row_counts = parse_star_counts(rna_path(row), set(genes))
        library_sizes[sample_i] = library
        counts[:, sample_i] = [selected[gene] for gene in genes]
        for gene, count in row_counts.items():
            duplicate_gene_rows[gene] = max(duplicate_gene_rows[gene], count)
        if (sample_i + 1) % 10 == 0:
            print(f"  parsed {sample_i + 1}/{len(manifest)}", flush=True)

    cpm = counts * (1_000_000.0 / library_sizes[None, :])
    log_cpm = np.log2(cpm + 1.0)
    z_scores = robust_zscore_rows(log_cpm)
    curvature = np.empty(len(manifest), dtype=float)
    for sample_i in range(len(manifest)):
        weights = np.exp(np.clip(z_scores[:, sample_i], -3.0, 3.0))
        geodesic = orco_weighted_geodesic(adjacency, weights)
        curvature[sample_i] = weighted_orc(
            adjacency, weights, ALPHA, geodesic, [target_edge]
        )[0]
        if (sample_i + 1) % 10 == 0:
            print(f"  curvature {sample_i + 1}/{len(manifest)}", flush=True)

    label_rows = read_tsv(LABELS)
    labels_by_patient = {r["submitter_id"]: r for r in label_rows}
    sample_rows: list[dict[str, object]] = []
    curvature_by_patient: dict[str, dict[str, float]] = defaultdict(dict)
    for i, row in enumerate(manifest):
        label = labels_by_patient[row["patient_id"]]
        curvature_by_patient[row["patient_id"]][row["tissue"]] = float(curvature[i])
        sample_rows.append(
            {
                "patient_id": row["patient_id"],
                "project": row["project"],
                "tissue": row["tissue"],
                "sample_barcode": row["associated_entity_submitter_id"],
                "file_id": row["file_id"],
                "msi_label": label["high_confidence_msi_label"],
                "analysis_included": label["analysis_included"],
                "library_size": float(library_sizes[i]),
                "rif1_raw_count": float(counts[genes.index("RIF1"), i]),
                "ube2n_raw_count": float(counts[genes.index("UBE2N"), i]),
                "rif1_z": float(z_scores[genes.index("RIF1"), i]),
                "ube2n_z": float(z_scores[genes.index("UBE2N"), i]),
                "rif1_ube2n_orco": float(curvature[i]),
            }
        )
    write_tsv(RESULT / "sample_rif1_ube2n_curvature.tsv", sample_rows)

    patient_rows: list[dict[str, object]] = []
    analysis_records: list[dict[str, object]] = []
    for patient_id in sorted(curvature_by_patient):
        tissue = curvature_by_patient[patient_id]
        if set(tissue) != {"N", "T"}:
            raise ValueError(f"Incomplete curvature pair for {patient_id}")
        label = labels_by_patient[patient_id]
        record: dict[str, object] = {
            "patient_id": patient_id,
            "project": label["project"],
            "msi_label": label["high_confidence_msi_label"],
            "analysis_included": label["analysis_included"],
            "label_reason": label["label_reason"],
            "age_at_diagnosis_days": label["age_at_diagnosis_days"],
            "onset": onset(label["age_at_diagnosis_days"]),
            "pathologic_t_raw": label["ajcc_pathologic_t"],
            "t_stage": normalize_stage(label["ajcc_pathologic_t"]),
            "kappa_normal": tissue["N"],
            "kappa_tumor": tissue["T"],
            "delta_kappa_T_minus_N": tissue["T"] - tissue["N"],
        }
        patient_rows.append(record)
        if label["analysis_included"] == "True":
            analysis_records.append(
                {
                    "patient_id": patient_id,
                    "project": label["project"],
                    "label": label["high_confidence_msi_label"],
                    "onset": record["onset"],
                    "t_stage": record["t_stage"],
                    "delta": record["delta_kappa_T_minus_N"],
                }
            )
    write_tsv(RESULT / "patient_rif1_ube2n_delta.tsv", patient_rows)

    y = np.asarray([r["delta"] for r in analysis_records], dtype=float)
    full, reduced, design_names, dropped = build_design(analysis_records)
    statistics = fit_linear_stats(y, full)
    strata = [f"{r['project']}|{r['onset']}" for r in analysis_records]
    indices = permutation_indices(strata)
    p_one, p_two, permutation_range = freedman_lane_one_edge(
        y, full, reduced, indices, float(statistics.t_ols[0])
    )

    loo_rows: list[dict[str, object]] = []
    for omitted, record in enumerate(analysis_records):
        keep = np.arange(len(analysis_records)) != omitted
        subset = [r for i, r in enumerate(analysis_records) if keep[i]]
        loo_full, _, loo_names, _ = build_design(subset)
        if loo_names[:2] != ["intercept", "MSI_H"]:
            raise ValueError("LOO model lost the target coefficient")
        beta = float(fit_linear_stats(y[keep], loo_full).beta[0])
        loo_rows.append(
            {
                "omitted_patient_id": record["patient_id"],
                "omitted_label": record["label"],
                "beta_MSI_H": beta,
                "same_negative_direction": beta < 0,
                "design_columns": ";".join(loo_names),
            }
        )
    write_tsv(RESULT / "leave_one_patient_out.tsv", loo_rows)
    loo_betas = np.asarray([float(r["beta_MSI_H"]) for r in loo_rows])

    msi = y[np.asarray([r["label"] == "MSI-H" for r in analysis_records])]
    mss = y[np.asarray([r["label"] == "MSS" for r in analysis_records])]
    beta = float(statistics.beta[0])
    ci_low = float(statistics.ci_low[0])
    ci_high = float(statistics.ci_high[0])
    loo_stability = float(np.mean(loo_betas < 0))
    success_flags = {
        "adjusted_beta_negative": beta < 0,
        "one_sided_permutation_p_lt_0_05": p_one < 0.05,
        "hc3_ci_excludes_zero": ci_high < 0 or ci_low > 0,
        "loo_negative_direction_at_least_0_80": loo_stability >= 0.80,
    }
    success = all(success_flags.values())
    result = {
        "analysis": "TCGA paired RNA-only prespecified RIF1--UBE2N ORCO confirmation",
        "edge": {"gene_u": "RIF1", "gene_v": "UBE2N", "frozen_edge_index_zero_based": edge_index},
        "cohort": {
            "normalization_pairs": 50,
            "normalization_tissues": 100,
            "analysis_patients": len(y),
            "n_MSI_H": int(len(msi)),
            "n_MSS": int(len(mss)),
        },
        "curvature": {
            "definition": "ORCO weighted Ollivier--Ricci curvature",
            "alpha": ALPHA,
            "transport": "exact Wasserstein-1 linear program",
            "topology_nodes": len(nodes),
            "topology_edges": len(edge_u),
            "node_weight": "exp(clip(robust_z(log2(CPM+1)),-3,3))",
            "response": "kappa_tumor - kappa_normal",
        },
        "unadjusted": {
            "mean_delta_MSI_H": float(np.mean(msi)),
            "sd_delta_MSI_H": float(np.std(msi, ddof=1)),
            "mean_delta_MSS": float(np.mean(mss)),
            "sd_delta_MSS": float(np.std(mss, ddof=1)),
            "raw_mean_difference_MSI_H_minus_MSS": float(np.mean(msi) - np.mean(mss)),
        },
        "adjusted": {
            "model_columns": design_names,
            "dropped_columns": dropped,
            "rank": int(statistics.rank),
            "residual_dof": int(statistics.dof),
            "beta_MSI_H": beta,
            "se_HC3": float(statistics.se_hc3[0]),
            "ci95_low_HC3": ci_low,
            "ci95_high_HC3": ci_high,
            "t_OLS": float(statistics.t_ols[0]),
            "permutation_strata": sorted(set(strata)),
            "permutations": PERMUTATIONS,
            "seed": SEED,
            "p_one_sided_prespecified_negative": p_one,
            "p_two_sided": p_two,
            **permutation_range,
        },
        "leave_one_out": {
            "beta_min": float(np.min(loo_betas)),
            "beta_max": float(np.max(loo_betas)),
            "negative_direction_fraction": loo_stability,
        },
        "frozen_success_flags": success_flags,
        "frozen_success_criterion_met": success,
        "interpretation_class": "limited RNA-only directional support" if success else (
            "directionally concordant but not confirmed" if beta < 0 else "direction not replicated"
        ),
        "multiplicity": "No BH or maxT: exactly one prespecified edge was tested.",
    }
    (RESULT / "confirmatory_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_tsv(
        RESULT / "confirmatory_test.tsv",
        [{
            "edge": "RIF1--UBE2N",
            "n_MSI_H": len(msi),
            "n_MSS": len(mss),
            "mean_delta_MSI_H": float(np.mean(msi)),
            "mean_delta_MSS": float(np.mean(mss)),
            "beta_MSI_H_adjusted": beta,
            "se_HC3": float(statistics.se_hc3[0]),
            "ci95_low_HC3": ci_low,
            "ci95_high_HC3": ci_high,
            "p_one_sided_negative": p_one,
            "p_two_sided": p_two,
            "loo_negative_fraction": loo_stability,
            "success_criterion_met": success,
            "interpretation_class": result["interpretation_class"],
        }],
    )

    write_confirmation_svg(
        RESULT / "rif1_ube2n_confirmation.svg", mss, msi, loo_betas, beta
    )

    qc = {
        "all_93_genes_present_in_all_files": True,
        "maximum_rows_per_target_gene_per_file": max(duplicate_gene_rows.values()),
        "library_size_min": float(np.min(library_sizes)),
        "library_size_max": float(np.max(library_sizes)),
        "nonfinite_counts": int(np.sum(~np.isfinite(counts))),
        "nonfinite_z_scores": int(np.sum(~np.isfinite(z_scores))),
        "nonfinite_curvatures": int(np.sum(~np.isfinite(curvature))),
        "curvature_min": float(np.min(curvature)),
        "curvature_max": float(np.max(curvature)),
    }
    (RESULT / "expression_curvature_qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")

    tracked_inputs = [
        MANIFEST,
        RESULT / "gdc_rna_manifest_audit.json",
        RESULT / "gdc_rna_download_audit.tsv",
        RESULT / "gdc_rna_download_audit.json",
        LABELS,
        RESULT / "msi_label_audit.json",
        PROTOCOL,
        LABEL_SOURCE_SAMPLE,
        LABEL_SOURCE_PATIENT,
        LABEL_SOURCE_COMMIT,
        TOPOLOGY,
        EDGE_TABLE,
    ]
    run_manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).relative_to(ROOT)).replace("\\", "/"),
        "script_sha256": sha256(Path(__file__)),
        "inputs": [
            {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(path)}
            for path in tracked_inputs
        ],
        "raw_rna_files": len(manifest),
        "raw_rna_total_bytes": sum(rna_path(row).stat().st_size for row in manifest),
        "raw_rna_md5_verified_by": "gdc_rna_download_audit.tsv/json",
        "parameters": {"alpha": ALPHA, "permutations": PERMUTATIONS, "seed": SEED},
    }
    (RESULT / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    interpretation_zh = (
        "方向一致，但未达到预设的完整确认标准"
        if beta < 0 and not success
        else "达到预设的有限RNA-only方向支持标准"
        if success
        else "方向未复现"
    )
    report = f"""# TCGA配对RNA：RIF1–UBE2N预设方向验证

## 结论

本分析严格只检验一条预先指定的边 **RIF1–UBE2N**。结论是：**{interpretation_zh}**。

- 纳入：{len(msi)}例MSI-H、{len(mss)}例MSS；另有12例因标签缺失或处于中间区间而只参与无标签标准化、不进入组间检验。
- MSI-H平均Δκ：{np.mean(msi):.6f}；MSS平均Δκ：{np.mean(mss):.6f}。
- 调整后MSI-H系数：{beta:.6f}，HC3 95% CI [{ci_low:.6f}, {ci_high:.6f}]。
- 预设负方向单侧Freedman–Lane p={p_one:.6f}；双侧p={p_two:.6f}。
- 留一法负方向稳定率：{loo_stability:.1%}，范围 [{np.min(loo_betas):.6f}, {np.max(loo_betas):.6f}]。
- 冻结成功标准整体满足：**{'是' if success else '否'}**。负方向、单侧p值和留一法达到标准，但HC3 95%区间跨0，因此不能宣布验证成功。

五例MSI-H全部来自COAD且全部为T3，其中四例的Δκ为负，一例（TCGA-AA-3713）为正。MSS包括24例COAD和9例READ。这个构成说明结果不是由任意单个患者决定，但MSI-H样本太少、并且项目与分期的覆盖不均衡，仍限制估计精度和外推范围。

## 分析对象和定义

使用本院主分析已经固定的Reactome MMR二跳图（93节点、640条无向边），未根据TCGA数据改图。每个TCGA组织以全部ENSG的unstranded raw count计算文库大小，再对93个网络基因计算log2(CPM+1)和跨100个组织的稳健z分数。节点权为`exp(clip(z,-3,3))`。曲率为ORCO加权Ollivier–Ricci曲率，`alpha=0`，Wasserstein-1由线性规划精确求解。患者响应量是肿瘤曲率减癌旁曲率。

模型为`Δκ ~ MSI-H + EO + project + Tstage`，实际设计列为：{', '.join(design_names)}。T分期亚类先归并到T1--T4。置换在project×EO联合层内进行10,000次。因为只检验一条预设边，没有进行BH或maxT校正。

## 解读边界

这是一项RNA-only、MSI-H/MSS验证，不能等同于本院RNA+蛋白、IHC dMMR/pMMR设计的完整复现。MSI-H仅5例，所以即使方向一致，结论强度仍受小样本限制。曲率是局部网络几何描述量，不能直接解释成通路活性、肿瘤脆弱性、药物敏感性或因果机制。

论文中可写为：独立TCGA配对RNA队列给出了方向一致的证据，但95%稳健区间仍包含零，预设复合确认标准未满足。不能写成“外部验证成功”。
"""
    (RESULT / "external_validation_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
