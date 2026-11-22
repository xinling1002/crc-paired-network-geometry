#!/usr/bin/env python
"""Post hoc benchmark against conventional paired multi-omics summaries.

The benchmark plan is frozen in notes/conventional_multiomics_benchmark_protocol_20261024.md.
It reuses the discovery cohort and graph, but all comparator analyses were
specified after the primary ORCO candidate was already known.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.stats import hypergeom

from patient_level_curvature import (
    benjamini_hochberg,
    file_sha256,
    fit_linear_stats,
    freedman_lane,
    make_design,
    make_stratified_permutations,
    prepare_data,
    sample_is_usable,
    write_csv,
)


ROOT = Path(__file__).resolve().parents[1]
PRIMARY_SEED = 20260820 + sum("integrated_orco_a0".encode("utf-8"))


def get_gmt(path: Path, gene_to_index: dict[str, int]) -> list[dict[str, object]]:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if names != ["ReactomePathways.gmt"]:
            raise ValueError(f"Unexpected Reactome gene-set archive contents: {names}")
        source = archive.read(names[0]).decode("utf-8")
    retained: list[dict[str, object]] = []
    for line in source.splitlines():
        fields = line.split("\t")
        if len(fields) < 3:
            continue
        name, identifier = fields[:2]
        genes = sorted(set(fields[2:]))
        indices = sorted({gene_to_index[gene] for gene in genes if gene in gene_to_index})
        if 5 <= len(indices) <= 80 and len(gene_to_index) - len(indices) >= 5:
            retained.append({
                "pathway_name": name,
                "reactome_id": identifier,
                "n_genes_full_gmt": len(genes),
                "n_genes_in_93_node_universe": len(indices),
                "indices": indices,
                "overlap_genes": "|".join(sorted(gene_to_index, key=gene_to_index.get)[i] for i in indices),
            })
    if not retained:
        raise ValueError("No Reactome pathways overlap the measured universe sufficiently")
    return retained


def table_from_matrix(
    y: np.ndarray,
    pairs,
    names: list[dict[str, object]],
    permutations: np.ndarray,
) -> list[dict[str, object]]:
    if y.ndim != 2 or y.shape != (len(pairs), len(names)):
        raise ValueError(f"Response/feature mismatch: y={y.shape}, names={len(names)}")
    full, reduced, _, _ = make_design(pairs)
    stats = fit_linear_stats(y, full)
    p, pmax = freedman_lane(y, full, reduced, permutations, stats.t_ols)
    q = benjamini_hochberg(p)
    dmask = np.asarray([pair.mmr == "dMMR" for pair in pairs])
    output = []
    for j, feature in enumerate(names):
        output.append({
            **feature,
            "mean_delta_dMMR": float(y[dmask, j].mean()),
            "mean_delta_pMMR": float(y[~dmask, j].mean()),
            "beta_dMMR_adjusted": float(stats.beta[j]),
            "se_HC3": float(stats.se_hc3[j]),
            "ci95_low_HC3": float(stats.ci_low[j]),
            "ci95_high_HC3": float(stats.ci_high[j]),
            "t_OLS": float(stats.t_ols[j]),
            "p_Freedman_Lane": float(p[j]),
            "q_BH": float(q[j]),
            "p_maxT_FWER": float(pmax[j]),
        })
    output.sort(key=lambda row: (float(row["p_Freedman_Lane"]), str(row)))
    for rank, row in enumerate(output, start=1):
        row["rank_nominal_p"] = rank
    return output


def correlation_stats(
    residualized_delta: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    label_matrix: np.ndarray,
    batch_size: int = 250,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return d/p correlations and empirical p/maxT for all graph edges."""
    x = residualized_delta
    n, m = x.shape
    if label_matrix.shape[1] != n:
        raise ValueError("Permutation label shape mismatch")
    labels0 = label_matrix[0].astype(bool)
    n_d = int(labels0.sum())
    n_p = n - n_d
    if (n_d, n_p) != (13, 49):
        raise ValueError(f"Unexpected group counts: {(n_d, n_p)}")
    product = x[:, edge_u] * x[:, edge_v]
    total_sum = x.sum(axis=0)
    total_sq = (x * x).sum(axis=0)
    total_product = product.sum(axis=0)

    def difference(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        labels = mask.astype(float)
        d_sum = labels @ x
        d_sq = labels @ (x * x)
        d_product = labels @ product
        p_sum = total_sum[None, :] - d_sum
        p_sq = total_sq[None, :] - d_sq
        p_product = total_product[None, :] - d_product
        d_cov = d_product - d_sum[:, edge_u] * d_sum[:, edge_v] / n_d
        p_cov = p_product - p_sum[:, edge_u] * p_sum[:, edge_v] / n_p
        d_var = np.maximum(d_sq - d_sum * d_sum / n_d, 0.0)
        p_var = np.maximum(p_sq - p_sum * p_sum / n_p, 0.0)
        d_den = np.sqrt(d_var[:, edge_u] * d_var[:, edge_v])
        p_den = np.sqrt(p_var[:, edge_u] * p_var[:, edge_v])
        d_corr = np.divide(d_cov, d_den, out=np.zeros_like(d_cov), where=d_den > 1e-12)
        p_corr = np.divide(p_cov, p_den, out=np.zeros_like(p_cov), where=p_den > 1e-12)
        d_corr = np.clip(d_corr, -1 + 1e-10, 1 - 1e-10)
        p_corr = np.clip(p_corr, -1 + 1e-10, 1 - 1e-10)
        z = (np.arctanh(d_corr) - np.arctanh(p_corr)) / np.sqrt(
            1.0 / (n_d - 3) + 1.0 / (n_p - 3)
        )
        return d_corr, p_corr, z

    observed_d, observed_p, observed_z = difference(label_matrix[:1])
    obs_abs = np.abs(observed_z[0])
    exceed = np.zeros(len(edge_u), dtype=np.int64)
    max_exceed = np.zeros(len(edge_u), dtype=np.int64)
    for start in range(1, label_matrix.shape[0], batch_size):
        current = label_matrix[start : start + batch_size]
        _, _, zs = difference(current)
        absolute = np.abs(zs)
        exceed += np.sum(absolute >= obs_abs[None, :] - 1e-12, axis=0)
        max_abs = np.max(absolute, axis=1)
        max_exceed += np.sum(max_abs[:, None] >= obs_abs[None, :] - 1e-12, axis=0)
    divisor = label_matrix.shape[0]
    return observed_d[0], observed_p[0], (exceed + 1) / divisor, (max_exceed + 1) / divisor


def write_json(path: Path, content: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", type=Path, default=Path("SampleID_Group.xlsx"))
    parser.add_argument(
        "--reactome", type=Path,
        default=Path("references/reactome/reactome.homo_sapiens.interactions.tab-delimited.txt"),
    )
    parser.add_argument(
        "--gmt", type=Path,
        default=Path("results/conventional_multiomics_benchmark_20261024/input/ReactomePathways_v97.gmt.zip"),
    )
    parser.add_argument(
        "--primary-npz", type=Path,
        default=Path("results/patient_level_curvature/integrated_orco_a0/curvature_arrays.npz"),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/conventional_multiomics_benchmark_20261024"),
    )
    parser.add_argument("--permutations", type=int, default=10000)
    args = parser.parse_args()
    if args.permutations < 1:
        raise ValueError("At least one permutation is required")

    data = prepare_data(args.xlsx, args.reactome, 2, "missing", False)
    pairs = [pair for pair in data.pairs if sample_is_usable(data, pair, "integrated")]
    if len(pairs) != 62 or sum(p.mmr == "dMMR" for p in pairs) != 13:
        raise ValueError("Discovery patient count changed")
    primary = np.load(args.primary_npz, allow_pickle=False)
    ids = [pair.patient_id for pair in pairs]
    if ids != primary["patient_id"].astype(str).tolist():
        raise ValueError("Discovery patient ordering differs from frozen ORCO arrays")
    if data.nodes != primary["nodes"].astype(str).tolist():
        raise ValueError("Frozen network node ordering differs")
    edge_u = np.asarray([u for u, _ in data.edges], dtype=int)
    edge_v = np.asarray([v for _, v in data.edges], dtype=int)
    if not (
        np.array_equal(edge_u, primary["edge_u"])
        and np.array_equal(edge_v, primary["edge_v"])
    ):
        raise ValueError("Frozen network edge ordering differs")
    gene_names = [data.gene_by_protein[node] for node in data.nodes]
    if len(set(gene_names)) != 93:
        raise ValueError("Gene labels are not unique in the 93-node universe")
    gene_to_index = {gene: i for i, gene in enumerate(gene_names)}
    full, reduced, onset, design_names = make_design(pairs)
    permutations = make_stratified_permutations(onset, args.permutations, PRIMARY_SEED)

    def tissues(source: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        normal = np.column_stack([source[:, p.normal_position] for p in pairs]).T
        tumor = np.column_stack([source[:, p.tumor_position] for p in pairs]).T
        return normal, tumor, tumor - normal

    protein_n, protein_t, protein_delta = tissues(data.protein_z)
    rna_n, rna_t, rna_delta = tissues(data.rna_z)
    integrated_n = np.clip(0.5 * (protein_n + rna_n), -3.0, 3.0)
    integrated_t = np.clip(0.5 * (protein_t + rna_t), -3.0, 3.0)
    integrated_delta = integrated_t - integrated_n
    if not np.isfinite(integrated_delta).all():
        raise ValueError("Integrated abundance baseline has non-finite values")

    gene_features = [
        {"gene": gene_names[i], "node_index": i, "seed_distance": int(data.seed_distance[i])}
        for i in range(93)
    ]
    edge_features = [
        {"edge_index": j, "gene_u": gene_names[u], "gene_v": gene_names[v]}
        for j, (u, v) in enumerate(data.edges)
    ]
    print("Testing 93 genes in each of three abundance layers", flush=True)
    for label, delta in (
        ("protein", protein_delta), ("rna", rna_delta), ("integrated", integrated_delta)
    ):
        write_csv(args.out / f"differential_abundance_{label}_93.csv", table_from_matrix(
            delta, pairs, gene_features, permutations
        ))

    pathways = get_gmt(args.gmt, gene_to_index)
    print(f"Testing {len(pathways)} measured Reactome pathway scores", flush=True)
    pathway_delta = np.column_stack([
        integrated_delta[:, row["indices"]].mean(axis=1) for row in pathways
    ])
    pathway_features = [{k: v for k, v in row.items() if k != "indices"} for row in pathways]
    pathway_rows = table_from_matrix(pathway_delta, pairs, pathway_features, permutations)
    write_csv(args.out / "reactome_pathway_paired_scores.csv", pathway_rows)
    significant_genes = {
        row["gene"] for row in read_csv(args.out / "differential_abundance_integrated_93.csv")
        if float(row["q_BH"]) < 0.05
    }
    ora_rows = []
    for row in pathways:
        overlap = set(row["overlap_genes"].split("|"))
        k = len(overlap & significant_genes)
        ora_rows.append({
            "pathway_name": row["pathway_name"],
            "reactome_id": row["reactome_id"],
            "universe_93": 93,
            "n_DE_BH05": len(significant_genes),
            "n_pathway_in_universe": len(overlap),
            "n_pathway_DE": k,
            "overlap_DE_genes": "|".join(sorted(overlap & significant_genes)),
            "p_hypergeometric": float(hypergeom.sf(k - 1, 93, len(significant_genes), len(overlap))),
        })
    ora_q = benjamini_hochberg(np.asarray([row["p_hypergeometric"] for row in ora_rows]))
    for row, value in zip(ora_rows, ora_q):
        row["q_BH"] = float(value)
    ora_rows.sort(key=lambda row: (float(row["p_hypergeometric"]), row["pathway_name"]))
    write_csv(args.out / "reactome_pathway_overrepresentation.csv", ora_rows)

    adjacency = data.adjacency.astype(float)
    degrees = adjacency.sum(axis=1)
    if np.any(degrees <= 0):
        raise ValueError("Frozen graph has isolated nodes")
    d_inv_root = np.diag(1.0 / np.sqrt(degrees))
    laplacian = np.eye(len(degrees)) - d_inv_root @ adjacency @ d_inv_root
    heat = expm(-laplacian)
    if not np.allclose(heat, heat.T, atol=1e-12):
        raise AssertionError("Heat diffusion matrix is not symmetric")
    propagated_delta = integrated_delta @ heat.T
    print("Testing fixed-graph heat-propagated 93 nodes and 640 edges", flush=True)
    propagated_node_rows = table_from_matrix(propagated_delta, pairs, gene_features, permutations)
    write_csv(args.out / "heat_propagated_nodes_93.csv", propagated_node_rows)
    propagated_edge_delta = 0.5 * (
        propagated_delta[:, edge_u] + propagated_delta[:, edge_v]
    )
    propagated_edge_rows = table_from_matrix(
        propagated_edge_delta, pairs, edge_features, permutations
    )
    write_csv(args.out / "heat_propagated_edges_640.csv", propagated_edge_rows)

    # A focused neighborhood mean is useful for interpretation, but the
    # neighborhood was selected only after RIF1--UBE2N was highlighted by ORCO.
    rif1, ube2n = gene_to_index["RIF1"], gene_to_index["UBE2N"]
    local_indices = sorted(set(np.flatnonzero(data.adjacency[rif1])) |
                           set(np.flatnonzero(data.adjacency[ube2n])))
    if len(local_indices) != 28:
        raise ValueError(f"Unexpected selected neighborhood size: {len(local_indices)}")
    local_delta = integrated_delta[:, local_indices].mean(axis=1, keepdims=True)
    local_row = table_from_matrix(
        local_delta, pairs,
        [{"neighborhood": "RIF1_UBE2N_union_1hop", "n_nodes": len(local_indices),
          "genes": "|".join(gene_names[i] for i in local_indices)}],
        permutations,
    )[0]
    for field in ("q_BH", "p_maxT_FWER"):
        local_row[field] = "not_applicable_post_selected_single_set"
    write_csv(args.out / "postselected_neighborhood_descriptive.csv", [local_row])

    # Genuine group-wise coexpression of paired changes. Nuisance adjustment
    # is applied to each node before the group correlation is estimated.
    residualized = integrated_delta - reduced @ (np.linalg.pinv(reduced) @ integrated_delta)
    observed_labels = np.asarray([p.mmr == "dMMR" for p in pairs], dtype=np.float64)
    label_matrix = np.empty((args.permutations + 1, len(pairs)), dtype=np.float64)
    label_matrix[0] = observed_labels
    label_matrix[1:] = observed_labels[permutations]
    print(f"Testing differential coexpression on {len(data.edges)} edges", flush=True)
    d_corr, p_corr, co_p, co_pmax = correlation_stats(
        residualized, edge_u, edge_v, label_matrix
    )
    co_q = benjamini_hochberg(co_p)
    co_rows = []
    for j, edge in enumerate(edge_features):
        co_rows.append({
            **edge,
            "corr_dMMR_13": float(d_corr[j]),
            "corr_pMMR_49": float(p_corr[j]),
            "fisher_z_d_minus_p": float(np.arctanh(d_corr[j]) - np.arctanh(p_corr[j])),
            "p_onset_stratified_label_permutation": float(co_p[j]),
            "q_BH_640": float(co_q[j]),
            "p_maxT_FWER_640": float(co_pmax[j]),
        })
    co_rows.sort(key=lambda row: (float(row["p_onset_stratified_label_permutation"]), int(row["edge_index"])))
    for rank, row in enumerate(co_rows, start=1):
        row["rank_nominal_p"] = rank
    write_csv(args.out / "differential_coexpression_640.csv", co_rows)

    np.savez_compressed(
        args.out / "benchmark_arrays.npz",
        patient_id=np.asarray(ids), mmr=np.asarray([p.mmr for p in pairs]),
        gene=np.asarray(gene_names), edge_u=edge_u, edge_v=edge_v,
        protein_delta=protein_delta, rna_delta=rna_delta,
        integrated_delta=integrated_delta,
        pathway_delta=pathway_delta,
        propagated_delta=propagated_delta,
        propagated_edge_delta=propagated_edge_delta,
        coexpression_residualized_node_delta=residualized,
    )
    write_json(args.out / "qc_manifest.json", {
        "status": "posthoc_exploratory_method_comparison",
        "xlsx_sha256": file_sha256(args.xlsx),
        "reactome_sha256": file_sha256(args.reactome),
        "reactome_gmt_v97_sha256": file_sha256(args.gmt),
        "reactome_gmt_url": "https://download.reactome.org/97/ReactomePathways.gmt.zip",
        "primary_npz_sha256": file_sha256(args.primary_npz),
        "patients": len(pairs), "dMMR": 13, "pMMR": 49,
        "nodes": len(data.nodes), "edges": len(data.edges),
        "retained_pathways": len(pathways),
        "permutations": args.permutations, "linear_permutation_seed": PRIMARY_SEED,
        "design_columns": design_names,
        "heat_diffusion_time": 1.0,
        "postselected_neighborhood_nodes": len(local_indices),
        "coexpression_caveat": "Covariate-residualized stratified label permutation, not Freedman--Lane; dMMR n=13.",
    })
    print(f"Benchmark outputs: {args.out}", flush=True)


if __name__ == "__main__":
    main()
