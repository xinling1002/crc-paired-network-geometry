#!/usr/bin/env python
"""Post hoc geometric decomposition for the frozen RIF1--UBE2N ORCO edge.

This script does not alter the frozen 640-edge discovery analysis.  It reuses
the same data preparation, 2-hop Reactome graph, integrated node weights, and
alpha=0 ORCO distance as the primary analysis, then exposes the quantities
inside the curvature calculation for one already-selected candidate edge.

For each patient tissue graph it exports the two endpoint neighbourhood
measures, the exact optimal transport plan, W1, d, W1/d, and kappa.  It also
uses the exact identity

    delta(W/d) = (W_T - W_N) / d_T + W_N * (1/d_T - 1/d_N)

to distinguish a change in normalized transport cost from the normalization
induced by the tissue-specific endpoint distance.  These component analyses
are post hoc diagnostics, not additional confirmatory edge tests.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from feature_network_curvature import file_sha256, orco_weighted_geodesic, weighted_orc
from patient_level_curvature import (
    VARIANTS,
    PatientPair,
    fit_linear_stats,
    freedman_lane,
    make_design,
    make_stratified_permutations,
    prepare_data,
    sample_is_usable,
    sample_node_weights,
)


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def find_edge_index(
    nodes: Sequence[str], gene_by_protein: dict[str, str], edges: Sequence[tuple[int, int]],
    left_gene: str, right_gene: str,
) -> tuple[int, int, int]:
    positions = {gene: i for i, gene in enumerate(gene_by_protein[node] for node in nodes)}
    if left_gene not in positions or right_gene not in positions:
        raise ValueError(f"Candidate genes are absent from frozen graph: {left_gene}, {right_gene}")
    left, right = positions[left_gene], positions[right_gene]
    wanted = tuple(sorted((left, right)))
    try:
        edge_index = list(edges).index(wanted)
    except ValueError as exc:
        raise ValueError(f"Candidate pair {left_gene}--{right_gene} is not a frozen Reactome edge") from exc
    return edge_index, left, right


def local_transport(
    adjacency: np.ndarray,
    weights: np.ndarray,
    geodesic: np.ndarray,
    left: int,
    right: int,
) -> dict[str, object]:
    """Exact alpha=0 LP for an oriented endpoint pair left -> right."""
    left_support = np.flatnonzero(adjacency[left])
    right_support = np.flatnonzero(adjacency[right])
    left_mass = weights[left_support].astype(float, copy=True)
    right_mass = weights[right_support].astype(float, copy=True)
    left_mass /= np.sum(left_mass)
    right_mass /= np.sum(right_mass)
    costs = geodesic[np.ix_(left_support, right_support)]
    row_count, column_count = costs.shape
    equality = np.zeros((row_count + column_count - 1, row_count * column_count), dtype=float)
    for row in range(row_count):
        equality[row, row * column_count : (row + 1) * column_count] = 1.0
    for column in range(column_count - 1):
        equality[row_count + column, column::column_count] = 1.0
    solution = linprog(
        costs.ravel(),
        A_eq=equality,
        b_eq=np.concatenate((left_mass, right_mass[:-1])),
        bounds=(0.0, None),
        method="highs",
    )
    if not solution.success:
        raise RuntimeError(f"Optimal transport failed: {solution.message}")
    distance = float(geodesic[left, right])
    wasserstein = float(solution.fun)
    ratio = wasserstein / distance
    return {
        "left_support": left_support,
        "right_support": right_support,
        "left_mass": left_mass,
        "right_mass": right_mass,
        "costs": costs,
        "plan": solution.x.reshape(row_count, column_count),
        "W1": wasserstein,
        "d": distance,
        "rho_W1_over_d": ratio,
        "kappa": 1.0 - ratio,
    }


def label(pair: PatientPair) -> dict[str, str]:
    return {
        "PatientID": pair.patient_id,
        "MMR": pair.mmr,
        "Onset": "EO" if pair.patient_id.startswith("E") else "LO",
        "Tstage": pair.stratum.split("|", 1)[1],
    }


def response_statistics(
    pairs: Sequence[PatientPair], response: np.ndarray, name: str,
    permutations: np.ndarray,
) -> dict[str, object]:
    full, reduced, _, _ = make_design(pairs)
    stats = fit_linear_stats(response, full)
    p_fl, _ = freedman_lane(
        response, full, reduced, permutations, np.asarray(stats.t_ols), batch_size=25
    )
    dmmr = np.asarray([pair.mmr == "dMMR" for pair in pairs])
    scalar = lambda value: float(np.asarray(value).reshape(-1)[0])
    return {
        "quantity": name,
        "mean_dMMR": float(np.mean(response[dmmr])),
        "mean_pMMR": float(np.mean(response[~dmmr])),
        "beta_dMMR_adjusted": scalar(stats.beta),
        "se_HC3": scalar(stats.se_hc3),
        "ci95_low_HC3": scalar(stats.ci_low),
        "ci95_high_HC3": scalar(stats.ci_high),
        "t_OLS": scalar(stats.t_ols),
        "p_Freedman_Lane_unadjusted_posthoc": scalar(p_fl),
        "residual_dof": int(stats.dof),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", type=Path, default=Path("SampleID_Group.xlsx"))
    parser.add_argument(
        "--reactome", type=Path,
        default=Path("references/reactome/reactome.homo_sapiens.interactions.tab-delimited.txt"),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/rif1_ube2n_geometric_decomposition"),
    )
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args()

    variant = VARIANTS["integrated_orco_a0"]
    data = prepare_data(args.xlsx, args.reactome, 2, "missing", args.skip_hash_check)
    pairs = [pair for pair in data.pairs if sample_is_usable(data, pair, variant.modality)]
    if len(pairs) != 62:
        raise ValueError(f"Expected the frozen 62 usable pairs, received {len(pairs)}")
    if sum(pair.mmr == "dMMR" for pair in pairs) != 13:
        raise ValueError("Frozen dMMR count changed")
    if sum(pair.mmr == "pMMR" for pair in pairs) != 49:
        raise ValueError("Frozen pMMR count changed")

    edge_index, rif1, ube2n = find_edge_index(
        data.nodes, data.gene_by_protein, data.edges, "RIF1", "UBE2N"
    )
    # The primary routine stores edges sorted by node index.  Preserve that orientation
    # here so the exported transport matrices can be compared across tissues.
    left, right = data.edges[edge_index]
    if {left, right} != {rif1, ube2n}:
        raise AssertionError("Candidate-edge index mismatch")
    hop_geodesic = shortest_path(csr_matrix(data.adjacency.astype(float)), directed=False, unweighted=True)

    tissue_rows: list[dict[str, object]] = []
    plan_rows: list[dict[str, object]] = []
    by_patient: dict[str, dict[str, dict[str, object]]] = {}
    print(f"Computing exact RIF1--UBE2N decomposition for {len(pairs)} paired patients", flush=True)
    for number, pair in enumerate(pairs, start=1):
        by_patient[pair.patient_id] = {}
        for tissue, position in (("N", pair.normal_position), ("T", pair.tumor_position)):
            weights = sample_node_weights(data, position, variant.modality)
            geodesic = orco_weighted_geodesic(data.adjacency, weights)
            local = local_transport(data.adjacency, weights, geodesic, left, right)
            # Independent equality audit against the exact frozen curvature function.
            scalar_kappa = weighted_orc(
                data.adjacency, weights, 0.0, geodesic, [data.edges[edge_index]]
            )[0]
            if not np.isclose(float(local["kappa"]), scalar_kappa, rtol=0.0, atol=1e-12):
                raise AssertionError("Local decomposition did not reproduce frozen ORCO curvature")
            record: dict[str, object] = {
                **label(pair),
                "Tissue": tissue,
                "edge_index_frozen_640": edge_index,
                "edge_left_gene": data.gene_by_protein[data.nodes[left]],
                "edge_right_gene": data.gene_by_protein[data.nodes[right]],
                "W1": float(local["W1"]),
                "d_endpoint": float(local["d"]),
                "rho_W1_over_d": float(local["rho_W1_over_d"]),
                "kappa": float(local["kappa"]),
                "left_support_size": int(len(local["left_support"])),
                "right_support_size": int(len(local["right_support"])),
                "left_support_genes": "|".join(data.gene_by_protein[data.nodes[i]] for i in local["left_support"]),
                "right_support_genes": "|".join(data.gene_by_protein[data.nodes[i]] for i in local["right_support"]),
            }
            tissue_rows.append(record)
            by_patient[pair.patient_id][tissue] = {**local, "weights": weights}
            plan = np.asarray(local["plan"])
            costs = np.asarray(local["costs"])
            for row_index, source in enumerate(local["left_support"]):
                for column_index, target in enumerate(local["right_support"]):
                    mass = float(plan[row_index, column_index])
                    if mass <= 1e-12:
                        continue
                    plan_rows.append(
                        {
                            **label(pair),
                            "Tissue": tissue,
                            "source_gene": data.gene_by_protein[data.nodes[source]],
                            "target_gene": data.gene_by_protein[data.nodes[target]],
                            "source_mass": float(local["left_mass"][row_index]),
                            "target_mass": float(local["right_mass"][column_index]),
                            "transport_mass_pi": mass,
                            "shortest_path_cost": float(costs[row_index, column_index]),
                            "W1_contribution_pi_times_cost": mass * float(costs[row_index, column_index]),
                        }
                    )
        if number % 10 == 0 or number == len(pairs):
            print(f"  completed {number}/{len(pairs)}", flush=True)

    pair_rows: list[dict[str, object]] = []
    response_names = [
        "delta_kappa_T_minus_N",
        "delta_rho_T_minus_N",
        "delta_W1_T_minus_N",
        "delta_d_T_minus_N",
        "component_normalized_transport_cost",
        "component_endpoint_metric_normalization",
    ]
    responses = {name: [] for name in response_names}
    for pair in pairs:
        normal = by_patient[pair.patient_id]["N"]
        tumor = by_patient[pair.patient_id]["T"]
        W_n, W_t = float(normal["W1"]), float(tumor["W1"])
        d_n, d_t = float(normal["d"]), float(tumor["d"])
        rho_n, rho_t = float(normal["rho_W1_over_d"]), float(tumor["rho_W1_over_d"])
        k_n, k_t = float(normal["kappa"]), float(tumor["kappa"])
        transport_component = (W_t - W_n) / d_t
        metric_component = W_n * (1.0 / d_t - 1.0 / d_n)
        reconstruction = transport_component + metric_component - (rho_t - rho_n)
        if abs(reconstruction) > 1e-12:
            raise AssertionError(f"Decomposition reconstruction error {reconstruction}")
        row = {
            **label(pair),
            "W1_N": W_n,
            "W1_T": W_t,
            "d_N": d_n,
            "d_T": d_t,
            "rho_N_W1_over_d": rho_n,
            "rho_T_W1_over_d": rho_t,
            "kappa_N": k_n,
            "kappa_T": k_t,
            "delta_kappa_T_minus_N": k_t - k_n,
            "delta_rho_T_minus_N": rho_t - rho_n,
            "delta_W1_T_minus_N": W_t - W_n,
            "delta_d_T_minus_N": d_t - d_n,
            "component_normalized_transport_cost": transport_component,
            "component_endpoint_metric_normalization": metric_component,
            "decomposition_reconstruction_error": reconstruction,
        }
        pair_rows.append(row)
        for name in response_names:
            responses[name].append(float(row[name]))

    full, _, onset, design_names = make_design(pairs)
    if full.shape[0] != 62 or "dMMR" not in design_names:
        raise AssertionError(f"Unexpected frozen design: shape={full.shape}; columns={design_names}")
    permutations = make_stratified_permutations(onset, args.permutations, args.seed)
    statistic_rows = [
        response_statistics(pairs, np.asarray(responses[name]), name, permutations)
        for name in response_names
    ]

    # Aggregate the exported optimal transport allocations only descriptively.
    route_summary: dict[tuple[str, str, str, str], list[float]] = {}
    for route in plan_rows:
        key = (str(route["MMR"]), str(route["Tissue"]), str(route["source_gene"]), str(route["target_gene"]))
        route_summary.setdefault(key, []).append(float(route["W1_contribution_pi_times_cost"]))
    route_rows = [
        {
            "MMR": key[0], "Tissue": key[1], "source_gene": key[2], "target_gene": key[3],
            "n_patient_tissue_graphs_with_positive_route": len(values),
            "mean_W1_contribution": float(np.mean(values)),
            "sum_W1_contribution": float(np.sum(values)),
        }
        for key, values in route_summary.items()
    ]
    route_rows.sort(key=lambda row: float(row["sum_W1_contribution"]), reverse=True)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "tissue_level_exact_quantities.csv", tissue_rows)
    write_csv(args.out / "patient_level_decomposition.csv", pair_rows)
    write_csv(args.out / "optimal_transport_plan_positive_routes.csv", plan_rows)
    write_csv(args.out / "descriptive_transport_route_summary.csv", route_rows)
    write_csv(args.out / "covariate_adjusted_posthoc_component_models.csv", statistic_rows)

    # Verify the curvature values against the frozen saved primary result if present.
    primary_npz = Path("results/patient_level_curvature/integrated_orco_a0/curvature_arrays.npz")
    validation_lines: list[str] = []
    if primary_npz.exists():
        saved = np.load(primary_npz, allow_pickle=False)
        saved_ids = [str(item) for item in saved["patient_id"]]
        saved_edges = list(zip(saved["edge_u"].tolist(), saved["edge_v"].tolist()))
        saved_index = saved_edges.index((left, right))
        comparisons = []
        for index, pair in enumerate(pairs):
            prior = saved_ids.index(pair.patient_id)
            comparisons.append(float(pair_rows[index]["delta_kappa_T_minus_N"]) - float(saved["delta"][prior, saved_index]))
        max_abs = float(np.max(np.abs(comparisons)))
        if max_abs > 1e-12:
            raise AssertionError(f"Frozen result mismatch: max |delta kappa| = {max_abs}")
        validation_lines.append(f"- Exact match to frozen saved `delta kappa` values: yes; maximum absolute difference = {max_abs:.3e}.")
    else:
        validation_lines.append("- Frozen NPZ file was not found; direct array-match audit was not run.")

    stats_by_name = {str(row["quantity"]): row for row in statistic_rows}
    primary_kappa = stats_by_name["delta_kappa_T_minus_N"]
    rho = stats_by_name["delta_rho_T_minus_N"]
    c_transport = stats_by_name["component_normalized_transport_cost"]
    c_metric = stats_by_name["component_endpoint_metric_normalization"]
    report = [
        "# RIF1--UBE2N: exact paired geometric decomposition",
        "",
        "## Status and scope",
        "",
        "This is a **post hoc explanatory audit** of the RIF1--UBE2N candidate selected by the frozen 640-edge primary scan. It does not change the primary analysis, create a new discovery claim, or establish a molecular mechanism. It makes the already-used ORCO calculation auditable at patient level.",
        "",
        "## Frozen ingredients reused unchanged",
        "",
        f"- Reactome MMR-centered two-hop topology: {len(data.nodes)} nodes and {len(data.edges)} edges; RIF1--UBE2N frozen edge index: {edge_index}.",
        "- Integrated RNA/protein node weights, ORCO weighted shortest-path distance, alpha = 0, and exact linear-programming Wasserstein-1 transport.",
        f"- Usable paired patients: {len(pairs)} ({sum(pair.mmr == 'dMMR' for pair in pairs)} dMMR; {sum(pair.mmr == 'pMMR' for pair in pairs)} pMMR).",
        "- Regression covariates: EO/LO onset group and T stage; diagnostic permutations are stratified within EO/LO.",
        *validation_lines,
        "",
        "## What a more negative curvature mathematically means here",
        "",
        "For one tissue-specific graph and this fixed edge, `kappa = 1 - W1(m_RIF1,m_UBE2N)/d(RIF1,UBE2N)`. Thus a lower kappa is exactly a larger normalized transport ratio `rho = W1/d`: after each endpoint distributes all mass over its direct neighbours, the two one-hop neighbourhood measures are more costly to transport into each other relative to the current weighted endpoint distance. It is a statement about this constructed, expression-weighted graph; it does not by itself prove altered physical binding, pathway activity, cellular robustness, or treatment response.",
        "",
        "For each patient, let `T` denote tumour and `N` adjacent tissue. The identity used below is exact:",
        "",
        "`delta rho = rho_T - rho_N = (W1_T - W1_N)/d_T + W1_N*(1/d_T - 1/d_N)`.",
        "",
        "The first term is a change in W1 with the tumour endpoint distance held as the denominator. The second term is the normalization contribution caused by a change in the endpoint distance. Both terms still depend on the data-derived graph and should not be read as separate molecular mechanisms.",
        "",
        "## Covariate-adjusted diagnostic summaries",
        "",
        "| quantity | adjusted dMMR coefficient | 95% HC3 CI | post hoc unadjusted FL p |",
        "|---|---:|---:|---:|",
    ]
    for row in statistic_rows:
        report.append(
            f"| {row['quantity']} | {float(row['beta_dMMR_adjusted']):.6f} | "
            f"[{float(row['ci95_low_HC3']):.6f}, {float(row['ci95_high_HC3']):.6f}] | "
            f"{float(row['p_Freedman_Lane_unadjusted_posthoc']):.6f} |"
        )
    report.extend([
        "",
        "The `delta_rho` coefficient is the exact sign reversal of the curvature coefficient: `beta(delta rho) = - beta(delta kappa)`. This is algebra, not a second test. The two component rows are diagnostic decompositions selected after the candidate edge was known; their p-values are unadjusted and must not be cited as new edge-discovery evidence.",
        "",
        "## Direct interpretation of the fitted candidate effect",
        "",
        f"- Curvature contrast: adjusted dMMR coefficient for `delta kappa` = {float(primary_kappa['beta_dMMR_adjusted']):.6f}; 95% HC3 CI [{float(primary_kappa['ci95_low_HC3']):.6f}, {float(primary_kappa['ci95_high_HC3']):.6f}].",
        f"- Equivalent normalized-transport contrast: adjusted dMMR coefficient for `delta rho` = {float(rho['beta_dMMR_adjusted']):.6f}; 95% HC3 CI [{float(rho['ci95_low_HC3']):.6f}, {float(rho['ci95_high_HC3']):.6f}].",
        f"- In this exact decomposition, the fitted contrast is distributed across normalized transport-cost and endpoint-metric-normalization components: {float(c_transport['beta_dMMR_adjusted']):.6f} and {float(c_metric['beta_dMMR_adjusted']):.6f}, respectively. Their sum equals the fitted `delta rho` coefficient up to floating-point rounding because the same linear model is applied to an exact additive identity.",
        "",
        "## Files",
        "",
        "- `tissue_level_exact_quantities.csv`: W1, endpoint distance, W1/d, kappa, and supports for every patient tissue graph.",
        "- `patient_level_decomposition.csv`: paired N/T quantities and the exact two-term decomposition for all 62 patients.",
        "- `optimal_transport_plan_positive_routes.csv`: every positive entry of every exact LP transport plan. A row is a mass allocation in the mathematical graph, not a biological reaction or flow.",
        "- `descriptive_transport_route_summary.csv`: untested descriptive aggregation of transport-plan contributions.",
        "- `covariate_adjusted_posthoc_component_models.csv`: the regression audit table shown above.",
        "",
        "## Boundary",
        "",
        "The primary candidate remains an internal, pre-specified-graph discovery. This decomposition proves what the ORCO number encodes mathematically, but it cannot prove why the RNA/protein-weighted neighbourhoods differ, assign the signal to a specific cell type, or establish a causal cancer mechanism. Those questions require independent cohorts and experimental work.",
        "",
    ])
    (args.out / "README_geometric_interpretation.md").write_text("\n".join(report), encoding="utf-8")
    qc_rows = [{
        "analysis": "posthoc_rif1_ube2n_exact_geometric_decomposition",
        "xlsx_sha256": file_sha256(args.xlsx),
        "reactome_sha256": file_sha256(args.reactome),
        "nodes": len(data.nodes), "edges": len(data.edges), "edge_index": edge_index,
        "edge": "RIF1--UBE2N", "alpha": 0.0, "distance": "orco_weighted_shortest_path",
        "patients": len(pairs), "dMMR": 13, "pMMR": 49,
        "permutations_posthoc_diagnostic": args.permutations, "seed": args.seed,
        "design_columns": "|".join(design_names),
    }]
    write_csv(args.out / "qc.csv", qc_rows)
    print(f"Complete: {args.out}", flush=True)


if __name__ == "__main__":
    main()
