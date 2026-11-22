#!/usr/bin/env python
"""BIC-audited bifunctional clustering for hospital 16S genera."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from hospital_16s_external_njc19_orc import (  # noqa: E402
    DEFAULT_XLSX,
    aggregate_taxa,
    load_hospital_16s,
    sha256,
    write_csv,
)


SEED = 20260910
UPSTREAM = ROOT / "references" / "CRC_adenoma_code" / "CRC_adenoma_code-main" / "binary-function-cluster.py"
DEFAULT_OUTPUT = ROOT / "results" / "hospital_16s_network_curvature" / "idopnet" / "clustering"
PROTOCOL = ROOT / "notes" / "hospital_16s_network_curvature_protocol.md"


def load_upstream_functions() -> dict[str, object]:
    source = UPSTREAM.read_text(encoding="utf-8")
    marker = "\nfor k in range(2,16):"
    if marker not in source:
        raise RuntimeError("Cannot locate upstream unguarded k loop")
    definitions = source.split(marker, 1)[0]
    old_seed = "km = KMeans(n_clusters=k, random_state=np.random.randint(10000))"
    new_seed = "seed = int(np.random.randint(10000))\n        km = KMeans(n_clusters=k, random_state=seed)"
    if definitions.count(old_seed) != 1:
        raise RuntimeError("Expected upstream seed defect was not found exactly once")
    definitions = definitions.replace(old_seed, new_seed)
    old_progress = 'for _ in tqdm(range(25), desc="Training Progress"):'
    if definitions.count(old_progress) != 1:
        raise RuntimeError("Expected upstream progress loop was not found exactly once")
    definitions = definitions.replace(old_progress, "for _ in range(25):")
    namespace: dict[str, object] = {"__name__": "hospital_idop_bifun_functions"}
    exec(compile(definitions, str(UPSTREAM), "exec"), namespace)
    return namespace


def input_genera() -> tuple[object, list[str], np.ndarray, np.ndarray, np.ndarray]:
    data = load_hospital_16s(DEFAULT_XLSX)
    names, counts = aggregate_taxa(data, "genus")
    relative = counts / np.maximum(data.raw_total[:, None], 1e-12)
    mean_ra = np.mean(relative, axis=0)
    prevalence = np.mean(counts > 0, axis=0)
    keep = (mean_ra > 1e-5) & (prevalence >= 0.10)
    selected_names = [name for name, flag in zip(names, keep) if flag]
    selected = counts[:, keep]
    tissue = np.asarray([row["SampleType"] for row in data.metadata])
    return data, selected_names, selected, mean_ra[keep], prevalence[keep]


def save_result(path: Path, result: dict[str, object]) -> None:
    np.savez_compressed(
        path,
        assignments=np.asarray(result["cluster2"]["cluster"], dtype=int) + 1,
        cluster_counts=np.asarray(result["cluster_counts"]),
        mu_par=np.asarray(result["mu_par"]),
        probability=np.asarray(result["probability"]),
        omega=np.asarray(result["omega"]),
        Time_tumor=np.asarray(result["Time1"]),
        Time_normal=np.asarray(result["Time2"]),
        original_data=np.asarray(result["original_data"]),
        cov_par=np.asarray(result["cov_par"]),
    )


def run(output: Path, k_min: int, k_max: int, iter_max: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    data, genera, counts, mean_ra, prevalence = input_genera()
    tissue = np.asarray([row["SampleType"] for row in data.metadata])
    tumor = counts[tissue == "T"].T.astype(np.float32)
    normal = counts[tissue == "N"].T.astype(np.float32)
    if tumor.shape != (len(genera), 65) or normal.shape != (len(genera), 65):
        raise AssertionError(f"Unexpected N/T input shapes: {normal.shape}, {tumor.shape}")
    namespace = load_upstream_functions()
    bifun_clu = namespace["bifun_clu"]
    torch.set_num_threads(max(1, min(20, torch.get_num_threads())))

    rows: list[dict[str, object]] = []
    results: dict[int, dict[str, object]] = {}
    for k in range(k_min, k_max + 1):
        print(f"[hospital IDOP clustering] k={k}", flush=True)
        np.random.seed(SEED + k)
        torch.manual_seed(SEED + k)
        result = bifun_clu(
            torch.tensor(tumor, dtype=torch.float32),
            torch.tensor(normal, dtype=torch.float32),
            k=k,
            iter_max=iter_max,
            init_lr=1e-3,
        )
        results[k] = result
        assignments = np.asarray(result["cluster2"]["cluster"], dtype=int)
        sizes = np.bincount(assignments, minlength=k)
        rows.append(
            {
                "k": k,
                "log_likelihood": float(result["log-likelihood"]),
                "BIC": float(result["BIC"]),
                "AIC": float(result["AIC"]),
                "minimum_module_size": int(np.min(sizes)),
                "maximum_module_size": int(np.max(sizes)),
                "all_modules_at_least_5": int(np.all(sizes >= 5)),
                "cluster_sizes": "|".join(str(int(value)) for value in sizes),
            }
        )
        save_result(output / f"k{k}_result_arrays.npz", result)
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    valid = [row for row in rows if row["all_modules_at_least_5"] == 1]
    if not valid:
        raise RuntimeError("No k=5..12 solution has at least five genera in every module")
    selected_row = min(valid, key=lambda row: float(row["BIC"]))
    selected_k = int(selected_row["k"])

    # Geometric knee is an audit only; the minimum-BIC valid solution is primary.
    x = np.asarray([row["k"] for row in rows], dtype=float)
    y = np.asarray([row["BIC"] for row in rows], dtype=float)
    x_norm = (x - x.min()) / max(x.max() - x.min(), 1)
    if np.ptp(y) > 0:
        y_norm = (y - y.min()) / np.ptp(y)
        line = y_norm[0] + (y_norm[-1] - y_norm[0]) * x_norm
        knee_index = int(np.argmax(np.abs(y_norm - line)))
        knee_k = int(x[knee_index])
    else:
        knee_k = int(x[0])
    for row in rows:
        row["selected_min_BIC_valid"] = int(int(row["k"]) == selected_k)
        row["geometric_knee_audit"] = int(int(row["k"]) == knee_k)
    write_csv(output / "k_selection_audit.csv", rows)

    selected = results[selected_k]
    assignments = np.asarray(selected["cluster2"]["cluster"], dtype=int) + 1
    membership = [
        {
            "genus": genus,
            "module": f"M{int(module)}",
            "mean_relative_abundance_all_130": float(mean),
            "prevalence_all_130": float(prev),
        }
        for genus, module, mean, prev in zip(genera, assignments, mean_ra, prevalence)
    ]
    write_csv(output / "module_membership.csv", membership)
    save_result(output / "selected_result_arrays.npz", selected)

    module_names = [f"M{i}" for i in range(1, selected_k + 1)]
    module_counts = np.column_stack(
        [np.sum(counts[:, assignments == i], axis=1) for i in range(1, selected_k + 1)]
    )
    sample_rows: list[dict[str, object]] = []
    for position, record in enumerate(data.metadata):
        row: dict[str, object] = {
            "Sample": record["Sample"],
            "PatientID": record["PatientID_inferred"],
            "MMR": record["MMR"],
            "Onset": "EO" if record["PatientID_inferred"].startswith("E") else "LO",
            "Tstage": record["Tstage"],
            "SampleType": record["SampleType"],
            "HI_log10_total_plus1": float(np.log10(data.raw_total[position] + 1.0)),
        }
        row.update({module: float(module_counts[position, i]) for i, module in enumerate(module_names)})
        sample_rows.append(row)
    write_csv(output / "sample_module_abundance.csv", sample_rows)

    manifest = {
        "analysis": "hospital 16S N/T bifunctional genus clustering",
        "upstream": "ShuaikangMa/CRC_adenoma_code binary-function-cluster.py",
        "upstream_sha256": sha256(UPSTREAM),
        "minimal_runtime_patches": [
            "assign the KMeans random seed before it is printed/returned",
            "replace tqdm progress wrapper with range; no numerical change",
        ],
        "seed": SEED,
        "device": str(namespace["device"]),
        "torch_version": torch.__version__,
        "samples": 130,
        "normal_samples": 65,
        "tumor_samples": 65,
        "input_known_genera": len(genera),
        "candidate_k": [k_min, k_max],
        "selection_rule": "minimum BIC among solutions with every module size >=5",
        "selected_k": selected_k,
        "geometric_knee_audit": knee_k,
        "selected_cluster_sizes": np.bincount(assignments, minlength=selected_k + 1)[1:].tolist(),
        "iter_max": iter_max,
        "elapsed_seconds": time.time() - started,
        "hashes": {
            "workbook": sha256(DEFAULT_XLSX),
            "protocol": sha256(PROTOCOL),
            "code": sha256(Path(__file__)),
        },
    }
    (output / "clustering_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--k-min", type=int, default=5)
    parser.add_argument("--k-max", type=int, default=12)
    parser.add_argument("--iter-max", type=int, default=250)
    args = parser.parse_args()
    run(args.output.resolve(), args.k_min, args.k_max, args.iter_max)


if __name__ == "__main__":
    main()
