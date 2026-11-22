#!/usr/bin/env python
"""Verify the editor release without access to hospital patient records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true",
                        help="Also run the primary script's analytic curvature tests")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "release_manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["files"].items():
        actual = sha256(ROOT / relative)
        if actual != expected:
            raise AssertionError(f"Release hash mismatch: {relative}")

    with np.load(ROOT / "reference/frozen_topology_93_640.npz", allow_pickle=False) as topo:
        if set(topo.files) != {"nodes", "edge_u", "edge_v"}:
            raise AssertionError("Frozen topology contains unexpected arrays")
        if len(topo["nodes"]) != 93 or len(topo["edge_u"]) != 640:
            raise AssertionError("Frozen topology size changed")

    edge_table = ROOT / "results/patient_level_curvature/integrated_orco_a0/edge_tests.csv"
    with edge_table.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 640:
        raise AssertionError("Primary edge family changed")
    target = [row for row in rows if {row["gene_u"], row["gene_v"]} == {"RIF1", "UBE2N"}]
    if len(target) != 1 or target[0]["edge_index"] != "506":
        raise AssertionError("Frozen target edge changed")
    if abs(float(target[0]["beta_MMR_adjusted"]) + 0.3004083207879933) > 1e-12:
        raise AssertionError("Frozen target coefficient changed")
    if abs(float(target[0]["p_maxT_FWER"]) - 0.04329567043295671) > 1e-12:
        raise AssertionError("Frozen target maxT result changed")

    if args.self_test:
        subprocess.run([sys.executable, "-B", str(ROOT / "code/patient_level_curvature.py"),
                        "--self-test"], cwd=ROOT, check=True)
    print(f"PASS: {len(manifest['files'])} file hashes, 93 nodes, 640 edges, frozen target")


if __name__ == "__main__":
    main()
