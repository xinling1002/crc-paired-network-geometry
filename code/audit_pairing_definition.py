"""Audit early/late-onset patient keys without changing analysis results.

EO and LO are mutually exclusive onset groups.  Patient IDs therefore combine
the E/L onset code with the terminal number; terminal numbers may be reused
across the two groups.
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


INPUT = Path("results/curvature_pilot/sample_curvature.csv")
SAMPLE_PATTERN = re.compile(r"([EL])O([NT])(\d+)")


def unique_values(records: list[dict[str, str]], field: str) -> set[str]:
    return {record[field] for record in records if record[field] != ""}


def main() -> None:
    with INPUT.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))

    by_pair_unit: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_suffix: dict[str, list[dict[str, str]]] = defaultdict(list)

    for record in records:
        match = SAMPLE_PATTERN.fullmatch(record["Sample"])
        if match is None:
            raise ValueError(f"Unexpected sample name: {record['Sample']}")
        prefix, sample_type, suffix = match.groups()
        if sample_type != record["SampleType"]:
            raise ValueError(
                f"SampleType mismatch for {record['Sample']}: "
                f"name={sample_type}, table={record['SampleType']}"
            )
        by_pair_unit[prefix + suffix].append(record)
        by_suffix[suffix].append(record)

    complete_pair_units = 0
    pair_unit_mmr_conflicts = 0
    pair_unit_stage_conflicts = 0
    incomplete_pair_units: list[str] = []
    onset_summary: dict[str, dict[str, int]] = {
        "E": {"samples": 0, "patients": 0, "complete": 0},
        "L": {"samples": 0, "patients": 0, "complete": 0},
    }
    for key, group in by_pair_unit.items():
        onset = key[0]
        onset_summary[onset]["samples"] += len(group)
        onset_summary[onset]["patients"] += 1
        sample_types = Counter(record["SampleType"] for record in group)
        if len(group) == 2 and sample_types == Counter({"N": 1, "T": 1}):
            complete_pair_units += 1
            onset_summary[onset]["complete"] += 1
        else:
            incomplete_pair_units.append(key)
        pair_unit_mmr_conflicts += len(unique_values(group, "MMR")) > 1
        pair_unit_stage_conflicts += len(unique_values(group, "Tstage")) > 1

    suffix_shapes: Counter[tuple[int, int, int]] = Counter()
    suffix_mmr_conflicts = 0
    suffix_stage_conflicts = 0
    exact_suffix_pairs: list[str] = []
    for suffix, group in by_suffix.items():
        sample_types = Counter(record["SampleType"] for record in group)
        shape = (sample_types["N"], sample_types["T"], len(group))
        suffix_shapes[shape] += 1
        if shape == (1, 1, 2):
            exact_suffix_pairs.append(suffix)
        suffix_mmr_conflicts += len(unique_values(group, "MMR")) > 1
        suffix_stage_conflicts += len(unique_values(group, "Tstage")) > 1

    print(f"samples={len(records)}")
    print(f"pair_units={len(by_pair_unit)}")
    print(f"complete_1N1T_pair_units={complete_pair_units}")
    print(f"incomplete_pair_units={','.join(sorted(incomplete_pair_units))}")
    print(f"pair_unit_MMR_conflicts={pair_unit_mmr_conflicts}")
    print(f"pair_unit_Tstage_conflicts={pair_unit_stage_conflicts}")
    for onset, label in (("E", "early_onset"), ("L", "late_onset")):
        values = onset_summary[onset]
        print(f"{label}_samples={values['samples']}")
        print(f"{label}_patients={values['patients']}")
        print(f"{label}_complete_1N1T_pairs={values['complete']}")
    print(f"cross_onset_numeric_suffixes={len(by_suffix)}")
    for (normal_count, tumor_count, total), count in sorted(suffix_shapes.items()):
        print(
            "cross_onset_suffix_shape_"
            f"{normal_count}N_{tumor_count}T_total{total}={count}"
        )
    print(
        "suffixes_present_in_only_one_onset_group="
        f"{','.join(sorted(exact_suffix_pairs))}"
    )
    print(f"wrong_suffix_only_MMR_conflicts={suffix_mmr_conflicts}")
    print(f"wrong_suffix_only_Tstage_conflicts={suffix_stage_conflicts}")


if __name__ == "__main__":
    main()
