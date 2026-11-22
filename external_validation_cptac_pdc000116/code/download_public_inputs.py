"""Download public final matrices and annotations for the CPTAC colon audit.

The Cell paper points to LinkedOmics for final matrices and to its supplementary
tables for sample/MSI annotation.  Downloads are streamed and SHA-256 audited.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "input"

SOURCES = {
    "COAD_proteomics_gene_abundance_log2_reference_intensity_normalized_Tumor.txt": (
        "https://cptac-pancancer-data.s3.us-west-2.amazonaws.com/"
        "data_freeze_v1.2_reorganized/COAD/"
        "COAD_proteomics_gene_abundance_log2_reference_intensity_normalized_Tumor.txt",
        INPUT / "quant",
    ),
    "COAD_proteomics_gene_abundance_log2_reference_intensity_normalized_Normal.txt": (
        "https://cptac-pancancer-data.s3.us-west-2.amazonaws.com/"
        "data_freeze_v1.2_reorganized/COAD/"
        "COAD_proteomics_gene_abundance_log2_reference_intensity_normalized_Normal.txt",
        INPUT / "quant",
    ),
    "COAD_meta.txt": (
        "https://cptac-pancancer-data.s3.us-west-2.amazonaws.com/"
        "data_freeze_v1.2_reorganized/COAD/COAD_meta.txt",
        INPUT / "metadata",
    ),
    "COAD_phenotype.txt": (
        "https://cptac-pancancer-data.s3.us-west-2.amazonaws.com/"
        "data_freeze_v1.2_reorganized/COAD/COAD_phenotype.txt",
        INPUT / "metadata",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    request = Request(url, headers={"User-Agent": "CRC-curvature-audit/1.0"})
    with urlopen(request, timeout=180) as response, partial.open("wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
    partial.replace(destination)


def main() -> None:
    records = []
    for filename, (url, folder) in SOURCES.items():
        destination = folder / filename
        status = "existing" if destination.exists() else "downloaded"
        if not destination.exists():
            print(f"Downloading {filename}", flush=True)
            download(url, destination)
        records.append(
            {
                "filename": filename,
                "relative_path": destination.relative_to(BASE).as_posix(),
                "source_url": url,
                "bytes": destination.stat().st_size,
                "sha256": sha256(destination),
                "status": status,
            }
        )
    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": "CPTAC prospective colon / PDC000116 final matrices",
        "sources": records,
    }
    output = BASE / "results" / "audit" / "public_input_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
