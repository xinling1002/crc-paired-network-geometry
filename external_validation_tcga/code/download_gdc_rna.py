"""Download and verify the frozen set of paired TCGA STAR-count files.

Files are public GDC open-access data.  Every completed file must match both
the byte count and MD5 digest recorded in the frozen GDC manifest.  Downloads
are written to ``.part`` files and atomically renamed after verification, so
an interrupted run can be resumed safely.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
MANIFEST = BASE / "results" / "tcga_rna_rif1_ube2n" / "gdc_rna_manifest.tsv"
RNA_DIR = BASE / "input" / "rna"
AUDIT_DIR = BASE / "results" / "tcga_rna_rif1_ube2n"
CHUNK = 1024 * 1024
MAX_ATTEMPTS = 5
WORKERS = int(os.environ.get("GDC_DOWNLOAD_WORKERS", "40"))


def file_md5(path: Path) -> str:
    digest = hashlib.md5()  # nosec B324 -- required for GDC checksum matching
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path: Path, expected_size: int, expected_md5: str) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == expected_size
        and file_md5(path).lower() == expected_md5.lower()
    )


def download(url: str, target: Path, expected_size: int, expected_md5: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if part.exists():
            part.unlink()
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "CRC-curvature-external-validation/1.0"},
            )
            with urllib.request.urlopen(request, timeout=300) as response, part.open("wb") as out:
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    out.write(block)
            if verified(part, expected_size, expected_md5):
                part.replace(target)
                return
            actual_size = part.stat().st_size if part.exists() else -1
            actual_md5 = file_md5(part) if part.exists() else "missing"
            raise RuntimeError(
                f"checksum mismatch: size={actual_size}, md5={actual_md5}"
            )
        except Exception:
            if attempt == MAX_ATTEMPTS:
                raise
            time.sleep(min(2**attempt, 20))


def process_row(row: dict[str, str]) -> dict[str, object]:
    target = RNA_DIR / row["file_id"] / row["file_name"]
    expected_size = int(row["file_size"])
    expected_md5 = row["md5sum"]
    status = "already_verified"
    if not verified(target, expected_size, expected_md5):
        download(row["download_url"], target, expected_size, expected_md5)
        status = "downloaded_verified"
    return {
        "patient_id": row["patient_id"],
        "project": row["project"],
        "tissue": row["tissue"],
        "file_id": row["file_id"],
        "file_name": row["file_name"],
        "path": str(target.relative_to(BASE)).replace("\\", "/"),
        "expected_size": expected_size,
        "observed_size": target.stat().st_size,
        "expected_md5": expected_md5,
        "observed_md5": file_md5(target),
        "status": status,
    }


def heartbeat(stop: threading.Event, total_files: int) -> None:
    while not stop.wait(30):
        paths = list(RNA_DIR.glob("*/*"))
        downloaded = sum(p.stat().st_size for p in paths if p.is_file())
        complete = sum(1 for p in paths if p.is_file() and not p.name.endswith(".part"))
        print(
            f"[progress] complete={complete}/{total_files}, bytes_on_disk={downloaded}",
            flush=True,
        )


def main() -> None:
    RNA_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    audit_rows: list[dict[str, object]] = []
    stop = threading.Event()
    monitor = threading.Thread(target=heartbeat, args=(stop, len(rows)), daemon=True)
    monitor.start()
    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            future_to_row = {pool.submit(process_row, row): row for row in rows}
            for index, future in enumerate(as_completed(future_to_row), start=1):
                result = future.result()
                audit_rows.append(result)
                print(
                    f"[{index:03d}/{len(rows):03d}] {result['patient_id']} "
                    f"{result['tissue']} {result['status']}",
                    flush=True,
                )
    finally:
        stop.set()
        monitor.join(timeout=1)
    audit_rows.sort(key=lambda row: (str(row["patient_id"]), str(row["tissue"])))

    audit_tsv = AUDIT_DIR / "gdc_rna_download_audit.tsv"
    with audit_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(audit_rows)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(MANIFEST.relative_to(BASE)).replace("\\", "/"),
        "file_count": len(audit_rows),
        "workers": WORKERS,
        "downloaded_this_run": sum(r["status"] == "downloaded_verified" for r in audit_rows),
        "already_verified": sum(r["status"] == "already_verified" for r in audit_rows),
        "all_size_verified": all(r["expected_size"] == r["observed_size"] for r in audit_rows),
        "all_md5_verified": all(r["expected_md5"] == r["observed_md5"] for r in audit_rows),
        "total_bytes": sum(int(r["observed_size"]) for r in audit_rows),
    }
    (AUDIT_DIR / "gdc_rna_download_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
