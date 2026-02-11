"""Inventory NAIP chip files for positives and negatives."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional
import csv

import pandas as pd


@dataclass
class NaipChipInventoryReport:
    positive_dir: Path
    negative_dir: Path
    wri_csv: Path
    positive_total_files: int
    positive_count: int
    negative_count: int
    total_count: int
    positive_bytes: int
    negative_bytes: int
    total_bytes: int
    duplicate_filenames: list[str]
    missing_positive_dir: bool
    missing_negative_dir: bool
    missing_wri_csv: bool
    solar_plant_count: int


def _list_tifs(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted([p for p in directory.glob("*.tif") if p.is_file()])


def _bytes_sum(paths: Iterable[Path]) -> int:
    total = 0
    for path in paths:
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return total


def _default_report_path(positive_dir: Path) -> Path:
    return positive_dir.parent / "naip_chip_inventory_report.txt"


def _load_wri_records(wri_csv: Path) -> tuple[dict[str, dict], set[str]]:
    if not wri_csv.exists():
        return {}, set()
    records: dict[str, dict] = {}
    solar_ids: set[str] = set()
    with wri_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            plant_id = row.get("gppd_idnr") or row.get("gppd_idn") or row.get("gppd_id") or row.get("gppd_id_")
            if not plant_id:
                continue
            plant_id = str(plant_id)
            records[plant_id] = row
            fuel = row.get("primary_fuel") or row.get("primary_fu")
            if fuel == "Solar":
                solar_ids.add(plant_id)
    return records, solar_ids


def _extract_plant_id(filename: str) -> Optional[str]:
    if not filename.startswith("naip_") or not filename.endswith(".tif"):
        return None
    return filename[len("naip_") : -len(".tif")]


def inventory_naip_chips(
    positive_dir: Path,
    negative_dir: Path,
    wri_csv: Path,
    report_path: Optional[Path] = None,
) -> tuple[pd.DataFrame, NaipChipInventoryReport]:
    """Return a dataframe of NAIP chips and write a summary report.

    Positive chips are filtered to Solar using the WRI CSV.
    The dataframe includes columns: filename, path, label, size_bytes, plant_id.
    """

    positive_files = _list_tifs(positive_dir)
    negative_files = _list_tifs(negative_dir)

    wri_records, solar_ids = _load_wri_records(wri_csv)

    positive_rows = []
    for path in positive_files:
        plant_id = _extract_plant_id(path.name)
        if not plant_id or plant_id not in solar_ids:
            continue
        record = wri_records.get(plant_id, {})
        positive_rows.append(
            {
                "filename": path.name,
                "path": str(path),
                "label": "positive",
                "size_bytes": path.stat().st_size if path.exists() else 0,
                "plant_id": plant_id,
                "plant_name": record.get("name"),
                "country": record.get("country"),
                "capacity_mw": record.get("capacity_mw"),
                "latitude": record.get("latitude"),
                "longitude": record.get("longitude"),
                "primary_fuel": record.get("primary_fuel") or record.get("primary_fu"),
            }
        )

    negative_rows = [
        {
            "filename": p.name,
            "path": str(p),
            "label": "negative",
            "size_bytes": p.stat().st_size if p.exists() else 0,
            "plant_id": None,
            "plant_name": None,
            "country": None,
            "capacity_mw": None,
            "latitude": None,
            "longitude": None,
            "primary_fuel": None,
        }
        for p in negative_files
    ]

    df = pd.DataFrame(positive_rows + negative_rows)

    positive_bytes = _bytes_sum([Path(r["path"]) for r in positive_rows])
    negative_bytes = _bytes_sum(negative_files)
    duplicates = sorted({p.name for p in positive_files}.intersection({n.name for n in negative_files}))

    report = NaipChipInventoryReport(
        positive_dir=positive_dir,
        negative_dir=negative_dir,
        wri_csv=wri_csv,
        positive_total_files=len(positive_files),
        positive_count=len(positive_rows),
        negative_count=len(negative_files),
        total_count=len(positive_rows) + len(negative_files),
        positive_bytes=positive_bytes,
        negative_bytes=negative_bytes,
        total_bytes=positive_bytes + negative_bytes,
        duplicate_filenames=duplicates,
        missing_positive_dir=not positive_dir.exists(),
        missing_negative_dir=not negative_dir.exists(),
        missing_wri_csv=not wri_csv.exists(),
        solar_plant_count=len(solar_ids),
    )

    print(
        "Inventory summary: "
        f"positive(solar)={report.positive_count} "
        f"negative={report.negative_count} "
        f"total={report.total_count}"
    )

    if report_path is None:
        report_path = _default_report_path(positive_dir)
    _write_report(report, report_path)

    return df, report


def _write_report(report: NaipChipInventoryReport, report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "NAIP chip inventory report",
        f"Positive dir: {report.positive_dir}",
        f"Negative dir: {report.negative_dir}",
        f"WRI CSV: {report.wri_csv}",
        f"Missing positive dir: {report.missing_positive_dir}",
        f"Missing negative dir: {report.missing_negative_dir}",
        f"Missing WRI CSV: {report.missing_wri_csv}",
        f"Solar plants in WRI: {report.solar_plant_count}",
        f"Positive files scanned: {report.positive_total_files}",
        f"Positive chips: {report.positive_count}",
        f"Negative chips: {report.negative_count}",
        f"Total chips: {report.total_count}",
        f"Positive bytes: {report.positive_bytes}",
        f"Negative bytes: {report.negative_bytes}",
        f"Total bytes: {report.total_bytes}",
        f"Duplicate filenames: {len(report.duplicate_filenames)}",
    ]
    if report.duplicate_filenames:
        lines.append("Duplicates:")
        lines.extend(f"  - {name}" for name in report.duplicate_filenames)

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
