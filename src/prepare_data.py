"""Step 1: read the raw CSVs once and save them as typed parquet files in data/parquet/.

Every later step reads the parquet files, which load faster and keep column types
(dates stay dates) without re-parsing text. The load times are measured and saved to
reports/io_timing.json.
"""
import json
import time
from pathlib import Path

import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "parquet"
REPORTS = ROOT / "reports"

FILES = {
    "train_test": "train_test.csv",
    "validation": "validation.csv",
    "december": "december_chart_inputs.csv",
}


def best_of(read, repeats: int = 5) -> float:
    """Fastest of several timed reads, in milliseconds (least affected by background noise)."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        read()
        times.append(time.perf_counter() - start)
    return min(times) * 1000


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    for name, csv in FILES.items():
        frame = pl.read_csv(DATA / csv, try_parse_dates=True)
        frame.write_parquet(OUT / f"{name}.parquet")
        print(f"{csv}: {frame.height:,} rows x {frame.width} cols -> parquet/{name}.parquet")

    csv_path, parquet_path = DATA / "train_test.csv", OUT / "train_test.parquet"
    timing = {
        "file": "train_test (48,000 rows)",
        "csv_mb": csv_path.stat().st_size / 2**20,
        "parquet_mb": parquet_path.stat().st_size / 2**20,
        "pandas_read_csv_ms": best_of(lambda: pd.read_csv(csv_path, parse_dates=["date"])),
        "polars_read_csv_ms": best_of(lambda: pl.read_csv(csv_path, try_parse_dates=True)),
        "polars_read_parquet_ms": best_of(lambda: pl.read_parquet(parquet_path)),
    }
    (REPORTS / "io_timing.json").write_text(json.dumps(timing, indent=2))
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in timing.items()})


if __name__ == "__main__":
    main()
