"""Bonus 2: Separate Parquet selective-read script (column projection + row filtering).

Demonstrates reading ONLY the needed columns and rows from the cleaned Parquet file
created by the main pipeline, and benchmarks memory & load speed vs full CSV.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def query_parquet_selective(
    parquet_path: str | Path = "outputs/hotel_bookings_clean.parquet",
    csv_path: str | Path = "data/hotel_bookings.csv",
    hotel: str = "City Hotel",
    only_canceled: bool = True,
    min_lead_time: int = 30,
) -> dict:
    """Read only required columns and matching rows from Parquet via predicate pushdown."""
    pq_file = Path(parquet_path)
    if not pq_file.exists():
        raise FileNotFoundError(
            f"Parquet file not found at '{pq_file}'. Run 'python3 main.py --input data/hotel_bookings.csv' first."
        )

    needed_columns = [
        "hotel",
        "is_canceled",
        "arrival_date",
        "year_month",
        "market_segment",
        "lead_time",
        "adr",
        "gross_revenue",
    ]
    filters = [("hotel", "==", hotel), ("lead_time", ">=", min_lead_time)]
    if only_canceled:
        filters.append(("is_canceled", "==", 1))

    # 1. Selective Parquet read (column projection + row group/predicate filter)
    t0 = time.perf_counter()
    selective_df = pd.read_parquet(
        pq_file,
        columns=needed_columns,
        filters=filters,
        engine="pyarrow",
    )
    pq_ms = (time.perf_counter() - t0) * 1000.0
    pq_mem_mb = selective_df.memory_usage(deep=True).sum() / (1024 * 1024)

    # Parquet file schema metadata (total rows & columns in file without loading all data)
    meta = pq.read_metadata(pq_file)
    total_pq_rows = meta.num_rows
    total_pq_cols = meta.num_columns

    # 2. Baseline full CSV read for comparison (if CSV exists)
    csv_ms = None
    csv_mem_mb = None
    csv_file = Path(csv_path)
    if csv_file.exists():
        t1 = time.perf_counter()
        full_csv = pd.read_csv(csv_file, low_memory=False)
        csv_ms = (time.perf_counter() - t1) * 1000.0
        csv_mem_mb = full_csv.memory_usage(deep=True).sum() / (1024 * 1024)

    summary_by_segment = (
        selective_df.groupby("market_segment", as_index=False)
        .agg(
            bookings=("adr", "size"),
            median_adr=("adr", "median"),
            total_leakage=("gross_revenue", "sum"),
        )
        .sort_values("total_leakage", ascending=False)
        .to_dict(orient="records")
    )

    return {
        "parquet_path": str(pq_file),
        "total_parquet_rows": total_pq_rows,
        "total_parquet_cols": total_pq_cols,
        "selected_columns": needed_columns,
        "applied_filters": [list(f) for f in filters],
        "loaded_rows": int(len(selective_df)),
        "loaded_cols": int(len(selective_df.columns)),
        "parquet_read_ms": round(pq_ms, 2),
        "parquet_mem_mb": round(pq_mem_mb, 3),
        "full_csv_read_ms": round(csv_ms, 2) if csv_ms is not None else None,
        "full_csv_mem_mb": round(csv_mem_mb, 3) if csv_mem_mb is not None else None,
        "segment_summary": summary_by_segment,
        "sample_rows": selective_df.head(5).to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read only required columns and rows from cleaned Parquet file."
    )
    parser.add_argument("--parquet", default="outputs/hotel_bookings_clean.parquet")
    parser.add_argument("--csv", default="data/hotel_bookings.csv")
    parser.add_argument("--hotel", default="City Hotel")
    parser.add_argument("--min-lead-time", type=int, default=30)
    parser.add_argument("--include-realized", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = query_parquet_selective(
        parquet_path=args.parquet,
        csv_path=args.csv,
        hotel=args.hotel,
        only_canceled=not args.include_realized,
        min_lead_time=args.min_lead_time,
    )
    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("=" * 68)
    print("PARQUET SELECTIVE READ (COLUMN PROJECTION + ROW FILTER)")
    print("=" * 68)
    print(f"File             : {result['parquet_path']} ({result['total_parquet_rows']:,} rows x {result['total_parquet_cols']} cols)")
    print(f"Selected Columns : {result['selected_columns']} ({result['loaded_cols']} cols)")
    print(f"Row Filters      : {result['applied_filters']}")
    print(f"Loaded Subset    : {result['loaded_rows']:,} rows | {result['parquet_mem_mb']} MB | {result['parquet_read_ms']} ms")
    if result["full_csv_read_ms"] is not None:
        print(f"Full CSV Baseline: {result['full_csv_mem_mb']} MB | {result['full_csv_read_ms']} ms")
    print("-" * 68)
    for row in result["segment_summary"]:
        print(
            f"  {row['market_segment']:<16} | Rows: {int(row['bookings']):<6,} | "
            f"Median ADR: EUR {row['median_adr']:6.2f} | Leakage: EUR {row['total_leakage']:,.2f}"
        )
    print("=" * 68)


if __name__ == "__main__":
    main()
