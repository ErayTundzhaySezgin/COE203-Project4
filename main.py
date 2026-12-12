"""End-to-end pipeline & CLI/Web entry point for Hotel Revenue, Cancellation & Overbooking Analyzer."""

import argparse
import sys

from data_loader import (
    DataValidationError,
    load_and_clean_bookings,
    resolve_safe_output_dir,
)
from database import save_pipeline_to_sqlite
from metrics import (
    compute_channel_profitability,
    compute_monthly_financials,
    compute_overall_kpis,
)
from notifications import generate_alerts
from risk_engine import (
    analyze_lead_time_risk,
    calculate_overbooking_plan,
    flag_high_risk_segments,
)
from visualizer import (
    plot_adr_outlier_sensitivity,
    plot_channel_profitability,
    plot_lead_time_risk,
    plot_lead_time_vs_adr_hexbin,
    plot_monthly_revenue_leakage,
    plot_overbooking_plan,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full COE203 Project 4 pipeline: Clean -> SQLite STRICT -> Parquet -> Visual Web Dashboard."
    )
    parser.add_argument(
        "--input",
        default="data/hotel_bookings.csv",
        help="Path to the messy hotel bookings CSV file (default: data/hotel_bookings.csv).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Relative output directory inside the project folder (default: outputs).",
    )
    parser.add_argument(
        "--db-path",
        default="outputs/hotel_analytics.db",
        help="SQLite STRICT database output path (default: outputs/hotel_analytics.db).",
    )
    parser.add_argument(
        "--parquet-path",
        default="outputs/hotel_bookings_clean.parquet",
        help="Cleaned Parquet output path for Bonus 2 (default: outputs/hotel_bookings_clean.parquet).",
    )
    parser.add_argument(
        "--hotel",
        default=None,
        help="Optional hotel filter (e.g., 'City Hotel' or 'Resort Hotel').",
    )
    parser.add_argument(
        "--rooms",
        type=int,
        default=120,
        help="Total available rooms in the hotel (must be > 0, default: 120).",
    )
    parser.add_argument(
        "--ota-commission",
        type=float,
        default=0.18,
        help="OTA commission rate as a decimal between 0 and 1 (default: 0.18).",
    )
    parser.add_argument(
        "--cancel-threshold",
        type=float,
        default=0.35,
        help="Cancellation rate threshold (0 to 1) to flag high-risk segments (default: 0.35).",
    )
    parser.add_argument(
        "--walk-cost",
        type=float,
        default=150.0,
        help="Estimated cost (EUR) of walking an overbooked guest (must be >= 0, default: 150.0).",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Optional start arrival date filter (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Optional end arrival date filter (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip generating PNG charts.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Launch the interactive Web Dashboard & Pipeline Explorer after running the pipeline.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Web dashboard port when --serve is enabled (default: 8000).",
    )
    return parser


def validate_cli_args(args: argparse.Namespace) -> None:
    if args.rooms <= 0:
        raise DataValidationError("--rooms must be a positive integer.")
    if not (0.0 <= args.ota_commission <= 1.0):
        raise DataValidationError("--ota-commission must be between 0.0 and 1.0.")
    if not (0.0 <= args.cancel_threshold <= 1.0):
        raise DataValidationError("--cancel-threshold must be between 0.0 and 1.0.")
    if args.walk_cost < 0:
        raise DataValidationError("--walk-cost cannot be negative.")


def print_report(
    clean_summary: dict,
    kpis: dict,
    flagged_channels,
    overbook_plan,
    db_counts: dict,
    chart_paths: list,
) -> None:
    print("=" * 72)
    print("COE203 PROJECT 4: HOTEL REVENUE, CLEANING & OVERBOOKING PIPELINE")
    print("=" * 72)
    print(
        f"Data Cleaning : {clean_summary['raw_rows']:,} raw rows | "
        f"{clean_summary['quarantined_rows']:,} quarantined | "
        f"{clean_summary['valid_rows']:,} clean rows (17 vectorized steps)"
    )
    print(
        f"SQLite STRICT : {db_counts['bookings_clean']:,} clean | "
        f"{db_counts['quarantine_records']:,} quarantine | "
        f"{db_counts['cleaning_audit_log']} audit steps | "
        f"{db_counts['alerts_notifications']} alerts"
    )
    if clean_summary.get("parquet_info"):
        pq = clean_summary["parquet_info"]
        print(
            f"Parquet Export: {pq['parquet_path']} ({pq['parquet_rows']:,} rows, {pq['parquet_size_mb']} MB)"
        )
    print(
        f"Bookings      : {kpis['total_bookings']:,} total | "
        f"{kpis['realized_bookings']:,} realized | "
        f"{kpis['canceled_bookings']:,} canceled ({kpis['cancel_rate'] * 100:.1f}%)"
    )
    print("-" * 72)
    print(f"Mean ADR vs Median ADR        : EUR {kpis['avg_adr']:.2f} vs EUR {kpis['median_adr']:.2f}")
    print(f"Gross RevPAR                  : EUR {kpis['revpar']:.2f}")
    print(f"Net RevPAR (Post-OTA)         : EUR {kpis['net_revpar']:.2f}")
    print(f"Realized Gross Revenue        : EUR {kpis['realized_gross_revenue']:,.2f}")
    print(f"OTA Commission Cost           : EUR {kpis['ota_commission_cost']:,.2f}")
    print(f"Realized Net Revenue          : EUR {kpis['realized_net_revenue']:,.2f}")
    print(f"Canceled Revenue Leakage      : EUR {kpis['canceled_revenue_leakage']:,.2f}")
    print("-" * 72)
    print("CHANNEL RISK & POLICY RECOMMENDATIONS:")
    for _, row in flagged_channels.iterrows():
        print(
            f"  - {row['market_segment']:<16} | Bookings: {int(row['bookings']):<6,} | "
            f"Cancel: {row['cancel_rate'] * 100:5.1f}% | "
            f"Net ADR: EUR {row['net_adr']:6.2f} | {row['risk_action']}"
        )
    print("-" * 72)
    print("MONTHLY SAFE OVERBOOKING BUFFER (LATEST 6 MONTHS):")
    for _, row in overbook_plan.tail(6).iterrows():
        print(
            f"  - {row['year_month']} | Cancel Rate: {row['cancel_rate'] * 100:5.1f}% | "
            f"Buffer: +{int(row['recommended_overbook_rooms'])} rooms "
            f"(Target Limit: {int(row['target_booking_limit'])})"
        )
    if chart_paths:
        print("-" * 72)
        print("GENERATED CHARTS:")
        for path in chart_paths:
            print(f"  - {path}")
    print("=" * 72)


def main() -> int:
    parser = build_parser()
    try:
        args = parser.parse_args()
        validate_cli_args(args)

        out_dir = resolve_safe_output_dir(args.output_dir)
        resolve_safe_output_dir(args.db_path if "/" not in args.db_path else str(args.db_path).rsplit("/", 1)[0])
        resolve_safe_output_dir(args.parquet_path if "/" not in args.parquet_path else str(args.parquet_path).rsplit("/", 1)[0])

        df, clean_summary = load_and_clean_bookings(
            csv_path=args.input,
            hotel_filter=args.hotel,
            start_date=args.start_date,
            end_date=args.end_date,
            ota_commission=args.ota_commission,
            save_parquet_path=args.parquet_path,
        )

        kpis = compute_overall_kpis(df, total_rooms=args.rooms, ota_commission=args.ota_commission)
        monthly = compute_monthly_financials(df, ota_commission=args.ota_commission)
        channels = compute_channel_profitability(df, ota_commission=args.ota_commission)
        flagged_channels = flag_high_risk_segments(channels, cancel_threshold=args.cancel_threshold)
        lead_risk = analyze_lead_time_risk(df, cancel_threshold=args.cancel_threshold)
        overbook_plan = calculate_overbooking_plan(
            monthly, total_rooms=args.rooms, walk_cost=args.walk_cost
        )

        alerts = generate_alerts(kpis, flagged_channels, clean_summary, cancel_threshold=args.cancel_threshold)
        db_counts = save_pipeline_to_sqlite(
            db_path=args.db_path,
            clean_df=clean_summary["clean_df_unfiltered"],
            summary=clean_summary,
            total_rooms=args.rooms,
            alerts=alerts,
        )

        chart_paths = []
        if not args.no_charts:
            chart_paths.append(plot_monthly_revenue_leakage(monthly, out_dir))
            chart_paths.append(plot_lead_time_risk(lead_risk, args.cancel_threshold, out_dir))
            chart_paths.append(plot_channel_profitability(channels, out_dir))
            chart_paths.append(plot_overbooking_plan(overbook_plan, out_dir))
            chart_paths.append(plot_lead_time_vs_adr_hexbin(df, out_dir))
            chart_paths.append(plot_adr_outlier_sensitivity(df, out_dir))

        print_report(clean_summary, kpis, flagged_channels, overbook_plan, db_counts, chart_paths)

        if args.serve:
            import uvicorn
            from app import app
            print(f"\nLaunching Web Dashboard at http://127.0.0.1:{args.port} ...")
            uvicorn.run(app, host="127.0.0.1", port=args.port)

        return 0

    except KeyboardInterrupt:
        print("\nOperation cancelled by user (Ctrl+C).", file=sys.stderr)
        return 130
    except DataValidationError as exc:
        print(f"Input Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())