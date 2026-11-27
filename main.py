"""CLI entry point for Hotel Revenue, Cancellation Leakage & Overbooking Risk Analyzer."""

import argparse
import sys

from data_loader import (
    DataValidationError,
    load_and_clean_bookings,
    resolve_safe_output_dir,
)
from metrics import (
    compute_channel_profitability,
    compute_monthly_financials,
    compute_overall_kpis,
)
from risk_engine import (
    analyze_lead_time_risk,
    calculate_overbooking_plan,
    flag_high_risk_segments,
)
from visualizer import (
    plot_channel_profitability,
    plot_lead_time_risk,
    plot_monthly_revenue_leakage,
    plot_overbooking_plan,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze hotel booking revenue, OTA commission impact, cancellation leakage, and safe overbooking limits."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the hotel bookings CSV file (e.g., data/sample_bookings.csv).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Relative output directory inside the project folder for charts (default: outputs).",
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
        help="Skip generating PNG charts and print the terminal report only.",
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
    chart_paths: list,
) -> None:
    print("=" * 68)
    print("HOTEL REVENUE & OVERBOOKING RISK REPORT")
    print("=" * 68)
    print(
        f"Data Cleaning : {clean_summary['raw_rows']} raw rows | "
        f"{clean_summary['dropped_anomalies']} anomalies dropped | "
        f"{clean_summary['valid_rows']} valid rows"
    )
    print(
        f"Bookings      : {kpis['total_bookings']} total | "
        f"{kpis['realized_bookings']} realized | "
        f"{kpis['canceled_bookings']} canceled ({kpis['cancel_rate'] * 100:.1f}%)"
    )
    print("-" * 68)
    print(f"Average Daily Rate (ADR)      : EUR {kpis['avg_adr']:.2f}")
    print(f"Gross RevPAR                  : EUR {kpis['revpar']:.2f}")
    print(f"Net RevPAR (Post-OTA)         : EUR {kpis['net_revpar']:.2f}")
    print(f"Realized Gross Revenue        : EUR {kpis['realized_gross_revenue']:,.2f}")
    print(f"OTA Commission Cost           : EUR {kpis['ota_commission_cost']:,.2f}")
    print(f"Realized Net Revenue          : EUR {kpis['realized_net_revenue']:,.2f}")
    print(f"Canceled Revenue Leakage      : EUR {kpis['canceled_revenue_leakage']:,.2f}")
    print("-" * 68)
    print("CHANNEL RISK & POLICY RECOMMENDATIONS:")
    for _, row in flagged_channels.iterrows():
        print(
            f"  - {row['market_segment']:<16} | Bookings: {int(row['bookings']):<5} | "
            f"Cancel: {row['cancel_rate'] * 100:5.1f}% | "
            f"Net ADR: EUR {row['net_adr']:6.2f} | {row['risk_action']}"
        )
    print("-" * 68)
    print("MONTHLY SAFE OVERBOOKING BUFFER:")
    for _, row in overbook_plan.iterrows():
        print(
            f"  - {row['year_month']} | Cancel Rate: {row['cancel_rate'] * 100:5.1f}% | "
            f"Buffer: +{int(row['recommended_overbook_rooms'])} rooms "
            f"(Target Limit: {int(row['target_booking_limit'])})"
        )
    if chart_paths:
        print("-" * 68)
        print("GENERATED CHARTS:")
        for path in chart_paths:
            print(f"  - {path}")
    print("=" * 68)


def main() -> int:
    parser = build_parser()
    try:
        args = parser.parse_args()
        validate_cli_args(args)

        df, clean_summary = load_and_clean_bookings(
            csv_path=args.input,
            hotel_filter=args.hotel,
            start_date=args.start_date,
            end_date=args.end_date,
        )

        kpis = compute_overall_kpis(df, total_rooms=args.rooms, ota_commission=args.ota_commission)
        monthly = compute_monthly_financials(df, ota_commission=args.ota_commission)
        channels = compute_channel_profitability(df, ota_commission=args.ota_commission)
        flagged_channels = flag_high_risk_segments(channels, cancel_threshold=args.cancel_threshold)
        lead_risk = analyze_lead_time_risk(df, cancel_threshold=args.cancel_threshold)
        overbook_plan = calculate_overbooking_plan(
            monthly, total_rooms=args.rooms, walk_cost=args.walk_cost
        )

        chart_paths = []
        if not args.no_charts:
            out_dir = resolve_safe_output_dir(args.output_dir)
            chart_paths.append(plot_monthly_revenue_leakage(monthly, out_dir))
            chart_paths.append(plot_lead_time_risk(lead_risk, args.cancel_threshold, out_dir))
            chart_paths.append(plot_channel_profitability(channels, out_dir))
            chart_paths.append(plot_overbooking_plan(overbook_plan, out_dir))

        print_report(clean_summary, kpis, flagged_channels, overbook_plan, chart_paths)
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