"""Automated threshold & data-quality notification engine (integrates Project 2)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd


def generate_alerts(
    kpis: dict[str, Any],
    flagged_channels: pd.DataFrame,
    summary: dict[str, Any],
    cancel_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Produce structured operational & data-quality alerts from pipeline outputs."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    alerts: list[dict[str, Any]] = []

    # 1. Portfolio cancellation leakage alert
    if kpis["cancel_rate"] >= cancel_threshold:
        alerts.append(
            {
                "created_at": now,
                "severity": "CRITICAL",
                "category": "REVENUE_LEAKAGE",
                "title": f"Portfolio Cancellation Rate ({kpis['cancel_rate']*100:.1f}%) Exceeds {cancel_threshold*100:.0f}% Threshold",
                "message": (
                    f"Canceled bookings caused EUR {kpis['canceled_revenue_leakage']:,.2f} in unrealized gross revenue. "
                    "Tighten deposit policies on high-risk channels."
                ),
                "metric_value": round(kpis["cancel_rate"] * 100, 2),
            }
        )

    # 2. High-risk channel alerts
    high_risk = flagged_channels.loc[flagged_channels["risk_level"] == "HIGH"]
    for _, row in high_risk.iterrows():
        alerts.append(
            {
                "created_at": now,
                "severity": "WARNING",
                "category": "CHANNEL_RISK",
                "title": f"High-Risk Channel: {row['market_segment']} ({row['cancel_rate']*100:.1f}% Cancel)",
                "message": f"{row['risk_action']} | Net ADR: EUR {row['net_adr']:.2f} across {int(row['bookings']):,} bookings.",
                "metric_value": round(float(row["cancel_rate"]) * 100, 2),
            }
        )

    # 3. ADR Mean vs Median outlier distortion alert
    mean_vs_median_gap = kpis["avg_adr"] - kpis["median_adr"]
    if mean_vs_median_gap > 10.0:
        alerts.append(
            {
                "created_at": now,
                "severity": "INFO",
                "category": "DATA_QUALITY",
                "title": f"ADR Skew Detected: Mean (EUR {kpis['avg_adr']:.2f}) vs Median (EUR {kpis['median_adr']:.2f})",
                "message": "Extreme luxury/group rates pull mean ADR above median. Use median ADR for typical guest pricing benchmarks.",
                "metric_value": round(mean_vs_median_gap, 2),
            }
        )

    # 4. Quarantine audit alert
    if summary["quarantined_rows"] > 0:
        alerts.append(
            {
                "created_at": now,
                "severity": "INFO",
                "category": "PIPELINE_AUDIT",
                "title": f"{summary['quarantined_rows']:,} Raw Records Quarantined During Cleaning",
                "message": (
                    f"Quarantine breakdown: {summary['quarantine_breakdown']}. "
                    f"Remaining {summary['clean_rows_total']:,} verified rows saved to SQLite & Parquet."
                ),
                "metric_value": float(summary["quarantined_rows"]),
            }
        )

    return alerts
