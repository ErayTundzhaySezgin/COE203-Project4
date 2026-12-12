"""Vectorized channel risk detection, lead-time bucketing, and overbooking buffer engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

LEAD_BUCKET_ORDER = ["0-7d", "8-30d", "31-90d", "91-180d", "180d+"]


def flag_high_risk_segments(
    channels_df: pd.DataFrame,
    cancel_threshold: float = 0.35,
) -> pd.DataFrame:
    """Flag segments above cancel_threshold with vectorized policy recommendations."""
    flagged = channels_df.copy()
    high = flagged["cancel_rate"] >= cancel_threshold
    medium = (flagged["cancel_rate"] >= cancel_threshold * 0.6) & ~high

    flagged["risk_level"] = np.select(
        [high, medium],
        ["HIGH", "MODERATE"],
        default="LOW",
    )
    flagged["risk_action"] = np.select(
        [high, medium],
        [
            "HIGH RISK: Require non-refundable deposit or 48h pre-auth",
            "WATCH: Tighten cancellation window to 7 days",
        ],
        default="HEALTHY: Maintain standard flexible policy",
    )
    return flagged.sort_values("cancel_rate", ascending=False).reset_index(drop=True)


def analyze_lead_time_risk(
    df: pd.DataFrame,
    cancel_threshold: float = 0.35,
) -> pd.DataFrame:
    """Analyze cancellation rates and revenue leakage across lead-time windows."""
    work = df.copy()
    work["canceled_leakage"] = np.where(work["is_canceled"] == 1, work["gross_revenue"], 0.0)

    grouped = (
        work.groupby("lead_time_bucket", as_index=False, observed=False)
        .agg(
            bookings=("is_canceled", "size"),
            canceled_bookings=("is_canceled", "sum"),
            avg_adr=("adr", "mean"),
            canceled_leakage=("canceled_leakage", "sum"),
        )
    )
    grouped["lead_time_bucket"] = pd.Categorical(
        grouped["lead_time_bucket"],
        categories=LEAD_BUCKET_ORDER,
        ordered=True,
    )
    grouped = grouped.sort_values("lead_time_bucket").reset_index(drop=True)
    grouped["cancel_rate"] = grouped["canceled_bookings"] / grouped["bookings"].replace(0, np.nan)
    grouped["cancel_rate"] = grouped["cancel_rate"].fillna(0.0)
    grouped["is_high_risk"] = grouped["cancel_rate"] >= cancel_threshold
    return grouped


def calculate_overbooking_plan(
    monthly_df: pd.DataFrame,
    total_rooms: int = 120,
    walk_cost: float = 150.0,
) -> pd.DataFrame:
    """Compute conservative monthly overbooking buffers using binomial std & ADR/walk ratio."""
    plan = monthly_df.copy()
    p = plan["cancel_rate"].clip(0.0, 0.99)
    n = float(total_rooms)

    expected_cancels = n * p
    binomial_std = np.sqrt(n * p * (1.0 - p))
    conservative_buffer = np.maximum(0.0, expected_cancels - binomial_std)

    # Scale by ADR-to-walk-cost ratio (capped at 1.0) and cap total buffer at 15% of capacity
    denom = np.maximum(walk_cost, 1.0)
    cost_ratio = np.minimum(1.0, plan["mean_adr"] / denom)
    raw_rooms = np.floor(conservative_buffer * cost_ratio)
    max_cap = int(np.floor(total_rooms * 0.15))

    plan["recommended_overbook_rooms"] = np.clip(raw_rooms, 0, max_cap).astype(int)
    plan["target_booking_limit"] = total_rooms + plan["recommended_overbook_rooms"]
    return plan
