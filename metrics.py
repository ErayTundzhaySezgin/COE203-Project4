"""Vectorized financial KPIs, monthly trends, and channel profitability metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_overall_kpis(
    df: pd.DataFrame,
    total_rooms: int = 120,
    ota_commission: float = 0.18,
) -> dict:
    """Compute portfolio-level revenue, RevPAR, ADR (mean vs median), and leakage KPIs."""
    total_bookings = int(len(df))
    realized = df.loc[df["is_canceled"] == 0]
    canceled = df.loc[df["is_canceled"] == 1]

    realized_bookings = int(len(realized))
    canceled_bookings = int(len(canceled))
    cancel_rate = float(canceled_bookings / total_bookings) if total_bookings else 0.0

    # Mean vs Median ADR sensitivity (Week 12 outlier principle)
    avg_adr = float(realized["adr"].mean()) if realized_bookings else 0.0
    median_adr = float(realized["adr"].median()) if realized_bookings else 0.0
    avg_adr_no_outliers = (
        float(realized.loc[realized["adr_outlier_flag"] == 0, "adr"].mean())
        if "adr_outlier_flag" in realized.columns and (realized["adr_outlier_flag"] == 0).any()
        else avg_adr
    )

    realized_gross = float(realized["gross_revenue"].sum())
    is_ota = realized["market_segment"].isin(["Online TA", "Offline TA/TO"])
    ota_cost = float((realized.loc[is_ota, "gross_revenue"] * ota_commission).sum())
    realized_net = realized_gross - ota_cost
    canceled_leakage = float(canceled["gross_revenue"].sum())

    # Available room nights across distinct months in dataset
    n_months = max(1, int(df["year_month"].nunique()))
    available_room_nights = total_rooms * 30 * n_months
    revpar = realized_gross / available_room_nights
    net_revpar = realized_net / available_room_nights

    return {
        "total_bookings": total_bookings,
        "realized_bookings": realized_bookings,
        "canceled_bookings": canceled_bookings,
        "cancel_rate": cancel_rate,
        "avg_adr": round(avg_adr, 2),
        "median_adr": round(median_adr, 2),
        "avg_adr_no_outliers": round(avg_adr_no_outliers, 2),
        "revpar": round(revpar, 2),
        "net_revpar": round(net_revpar, 2),
        "realized_gross_revenue": round(realized_gross, 2),
        "ota_commission_cost": round(ota_cost, 2),
        "realized_net_revenue": round(realized_net, 2),
        "canceled_revenue_leakage": round(canceled_leakage, 2),
        "total_room_nights_realized": int(realized["total_nights"].sum()),
    }


def compute_monthly_financials(
    df: pd.DataFrame,
    ota_commission: float = 0.18,
) -> pd.DataFrame:
    """Aggregate monthly realized revenue, OTA commission, cancellation leakage, and counts."""
    work = df.copy()
    is_realized = work["is_canceled"] == 0
    is_ota = work["market_segment"].isin(["Online TA", "Offline TA/TO"])

    work["realized_gross"] = np.where(is_realized, work["gross_revenue"], 0.0)
    work["ota_cost"] = np.where(is_realized & is_ota, work["gross_revenue"] * ota_commission, 0.0)
    work["realized_net"] = work["realized_gross"] - work["ota_cost"]
    work["canceled_leakage"] = np.where(~is_realized, work["gross_revenue"], 0.0)
    work["realized_count"] = is_realized.astype(int)
    work["canceled_count"] = (~is_realized).astype(int)

    monthly = (
        work.groupby("year_month", as_index=False)
        .agg(
            bookings=("is_canceled", "size"),
            realized_bookings=("realized_count", "sum"),
            canceled_bookings=("canceled_count", "sum"),
            realized_gross=("realized_gross", "sum"),
            ota_cost=("ota_cost", "sum"),
            realized_net=("realized_net", "sum"),
            canceled_leakage=("canceled_leakage", "sum"),
            mean_adr=("adr", "mean"),
            median_adr=("adr", "median"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    monthly["cancel_rate"] = monthly["canceled_bookings"] / monthly["bookings"]
    return monthly


def compute_channel_profitability(
    df: pd.DataFrame,
    ota_commission: float = 0.18,
) -> pd.DataFrame:
    """Compute Gross ADR, Net ADR, cancellation rate, and net revenue per market segment."""
    work = df.copy()
    is_realized = work["is_canceled"] == 0
    is_ota = work["market_segment"].isin(["Online TA", "Offline TA/TO"])

    work["realized_gross"] = np.where(is_realized, work["gross_revenue"], 0.0)
    work["ota_cost"] = np.where(is_realized & is_ota, work["gross_revenue"] * ota_commission, 0.0)
    work["realized_net"] = work["realized_gross"] - work["ota_cost"]
    work["realized_nights"] = np.where(is_realized, work["total_nights"], 0)
    work["canceled_leakage"] = np.where(~is_realized, work["gross_revenue"], 0.0)

    channels = (
        work.groupby("market_segment", as_index=False)
        .agg(
            bookings=("is_canceled", "size"),
            canceled_bookings=("is_canceled", "sum"),
            realized_gross=("realized_gross", "sum"),
            ota_cost=("ota_cost", "sum"),
            realized_net=("realized_net", "sum"),
            realized_nights=("realized_nights", "sum"),
            canceled_leakage=("canceled_leakage", "sum"),
            gross_adr=("adr", "mean"),
            median_adr=("adr", "median"),
        )
        .sort_values("realized_net", ascending=False)
        .reset_index(drop=True)
    )
    channels["cancel_rate"] = channels["canceled_bookings"] / channels["bookings"]
    channels["net_adr"] = np.where(
        channels["realized_nights"] > 0,
        channels["realized_net"] / channels["realized_nights"],
        0.0,
    )
    return channels
