"""High-resolution Seaborn & Matplotlib analytics charts (COE203 Week 12 standards)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def plot_monthly_revenue_leakage(monthly_df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot monthly realized net revenue vs OTA commission vs cancellation leakage."""
    out_path = output_dir / "monthly_revenue_leakage.png"
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)

    x = np.arange(len(monthly_df))
    labels = monthly_df["year_month"].tolist()
    if len(labels) > 14:
        step = max(1, len(labels) // 12)
        tick_idx = x[::step]
        tick_labels = [labels[i] for i in tick_idx]
    else:
        tick_idx = x
        tick_labels = labels

    ax.bar(x, monthly_df["realized_net"] / 1e3, label="Realized Net Revenue", color="#10b981", alpha=0.9)
    ax.bar(
        x,
        monthly_df["ota_cost"] / 1e3,
        bottom=monthly_df["realized_net"] / 1e3,
        label="OTA Commission Cost",
        color="#f59e0b",
        alpha=0.85,
    )
    ax.plot(
        x,
        monthly_df["canceled_leakage"] / 1e3,
        color="#ef4444",
        marker="o",
        linewidth=2.2,
        label="Canceled Revenue Leakage",
    )

    ax.set_title("Monthly Realized Net Revenue, OTA Cost & Cancellation Leakage", fontweight="bold", pad=12)
    ax.set_ylabel("EUR (Thousands)")
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_labels, rotation=35, ha="right")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_lead_time_risk(
    lead_risk_df: pd.DataFrame,
    cancel_threshold: float,
    output_dir: Path,
) -> Path:
    """Horizontal bar chart of cancellation rate by lead-time bucket with n/N denominators."""
    out_path = output_dir / "lead_time_risk.png"
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)

    buckets = lead_risk_df["lead_time_bucket"].astype(str).tolist()
    rates_pct = (lead_risk_df["cancel_rate"] * 100).tolist()
    colors = ["#ef4444" if r >= cancel_threshold * 100 else "#3b82f6" for r in rates_pct]

    bars = ax.barh(buckets, rates_pct, color=colors, edgecolor="none", height=0.6)
    ax.axvline(
        cancel_threshold * 100,
        color="#111827",
        linestyle="--",
        linewidth=1.5,
        label=f"Risk Threshold ({cancel_threshold * 100:.0f}%)",
    )

    for bar, (_, row) in zip(bars, lead_risk_df.iterrows()):
        pct = row["cancel_rate"] * 100
        num = int(row["canceled_bookings"])
        den = int(row["bookings"])
        ax.text(
            pct + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}% ({num:,}/{den:,})",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlim(0, max(rates_pct + [cancel_threshold * 100]) + 22)
    ax.set_xlabel("Cancellation Rate (%)")
    ax.set_title("Cancellation Risk by Booking Lead-Time Window (with Denominators)", fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_channel_profitability(channels_df: pd.DataFrame, output_dir: Path) -> Path:
    """Compare Gross ADR vs Net ADR (Post-OTA) across market segments."""
    out_path = output_dir / "channel_profitability.png"
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)

    df_plot = channels_df.sort_values("realized_net", ascending=True)
    y = np.arange(len(df_plot))
    h = 0.36

    ax.barh(y + h / 2, df_plot["gross_adr"], height=h, label="Mean Gross ADR (EUR)", color="#6366f1")
    ax.barh(y - h / 2, df_plot["net_adr"], height=h, label="Realized Net ADR Post-OTA (EUR)", color="#14b8a6")

    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["market_segment"])
    ax.set_xlabel("Average Daily Rate (EUR)")
    ax.set_title("Channel Profitability: Gross ADR vs Realized Net ADR (Post-OTA)", fontweight="bold", pad=12)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_overbooking_plan(overbook_df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot monthly recommended safe overbooking buffer rooms."""
    out_path = output_dir / "overbooking_plan.png"
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=150)

    x = np.arange(len(overbook_df))
    labels = overbook_df["year_month"].tolist()
    if len(labels) > 14:
        step = max(1, len(labels) // 12)
        tick_idx = x[::step]
        tick_labels = [labels[i] for i in tick_idx]
    else:
        tick_idx = x
        tick_labels = labels

    ax.bar(x, overbook_df["recommended_overbook_rooms"], color="#0ea5e9", alpha=0.9, label="Safe Overbook Buffer (+Rooms)")
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_labels, rotation=35, ha="right")
    ax.set_ylabel("Recommended Extra Rooms")
    ax.set_title("Monthly Conservative Overbooking Buffer (Binomial Std & Walk-Cost Adjusted)", fontweight="bold", pad=12)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_lead_time_vs_adr_hexbin(df: pd.DataFrame, output_dir: Path) -> Path:
    """Hexbin density plot (Week 12: preferred over scatter for 5,000+ dense points)."""
    out_path = output_dir / "lead_time_adr_hexbin.png"
    sub = df.loc[(df["adr"] > 0) & (df["adr"] <= 500)]
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)

    hb = ax.hexbin(
        sub["lead_time"],
        sub["adr"],
        gridsize=35,
        cmap="YlGnBu",
        mincnt=1,
        bins="log",
    )
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("log10(Booking Count)")
    ax.set_xlabel("Lead Time (Days Before Arrival)")
    ax.set_ylabel("Average Daily Rate (EUR, capped <= 500 for density)")
    ax.set_title(
        f"Hexbin Density: Lead Time vs ADR ({len(sub):,} Bookings — Reveals Overplotting Clusters)",
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_adr_outlier_sensitivity(df: pd.DataFrame, output_dir: Path) -> Path:
    """Compare Mean vs Median ADR with and without extreme outliers (>1,000 EUR)."""
    out_path = output_dir / "adr_mean_vs_median.png"
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=150)

    realized = df.loc[df["is_canceled"] == 0]
    if realized.empty:
        realized = df
    no_out = realized.loc[realized["adr"] <= 1000]

    stats = pd.DataFrame(
        {
            "Metric": [
                "Mean ADR (All Realized)",
                "Mean ADR (<= 1,000 EUR)",
                "Median ADR (All Realized)",
            ],
            "EUR": [
                realized["adr"].mean(),
                no_out["adr"].mean() if not no_out.empty else realized["adr"].mean(),
                realized["adr"].median(),
            ],
        }
    )
    colors = ["#ef4444", "#f59e0b", "#10b981"]
    bars = ax.barh(stats["Metric"], stats["EUR"], color=colors, height=0.5)
    for bar, val in zip(bars, stats["EUR"]):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"EUR {val:.2f}", va="center", fontweight="bold")

    ax.set_xlim(0, max(stats["EUR"]) * 1.22)
    ax.set_xlabel("EUR per Night")
    ax.set_title("Outlier Sensitivity: Why Median ADR Protects Against Single-Row Skew", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
