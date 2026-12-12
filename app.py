"""FastAPI Web Dashboard & Bonus 1 Pipeline Explorer for COE203 Project 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from data_loader import PROJECT_ROOT, load_and_clean_bookings
from database import get_connection, save_pipeline_to_sqlite
from metrics import (
    compute_channel_profitability,
    compute_monthly_financials,
    compute_overall_kpis,
)
from notifications import generate_alerts
from parquet_query import query_parquet_selective
from risk_engine import (
    analyze_lead_time_risk,
    calculate_overbooking_plan,
    flag_high_risk_segments,
)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
STATIC_DIR = PROJECT_ROOT / "static"
DB_PATH = OUTPUTS_DIR / "hotel_analytics.db"
PARQUET_PATH = OUTPUTS_DIR / "hotel_bookings_clean.parquet"
CSV_PATH = PROJECT_ROOT / "data" / "hotel_bookings.csv"
TEMPLATE_PATH = PROJECT_ROOT / "templates" / "index.html"

app = FastAPI(title="COE203 Project 4 — Hotel Revenue & Data Cleaning Pipeline")

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _ensure_database_ready() -> None:
    """Run the pipeline automatically on first web request if SQLite DB is missing."""
    if DB_PATH.exists() and PARQUET_PATH.exists():
        return
    csv_source = CSV_PATH if CSV_PATH.exists() else (PROJECT_ROOT / "data" / "sample_bookings.csv")
    df, summary = load_and_clean_bookings(
        csv_path=csv_source,
        save_parquet_path=PARQUET_PATH,
    )
    kpis = compute_overall_kpis(df)
    monthly = compute_monthly_financials(df)
    channels = compute_channel_profitability(df)
    flagged = flag_high_risk_segments(channels)
    alerts = generate_alerts(kpis, flagged, summary)
    save_pipeline_to_sqlite(DB_PATH, summary["clean_df_unfiltered"], summary, alerts=alerts)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    _ensure_database_ready()
    if not TEMPLATE_PATH.exists():
        raise HTTPException(status_code=500, detail="templates/index.html not found.")
    return HTMLResponse(content=TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.get("/api/dashboard")
def get_dashboard_data(
    hotel: str | None = Query(default=None),
    rooms: int = Query(default=120, ge=1, le=5000),
    ota_commission: float = Query(default=0.18, ge=0.0, le=1.0),
    cancel_threshold: float = Query(default=0.35, ge=0.0, le=1.0),
    walk_cost: float = Query(default=150.0, ge=0.0),
) -> dict[str, Any]:
    _ensure_database_ready()
    with get_connection(DB_PATH) as conn:
        query = """
            SELECT b.*, h.hotel_name AS hotel
            FROM bookings_clean b
            JOIN hotels h ON b.hotel_id = h.hotel_id
        """
        params: list[Any] = []
        if hotel and hotel != "ALL":
            query += " WHERE h.hotel_name = ?"
            params.append(hotel)
        df = pd.read_sql_query(query, conn, params=params)

    if df.empty:
        raise HTTPException(status_code=404, detail="No bookings found for the selected filter.")

    kpis = compute_overall_kpis(df, total_rooms=rooms, ota_commission=ota_commission)
    monthly = compute_monthly_financials(df, ota_commission=ota_commission)
    channels = compute_channel_profitability(df, ota_commission=ota_commission)
    flagged_channels = flag_high_risk_segments(channels, cancel_threshold=cancel_threshold)
    lead_risk = analyze_lead_time_risk(df, cancel_threshold=cancel_threshold)
    overbook_plan = calculate_overbooking_plan(monthly, total_rooms=rooms, walk_cost=walk_cost)

    return {
        "kpis": kpis,
        "monthly": monthly.to_dict(orient="records"),
        "channels": flagged_channels.to_dict(orient="records"),
        "lead_risk": lead_risk.astype({"lead_time_bucket": str}).to_dict(orient="records"),
        "overbook_plan": overbook_plan.tail(12).to_dict(orient="records"),
    }


@app.get("/api/pipeline")
def get_pipeline_details() -> dict[str, Any]:
    """Return full pipeline metadata for Bonus 1 (Messy Data -> Cleaning Steps -> SQLite -> Parquet)."""
    _ensure_database_ready()
    with get_connection(DB_PATH) as conn:
        steps = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM cleaning_audit_log ORDER BY step_order ASC"
            ).fetchall()
        ]
        q_breakdown = [
            dict(r)
            for r in conn.execute(
                "SELECT reason, COUNT(*) AS cnt FROM quarantine_records GROUP BY reason ORDER BY cnt DESC"
            ).fetchall()
        ]
        q_samples = [
            dict(r)
            for r in conn.execute(
                "SELECT quarantine_id, raw_row_index, reason, hotel, arrival_date_raw, adr_raw, market_segment_raw "
                "FROM quarantine_records WHERE reason != 'exact_duplicate_replay' LIMIT 25"
            ).fetchall()
        ]
        table_counts = {
            "hotels": conn.execute("SELECT COUNT(*) FROM hotels").fetchone()[0],
            "market_segments": conn.execute("SELECT COUNT(*) FROM market_segments").fetchone()[0],
            "bookings_clean": conn.execute("SELECT COUNT(*) FROM bookings_clean").fetchone()[0],
            "quarantine_records": conn.execute("SELECT COUNT(*) FROM quarantine_records").fetchone()[0],
            "cleaning_audit_log": conn.execute("SELECT COUNT(*) FROM cleaning_audit_log").fetchone()[0],
            "alerts_notifications": conn.execute("SELECT COUNT(*) FROM alerts_notifications").fetchone()[0],
        }
        review_samples = [
            dict(r)
            for r in conn.execute(
                "SELECT b.booking_id, h.hotel_name AS hotel, b.arrival_date, b.market_segment, b.adr, "
                "b.adr_outlier_flag, b.zero_adr_review_flag, b.checkout_date_mismatch_flag "
                "FROM bookings_clean b JOIN hotels h ON b.hotel_id = h.hotel_id "
                "WHERE b.review_flag = 1 LIMIT 20"
            ).fetchall()
        ]

    raw_sample = []
    if CSV_PATH.exists():
        raw_df = pd.read_csv(CSV_PATH, nrows=8, dtype=str, keep_default_na=False)
        raw_sample = raw_df[
            [
                "hotel",
                "is_canceled",
                "lead_time",
                "arrival_date_year",
                "arrival_date_month",
                "arrival_date_day_of_month",
                "adults",
                "children",
                "meal",
                "country",
                "market_segment",
                "agent",
                "adr",
            ]
        ].to_dict(orient="records")

    parquet_benchmark = query_parquet_selective(
        parquet_path=PARQUET_PATH,
        csv_path=CSV_PATH,
        hotel="City Hotel",
        only_canceled=True,
        min_lead_time=30,
    )

    return {
        "steps": steps,
        "table_counts": table_counts,
        "quarantine_breakdown": q_breakdown,
        "quarantine_samples": q_samples,
        "review_samples": review_samples,
        "raw_sample": raw_sample,
        "parquet_benchmark": parquet_benchmark,
    }


@app.get("/api/alerts")
def get_alerts() -> list[dict[str, Any]]:
    _ensure_database_ready()
    with get_connection(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT * FROM alerts_notifications ORDER BY alert_id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/alerts/{alert_id}/ack")
def acknowledge_alert(alert_id: int) -> dict[str, Any]:
    _ensure_database_ready()
    with get_connection(DB_PATH) as conn:
        cur = conn.execute(
            "UPDATE alerts_notifications SET is_acknowledged = 1 WHERE alert_id = ?",
            (alert_id,),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Alert not found.")
    return {"status": "acknowledged", "alert_id": alert_id}
