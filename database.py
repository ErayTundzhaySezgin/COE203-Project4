"""SQLite STRICT relational database persistence layer (COE203 Week 9 standards)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from data_loader import MARKET_SEGMENT_LOOKUP


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """Create normalized STRICT tables with foreign keys and check constraints."""
    conn.executescript(
        """
        DROP TABLE IF EXISTS alerts_notifications;
        DROP TABLE IF EXISTS bookings_clean;
        DROP TABLE IF EXISTS quarantine_records;
        DROP TABLE IF EXISTS cleaning_audit_log;
        DROP TABLE IF EXISTS market_segments;
        DROP TABLE IF EXISTS hotels;

        CREATE TABLE hotels (
            hotel_id INTEGER PRIMARY KEY AUTOINCREMENT,
            hotel_name TEXT NOT NULL UNIQUE,
            total_rooms INTEGER NOT NULL CHECK (total_rooms > 0)
        ) STRICT;

        CREATE TABLE market_segments (
            segment_name TEXT PRIMARY KEY,
            channel_group TEXT NOT NULL,
            default_commission REAL NOT NULL CHECK (default_commission >= 0.0 AND default_commission <= 1.0)
        ) STRICT;

        CREATE TABLE bookings_clean (
            booking_id INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_row_index INTEGER NOT NULL,
            hotel_id INTEGER NOT NULL REFERENCES hotels(hotel_id),
            is_canceled INTEGER NOT NULL CHECK (is_canceled IN (0, 1)),
            lead_time INTEGER NOT NULL CHECK (lead_time >= 0),
            lead_time_bucket TEXT NOT NULL,
            arrival_date TEXT NOT NULL,
            year_month TEXT NOT NULL,
            arrival_week_iso INTEGER NOT NULL,
            total_nights INTEGER NOT NULL CHECK (total_nights > 0),
            adults INTEGER NOT NULL,
            children INTEGER NOT NULL,
            babies INTEGER NOT NULL,
            total_guests INTEGER NOT NULL CHECK (total_guests > 0),
            meal TEXT NOT NULL,
            country TEXT,
            market_segment TEXT NOT NULL REFERENCES market_segments(segment_name),
            distribution_channel TEXT NOT NULL,
            adr REAL NOT NULL CHECK (adr >= 0.0),
            gross_revenue REAL NOT NULL,
            ota_commission_eur REAL NOT NULL,
            net_revenue REAL NOT NULL,
            reservation_status TEXT NOT NULL,
            reservation_status_date TEXT NOT NULL,
            adr_outlier_flag INTEGER NOT NULL CHECK (adr_outlier_flag IN (0, 1)),
            zero_adr_review_flag INTEGER NOT NULL CHECK (zero_adr_review_flag IN (0, 1)),
            checkout_date_mismatch_flag INTEGER NOT NULL CHECK (checkout_date_mismatch_flag IN (0, 1)),
            review_flag INTEGER NOT NULL CHECK (review_flag IN (0, 1))
        ) STRICT;

        CREATE INDEX idx_bookings_year_month ON bookings_clean(year_month);
        CREATE INDEX idx_bookings_segment ON bookings_clean(market_segment);
        CREATE INDEX idx_bookings_hotel ON bookings_clean(hotel_id);

        CREATE TABLE quarantine_records (
            quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_row_index INTEGER NOT NULL,
            reason TEXT NOT NULL,
            hotel TEXT,
            arrival_date_raw TEXT,
            adr_raw TEXT,
            market_segment_raw TEXT,
            raw_payload_json TEXT NOT NULL
        ) STRICT;

        CREATE TABLE cleaning_audit_log (
            step_order INTEGER PRIMARY KEY,
            step_name TEXT NOT NULL,
            problem TEXT NOT NULL,
            impact TEXT NOT NULL,
            fix_applied TEXT NOT NULL,
            rows_before INTEGER NOT NULL,
            rows_after INTEGER NOT NULL,
            rows_affected INTEGER NOT NULL,
            code_snippet TEXT NOT NULL,
            nuance_note TEXT NOT NULL
        ) STRICT;

        CREATE TABLE alerts_notifications (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            severity TEXT NOT NULL CHECK (severity IN ('CRITICAL', 'WARNING', 'INFO')),
            category TEXT NOT NULL,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            metric_value REAL,
            is_acknowledged INTEGER NOT NULL DEFAULT 0 CHECK (is_acknowledged IN (0, 1))
        ) STRICT;
        """
    )


def save_pipeline_to_sqlite(
    db_path: str | Path,
    clean_df: pd.DataFrame,
    summary: dict[str, Any],
    total_rooms: int = 120,
    alerts: list[dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Persist normalized lookup tables, clean bookings, quarantine, audit log, and alerts."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(db_file) as conn:
        init_schema(conn)

        # 1. Insert hotels
        hotel_names = sorted(clean_df["hotel"].dropna().unique().tolist())
        conn.executemany(
            "INSERT INTO hotels (hotel_name, total_rooms) VALUES (?, ?)",
            [(name, total_rooms) for name in hotel_names],
        )
        hotel_map = {
            row["hotel_name"]: row["hotel_id"]
            for row in conn.execute("SELECT hotel_id, hotel_name FROM hotels").fetchall()
        }

        # 2. Insert market_segments
        seg_rows = list(
            MARKET_SEGMENT_LOOKUP[["market_segment", "channel_group", "default_commission"]]
            .itertuples(index=False, name=None)
        )
        conn.executemany(
            "INSERT INTO market_segments (segment_name, channel_group, default_commission) VALUES (?, ?, ?)",
            seg_rows,
        )

        # 3. Bulk insert clean bookings inside transaction
        work = clean_df.copy()
        work["hotel_id"] = work["hotel"].map(hotel_map).astype(int)
        # Convert pandas NA in country to None for SQLite NULL
        country_vals = work["country"].astype(object).where(work["country"].notna(), None)

        booking_cols = [
            "raw_row_index",
            "hotel_id",
            "is_canceled",
            "lead_time",
            "lead_time_bucket",
            "arrival_date",
            "year_month",
            "arrival_week_iso",
            "total_nights",
            "adults",
            "children",
            "babies",
            "total_guests",
            "meal",
        ]
        records = list(
            zip(
                work["raw_row_index"].astype(int),
                work["hotel_id"].astype(int),
                work["is_canceled"].astype(int),
                work["lead_time"].astype(int),
                work["lead_time_bucket"].astype(str),
                work["arrival_date"].astype(str),
                work["year_month"].astype(str),
                work["arrival_week_iso"].astype(int),
                work["total_nights"].astype(int),
                work["adults"].astype(int),
                work["children"].astype(int),
                work["babies"].astype(int),
                work["total_guests"].astype(int),
                work["meal"].astype(str),
                country_vals,
                work["market_segment"].astype(str),
                work["distribution_channel"].astype(str),
                work["adr"].astype(float),
                work["gross_revenue"].astype(float),
                work["ota_commission_eur"].astype(float),
                work["net_revenue"].astype(float),
                work["reservation_status"].astype(str),
                work["reservation_status_date_iso"].astype(str),
                work["adr_outlier_flag"].astype(int),
                work["zero_adr_review_flag"].astype(int),
                work["checkout_date_mismatch_flag"].astype(int),
                work["review_flag"].astype(int),
            )
        )
        conn.executemany(
            """
            INSERT INTO bookings_clean (
                raw_row_index, hotel_id, is_canceled, lead_time, lead_time_bucket,
                arrival_date, year_month, arrival_week_iso, total_nights,
                adults, children, babies, total_guests, meal, country,
                market_segment, distribution_channel, adr, gross_revenue,
                ota_commission_eur, net_revenue, reservation_status,
                reservation_status_date, adr_outlier_flag, zero_adr_review_flag,
                checkout_date_mismatch_flag, review_flag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )

        # 4. Insert quarantine records
        q_df: pd.DataFrame = summary["quarantine_df"]
        if not q_df.empty:
            q_records = list(
                zip(
                    q_df["raw_row_index"].astype(int),
                    q_df["reason"].astype(str),
                    q_df["hotel"].astype(str),
                    q_df["arrival_date_raw"].astype(str),
                    q_df["adr_raw"].astype(str),
                    q_df["market_segment_raw"].astype(str),
                    q_df["raw_payload_json"].astype(str),
                )
            )
            conn.executemany(
                """
                INSERT INTO quarantine_records (
                    raw_row_index, reason, hotel, arrival_date_raw, adr_raw,
                    market_segment_raw, raw_payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                q_records,
            )

        # 5. Insert cleaning audit steps
        step_records = [
            (
                s["step_order"],
                s["step_name"],
                s["problem"],
                s["impact"],
                s["fix_applied"],
                s["rows_before"],
                s["rows_after"],
                s["rows_affected"],
                s["code_snippet"],
                s["nuance_note"],
            )
            for s in summary["steps"]
        ]
        conn.executemany(
            """
            INSERT INTO cleaning_audit_log (
                step_order, step_name, problem, impact, fix_applied,
                rows_before, rows_after, rows_affected, code_snippet, nuance_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            step_records,
        )

        # 6. Insert alerts
        if alerts:
            conn.executemany(
                """
                INSERT INTO alerts_notifications (
                    created_at, severity, category, title, message, metric_value, is_acknowledged
                ) VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                [
                    (
                        a["created_at"],
                        a["severity"],
                        a["category"],
                        a["title"],
                        a["message"],
                        a.get("metric_value"),
                    )
                    for a in alerts
                ],
            )
        conn.commit()

        counts = {
            "hotels": conn.execute("SELECT COUNT(*) FROM hotels").fetchone()[0],
            "market_segments": conn.execute("SELECT COUNT(*) FROM market_segments").fetchone()[0],
            "bookings_clean": conn.execute("SELECT COUNT(*) FROM bookings_clean").fetchone()[0],
            "quarantine_records": conn.execute("SELECT COUNT(*) FROM quarantine_records").fetchone()[0],
            "cleaning_audit_log": conn.execute("SELECT COUNT(*) FROM cleaning_audit_log").fetchone()[0],
            "alerts_notifications": conn.execute("SELECT COUNT(*) FROM alerts_notifications").fetchone()[0],
        }
    return counts
