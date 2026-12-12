# COE203 Project 4: Hotel Revenue, Cancellation Leakage & Data Cleaning Pipeline

## Group: None Type
An end-to-end Python data engineering and analytics application for hotel revenue managers:
**Messy CSV (`119,390` rows) &rarr; 17-Step Vectorized Pandas Cleaning &rarr; SQLite `STRICT` Database &rarr; Parquet Selective Read &rarr; Interactive Web Dashboard &amp; Pipeline Explorer.**

## Key Features & Rubric Alignment
- **17-Step Vectorized Cleaning (`data_loader.py`):** Zero Python `for` loops for data processing. Handles sentinel strings (`NULL`, `NA`, `Undefined`), leading-zero string IDs, `31,994` exact duplicate replays (quarantined with `assert` count reconciliation), zero-guest/zero-night impossibilities, negative ADR, extreme ADR outlier flagging (`5,400 EUR` Mean vs Median sensitivity), ISO-8601 date & week reconciliation, `CN -> CHN` country normalization, and `validate="many_to_one"` reference joins.
- **SQLite `STRICT` Relational Database (`database.py`):** Normalized tables (`hotels`, `market_segments`, `bookings_clean`, `quarantine_records`, `cleaning_audit_log`, `alerts_notifications`) with `PRAGMA foreign_keys = ON`, `CHECK` constraints, and parameterized `?` queries.
- **Automated Alerts & Notifications (`notifications.py`):** Threshold & data-quality alerts persisted in SQLite with acknowledge support in the UI (Project 2 integration).
- **Web Dashboard & Bonus 1 Pipeline Explorer (`app.py`, `templates/index.html`):** Interactive FastAPI + Chart.js web dashboard with live filters, **Pipeline Explorer** showing messy raw data &rarr; every cleaning step &rarr; SQLite &rarr; Parquet &rarr; Dashboard, plus **SQLite &amp; Quarantine Explorer**.
- **Bonus 2 — Parquet Selective Read (`parquet_query.py`):** Saves cleaned `86,636` rows to `outputs/hotel_bookings_clean.parquet` (`2.3 MB`), and a separate script (`parquet_query.py`) reads only the needed columns and filtered rows via PyArrow predicate pushdown (`3.4 MB` / `~40 ms` vs `104.8 MB` / `~277 ms` for full CSV).
- **Cleaning Report (`CLEANING_REPORT.md`):** Detailed documentation of every problem, impact, vectorized code snippet, and data nuance.

## Installation
```bash
python3 -m pip install pandas numpy matplotlib seaborn pyarrow fastapi uvicorn jinja2
```

## Quick Start

### 1. Run Full Pipeline + Launch Web Dashboard (Recommended)
```bash
python3 main.py --input data/hotel_bookings.csv --serve
```
Then open **http://127.0.0.1:8000** in your browser to explore:
- **Executive Dashboard** (KPIs, interactive filters, Chart.js + 6 Seaborn/Matplotlib charts including Hexbin & Mean/Median sensitivity)
- **Pipeline Explorer (Bonus 1)** (Raw messy data, all 17 cleaning steps with code & nuances, SQLite counts, Parquet benchmark)
- **SQLite & Quarantine** (Live table inspection)
- **Alerts & Notifications**

### 2. Run Bonus 2 Standalone Parquet Selective Query
```bash
python3 parquet_query.py --hotel "City Hotel" --min-lead-time 30
```

### 3. Run with Compact Sample Dataset (CLI Mode)
```bash
python3 main.py --input data/sample_bookings.csv --hotel "City Hotel" --rooms 120 --ota-commission 0.18 --cancel-threshold 0.35
```