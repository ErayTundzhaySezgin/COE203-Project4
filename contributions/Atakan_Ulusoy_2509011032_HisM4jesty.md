# Contribution Summary — Atakan Ulusoy (2509011032)

**GitHub:** `@HisM4jesty`  
**Role:** Code Developer — Web Dashboard, Offline Visualization & Parquet Pipeline

- Developed the interactive FastAPI web application (`app.py`) and multi-tab frontend (`templates/index.html`) covering the Executive Dashboard, Bonus 1 Pipeline Explorer, SQLite & Quarantine Inspector, and Alerts view.
- Integrated the offline `static/plotly.min.js` bundle so all interactive charts (Monthly Revenue vs Leakage, Channel Gross vs Net ADR, Lead-Time Risk with denominators) render without internet access.
- Implemented the Bonus 2 standalone Parquet selective-read script (`parquet_query.py`) using PyArrow column projection and row-level predicate pushdown, benchmarking memory and read latency against the full CSV.
