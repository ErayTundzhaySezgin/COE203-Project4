# COE203 Project 4: Hotel Revenue, Cancellation Leakage & Overbooking Risk Analyzer

## Group: None Type
A modular Python command-line data analysis tool built for hotel revenue managers. Using real-world hotel booking demand records, it quantifies cancellation revenue leakage, calculates net revenue after OTA (Online Travel Agency) commissions, flags high-risk booking channels and lead-time windows, and computes statistically grounded monthly overbooking buffers.

## Business Logic Implemented in Code
- **Data Cleaning & Anomaly Filtering (`data_loader.py`):** Validates required schema columns and date formats (`YYYY-MM-DD`), removes corrupted records (negative ADR, zero nights, zero guests, invalid dates), and enforces safe relative output paths within the project directory.
- **Financial KPIs & Channel Profitability (`metrics.py`):** Computes Average Daily Rate (ADR), Gross RevPAR, Net RevPAR (after deducting OTA commissions on realized `Online TA` and `Offline TA/TO` bookings), monthly revenue trends, and Gross vs. Net ADR by market segment.
- **Risk Detection & Overbooking Optimization (`risk_engine.py`):**
  - Flags market segments exceeding `--cancel-threshold` with actionable policy recommendations (e.g., deposit / non-refundable requirements).
  - Buckets bookings by lead time (`0-7d` to `180d+`) to isolate high-cancellation booking windows.
  - Calculates a conservative monthly overbooking buffer using expected cancellations minus one binomial standard deviation, scaled by the ADR-to-walk-cost ratio and capped at 15% of room capacity.
- **Visual Analytics (`visualizer.py`):** Generates four labeled PNG charts via `matplotlib`:
  1. `monthly_revenue_leakage.png`
  2. `lead_time_risk.png`
  3. `channel_profitability.png`
  4. `overbooking_plan.png`

## Repository Structure
- `main.py`: CLI entry point (`argparse`), input argument validation, terminal report formatting, and graceful error/`Ctrl+C` handling.
- `data_loader.py`: CSV loading, schema validation, anomaly filtering, date parsing, and safe output directory resolution.
- `metrics.py`: Portfolio KPIs (ADR, RevPAR, Net RevPAR), monthly financial aggregation, and channel profitability calculations.
- `risk_engine.py`: Segment risk flagging, lead-time bucket analysis, and statistical overbooking buffer calculation.
- `visualizer.py`: High-resolution `matplotlib` chart generation utilities.
- `data/sample_bookings.csv`: Compact sample dataset following the Hotel Booking Demand schema (including an intentional negative-ADR anomaly row) for immediate CLI verification. Full dataset compatibility supports the public *Hotel Booking Demand* CSV (`hotel_bookings.csv`).
- `contributions/`: Individual Markdown files documenting each team member's contributions.
- `.gitignore`: Excludes generated chart folders (`outputs/`), Python cache files (`__pycache__/`), virtual environments, and presentation slides.

## Installation
Install the required libraries using Python's package installer:

```bash
python -m pip install pandas matplotlib
```

## Usage
Run the full analysis and generate all charts with the included sample dataset:

```bash
python main.py --input data/sample_bookings.csv --hotel "City Hotel" --rooms 120 --ota-commission 0.18 --cancel-threshold 0.35
```

Filter by date range, customize walk cost, or skip chart generation:

```bash
python main.py --input data/sample_bookings.csv --start-date 2016-01-01 --end-date 2016-03-31 --walk-cost 180 --output-dir outputs
python main.py --input data/sample_bookings.csv --no-charts
```

View all available CLI arguments:

```bash
python main.py --help
```