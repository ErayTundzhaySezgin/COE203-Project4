# Data Cleaning & Visualization Report — COE203 Project 4

**Dataset:** *Hotel Booking Demand* (`data/hotel_bookings.csv` — 119,390 raw booking records, 32 columns, spanning July 2015 – August 2017 across City Hotel and Resort Hotel).  
**Pipeline Outcome:** `119,390` raw rows → `86,636` verified clean rows (`bookings_clean` in SQLite `STRICT` + `hotel_bookings_clean.parquet`) + `32,754` quarantined rows (`quarantine_records`), with `assert len(clean) + len(quarantine) == len(raw)` reconciliation.

---

## Part 1: Step-by-Step Data Cleaning (17 Vectorized Steps, Zero Loops)

Every cleaning step below uses vectorized `pandas` / `numpy` operations (`data_loader.py`) and logs its exact before/after counts into SQLite `cleaning_audit_log`.

### 1. Explicit Schema & Sentinel NA Ingestion
- **Problem:** Columns such as `agent` (16,340 `"NULL"`s) and `company` (112,593 `"NULL"`s) contain string sentinels and numeric IDs. Default `read_csv` parses numeric IDs as `float64` (e.g., `9.0`), destroying leading zeros, and leaves `"NULL"`/`"NA"` as literal strings.
- **Impact:** Corrupts ID joins and pollutes category counts with `"NULL"` strings.
- **Fix:**
  ```python
  pd.read_csv(path, dtype={"agent": "string", "company": "string"}, na_values=["NULL", "NA", "N/A"])
  ```
- **Nuance:** Preserving `"string"` dtype avoids silent float truncation while converting true sentinels into `pd.NA` on ingestion.

### 2. Vectorized Whitespace Trimming
- **Problem:** Leading/trailing whitespace in categorical fields (`hotel`, `meal`, `country`, `market_segment`, `reserved_room_type`).
- **Impact:** Fragments `groupby` aggregations into phantom duplicate categories.
- **Fix:**
  ```python
  df[text_cols] = df[text_cols].apply(lambda s: s.str.strip())
  ```

### 3. Exact Duplicate Replay Deduplication & Quarantine (`31,994` rows)
- **Problem:** 31,994 rows (~26.8% of the raw CSV) are byte-for-byte identical across all 32 columns.
- **Impact:** Inflates realized revenue, room nights, and cancellation counts by over a quarter.
- **Fix:**
  ```python
  dup_mask = raw.duplicated(keep="first")
  df = df.loc[~dup_mask].copy()
  assert len(df) + dup_mask.sum() == len(raw)
  ```
- **Nuance:** Because the public dataset has no unique `booking_id`, exact 32-column matches represent PMS batch-export replays rather than distinct guests. Instead of silently deleting them, we quarantine them into `quarantine_records` and assert count reconciliation.

### 4. Vectorized Numeric Coercion
- **Problem:** Non-numeric strings inside quantitative columns (`adr`, `children`, `adults`, `is_canceled`).
- **Impact:** Crashes revenue and rate arithmetic.
- **Fix:**
  ```python
  df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
  ```

### 5. Missing Count Nuance: `children` NA vs `0` (`4` rows)
- **Problem:** `children` has 4 `"NA"` rows while 92%+ of rows explicitly record `0`.
- **Impact:** Dropping rows discards valid stays, whereas blindly calling `.fillna(0)` across all columns (such as `adr` or `days_in_waiting_list`) distorts means.
- **Fix:**
  ```python
  df["children_imputed_flag"] = df["children"].isna().astype(int)
  df["children"] = df["children"].fillna(0).astype(int)
  ```
- **Nuance:** We fill `children` with `0` **only** because in hospitality PMS an unentered child count means 0 children (and we preserve `children_imputed_flag=1`). Conversely, missing `country`, `agent`, and `company` stay SQL `NULL`.

### 6. Zero-Guest Physical Impossibility Quarantine (`180` rows in raw / `166` post-dedup)
- **Problem:** Bookings where `adults + children + babies == 0`.
- **Impact:** Physically impossible room occupancy skews party-size and per-guest metrics.
- **Fix:** Quarantined via `df["total_guests"] > 0`.

### 7. Zero-Night Stay Quarantine (`715` rows in raw / `591` post-dedup)
- **Problem:** Bookings with `stays_in_weekend_nights + stays_in_week_nights == 0`.
- **Impact:** Produces `gross_revenue = 0` and risks division-by-zero in nightly rate checks.
- **Fix:** Quarantined via `df["total_nights"] > 0` (day-use belongs in ancillary revenue, not overnight RevPAR).

### 8. Negative ADR Anomaly Quarantine (`1` row in full CSV: `-6.38 EUR`; `1` row in sample: `-25.00 EUR`)
- **Problem:** Refund/credit-memo adjustments recorded directly in the `adr` column.
- **Impact:** Artificially pulls down realized ADR and Net RevPAR.
- **Fix:** Quarantined `df["adr"] < 0` into `quarantine_records`.

### 9. Extreme ADR Outlier Flagging (`adr > 1,000 EUR`, e.g. `5,400 EUR`)
- **Problem:** A single City Hotel `Offline TA/TO` booking records `adr = 5400.0 EUR` (10x+ the 99.9th percentile).
- **Impact:** Pulls the portfolio **Mean ADR** (`103.14 EUR`) noticeably above the **Median ADR** (`95.00 EUR`).
- **Fix:**
  ```python
  df["adr_outlier_flag"] = (df["adr"] > 1000.0).astype(int)
  ```
- **Nuance:** Rather than silently deleting a potentially real group-block/luxury rate, we keep it, flag `adr_outlier_flag=1`, and report **both Mean and Median ADR** in the dashboard.

### 10. Zero-ADR Non-Complementary Audit Flag (`1,158` realized rows)
- **Problem:** Realized (`is_canceled == 0`) bookings outside the `Complementary` segment with `adr == 0.0`.
- **Fix:** Flagged with `zero_adr_review_flag=1` instead of fabricating an unverified nightly rate.

### 11. Split Arrival Date Assembly & ISO-8601 Parsing
- **Problem:** Arrival dates are split across `arrival_date_year`, `arrival_date_month` (`"January"`), and `arrival_date_day_of_month`.
- **Impact:** Text sorting puts `"April"` before `"January"`; invalid dates crash naive parsers.
- **Fix:**
  ```python
  arrival_dt = pd.to_datetime(year + "-" + month + "-" + day, format="%Y-%B-%d", errors="coerce")
  df["arrival_date"] = arrival_dt.dt.strftime("%Y-%m-%d")
  ```

### 12. ISO-8601 Week Number Reconciliation (`64,054` mismatches in raw)
- **Problem:** PMS `arrival_date_week_number` uses Sunday-start/custom numbering that disagrees with ISO-8601 weeks on over half the rows.
- **Fix:** Computed canonical `arrival_week_iso = arrival_dt.dt.isocalendar().week`.

### 13. Checkout Chronology Validation (`27` mismatches)
- **Problem:** `Check-Out` bookings where `reservation_status_date != arrival_date + total_nights` (early departures / unlogged extensions).
- **Fix:** Flagged `checkout_date_mismatch_flag=1` via vectorized `pd.to_timedelta`.

### 14. Country Code Normalization (`CN -> CHN`, `1,279` raw rows)
- **Problem:** 2-letter ISO Alpha-2 `"CN"` mixed into a 3-letter ISO Alpha-3 column alongside `"CHN"`.
- **Impact:** Splits China's volume across two separate country keys.
- **Fix:** `df["country"] = df["country"].replace({"CN": "CHN"})`.

### 15. Domain Mapping: `"Undefined"` Meal vs `"Undefined"` Market Segment
- **Problem:** Literal `"Undefined"` appears in `meal` (`1,169` rows) and `market_segment` (`2` rows).
- **Nuance:** In the Portuguese PMS spec, `meal="Undefined"` means `SC` (Self-Catering / No Meal), which is valid; `market_segment="Undefined"` has no valid commission rule and is quarantined.

### 16. Validated Many-to-One Reference Join
- **Problem:** Naive `.merge()` silently multiplies rows if a lookup table has duplicate keys or hides unmatched keys.
- **Fix:**
  ```python
  merged = df.merge(MARKET_SEGMENT_LOOKUP, on="market_segment", how="left", validate="many_to_one", indicator=True)
  ```

### 17. Vectorized Financial & Lead-Time Feature Engineering
- **Fix:** Computed `gross_revenue`, `ota_commission_eur` (`np.where`), `net_revenue`, and `lead_time_bucket` (`pd.cut`) with zero loops.

---

## Part 2: Visualization Strategy & Data Story (30% of Presentation)

1. **Hexbin Density Plot (`lead_time_adr_hexbin.png`) vs Scatter Plot:** With 86,636 rows, a standard scatter plot suffers from severe overplotting (a solid ink blob). A logarithmic `hexbin` reveals the true density hotspot: most bookings cluster at `lead_time < 60 days` and `ADR 60–140 EUR`.
2. **Horizontal Bar with Exact Denominators (`lead_time_risk.png`):** Shows not just percentages, but `pct% (canceled/total)` so managers see sample size alongside cancellation risk (`180d+` and `91-180d` exceed the 35% threshold).
3. **Outlier Sensitivity (`adr_mean_vs_median.png`):** Visually proves why relying solely on Mean ADR (`103.14 EUR`) overstates typical pricing compared to Median ADR (`95.00 EUR`).
4. **Monthly Revenue & Leakage (`monthly_revenue_leakage.png`) & Channel Profitability (`channel_profitability.png`):** Contrasts Gross vs Post-OTA Net ADR, showing `Online TA` has the highest cancellation rate (`35.5%`) and loses 18% to commission, whereas `Direct` yields `EUR 126.40` Net ADR with only `14.9%` cancellations.
