# Retail Customer Segmentation + Revenue Forecast

> **Scenario:** An online retailer's marketing team asks *"which customers should we target?"* while finance asks *"what will Q3 revenue be?"* This project answers both: RFM + K-means segmentation on 4,887 customers, and a backtested Holt-Winters forecast on 24 months of revenue.

## What It Does

```
                    ┌─ segmentation.py ─────────────────────────┐
208K transactions ──┤  RFM features → K-means → 4 segments      ├── Marketing: who to target
                    │  (Whales/Champions/Loyal/Hibernating)     │
                    └───────────────────────────────────────────┘
                    ┌─ forecast.py ─────────────────────────────┐
                    ├── Monthly revenue → Backtest → Q3 forecast├── Finance: $2.78M ± intervals
                    │   (naive 3.2% MAPE vs trend 22.1%)        │
                    └───────────────────────────────────────────┘
```

### Data Simulated

| File | Rows | Description |
|------|-----:|-------------|
| `transactions.csv` | 207,834 | Order ID, customer, date, category, quantity, unit price, line total |

Realism baked in:
- **5 latent customer archetypes** (champion/loyal/promising/at-risk/hibernate) with distinct frequency + spend behavior — clustering has to *discover* these, they're not labeled
- **At-risk customers stop buying mid-history** (75% of them) — creates true recency signal
- Seasonality: Dec peak (+$465K vs trend), Jan/Feb trough, modest upward trend
- Lognormal prices per category (electronics $145 avg, beauty $32)

## Part 1: Segmentation (RFM + K-Means)

1. **RFM features** per customer: days since last purchase, unique orders, total spend
2. **StandardScaler** — mandatory; monetary would dominate distance otherwise
3. **Optimal k**: elbow (WCSS) + silhouette across k=2-8; chose **k=4** (best silhouette in interpretable 4-6 range)
4. **Segment profiles** with revenue share and business labels

| Segment | Customers | % Base | Med. Recency | Med. Freq | Med. Spend | % Revenue |
|---------|----------:|-------:|-------------:|----------:|-----------:|----------:|
| Whales | 188 | 3.8% | 4 days | 100 orders | $28,057 | **23.1%** |
| Champions | 876 | 17.9% | 12 days | 37 orders | $10,158 | **40.2%** |
| Loyal | 2,511 | 51.4% | 43 days | 10 orders | $2,710 | 31.1% |
| Hibernating | 1,312 | 26.8% | 420 days | 3 orders | $837 | 5.6% |

**Headline:** 3.8% of customers (Whales) drive 23% of revenue — churn in that segment is an executive problem, not a marketing one.

## Part 2: Q3 Forecast (Holt-Winters)

1. **Seasonal decomposition** — quantifies the Dec peak / Jan-Feb trough
2. **Backtest** (hold out 6 months): seasonal-naive **3.22% MAPE** vs Holt trend-only **22.10%** → seasonality is essential
3. **Final model**: Holt-Winters (additive trend + seasonal) on full 24 months
4. **Q3 2026 forecast with 95% intervals:**

| Month | Forecast | 95% CI |
|-------|---------:|:-------|
| Jul 2026 | $926,196 | [$858K, $995K] |
| Aug 2026 | $866,411 | [$798K, $935K] |
| Sep 2026 | $991,263 | [$923K, $1.06M] |

**Q3 2026 total: $2.78M** (+1.4% YoY — growth is modest; the story is stability, not expansion)

## Tech Stack

- **Python, Pandas** — Feature engineering, aggregation
- **scikit-learn** — `StandardScaler`, `KMeans`, `silhouette_score`
- **statsmodels** — `seasonal_decompose`, `ExponentialSmoothing` (Holt-Winters), `Holt`

## How to Run

```bash
git clone https://github.com/lanasterling26/04-segmentation-forecast.git
cd 04-segmentation-forecast

python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn statsmodels

python generate_data.py   # ~30s — builds 208K-row transaction history
python segmentation.py    # RFM + K-means + segment profiles
python forecast.py        # decomposition + backtest + Q3 forecast
```

## Output Files

```
data/raw/transactions.csv        # 2-year transaction history
reports/customer_segments.csv    # Per-customer RFM + cluster assignment
reports/segment_profiles.csv     # Segment-level stats
reports/q3_forecast.csv          # 6-month forecast + 95% CI
reports/backtest_results.csv     # Naive vs Holt backtest comparison
```

## Project Structure

```
04-segmentation-forecast/
├── generate_data.py    # Synthetic retail data (archetypes + seasonality)
├── segmentation.py     # RFM + K-means + segment strategy
├── forecast.py         # Seasonal decomposition + backtest + forecast
├── INTERVIEW_PREP.md   # ML + time series concepts + likely questions
├── data/
├── reports/
├── README.md
└── .gitignore
```

## Author

**Rafael Troche** — [GitHub](https://github.com/lanasterling26) · [Portfolio](https://lanasterling.com)
