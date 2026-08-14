# Interview Prep — Segmentation + Forecast

## 30-Second Pitch (Segmentation)

"I built RFM features — recency, frequency, monetary — for ~5,000 retail customers, scaled them, and ran K-means. Chose k=4 using silhouette score constrained to an interpretable range. The headline finding: a Whale segment — 3.8% of customers driving 23% of revenue with 100 orders a year each. My recommendation was white-glove treatment for Whales, retention programs for Champions, and suppressing Hibernating customers from paid audiences since they're 27% of the base but only 6% of revenue."

## 30-Second Pitch (Forecast)

"For the Q3 forecast I first proved seasonality matters: I backtested a seasonal-naive model against a trend-only Holt model on a 6-month holdout — naive hit 3.2% MAPE, trend-only 22%. Then I fit Holt-Winters on the full 24 months — you need two full seasonal cycles to initialize — and forecast Q3 at $2.78M with 95% intervals from backtest residuals. That's +1.4% YoY, so my message to finance was stability, not growth."

## The Concepts (Plain English)

### Segmentation

- **RFM** — Recency, Frequency, Monetary: the 40-year-old workhorse of customer segmentation. Cheap, interpretable, and directly actionable. Fancy embeddings are not always better.
- **K-means** — Partitions customers into k groups by minimizing within-cluster variance. Assumes roughly spherical, similarly-sized clusters; it found ours because the archetypes differ mainly along R/F/M axes.
- **Why scale features** — K-means uses Euclidean distance. Monetary ranges to $30K while frequency tops out around 200 — unscaled, distance is ~100% monetary and the clustering silently becomes spend-only. StandardScaler puts all three on equal footing.
- **WCSS / elbow method** — Within-cluster sum of squares vs k. The "elbow" where the curve bends is where adding clusters stops paying. Subjective in practice.
- **Silhouette score** — Per-point measure of cluster fit: (distance to nearest other cluster − within-cluster distance) / max of the two. Ranges −1 to 1; higher = tighter, better-separated clusters. More objective than the elbow.
- **Why not k=2** — Highest silhouette (0.59) was k=2, but a 2-cluster split ("buys a lot" vs "doesn't") has no marketing action attached. I constrained to k=4-6 and took the best there (k=4, 0.56). Model metrics serve the business decision, not the reverse.
- **Unsupervised validation** — No ground truth labels, so validation is structural (silhouette), statistical (cluster separability), and *behavioral* — do the segments differ on dimensions the business cares about? Ours did: Whales ≠ Champions on order frequency (100 vs 37) despite similar recency.

### Forecasting

- **Seasonal decomposition** — Splits the series into trend + seasonal + residual. Additive when seasonal swings are constant in dollars; multiplicative when they scale with the level. Ours are roughly fixed dollar amounts, so additive.
- **Seasonal naive** — "This July ≈ last July × growth." Embarrassingly simple, embarrassingly hard to beat on strongly seasonal monthly data. Always the baseline.
- **Holt-Winters** — Exponential smoothing with three components: level, trend, and seasonality, each with its own smoothing parameter fit by optimization. Weights recent history more heavily.
- **Backtesting** — The only honest way to compare forecast models: hide the last 6 months, predict them, score. In-sample fit means nothing — a model can fit history beautifully and forecast terribly.
- **MAPE** — Mean absolute percentage error. Scale-free so it's comparable across series; but it blows up on near-zero actuals and penalizes over-forecast asymmetrically. Fine for monthly revenue.
- **Prediction intervals** — The forecast is a point; the interval is the honesty. I derived ±1.96σ from backtest residuals rather than trusting model-based intervals, which are notoriously too narrow.
- **Two-cycle minimum** — Holt-Winters needs ≥2 full seasonal periods to estimate initial seasonal states. With 24 months, holding out 6 breaks this — a real constraint I hit and worked around by backtesting trend-only vs naive.

## 5 Likely Questions + Model Answers

**Q1: "Why K-means instead of DBSCAN or hierarchical clustering?"**
→ "K-means fits this problem: I expected compact, roughly spherical clusters along R/F/M axes, wanted a fixed number of actionable segments, and needed it to scale. DBSCAN shines with arbitrary-shaped clusters and noise, but requires epsilon tuning and produces variable cluster counts — harder to hand to marketing. Hierarchical gives nice dendrograms for exploration but is O(n²) and less stable. If I saw non-spherical structure or a large noise group, I'd revisit."

**Q2: "Your silhouette was highest at k=2. Why did you use k=4?"**
→ "Because a 2-cluster solution — heavy vs light spenders — has no differentiated marketing action. The point of segmentation here is targeting strategy, and k=2 gives you one strategy split. I constrained to the 4-6 range for interpretability and took the best silhouette there. The cost was 0.03 silhouette; the gain was four segments each mapping to a distinct playbook. Metrics are inputs to the decision, not the decision."

**Q3: "How do you know the Whale segment is real and not an artifact?"**
→ "Three checks. Structural: silhouette at k=4 is 0.56, and Whales are the most separated cluster. Behavioral: they differ from Champions on frequency by an order of magnitude (100 vs 37 median orders) with near-identical recency and AOV — that's a distinct behavior pattern, not just 'more money.' External sanity: 3.8% of customers driving 23% of revenue matches the well-documented revenue concentration pattern in retail. Also, they're 188 customers — enough to be stable, small enough to manage individually."

**Q4: "Your Q3 forecast implies only +1.4% YoY growth. Finance was expecting 10%. What do you say?"**
→ "I show them the backtest. The same methodology predicted the last 6 months within 3.2% MAPE — including the January trough that a growth-biased model would miss. If they want 10%, that's a plan, not a forecast — it requires initiatives not in the data. My job is the honest baseline from current trajectory; scenario analysis on top of it is where the 10% conversation lives. I'd offer to build a scenario-adjusted forecast with explicit assumptions."

**Q5: "Why not ARIMA/SARIMA or Prophet?"**
→ "Honest answer: with only 24 monthly observations, SARIMA's seasonal parameters are poorly identified — the model would have more seasonal states than data to constrain them. Holt-Winters is more parsimonious and handled the additive structure well. Prophet is strong with multiple seasonalities and holidays, which monthly retail data at this granularity doesn't have. With 5+ years of data, I'd benchmark SARIMA and Prophet against the same backtest harness and let the holdout decide."

## 3 Gotcha Questions

**G1: "You used recency median 420 days for Hibernating. Why median and not mean?"**
→ "Because spend distributions are heavily right-skewed — a few $28K whales would drag means up and misrepresent the typical customer in every segment. Median is robust to exactly the outliers this data contains. Same logic for frequency and monetary throughout."

**G2: "K-means assigned clusters on the same data it was fit on. Isn't that circular?"**
→ "For segmentation — as opposed to prediction — that's standard practice: it's descriptive clustering, not a predictive model generalizing to new data. The validation question shifts from 'will it generalize' to 'is the structure real and stable.' I'd check stability by re-fitting on bootstrap samples and confirming segment assignments largely hold, or fitting on a time-split and comparing. If I were scoring *new* customers into segments, I'd use the cluster centroids as a classifier and monitor drift."

**G3: "Your forecast intervals use seasonal-naive residuals to bound a Holt-Winters forecast. Is that legitimate?"**
→ "It's a deliberate choice, and here's the reasoning: model-native intervals from statsmodels assume correctly specified models and are systematically too narrow. Backtest residuals are empirical — they capture the actual error distribution including model misspecification. The naive model's 3.2% MAPE on this data says its residuals are a good proxy for achievable error. Is it perfectly calibrated? No — ideally I'd run the full HW model through a rolling-origin backtest across multiple years to get HW-specific residuals. That's what I'd do with more history."

## Key Terms Glossary

| Term | Definition |
|------|------------|
| RFM | Recency, Frequency, Monetary — classic behavioral segmentation features |
| K-means | Centroid-based clustering minimizing within-cluster variance |
| StandardScaler | Z-score normalization; puts features on comparable scales |
| WCSS | Within-cluster sum of squares; the quantity K-means minimizes |
| Elbow method | Plot WCSS vs k; pick the bend |
| Silhouette | Cluster fit metric ∈ [−1, 1]; cohesion vs separation |
| Seasonal naive | Forecast = same period last year (± growth) |
| Holt-Winters | Triple exponential smoothing: level + trend + seasonality |
| Backtest | Evaluate on held-out recent history |
| MAPE | Mean absolute % error; scale-free accuracy metric |
| Prediction interval | Range the future value plausibly falls in, given error distribution |
| Snapshot date | "Today" for recency computation — always max(order_date) + 1 |

## Architecture Walkthrough

"generate_data.py builds two years of transactions from five latent customer archetypes — the clustering must discover structure that isn't labeled. At-risk customers literally stop ordering mid-history so recency carries true signal. Seasonality and a growth trend are embedded at the day level. segmentation.py computes RFM at the customer grain, scales, selects k via silhouette constrained to an interpretable range, profiles the four segments with revenue share, and maps each to a marketing action. forecast.py aggregates monthly revenue, decomposes seasonality, backtests seasonal-naive against Holt trend-only on a 6-month holdout to prove seasonality matters, then fits Holt-Winters on the full history for the Q3 forecast with intervals derived from backtest residuals."

## Design Decisions Worth Defending

1. **Median over mean in profiles** — right-skewed spend distributions make means misleading.
2. **k constrained to 4-6** — interpretability is a business requirement, not an afterthought.
3. **Snapshot date = max date + 1** — avoids recency-zero artifacts and matches production semantics.
4. **Seasonal-naive as the baseline** — if your fancy model can't beat it, you don't have a model.
5. **Intervals from backtest residuals** — empirical error beats theoretical assumptions.
6. **Honest YoY framing** — +1.4% forecast delivered as "stability" not padded to match expectations.
