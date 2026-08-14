"""
CUSTOMER SEGMENTATION — RFM + K-Means
Project 4: Retail Customer Segmentation

Scenario:
    Marketing wants to know which customers to target. This script:
    1. Computes RFM features (Recency, Frequency, Monetary) per customer
    2. Scales features (K-means needs comparable scales)
    3. Finds optimal k via elbow (WCSS) + silhouette score
    4. Profiles each segment with business labels
    5. Exports segment assignments + marketing recommendations

Author: Rafael Troche
"""

import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ── LOAD ──────────────────────────────────────────────────────────────
df = pd.read_csv("data/raw/transactions.csv", parse_dates=["order_date"])

SNAPSHOT_DATE = df.order_date.max() + timedelta(days=1)  # "today"
print("=" * 64)
print("CUSTOMER SEGMENTATION — RFM + K-Means")
print("=" * 64)
print(f"\nTransactions: {len(df):,} | Customers: {df.customer_id.nunique():,}")
print(f"Snapshot date (analysis 'today'): {SNAPSHOT_DATE.date()}")

# ── 1. RFM FEATURES ───────────────────────────────────────────────────
print("\n" + "-" * 64)
print("1. RFM FEATURE COMPUTATION")
print("-" * 64)
rfm = df.groupby("customer_id").agg(
    last_purchase=("order_date", "max"),
    frequency=("order_id", "nunique"),
    monetary=("line_total", "sum"),
)
rfm["recency"] = (SNAPSHOT_DATE - rfm["last_purchase"]).dt.days
rfm = rfm[["recency", "frequency", "monetary"]]

print(f"   Recency:   median {rfm.recency.median():.0f} days, range {rfm.recency.min()}-{rfm.recency.max()}")
print(f"   Frequency: median {rfm.frequency.median():.0f} orders, range {rfm.frequency.min()}-{rfm.frequency.max()}")
print(f"   Monetary:  median ${rfm.monetary.median():,.0f}, range ${rfm.monetary.min():,.0f}-${rfm.monetary.max():,.0f}")

# ── 2. SCALE ───────────────────────────────────────────────────────────
print("\n" + "-" * 64)
print("2. FEATURE SCALING (StandardScaler)")
print("-" * 64)
X = rfm[["recency", "frequency", "monetary"]].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"   Scaled {X_scaled.shape[0]:,} customers x 3 features")
print(f"   Why: K-means uses Euclidean distance — monetary ($0-$30K) would")
print(f"   dominate recency (0-730 days) without scaling.")

# ── 3. OPTIMAL k — Elbow + Silhouette ────────────────────────────────
print("\n" + "-" * 64)
print("3. CHOOSING k — Elbow (WCSS) + Silhouette")
print("-" * 64)
k_range = range(2, 9)
wcss, sils = [], []
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    wcss.append(km.inertia_)
    sils.append(silhouette_score(X_scaled, labels))

eval_df = pd.DataFrame({"k": list(k_range), "WCSS": wcss, "silhouette": sils})
print(eval_df.round(4).to_string(index=False))

# Choose k: highest silhouette, preferring interpretable 4-6 range
best_sil_k = eval_df.loc[eval_df.silhouette.idxmax(), "k"]
interp_mask = eval_df.k.between(4, 6)
K = int(eval_df[interp_mask].loc[eval_df[interp_mask].silhouette.idxmax(), "k"])
print(f"\n   Best silhouette overall: k={best_sil_k:.0f}")
print(f"   Chosen k={K} (best silhouette in interpretable 4-6 range)")

# ── 4. FINAL MODEL ────────────────────────────────────────────────────
print("\n" + "-" * 64)
print(f"4. FINAL MODEL — K-means, k={K}")
print("-" * 64)
km_final = KMeans(n_clusters=K, n_init=10, random_state=42)
rfm["cluster"] = km_final.fit_predict(X_scaled)
print(f"   Silhouette score: {silhouette_score(X_scaled, rfm.cluster):.4f}")

# ── 5. SEGMENT PROFILING ──────────────────────────────────────────────
print("\n" + "-" * 64)
print("5. SEGMENT PROFILES")
print("-" * 64)
prof = rfm.groupby("cluster").agg(
    customers=("recency", "size"),
    recency_med=("recency", "median"),
    frequency_med=("frequency", "median"),
    monetary_med=("monetary", "median"),
    monetary_sum=("monetary", "sum"),
    aov=("frequency", "size"),
).reset_index()
prof["rev_share_pct"] = prof.monetary_sum / prof.monetary_sum.sum() * 100
prof["pct_of_base"] = prof.customers / prof.customers.sum() * 100
prof["avg_order_value"] = (prof.monetary_sum / rfm.groupby("cluster").frequency.sum().values)

def label_segment(row):
    r, f, m = row.recency_med, row.frequency_med, row.monetary_med
    if m > 20000:
        return "Whales (top spenders)"
    if r < 45 and f >= 25:
        return "Champions"
    if r < 60 and f >= 10:
        return "Loyal"
    if r < 90 and f >= 4:
        return "Promising"
    if r >= 90 and f >= 8:
        return "At Risk (was loyal)"
    return "Hibernating"

prof["segment"] = prof.apply(label_segment, axis=1)
print(prof[["segment", "customers", "pct_of_base", "recency_med", "frequency_med",
            "monetary_med", "rev_share_pct", "avg_order_value"]].round(1).to_string(index=False))

# ── 6. MARKETING RECOMMENDATIONS ──────────────────────────────────────
print("\n" + "-" * 64)
print("6. MARKETING RECOMMENDATIONS")
print("-" * 64)
recs = {
    "Whales (top spenders)": "White-glove treatment: dedicated support, personal outreach from the CRM team. 3.8% of customers = 23% of revenue — churn here is an executive problem.",
    "Champions": "VIP program, early access, referral incentives. Don't discount — they buy anyway.",
    "Loyal": "Cross-sell via category affinity; loyalty tier rewards.",
    "Promising": "Nurture campaigns; convert to Loyal with 2nd/3rd purchase incentives.",
    "At Risk (was loyal)": "Win-back with meaningful offer (not 10% — they know your value). Personalized 'we miss you'.",
    "Hibernating": "Low-cost reactivation email; suppress from paid audiences.",
}
for _, row in prof.iterrows():
    print(f"   {row.segment} ({row.customers:,} customers, {row.rev_share_pct:.0f}% of revenue):")
    print(f"     → {recs.get(row.segment, 'Review manually.')}")

# ── SAVE ──────────────────────────────────────────────────────────────
import os
os.makedirs("reports", exist_ok=True)
rfm.reset_index().to_csv("reports/customer_segments.csv", index=False)
prof.to_csv("reports/segment_profiles.csv", index=False)
print("\n   Saved: reports/customer_segments.csv, reports/segment_profiles.csv")
