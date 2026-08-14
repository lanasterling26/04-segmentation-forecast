"""
RETAIL CUSTOMER DATA — Synthetic Data Generator
Project 4: Customer Segmentation + Revenue Forecast

Scenario:
    An online retail company with 2 years of transaction history.
    Marketing wants to know which customers to target; Finance wants
    a Q3 revenue forecast.

Output:
    data/raw/transactions.csv — one row per line item

Realism baked in:
    - 5 distinct customer archetypes with different spend/frequency behavior
    - Seasonality: Q4 holiday peak, summer dip, upward trend
    - Lognormal basket sizes, category-dependent prices

Author: Rafael Troche
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

rng = np.random.default_rng(7)

N_CUSTOMERS = 5_000
START = datetime(2024, 7, 1)
END = datetime(2026, 6, 30)
TOTAL_DAYS = (END - START).days

# ── CUSTOMER ARCHETYPES ───────────────────────────────────────────────
# Each customer draws a latent class; classes drive frequency + spend
ARCHETYPES = {
    # name: (share, orders/year, mean basket)
    "champion":  (0.06, 42, 135.0),   # loyal, frequent, high spend
    "loyal":     (0.19, 16, 95.0),    # regular shoppers
    "promising": (0.25, 7, 70.0),     # occasional
    "at_risk":   (0.28, 4, 65.0),     # was loyal, now fading (churn mid-history)
    "hibernate": (0.22, 1.5, 55.0),   # one-timers / dormant
}

names = list(ARCHETYPES.keys())
shares = [ARCHETYPES[n][0] for n in names]
classes = rng.choice(names, size=N_CUSTOMERS, p=shares)

# Per-customer frequency and spend multipliers (individual heterogeneity)
freq_mult = rng.lognormal(0, 0.35, N_CUSTOMERS)
spend_mult = rng.lognormal(0, 0.30, N_CUSTOMERS)

# ── SEASONALITY: relative order volume by month (index 0 = July) ─────
#          Jul   Aug   Sep   Oct   Nov   Dec   Jan   Feb   Mar   Apr   May   Jun
MONTH_W = [0.92, 0.88, 1.00, 1.04, 1.22, 1.45, 0.78, 0.82, 0.95, 0.98, 1.02, 1.06]

# Monthly growth trend: ~1.1%/month compounding
MONTHLY_GROWTH = 0.011

# ── PRODUCT CATALOG ───────────────────────────────────────────────────
CATALOG = {
    # category: (share, unit price mean, price sigma)
    "apparel":   (0.34, 48.0, 0.35),
    "home":      (0.22, 65.0, 0.45),
    "electronics": (0.14, 145.0, 0.55),
    "beauty":    (0.16, 32.0, 0.30),
    "outdoor":   (0.09, 85.0, 0.40),
    "accessories": (0.05, 28.0, 0.35),
}
cat_names = list(CATALOG.keys())
cat_shares = [CATALOG[c][0] for c in cat_names]

# ── GENERATE ORDERS ───────────────────────────────────────────────────
rows = []
order_id = 100000

for i in range(N_CUSTOMERS):
    cls = classes[i]
    _, base_freq, base_basket = ARCHETYPES[cls]

    # Expected total orders over 2 years
    n_orders = rng.poisson(base_freq * freq_mult[i] * 2)

    # Order dates: weighted by seasonality + growth
    # Build a day-level probability vector
    day_weights = np.array([
        MONTH_W[(START + timedelta(days=d)).month - 7] * (1 + MONTHLY_GROWTH) ** ((START + timedelta(days=d)).year - 2024) ** 12
        for d in range(TOTAL_DAYS)
    ])
    # simpler growth: apply per month elapsed
    day_probs = np.array([
        MONTH_W[(START + timedelta(days=d)).month - 7]
        * (1 + MONTHLY_GROWTH) ** (((START + timedelta(days=d)) - START).days / 30.44)
        for d in range(TOTAL_DAYS)
    ])
    day_probs = day_probs / day_probs.sum()

    if n_orders == 0:
        continue
    order_days = rng.choice(TOTAL_DAYS, size=n_orders, p=day_probs)

    # AT-RISK special handling: orders stop midway through history
    if cls == "at_risk" and rng.random() < 0.75:
        cutoff = int(TOTAL_DAYS * rng.uniform(0.35, 0.65))
        order_days = order_days[order_days < cutoff]

    for d in sorted(order_days):
        ts = START + timedelta(days=int(d), seconds=int(rng.integers(0, 86400)))

        # Basket: 1-5 line items
        n_items = rng.choice([1, 2, 3, 4, 5], p=[0.30, 0.30, 0.20, 0.12, 0.08])
        cats = rng.choice(cat_names, size=n_items, p=cat_shares)
        quantities = rng.choice([1, 1, 1, 2, 3], size=n_items)

        for cat, q in zip(cats, quantities):
            _, mu, sigma = CATALOG[cat]
            unit_price = rng.lognormal(np.log(mu), sigma)
            unit_price = float(np.clip(unit_price, 3, 900))
            rows.append({
                "order_id": order_id,
                "customer_id": f"c{i:05d}",
                "order_date": ts.strftime("%Y-%m-%d"),
                "category": cat,
                "quantity": int(q),
                "unit_price": round(unit_price, 2),
                "line_total": round(unit_price * q, 2),
            })
        order_id += 1

df = pd.DataFrame(rows)
df = df.sort_values(["order_date", "order_id"]).reset_index(drop=True)

# ── SAVE ──────────────────────────────────────────────────────────────
import os
os.makedirs("data/raw", exist_ok=True)
df.to_csv("data/raw/transactions.csv", index=False)

# ── SANITY SUMMARY ────────────────────────────────────────────────────
monthly = df.copy()
monthly["month"] = pd.to_datetime(monthly.order_date).dt.to_period("M")
mrev = monthly.groupby("month").line_total.sum()

print(f"Transactions: {len(df):,} line items")
print(f"Orders: {df.order_id.nunique():,}")
print(f"Customers: {df.customer_id.nunique():,}")
print(f"Revenue total: ${df.line_total.sum():,.0f}")
print(f"\nMonthly revenue (first/last 4):")
for m, v in pd.concat([mrev.head(4), mrev.tail(4)]).items():
    print(f"  {m}: ${v:>12,.0f}")
print(f"\nQ4 peak vs Q3 avg ratio (2025): ", end="")
q4 = mrev[(mrev.index >= "2025-10") & (mrev.index <= "2025-12")].mean()
q3 = mrev[(mrev.index >= "2025-07") & (mrev.index <= "2025-09")].mean()
print(f"{q4/q3:.2f}x")
