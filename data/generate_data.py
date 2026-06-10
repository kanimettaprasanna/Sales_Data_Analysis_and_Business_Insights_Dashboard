"""
Synthetic Retail Sales Dataset Generator
Generates realistic retail data with seasonal patterns, regional variations,
and customer segments for end-to-end analysis.
"""

import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta
import os

fake = Faker()
np.random.seed(42)
random.seed(42)

# ── Constants ──────────────────────────────────────────────────────────────────
REGIONS      = ["North", "South", "East", "West", "Central"]
CATEGORIES   = ["Electronics", "Clothing", "Home & Garden", "Sports", "Books",
                 "Food & Beverage", "Health & Beauty", "Toys & Games"]
CHANNELS     = ["Online", "In-Store", "Mobile App", "Catalog"]
SEGMENTS     = ["Premium", "Regular", "Budget"]

CATEGORY_BASE_PRICE = {
    "Electronics":      (150, 1200),
    "Clothing":         (20, 200),
    "Home & Garden":    (15, 500),
    "Sports":           (25, 400),
    "Books":            (8, 60),
    "Food & Beverage":  (5, 80),
    "Health & Beauty":  (10, 150),
    "Toys & Games":     (15, 200),
}

SEASONAL_FACTORS = {
    1: 0.75, 2: 0.70, 3: 0.85, 4: 0.90,
    5: 0.95, 6: 1.00, 7: 1.05, 8: 1.00,
    9: 0.90, 10: 1.10, 11: 1.40, 12: 1.60,
}


def generate_customers(n: int = 2000) -> pd.DataFrame:
    customers = []
    for i in range(n):
        segment = np.random.choice(SEGMENTS, p=[0.20, 0.55, 0.25])
        customers.append({
            "customer_id":    f"CUST_{i+1:05d}",
            "customer_name":  fake.name(),
            "email":          fake.email(),
            "region":         random.choice(REGIONS),
            "segment":        segment,
            "age":            np.random.randint(18, 75),
            "join_date":      fake.date_between(start_date="-5y", end_date="-6m"),
        })
    return pd.DataFrame(customers)


def generate_products(n: int = 500) -> pd.DataFrame:
    products = []
    for i in range(n):
        cat   = random.choice(CATEGORIES)
        lo, hi = CATEGORY_BASE_PRICE[cat]
        cost   = round(random.uniform(lo, hi), 2)
        margin = random.uniform(0.20, 0.55)
        products.append({
            "product_id":    f"PROD_{i+1:04d}",
            "product_name":  f"{fake.word().capitalize()} {cat.split()[0]} {fake.word().capitalize()}",
            "category":      cat,
            "cost_price":    cost,
            "selling_price": round(cost * (1 + margin), 2),
            "margin_pct":    round(margin * 100, 1),
        })
    return pd.DataFrame(products)


def generate_transactions(customers: pd.DataFrame,
                          products: pd.DataFrame,
                          n: int = 50000) -> pd.DataFrame:
    records = []
    start   = datetime(2022, 1, 1)
    end     = datetime(2024, 12, 31)
    delta   = (end - start).days

    for i in range(n):
        date       = start + timedelta(days=random.randint(0, delta))
        month      = date.month
        season_f   = SEASONAL_FACTORS[month]
        is_weekend = date.weekday() >= 5

        cust      = customers.sample(1).iloc[0]
        prod      = products.sample(1).iloc[0]

        seg_mult  = {"Premium": 1.3, "Regular": 1.0, "Budget": 0.75}[cust["segment"]]
        qty       = max(1, int(np.random.poisson(2.5 * season_f * (1.2 if is_weekend else 1.0))))
        discount  = random.choices([0, 0.05, 0.10, 0.15, 0.20],
                                   weights=[50, 20, 15, 10, 5])[0]
        unit_price = round(prod["selling_price"] * seg_mult * random.uniform(0.95, 1.05), 2)
        revenue   = round(unit_price * qty * (1 - discount), 2)
        profit    = round((unit_price - prod["cost_price"]) * qty * (1 - discount), 2)

        records.append({
            "transaction_id": f"TXN_{i+1:06d}",
            "date":           date.strftime("%Y-%m-%d"),
            "customer_id":    cust["customer_id"],
            "product_id":     prod["product_id"],
            "category":       prod["category"],
            "region":         cust["region"],
            "segment":        cust["segment"],
            "channel":        random.choice(CHANNELS),
            "quantity":       qty,
            "unit_price":     unit_price,
            "discount_pct":   discount * 100,
            "revenue":        revenue,
            "profit":         profit,
            "is_weekend":     is_weekend,
            "month":          month,
            "year":           date.year,
            "quarter":        f"Q{(month - 1) // 3 + 1}",
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__))
    print("Generating customers …")
    customers = generate_customers(2000)
    customers.to_csv(f"{out}/customers.csv", index=False)

    print("Generating products …")
    products = generate_products(500)
    products.to_csv(f"{out}/products.csv", index=False)

    print("Generating transactions …")
    transactions = generate_transactions(customers, products, 50000)
    transactions.to_csv(f"{out}/transactions.csv", index=False)

    print(f"✓ customers:    {len(customers):,}")
    print(f"✓ products:     {len(products):,}")
    print(f"✓ transactions: {len(transactions):,}")
    print("Data saved to /data/")
