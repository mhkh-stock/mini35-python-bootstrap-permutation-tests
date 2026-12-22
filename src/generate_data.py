"""Deterministic SAMPLE data for Mini #35 -- Bootstrap & Permutation Tests.

Fictional business: "Quetta Dry Fruits Online", an invented online seller
of almonds, raisins, dates and mixed nuts.  All data is SAMPLE / DEMO,
generated from fixed seeds; regenerating reproduces identical files.
Never real client work.

Design notes (so the lessons have something honest to find):
* Order revenue is right-skewed (lognormal basket values) -- the reason
  median / BCa lessons exist.
* Channels differ modestly: WhatsApp orders run ~15% above Website,
  Marketplace ~10% below -- a real but not overwhelming effect, so
  permutation and classical tests can be compared fairly.
* Paired customers spend ~9% more after a loyalty programme, with
  pair-level noise, so the sign-flip test has a true effect to detect.
* Weekly ad spend drives weekly revenue with noise (r around 0.8), for
  the correlation and regression-slope lessons.
"""
import csv
import datetime as dt
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
SEED = 20261222


def _write(name: str, columns: list[str], rows: list[dict]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / name).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def generate() -> dict[str, int]:
    rng = np.random.default_rng(SEED)
    counts: dict[str, int] = {}

    # ---- orders: 240 orders across 3 channels, Jan-Jun 2026 ----
    channels = [("Website", 90, 1.00, 3.4),      # name, n, price mult,
                ("WhatsApp", 80, 1.15, 2.6),     # mean delivery days
                ("Marketplace", 70, 0.90, 4.8)]
    rows = []
    order_id = 1001
    start = dt.date(2026, 1, 5)
    for channel, n, mult, mean_delivery in channels:
        for _ in range(n):
            items = 2 + rng.poisson(1.5)
            # lognormal basket value per item: median PKR 1,800, skewed
            per_item = rng.lognormal(mean=np.log(1800), sigma=0.45)
            discount = rng.choice([0, 5, 10, 15],
                                  p=[0.55, 0.25, 0.13, 0.07])
            revenue = items * per_item * mult * (1 - discount / 100)
            weight = round(items * 0.5 + rng.normal(0, 0.08), 2)
            delivery = max(1, int(round(rng.normal(mean_delivery, 1.1))))
            day = start + dt.timedelta(days=int(rng.integers(0, 175)))
            rows.append({
                "order_id": order_id,
                "order_date": day.isoformat(),
                "channel": channel,
                "items_count": int(items),
                "weight_kg": max(0.1, weight),
                "discount_pct": int(discount),
                "revenue_pkr": round(float(revenue), 2),
                "delivery_days": delivery,
            })
            order_id += 1
    rows.sort(key=lambda r: (r["order_date"], r["order_id"]))
    _write("orders_SAMPLE.csv",
           ["order_id", "order_date", "channel", "items_count",
            "weight_kg", "discount_pct", "revenue_pkr", "delivery_days"],
           rows)
    counts["orders_SAMPLE.csv"] = len(rows)

    # ---- paired customers: monthly spend before/after loyalty scheme ----
    rows = []
    for i in range(60):
        before = rng.lognormal(mean=np.log(8000), sigma=0.5)
        # ~9% lift on average, pair-level noise so some customers dip
        after = before * 1.09 * rng.lognormal(mean=0.0, sigma=0.18)
        rows.append({
            "customer_id": f"C{i + 1:03d}",
            "spend_before_pkr": round(float(before), 2),
            "spend_after_pkr": round(float(after), 2),
        })
    _write("paired_customers_SAMPLE.csv",
           ["customer_id", "spend_before_pkr", "spend_after_pkr"], rows)
    counts["paired_customers_SAMPLE.csv"] = len(rows)

    # ---- weekly campaign: 52 weeks of ad spend vs revenue ----
    rows = []
    monday = dt.date(2025, 7, 7)
    for week in range(52):
        ad_spend = float(rng.uniform(20_000, 90_000))
        sessions = int(ad_spend / rng.uniform(28, 42))
        revenue = 150_000 + 4.2 * ad_spend + rng.normal(0, 60_000)
        orders = max(5, int(revenue / rng.uniform(5_200, 6_800)))
        rows.append({
            "week_start": (monday + dt.timedelta(weeks=week)).isoformat(),
            "ad_spend_pkr": round(ad_spend, 2),
            "sessions": sessions,
            "orders_count": orders,
            "revenue_pkr": round(float(revenue), 2),
        })
    _write("weekly_campaign_SAMPLE.csv",
           ["week_start", "ad_spend_pkr", "sessions", "orders_count",
            "revenue_pkr"], rows)
    counts["weekly_campaign_SAMPLE.csv"] = len(rows)
    return counts


if __name__ == "__main__":
    print(generate())
