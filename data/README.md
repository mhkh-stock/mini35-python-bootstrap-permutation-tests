# Data — Mini #35 (SAMPLE)

All data is fictional SAMPLE data for "Quetta Dry Fruits Online",
generated deterministically by `src/generate_data.py` (fixed seed
20261222). Never real client work. Regenerating reproduces identical
files.

| File | Rows | Notes |
|---|---|---|
| `raw/orders_SAMPLE.csv` | 240 | Jan–Jun 2026 orders: Website 90 / WhatsApp 80 / Marketplace 70; lognormal (right-skewed) basket values, planted channel multipliers WhatsApp x1.15, Marketplace x0.90; revenue PKR, items, weight, discount, delivery days |
| `raw/paired_customers_SAMPLE.csv` | 60 | monthly spend before/after a loyalty programme, planted ~9% lift with pair-level noise |
| `raw/weekly_campaign_SAMPLE.csv` | 52 | weekly ad spend, sessions, orders, revenue; planted slope 4.2 PKR revenue per PKR ad spend plus noise |

Realised sample effects differ from the planted values by ordinary
sampling variation; the lessons report the realised numbers.
