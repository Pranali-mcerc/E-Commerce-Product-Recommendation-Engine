import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("E-COMMERCE DATA PREPROCESSING")
print("=" * 60)

# Load raw datasets
products = pd.read_csv(RAW_DIR / "products.csv")
events = pd.read_csv(RAW_DIR / "events.csv")

print("\n1. RAW DATA LOADED")
print(f"Products: {len(products)}")
print(f"Events: {len(events)}")

# 2. Remove duplicate records
products = products.drop_duplicates(subset=["item_id"])
events = events.drop_duplicates()

# 3. Handle missing values
products = products.dropna(
    subset=["item_id", "title", "category", "price"]
)

events = events.dropna(
    subset=["user_id", "item_id", "event", "ts"]
)

# 4. Convert data types
products["price"] = pd.to_numeric(
    products["price"], errors="coerce"
)

events["ts"] = pd.to_datetime(
    events["ts"], errors="coerce", utc=True
)

# Remove invalid values
products = products.dropna(subset=["price"])
events = events.dropna(subset=["ts"])

# 5. Validate event types
valid_events = ["view", "cart", "purchase"]

events = events[
    events["event"].isin(valid_events)
]

# 6. Remove invalid prices
products = products[products["price"] > 0]

# 7. Referential integrity
valid_item_ids = set(products["item_id"])

events = events[
    events["item_id"].isin(valid_item_ids)
]

# 8. Sort interactions chronologically
events = events.sort_values(
    by="ts"
).reset_index(drop=True)

# 9. Save processed datasets
products.to_csv(
    PROCESSED_DIR / "products_clean.csv",
    index=False
)

events.to_csv(
    PROCESSED_DIR / "events_clean.csv",
    index=False
)

# 10. Final report
print("\n2. PREPROCESSING RESULTS")
print(f"Clean Products: {len(products)}")
print(f"Clean Events: {len(events)}")
print(f"Unique Users: {events['user_id'].nunique()}")
print(f"Unique Products: {products['item_id'].nunique()}")

print("\n3. EVENT DISTRIBUTION")
print(events["event"].value_counts())

print("\n4. DATA TYPES")
print(events.dtypes)

print("\n5. SAVED FILES")
print(PROCESSED_DIR / "products_clean.csv")
print(PROCESSED_DIR / "events_clean.csv")

print("\n" + "=" * 60)
print("DATA PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)
