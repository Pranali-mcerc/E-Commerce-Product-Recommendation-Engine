import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

products_path = RAW_DIR / "products.csv"
events_path = RAW_DIR / "events.csv"

print("=" * 60)
print("E-COMMERCE DATASET VALIDATION")
print("=" * 60)

# Load datasets
products = pd.read_csv(products_path)
events = pd.read_csv(events_path)

# 1. Dataset dimensions
print("\n1. DATASET DIMENSIONS")
print(f"Products: {products.shape}")
print(f"Events: {events.shape}")

# 2. Missing values
print("\n2. MISSING VALUES")
print("Products:")
print(products.isnull().sum())

print("\nEvents:")
print(events.isnull().sum())

# 3. Duplicate records
print("\n3. DUPLICATE RECORDS")
print(f"Duplicate products: {products.duplicated().sum()}")
print(f"Duplicate events: {events.duplicated().sum()}")

# 4. Unique counts
print("\n4. UNIQUE COUNTS")
print(f"Unique Products: {products['item_id'].nunique()}")
print(f"Unique Users: {events['user_id'].nunique()}")
print(f"Unique Categories: {products['category'].nunique()}")

# 5. Event validation
print("\n5. EVENT DISTRIBUTION")
print(events["event"].value_counts())

# 6. Data types
print("\n6. DATA TYPES")
print(events.dtypes)

# 7. Referential integrity
print("\n7. REFERENTIAL INTEGRITY")
unknown_items = set(events["item_id"]) - set(products["item_id"])
print(f"Unknown Product IDs: {len(unknown_items)}")

# 8. Final status
print("\n" + "=" * 60)
print("DATASET VALIDATION COMPLETED")
print("=" * 60)