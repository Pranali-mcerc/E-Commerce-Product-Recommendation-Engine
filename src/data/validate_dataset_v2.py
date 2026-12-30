import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

RAW_DIR = BASE_DIR / "data" / "v2" / "raw"

PRODUCTS_PATH = RAW_DIR / "products_v2.csv"
EVENTS_PATH = RAW_DIR / "events_v2.csv"
PROFILES_PATH = RAW_DIR / "user_profiles_v2.csv"

# ============================================================
# 2. LOAD DATASETS
# ============================================================

print("\n" + "=" * 65)
print("E-COMMERCE DATASET V2 VALIDATION")
print("=" * 65)

products = pd.read_csv(PRODUCTS_PATH)
events = pd.read_csv(EVENTS_PATH)
profiles = pd.read_csv(PROFILES_PATH)

# ============================================================
# 3. DATASET DIMENSIONS
# ============================================================

print("\n1. DATASET DIMENSIONS")

print("Products:", products.shape)
print("Events:", events.shape)
print("User Profiles:", profiles.shape)

# ============================================================
# 4. REQUIRED COLUMNS
# ============================================================

print("\n2. REQUIRED COLUMN VALIDATION")

required_product_columns = [
    "item_id", "title", "category",
    "brand", "price", "desc_text", "tags"
]

required_event_columns = [
    "user_id", "item_id", "event", "ts"
]

required_profile_columns = [
    "user_id", "preferred_categories",
    "preferred_brands", "price_min", "price_max"
]

assert all(
    col in products.columns
    for col in required_product_columns
)

assert all(
    col in events.columns
    for col in required_event_columns
)

assert all(
    col in profiles.columns
    for col in required_profile_columns
)

print("All required columns present.")

# ============================================================
# 5. MISSING VALUE CHECK
# ============================================================

print("\n3. MISSING VALUE CHECK")

print("\nProducts:")
print(products.isnull().sum())

print("\nEvents:")
print(events.isnull().sum())

print("\nProfiles:")
print(profiles.isnull().sum())

assert products.isnull().sum().sum() == 0
assert events.isnull().sum().sum() == 0
assert profiles.isnull().sum().sum() == 0

# ============================================================
# 6. DUPLICATE CHECK
# ============================================================

print("\n4. DUPLICATE CHECK")

print(
    "Duplicate Product IDs:",
    products["item_id"].duplicated().sum()
)

print(
    "Duplicate Event Rows:",
    events.duplicated().sum()
)

print(
    "Duplicate User Profiles:",
    profiles["user_id"].duplicated().sum()
)

assert products["item_id"].is_unique
assert profiles["user_id"].is_unique
assert events.duplicated().sum() == 0

# ============================================================
# 7. UNIQUE ENTITY CHECK
# ============================================================

print("\n5. UNIQUE ENTITY CHECK")

print(
    "Unique Products:",
    products["item_id"].nunique()
)

print(
    "Unique Users in Events:",
    events["user_id"].nunique()
)

print(
    "Unique User Profiles:",
    profiles["user_id"].nunique()
)

print(
    "Unique Interacted Products:",
    events["item_id"].nunique()
)

# ============================================================
# 8. UNKNOWN ID CHECK
# ============================================================

print("\n6. UNKNOWN ID CHECK")

unknown_products = (
    set(events["item_id"])
    - set(products["item_id"])
)

unknown_users = (
    set(events["user_id"])
    - set(profiles["user_id"])
)

print("Unknown Product IDs:", len(unknown_products))
print("Unknown User IDs:", len(unknown_users))

assert len(unknown_products) == 0
assert len(unknown_users) == 0

# ============================================================
# 9. EVENT VALIDATION
# ============================================================

print("\n7. EVENT VALIDATION")

print(events["event"].value_counts())

allowed_events = {
    "view", "cart", "purchase"
}

invalid_events = (
    set(events["event"].unique())
    - allowed_events
)

print("Invalid Events:", len(invalid_events))

assert len(invalid_events) == 0

# ============================================================
# 10. PRICE VALIDATION
# ============================================================

print("\n8. PRICE VALIDATION")

print(products["price"].describe())

assert (products["price"] > 0).all()

assert (
    profiles["price_min"]
    < profiles["price_max"]
).all()

# ============================================================
# 11. TIMESTAMP VALIDATION
# ============================================================

print("\n9. TIMESTAMP VALIDATION")

events["ts"] = pd.to_datetime(
    events["ts"],
    utc=True,
    errors="coerce"
)

print("Invalid Timestamps:", events["ts"].isna().sum())

print("Earliest Event:", events["ts"].min())
print("Latest Event:", events["ts"].max())

assert events["ts"].notna().all()

# ============================================================
# 12. COLD-START VALIDATION
# ============================================================

print("\n10. COLD-START VALIDATION")

interacted_items = set(
    events["item_id"].unique()
)

all_items = set(
    products["item_id"].unique()
)

cold_start_items = all_items - interacted_items

print("Total Catalog Products:", len(all_items))
print("Interacted Products:", len(interacted_items))
print("Cold-start Products:", len(cold_start_items))

assert len(cold_start_items) == 50

# ============================================================
# 13. USER ACTIVITY ANALYSIS
# ============================================================

print("\n11. USER ACTIVITY ANALYSIS")

user_activity = events.groupby(
    "user_id"
).size()

print(user_activity.describe())

# ============================================================
# 14. CATEGORY DISTRIBUTION
# ============================================================

print("\n12. CATEGORY DISTRIBUTION")

category_distribution = events.merge(
    products[["item_id", "category"]],
    on="item_id"
)["category"].value_counts()

print(category_distribution)

# ============================================================
# 15. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("FINAL VALIDATION RESULT")
print("=" * 65)

print("Dataset Dimensions       : PASSED")
print("Required Columns         : PASSED")
print("Missing Values           : PASSED")
print("Duplicate Checks         : PASSED")
print("Unknown IDs              : PASSED")
print("Event Validation         : PASSED")
print("Price Validation         : PASSED")
print("Timestamp Validation     : PASSED")
print("Cold-start Validation    : PASSED")

print("\nALL DATASET V2 VALIDATION CHECKS PASSED!")
print("=" * 65)