import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

RAW_DIR = BASE_DIR / "data" / "v2" / "raw"

PROCESSED_DIR = BASE_DIR / "data" / "v2" / "processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 65)
print("E-COMMERCE DATASET V2 PREPROCESSING")
print("=" * 65)

products = pd.read_csv(
    RAW_DIR / "products_v2.csv"
)

events = pd.read_csv(
    RAW_DIR / "events_v2.csv"
)

profiles = pd.read_csv(
    RAW_DIR / "user_profiles_v2.csv"
)

print("\nRaw Dataset Dimensions")

print("Products:", products.shape)
print("Events:", events.shape)
print("Profiles:", profiles.shape)

# ============================================================
# 3. PRODUCT CLEANING
# ============================================================

print("\n1. CLEANING PRODUCT DATA")

products = products.drop_duplicates(
    subset=["item_id"]
).copy()

products["item_id"] = (
    products["item_id"]
    .astype(str)
    .str.strip()
)

products["title"] = (
    products["title"]
    .astype(str)
    .str.strip()
)

products["category"] = (
    products["category"]
    .astype(str)
    .str.strip()
)

products["brand"] = (
    products["brand"]
    .astype(str)
    .str.strip()
)

products["desc_text"] = (
    products["desc_text"]
    .fillna("")
    .astype(str)
    .str.strip()
)

products["tags"] = (
    products["tags"]
    .fillna("")
    .astype(str)
    .str.strip()
)

products["price"] = pd.to_numeric(
    products["price"],
    errors="coerce"
)

products = products.dropna(
    subset=[
        "item_id",
        "title",
        "category",
        "brand",
        "price"
    ]
)

products = products[
    products["price"] > 0
].copy()

products = products.reset_index(
    drop=True
)

print("Clean Products:", len(products))

# ============================================================
# 4. EVENT CLEANING
# ============================================================

print("\n2. CLEANING EVENT DATA")

events = events.drop_duplicates().copy()

events["user_id"] = (
    events["user_id"]
    .astype(str)
    .str.strip()
)

events["item_id"] = (
    events["item_id"]
    .astype(str)
    .str.strip()
)

events["event"] = (
    events["event"]
    .astype(str)
    .str.lower()
    .str.strip()
)

events["ts"] = pd.to_datetime(
    events["ts"],
    utc=True,
    errors="coerce"
)

events = events.dropna(
    subset=[
        "user_id",
        "item_id",
        "event",
        "ts"
    ]
)

allowed_events = [
    "view",
    "cart",
    "purchase"
]

events = events[
    events["event"].isin(
        allowed_events
    )
].copy()

# Remove unknown product references

valid_products = set(
    products["item_id"]
)

events = events[
    events["item_id"].isin(
        valid_products
    )
].copy()

# Remove unknown users

valid_users = set(
    profiles["user_id"].astype(str)
)

events = events[
    events["user_id"].isin(
        valid_users
    )
].copy()

events = events.sort_values(
    "ts"
).reset_index(drop=True)

print("Clean Events:", len(events))

# ============================================================
# 5. USER PROFILE CLEANING
# ============================================================

print("\n3. CLEANING USER PROFILES")

profiles = profiles.drop_duplicates(
    subset=["user_id"]
).copy()

profiles["user_id"] = (
    profiles["user_id"]
    .astype(str)
    .str.strip()
)

profiles["price_min"] = pd.to_numeric(
    profiles["price_min"],
    errors="coerce"
)

profiles["price_max"] = pd.to_numeric(
    profiles["price_max"],
    errors="coerce"
)

profiles = profiles.dropna(
    subset=[
        "user_id",
        "preferred_categories",
        "preferred_brands",
        "price_min",
        "price_max"
    ]
)

profiles = profiles[
    profiles["price_min"] < profiles["price_max"]
].copy()

profiles["preferred_categories"] = (
    profiles["preferred_categories"]
    .astype(str)
    .str.strip()
)

profiles["preferred_brands"] = (
    profiles["preferred_brands"]
    .astype(str)
    .str.strip()
)

profiles = profiles.reset_index(
    drop=True
)

print("Clean Profiles:", len(profiles))

# ============================================================
# 6. EVENT WEIGHT ENGINEERING
# ============================================================

print("\n4. EVENT WEIGHT ENGINEERING")

EVENT_WEIGHTS = {
    "view": 1,
    "cart": 3,
    "purchase": 5
}

events["event_weight"] = (
    events["event"].map(
        EVENT_WEIGHTS
    )
)

assert events["event_weight"].notna().all()

# ============================================================
# 7. TIMESTAMP FEATURES
# ============================================================

print("\n5. TIMESTAMP FEATURE ENGINEERING")

events["event_date"] = (
    events["ts"].dt.date
)

events["event_hour"] = (
    events["ts"].dt.hour
)

events["event_day"] = (
    events["ts"].dt.dayofweek
)

events["event_month"] = (
    events["ts"].dt.month
)

events["is_weekend"] = (
    events["event_day"].isin([5, 6]).astype(int)
)

# ============================================================
# 8. USER ACTIVITY SUMMARY
# ============================================================

print("\n6. USER ACTIVITY SUMMARY")

user_activity = events.groupby(
    "user_id"
).agg(
    total_events=("event", "count"),
    unique_products=("item_id", "nunique"),
    total_views=(
        "event",
        lambda x: (x == "view").sum()
    ),
    total_carts=(
        "event",
        lambda x: (x == "cart").sum()
    ),
    total_purchases=(
        "event",
        lambda x: (x == "purchase").sum()
    ),
    total_event_weight=(
        "event_weight",
        "sum"
    )
).reset_index()

user_activity["avg_event_weight"] = (
    user_activity["total_event_weight"]
    / user_activity["total_events"]
)

# ============================================================
# 9. PRODUCT ACTIVITY SUMMARY
# ============================================================

print("\n7. PRODUCT ACTIVITY SUMMARY")

product_activity = events.groupby(
    "item_id"
).agg(
    total_interactions=("event", "count"),
    unique_users=("user_id", "nunique"),
    total_views=(
        "event",
        lambda x: (x == "view").sum()
    ),
    total_carts=(
        "event",
        lambda x: (x == "cart").sum()
    ),
    total_purchases=(
        "event",
        lambda x: (x == "purchase").sum()
    ),
    total_event_weight=(
        "event_weight",
        "sum"
    )
).reset_index()

# ============================================================
# 10. MERGE PRODUCT METADATA
# ============================================================

print("\n8. MERGING PRODUCT METADATA")

product_features = products.merge(
    product_activity,
    on="item_id",
    how="left"
)

numeric_columns = [
    "total_interactions",
    "unique_users",
    "total_views",
    "total_carts",
    "total_purchases",
    "total_event_weight"
]

product_features[numeric_columns] = (
    product_features[numeric_columns]
    .fillna(0)
)

product_features["is_cold_start"] = (
    product_features["total_interactions"] == 0
).astype(int)

# ============================================================
# 11. MERGE USER PROFILE WITH ACTIVITY
# ============================================================

print("\n9. MERGING USER ACTIVITY")

user_features = profiles.merge(
    user_activity,
    on="user_id",
    how="left"
)

activity_columns = [
    "total_events",
    "unique_products",
    "total_views",
    "total_carts",
    "total_purchases",
    "total_event_weight",
    "avg_event_weight"
]

user_features[activity_columns] = (
    user_features[activity_columns]
    .fillna(0)
)

# ============================================================
# 12. SAVE PROCESSED DATA
# ============================================================

print("\n10. SAVING PROCESSED DATA")

products_path = (
    PROCESSED_DIR / "products_clean_v2.csv"
)

events_path = (
    PROCESSED_DIR / "events_clean_v2.csv"
)

profiles_path = (
    PROCESSED_DIR / "user_profiles_clean_v2.csv"
)

user_features_path = (
    PROCESSED_DIR / "user_features_v2.csv"
)

product_features_path = (
    PROCESSED_DIR / "product_features_v2.csv"
)

products.to_csv(
    products_path,
    index=False
)

events.to_csv(
    events_path,
    index=False
)

profiles.to_csv(
    profiles_path,
    index=False
)

user_features.to_csv(
    user_features_path,
    index=False
)

product_features.to_csv(
    product_features_path,
    index=False
)

# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)

print("PREPROCESSING COMPLETED SUCCESSFULLY")

print("=" * 65)

print("Products:", products.shape)
print("Events:", events.shape)
print("Profiles:", profiles.shape)

print(
    "User Features:",
    user_features.shape
)

print(
    "Product Features:",
    product_features.shape
)

print(
    "Cold-start Products:",
    product_features["is_cold_start"].sum()
)

print("\nEvent Weight Distribution:")

print(
    events.groupby("event")[
        "event_weight"
    ].agg(["count", "mean"])
)

print("\nSaved Files:")

print(products_path)
print(events_path)
print(profiles_path)
print(user_features_path)
print(product_features_path)

print("\nALL PREPROCESSING OPERATIONS COMPLETED!")
print("=" * 65)