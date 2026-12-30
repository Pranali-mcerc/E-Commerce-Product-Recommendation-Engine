import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
FEATURE_DIR = BASE_DIR / "data" / "processed" / "features"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("E-COMMERCE FEATURE ENGINEERING")
print("=" * 60)

# Load processed datasets
products = pd.read_csv(DATA_DIR / "products_clean.csv")
events = pd.read_csv(DATA_DIR / "events_clean.csv")

events["ts"] = pd.to_datetime(events["ts"], utc=True)

# 1. Event weights
print("\n1. CREATING EVENT WEIGHTS")

event_weights = {
    "view": 1,
    "cart": 3,
    "purchase": 5
}

events["event_weight"] = events["event"].map(event_weights)

# 2. User interaction features
print("\n2. CREATING USER FEATURES")

user_features = (
    events.groupby("user_id")
    .agg(
        total_interactions=("item_id", "count"),
        unique_products=("item_id", "nunique"),
        total_views=("event", lambda x: (x == "view").sum()),
        total_carts=("event", lambda x: (x == "cart").sum()),
        total_purchases=("event", lambda x: (x == "purchase").sum()),
        avg_event_weight=("event_weight", "mean")
    )
    .reset_index()
)

# 3. Product popularity features
print("\n3. CREATING PRODUCT FEATURES")

product_features = (
    events.groupby("item_id")
    .agg(
        total_interactions=("user_id", "count"),
        unique_users=("user_id", "nunique"),
        views=("event", lambda x: (x == "view").sum()),
        carts=("event", lambda x: (x == "cart").sum()),
        purchases=("event", lambda x: (x == "purchase").sum()),
        popularity_score=("event_weight", "sum")
    )
    .reset_index()
)

# 4. Product metadata features
print("\n4. ADDING PRODUCT METADATA")

product_features = product_features.merge(
    products[["item_id", "category", "brand", "price"]],
    on="item_id",
    how="left"
)

# 5. User-item interaction features
print("\n5. CREATING USER-ITEM FEATURES")

user_item_features = (
    events.groupby(["user_id", "item_id"])
    .agg(
        interaction_count=("event", "count"),
        interaction_score=("event_weight", "sum"),
        last_interaction=("ts", "max")
    )
    .reset_index()
)

# 6. Save feature datasets
print("\n6. SAVING FEATURE DATASETS")

user_features.to_csv(
    FEATURE_DIR / "user_features.csv",
    index=False
)

product_features.to_csv(
    FEATURE_DIR / "product_features.csv",
    index=False
)

user_item_features.to_csv(
    FEATURE_DIR / "user_item_features.csv",
    index=False
)

# 7. Summary
print("\n7. FEATURE ENGINEERING SUMMARY")

print(f"User Features: {user_features.shape}")
print(f"Product Features: {product_features.shape}")
print(f"User-Item Features: {user_item_features.shape}")

print("\nGenerated Files:")
print(FEATURE_DIR / "user_features.csv")
print(FEATURE_DIR / "product_features.csv")
print(FEATURE_DIR / "user_item_features.csv")

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
print("=" * 60)
