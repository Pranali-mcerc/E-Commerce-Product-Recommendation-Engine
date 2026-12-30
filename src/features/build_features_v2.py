import os
import numpy as np
import pandas as pd

print("=" * 70)
print("E-COMMERCE RECOMMENDATION ENGINE - FEATURE ENGINEERING V2")
print("=" * 70)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_DIR = "data/v2/processed"
FEATURE_DIR = "data/v2/features"

os.makedirs(FEATURE_DIR, exist_ok=True)

EVENT_WEIGHTS = {
    "view": 1,
    "cart": 3,
    "purchase": 5
}

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n1. LOADING PROCESSED DATA")

products = pd.read_csv(
    f"{DATA_DIR}/products_clean_v2.csv"
)

events = pd.read_csv(
    f"{DATA_DIR}/events_clean_v2.csv"
)

profiles = pd.read_csv(
    f"{DATA_DIR}/user_profiles_clean_v2.csv"
)

print("Products:", products.shape)
print("Events:", events.shape)
print("Profiles:", profiles.shape)

# --------------------------------------------------
# 3. DATA VALIDATION
# --------------------------------------------------

print("\n2. VALIDATING INPUT DATA")

required_product_columns = [
    "item_id",
    "category",
    "brand",
    "price"
]

required_event_columns = [
    "user_id",
    "item_id",
    "event",
    "ts"
]

required_profile_columns = [
    "user_id",
    "preferred_categories",
    "preferred_brands",
    "price_min",
    "price_max"
]

for col in required_product_columns:
    if col not in products.columns:
        raise ValueError(f"Missing product column: {col}")

for col in required_event_columns:
    if col not in events.columns:
        raise ValueError(f"Missing event column: {col}")

for col in required_profile_columns:
    if col not in profiles.columns:
        raise ValueError(f"Missing profile column: {col}")

products["price"] = pd.to_numeric(
    products["price"],
    errors="coerce"
)

events["ts"] = pd.to_datetime(
    events["ts"],
    utc=True,
    errors="coerce"
)

events = events.dropna(
    subset=["user_id", "item_id", "event", "ts"]
).copy()

products = products.dropna(
    subset=["item_id", "category", "brand", "price"]
).copy()

events["event_weight"] = (
    events["event"]
    .map(EVENT_WEIGHTS)
    .fillna(0)
)

if (events["event_weight"] == 0).any():
    raise ValueError("Unknown event types detected.")

print("Input validation successful.")

# --------------------------------------------------
# 4. USER LEVEL FEATURES
# --------------------------------------------------

print("\n3. BUILDING USER FEATURES")

user_features = (
    events.groupby("user_id")
    .agg(
        total_events=("event", "count"),
        unique_products=("item_id", "nunique"),
        total_views=("event", lambda x: (x == "view").sum()),
        total_carts=("event", lambda x: (x == "cart").sum()),
        total_purchases=("event", lambda x: (x == "purchase").sum()),
        total_event_weight=("event_weight", "sum"),
        first_interaction=("ts", "min"),
        last_interaction=("ts", "max")
    )
    .reset_index()
)

user_features["avg_event_weight"] = (
    user_features["total_event_weight"] /
    user_features["total_events"].clip(lower=1)
)

user_features["purchase_rate"] = (
    user_features["total_purchases"] /
    user_features["total_events"].clip(lower=1)
)

user_features["cart_rate"] = (
    user_features["total_carts"] /
    user_features["total_events"].clip(lower=1)
)

# Merge user profiles
user_features = user_features.merge(
    profiles,
    on="user_id",
    how="left"
)

print("User Features:", user_features.shape)

# --------------------------------------------------
# 5. PRODUCT LEVEL FEATURES
# --------------------------------------------------

print("\n4. BUILDING PRODUCT FEATURES")

product_activity = (
    events.groupby("item_id")
    .agg(
        total_interactions=("event", "count"),
        unique_users=("user_id", "nunique"),
        views=("event", lambda x: (x == "view").sum()),
        carts=("event", lambda x: (x == "cart").sum()),
        purchases=("event", lambda x: (x == "purchase").sum()),
        total_event_weight=("event_weight", "sum")
    )
    .reset_index()
)

# Preserve all products, including cold-start products
product_features = products.merge(
    product_activity,
    on="item_id",
    how="left"
)

numeric_columns = [
    "total_interactions",
    "unique_users",
    "views",
    "carts",
    "purchases",
    "total_event_weight"
]

product_features[numeric_columns] = (
    product_features[numeric_columns]
    .fillna(0)
)

product_features["is_cold_start"] = (
    product_features["total_interactions"] == 0
).astype(int)

product_features["purchase_rate"] = (
    product_features["purchases"] /
    product_features["total_interactions"].clip(lower=1)
)

product_features["cart_rate"] = (
    product_features["carts"] /
    product_features["total_interactions"].clip(lower=1)
)

product_features["popularity_score"] = (
    product_features["total_event_weight"]
)

product_features["log_popularity"] = np.log1p(
    product_features["popularity_score"]
)

print("Product Features:", product_features.shape)

# --------------------------------------------------
# 6. USER-ITEM INTERACTION FEATURES
# --------------------------------------------------

print("\n5. BUILDING USER-ITEM FEATURES")

user_item_features = (
    events.groupby(["user_id", "item_id"])
    .agg(
        interaction_count=("event", "count"),
        interaction_score=("event_weight", "sum"),
        view_count=("event", lambda x: (x == "view").sum()),
        cart_count=("event", lambda x: (x == "cart").sum()),
        purchase_count=("event", lambda x: (x == "purchase").sum()),
        last_interaction=("ts", "max")
    )
    .reset_index()
)

user_item_features["has_purchased"] = (
    user_item_features["purchase_count"] > 0
).astype(int)

print("User-Item Features:", user_item_features.shape)

# --------------------------------------------------
# 7. USER-CATEGORY PREFERENCE FEATURES
# --------------------------------------------------

print("\n6. BUILDING USER-CATEGORY PREFERENCE FEATURES")

user_category = events.merge(
    products[["item_id", "category"]],
    on="item_id",
    how="left"
)

user_category_features = (
    user_category.groupby(["user_id", "category"])
    .agg(
        category_interactions=("event", "count"),
        category_event_weight=("event_weight", "sum"),
        category_purchases=("event", lambda x: (x == "purchase").sum())
    )
    .reset_index()
)

user_category_features["category_preference_score"] = (
    user_category_features["category_event_weight"] /
    user_category_features.groupby("user_id")[
        "category_event_weight"
    ].transform("sum").clip(lower=1)
)

print("User-Category Features:", user_category_features.shape)

# --------------------------------------------------
# 8. USER-BRAND PREFERENCE FEATURES
# --------------------------------------------------

print("\n7. BUILDING USER-BRAND PREFERENCE FEATURES")

user_brand = events.merge(
    products[["item_id", "brand"]],
    on="item_id",
    how="left"
)

user_brand_features = (
    user_brand.groupby(["user_id", "brand"])
    .agg(
        brand_interactions=("event", "count"),
        brand_event_weight=("event_weight", "sum"),
        brand_purchases=("event", lambda x: (x == "purchase").sum())
    )
    .reset_index()
)

user_brand_features["brand_preference_score"] = (
    user_brand_features["brand_event_weight"] /
    user_brand_features.groupby("user_id")[
        "brand_event_weight"
    ].transform("sum").clip(lower=1)
)

print("User-Brand Features:", user_brand_features.shape)

# --------------------------------------------------
# 9. USER-ITEM PRODUCT AFFINITY FEATURES
# --------------------------------------------------

print("\n8. BUILDING USER-ITEM AFFINITY FEATURES")

affinity_features = user_item_features.merge(
    products[["item_id", "category", "brand", "price"]],
    on="item_id",
    how="left"
)

affinity_features = affinity_features.merge(
    user_category_features[
        ["user_id", "category", "category_preference_score"]
    ],
    on=["user_id", "category"],
    how="left"
)

affinity_features = affinity_features.merge(
    user_brand_features[
        ["user_id", "brand", "brand_preference_score"]
    ],
    on=["user_id", "brand"],
    how="left"
)

affinity_features = affinity_features.merge(
    profiles[
        ["user_id", "price_min", "price_max"]
    ],
    on="user_id",
    how="left"
)

affinity_features["category_preference_score"] = (
    affinity_features["category_preference_score"].fillna(0)
)

affinity_features["brand_preference_score"] = (
    affinity_features["brand_preference_score"].fillna(0)
)

affinity_features["price_affinity"] = (
    (affinity_features["price"] >= affinity_features["price_min"]) &
    (affinity_features["price"] <= affinity_features["price_max"])
).astype(int)

affinity_features["interaction_strength"] = (
    affinity_features["interaction_score"] /
    affinity_features.groupby("user_id")[
        "interaction_score"
    ].transform("max").clip(lower=1)
)

print("Affinity Features:", affinity_features.shape)

# --------------------------------------------------
# 10. SAVE FEATURE DATASETS
# --------------------------------------------------

print("\n9. SAVING FEATURE DATASETS")

output_files = {
    "user_features_v2.csv": user_features,
    "product_features_v2.csv": product_features,
    "user_item_features_v2.csv": user_item_features,
    "user_category_features_v2.csv": user_category_features,
    "user_brand_features_v2.csv": user_brand_features,
    "user_item_affinity_features_v2.csv": affinity_features
}

for filename, dataframe in output_files.items():

    path = os.path.join(
        FEATURE_DIR,
        filename
    )

    dataframe.to_csv(
        path,
        index=False
    )

    print(f"Saved: {path}")

# --------------------------------------------------
# 11. FEATURE SUMMARY
# --------------------------------------------------

print("\n10. FEATURE ENGINEERING SUMMARY")

print("-" * 60)

print("Total Users:", len(user_features))
print("Total Products:", len(product_features))
print("User-Item Pairs:", len(user_item_features))
print("User-Category Pairs:", len(user_category_features))
print("User-Brand Pairs:", len(user_brand_features))
print("Affinity Records:", len(affinity_features))

print(
    "Cold-start Products:",
    int(product_features["is_cold_start"].sum())
)

print("\nGenerated Feature Files:")

for filename in output_files:
    print("-", filename)

print("\n" + "=" * 70)
print("FEATURE ENGINEERING V2 COMPLETED SUCCESSFULLY")
print("=" * 70)