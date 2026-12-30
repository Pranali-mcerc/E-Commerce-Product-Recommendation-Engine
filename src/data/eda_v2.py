import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 65)
print("E-COMMERCE DATASET V2 - EXPLORATORY DATA ANALYSIS")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD PROCESSED DATA
# --------------------------------------------------

DATA_DIR = "data/v2/processed"
REPORT_DIR = "reports/v2"

os.makedirs(REPORT_DIR, exist_ok=True)

products = pd.read_csv(
    f"{DATA_DIR}/products_clean_v2.csv"
)

events = pd.read_csv(
    f"{DATA_DIR}/events_clean_v2.csv"
)

users = pd.read_csv(
    f"{DATA_DIR}/user_features_v2.csv"
)

product_features = pd.read_csv(
    f"{DATA_DIR}/product_features_v2.csv"
)

print("\n1. DATASET OVERVIEW")
print("-" * 50)

print("Products:", products.shape)
print("Events:", events.shape)
print("Users:", users.shape)
print("Product Features:", product_features.shape)

# --------------------------------------------------
# 2. EVENT DISTRIBUTION
# --------------------------------------------------

print("\n2. EVENT DISTRIBUTION")

event_summary = (
    events["event"]
    .value_counts()
    .reset_index()
)

event_summary.columns = ["event", "count"]

event_summary["percentage"] = (
    event_summary["count"] /
    event_summary["count"].sum() * 100
)

print(event_summary.to_string(index=False))

event_summary.to_csv(
    f"{REPORT_DIR}/event_distribution_v2.csv",
    index=False
)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=event_summary,
    x="event",
    y="count"
)

plt.title("Interaction Event Distribution")
plt.xlabel("Event Type")
plt.ylabel("Number of Events")
plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/event_distribution_v2.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 3. CATEGORY DISTRIBUTION
# --------------------------------------------------

print("\n3. CATEGORY DISTRIBUTION")

category_summary = (
    products["category"]
    .value_counts()
    .reset_index()
)

category_summary.columns = [
    "category",
    "product_count"
]

print(category_summary.to_string(index=False))

category_summary.to_csv(
    f"{REPORT_DIR}/category_distribution_v2.csv",
    index=False
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=category_summary,
    x="category",
    y="product_count"
)

plt.title("Product Distribution by Category")
plt.xlabel("Category")
plt.ylabel("Number of Products")
plt.xticks(rotation=35)
plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/category_distribution_v2.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 4. PRODUCT POPULARITY ANALYSIS
# --------------------------------------------------

print("\n4. TOP 15 POPULAR PRODUCTS")

popularity_column = "total_interactions"

if popularity_column not in product_features.columns:
    raise ValueError(
        f"Missing required column: {popularity_column}"
    )

top_products = (
    product_features
    .sort_values(
        popularity_column,
        ascending=False
    )
    .head(15)
)

print(
    top_products[
        ["item_id", popularity_column]
    ].to_string(index=False)
)

top_products.to_csv(
    f"{REPORT_DIR}/top_15_products_v2.csv",
    index=False
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=top_products,
    x="total_interactions",
    y="item_id"
)

plt.title("Top 15 Products by Interaction Count")
plt.xlabel("Total Interactions")
plt.ylabel("Product ID")
plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/top_15_products_v2.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 5. USER ACTIVITY DISTRIBUTION
# --------------------------------------------------

print("\n5. USER ACTIVITY ANALYSIS")

# Correct column name from user_features_v2.csv
user_activity_column = "total_events"

if user_activity_column not in users.columns:
    raise ValueError(
        f"Missing required column: {user_activity_column}"
    )

print(
    users[user_activity_column].describe()
)

plt.figure(figsize=(10, 6))

sns.histplot(
    users[user_activity_column],
    bins=30,
    kde=True
)

plt.title("User Interaction Activity Distribution")
plt.xlabel("Total Events per User")
plt.ylabel("Number of Users")
plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/user_activity_distribution_v2.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 6. CATEGORY-WISE EVENT ANALYSIS
# --------------------------------------------------

print("\n6. CATEGORY-WISE EVENT ANALYSIS")

category_events = events.merge(
    products[["item_id", "category"]],
    on="item_id",
    how="left"
)

category_event_summary = pd.crosstab(
    category_events["category"],
    category_events["event"]
)

print(category_event_summary)

category_event_summary.to_csv(
    f"{REPORT_DIR}/category_event_summary_v2.csv"
)

category_event_summary.plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Category-wise Interaction Behaviour")
plt.xlabel("Product Category")
plt.ylabel("Number of Events")
plt.xticks(rotation=35)
plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/category_event_analysis_v2.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 7. COLD-START PRODUCT ANALYSIS
# --------------------------------------------------

print("\n7. COLD-START PRODUCT ANALYSIS")

if "is_cold_start" not in product_features.columns:
    raise ValueError(
        "Missing required column: is_cold_start"
    )

cold_start_count = int(
    product_features["is_cold_start"].sum()
)

total_products = len(product_features)

interacted_products = (
    total_products - cold_start_count
)

print("Total Products:", total_products)
print("Interacted Products:", interacted_products)
print("Cold-start Products:", cold_start_count)

cold_start_summary = pd.DataFrame({
    "product_status": [
        "Interacted Products",
        "Cold-start Products"
    ],
    "count": [
        interacted_products,
        cold_start_count
    ]
})

cold_start_summary.to_csv(
    f"{REPORT_DIR}/cold_start_summary_v2.csv",
    index=False
)

plt.figure(figsize=(8, 6))

plt.pie(
    cold_start_summary["count"],
    labels=cold_start_summary["product_status"],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Cold-start vs Interacted Products")
plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/cold_start_distribution_v2.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 8. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("V2 EXPLORATORY DATA ANALYSIS COMPLETED")
print("=" * 65)

print("Total Products:", total_products)
print("Total Events:", len(events))
print("Total Users:", len(users))
print("Interacted Products:", interacted_products)
print("Cold-start Products:", cold_start_count)

print("\nReports saved in:", REPORT_DIR)

print("\nGenerated Reports:")

for file in sorted(os.listdir(REPORT_DIR)):
    print("-", file)

print("\nALL EDA OPERATIONS COMPLETED SUCCESSFULLY!")
print("=" * 65)