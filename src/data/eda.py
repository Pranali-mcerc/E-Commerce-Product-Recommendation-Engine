import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load processed datasets
products = pd.read_csv(DATA_DIR / "products_clean.csv")
events = pd.read_csv(DATA_DIR / "events_clean.csv")

events["ts"] = pd.to_datetime(events["ts"], utc=True)

print("=" * 60)
print("E-COMMERCE EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 1. Dataset overview
print("\n1. DATASET OVERVIEW")
print(f"Total Products: {len(products)}")
print(f"Total Users: {events['user_id'].nunique()}")
print(f"Total Interactions: {len(events)}")

# 2. Category-wise product distribution
print("\n2. CATEGORY-WISE PRODUCT DISTRIBUTION")
category_counts = products["category"].value_counts()
print(category_counts)

category_counts.plot(kind="bar", figsize=(10, 5))
plt.title("Products by Category")
plt.xlabel("Category")
plt.ylabel("Number of Products")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(REPORT_DIR / "category_distribution.png")
plt.close()

# 3. Price distribution
print("\n3. PRICE STATISTICS")
print(products["price"].describe())

plt.figure(figsize=(10, 5))
plt.hist(products["price"], bins=30)
plt.title("Product Price Distribution")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(REPORT_DIR / "price_distribution.png")
plt.close()

# 4. Event distribution
print("\n4. EVENT DISTRIBUTION")
event_counts = events["event"].value_counts()
print(event_counts)

event_counts.plot(kind="bar", figsize=(8, 5))
plt.title("User Interaction Distribution")
plt.xlabel("Event Type")
plt.ylabel("Number of Events")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(REPORT_DIR / "event_distribution.png")
plt.close()

# 5. Top 10 popular products
print("\n5. TOP 10 POPULAR PRODUCTS")
popular_products = (
    events.groupby("item_id")
    .size()
    .sort_values(ascending=False)
    .head(10)
)

print(popular_products)

popular_products.plot(kind="bar", figsize=(10, 5))
plt.title("Top 10 Most Interacted Products")
plt.xlabel("Product ID")
plt.ylabel("Number of Interactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(REPORT_DIR / "top_10_products.png")
plt.close()

# 6. User activity analysis
print("\n6. USER ACTIVITY ANALYSIS")
user_activity = events.groupby("user_id").size()

print(f"Average interactions per user: {user_activity.mean():.2f}")
print(f"Maximum interactions by one user: {user_activity.max()}")
print(f"Minimum interactions by one user: {user_activity.min()}")

# 7. Daily interaction trends
print("\n7. DAILY INTERACTION TRENDS")
events["date"] = events["ts"].dt.date
daily_events = events.groupby("date").size()

daily_events.plot(figsize=(12, 5))
plt.title("Daily User Interaction Trends")
plt.xlabel("Date")
plt.ylabel("Number of Interactions")
plt.tight_layout()
plt.savefig(REPORT_DIR / "daily_interaction_trends.png")
plt.close()

# 8. Save analysis summaries
category_counts.to_csv(REPORT_DIR / "category_summary.csv")
event_counts.to_csv(REPORT_DIR / "event_summary.csv")
popular_products.to_csv(REPORT_DIR / "popular_products.csv")

print("\n8. REPORT FILES GENERATED")
print(f"Reports directory: {REPORT_DIR}")

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)
