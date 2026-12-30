import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from pathlib import Path

# Reproducibility
random.seed(42)
np.random.seed(42)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
NUM_PRODUCTS = 5000
NUM_USERS = 1000
NUM_EVENTS = 30000

categories = {
    "Electronics": ["Laptop", "Smartphone", "Headphones", "Keyboard"],
    "Fashion": ["T-Shirt", "Jeans", "Jacket", "Shoes"],
    "Home": ["Sofa", "Chair", "Table", "Lamp"],
    "Books": ["Novel", "Programming Book", "Science Book"],
    "Beauty": ["Face Wash", "Moisturizer", "Perfume"],
    "Sports": ["Football", "Cricket Bat", "Yoga Mat"],
    "Grocery": ["Rice", "Coffee", "Snacks"],
    "Gaming": ["Gaming Mouse", "Controller", "Gaming Chair"],
    "Accessories": ["Watch", "Wallet", "Sunglasses"],
    "Appliances": ["Mixer", "Refrigerator", "Air Conditioner"]
}

brands = [
    "Samsung", "Apple", "Sony", "HP", "Dell",
    "Nike", "Adidas", "Puma", "LG", "Lenovo",
    "Boat", "Philips", "Canon", "Logitech", "Asus"
]

# Generate products
products = []

for i in range(1, NUM_PRODUCTS + 1):

    category = random.choice(list(categories.keys()))
    title = random.choice(categories[category])

    products.append({
        "item_id": f"P{i:05d}",
        "title": f"{random.choice(brands)} {title} Model {i}",
        "category": category,
        "brand": random.choice(brands),
        "price": round(random.uniform(199, 99999), 2),
        "desc_text": f"Premium quality {title} in {category} category.",
        "tags": f"{category.lower()}, {title.lower()}, premium"
    })

products_df = pd.DataFrame(products)

# Generate user interactions
users = [f"U{i:04d}" for i in range(1, NUM_USERS + 1)]

events = []
event_types = ["view", "cart", "purchase"]
event_probabilities = [0.70, 0.20, 0.10]

start_date = datetime.now() - timedelta(days=90)

for _ in range(NUM_EVENTS):

    user_id = random.choice(users)

    item_id = random.choice(products_df["item_id"].tolist())

    event = np.random.choice(
        event_types,
        p=event_probabilities
    )

    timestamp = start_date + timedelta(
        seconds=random.randint(0, 90 * 24 * 60 * 60)
    )

    events.append({
        "user_id": user_id,
        "item_id": item_id,
        "event": event,
        "ts": timestamp
    })

events_df = pd.DataFrame(events)

events_df = events_df.sort_values("ts")

# Save datasets
products_df.to_csv(RAW_DIR / "products.csv", index=False)

events_df.to_csv(RAW_DIR / "events.csv", index=False)

print("\n" + "=" * 50)
print("E-COMMERCE DATASET GENERATED SUCCESSFULLY")
print("=" * 50)

print(f"Total Products: {len(products_df)}")
print(f"Total Users: {NUM_USERS}")
print(f"Total Interactions: {len(events_df)}")
print(f"Categories: {products_df['category'].nunique()}")

print("\nEvent Distribution:")
print(events_df["event"].value_counts())

print("\nSaved Files:")
print(RAW_DIR / "products.csv")
print(RAW_DIR / "events.csv")

print("\nDataset Preview:")
print(products_df.head())
print(events_df.head())