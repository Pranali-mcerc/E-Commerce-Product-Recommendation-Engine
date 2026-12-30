import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "data" / "v2" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. CONFIGURATION
# ============================================================

NUM_PRODUCTS = 5000
NUM_USERS = 1000
NUM_EVENTS = 50000

NUM_COLD_START_PRODUCTS = 50

EXPLORATION_RATE = 0.12

START_DATE = (
    datetime.now(timezone.utc)
    - timedelta(days=90)
)

EVENT_TYPES = ["view", "cart", "purchase"]

# ============================================================
# 3. PRODUCT CATEGORIES
# ============================================================

categories = {
    "Electronics": [
        "Laptop", "Smartphone", "Headphones", "Keyboard"
    ],
    "Fashion": [
        "T-Shirt", "Jeans", "Jacket", "Shoes"
    ],
    "Home": [
        "Sofa", "Chair", "Table", "Lamp"
    ],
    "Books": [
        "Novel", "Programming Book", "Science Book"
    ],
    "Beauty": [
        "Face Wash", "Moisturizer", "Perfume"
    ],
    "Sports": [
        "Football", "Cricket Bat", "Yoga Mat"
    ],
    "Grocery": [
        "Rice", "Coffee", "Snacks"
    ],
    "Gaming": [
        "Gaming Mouse", "Controller", "Gaming Chair"
    ],
    "Accessories": [
        "Watch", "Wallet", "Sunglasses"
    ],
    "Appliances": [
        "Mixer", "Refrigerator", "Air Conditioner"
    ]
}

brands = [
    "Samsung", "Apple", "Sony", "HP", "Dell",
    "Nike", "Adidas", "Puma", "LG", "Lenovo",
    "Boat", "Philips", "Canon", "Logitech", "Asus"
]

category_names = list(categories.keys())

# ============================================================
# 4. GENERATE PRODUCT CATALOG
# ============================================================

print("\nGenerating product catalog...", flush=True)

products = []

for i in range(1, NUM_PRODUCTS + 1):

    category = random.choice(category_names)

    product_type = random.choice(
        categories[category]
    )

    brand = random.choice(brands)

    products.append({

        "item_id": f"P{i:05d}",

        "title": (
            f"{brand} {product_type} Model {i}"
        ),

        "category": category,

        "brand": brand,

        "price": round(
            random.uniform(199, 99999),
            2
        ),

        "desc_text": (
            f"Premium quality {product_type} "
            f"in {category} category by {brand}."
        ),

        "tags": (
            f"{category.lower()}, "
            f"{product_type.lower()}, "
            f"{brand.lower()}"
        )
    })

products_df = pd.DataFrame(products)

# ============================================================
# 5. RESERVE COLD-START PRODUCTS
# ============================================================

cold_start_items = set(
    products_df["item_id"].tail(
        NUM_COLD_START_PRODUCTS
    )
)

eligible_products = products_df.iloc[
    :NUM_PRODUCTS - NUM_COLD_START_PRODUCTS
].copy()

product_ids = eligible_products[
    "item_id"
].to_numpy()

product_categories = eligible_products[
    "category"
].to_numpy()

product_brands = eligible_products[
    "brand"
].to_numpy()

product_prices = eligible_products[
    "price"
].to_numpy()

NUM_ELIGIBLE_PRODUCTS = len(product_ids)

# ============================================================
# 6. GENERATE USER PREFERENCE PROFILES
# ============================================================

print("Generating user preference profiles...", flush=True)

users = [
    f"U{i:04d}"
    for i in range(1, NUM_USERS + 1)
]

user_profiles = {}

for user_id in users:

    preferred_categories = random.sample(
        category_names,
        random.randint(2, 3)
    )

    preferred_brands = random.sample(
        brands,
        random.randint(2, 4)
    )

    price_min = random.uniform(
        500,
        20000
    )

    price_max = random.uniform(
        30000,
        99999
    )

    user_profiles[user_id] = {

        "preferred_categories": preferred_categories,

        "preferred_brands": preferred_brands,

        "price_min": price_min,

        "price_max": price_max
    }

# ============================================================
# 7. PRECOMPUTE USER PRODUCT PROBABILITIES
# ============================================================

print("Optimizing personalized product selection...", flush=True)

user_cumulative_probabilities = {}

user_affinity_masks = {}

for user_id, profile in user_profiles.items():

    category_match = np.isin(
        product_categories,
        profile["preferred_categories"]
    )

    brand_match = np.isin(
        product_brands,
        profile["preferred_brands"]
    )

    price_match = (

        (product_prices >= profile["price_min"])

        &

        (product_prices <= profile["price_max"])

    )

    # Personalized product weights

    weights = (

        1.0

        + 4.0 * category_match.astype(float)

        + 2.0 * brand_match.astype(float)

        + 1.5 * price_match.astype(float)

    )

    probabilities = (
        weights / weights.sum()
    )

    cumulative = np.cumsum(
        probabilities
    )

    # Ensure final cumulative probability is exactly 1

    cumulative[-1] = 1.0

    user_cumulative_probabilities[user_id] = (
        cumulative
    )

    user_affinity_masks[user_id] = (
        category_match,
        brand_match,
        price_match
    )

# ============================================================
# 8. OPTIMIZED PRODUCT SELECTION
# ============================================================

def select_product(user_id):

    cumulative = user_cumulative_probabilities[
        user_id
    ]

    random_value = np.random.random()

    selected_index = np.searchsorted(
        cumulative,
        random_value,
        side="right"
    )

    selected_index = min(
        selected_index,
        NUM_ELIGIBLE_PRODUCTS - 1
    )

    return selected_index


# ============================================================
# 9. GENERATE INTERACTION EVENTS
# ============================================================

print("Generating 50,000 interaction events...", flush=True)

events = []

exploration_count = 0

for event_number in range(NUM_EVENTS):

    user_id = random.choice(users)

    # --------------------------------------------------------
    # Product selection
    # --------------------------------------------------------

    if random.random() < EXPLORATION_RATE:

        # Random exploration

        selected_index = random.randrange(
            NUM_ELIGIBLE_PRODUCTS
        )

        exploration_count += 1

    else:

        # Personalized recommendation preference

        selected_index = select_product(
            user_id
        )

    item_id = product_ids[selected_index]

    # --------------------------------------------------------
    # User-product affinity
    # --------------------------------------------------------

    category_match, brand_match, price_match = (
        user_affinity_masks[user_id]
    )

    affinity = (

        int(category_match[selected_index])

        +

        int(brand_match[selected_index])

        +

        int(price_match[selected_index])

    )

    # --------------------------------------------------------
    # Behaviour-based event probabilities
    # --------------------------------------------------------

    if affinity == 0:

        event_probabilities = [
            0.88, 0.10, 0.02
        ]

    elif affinity == 1:

        event_probabilities = [
            0.78, 0.17, 0.05
        ]

    elif affinity == 2:

        event_probabilities = [
            0.68, 0.22, 0.10
        ]

    else:

        event_probabilities = [
            0.58, 0.27, 0.15
        ]

    event = np.random.choice(
        EVENT_TYPES,
        p=event_probabilities
    )

    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    timestamp = START_DATE + timedelta(
        seconds=random.randint(
            0,
            90 * 24 * 60 * 60
        )
    )

    events.append({

        "user_id": user_id,

        "item_id": item_id,

        "event": event,

        "ts": timestamp

    })

    if (event_number + 1) % 10000 == 0:

        print(
            f"Generated {event_number + 1:,} events",
            flush=True
        )

# ============================================================
# 10. CREATE EVENTS DATAFRAME
# ============================================================

events_df = pd.DataFrame(events)

events_df = events_df.sort_values(
    "ts"
).reset_index(drop=True)

# ============================================================
# 11. CREATE USER PROFILE DATAFRAME
# ============================================================

profile_rows = []

for user_id, profile in user_profiles.items():

    profile_rows.append({

        "user_id": user_id,

        "preferred_categories": ",".join(
            profile["preferred_categories"]
        ),

        "preferred_brands": ",".join(
            profile["preferred_brands"]
        ),

        "price_min": round(
            profile["price_min"],
            2
        ),

        "price_max": round(
            profile["price_max"],
            2
        )

    })

profiles_df = pd.DataFrame(
    profile_rows
)

# ============================================================
# 12. DATA QUALITY VALIDATION
# ============================================================

print("\nValidating generated datasets...", flush=True)

assert len(products_df) == NUM_PRODUCTS

assert len(events_df) == NUM_EVENTS

assert len(profiles_df) == NUM_USERS

assert events_df["item_id"].isin(
    products_df["item_id"]
).all()

assert not events_df["item_id"].isin(
    cold_start_items
).any()

assert events_df.isnull().sum().sum() == 0

assert products_df.isnull().sum().sum() == 0

assert profiles_df.isnull().sum().sum() == 0

# ============================================================
# 13. SAVE DATASETS
# ============================================================

print("Saving datasets...", flush=True)

products_path = (
    OUTPUT_DIR / "products_v2.csv"
)

events_path = (
    OUTPUT_DIR / "events_v2.csv"
)

profiles_path = (
    OUTPUT_DIR / "user_profiles_v2.csv"
)

products_df.to_csv(
    products_path,
    index=False
)

events_df.to_csv(
    events_path,
    index=False
)

profiles_df.to_csv(
    profiles_path,
    index=False
)

# ============================================================
# 14. FINAL DATASET REPORT
# ============================================================

print("\n" + "=" * 65)

print("E-COMMERCE RECOMMENDATION DATASET V2")

print("=" * 65)

print(
    f"Total Products       : {len(products_df):,}"
)

print(
    f"Total Users          : {NUM_USERS:,}"
)

print(
    f"Total Events         : {len(events_df):,}"
)

print(
    f"Categories           : {products_df['category'].nunique()}"
)

print(
    f"Brands               : {products_df['brand'].nunique()}"
)

print(
    f"Cold-start Products  : {len(cold_start_items)}"
)

print(
    f"Exploration Events   : {exploration_count:,}"
)

print(
    f"Exploration Rate     : {exploration_count / NUM_EVENTS * 100:.2f}%"
)

print("\nEvent Distribution:")

print(
    events_df["event"].value_counts()
)

print("\nUnique Interacted Products:")

print(
    events_df["item_id"].nunique()
)

print("\nCategory Distribution:")

category_distribution = events_df.merge(

    products_df[
        ["item_id", "category"]
    ],

    on="item_id"

)["category"].value_counts()

print(category_distribution)

print("\nCold-start Verification:")

cold_start_interactions = events_df[
    "item_id"
].isin(cold_start_items).sum()

print(
    "Cold-start products with interactions:",
    cold_start_interactions
)

print("\nSaved Files:")

print(products_path)

print(events_path)

print(profiles_path)

print("\nAll validation checks PASSED!")

print("DATASET V2 GENERATED SUCCESSFULLY!")

print("=" * 65)