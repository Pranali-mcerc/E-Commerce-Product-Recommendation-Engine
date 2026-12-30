import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
FEATURE_DIR = DATA_DIR / "features"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("ITEM-BASED COLLABORATIVE FILTERING")
print("=" * 60)

# 1. Load interaction data
print("\n1. LOADING INTERACTION DATA")

events = pd.read_csv(DATA_DIR / "events_clean.csv")

event_weights = {
    "view": 1,
    "cart": 3,
    "purchase": 5
}

events["weight"] = events["event"].map(event_weights)

# Aggregate repeated user-item interactions
interactions = (
    events.groupby(["user_id", "item_id"])["weight"]
    .sum()
    .reset_index()
)

print(f"Unique User-Item Pairs: {len(interactions)}")

# 2. Create interaction matrix
print("\n2. BUILDING USER-ITEM MATRIX")

user_ids = sorted(interactions["user_id"].unique())
item_ids = sorted(interactions["item_id"].unique())

user_map = {user: idx for idx, user in enumerate(user_ids)}
item_map = {item: idx for idx, item in enumerate(item_ids)}

rows = interactions["user_id"].map(user_map).to_numpy()
cols = interactions["item_id"].map(item_map).to_numpy()
values = interactions["weight"].to_numpy(dtype=float)

interaction_matrix = csr_matrix(
    (values, (rows, cols)),
    shape=(len(user_ids), len(item_ids))
)

print(f"Matrix Shape: {interaction_matrix.shape}")
print(f"Matrix Non-Zero Values: {interaction_matrix.nnz}")

# 3. Calculate item-item cosine similarity
print("\n3. CALCULATING ITEM SIMILARITY")

item_similarity = cosine_similarity(
    interaction_matrix.T,
    dense_output=False
)

print(f"Similarity Matrix Shape: {item_similarity.shape}")

# 4. Generate top 50 similar products
print("\n4. GENERATING TOP SIMILAR PRODUCTS")

top_k = 50
similar_items = {}

for item_idx, item_id in enumerate(item_ids):

    row = item_similarity.getrow(item_idx)

    indices = row.indices
    scores = row.data

    valid = indices != item_idx
    indices = indices[valid]
    scores = scores[valid]

    if len(scores) == 0:
        similar_items[item_id] = []
        continue

    top_indices = np.argsort(scores)[::-1][:top_k]

    recommendations = [
        (item_ids[indices[i]], float(scores[i]))
        for i in top_indices
    ]

    similar_items[item_id] = recommendations

print(f"Products Processed: {len(similar_items)}")

# 5. Save recommendation model
print("\n5. SAVING MODEL")

model_data = {
    "user_ids": user_ids,
    "item_ids": item_ids,
    "user_map": user_map,
    "item_map": item_map,
    "interaction_matrix": interaction_matrix,
    "similar_items": similar_items
}

with open(MODEL_DIR / "collaborative_filtering.pkl", "wb") as file:
    pickle.dump(model_data, file)

print("Model saved successfully.")

# 6. Recommendation function
def recommend_similar_products(item_id, top_n=10):

    if item_id not in similar_items:
        return []

    return similar_items[item_id][:top_n]


# 7. Test recommendation engine
print("\n6. TESTING RECOMMENDATION ENGINE")

test_item = item_ids[0]

recommendations = recommend_similar_products(
    test_item,
    top_n=10
)

print(f"\nInput Product: {test_item}")
print("\nTop 10 Similar Products:")

for rank, (recommended_item, score) in enumerate(
    recommendations, start=1
):
    print(
        f"{rank}. Product: {recommended_item} | "
        f"Similarity: {score:.4f}"
    )

print("\n" + "=" * 60)
print("COLLABORATIVE FILTERING COMPLETED SUCCESSFULLY")
print("=" * 60)
