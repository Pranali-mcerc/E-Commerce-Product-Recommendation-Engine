import os
import pickle
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 70)
print("ITEM-BASED COLLABORATIVE FILTERING V2")
print("=" * 70)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

FEATURE_DIR = "data/v2/features"
MODEL_DIR = "models/v2"

os.makedirs(MODEL_DIR, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n1. LOADING FEATURE DATA")

user_item = pd.read_csv(
    f"{FEATURE_DIR}/user_item_features_v2.csv"
)

products = pd.read_csv(
    f"{FEATURE_DIR}/product_features_v2.csv"
)

print("User-Item Interactions:", user_item.shape)
print("Products:", products.shape)

# --------------------------------------------------
# 3. VALIDATE DATA
# --------------------------------------------------

print("\n2. VALIDATING DATA")

required_columns = [
    "user_id",
    "item_id",
    "interaction_score"
]

for column in required_columns:
    if column not in user_item.columns:
        raise ValueError(
            f"Missing column: {column}"
        )

if user_item.duplicated(
    subset=["user_id", "item_id"]
).any():
    raise ValueError(
        "Duplicate user-item pairs detected."
    )

print("Validation successful.")

# --------------------------------------------------
# 4. BUILD USER-ITEM MATRIX
# --------------------------------------------------

print("\n3. BUILDING USER-ITEM INTERACTION MATRIX")

users = sorted(
    user_item["user_id"].unique()
)

all_products = sorted(
    products["item_id"].unique()
)

user_to_index = {
    user: index
    for index, user in enumerate(users)
}

item_to_index = {
    item: index
    for index, item in enumerate(all_products)
}

row_indices = (
    user_item["user_id"]
    .map(user_to_index)
    .to_numpy()
)

column_indices = (
    user_item["item_id"]
    .map(item_to_index)
    .to_numpy()
)

interaction_values = (
    user_item["interaction_score"]
    .astype(np.float32)
    .to_numpy()
)

user_item_matrix = csr_matrix(
    (
        interaction_values,
        (row_indices, column_indices)
    ),
    shape=(
        len(users),
        len(all_products)
    ),
    dtype=np.float32
)

print("Matrix Shape:", user_item_matrix.shape)
print("Non-zero Interactions:", user_item_matrix.nnz)
print("Matrix Density:", round(
    user_item_matrix.nnz /
    (user_item_matrix.shape[0] *
     user_item_matrix.shape[1]),
    6
))

# --------------------------------------------------
# 5. BUILD ITEM-ITEM SIMILARITY
# --------------------------------------------------

print("\n4. COMPUTING ITEM-ITEM COSINE SIMILARITY")

item_user_matrix = user_item_matrix.T.tocsr()

similarity_matrix = cosine_similarity(
    item_user_matrix,
    dense_output=True
).astype(np.float32)

np.fill_diagonal(
    similarity_matrix,
    0
)

print(
    "Similarity Matrix Shape:",
    similarity_matrix.shape
)

print(
    "Similarity Matrix Memory:",
    round(
        similarity_matrix.nbytes / (1024 ** 2),
        2
    ),
    "MB"
)

# --------------------------------------------------
# 6. BUILD COLD-START MAPPING
# --------------------------------------------------

print("\n5. IDENTIFYING COLD-START PRODUCTS")

interacted_items = set(
    user_item["item_id"].unique()
)

cold_start_items = [
    item
    for item in all_products
    if item not in interacted_items
]

print("Total Products:", len(all_products))
print("Interacted Products:", len(interacted_items))
print("Cold-start Products:", len(cold_start_items))

# --------------------------------------------------
# 7. SIMILAR ITEM RETRIEVAL
# --------------------------------------------------

def get_similar_items(
    item_id,
    top_n=10
):
    """
    Retrieve the most similar products
    based on item-item collaborative filtering.
    """

    if item_id not in item_to_index:
        raise ValueError(
            f"Unknown item ID: {item_id}"
        )

    item_index = item_to_index[item_id]

    scores = similarity_matrix[item_index]

    top_indices = np.argsort(
        scores
    )[::-1][:top_n]

    results = []

    for index in top_indices:

        score = float(scores[index])

        if score <= 0:
            continue

        results.append({
            "item_id": all_products[index],
            "similarity_score": score
        })

    return results


# --------------------------------------------------
# 8. USER BASED RECOMMENDATION
# --------------------------------------------------

def recommend_for_user(
    user_id,
    top_n=10
):
    """
    Generate collaborative filtering recommendations
    while excluding previously interacted products.
    """

    if user_id not in user_to_index:
        raise ValueError(
            f"Unknown user ID: {user_id}"
        )

    user_index = user_to_index[user_id]

    user_vector = user_item_matrix.getrow(
        user_index
    )

    interacted_indices = user_vector.indices

    interacted_items = {
        all_products[index]
        for index in interacted_indices
    }

    candidate_scores = (
        user_vector @ similarity_matrix
    ).ravel()

    candidate_scores[interacted_indices] = 0

    top_indices = np.argsort(
        candidate_scores
    )[::-1]

    recommendations = []

    for index in top_indices:

        score = float(candidate_scores[index])

        if score <= 0:
            continue

        item_id = all_products[index]

        if item_id in interacted_items:
            continue

        recommendations.append({
            "item_id": item_id,
            "cf_score": score
        })

        if len(recommendations) >= top_n:
            break

    return recommendations


# --------------------------------------------------
# 9. SAVE MODEL
# --------------------------------------------------

print("\n6. SAVING COLLABORATIVE FILTERING MODEL")

model_bundle = {
    "similarity_matrix": similarity_matrix,
    "user_item_matrix": user_item_matrix,
    "users": users,
    "products": all_products,
    "user_to_index": user_to_index,
    "item_to_index": item_to_index,
    "cold_start_items": cold_start_items,
    "model_version": "V2"
}

model_path = (
    f"{MODEL_DIR}/collaborative_filtering_v2.pkl"
)

with open(
    model_path,
    "wb"
) as file:

    pickle.dump(
        model_bundle,
        file,
        protocol=pickle.HIGHEST_PROTOCOL
    )

print("Model saved:", model_path)

# --------------------------------------------------
# 10. TEST SIMILAR ITEM RETRIEVAL
# --------------------------------------------------

print("\n7. TESTING SIMILAR PRODUCT RETRIEVAL")

sample_item = all_products[0]

similar_items = get_similar_items(
    sample_item,
    top_n=10
)

print("\nSample Product:", sample_item)

print("\nTop 10 Similar Products:")

for result in similar_items:
    print(
        result["item_id"],
        "->",
        round(
            result["similarity_score"],
            4
        )
    )

# --------------------------------------------------
# 11. TEST USER RECOMMENDATIONS
# --------------------------------------------------

print("\n8. TESTING USER RECOMMENDATIONS")

sample_user = users[0]

recommendations = recommend_for_user(
    sample_user,
    top_n=10
)

print("\nSample User:", sample_user)

print("\nTop 10 Recommendations:")

for result in recommendations:
    print(
        result["item_id"],
        "->",
        round(
            result["cf_score"],
            4
        )
    )

# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 70)
print("COLLABORATIVE FILTERING V2 COMPLETED")
print("=" * 70)

print("Users:", len(users))
print("Products:", len(all_products))
print("Interactions:", user_item_matrix.nnz)
print("Cold-start Products:", len(cold_start_items))
print("Similarity Matrix:", similarity_matrix.shape)

print("\nMODEL SAVED SUCCESSFULLY!")
print("=" * 70)