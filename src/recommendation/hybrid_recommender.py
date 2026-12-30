import pickle
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"

print("=" * 60)
print("HYBRID PRODUCT RECOMMENDATION ENGINE")
print("=" * 60)

# Hybrid weights
COLLAB_WEIGHT = 0.60
CONTENT_WEIGHT = 0.40

# Load collaborative model
print("\n1. LOADING COLLABORATIVE MODEL")

with open(
    MODEL_DIR / "collaborative_filtering.pkl", "rb"
) as file:
    collaborative_model = pickle.load(file)

collaborative_similar = collaborative_model["similar_items"]

# Load content model
print("\n2. LOADING CONTENT MODEL")

with open(
    MODEL_DIR / "content_based.pkl", "rb"
) as file:
    content_model = pickle.load(file)

content_similarity = content_model["content_similarity"]
content_product_ids = content_model["product_ids"]
content_product_index = content_model["product_index"]

# Load product metadata
products = pd.read_csv(DATA_DIR / "products_clean.csv")

product_lookup = products.set_index("item_id").to_dict("index")


def normalize_scores(recommendations):
    """
    Normalize similarity scores between 0 and 1.
    """

    if not recommendations:
        return {}

    max_score = max(recommendations.values())

    if max_score <= 0:
        return {}

    return {
        item_id: score / max_score
        for item_id, score in recommendations.items()
    }


def get_content_recommendations(item_id, top_n=50):

    if item_id not in content_product_index:
        return {}

    index = content_product_index[item_id]

    similarity_row = content_similarity.getrow(index)

    indices = similarity_row.indices
    scores = similarity_row.data

    recommendations = {}

    for idx, score in zip(indices, scores):

        recommended_id = content_product_ids[idx]

        if recommended_id == item_id:
            continue

        recommendations[recommended_id] = float(score)

    sorted_recommendations = sorted(
        recommendations.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]

    return dict(sorted_recommendations)


def recommend(item_id, top_n=10):

    if item_id not in product_lookup:
        return []

    # Collaborative recommendations
    collaborative_raw = dict(
        collaborative_similar.get(item_id, [])
    )

    # Content recommendations
    content_raw = get_content_recommendations(
        item_id,
        top_n=50
    )

    # Normalize scores
    collaborative_scores = normalize_scores(
        collaborative_raw
    )

    content_scores = normalize_scores(
        content_raw
    )

    # Combine candidate products
    candidate_ids = (
        set(collaborative_scores.keys())
        | set(content_scores.keys())
    )

    hybrid_results = []

    for candidate_id in candidate_ids:

        collaborative_score = collaborative_scores.get(
            candidate_id, 0.0
        )

        content_score = content_scores.get(
            candidate_id, 0.0
        )

        hybrid_score = (
            COLLAB_WEIGHT * collaborative_score
            + CONTENT_WEIGHT * content_score
        )

        metadata = product_lookup.get(candidate_id)

        if metadata is None:
            continue

        hybrid_results.append({
            "item_id": candidate_id,
            "title": metadata["title"],
            "category": metadata["category"],
            "brand": metadata["brand"],
            "price": metadata["price"],
            "collaborative_score": round(
                collaborative_score, 4
            ),
            "content_score": round(
                content_score, 4
            ),
            "hybrid_score": round(
                hybrid_score, 4
            )
        })

    # Sort by hybrid score
    hybrid_results.sort(
        key=lambda x: x["hybrid_score"],
        reverse=True
    )

    return hybrid_results[:top_n]


# Test hybrid recommendation engine
print("\n3. TESTING HYBRID RECOMMENDATIONS")

test_item = "P00001"

results = recommend(test_item, top_n=10)

print(f"\nInput Product: {test_item}")

if results:

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Product ID: {result['item_id']}")
        print(f"Title: {result['title']}")
        print(f"Category: {result['category']}")
        print(f"Price: Rs. {result['price']}")
        print(
            f"Collaborative Score: "
            f"{result['collaborative_score']}"
        )
        print(
            f"Content Score: "
            f"{result['content_score']}"
        )
        print(
            f"Hybrid Score: "
            f"{result['hybrid_score']}"
        )

else:
    print("No recommendations found.")

print("\n" + "=" * 60)
print("HYBRID RECOMMENDATION ENGINE COMPLETED")
print("=" * 60)
