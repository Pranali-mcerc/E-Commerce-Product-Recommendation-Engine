import pickle
import numpy as np
import pandas as pd

from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

MODEL_DIR = BASE_DIR / "models" / "v2"
DATA_DIR = BASE_DIR / "data" / "v2" / "processed"

COLLAB_WEIGHT = 0.60
CONTENT_WEIGHT = 0.40

COLLAB_TOP_K = 100
CONTENT_TOP_K = 100

MIN_SCORE = 0.0


print("=" * 70)
print("HYBRID PRODUCT RECOMMENDATION ENGINE V2")
print("=" * 70)


# ============================================================
# 2. LOAD COLLABORATIVE FILTERING MODEL
# ============================================================

print("\n1. LOADING COLLABORATIVE FILTERING MODEL")

collab_path = MODEL_DIR / "collaborative_filtering_v2.pkl"

with open(collab_path, "rb") as file:
    collaborative_model = pickle.load(file)

collab_similarity = collaborative_model["similarity_matrix"]

collab_product_ids = collaborative_model["products"]

collab_product_index = collaborative_model["item_to_index"]

print("Collaborative model loaded successfully.")
print(f"Collaborative products: {len(collab_product_ids)}")


# ============================================================
# 3. LOAD CONTENT-BASED MODEL
# ============================================================

print("\n2. LOADING CONTENT-BASED MODEL")

content_path = MODEL_DIR / "content_based_v2.pkl"

with open(content_path, "rb") as file:
    content_model = pickle.load(file)

content_similarity = content_model["similarity_matrix"]

content_product_ids = content_model["product_ids"]

content_product_index = content_model["product_to_index"]
cold_start_products = set(
    content_model.get("cold_start_products", [])
)

print("Content model loaded successfully.")
print(f"Content products: {len(content_product_ids)}")


# ============================================================
# 4. LOAD PRODUCT METADATA
# ============================================================

print("\n3. LOADING PRODUCT METADATA")

products = pd.read_csv(
    DATA_DIR / "products_clean_v2.csv"
)

products["item_id"] = products["item_id"].astype(str)

product_lookup = products.set_index(
    "item_id"
).to_dict("index")

print(f"Total products: {len(product_lookup)}")
print(f"Cold-start products: {len(cold_start_products)}")


# ============================================================
# 5. SCORE NORMALIZATION
# ============================================================

def normalize_scores(score_dict):

    if not score_dict:
        return {}

    values = np.array(
        list(score_dict.values()),
        dtype=np.float64
    )

    minimum = values.min()
    maximum = values.max()

    if maximum <= 0:
        return {}

    if maximum == minimum:

        return {
            item_id: 1.0
            for item_id in score_dict
        }

    return {
        item_id: float(
            (score - minimum) / (maximum - minimum)
        )
        for item_id, score in score_dict.items()
    }


# ============================================================
# 6. CONTENT-BASED CANDIDATE GENERATION
# ============================================================

def get_content_candidates(
    item_id,
    top_k=CONTENT_TOP_K
):

    if item_id not in content_product_index:
        return {}

    index = content_product_index[item_id]

    similarity_row = content_similarity[index]

    top_indices = np.argsort(
        similarity_row
    )[::-1]

    recommendations = {}

    for idx in top_indices:

        recommended_id = str(
            content_product_ids[idx]
        )

        score = float(
            similarity_row[idx]
        )

        if recommended_id == item_id:
            continue

        if score <= MIN_SCORE:
            continue

        recommendations[recommended_id] = score

        if len(recommendations) >= top_k:
            break

    return recommendations


# ============================================================
# 7. COLLABORATIVE CANDIDATE GENERATION
# ============================================================

def get_collaborative_candidates(
    item_id,
    top_k=COLLAB_TOP_K
):

    if item_id not in collab_product_index:
        return {}

    index = collab_product_index[item_id]

    similarity_row = collab_similarity[index]

    top_indices = np.argsort(
        similarity_row
    )[::-1]

    recommendations = {}

    for idx in top_indices:

        recommended_id = str(
            collab_product_ids[idx]
        )

        score = float(
            similarity_row[idx]
        )

        if recommended_id == item_id:
            continue

        if score <= MIN_SCORE:
            continue

        recommendations[recommended_id] = score

        if len(recommendations) >= top_k:
            break

    return recommendations


# ============================================================
# 8. HYBRID RECOMMENDATION ENGINE
# ============================================================

def recommend(
    item_id,
    top_n=10,
    collab_weight=COLLAB_WEIGHT,
    content_weight=CONTENT_WEIGHT
):

    item_id = str(item_id)

    if item_id not in product_lookup:
        return []

    if collab_weight < 0 or content_weight < 0:
        raise ValueError("Weights cannot be negative.")

    weight_sum = collab_weight + content_weight

    if weight_sum <= 0:
        raise ValueError(
            "At least one weight must be positive."
        )

    collab_weight /= weight_sum
    content_weight /= weight_sum

    collaborative_raw = get_collaborative_candidates(
        item_id
    )

    content_raw = get_content_candidates(
        item_id
    )

    collaborative_scores = normalize_scores(
        collaborative_raw
    )

    content_scores = normalize_scores(
        content_raw
    )

    candidate_ids = (
        set(collaborative_scores.keys())
        | set(content_scores.keys())
    )

    hybrid_results = []

    for candidate_id in candidate_ids:

        if candidate_id == item_id:
            continue

        metadata = product_lookup.get(candidate_id)

        if metadata is None:
            continue

        cf_score = collaborative_scores.get(
            candidate_id,
            0.0
        )

        cb_score = content_scores.get(
            candidate_id,
            0.0
        )

        hybrid_score = (
            collab_weight * cf_score
            + content_weight * cb_score
        )

        if cf_score > 0 and cb_score > 0:
            source = "Both"

        elif cf_score > 0:
            source = "Collaborative"

        else:
            source = "Content"

        hybrid_results.append({

            "item_id": candidate_id,

            "title": metadata.get("title", ""),

            "category": metadata.get("category", ""),

            "brand": metadata.get("brand", ""),

            "price": float(metadata.get("price", 0)),

            "collaborative_score": round(
                cf_score, 6
            ),

            "content_score": round(
                cb_score, 6
            ),

            "hybrid_score": round(
                hybrid_score, 6
            ),

            "recommendation_source": source

        })

    hybrid_results.sort(
        key=lambda x: x["hybrid_score"],
        reverse=True
    )

    return hybrid_results[:top_n]


# ============================================================
# 9. TEST NORMAL PRODUCT
# ============================================================

print("\n4. TESTING NORMAL PRODUCT")

test_item = "P00001"

results = recommend(
    test_item,
    top_n=10
)

print(f"\nInput Product: {test_item}")

if results:

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")

        print(f"Product ID: {result['item_id']}")

        print(f"Title: {result['title']}")

        print(f"Category: {result['category']}")

        print(f"Brand: {result['brand']}")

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

        print(
            f"Recommendation Source: "
            f"{result['recommendation_source']}"
        )

else:

    print("No recommendations found.")


# ============================================================
# 10. TEST COLD-START PRODUCT
# ============================================================

print("\n5. TESTING COLD-START PRODUCT")

if cold_start_products:

    cold_item = sorted(cold_start_products)[0]

    cold_results = recommend(
        cold_item,
        top_n=10
    )

    print(f"\nCold-start Product: {cold_item}")

    if cold_results:

        for rank, result in enumerate(
            cold_results,
            start=1
        ):

            print(
                f"{rank}. {result['item_id']} | "
                f"{result['title']} | "
                f"Hybrid Score: "
                f"{result['hybrid_score']} | "
                f"Source: "
                f"{result['recommendation_source']}"
            )

    else:

        print("No cold-start recommendations found.")

else:

    print("No cold-start products found.")


# ============================================================
# 11. SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("HYBRID RECOMMENDATION ENGINE V2 COMPLETED")

print("=" * 70)

print(f"Total Products: {len(product_lookup)}")

print(f"Cold-start Products: {len(cold_start_products)}")

print(f"Collaborative Weight: {COLLAB_WEIGHT}")

print(f"Content Weight: {CONTENT_WEIGHT}")

print("\nMODEL STATUS: SUCCESS")

print("=" * 70)