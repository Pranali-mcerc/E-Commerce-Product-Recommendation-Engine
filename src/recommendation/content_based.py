import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CONTENT-BASED RECOMMENDATION ENGINE")
print("=" * 60)

# 1. Load product dataset
print("\n1. LOADING PRODUCT DATA")

products = pd.read_csv(DATA_DIR / "products_clean.csv")

print(f"Total Products: {len(products)}")

# 2. Handle missing text values
print("\n2. PREPARING PRODUCT TEXT FEATURES")

text_columns = [
    "title",
    "category",
    "brand",
    "desc_text",
    "tags"
]

for column in text_columns:
    products[column] = products[column].fillna("").astype(str)

# Combine product metadata
products["combined_text"] = (
    products["title"] + " " +
    products["category"] + " " +
    products["brand"] + " " +
    products["desc_text"] + " " +
    products["tags"]
)

# 3. TF-IDF vectorization
print("\n3. APPLYING TF-IDF VECTORIZATION")

tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=10000
)

tfidf_matrix = tfidf.fit_transform(
    products["combined_text"]
)

print(f"TF-IDF Matrix Shape: {tfidf_matrix.shape}")

# 4. Calculate content similarity
print("\n4. CALCULATING CONTENT SIMILARITY")

content_similarity = cosine_similarity(
    tfidf_matrix,
    dense_output=False
)

print(f"Similarity Matrix Shape: {content_similarity.shape}")

# 5. Generate product recommendations
print("\n5. BUILDING CONTENT RECOMMENDATION MODEL")

product_ids = products["item_id"].tolist()

product_index = {
    product_id: index
    for index, product_id in enumerate(product_ids)
}


def recommend_similar_products(item_id, top_n=10):

    if item_id not in product_index:
        return []

    index = product_index[item_id]

    similarity_scores = content_similarity.getrow(index)

    indices = similarity_scores.indices
    scores = similarity_scores.data

    valid = indices != index

    indices = indices[valid]
    scores = scores[valid]

    if len(scores) == 0:
        return []

    top_indices = np.argsort(scores)[::-1][:top_n]

    recommendations = []

    for i in top_indices:
        recommendations.append({
            "item_id": product_ids[indices[i]],
            "similarity": float(scores[i])
        })

    return recommendations


# 6. Save model
print("\n6. SAVING CONTENT MODEL")

model_data = {
    "product_ids": product_ids,
    "product_index": product_index,
    "tfidf_vectorizer": tfidf,
    "tfidf_matrix": tfidf_matrix,
    "content_similarity": content_similarity
}

model_path = MODEL_DIR / "content_based.pkl"

with open(model_path, "wb") as file:
    pickle.dump(model_data, file)

print(f"Model saved: {model_path}")

# 7. Test recommendation engine
print("\n7. TESTING CONTENT RECOMMENDATIONS")

test_item = product_ids[0]

recommendations = recommend_similar_products(
    test_item,
    top_n=10
)

print(f"\nInput Product: {test_item}")

for rank, recommendation in enumerate(
    recommendations,
    start=1
):
    print(
        f"{rank}. Product: {recommendation['item_id']} | "
        f"Similarity: {recommendation['similarity']:.4f}"
    )

print("\n" + "=" * 60)
print("CONTENT-BASED FILTERING COMPLETED SUCCESSFULLY")
print("=" * 60)