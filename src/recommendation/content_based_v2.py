import os
import re
import pickle
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 70)
print("CONTENT-BASED RECOMMENDATION ENGINE V2")
print("=" * 70)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

FEATURE_DIR = "data/v2/features"
MODEL_DIR = "models/v2"

os.makedirs(MODEL_DIR, exist_ok=True)

# --------------------------------------------------
# 2. LOAD PRODUCT DATA
# --------------------------------------------------

print("\n1. LOADING PRODUCT DATA")

products = pd.read_csv(
    f"{FEATURE_DIR}/product_features_v2.csv"
)

required_columns = [
    "item_id",
    "title",
    "category",
    "brand",
    "desc_text",
    "tags"
]

for column in required_columns:
    if column not in products.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

print("Products Loaded:", products.shape)

# --------------------------------------------------
# 3. TEXT CLEANING
# --------------------------------------------------

print("\n2. CLEANING PRODUCT TEXT")

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


text_columns = [
    "title",
    "category",
    "brand",
    "desc_text",
    "tags"
]

for column in text_columns:

    products[column] = (
        products[column]
        .apply(clean_text)
    )

# --------------------------------------------------
# 4. BUILD PRODUCT DOCUMENTS
# --------------------------------------------------

print("\n3. BUILDING PRODUCT DOCUMENTS")

products["combined_text"] = (
    products["title"] + " " +
    products["title"] + " " +
    products["category"] + " " +
    products["category"] + " " +
    products["brand"] + " " +
    products["desc_text"] + " " +
    products["tags"]
)

print("Product Documents:", len(products))

# --------------------------------------------------
# 5. TF-IDF VECTORIZATION
# --------------------------------------------------

print("\n4. APPLYING TF-IDF VECTORIZATION")

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=15000,
    ngram_range=(1, 2),
    min_df=1,
    max_df=0.98,
    sublinear_tf=True
)

tfidf_matrix = tfidf.fit_transform(
    products["combined_text"]
)

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)
print("Vocabulary Size:", len(tfidf.vocabulary_))
print("Matrix Non-zero Values:", tfidf_matrix.nnz)

# --------------------------------------------------
# 6. COMPUTE COSINE SIMILARITY
# --------------------------------------------------

print("\n5. COMPUTING COSINE SIMILARITY")

similarity_matrix = cosine_similarity(
    tfidf_matrix,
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
# 7. PRODUCT INDEX MAPPING
# --------------------------------------------------

print("\n6. BUILDING PRODUCT INDEX")

product_ids = products["item_id"].tolist()

product_to_index = {
    item_id: index
    for index, item_id in enumerate(product_ids)
}

print("Product Index Size:", len(product_to_index))

# --------------------------------------------------
# 8. SIMILAR PRODUCT RETRIEVAL
# --------------------------------------------------

def get_similar_products(
    item_id,
    top_n=10
):
    """
    Return similar products based on
    product metadata and TF-IDF cosine similarity.
    """

    if item_id not in product_to_index:
        raise ValueError(
            f"Unknown product ID: {item_id}"
        )

    item_index = product_to_index[item_id]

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
            "item_id": product_ids[index],
            "content_score": score
        })

    return results


# --------------------------------------------------
# 9. COLD-START PRODUCT ANALYSIS
# --------------------------------------------------

print("\n7. IDENTIFYING COLD-START PRODUCTS")

cold_start_products = products[
    products["is_cold_start"] == 1
]["item_id"].tolist()

print(
    "Cold-start Products:",
    len(cold_start_products)
)

# --------------------------------------------------
# 10. SAVE MODEL
# --------------------------------------------------

print("\n8. SAVING CONTENT-BASED MODEL")

model_bundle = {
    "tfidf_vectorizer": tfidf,
    "tfidf_matrix": tfidf_matrix,
    "similarity_matrix": similarity_matrix,
    "product_ids": product_ids,
    "product_to_index": product_to_index,
    "cold_start_products": cold_start_products,
    "model_version": "V2"
}

model_path = (
    f"{MODEL_DIR}/content_based_v2.pkl"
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

print("Model Saved:", model_path)

# --------------------------------------------------
# 11. TEST NORMAL PRODUCT
# --------------------------------------------------

print("\n9. TESTING NORMAL PRODUCT")

sample_item = product_ids[0]

normal_recommendations = get_similar_products(
    sample_item,
    top_n=10
)

print("\nSample Product:", sample_item)

for result in normal_recommendations:

    print(
        result["item_id"],
        "->",
        round(
            result["content_score"],
            4
        )
    )

# --------------------------------------------------
# 12. TEST COLD-START PRODUCT
# --------------------------------------------------

print("\n10. TESTING COLD-START PRODUCT")

if cold_start_products:

    cold_item = cold_start_products[0]

    cold_recommendations = get_similar_products(
        cold_item,
        top_n=10
    )

    print("\nCold-start Product:", cold_item)

    for result in cold_recommendations:

        print(
            result["item_id"],
            "->",
            round(
                result["content_score"],
                4
            )
        )

else:

    print("No cold-start products available.")

# --------------------------------------------------
# 13. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 70)
print("CONTENT-BASED RECOMMENDATION V2 COMPLETED")
print("=" * 70)

print("Total Products:", len(products))
print("TF-IDF Features:", tfidf_matrix.shape[1])
print("Cold-start Products:", len(cold_start_products))
print("Similarity Matrix:", similarity_matrix.shape)

print("\nMODEL SAVED SUCCESSFULLY!")
print("=" * 70)