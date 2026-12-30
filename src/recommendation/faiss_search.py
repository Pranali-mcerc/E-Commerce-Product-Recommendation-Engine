import pickle
import faiss
import numpy as np
import pandas as pd
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT_DIR / "models" / "content_based.pkl"
PRODUCT_PATH = ROOT_DIR / "data" / "processed" / "products_clean.csv"
FAISS_INDEX_PATH = ROOT_DIR / "models" / "faiss_index.bin"


def load_content_model():
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    return model


def build_faiss_index():

    print("=" * 60)
    print("FAISS APPROXIMATE NEAREST NEIGHBOR SEARCH")
    print("=" * 60)

    model = load_content_model()

    tfidf_matrix = model["tfidf_matrix"]
    product_ids = model["product_ids"]

    # Convert sparse TF-IDF matrix to dense float32
    vectors = tfidf_matrix.toarray().astype("float32")

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(vectors)

    dimension = vectors.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Add product vectors
    index.add(vectors)

    # Save FAISS index
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    print(f"\nTotal products indexed: {index.ntotal}")
    print(f"Vector dimensions: {dimension}")
    print(f"FAISS index saved: {FAISS_INDEX_PATH}")

    return index, product_ids


def recommend_similar_products(
    product_id,
    index,
    product_ids,
    top_k=10
):

    if product_id not in product_ids:
        print(f"Product {product_id} not found.")
        return pd.DataFrame()

    product_position = product_ids.index(product_id)

    # Retrieve query vector
    query_vector = index.reconstruct(product_position)
    query_vector = np.array([query_vector], dtype="float32")

    # Search similar products
    distances, indices = index.search(
        query_vector,
        top_k + 1
    )

    results = []

    for score, idx in zip(distances[0], indices[0]):

        if idx == -1:
            continue

        recommended_id = product_ids[idx]

        # Exclude input product
        if recommended_id == product_id:
            continue

        results.append({
            "product_id": recommended_id,
            "similarity_score": round(float(score), 4)
        })

        if len(results) == top_k:
            break

    recommendations = pd.DataFrame(results)

    products = pd.read_csv(PRODUCT_PATH)

    recommendations = recommendations.merge(
        products[
            ["item_id", "title", "category", "brand", "price"]
        ],
        left_on="product_id",
        right_on="item_id",
        how="left"
    )

    recommendations.drop(
        columns=["item_id"],
        inplace=True
    )

    return recommendations


if __name__ == "__main__":

    index, product_ids = build_faiss_index()

    sample_product = product_ids[0]

    print(f"\nInput Product: {sample_product}")
    print("\nTop 10 Similar Products:\n")

    results = recommend_similar_products(
        sample_product,
        index,
        product_ids,
        top_k=10
    )

    print(results.to_string(index=False))