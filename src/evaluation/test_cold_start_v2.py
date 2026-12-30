import pickle
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 65)
print("COLD-START RECOMMENDATION EVALUATION V2")
print("=" * 65)

# Load data
features = pd.read_csv("data/v2/features/product_features_v2.csv")
products = pd.read_csv("data/v2/processed/products_clean_v2.csv")

features["item_id"] = features["item_id"].astype(str).str.strip()
products["item_id"] = products["item_id"].astype(str).str.strip()

cold_ids = features.loc[
    features["is_cold_start"] == 1, "item_id"
].tolist()

# Load content model
with open("models/v2/content_based_v2.pkl", "rb") as f:
    model = pickle.load(f)

similarity = model["similarity_matrix"]
product_ids = [str(x).strip() for x in model["product_ids"]]
product_to_index = model["product_to_index"]

product_lookup = products.set_index("item_id")

results = []

for item_id in cold_ids:

    if item_id not in product_to_index:
        results.append({
            "item_id": item_id,
            "recommendations": 0,
            "self_included": False,
            "valid_ids": False,
            "status": "FAILED - Product missing from model"
        })
        continue

    idx = product_to_index[item_id]
    scores = similarity[idx]

    top_indices = np.argsort(scores)[::-1]

    recommendations = []

    for rec_idx in top_indices:
        rec_id = product_ids[rec_idx]

        if rec_id == item_id:
            continue

        if rec_id not in product_lookup.index:
            continue

        recommendations.append(rec_id)

        if len(recommendations) == 10:
            break

    valid = all(
        rec_id in product_lookup.index
        for rec_id in recommendations
    )

    self_included = item_id in recommendations

    status = (
        "PASS"
        if len(recommendations) == 10
        and valid
        and not self_included
        else "FAILED"
    )

    results.append({
        "item_id": item_id,
        "recommendations": len(recommendations),
        "self_included": self_included,
        "valid_ids": valid,
        "status": status
    })

# Save report
report = pd.DataFrame(results)

Path("reports/v2").mkdir(parents=True, exist_ok=True)
report.to_csv(
    "reports/v2/cold_start_evaluation.csv",
    index=False
)

print("\nCOLD-START TEST RESULTS")
print(report["status"].value_counts().to_string())

print("\nTOTAL PRODUCTS:", len(report))
print("PASSED:", (report["status"] == "PASS").sum())
print("FAILED:", (report["status"] != "PASS").sum())

print("\nSAMPLE RESULTS")
print(report.head(10).to_string(index=False))

print("\nReport saved: reports/v2/cold_start_evaluation.csv")
print("=" * 65)
