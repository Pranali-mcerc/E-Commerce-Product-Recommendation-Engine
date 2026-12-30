import sys
import pickle
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.ranking.train_ranker_v2 import (
    EVENT_WEIGHTS,
    FEATURE_COLUMNS,
    build_cf_model_from_history,
    build_history_features,
    create_user_features
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SAMPLE_USER_ID = "U0001"
TOP_N = 10


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("=" * 65)
    print("LIGHTGBM RANKER V2 - PERSONALIZED RECOMMENDATIONS")
    print("=" * 65)

    # --------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------

    print("\n1. LOADING DATA")

    events = pd.read_csv(
        ROOT / "data/processed/events_clean.csv"
    )

    products = pd.read_csv(
        ROOT / "data/processed/products_clean.csv"
    )

    events["event_weight"] = (
        events["event"]
        .map(EVENT_WEIGHTS)
        .fillna(1)
    )

    print("Total events:", len(events))
    print("Total products:", len(products))

    # --------------------------------------------------
    # 2. LOAD V2 RANKER
    # --------------------------------------------------

    print("\n2. LOADING V2 RANKER")

    model_path = ROOT / "models/lightgbm_ranker_v2.pkl"

    with open(model_path, "rb") as file:
        model_data = pickle.load(file)

    ranker = model_data["model"]
    feature_columns = model_data["feature_columns"]

    print("Model version: V2")
    print("Best iteration:", ranker.best_iteration_)

    # --------------------------------------------------
    # 3. ANALYZE USER HISTORY
    # --------------------------------------------------

    print("\n3. ANALYZING USER HISTORY")

    user_history = events[
        events["user_id"] == SAMPLE_USER_ID
    ].copy()

    if user_history.empty:
        raise ValueError(
            f"No interaction history found for {SAMPLE_USER_ID}"
        )

    interacted_items = set(
        user_history["item_id"].unique()
    )

    print("User ID:", SAMPLE_USER_ID)
    print("Total interactions:", len(user_history))
    print("Unique interacted products:", len(interacted_items))

    # --------------------------------------------------
    # 4. BUILD RECOMMENDATION FEATURES
    # --------------------------------------------------

    print("\n4. BUILDING RECOMMENDATION FEATURES")

    print("\nBUILDING HISTORY-BASED CF MODEL")

    cf_model = build_cf_model_from_history(events)

    print("CF products:", len(cf_model["similar_items"]))

    print("\nBUILDING HISTORY FEATURES")

    history_features = build_history_features(
        events,
        products
    )

    # Popularity fallback
    popular_items = (
        events.groupby("item_id")["event_weight"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )

    # Load content model
    with open(
        ROOT / "models/content_based.pkl",
        "rb"
    ) as file:
        content_model = pickle.load(file)

    # --------------------------------------------------
    # 5. GENERATE CANDIDATES
    # --------------------------------------------------

    candidates = create_user_features(
        SAMPLE_USER_ID,
        set(),
        events,
        products,
        history_features,
        cf_model,
        content_model,
        popular_items
    )

    if candidates.empty:
        raise ValueError(
            "No recommendation candidates generated."
        )

    print("\n5. PREPARING RANKING FEATURES")

    print("Candidate products:", len(candidates))
    print("Model features:", len(feature_columns))

    # --------------------------------------------------
    # 6. GENERATE ML RANKING SCORES
    # --------------------------------------------------

    print("\n6. GENERATING ML RANKING SCORES")

    X = candidates[feature_columns].copy()

    X = X.replace(
        [float("inf"), float("-inf")],
        0
    ).fillna(0)

    assert X.columns.tolist() == FEATURE_COLUMNS

    candidates["ml_score"] = ranker.predict(
        X,
        num_iteration=ranker.best_iteration_
    )

    # --------------------------------------------------
    # 7. SORT RECOMMENDATIONS
    # --------------------------------------------------

    recommendations = (
        candidates.sort_values(
            "ml_score",
            ascending=False
        )
        .head(TOP_N)
        .copy()
    )

    # IMPORTANT:
    # Attach product metadata to recommendation results.

    recommendations = recommendations.merge(
        products[
            [
                "item_id",
                "title",
                "category",
                "brand",
                "price"
            ]
        ],
        on="item_id",
        how="left"
    )

    # --------------------------------------------------
    # 8. DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("TOP 10 PERSONALIZED RECOMMENDATIONS")
    print("=" * 65)

    display_columns = [
        "item_id",
        "title",
        "category",
        "brand",
        "price",
        "cf_similarity",
        "content_similarity",
        "ml_score"
    ]

    print(
        recommendations[
            display_columns
        ].to_string(index=False)
    )

    # --------------------------------------------------
    # 9. VALIDATION CHECKS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("RECOMMENDATION VALIDATION")
    print("=" * 65)

    assert not recommendations.empty

    assert not set(
        recommendations["item_id"]
    ).intersection(interacted_items)

    assert recommendations["item_id"].is_unique

    assert recommendations["ml_score"].notna().all()

    assert recommendations["title"].notna().all()

    print("Recommendations generated: PASSED")
    print("Seen product exclusion: PASSED")
    print("Duplicate check: PASSED")
    print("ML score validation: PASSED")
    print("Product metadata validation: PASSED")

    # --------------------------------------------------
    # 10. SAVE RESULTS
    # --------------------------------------------------

    output_dir = ROOT / "reports"
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "v2_recommendations.csv"
    )

    recommendations[
        display_columns
    ].to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL STATUS")
    print("=" * 65)

    print("Results saved:", output_path)
    print("V2 PREDICTION TEST COMPLETED")
    print("=" * 65)


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    main()