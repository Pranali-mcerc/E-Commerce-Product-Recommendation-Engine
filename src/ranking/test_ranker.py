import pickle
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

EVENTS_PATH = ROOT / "data/processed/events_clean.csv"
PRODUCTS_PATH = ROOT / "data/processed/products_clean.csv"
MODEL_PATH = ROOT / "models/lightgbm_ranker.pkl"

EVENT_WEIGHTS = {
    "view": 1,
    "cart": 3,
    "purchase": 5
}

SAMPLE_USER_ID = "U0001"
TOP_N = 10


def main():
    print("=" * 65)
    print("LIGHTGBM PERSONALIZED PRODUCT RANKING")
    print("=" * 65)

    events = pd.read_csv(EVENTS_PATH)
    products = pd.read_csv(PRODUCTS_PATH)

    with open(MODEL_PATH, "rb") as file:
        model_data = pickle.load(file)

    ranker = model_data["model"]
    feature_columns = model_data["feature_columns"]

    events["event_weight"] = (
        events["event"].map(EVENT_WEIGHTS).fillna(0)
    )

    user_events = events[
        events["user_id"] == SAMPLE_USER_ID
    ].copy()

    if user_events.empty:
        raise ValueError(
            f"No interaction history found for {SAMPLE_USER_ID}"
        )

    print(f"\nUser ID: {SAMPLE_USER_ID}")
    print(f"User interactions: {len(user_events)}")

    # User features
    user_features = {
        "user_total_interactions": len(user_events),
        "user_unique_products": user_events["item_id"].nunique(),
        "user_purchases": (
            user_events["event"] == "purchase"
        ).sum(),
        "user_avg_event_weight": user_events[
            "event_weight"
        ].mean()
    }

    # Product features
    product_features = events.groupby("item_id").agg(
        product_total_interactions=("event", "count"),
        product_unique_users=("user_id", "nunique"),
        product_views=("event", lambda x: (x == "view").sum()),
        product_carts=("event", lambda x: (x == "cart").sum()),
        product_purchases=(
            "event", lambda x: (x == "purchase").sum()
        )
    ).reset_index()

    product_features["product_popularity"] = (
        product_features["product_views"]
        + 3 * product_features["product_carts"]
        + 5 * product_features["product_purchases"]
    )

    # Candidate products
    candidates = products[
        ~products["item_id"].isin(user_events["item_id"])
    ].copy()

    candidates = candidates.merge(
        product_features,
        on="item_id",
        how="left"
    )

    # Pair features
    pair_features = user_events.groupby("item_id").agg(
        pair_interaction_count=("event", "count"),
        pair_interaction_score=("event_weight", "sum")
    ).reset_index()

    candidates = candidates.merge(
        pair_features,
        on="item_id",
        how="left"
    )

    candidates["pair_interaction_count"] = (
        candidates["pair_interaction_count"].fillna(0)
    )
    candidates["pair_interaction_score"] = (
        candidates["pair_interaction_score"].fillna(0)
    )

    # Add user features
    for column, value in user_features.items():
        candidates[column] = value

    # Fill missing product features
    candidates = candidates.fillna(0)

    # ML prediction
    X = candidates[feature_columns]

    candidates["ml_score"] = ranker.predict(X)

    # Sort by model score
    recommendations = candidates.sort_values(
        "ml_score",
        ascending=False
    ).head(TOP_N)

    print("\nTOP 10 PERSONALIZED RECOMMENDATIONS")
    print("-" * 65)

    display_columns = [
        "item_id",
        "title",
        "category",
        "brand",
        "price",
        "ml_score"
    ]

    print(
        recommendations[display_columns].to_string(
            index=False
        )
    )

    print("\n" + "=" * 65)
    print("PREDICTION TEST COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
