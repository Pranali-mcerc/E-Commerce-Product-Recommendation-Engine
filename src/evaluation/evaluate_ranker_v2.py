
import os
import sys
import pickle
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

sys.path.insert(0, ROOT)

from src.ranking.train_ranker_v2 import (
    temporal_split,
    EVENT_WEIGHTS,
    FEATURE_COLUMNS,
    build_cf_model_from_history,
    build_history_features,
    create_user_features
)

PRODUCTS_PATH = os.path.join(
    ROOT, "data/processed/products_clean.csv"
)

EVENTS_PATH = os.path.join(
    ROOT, "data/processed/events_clean.csv"
)

CONTENT_MODEL_PATH = os.path.join(
    ROOT, "models/content_based.pkl"
)

RANKER_PATH = os.path.join(
    ROOT, "models/lightgbm_ranker_v2.pkl"
)

REPORT_DIR = os.path.join(ROOT, "reports")

TOP_K_VALUES = [5, 10]

os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# 2. EVALUATION METRICS
# ============================================================

def precision_at_k(recommended, relevant, k):

    hits = len(set(recommended[:k]) & relevant)

    return hits / k


def recall_at_k(recommended, relevant, k):

    if not relevant:
        return 0.0

    hits = len(set(recommended[:k]) & relevant)

    return hits / len(relevant)


def hit_rate_at_k(recommended, relevant, k):

    return int(
        bool(set(recommended[:k]) & relevant)
    )


def ndcg_at_k(recommended, relevant, k):

    if not relevant:
        return 0.0

    dcg = 0.0

    for rank, item_id in enumerate(
        recommended[:k], start=1
    ):

        if item_id in relevant:

            dcg += 1 / np.log2(rank + 1)

    ideal_hits = min(len(relevant), k)

    idcg = sum(
        1 / np.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg if idcg else 0.0


def map_at_k(recommended, relevant, k):

    if not relevant:
        return 0.0

    hits = 0
    precision_sum = 0.0

    for rank, item_id in enumerate(
        recommended[:k], start=1
    ):

        if item_id in relevant:

            hits += 1

            precision_sum += hits / rank

    denominator = min(len(relevant), k)

    return (
        precision_sum / denominator
        if denominator else 0.0
    )


# ============================================================
# 3. MAIN EVALUATION
# ============================================================

def main():

    print("=" * 65)
    print("E-COMMERCE PRODUCT RECOMMENDATION ENGINE")
    print("LIGHTGBM RANKER V2 - MODEL EVALUATION")
    print("=" * 65)

    # --------------------------------------------------------
    # STEP 1: LOAD DATA
    # --------------------------------------------------------

    print("\n1. LOADING DATA")

    products = pd.read_csv(PRODUCTS_PATH)

    events = pd.read_csv(EVENTS_PATH)

    events["ts"] = pd.to_datetime(
        events["ts"],
        utc=True
    )

    events["event_weight"] = (
        events["event"].map(EVENT_WEIGHTS)
    )

    if events["event_weight"].isna().any():

        raise ValueError(
            "Unknown event type found in dataset."
        )

    print("Products:", len(products))
    print("Events:", len(events))

    # --------------------------------------------------------
    # STEP 2: TEMPORAL SPLIT
    # --------------------------------------------------------

    print("\n2. TEMPORAL DATA SPLIT")

    (
        train_history,
        train_labels,
        validation_history,
        validation_labels
    ) = temporal_split(events)

    print("Training history:", len(train_history))
    print("Validation history:", len(validation_history))
    print("Validation labels:", len(validation_labels))

    # --------------------------------------------------------
    # STEP 3: LOAD MODELS
    # --------------------------------------------------------

    print("\n3. LOADING TRAINED MODELS")

    with open(
        CONTENT_MODEL_PATH, "rb"
    ) as file:

        content_model = pickle.load(file)

    with open(
        RANKER_PATH, "rb"
    ) as file:

        model_bundle = pickle.load(file)

    # Extract actual LightGBM model
    model = model_bundle["model"]

    # Extract saved feature names
    model_features = model_bundle["feature_columns"]

    print("Content model loaded successfully.")
    print("Ranker V2 loaded successfully.")

    if list(model_features) != list(FEATURE_COLUMNS):

        raise ValueError(
            "Model feature columns do not match training features."
        )

    print("Model feature validation PASSED.")

    print(
        "Model version:",
        model_bundle["model_version"]
    )

    print(
        "Feature count:",
        len(model_features)
    )

    # --------------------------------------------------------
    # STEP 4: BUILD HISTORY FEATURES
    # --------------------------------------------------------

    print("\n4. BUILDING HISTORY-BASED FEATURES")

    # Only validation history is used for recommendations.
    # Future validation labels are NOT used here.

    cf_model = build_cf_model_from_history(
        validation_history
    )

    history_features = build_history_features(
        validation_history,
        products
    )

    # Popularity is calculated from training history only.

    popular_items = (
        train_history
        .groupby("item_id")["event_weight"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )

    print(
        "CF products:",
        len(cf_model["similar_items"])
    )

    print(
        "Popular products:",
        len(popular_items)
    )

    # --------------------------------------------------------
    # STEP 5: PREPARE GROUND TRUTH
    # --------------------------------------------------------

    print("\n5. PREPARING VALIDATION GROUND TRUTH")

    future_positive = (
        validation_labels
        .groupby(["user_id", "item_id"])
        ["event_weight"]
        .max()
        .reset_index()
    )

    user_ground_truth = {
        user_id: set(group["item_id"])
        for user_id, group in future_positive.groupby(
            "user_id"
        )
    }

    print(
        "Users with future interactions:",
        len(user_ground_truth)
    )

    # --------------------------------------------------------
    # STEP 6: GENERATE RECOMMENDATIONS
    # --------------------------------------------------------

    print("\n6. GENERATING RECOMMENDATIONS")

    user_results = []

    skipped_users = 0
    users_without_candidates = 0

    total_users = len(user_ground_truth)

    for index, (user_id, future_items) in enumerate(
        user_ground_truth.items(),
        start=1
    ):

        # Products already seen by this user
        # are excluded from relevant ground truth.

        seen_items = set(
            validation_history.loc[
                validation_history["user_id"] == user_id,
                "item_id"
            ]
        )

        relevant_items = future_items - seen_items

        if not relevant_items:

            skipped_users += 1
            continue

        # Empty candidate_items is intentional.
        # Future positive items are NOT force-added.

        candidates = create_user_features(
            user_id=user_id,
            candidate_items=set(),
            history=validation_history,
            products=products,
            models=history_features,
            cf_model=cf_model,
            content_model=content_model,
            popular_items=popular_items
        )

        if candidates.empty:

            users_without_candidates += 1
            continue

        # Prepare model features

        X = (
            candidates[model_features]
            .replace([np.inf, -np.inf], 0)
            .fillna(0)
        )

        # Generate ranking scores

        scores = model.predict(
            X,
            num_threads=1
        )

        candidates = candidates.copy()

        candidates["ml_score"] = scores

        candidates = candidates.sort_values(
            "ml_score",
            ascending=False
        )

        recommendations = candidates[
            "item_id"
        ].tolist()

        # Candidate coverage

        candidate_set = set(recommendations)

        candidate_hits = (
            relevant_items & candidate_set
        )

        candidate_coverage = (
            len(candidate_hits) / len(relevant_items)
        )

        result = {
            "user_id": user_id,
            "relevant_items": len(relevant_items),
            "candidate_count": len(recommendations),
            "candidate_hits": len(candidate_hits),
            "candidate_coverage": candidate_coverage
        }

        # Calculate ranking metrics

        for k in TOP_K_VALUES:

            result[f"precision@{k}"] = (
                precision_at_k(
                    recommendations,
                    relevant_items,
                    k
                )
            )

            result[f"recall@{k}"] = (
                recall_at_k(
                    recommendations,
                    relevant_items,
                    k
                )
            )

            result[f"ndcg@{k}"] = (
                ndcg_at_k(
                    recommendations,
                    relevant_items,
                    k
                )
            )

            result[f"map@{k}"] = (
                map_at_k(
                    recommendations,
                    relevant_items,
                    k
                )
            )

            result[f"hit_rate@{k}"] = (
                hit_rate_at_k(
                    recommendations,
                    relevant_items,
                    k
                )
            )

        user_results.append(result)

        if index % 100 == 0:

            print(
                f"Processed {index}/{total_users} users"
            )

    # --------------------------------------------------------
    # STEP 7: AGGREGATE METRICS
    # --------------------------------------------------------

    print("\n7. AGGREGATING EVALUATION RESULTS")

    if not user_results:

        raise ValueError(
            "No eligible users available for evaluation."
        )

    user_metrics = pd.DataFrame(user_results)

    metric_columns = [
        column
        for column in user_metrics.columns
        if column not in [
            "user_id",
            "relevant_items",
            "candidate_count",
            "candidate_hits"
        ]
    ]

    summary_df = pd.DataFrame({
        "metric": metric_columns,
        "value": [
            user_metrics[column].mean()
            for column in metric_columns
        ]
    })

    # --------------------------------------------------------
    # STEP 8: SAVE REPORTS
    # --------------------------------------------------------

    print("\n8. SAVING REPORTS")

    summary_path = os.path.join(
        REPORT_DIR,
        "ranker_v2_evaluation.csv"
    )

    user_path = os.path.join(
        REPORT_DIR,
        "ranker_v2_user_metrics.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    user_metrics.to_csv(
        user_path,
        index=False
    )

    # --------------------------------------------------------
    # STEP 9: DISPLAY FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL MODEL EVALUATION RESULTS")
    print("=" * 65)

    print(
        "Eligible users:",
        len(user_metrics)
    )

    print(
        "Skipped users:",
        skipped_users
    )

    print(
        "Users without candidates:",
        users_without_candidates
    )

    print("\nAVERAGE METRICS")

    for _, row in summary_df.iterrows():

        print(
            f"{row['metric']:20s}: {row['value']:.4f}"
        )

    print("\nREPORT FILES")

    print(summary_path)
    print(user_path)

    print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY")


# ============================================================
# 4. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
