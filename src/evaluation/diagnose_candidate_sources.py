import os
import sys
import numpy as np
import pandas as pd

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
    build_cf_model_from_history,
    build_candidate_scores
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

REPORT_DIR = os.path.join(ROOT, "reports")

TOP_CANDIDATES = 100

os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# 2. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("CANDIDATE SOURCE DIAGNOSTIC")
    print("=" * 65)

    # Load data

    products = pd.read_csv(PRODUCTS_PATH)
    events = pd.read_csv(EVENTS_PATH)

    events["ts"] = pd.to_datetime(
        events["ts"],
        utc=True
    )

    events["event_weight"] = (
        events["event"].map(EVENT_WEIGHTS)
    )

    print("\nProducts:", len(products))
    print("Events:", len(events))

    # Temporal split

    (
        train_history,
        train_labels,
        validation_history,
        validation_labels
    ) = temporal_split(events)

    print("\nValidation history:", len(validation_history))
    print("Validation labels:", len(validation_labels))

    # Load content model

    import pickle

    with open(CONTENT_MODEL_PATH, "rb") as f:
        content_model = pickle.load(f)

    print("\nContent model loaded.")

    # Build CF from validation history

    print("\nBuilding CF model...")

    cf_model = build_cf_model_from_history(
        validation_history
    )

    # Popularity from training history only

    popular_items = (
        train_history
        .groupby("item_id")["event_weight"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )

    print("Popular products:", len(popular_items))

    # Future relevant items

    future_positive = validation_labels[
        validation_labels["event"].isin(
            ["cart", "purchase"]
        )
    ]

    user_ground_truth = {
        user_id: set(group["item_id"])
        for user_id, group in future_positive.groupby(
            "user_id"
        )
    }

    print(
        "\nUsers with future positive interactions:",
        len(user_ground_truth)
    )

    # Results

    results = []

    print("\nEvaluating candidate sources...")

    for index, (user_id, future_items) in enumerate(
        user_ground_truth.items(),
        start=1
    ):

        user_history = validation_history[
            validation_history["user_id"] == user_id
        ]

        seen_items = set(
            user_history["item_id"].unique()
        )

        relevant_items = future_items - seen_items

        if not relevant_items:
            continue

        (
            hybrid_candidates,
            cf_scores,
            content_scores,
            interacted_items
        ) = build_candidate_scores(
            user_id,
            validation_history,
            cf_model,
            content_model,
            popular_items
        )

        # CF only

        cf_candidates = sorted(
            cf_scores,
            key=cf_scores.get,
            reverse=True
        )[:TOP_CANDIDATES]

        # Content only

        content_candidates = sorted(
            content_scores,
            key=content_scores.get,
            reverse=True
        )[:TOP_CANDIDATES]

        # Popularity only

        popularity_candidates = []

        for item_id in popular_items:

            if item_id not in seen_items:
                popularity_candidates.append(item_id)

            if len(popularity_candidates) >= TOP_CANDIDATES:
                break

        # Hybrid: use actual hybrid candidates

        hybrid_candidates = hybrid_candidates[
            :TOP_CANDIDATES
        ]

        # Evaluate each source

        sources = {
            "CF": cf_candidates,
            "Content": content_candidates,
            "Popularity": popularity_candidates,
            "Hybrid": hybrid_candidates
        }

        for source_name, candidate_list in sources.items():

            candidate_set = set(candidate_list)

            hits = relevant_items & candidate_set

            recall = (
                len(hits) / len(relevant_items)
            )

            results.append({
                "user_id": user_id,
                "source": source_name,
                "relevant_items": len(relevant_items),
                "candidate_count": len(candidate_list),
                "candidate_hits": len(hits),
                "recall": recall,
                "hit": int(len(hits) > 0)
            })

        if index % 100 == 0:

            print(
                f"Processed {index}/{len(user_ground_truth)} users"
            )

    # ========================================================
    # 3. AGGREGATION
    # ========================================================

    results_df = pd.DataFrame(results)

    if results_df.empty:
        raise ValueError("No evaluation results generated.")

    summary = (
        results_df
        .groupby("source")
        .agg(
            average_candidates=("candidate_count", "mean"),
            average_hits=("candidate_hits", "mean"),
            recall_at_100=("recall", "mean"),
            hit_rate=("hit", "mean"),
            evaluated_users=("user_id", "nunique")
        )
        .reset_index()
    )

    summary["recall_at_100"] *= 100
    summary["hit_rate"] *= 100

    # Save reports

    detail_path = os.path.join(
        REPORT_DIR,
        "candidate_source_user_metrics.csv"
    )

    summary_path = os.path.join(
        REPORT_DIR,
        "candidate_source_comparison.csv"
    )

    results_df.to_csv(
        detail_path,
        index=False
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # Display

    print("\n" + "=" * 65)
    print("CANDIDATE SOURCE COMPARISON")
    print("=" * 65)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nReports saved:")
    print(detail_path)
    print(summary_path)

    print("\nDIAGNOSTIC COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()