import os
import sys
import pickle
import numpy as np
import pandas as pd

from collections import defaultdict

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

TOP_K = 100
SOURCE_K = 50

os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def get_top_candidates(scores, top_k):
    return sorted(
        scores,
        key=scores.get,
        reverse=True
    )[:top_k]


def evaluate_candidates(candidate_list, relevant_items):

    candidate_set = set(candidate_list)

    hits = len(candidate_set & relevant_items)

    recall = (
        hits / len(relevant_items)
        if relevant_items else 0
    )

    return {
        "candidate_count": len(candidate_set),
        "candidate_hits": hits,
        "recall": recall,
        "hit": int(hits > 0)
    }


def build_union_candidates(
    cf_scores,
    content_scores
):

    cf_top = get_top_candidates(
        cf_scores,
        SOURCE_K
    )

    content_top = get_top_candidates(
        content_scores,
        SOURCE_K
    )

    # Preserve candidates from both sources.
    # No score-based truncation is applied here.

    union_candidates = list(
        dict.fromkeys(
            cf_top + content_top
        )
    )

    overlap = len(
        set(cf_top) & set(content_top)
    )

    return (
        union_candidates,
        cf_top,
        content_top,
        overlap
    )


def build_rrf_candidates(
    cf_scores,
    content_scores
):

    cf_top = get_top_candidates(
        cf_scores,
        TOP_K
    )

    content_top = get_top_candidates(
        content_scores,
        TOP_K
    )

    rrf_scores = defaultdict(float)

    # Reciprocal Rank Fusion

    RRF_K = 60

    for rank, item_id in enumerate(
        cf_top,
        start=1
    ):

        rrf_scores[item_id] += (
            1 / (RRF_K + rank)
        )

    for rank, item_id in enumerate(
        content_top,
        start=1
    ):

        rrf_scores[item_id] += (
            1 / (RRF_K + rank)
        )

    return sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )[:TOP_K]


# ============================================================
# 3. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CANDIDATE FUSION STRATEGY COMPARISON")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    products = pd.read_csv(
        PRODUCTS_PATH
    )

    events = pd.read_csv(
        EVENTS_PATH
    )

    events["ts"] = pd.to_datetime(
        events["ts"],
        utc=True
    )

    events["event_weight"] = (
        events["event"].map(EVENT_WEIGHTS)
    )

    print("\nProducts:", len(products))
    print("Events:", len(events))

    # --------------------------------------------------------
    # TEMPORAL SPLIT
    # --------------------------------------------------------

    (
        train_history,
        train_labels,
        validation_history,
        validation_labels
    ) = temporal_split(events)

    print(
        "\nValidation history:",
        len(validation_history)
    )

    print(
        "Validation labels:",
        len(validation_labels)
    )

    # --------------------------------------------------------
    # LOAD CONTENT MODEL
    # --------------------------------------------------------

    with open(
        CONTENT_MODEL_PATH,
        "rb"
    ) as file:

        content_model = pickle.load(file)

    print("\nContent model loaded.")

    # --------------------------------------------------------
    # BUILD CF MODEL
    # --------------------------------------------------------

    print("\nBuilding CF model...")

    cf_model = build_cf_model_from_history(
        validation_history
    )

    # --------------------------------------------------------
    # POPULARITY
    # --------------------------------------------------------

    popular_items = (
        train_history
        .groupby("item_id")["event_weight"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )

    # --------------------------------------------------------
    # GROUND TRUTH
    # --------------------------------------------------------

    future_positive = validation_labels[
        validation_labels["event"].isin(
            ["cart", "purchase"]
        )
    ]

    user_ground_truth = {
        user_id: set(group["item_id"])
        for user_id, group in
        future_positive.groupby("user_id")
    }

    print(
        "\nUsers with future positive interactions:",
        len(user_ground_truth)
    )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    results = []

    overlap_results = []

    score_distribution = []

    eligible_users = 0

    print("\nEvaluating strategies...")

    for index, (
        user_id,
        future_items
    ) in enumerate(
        user_ground_truth.items(),
        start=1
    ):

        user_history = validation_history[
            validation_history["user_id"] == user_id
        ]

        seen_items = set(
            user_history["item_id"].unique()
        )

        relevant_items = (
            future_items - seen_items
        )

        if not relevant_items:
            continue

        eligible_users += 1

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

        # ----------------------------------------------------
        # STRATEGY 1: CF TOP 100
        # ----------------------------------------------------

        cf_candidates = get_top_candidates(
            cf_scores,
            TOP_K
        )

        # ----------------------------------------------------
        # STRATEGY 2: CONTENT TOP 100
        # ----------------------------------------------------

        content_candidates = get_top_candidates(
            content_scores,
            TOP_K
        )

        # ----------------------------------------------------
        # STRATEGY 3: UNION
        # ----------------------------------------------------

        (
            union_candidates,
            cf_top_50,
            content_top_50,
            overlap
        ) = build_union_candidates(
            cf_scores,
            content_scores
        )

        # ----------------------------------------------------
        # STRATEGY 4: CURRENT HYBRID TOP 100
        # ----------------------------------------------------

        hybrid_candidates = hybrid_candidates[
            :TOP_K
        ]

        # ----------------------------------------------------
        # STRATEGY 5: RRF TOP 100
        # ----------------------------------------------------

        rrf_candidates = build_rrf_candidates(
            cf_scores,
            content_scores
        )

        strategies = {
            "CF_Top100": cf_candidates,
            "Content_Top100": content_candidates,
            "Union_50_50": union_candidates,
            "Hybrid_Top100": hybrid_candidates,
            "RRF_Top100": rrf_candidates
        }

        for strategy_name, candidates in strategies.items():

            metrics = evaluate_candidates(
                candidates,
                relevant_items
            )

            results.append({
                "user_id": user_id,
                "strategy": strategy_name,
                "relevant_items": len(relevant_items),
                **metrics
            })

        # ----------------------------------------------------
        # OVERLAP ANALYSIS
        # ----------------------------------------------------

        overlap_results.append({
            "user_id": user_id,
            "cf_top_50": len(cf_top_50),
            "content_top_50": len(content_top_50),
            "common_candidates": overlap,
            "union_candidates": len(union_candidates)
        })

        # ----------------------------------------------------
        # SCORE DISTRIBUTION
        # ----------------------------------------------------

        if cf_scores and content_scores:

            score_distribution.append({
                "user_id": user_id,

                "cf_min": min(cf_scores.values()),
                "cf_max": max(cf_scores.values()),
                "cf_mean": np.mean(
                    list(cf_scores.values())
                ),

                "content_min": min(
                    content_scores.values()
                ),

                "content_max": max(
                    content_scores.values()
                ),

                "content_mean": np.mean(
                    list(content_scores.values())
                )
            })

        if index % 100 == 0:

            print(
                f"Processed {index}/"
                f"{len(user_ground_truth)} users"
            )

    # ========================================================
    # 4. AGGREGATION
    # ========================================================

    results_df = pd.DataFrame(results)

    overlap_df = pd.DataFrame(
        overlap_results
    )

    score_df = pd.DataFrame(
        score_distribution
    )

    if results_df.empty:

        raise ValueError(
            "No evaluation results generated."
        )

    summary = (
        results_df
        .groupby("strategy")
        .agg(
            average_candidates=(
                "candidate_count",
                "mean"
            ),

            average_hits=(
                "candidate_hits",
                "mean"
            ),

            recall_at_candidates=(
                "recall",
                "mean"
            ),

            hit_rate=(
                "hit",
                "mean"
            ),

            evaluated_users=(
                "user_id",
                "nunique"
            )
        )
        .reset_index()
    )

    summary["recall_at_candidates"] *= 100
    summary["hit_rate"] *= 100

    # ========================================================
    # 5. SAVE REPORTS
    # ========================================================

    results_df.to_csv(
        os.path.join(
            REPORT_DIR,
            "candidate_fusion_user_metrics.csv"
        ),
        index=False
    )

    summary.to_csv(
        os.path.join(
            REPORT_DIR,
            "candidate_fusion_comparison.csv"
        ),
        index=False
    )

    overlap_df.to_csv(
        os.path.join(
            REPORT_DIR,
            "candidate_overlap_analysis.csv"
        ),
        index=False
    )

    score_df.to_csv(
        os.path.join(
            REPORT_DIR,
            "candidate_score_distribution.csv"
        ),
        index=False
    )

    # ========================================================
    # 6. DISPLAY RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("CANDIDATE FUSION COMPARISON")
    print("=" * 70)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )

    print("\n" + "=" * 70)
    print("CANDIDATE OVERLAP ANALYSIS")
    print("=" * 70)

    print(
        overlap_df[
            [
                "cf_top_50",
                "content_top_50",
                "common_candidates",
                "union_candidates"
            ]
        ].mean().to_string()
    )

    if not score_df.empty:

        print("\n" + "=" * 70)
        print("AVERAGE SCORE DISTRIBUTION")
        print("=" * 70)

        print(
            score_df.mean(
                numeric_only=True
            ).to_string()
        )

    print("\nEligible users:", eligible_users)

    print("\nReports saved in:", REPORT_DIR)

    print("\nDIAGNOSTIC COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
