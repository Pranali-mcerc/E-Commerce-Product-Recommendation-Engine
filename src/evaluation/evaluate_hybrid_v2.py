import os
import pickle
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURATION
# ============================================================

PRODUCTS_PATH = "data/v2/processed/products_clean_v2.csv"
EVENTS_PATH = "data/v2/processed/events_clean_v2.csv"
CONTENT_MODEL_PATH = "models/v2/content_based_v2.pkl"

REPORT_DIR = "reports/v2"

EVENT_WEIGHTS = {
    "view": 1,
    "cart": 3,
    "purchase": 5
}

COLLAB_WEIGHT = 0.60
CONTENT_WEIGHT = 0.40

TOP_CANDIDATES = 100
EVALUATION_K = [5, 10]


# ============================================================
# METRICS
# ============================================================

def precision_at_k(recommended, relevant, k):

    recommended = recommended[:k]

    hits = len(set(recommended) & relevant)

    return hits / k


def recall_at_k(recommended, relevant, k):

    if not relevant:
        return 0.0

    recommended = recommended[:k]

    hits = len(set(recommended) & relevant)

    return hits / len(relevant)


def hit_rate_at_k(recommended, relevant, k):

    return float(
        len(set(recommended[:k]) & relevant) > 0
    )


def dcg_at_k(recommended, relevant, k):

    score = 0.0

    for rank, item in enumerate(recommended[:k], start=1):

        if item in relevant:

            score += 1 / np.log2(rank + 1)

    return score


def ndcg_at_k(recommended, relevant, k):

    if not relevant:
        return 0.0

    ideal_hits = min(len(relevant), k)

    ideal_dcg = sum(
        1 / np.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    if ideal_dcg == 0:
        return 0.0

    return dcg_at_k(
        recommended,
        relevant,
        k
    ) / ideal_dcg


def average_precision_at_k(recommended, relevant, k):

    if not relevant:
        return 0.0

    hits = 0
    precision_sum = 0.0

    for rank, item in enumerate(recommended[:k], start=1):

        if item in relevant:

            hits += 1

            precision_sum += hits / rank

    return precision_sum / min(len(relevant), k)


# ============================================================
# SCORE NORMALIZATION
# ============================================================

def normalize_scores(scores):

    if not scores:
        return {}

    values = np.array(
        list(scores.values()),
        dtype=float
    )

    minimum = values.min()
    maximum = values.max()

    if maximum <= 0:
        return {}

    if maximum == minimum:

        return {
            item: 1.0
            for item in scores
        }

    return {
        item: float(
            (score - minimum) / (maximum - minimum)
        )
        for item, score in scores.items()
    }


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\n1. LOADING V2 DATA")

    products = pd.read_csv(PRODUCTS_PATH)

    events = pd.read_csv(EVENTS_PATH)

    products["item_id"] = (
        products["item_id"].astype(str)
    )

    events["item_id"] = (
        events["item_id"].astype(str)
    )

    events["ts"] = pd.to_datetime(
        events["ts"],
        utc=True
    )

    events["event_weight"] = (
        events["event"]
        .map(EVENT_WEIGHTS)
        .fillna(1)
    )

    print("Products:", len(products))
    print("Events:", len(events))
    print("Users:", events["user_id"].nunique())

    return products, events


# ============================================================
# TEMPORAL SPLIT
# ============================================================

def temporal_split(events):

    print("\n2. TEMPORAL SPLIT")

    events = events.sort_values(
        "ts"
    ).reset_index(drop=True)

    cutoff_70 = events["ts"].quantile(0.70)

    cutoff_85 = events["ts"].quantile(0.85)

    history = events[
        events["ts"] <= cutoff_70
    ].copy()

    future = events[
        (events["ts"] > cutoff_70)
        & (events["ts"] <= cutoff_85)
    ].copy()

    print("History events:", len(history))

    print("Future evaluation events:", len(future))

    print("History cutoff:", cutoff_70)

    print("Evaluation end:", cutoff_85)

    return history, future


# ============================================================
# BUILD TRAINING-ONLY CF MODEL
# ============================================================

def build_cf_model(history, all_product_ids):

    print("\n3. BUILDING TRAINING-ONLY CF MODEL")

    interactions = (
        history
        .groupby(
            ["user_id", "item_id"]
        )["event_weight"]
        .sum()
        .reset_index()
    )

    users = sorted(
        interactions["user_id"].unique()
    )

    product_map = {
        item: idx
        for idx, item in enumerate(all_product_ids)
    }

    user_map = {
        user: idx
        for idx, user in enumerate(users)
    }

    rows = interactions["user_id"].map(
        user_map
    ).to_numpy()

    cols = interactions["item_id"].map(
        product_map
    ).to_numpy()

    values = interactions[
        "event_weight"
    ].to_numpy(dtype=float)

    matrix = csr_matrix(
        (values, (rows, cols)),
        shape=(
            len(users),
            len(all_product_ids)
        )
    )

    similarity = cosine_similarity(
        matrix.T,
        dense_output=False
    )

    print("Interaction matrix:", matrix.shape)

    print("CF similarity matrix:", similarity.shape)

    return similarity, product_map


# ============================================================
# LOAD CONTENT MODEL
# ============================================================

def load_content_model():

    print("\n4. LOADING CONTENT MODEL")

    with open(
        CONTENT_MODEL_PATH,
        "rb"
    ) as file:

        model = pickle.load(file)

    similarity = model["similarity_matrix"]

    product_map = model["product_to_index"]

    product_ids = [
        str(item)
        for item in model["product_ids"]
    ]

    print("Content products:", len(product_ids))

    return similarity, product_map, product_ids


# ============================================================
# GENERATE CANDIDATES
# ============================================================

def get_candidates(
    item_id,
    similarity_matrix,
    product_map,
    product_ids,
    top_k=TOP_CANDIDATES
):

    if item_id not in product_map:
        return {}

    index = product_map[item_id]

    row = similarity_matrix[index]

    if hasattr(row, "toarray"):

        scores = row.toarray().ravel()

    else:

        scores = np.asarray(row).ravel()

    indices = np.argsort(
        scores
    )[::-1]

    recommendations = {}

    for idx in indices:

        candidate = str(product_ids[idx])

        score = float(scores[idx])

        if candidate == item_id:
            continue

        if score <= 0:
            continue

        recommendations[candidate] = score

        if len(recommendations) >= top_k:
            break

    return recommendations


# ============================================================
# CREATE MODEL RANKINGS
# ============================================================

def create_rankings(
    query_item,
    seen_items,
    cf_similarity,
    cf_product_map,
    all_product_ids,
    content_similarity,
    content_product_map,
    content_product_ids
):

    # Collaborative candidates

    cf_raw = get_candidates(
        query_item,
        cf_similarity,
        cf_product_map,
        all_product_ids
    )

    # Content candidates

    content_raw = get_candidates(
        query_item,
        content_similarity,
        content_product_map,
        content_product_ids
    )

    # Remove historically seen products

    cf_raw = {
        item: score
        for item, score in cf_raw.items()
        if item not in seen_items
    }

    content_raw = {
        item: score
        for item, score in content_raw.items()
        if item not in seen_items
    }

    # Normalize scores

    cf_scores = normalize_scores(cf_raw)

    content_scores = normalize_scores(content_raw)

    # IMPORTANT:
    # Each individual model uses only its own candidates.

    cf_ranked = sorted(
        cf_scores.keys(),
        key=lambda item: (
            -cf_scores[item],
            item
        )
    )

    content_ranked = sorted(
        content_scores.keys(),
        key=lambda item: (
            -content_scores[item],
            item
        )
    )

    # Hybrid uses candidate union

    hybrid_candidates = (
        set(cf_scores.keys())
        | set(content_scores.keys())
    )

    hybrid_scores = {}

    for item in hybrid_candidates:

        cf_score = cf_scores.get(item, 0.0)

        content_score = content_scores.get(
            item,
            0.0
        )

        hybrid_scores[item] = (
            COLLAB_WEIGHT * cf_score
            + CONTENT_WEIGHT * content_score
        )

    hybrid_ranked = sorted(
        hybrid_scores.keys(),
        key=lambda item: (
            -hybrid_scores[item],
            item
        )
    )

    return {
        "Collaborative": cf_ranked,
        "Content": content_ranked,
        "Hybrid": hybrid_ranked
    }


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    user_id,
    query_item,
    model_name,
    ranked,
    relevant
):

    candidate_hits = len(
        set(ranked) & relevant
    )

    row = {

        "user_id": user_id,

        "query_item": query_item,

        "model": model_name,

        "relevant_items": len(relevant),

        "candidate_count": len(ranked),

        "candidate_hits": candidate_hits,

        "candidate_recall@100": (
            candidate_hits / len(relevant)
            if relevant else 0.0
        )
    }

    for k in EVALUATION_K:

        row[f"precision@{k}"] = precision_at_k(
            ranked,
            relevant,
            k
        )

        row[f"recall@{k}"] = recall_at_k(
            ranked,
            relevant,
            k
        )

        row[f"ndcg@{k}"] = ndcg_at_k(
            ranked,
            relevant,
            k
        )

        row[f"map@{k}"] = average_precision_at_k(
            ranked,
            relevant,
            k
        )

        row[f"hit_rate@{k}"] = hit_rate_at_k(
            ranked,
            relevant,
            k
        )

    return row


# ============================================================
# MAIN EVALUATION
# ============================================================

def evaluate():

    print("\n" + "=" * 65)

    print("HYBRID RECOMMENDATION ENGINE V2")

    print("CORRECTED EVALUATION")

    print("=" * 65)

    os.makedirs(
        REPORT_DIR,
        exist_ok=True
    )

    products, events = load_data()

    all_product_ids = sorted(
        products["item_id"].astype(str).unique()
    )

    history, future = temporal_split(events)

    # Training-only CF

    cf_similarity, cf_product_map = build_cf_model(
        history,
        all_product_ids
    )

    # Metadata-only content model

    (
        content_similarity,
        content_product_map,
        content_product_ids
    ) = load_content_model()

    # User history

    history_by_user = {
        user: group
        for user, group in history.groupby("user_id")
    }

    # Future positive interactions

    future_positive = future[
        future["event"].isin(
            ["cart", "purchase"]
        )
    ]

    future_by_user = {
        user: group
        for user, group in future_positive.groupby("user_id")
    }

    user_results = []

    evaluated_users = 0

    skipped_users = 0

    print("\n5. EVALUATING USERS")

    for user_id, user_history in history_by_user.items():

        if user_id not in future_by_user:

            skipped_users += 1

            continue

        user_history = user_history.sort_values(
            "ts"
        )

        # Latest historical item

        query_item = str(
            user_history.iloc[-1]["item_id"]
        )

        # All historically interacted products

        seen_items = set(
            user_history["item_id"].astype(str)
        )

        # Future cart and purchase products

        relevant = set(
            future_by_user[user_id][
                "item_id"
            ].astype(str)
        )

        # Remove previously seen products

        relevant -= seen_items

        if not relevant:

            skipped_users += 1

            continue

        rankings = create_rankings(
            query_item=query_item,
            seen_items=seen_items,
            cf_similarity=cf_similarity,
            cf_product_map=cf_product_map,
            all_product_ids=all_product_ids,
            content_similarity=content_similarity,
            content_product_map=content_product_map,
            content_product_ids=content_product_ids
        )

        for model_name, ranked in rankings.items():

            metrics = evaluate_model(
                user_id=user_id,
                query_item=query_item,
                model_name=model_name,
                ranked=ranked,
                relevant=relevant
            )

            user_results.append(metrics)

        evaluated_users += 1

        if evaluated_users % 100 == 0:

            print(
                "Evaluated users:",
                evaluated_users
            )

    # ========================================================
    # SAVE USER METRICS
    # ========================================================

    user_metrics = pd.DataFrame(
        user_results
    )

    user_metrics_path = (
        f"{REPORT_DIR}/hybrid_v2_user_metrics.csv"
    )

    user_metrics.to_csv(
        user_metrics_path,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = (
        user_metrics
        .groupby("model")
        .mean(numeric_only=True)
        .reset_index()
    )

    summary_path = (
        f"{REPORT_DIR}/hybrid_v2_evaluation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 65)

    print("CORRECTED EVALUATION RESULTS")

    print("=" * 65)

    display_columns = [
        "model",
        "relevant_items",
        "candidate_count",
        "candidate_hits",
        "candidate_recall@100",
        "precision@5",
        "recall@5",
        "ndcg@5",
        "map@5",
        "hit_rate@5",
        "precision@10",
        "recall@10",
        "ndcg@10",
        "map@10",
        "hit_rate@10"
    ]

    print(
        summary[display_columns].to_string(
            index=False
        )
    )

    print("\nEvaluated users:", evaluated_users)

    print("Skipped users:", skipped_users)

    print("\nReports saved:")

    print(user_metrics_path)

    print(summary_path)

    print("\nEVALUATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    evaluate()
