import os
import pickle
import random
import warnings

from collections import defaultdict

import numpy as np
import pandas as pd
import lightgbm as lgb

from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


warnings.filterwarnings("ignore")

RANDOM_STATE = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ============================================================
# CONFIGURATION
# ============================================================

EVENT_WEIGHTS = {
    "view": 1,
    "cart": 3,
    "purchase": 5
}

TOP_CANDIDATES = 100
NEGATIVE_SAMPLES = 50


FEATURE_COLUMNS = [
    "user_total_interactions",
    "user_unique_products",
    "user_purchases",
    "user_avg_event_weight",

    "product_total_interactions",
    "product_unique_users",
    "product_views",
    "product_carts",
    "product_purchases",
    "product_popularity",

    "pair_interaction_count",
    "pair_interaction_score",

    "cf_similarity",
    "content_similarity",

    "category_preference",
    "brand_preference",
    "price_affinity"
]


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():

    print("\n1. LOADING DATA")

    products = pd.read_csv(
        "data/processed/products_clean.csv"
    )

    events = pd.read_csv(
        "data/processed/events_clean.csv"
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

    return products, events


# ============================================================
# 2. LOAD CONTENT MODEL ONLY
# ============================================================

def load_content_model():

    print("\n2. LOADING CONTENT MODEL")

    with open(
        "models/content_based.pkl",
        "rb"
    ) as file:

        content_model = pickle.load(file)

    print("Content model loaded successfully.")

    return content_model


# ============================================================
# 3. TEMPORAL DATA SPLIT
# ============================================================

def temporal_split(events):

    print("\n3. TEMPORAL DATA SPLIT")

    events = events.sort_values(
        "ts"
    ).reset_index(drop=True)

    cutoff_70 = events["ts"].quantile(0.70)
    cutoff_85 = events["ts"].quantile(0.85)

    train_history = events[
        events["ts"] <= cutoff_70
    ].copy()

    train_labels = events[
        (events["ts"] > cutoff_70)
        & (events["ts"] <= cutoff_85)
    ].copy()

    validation_history = events[
        events["ts"] <= cutoff_85
    ].copy()

    validation_labels = events[
        events["ts"] > cutoff_85
    ].copy()

    print("Training history:", len(train_history))
    print("Training labels:", len(train_labels))

    print(
        "Validation history:",
        len(validation_history)
    )

    print(
        "Validation labels:",
        len(validation_labels)
    )

    return (
        train_history,
        train_labels,
        validation_history,
        validation_labels
    )


# ============================================================
# 4. BUILD COLLABORATIVE FILTERING FROM HISTORY
# ============================================================

def build_cf_model_from_history(history):

    print("\nBUILDING HISTORY-BASED CF MODEL")

    interactions = (
        history
        .groupby(["user_id", "item_id"])["event_weight"]
        .sum()
        .reset_index()
    )

    user_ids = sorted(
        interactions["user_id"].unique()
    )

    item_ids = sorted(
        interactions["item_id"].unique()
    )

    user_map = {
        user: idx
        for idx, user in enumerate(user_ids)
    }

    item_map = {
        item: idx
        for idx, item in enumerate(item_ids)
    }

    rows = interactions["user_id"].map(
        user_map
    ).to_numpy()

    cols = interactions["item_id"].map(
        item_map
    ).to_numpy()

    values = interactions["event_weight"].to_numpy(
        dtype=float
    )

    interaction_matrix = csr_matrix(
        (values, (rows, cols)),
        shape=(len(user_ids), len(item_ids))
    )

    similarity_matrix = cosine_similarity(
        interaction_matrix.T,
        dense_output=False
    )

    similar_items = {}

    for item_idx, item_id in enumerate(item_ids):

        row = similarity_matrix.getrow(item_idx)

        indices = row.indices
        scores = row.data

        valid = indices != item_idx

        indices = indices[valid]
        scores = scores[valid]

        top_indices = np.argsort(
            scores
        )[::-1][:50]

        similar_items[item_id] = [
            (
                item_ids[indices[i]],
                float(scores[i])
            )
            for i in top_indices
        ]

    print("CF products:", len(similar_items))

    return {
        "similar_items": similar_items
    }


# ============================================================
# 5. BUILD USER / PRODUCT / PAIR FEATURES
# ============================================================

def build_history_features(history, products):

    print("\nBUILDING HISTORY FEATURES")

    user_stats = {}
    product_stats = {}
    pair_stats = {}

    user_category = defaultdict(
        lambda: defaultdict(float)
    )

    user_brand = defaultdict(
        lambda: defaultdict(float)
    )

    user_prices = defaultdict(list)

    # User features

    for user_id, group in history.groupby("user_id"):

        user_stats[user_id] = {
            "user_total_interactions": len(group),

            "user_unique_products": (
                group["item_id"].nunique()
            ),

            "user_purchases": int(
                (group["event"] == "purchase").sum()
            ),

            "user_avg_event_weight": float(
                group["event_weight"].mean()
            )
        }

    # Product features

    for item_id, group in history.groupby("item_id"):

        product_stats[item_id] = {
            "product_total_interactions": len(group),

            "product_unique_users": (
                group["user_id"].nunique()
            ),

            "product_views": int(
                (group["event"] == "view").sum()
            ),

            "product_carts": int(
                (group["event"] == "cart").sum()
            ),

            "product_purchases": int(
                (group["event"] == "purchase").sum()
            ),

            "product_popularity": float(
                group["event_weight"].sum()
            )
        }

    # User-item pair features

    for (user_id, item_id), group in history.groupby(
        ["user_id", "item_id"]
    ):

        pair_stats[(user_id, item_id)] = {
            "pair_interaction_count": len(group),

            "pair_interaction_score": float(
                group["event_weight"].sum()
            )
        }

    # User category / brand preferences

    product_lookup = products.set_index("item_id")

    for row in history.itertuples():

        if row.item_id not in product_lookup.index:
            continue

        product = product_lookup.loc[row.item_id]

        user_category[row.user_id][
            product["category"]
        ] += row.event_weight

        user_brand[row.user_id][
            product["brand"]
        ] += row.event_weight

        user_prices[row.user_id].append(
            float(product["price"])
        )

    return (
        user_stats,
        product_stats,
        pair_stats,
        user_category,
        user_brand,
        user_prices
    )


# ============================================================
# 6. BUILD HYBRID CANDIDATES
# ============================================================

def build_candidate_scores(
    user_id,
    history,
    cf_model,
    content_model,
    popular_items
):

    cf_scores = defaultdict(float)
    content_scores = defaultdict(float)

    similar_items = cf_model["similar_items"]

    content_matrix = content_model[
        "content_similarity"
    ]

    product_ids = content_model["product_ids"]

    product_index = content_model["product_index"]

    user_history = history[
        history["user_id"] == user_id
    ]

    interacted_items = set(
        user_history["item_id"].unique()
    )

    # Collaborative filtering candidates

    for item_id in interacted_items:

        for candidate, score in similar_items.get(
            item_id, []
        ):

            if candidate not in interacted_items:

                cf_scores[candidate] = max(
                    cf_scores[candidate],
                    float(score)
                )

    # Content-based candidates

    for item_id in interacted_items:

        if item_id not in product_index:
            continue

        idx = product_index[item_id]

        row = content_matrix.getrow(idx)

        if row.nnz == 0:
            continue

        top_positions = np.argsort(
            row.data
        )[-50:][::-1]

        for position in top_positions:

            candidate_idx = row.indices[position]

            score = float(
                row.data[position]
            )

            candidate = product_ids[candidate_idx]

            if candidate not in interacted_items:

                content_scores[candidate] = max(
                    content_scores[candidate],
                    score
                )

    # Hybrid scoring

    all_candidates = (
        set(cf_scores)
        | set(content_scores)
    )

    hybrid_scores = {}

    for item_id in all_candidates:

        hybrid_scores[item_id] = (
            0.60 * cf_scores.get(item_id, 0)
            +
            0.40 * content_scores.get(item_id, 0)
        )

    ranked = sorted(
        hybrid_scores,
        key=hybrid_scores.get,
        reverse=True
    )

    ranked = ranked[:TOP_CANDIDATES]

    # Popularity fallback

    for item_id in popular_items:

        if len(ranked) >= TOP_CANDIDATES:
            break

        if (
            item_id not in interacted_items
            and item_id not in ranked
        ):

            ranked.append(item_id)

    return (
        ranked,
        cf_scores,
        content_scores,
        interacted_items
    )


# ============================================================
# 7. CREATE RANKING FEATURES
# ============================================================

def create_user_features(
    user_id,
    candidate_items,
    history,
    products,
    models,
    cf_model,
    content_model,
    popular_items
):

    (
        user_stats,
        product_stats,
        pair_stats,
        user_category,
        user_brand,
        user_prices
    ) = models

    (
        candidates,
        cf_scores,
        content_scores,
        interacted_items
    ) = build_candidate_scores(
        user_id,
        history,
        cf_model,
        content_model,
        popular_items
    )

    # Include future positive candidates for training labels

    candidates = list(
        dict.fromkeys(
            candidates + list(candidate_items)
        )
    )

    product_lookup = products.set_index(
        "item_id"
    )

    user_info = user_stats.get(
        user_id,
        {
            "user_total_interactions": 0,
            "user_unique_products": 0,
            "user_purchases": 0,
            "user_avg_event_weight": 0
        }
    )

    category_profile = user_category.get(
        user_id, {}
    )

    brand_profile = user_brand.get(
        user_id, {}
    )

    price_history = user_prices.get(
        user_id, []
    )

    category_total = (
        sum(category_profile.values()) or 1
    )

    brand_total = (
        sum(brand_profile.values()) or 1
    )

    average_price = (
        float(np.mean(price_history))
        if price_history else 0
    )

    rows = []

    for item_id in candidates:

        if item_id not in product_lookup.index:
            continue

        product = product_lookup.loc[item_id]

        product_info = product_stats.get(
            item_id,
            {
                "product_total_interactions": 0,
                "product_unique_users": 0,
                "product_views": 0,
                "product_carts": 0,
                "product_purchases": 0,
                "product_popularity": 0
            }
        )

        pair_info = pair_stats.get(
            (user_id, item_id),
            {
                "pair_interaction_count": 0,
                "pair_interaction_score": 0
            }
        )

        category_preference = (
            category_profile.get(
                product["category"], 0
            ) / category_total
        )

        brand_preference = (
            brand_profile.get(
                product["brand"], 0
            ) / brand_total
        )

        price = float(product["price"])

        if average_price > 0:

            price_affinity = (
                1 / (
                    1 + abs(
                        np.log1p(price)
                        - np.log1p(average_price)
                    )
                )
            )

        else:

            price_affinity = 0

        rows.append({
            "user_id": user_id,
            "item_id": item_id,

            **user_info,
            **product_info,
            **pair_info,

            "cf_similarity": cf_scores.get(
                item_id, 0
            ),

            "content_similarity": content_scores.get(
                item_id, 0
            ),

            "category_preference": (
                category_preference
            ),

            "brand_preference": (
                brand_preference
            ),

            "price_affinity": price_affinity
        })

    return pd.DataFrame(rows)


# ============================================================
# 8. CREATE RANKING DATASET
# ============================================================

def create_ranking_dataset(
    history,
    label_events,
    products,
    content_model,
    popular_items,
    dataset_name
):

    print("\n" + "=" * 55)
    print("CREATING", dataset_name.upper())
    print("=" * 55)

    # Build CF ONLY from current history

    cf_model = build_cf_model_from_history(
        history
    )

    # Build all historical features

    models = build_history_features(
        history,
        products
    )

    positive_labels = (
        label_events
        .groupby(["user_id", "item_id"])
        ["event_weight"]
        .max()
        .reset_index()
    )

    positive_labels["label"] = (
        positive_labels["event_weight"].astype(int)
    )

    all_user_rows = []

    users = sorted(
        positive_labels["user_id"].unique()
    )

    for index, user_id in enumerate(users, 1):

        user_positive = positive_labels[
            positive_labels["user_id"] == user_id
        ]

        positive_items = set(
            user_positive["item_id"]
        )

        candidates = create_user_features(
            user_id,
            positive_items,
            history,
            products,
            models,
            cf_model,
            content_model,
            popular_items
        )

        if candidates.empty:
            continue

        label_map = dict(
            zip(
                user_positive["item_id"],
                user_positive["label"]
            )
        )

        candidates["label"] = (
            candidates["item_id"]
            .map(label_map)
            .fillna(0)
            .astype(int)
        )

        positive_rows = candidates[
            candidates["label"] > 0
        ]

        negative_rows = candidates[
            candidates["label"] == 0
        ]

        if positive_rows.empty:
            continue

        if len(negative_rows) > NEGATIVE_SAMPLES:

            negative_rows = negative_rows.sample(
                n=NEGATIVE_SAMPLES,
                random_state=RANDOM_STATE
            )

        user_data = pd.concat(
            [
                positive_rows,
                negative_rows
            ],
            ignore_index=True
        )

        user_data = user_data.sample(
            frac=1,
            random_state=RANDOM_STATE
        )

        all_user_rows.append(user_data)

        if index % 100 == 0:

            print(
                f"Processed {index}/{len(users)} users"
            )

    if not all_user_rows:

        raise ValueError(
            "No ranking samples generated."
        )

    dataset = pd.concat(
        all_user_rows,
        ignore_index=True
    )

    dataset = dataset.sort_values(
        "user_id"
    ).reset_index(drop=True)

    groups = (
        dataset.groupby("user_id")
        .size()
        .tolist()
    )

    X = dataset[
        FEATURE_COLUMNS
    ].replace(
        [np.inf, -np.inf],
        0
    ).fillna(0)

    y = dataset["label"].astype(int)

    print("\nDATASET SUMMARY")

    print("Samples:", len(dataset))
    print("Users:", len(groups))

    print(
        "Positive samples:",
        int((y > 0).sum())
    )

    print(
        "Negative samples:",
        int((y == 0).sum())
    )

    print(
        "Feature count:",
        len(FEATURE_COLUMNS)
    )

    return X, y, groups


# ============================================================
# 9. TRAIN LIGHTGBM RANKER
# ============================================================

def train_model(
    X_train,
    y_train,
    train_groups,
    X_valid,
    y_valid,
    valid_groups
):

    print("\nTRAINING LIGHTGBM RANKER V2")

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",

        n_estimators=150,
        learning_rate=0.03,

        num_leaves=15,
        max_depth=6,

        min_child_samples=20,
        reg_lambda=2.0,

        random_state=RANDOM_STATE,
        verbosity=-1
    )

    model.fit(
        X_train,
        y_train,

        group=train_groups,

        eval_set=[
            (X_valid, y_valid)
        ],

        eval_group=[
            valid_groups
        ],

        eval_at=[10],

        callbacks=[
            lgb.early_stopping(20),
            lgb.log_evaluation(10)
        ]
    )

    return model


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 60)
    print("E-COMMERCE PRODUCT RANKER V2")
    print("=" * 60)

    products, events = load_data()

    content_model = load_content_model()

    (
        train_history,
        train_labels,
        validation_history,
        validation_labels
    ) = temporal_split(events)

    # Popular products from training history only

    popular_items = (
        train_history
        .groupby("item_id")["event_weight"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )

    # Training dataset

    X_train, y_train, train_groups = (
        create_ranking_dataset(
            train_history,
            train_labels,
            products,
            content_model,
            popular_items,
            "Training Dataset"
        )
    )

    # Validation dataset uses validation history only

    X_valid, y_valid, valid_groups = (
        create_ranking_dataset(
            validation_history,
            validation_labels,
            products,
            content_model,
            popular_items,
            "Validation Dataset"
        )
    )

    print("\nTRAINING AND VALIDATION CHECKS")

    assert len(X_train) == len(y_train)
    assert len(X_valid) == len(y_valid)

    assert sum(train_groups) == len(X_train)
    assert sum(valid_groups) == len(X_valid)

    assert X_train.columns.tolist() == FEATURE_COLUMNS
    assert X_valid.columns.tolist() == FEATURE_COLUMNS

    print("Training group verification: PASSED")
    print("Validation group verification: PASSED")
    print("Feature verification: PASSED")

    # Train model

    model = train_model(
        X_train,
        y_train,
        train_groups,
        X_valid,
        y_valid,
        valid_groups
    )

    # Save model

    os.makedirs(
        "models",
        exist_ok=True
    )

    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "model_version": "V2",
        "event_weights": EVENT_WEIGHTS
    }

    model_path = (
        "models/lightgbm_ranker_v2.pkl"
    )

    with open(
        model_path,
        "wb"
    ) as file:

        pickle.dump(
            artifact,
            file
        )

    # Feature importance

    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        "reports/ranker_v2_feature_importance.csv",
        index=False
    )

    # Final output

    print("\n" + "=" * 60)
    print("LIGHTGBM RANKER V2 COMPLETED")
    print("=" * 60)

    print(
        "Best iteration:",
        model.best_iteration_
    )

    print(
        "Model saved:",
        model_path
    )

    print("\nFEATURE IMPORTANCE")

    print(
        importance.to_string(index=False)
    )


if __name__ == "__main__":
    main()
