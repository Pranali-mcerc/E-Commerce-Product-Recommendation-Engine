import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb

from pathlib import Path


# ==================================================
# CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

EVENTS_PATH = ROOT_DIR / "data/processed/events_clean.csv"
PRODUCTS_PATH = ROOT_DIR / "data/processed/products_clean.csv"

MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "lightgbm_ranker.pkl"

RANDOM_STATE = 42
NEGATIVE_RATIO = 5

EVENT_WEIGHTS = {
    "view": 1,
    "cart": 2,
    "purchase": 3
}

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
    "pair_interaction_score"
]


# ==================================================
# 1. LOAD DATA
# ==================================================

def load_data():

    print("\n1. LOADING DATA")

    events = pd.read_csv(EVENTS_PATH)
    products = pd.read_csv(PRODUCTS_PATH)

    events["ts"] = pd.to_datetime(
        events["ts"],
        utc=True
    )

    events["event_weight"] = (
        events["event"]
        .map(EVENT_WEIGHTS)
        .fillna(0)
        .astype(int)
    )

    events = events.sort_values("ts").reset_index(drop=True)

    product_ids = products["item_id"].unique()

    print("Total events:", len(events))
    print("Total catalog products:", len(product_ids))
    print("Unique users:", events["user_id"].nunique())

    return events, product_ids


# ==================================================
# 2. TEMPORAL SPLIT
# ==================================================

def temporal_split(events):

    print("\n2. TEMPORAL DATA SPLIT")

    cutoff_70 = events["ts"].quantile(0.70)
    cutoff_85 = events["ts"].quantile(0.85)

    train_history = events[
        events["ts"] < cutoff_70
    ].copy()

    train_labels = events[
        (events["ts"] >= cutoff_70)
        & (events["ts"] < cutoff_85)
    ].copy()

    validation_history = events[
        events["ts"] < cutoff_85
    ].copy()

    validation_labels = events[
        events["ts"] >= cutoff_85
    ].copy()

    print("Training history:", len(train_history))
    print("Training label events:", len(train_labels))
    print("Validation history:", len(validation_history))
    print("Validation label events:", len(validation_labels))

    return (
        train_history,
        train_labels,
        validation_history,
        validation_labels
    )


# ==================================================
# 3. BUILD HISTORICAL FEATURES
# ==================================================

def build_features(history, all_product_ids):

    print("\n3. BUILDING HISTORICAL FEATURES")

    user_features = history.groupby("user_id").agg(

        user_total_interactions=("event", "count"),

        user_unique_products=("item_id", "nunique"),

        user_purchases=(
            "event",
            lambda x: (x == "purchase").sum()
        ),

        user_avg_event_weight=("event_weight", "mean")

    ).reset_index()

    product_features = history.groupby("item_id").agg(

        product_total_interactions=("event", "count"),

        product_unique_users=("user_id", "nunique"),

        product_views=(
            "event",
            lambda x: (x == "view").sum()
        ),

        product_carts=(
            "event",
            lambda x: (x == "cart").sum()
        ),

        product_purchases=(
            "event",
            lambda x: (x == "purchase").sum()
        )

    ).reset_index()

    # Include every catalog product.
    product_features = pd.DataFrame({
        "item_id": all_product_ids
    }).merge(
        product_features,
        on="item_id",
        how="left"
    )

    numeric_columns = [
        "product_total_interactions",
        "product_unique_users",
        "product_views",
        "product_carts",
        "product_purchases"
    ]

    product_features[numeric_columns] = (
        product_features[numeric_columns].fillna(0)
    )

    product_features["product_popularity"] = (
        product_features["product_views"]
        + 3 * product_features["product_carts"]
        + 5 * product_features["product_purchases"]
    )

    pair_features = history.groupby(
        ["user_id", "item_id"]
    ).agg(

        pair_interaction_count=("event", "count"),

        pair_interaction_score=("event_weight", "sum")

    ).reset_index()

    return user_features, product_features, pair_features


# ==================================================
# 4. CREATE FUTURE RELEVANCE LABELS
# ==================================================

def create_labels(label_events):

    labels = label_events.groupby(
        ["user_id", "item_id"]
    ).agg(

        label=("event_weight", "max")

    ).reset_index()

    return labels


# ==================================================
# 5. CREATE CORRECT RANKING DATASET
# ==================================================

def create_ranking_dataset(
    history,
    label_events,
    all_product_ids,
    dataset_name
):

    print(f"\n4. CREATING {dataset_name.upper()} DATASET")

    user_features, product_features, pair_features = (
        build_features(history, all_product_ids)
    )

    positive_pairs = create_labels(label_events)

    if positive_pairs.empty:
        raise ValueError(
            f"No positive labels found for {dataset_name}"
        )

    positive_pairs["is_positive"] = 1

    # Historical products interacted with by each user
    historical_items = history.groupby(
        "user_id"
    )["item_id"].apply(set).to_dict()

    # Future positive items for each user
    positive_items = positive_pairs.groupby(
        "user_id"
    )["item_id"].apply(set).to_dict()

    rng = np.random.default_rng(RANDOM_STATE)

    negative_rows = []

    # Generate negatives without historical or future positives
    for user_id in positive_items:

        excluded_items = (
            historical_items.get(user_id, set())
            | positive_items.get(user_id, set())
        )

        available_items = np.array([
            item
            for item in all_product_ids
            if item not in excluded_items
        ])

        positive_count = len(positive_items[user_id])

        negative_count = min(
            len(available_items),
            positive_count * NEGATIVE_RATIO
        )

        if negative_count == 0:
            continue

        sampled_items = rng.choice(
            available_items,
            size=negative_count,
            replace=False
        )

        for item_id in sampled_items:

            negative_rows.append({

                "user_id": user_id,
                "item_id": item_id,
                "label": 0,
                "is_positive": 0

            })

    negative_pairs = pd.DataFrame(negative_rows)

    ranking_data = pd.concat(
        [positive_pairs, negative_pairs],
        ignore_index=True
    )

    ranking_data = ranking_data.merge(
        user_features,
        on="user_id",
        how="left"
    )

    ranking_data = ranking_data.merge(
        product_features,
        on="item_id",
        how="left"
    )

    ranking_data = ranking_data.merge(
        pair_features,
        on=["user_id", "item_id"],
        how="left"
    )

    ranking_data = ranking_data.fillna(0)

    ranking_data = ranking_data.sort_values(
        ["user_id", "label"],
        ascending=[True, False]
    ).reset_index(drop=True)

    print("Positive samples:", len(positive_pairs))
    print("Negative samples:", len(negative_pairs))
    print("Total samples:", len(ranking_data))

    # Verify that negative examples are not historical interactions
    negative_data = ranking_data[
        ranking_data["label"] == 0
    ]

    assert (
        negative_data["pair_interaction_count"] == 0
    ).all(), "Historical interactions found in negative samples!"

    print("Negative sampling verification: PASSED")

    return ranking_data


# ==================================================
# 6. PREPARE RANKING DATA
# ==================================================

def prepare_ranking_data(data):

    data = data.sort_values(
        ["user_id", "label"],
        ascending=[True, False]
    ).reset_index(drop=True)

    X = data[FEATURE_COLUMNS].astype(float)

    y = data["label"].astype(int)

    group = data.groupby(
        "user_id",
        sort=False
    ).size().tolist()

    assert sum(group) == len(data)

    return X, y, group


# ==================================================
# 7. TRAIN LIGHTGBM RANKER
# ==================================================

def train_model(train_data, validation_data):

    print("\n5. TRAINING LIGHTGBM RANKER")

    X_train, y_train, train_group = (
        prepare_ranking_data(train_data)
    )

    X_val, y_val, val_group = (
        prepare_ranking_data(validation_data)
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Training query groups:", len(train_group))
    print("Validation query groups:", len(val_group))

    ranker = lgb.LGBMRanker(

        objective="lambdarank",

        metric="ndcg",

        n_estimators=300,

        learning_rate=0.05,

        num_leaves=15,

        max_depth=6,

        min_child_samples=30,

        reg_lambda=1.0,

        random_state=RANDOM_STATE,

        importance_type="gain",

        verbosity=-1

    )

    ranker.fit(

        X_train,

        y_train,

        group=train_group,

        eval_set=[(X_val, y_val)],

        eval_group=[val_group],

        eval_at=[10],

        callbacks=[

            lgb.early_stopping(
                stopping_rounds=30,
                verbose=True
            ),

            lgb.log_evaluation(
                period=25
            )

        ]

    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_data = {

        "model": ranker,

        "feature_columns": FEATURE_COLUMNS,

        "best_iteration": ranker.best_iteration_,

        "model_type": "LightGBM LambdaRank",

        "negative_ratio": NEGATIVE_RATIO

    }

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model_data, file)

    print("\nModel saved:", MODEL_PATH)

    return ranker


# ==================================================
# 8. FEATURE IMPORTANCE
# ==================================================

def show_feature_importance(model):

    print("\n6. FEATURE IMPORTANCE")

    importance = pd.DataFrame({

        "feature": FEATURE_COLUMNS,

        "importance": model.feature_importances_

    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    print(importance.to_string(index=False))


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    print("=" * 60)
    print("CORRECTED LIGHTGBM PRODUCT RANKER")
    print("=" * 60)

    events, all_product_ids = load_data()

    (
        train_history,
        train_labels,
        validation_history,
        validation_labels
    ) = temporal_split(events)

    train_data = create_ranking_dataset(
        train_history,
        train_labels,
        all_product_ids,
        "training"
    )

    validation_data = create_ranking_dataset(
        validation_history,
        validation_labels,
        all_product_ids,
        "validation"
    )

    model = train_model(
        train_data,
        validation_data
    )

    show_feature_importance(model)

    print("\n" + "=" * 60)
    print("CORRECTED RANKING MODEL TRAINING COMPLETED")
    print("=" * 60)

    print("Model:", MODEL_PATH)
    print("Algorithm: LightGBM LambdaRank")
    print("Negative sampling: Verified")
    print("Evaluation metric: NDCG@10")
    print("Status: SUCCESS")