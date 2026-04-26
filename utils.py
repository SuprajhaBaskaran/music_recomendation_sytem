import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


TARGET_EMOTIONS = {
    "happy": {"valence": 0.80, "arousal": 0.60},
    "calm": {"valence": 0.60, "arousal": -0.50},
    "relaxed": {"valence": 0.50, "arousal": -0.60},
    "focused": {"valence": 0.40, "arousal": 0.20},
    "neutral": {"valence": 0.00, "arousal": 0.00},
    "energetic": {"valence": 0.70, "arousal": 0.80},
}


REQUIRED_COLUMNS = [
    "artist_name", "track_name", "popularity", "genre",
    "danceability", "energy", "speechiness", "acousticness",
    "instrumentalness", "valence", "tempo",
]


def load_dataset(path="spotify_data.csv"):
    # 🔥 IMPORTANT: limit dataset (prevents crash)
    df = pd.read_csv(path, nrows=50000)

    df.columns = df.columns.str.lower().str.strip()

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")

    df = df[REQUIRED_COLUMNS].copy()

    numeric_cols = [
        "popularity", "danceability", "energy", "speechiness",
        "acousticness", "instrumentalness", "valence", "tempo",
    ]

    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna().reset_index(drop=True)

    # Normalize popularity
    df["popularity_norm"] = np.clip(df["popularity"] / 100.0, 0, 1)

    # Scale tempo
    scaler = MinMaxScaler()
    df["tempo_scaled"] = scaler.fit_transform(df[["tempo"]])

    # Convert to valence-arousal space [-1, 1]
    df["song_valence_va"] = (df["valence"] * 2.0) - 1.0
    df["song_arousal_va"] = (df["energy"] * 2.0) - 1.0

    return df


def target_to_va(target):
    item = TARGET_EMOTIONS.get(target, TARGET_EMOTIONS["neutral"])
    return float(item["valence"]), float(item["arousal"])


def euclidean_distance(v1, a1, v2, a2):
    return float(np.sqrt((v1 - v2) ** 2 + (a1 - a2) ** 2))


def rating_to_reward(rating):
    return {
        1: -1.0,
        2: -0.5,
        3: 0.0,
        4: 0.5,
        5: 1.0,
    }.get(int(rating), 0.0)


def status_to_reward(status):
    if status == "Played fully":
        return 1.0
    if status == "Played partially":
        return 0.2
    if status == "Skipped early":
        return -1.0
    return 0.0


def calculate_reward(
    old_v,
    old_a,
    new_v,
    new_a,
    target_v,
    target_a,
    rating,
    status,
):
    old_dist = euclidean_distance(old_v, old_a, target_v, target_a)
    new_dist = euclidean_distance(new_v, new_a, target_v, target_a)

    emotion_improvement = old_dist - new_dist

    feedback_reward = rating_to_reward(rating)
    listen_reward = status_to_reward(status)

    reward = (
        0.50 * emotion_improvement +
        0.30 * feedback_reward +
        0.20 * listen_reward
    )

    return (
        float(reward),
        float(emotion_improvement),
        float(old_dist),
        float(new_dist),
    )


def precision_at_k(ratings, k=5):
    if len(ratings) == 0:
        return 0.0

    values = ratings[:k]
    relevant = sum(1 for r in values if r >= 4)

    return relevant / len(values)


def ndcg_at_k(ratings, k=5):
    if len(ratings) == 0:
        return 0.0

    relevance = np.array([(r - 1) / 4.0 for r in ratings[:k]], dtype=float)

    def dcg(scores):
        if len(scores) == 0:
            return 0.0
        return float(
            np.sum(
                (2 ** scores - 1) /
                np.log2(np.arange(2, len(scores) + 2))
            )
        )

    actual = dcg(relevance)
    ideal = dcg(np.sort(relevance)[::-1])

    if ideal == 0:
        return 0.0

    return actual / ideal


def diversity_score(df):
    if len(df) < 2:
        return 0.0

    required = ["valence", "energy", "danceability", "acousticness"]

    for col in required:
        if col not in df.columns:
            return 0.0

    features = df[required].values

    dists = []

    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            dists.append(np.linalg.norm(features[i] - features[j]))

    if len(dists) == 0:
        return 0.0

    return float(np.mean(dists))