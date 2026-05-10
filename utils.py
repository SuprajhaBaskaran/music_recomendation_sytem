"""
utils.py — Shared utilities for EmoTune
=========================================
Includes the 18-dimensional enriched state builder that combines:
  • Emotional position in VA space
  • Distance to target
  • Recent song audio features
  • User profile behavioral signals (from UserProfile.get_profile_features())
  • Contextual signals (time_of_day, fatigue)
"""

import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


DISTANCE_THRESHOLD = 0.50   # generous zone — ~2-3 rounds should reach it

TARGET_EMOTIONS = {
    "happy":     {"valence":  0.60, "arousal":  0.30},
    "calm":      {"valence":  0.50, "arousal": -0.40},
    "relaxed":   {"valence":  0.45, "arousal": -0.50},
    "focused":   {"valence":  0.35, "arousal":  0.20},
    "neutral":   {"valence":  0.00, "arousal":  0.00},
    "energetic": {"valence":  0.65, "arousal":  0.70},
}

REQUIRED_COLUMNS = [
    "artist_name", "track_name", "popularity", "genre",
    "danceability", "energy", "speechiness", "acousticness",
    "instrumentalness", "valence", "tempo",
]


def load_dataset(path: str = "spotify_data.csv") -> pd.DataFrame:
    print("[EmoTune] Loading full dataset — this may take 10-20s...")
    df = pd.read_csv(path)          # NO nrows limit — load all 1.1M songs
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

    df["popularity_norm"] = np.clip(df["popularity"] / 100.0, 0, 1)

    scaler = MinMaxScaler()
    df["tempo_scaled"] = scaler.fit_transform(df[["tempo"]])

    # Convert to [-1, 1] VA space
    df["song_valence_va"] = (df["valence"] * 2.0) - 1.0
    df["song_arousal_va"] = (df["energy"]  * 2.0) - 1.0

    print(f"[EmoTune] Dataset loaded: {len(df):,} songs across {df['genre'].nunique()} genres")
    return df


def target_to_va(target: str) -> tuple[float, float]:
    item = TARGET_EMOTIONS.get(target, TARGET_EMOTIONS["neutral"])
    return float(item["valence"]), float(item["arousal"])


def euclidean_distance(v1, a1, v2, a2) -> float:
    return float(np.sqrt((v1 - v2) ** 2 + (a1 - a2) ** 2))


def time_of_day_norm() -> float:
    """Returns 0–1 (midnight = 0, noon = 0.5, just before midnight = ~1)."""
    now = datetime.datetime.now()
    return (now.hour * 60 + now.minute) / (24 * 60)


# ── Enriched 18-dimensional state builder ───────────────────────

def build_state(
    current_v:       float,
    current_a:       float,
    target_v:        float,
    target_a:        float,
    recent_features: list,          # list of [valence, energy, danceability] per recent song
    recent_ratings:  list,          # list of int ratings (1-5)
    profile_features: list[float],  # 8-dim from UserProfile.get_profile_features()
    n_played:        int = 0,
) -> list[float]:
    """
    Builds the 18-dimensional enriched RL state:

    Index  Feature
    ─────  ───────────────────────────────────────────────────────
    0      current_valence          (VA space, -1 to +1)
    1      current_arousal
    2      target_valence
    3      target_arousal
    4      mood_distance_norm       (distance / 2.0, clipped 0-1)
    5      avg_song_valence         (last 3 songs)
    6      avg_song_energy
    7      avg_song_danceability
    8      avg_feedback_scaled      (ratings 1-5 → -1 to +1)
    9      count_norm               (n_played / 20, clipped 0-1)
    10–17  profile_features[0:8]   (from UserProfile)
    """
    mood_dist = euclidean_distance(current_v, current_a, target_v, target_a)

    if recent_features:
        arr = np.array(recent_features[-3:])
        avg_sv  = float(np.mean(arr[:, 0]))
        avg_se  = float(np.mean(arr[:, 1]))
        avg_sd  = float(np.mean(arr[:, 2]))
    else:
        avg_sv = avg_se = avg_sd = 0.0

    if recent_ratings:
        avg_fb = float(np.mean([(r - 3.0) / 2.0 for r in recent_ratings[-3:]]))
    else:
        avg_fb = 0.0

    count_norm = float(min(n_played / 20.0, 1.0))

    # Ensure profile_features is exactly 8 elements
    pf = list(profile_features)
    pf = (pf + [0.0] * 8)[:8]

    state = [
        float(current_v),
        float(current_a),
        float(target_v),
        float(target_a),
        float(min(mood_dist / 2.0, 1.0)),
        avg_sv,
        avg_se,
        avg_sd,
        avg_fb,
        count_norm,
    ] + [float(x) for x in pf]

    assert len(state) == 18, f"State dim mismatch: {len(state)}"
    return state


# ── Reward ──────────────────────────────────────────────────────

def rating_to_reward(rating: int) -> float:
    return {1: -1.0, 2: -0.5, 3: 0.0, 4: 0.5, 5: 1.0}.get(int(rating), 0.0)


def status_to_reward(status: str) -> float:
    return {"Played fully": 1.0, "Played partially": 0.2, "Skipped early": -1.0}.get(status, 0.0)


def calculate_reward(old_v, old_a, new_v, new_a, target_v, target_a,
                     rating, status, step: int = 0,
                     prev_improvement: float = 0.0,
                     prev_song_features: list = None,
                     curr_song_features: list = None) -> tuple[float, float, float, float]:
    """
    RL reward with 7 components:

      1. Relative improvement   -- % of remaining distance closed this round
      2. Trajectory bonus       -- 0.5 * prev_improvement (rewards consistency)
      3. Overshoot penalty      -- -0.5 if moved AWAY from target
      4. Step cost              -- -0.05 per round
      5. Tiered success bonus   -- +1 / +2 / +3 at d<0.5 / 0.3 / 0.2
      6. Diversity penalty      -- -0.3 if current song too similar to previous
      7. User feedback          -- rating + listen status
    """
    import numpy as np_local
    old_dist = euclidean_distance(old_v, old_a, target_v, target_a)
    new_dist = euclidean_distance(new_v, new_a, target_v, target_a)

    # 1. Relative improvement: [-1, 1]
    improvement_rel = (old_dist - new_dist) / (old_dist + 1e-6)

    # 2. Trajectory consistency: rewards sustained progress
    #    0.5 * current improvement + 0.3 * previous round's improvement
    #    Agents that improve consistently across rounds score higher
    trajectory_bonus = 0.5 * improvement_rel + 0.3 * max(prev_improvement, 0.0)


    # 3. Overshoot penalty
    overshoot_penalty = -0.5 if new_dist > old_dist else 0.0

    # 4. Step cost
    step_penalty = -0.05

    # 5. Tiered proximity bonus
    tier_bonus = 0.0
    if new_dist < 0.5:
        tier_bonus += 1.0
    if new_dist < 0.3:
        tier_bonus += 2.0
    if new_dist < 0.2:
        tier_bonus += 3.0

    # 6. Diversity penalty: -0.3 if cosine similarity to previous song > 0.92
    diversity_penalty = 0.0
    if prev_song_features and curr_song_features:
        p = np_local.array(prev_song_features, dtype=float)
        c = np_local.array(curr_song_features, dtype=float)
        p_norm = np_local.linalg.norm(p)
        c_norm = np_local.linalg.norm(c)
        if p_norm > 1e-6 and c_norm > 1e-6:
            cos_sim = float(np_local.dot(p, c) / (p_norm * c_norm))
            if cos_sim > 0.92:   # nearly identical song features
                diversity_penalty = -0.3

    # 7. User feedback
    feedback_reward = rating_to_reward(rating)   # in [-1, 1]
    listen_reward   = status_to_reward(status)   # in {-1, 0.2, 1}

    reward = (
        2.0 * improvement_rel
        + trajectory_bonus
        + overshoot_penalty
        + step_penalty
        + tier_bonus
        + diversity_penalty
        + 0.2 * feedback_reward
        + 0.1 * listen_reward
    )

    improvement_abs = old_dist - new_dist
    return float(reward), float(improvement_abs), float(old_dist), float(new_dist)


# ── IR metrics ──────────────────────────────────────────────────

def precision_at_k(ratings: list, k: int = 5) -> float:
    if not ratings:
        return 0.0
    values  = ratings[:k]
    return sum(1 for r in values if r >= 4) / len(values)


def ndcg_at_k(ratings: list, k: int = 5) -> float:
    if not ratings:
        return 0.0
    relevance = np.array([(r - 1) / 4.0 for r in ratings[:k]], dtype=float)

    def dcg(scores):
        if len(scores) == 0:
            return 0.0
        return float(np.sum((2 ** scores - 1) / np.log2(np.arange(2, len(scores) + 2))))

    actual = dcg(relevance)
    ideal  = dcg(np.sort(relevance)[::-1])
    return actual / ideal if ideal > 0 else 0.0


def diversity_score(df: pd.DataFrame) -> float:
    if len(df) < 2:
        return 0.0
    cols = ["valence", "energy", "danceability", "acousticness"]
    for c in cols:
        if c not in df.columns:
            return 0.0
    features = df[cols].values
    dists = [
        np.linalg.norm(features[i] - features[j])
        for i in range(len(features))
        for j in range(i + 1, len(features))
    ]
    return float(np.mean(dists)) if dists else 0.0