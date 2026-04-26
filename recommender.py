import numpy as np
from sklearn.neighbors import NearestNeighbors


class MusicRecommender:
    def __init__(self, df):
        self.df = df.copy()

        self.feature_cols = [
            "valence",
            "energy",
            "danceability",
            "tempo_scaled",
            "acousticness"
        ]

        self.nn = NearestNeighbors(
            n_neighbors=min(80, len(self.df)),
            metric="euclidean"
        )

        self.nn.fit(self.df[self.feature_cols].values)

    def cold_start_recommend(self, target_v, target_a, played_songs=None, n=3):
        played_songs = played_songs or set()

        df = self.df.copy()
        df = df[~df["track_name"].isin(played_songs)]

        if len(df) == 0:
            df = self.df.copy()

        df["mood_distance"] = np.sqrt(
            (df["song_valence_va"] - target_v) ** 2 +
            (df["song_arousal_va"] - target_a) ** 2
        )

        max_dist = df["mood_distance"].max()

        if max_dist == 0:
            df["mood_match_score"] = 1.0
        else:
            df["mood_match_score"] = 1.0 - (df["mood_distance"] / max_dist)

        df["cold_start_score"] = (
            0.60 * df["popularity_norm"] +
            0.40 * df["mood_match_score"]
        )

        return df.sort_values("cold_start_score", ascending=False).head(n)

    def recommend_from_action(self, action, played_songs=None, n=3):
        played_songs = played_songs or set()

        action = np.array(action, dtype=float).reshape(1, -1)

        distances, indices = self.nn.kneighbors(action)

        candidates = self.df.iloc[indices[0]].copy()
        candidates["nn_distance"] = distances[0]

        candidates = candidates[~candidates["track_name"].isin(played_songs)]

        if len(candidates) == 0:
            candidates = self.df.copy()
            candidates["nn_distance"] = 0.0

        max_d = candidates["nn_distance"].max()

        if max_d == 0:
            candidates["similarity_score"] = 1.0
        else:
            candidates["similarity_score"] = 1.0 - (
                candidates["nn_distance"] / max_d
            )

        candidates["final_score"] = (
            0.70 * candidates["similarity_score"] +
            0.30 * candidates["popularity_norm"]
        )

        return candidates.sort_values("final_score", ascending=False).head(n)