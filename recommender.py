"""
recommender.py — Music Recommendation Engine
=============================================
Three recommendation modes:
  1. cold_start_recommend   — popularity + mood match (first time)
  2. profile_seeded_recommend — blends user audio prefs with target VA
  3. recommend_from_action  — SAC action → nearest-neighbour songs
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors


class MusicRecommender:

    FEATURE_COLS = ["valence", "energy", "danceability", "tempo_scaled", "acousticness"]

    def __init__(self, df):
        self.df = df.copy()
        self.nn = NearestNeighbors(
            n_neighbors=min(80, len(self.df)),
            metric="euclidean",
        )
        self.nn.fit(self.df[self.FEATURE_COLS].values)

    # ── Mode 1: Cold Start ───────────────────────────────────────

    def cold_start_recommend(self, target_v: float, target_a: float,
                             played_songs=None, language: str = "all",
                             genres: list = None, n: int = 3):
        """
        Cold start — used in the real app for round 1.
        Ranks by: 60% popularity + 40% VA mood match.
        Has oracle knowledge of target VA.
        """
        played_songs = played_songs or set()
        df = self._filter(played_songs, language, genres)

        df["mood_distance"] = np.sqrt(
            (df["song_valence_va"] - target_v) ** 2 +
            (df["song_arousal_va"] - target_a) ** 2
        )
        max_d = df["mood_distance"].max()
        df["mood_match_score"] = 1.0 - (df["mood_distance"] / max_d if max_d > 0 else 0)
        df["score"] = 0.60 * df["popularity_norm"] + 0.40 * df["mood_match_score"]

        top = df.sort_values("score", ascending=False).head(20)
        return top.sample(n=min(n, len(top)), random_state=None)

    def popularity_only_recommend(self, played_songs=None,
                                  language: str = "all",
                                  genres: list = None, n: int = 3):
        """
        Truly blind baseline — ZERO knowledge of target emotion.
        Uses only song popularity. Simulates a real cold-start where
        the system has no idea what the user wants emotionally.
        Used by the eval pipeline cold baseline (not the real app).
        """
        played_songs = played_songs or set()
        df = self._filter(played_songs, language, genres)
        # 75% popularity weight + 25% noise so it's not fully deterministic
        noise = np.random.uniform(0, 0.25, size=len(df))
        df["score"] = 0.75 * df["popularity_norm"] + 0.25 * noise
        top = df.sort_values("score", ascending=False).head(30)
        return top.sample(n=min(n, len(top)), random_state=None)

    # ── Mode 2: Profile-Seeded (warm start) ─────────────────────

    def profile_seeded_recommend(self, audio_pref: list, target_v: float,
                                 target_a: float, played_songs=None,
                                 language: str = "all", genres: list = None,
                                 n: int = 3):
        """
        Warm start using user audio preference vector.
        Blends: 40% pref match + 40% VA mood match + 20% popularity.
        """
        played_songs = played_songs or set()
        df = self._filter(played_songs, language, genres)

        pref = np.array(audio_pref, dtype=float)

        # Distance from each song to user's preferred audio features
        song_feats = df[self.FEATURE_COLS].values
        pref_dists = np.linalg.norm(song_feats - pref, axis=1)
        max_pd     = pref_dists.max()
        df["pref_score"] = 1.0 - (pref_dists / max_pd if max_pd > 0 else 0)

        # VA mood match
        df["mood_distance"] = np.sqrt(
            (df["song_valence_va"] - target_v) ** 2 +
            (df["song_arousal_va"] - target_a) ** 2
        )
        max_md = df["mood_distance"].max()
        df["mood_score"] = 1.0 - (df["mood_distance"] / max_md if max_md > 0 else 0)

        df["score"] = (
            0.40 * df["pref_score"] +
            0.40 * df["mood_score"] +
            0.20 * df["popularity_norm"]
        )

        top = df.sort_values("score", ascending=False).head(20)
        return top.sample(n=min(n, len(top)), random_state=None)

    # ── Mode 3: SAC Action → kNN ────────────────────────────────

    def recommend_from_action(self, action, played_songs=None,
                              language: str = "all", genres: list = None,
                              n: int = 3):
        """
        Map SAC continuous action to songs using SOFT TOP-K SAMPLING.

        Instead of always returning the single nearest neighbour (hard KNN),
        we:
          1. Find the top-20 nearest candidates in feature space
          2. Score them with a softmax over similarity scores
          3. Sample WITHOUT replacement using those probabilities

        This gives the RL agent probabilistic control over outcomes,
        prevents deterministic shortcutting, and encourages exploration.
        """
        played_songs = played_songs or set()
        action_arr = np.array(action, dtype=float).reshape(1, -1)

        # Retrieve more candidates so filtering doesn't empty the pool
        k = min(40, len(self.df))
        distances, indices = self.nn.kneighbors(action_arr, n_neighbors=k)
        candidates = self.df.iloc[indices[0]].copy()
        candidates["nn_distance"] = distances[0]

        # Apply filters
        candidates = self._filter_df(candidates, played_songs, language, genres)

        if len(candidates) == 0:
            # Fallback: unfiltered, just remove played
            candidates = self.df.iloc[indices[0]].copy()
            candidates["nn_distance"] = distances[0]
            candidates = candidates[~candidates["track_name"].isin(played_songs)]

        if len(candidates) == 0:
            return candidates  # empty DataFrame

        # Similarity score: invert distance so closer = higher score
        max_d = candidates["nn_distance"].max()
        candidates["sim_score"] = (
            1.0 - (candidates["nn_distance"] / (max_d + 1e-6))
        )

        # Softmax over similarity scores -> sampling weights
        scores = candidates["sim_score"].values.astype(float)
        # Temperature 0.5 — sharpens distribution but keeps stochasticity
        exp_scores = np.exp(scores / 0.5)
        weights = exp_scores / exp_scores.sum()

        # Sample n songs without replacement using softmax weights
        sample_n = min(n, len(candidates))
        chosen_idx = np.random.choice(
            len(candidates), size=sample_n, replace=False, p=weights
        )
        return candidates.iloc[chosen_idx]


    # ── Internal filters ─────────────────────────────────────────

    def _filter(self, played_songs, language, genres):
        df = self.df.copy()
        return self._filter_df(df, played_songs, language, genres)

    def _filter_df(self, df, played_songs, language, genres):
        df = df[~df["track_name"].isin(played_songs)]

        if genres:
            mask = df["genre"].str.lower().isin([g.lower() for g in genres])
            if mask.any():
                df = df[mask]

        if len(df) == 0:
            df = self.df.copy()

        return df