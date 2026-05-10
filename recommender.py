"""
recommender.py — Music Recommendation Engine
=============================================
Three recommendation modes:
  1. cold_start_recommend   — popularity + mood match (first time)
  2. profile_seeded_recommend — blends user audio prefs with target VA
  3. recommend_from_action  — SAC action → FAISS nearest-neighbour songs

KNN backend: FAISS (Facebook AI Similarity Search)
  • Builds index once at startup (∼10s for 1.1M songs)
  • Each query: ~0.5ms regardless of dataset size
  • Exact (IndexFlatL2) for ≤100K songs
  • Approximate (IndexIVFFlat) for >100K songs
"""

import numpy as np
import faiss


class MusicRecommender:

    FEATURE_COLS = ["valence", "energy", "danceability", "tempo_scaled", "acousticness"]

    def __init__(self, df):
        self.df = df.copy().reset_index(drop=True)

        # ── Build FAISS index ──────────────────────────────────────
        # Extract feature matrix: shape (N, 5), must be float32 for FAISS
        features = self.df[self.FEATURE_COLS].values.astype("float32")
        dim      = features.shape[1]   # 5
        n_songs  = features.shape[0]

        print(f"[FAISS] Building index for {n_songs:,} songs (dim={dim})...")

        if n_songs <= 100_000:
            # Exact L2 index — always correct, fast enough for ≤100K
            self.faiss_index = faiss.IndexFlatL2(dim)
            self.faiss_index.add(features)
            print(f"[FAISS] IndexFlatL2 ready — exact search on {n_songs:,} songs")
        else:
            # Approximate IVF index — clusters songs into nlist buckets,
            # only searches nprobe buckets per query (~1% of data)
            nlist = min(4096, n_songs // 50)   # ~1 cluster per 50 songs
            quantizer = faiss.IndexFlatL2(dim)
            self.faiss_index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_L2)
            self.faiss_index.train(features)   # learn cluster centroids
            self.faiss_index.add(features)
            self.faiss_index.nprobe = 64       # search 64 clusters per query (accuracy vs speed)
            print(f"[FAISS] IndexIVFFlat ready — {nlist} clusters, nprobe=64 on {n_songs:,} songs")

        # Keep feature matrix reference for MMR cosine computations
        self._feat_matrix = features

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
        action_arr = np.array(action, dtype="float32").reshape(1, -1)

        # ── FAISS search — returns top-k in ~0.5ms even on 1.1M songs ──
        k = min(200, len(self.df))    # fetch 200; filtering may thin the pool
        distances, indices = self.faiss_index.search(action_arr, k)
        raw_indices = indices[0]      # shape (k,)
        raw_dists   = distances[0]    # L2 squared distances

        candidates = self.df.iloc[raw_indices].copy()
        candidates["nn_distance"] = np.sqrt(raw_dists)   # convert L2² → L2

        # Remove already-played songs
        candidates = candidates[~candidates["track_name"].isin(played_songs)]
        if len(candidates) == 0:
            # Fallback: drop the played filter if pool is exhausted
            candidates = self.df.iloc[raw_indices].copy()
            candidates["nn_distance"] = np.sqrt(raw_dists)

        if len(candidates) == 0:
            return candidates

        # Similarity score: invert distance so closer = higher score
        max_d = candidates["nn_distance"].max()
        candidates["sim_score"] = (
            1.0 - (candidates["nn_distance"] / (max_d + 1e-6))
        )

        # ── Soft genre preference (not a hard filter) ──────────────────
        # Preferred genres get a bonus so they're recommended more often,
        # but the agent is NOT locked out of other VA regions.
        # This allows full Russell's Circumplex navigation — e.g. if user
        # likes dance+dancehall (high-V/high-A) but current emotion is sad,
        # the agent can still find low-arousal "bridge" songs to navigate
        # toward the target, even if those songs aren't in preferred genres.
        if genres:
            preferred_genres = [g.lower() for g in genres]
            genre_bonus = candidates["genre"].str.lower().isin(preferred_genres).astype(float)
            # +0.35 bonus for preferred genre songs; non-preferred still eligible
            candidates["sim_score"] = candidates["sim_score"] + 0.35 * genre_bonus

        # ── MMR greedy selection ─────────────────────────────────────
        # Replaces pure softmax sampling. MMR balances:
        #   relevance  = closeness to SAC action in audio-feature space
        #   diversity  = distance from already-selected songs
        # This directly counters genre imbalance: once one black-metal
        # song is picked, all remaining black-metal songs (cosine-similar)
        # are penalised, forcing the next pick from a different audio cluster.
        return self._mmr_select(candidates, action_arr.flatten(), n, lambda_mmr=0.65)


    # ── MMR Selection ─────────────────────────────────────────────

    def _mmr_select(self, candidates, action_flat, n, lambda_mmr=0.65):
        """
        Maximal Marginal Relevance greedy selection.

        Score(s) = λ × relevance(s, action) − (1−λ) × max_sim(s, already_selected)

        λ = 0.65  →  65% relevance to SAC action, 35% diversity pressure

        Why this fixes imbalance:
          Even if 60/80 candidates are black-metal, MMR picks 1 then
          penalises the next black-metal song (high cosine similarity
          to the first), so songs 2 and 3 come from different audio clusters.
        """
        feat_matrix = candidates[self.FEATURE_COLS].values.astype(float)  # (N, 5)
        relevance   = candidates["sim_score"].values.astype(float)         # pre-computed

        selected_pos  = []   # positions in feat_matrix
        remaining_pos = list(range(len(candidates)))

        for _ in range(min(n, len(candidates))):
            if not remaining_pos:
                break

            if not selected_pos:
                # First pick: pure relevance (highest sim_score)
                best = max(remaining_pos, key=lambda i: relevance[i])
            else:
                selected_feats = feat_matrix[selected_pos]  # (k, 5)
                best_score = -np.inf
                best = remaining_pos[0]

                for i in remaining_pos:
                    # Relevance to SAC action
                    rel = relevance[i]

                    # Max cosine similarity to already-selected songs
                    song_f = feat_matrix[i]
                    norms_sel = np.linalg.norm(selected_feats, axis=1)
                    norm_s    = np.linalg.norm(song_f)
                    if norm_s > 1e-6:
                        valid = norms_sel > 1e-6
                        if valid.any():
                            cos_sims = np.dot(selected_feats[valid], song_f) / (
                                norms_sel[valid] * norm_s
                            )
                            max_sim = float(cos_sims.max())
                        else:
                            max_sim = 0.0
                    else:
                        max_sim = 0.0

                    mmr_score = lambda_mmr * rel - (1.0 - lambda_mmr) * max_sim
                    if mmr_score > best_score:
                        best_score = mmr_score
                        best = i

            selected_pos.append(best)
            remaining_pos.remove(best)

        return candidates.iloc[selected_pos]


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