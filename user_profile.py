"""
user_profile.py — Per-User Preference Profile
=============================================
Manages all personalization signals for a single user:
  • Onboarding preferences (genres, artists, language)
  • Audio feature preference vector (averaged from seed songs)
  • Emotion response sensitivity (valence/arousal per song delta)
  • Listening behavior metrics (skip_rate, like_ratio, etc.)
  • Novelty preference score
  • Contextual signals (time_of_day, fatigue_level)
"""

import os
import json
import time
import numpy as np
from typing import Optional

PROFILE_DIR = "user_profiles"


class UserProfile:
    """
    Holds and updates all personalization signals for one user.
    Automatically persists to JSON on update.
    """

    FEATURE_COLS = ["valence", "energy", "danceability", "tempo_scaled", "acousticness"]

    def __init__(self, user_id: int):
        self.user_id = user_id
        os.makedirs(PROFILE_DIR, exist_ok=True)

        # ── Explicit preferences ───────────────────────────────
        self.genres:   list[str] = []
        self.artists:  list[str] = []
        self.language: str       = "English"

        # ── Audio feature preference vector ───────────────────
        # Average audio features of seed songs (set at onboarding)
        self.audio_pref: list[float] = [0.5, 0.5, 0.5, 0.5, 0.5]

        # ── Emotion response sensitivity ───────────────────────
        # Learned from Δemotion / song_feature ratios
        self.valence_sensitivity: float = 0.5
        self.arousal_sensitivity: float = 0.5

        # ── Listening behavior ─────────────────────────────────
        self.n_played:  int   = 0
        self.n_skipped: int   = 0
        self.n_liked:   int   = 0   # rating >= 4
        self.ratings:   list  = []

        # ── Novelty tracking ───────────────────────────────────
        self.new_songs_offered:  int = 0
        self.new_songs_accepted: int = 0

        # ── Onboarding flag ────────────────────────────────────
        self.onboarding_complete: bool = False

        self._load()

    # ── Persistence ─────────────────────────────────────────────

    @property
    def _path(self) -> str:
        return os.path.join(PROFILE_DIR, f"user_{self.user_id}.json")

    def _load(self):
        if not os.path.exists(self._path):
            return
        try:
            with open(self._path, "r") as f:
                d = json.load(f)
            self.genres               = d.get("genres",               [])
            self.artists              = d.get("artists",              [])
            self.language             = d.get("language",             "English")
            self.audio_pref           = d.get("audio_pref",           [0.5]*5)
            self.valence_sensitivity  = d.get("valence_sensitivity",  0.5)
            self.arousal_sensitivity  = d.get("arousal_sensitivity",  0.5)
            self.n_played             = d.get("n_played",             0)
            self.n_skipped            = d.get("n_skipped",            0)
            self.n_liked              = d.get("n_liked",              0)
            self.ratings              = d.get("ratings",              [])
            self.new_songs_offered    = d.get("new_songs_offered",    0)
            self.new_songs_accepted   = d.get("new_songs_accepted",   0)
            self.onboarding_complete  = d.get("onboarding_complete",  False)
        except Exception as e:
            print(f"[UserProfile] Could not load {self._path}: {e}")

    def save(self):
        data = {
            "user_id":              self.user_id,
            "genres":               self.genres,
            "artists":              self.artists,
            "language":             self.language,
            "audio_pref":           [round(x, 5) for x in self.audio_pref],
            "valence_sensitivity":  round(self.valence_sensitivity,  5),
            "arousal_sensitivity":  round(self.arousal_sensitivity,  5),
            "n_played":             self.n_played,
            "n_skipped":            self.n_skipped,
            "n_liked":              self.n_liked,
            "ratings":              self.ratings[-200:],   # keep last 200
            "new_songs_offered":    self.new_songs_offered,
            "new_songs_accepted":   self.new_songs_accepted,
            "onboarding_complete":  self.onboarding_complete,
        }
        with open(self._path, "w") as f:
            json.dump(data, f, indent=2)

    # ── Onboarding ──────────────────────────────────────────────

    def set_onboarding(self, genres: list[str], artists: list[str],
                       language: str, seed_df):
        """
        Called once at profile setup.
        seed_df: DataFrame of songs matching chosen genres/artists
        """
        self.genres   = genres
        self.artists  = artists
        self.language = language

        if len(seed_df) > 0:
            self.audio_pref = (
                seed_df[self.FEATURE_COLS]
                .mean()
                .fillna(0.5)
                .tolist()
            )
        else:
            self.audio_pref = [0.5] * 5

        self.onboarding_complete = True
        self.save()

    # ── Post-round updates ──────────────────────────────────────

    def update_after_round(
        self,
        songs_df,            # DataFrame of recommended songs this round
        statuses:  list[str],
        ratings:   list[int],
        prev_v:    float,
        prev_a:    float,
        new_v:     float,
        new_a:     float,
    ):
        """
        Call this after every feedback submission.
        Updates behavioral metrics, sensitivity, novelty preference.
        """
        for i, (_, row) in enumerate(songs_df.iterrows()):
            status = statuses[i] if i < len(statuses) else "Played fully"
            rating = ratings[i]  if i < len(ratings)  else 3

            self.n_played += 1
            self.ratings.append(rating)

            if status == "Skipped early":
                self.n_skipped += 1

            if rating >= 4:
                self.n_liked += 1

            # ── Novelty tracking ────────────────────────────────
            is_familiar = (
                row.get("genre", "") in self.genres or
                str(row.get("artist_name", "")) in self.artists
            )
            self.new_songs_offered += 1
            if not is_familiar and rating >= 3:
                self.new_songs_accepted += 1

        # ── Emotion sensitivity update (EMA) ────────────────────
        # Use average song features from this round
        if len(songs_df) > 0:
            avg_song_valence = float(songs_df["valence"].mean())
            avg_song_energy  = float(songs_df["energy"].mean())
            delta_v = new_v - prev_v
            delta_a = new_a - prev_a

            if abs(avg_song_valence) > 0.05:
                raw_vs = delta_v / avg_song_valence
                self.valence_sensitivity = (
                    0.8 * self.valence_sensitivity + 0.2 * float(np.clip(raw_vs, -2, 2))
                )

            if abs(avg_song_energy) > 0.05:
                raw_as = delta_a / avg_song_energy
                self.arousal_sensitivity = (
                    0.8 * self.arousal_sensitivity + 0.2 * float(np.clip(raw_as, -2, 2))
                )

        self.save()

    # ── Derived behavioral metrics ───────────────────────────────

    @property
    def skip_rate(self) -> float:
        return self.n_skipped / max(self.n_played, 1)

    @property
    def like_ratio(self) -> float:
        return self.n_liked / max(self.n_played, 1)

    @property
    def avg_rating(self) -> float:
        return float(np.mean(self.ratings[-20:])) if self.ratings else 3.0

    @property
    def novelty_preference(self) -> float:
        """0 = wants familiar, 1 = wants novel."""
        return self.new_songs_accepted / max(self.new_songs_offered, 1)

    @property
    def fatigue_level(self) -> float:
        """Proxy: how tired the session is getting. 0–1."""
        return float(min(self.n_played / 20.0, 1.0))

    # ── Enriched state feature vector ───────────────────────────

    def get_profile_features(self) -> list[float]:
        """
        Returns 8-dimensional user profile feature vector to append to state.
        [skip_rate, like_ratio, novelty_pref, fatigue,
         valence_sens, arousal_sens, pref_valence, pref_energy]
        """
        return [
            round(self.skip_rate,             4),
            round(self.like_ratio,            4),
            round(self.novelty_preference,    4),
            round(self.fatigue_level,         4),
            round(np.clip(self.valence_sensitivity,  -1.0, 1.0), 4),
            round(np.clip(self.arousal_sensitivity,  -1.0, 1.0), 4),
            round(float(self.audio_pref[0]),          4),   # preferred valence
            round(float(self.audio_pref[1]),          4),   # preferred energy
        ]

    def to_dict(self) -> dict:
        return {
            "user_id":             self.user_id,
            "genres":              self.genres,
            "artists":             self.artists,
            "language":            self.language,
            "audio_pref":          [round(x, 3) for x in self.audio_pref],
            "valence_sensitivity": round(self.valence_sensitivity, 3),
            "arousal_sensitivity": round(self.arousal_sensitivity, 3),
            "skip_rate":           round(self.skip_rate,           3),
            "like_ratio":          round(self.like_ratio,          3),
            "novelty_preference":  round(self.novelty_preference,  3),
            "fatigue_level":       round(self.fatigue_level,       3),
            "n_played":            self.n_played,
            "onboarding_complete": self.onboarding_complete,
        }


def load_or_create_profile(user_id: int) -> UserProfile:
    return UserProfile(user_id)
