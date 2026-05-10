"""
api.py -- FastAPI Backend for EmoTune React Frontend
=====================================================
Run with:
    python -m uvicorn api:app --port 8001
"""

import os
import json
import math
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from utils import (
    TARGET_EMOTIONS, load_dataset, target_to_va, euclidean_distance,
    calculate_reward, build_state, precision_at_k, ndcg_at_k,
    diversity_score, DISTANCE_THRESHOLD,
)
from recommender import MusicRecommender
from sac_agent import SACAgent
from user_profile import UserProfile, load_or_create_profile
from database import (
    init_db, get_or_create_user, get_all_users,
    create_session, save_emotion_check,
    save_recommendation, load_recommendations, load_emotion_checks,
)
from emotion_model import EmoNetValenceArousal

# -- App setup ----------------------------------------------------
app = FastAPI(title="EmoTune API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5179",
        "http://localhost:5175",
        "http://localhost:5174",
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5179",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -- Global singletons ---------------------------------------------
init_db()
df          = load_dataset("spotify_data.csv")
recommender = MusicRecommender(df)
agent       = SACAgent(batch_size=4)   # SAC kicks in after 4 transitions

# Lazy-load emotion model
_emotion_model = None
def get_emotion_model():
    global _emotion_model
    if _emotion_model is None:
        _emotion_model = EmoNetValenceArousal(
            n_expression=8,
            image_size=256,
            checkpoint_path="emonet/pretrained/emonet_8.pth",
        )
    return _emotion_model

# In-memory session state keyed by user_id
_sessions: dict[int, dict] = {}


def sess(user_id: int) -> dict:
    if user_id not in _sessions:
        raise HTTPException(404, f"No active session for user {user_id}. Start a session first.")
    return _sessions[user_id]


# -- Request / Response models -------------------------------------

class LoginRequest(BaseModel):
    name: str

class OnboardingRequest(BaseModel):
    user_id:  int
    genres:   list[str]
    artists:  list[str]
    language: str

class StartSessionRequest(BaseModel):
    user_id:        int
    target_emotion: str
    current_v:      float
    current_a:      float
    expression:     str

class FeedbackItem(BaseModel):
    track_name: str
    status:     str
    rating:     int

class SubmitFeedbackRequest(BaseModel):
    user_id:    int
    feedback:   list[FeedbackItem]
    new_v:      float
    new_a:      float
    expression: str


# ==================================================================
# AUTH / USER
# ==================================================================

@app.post("/api/login")
def login(req: LoginRequest):
    uid  = get_or_create_user(req.name.strip())
    prof = load_or_create_profile(uid)
    return {
        "user_id":             uid,
        "name":                req.name.strip(),
        "onboarding_complete": prof.onboarding_complete,
        "profile":             prof.to_dict(),
    }


@app.get("/api/users")
def list_users():
    return get_all_users()


# ==================================================================
# ONBOARDING
# ==================================================================

@app.get("/api/onboarding/options")
def onboarding_options():
    genres  = sorted(df["genre"].dropna().unique().tolist())
    artists = (
        df.groupby("artist_name")["popularity"]
        .mean()
        .sort_values(ascending=False)
        .head(100)
        .index.tolist()
    )
    return {"genres": genres, "artists": artists}


@app.post("/api/onboarding")
def complete_onboarding(req: OnboardingRequest):
    prof = load_or_create_profile(req.user_id)
    mask  = (
        df["genre"].isin(req.genres) |
        df["artist_name"].isin(req.artists)
    )
    seeds = df[mask]
    prof.set_onboarding(req.genres, req.artists, req.language, seeds)
    return {"status": "ok", "profile": prof.to_dict()}


# ==================================================================
# EMOTION CAPTURE
# ==================================================================

@app.post("/api/capture-emotion")
def capture_emotion():
    """Trigger webcam capture and return VA prediction."""
    try:
        model = get_emotion_model()
        frame, pred = model.capture_and_predict()
        return {
            "valence":    pred["valence"],
            "arousal":    pred["arousal"],
            "expression": pred["expression"],
        }
    except Exception as e:
        raise HTTPException(500, str(e))


# ==================================================================
# SESSION
# ==================================================================

@app.post("/api/session/start")
def start_session(req: StartSessionRequest):
    target_v, target_a = target_to_va(req.target_emotion)
    initial_dist = euclidean_distance(req.current_v, req.current_a, target_v, target_a)

    sid = create_session(
        req.user_id, req.target_emotion, target_v, target_a,
        req.current_v, req.current_a, req.expression,
    )
    save_emotion_check(sid, "initial", req.current_v, req.current_a, req.expression)

    _sessions[req.user_id] = {
        "session_id":       sid,
        "target_emotion":   req.target_emotion,
        "target_v":         target_v,
        "target_a":         target_a,
        "current_v":        req.current_v,
        "current_a":        req.current_a,
        "initial_dist":     max(initial_dist, 1e-6),
        "played_songs":     set(),
        "recent_features":  [],
        "recent_ratings":   [],
        "emotion_history":  [(req.current_v, req.current_a)],
        "round_num":        0,
        "last_state":       None,
        "last_action":      None,
        "last_update_info": None,
    }

    return {
        "session_id":   sid,
        "target_v":     target_v,
        "target_a":     target_a,
        "initial_dist": initial_dist,
    }


@app.get("/api/session/{user_id}/status")
def session_status(user_id: int):
    s      = sess(user_id)
    prof   = load_or_create_profile(user_id)
    cv, ca = s["current_v"], s["current_a"]
    tv, ta = s["target_v"],  s["target_a"]
    dist   = euclidean_distance(cv, ca, tv, ta)
    init_d = s["initial_dist"]

    dist_prog = float(np.clip(1.0 - dist / init_d, 0.0, 1.0))
    rr        = s["recent_ratings"]
    rat_prog  = float(np.clip((np.mean(rr[-5:]) - 1.0) / 4.0, 0.0, 1.0)) if rr else 0.0
    progress  = round(0.30 * dist_prog + 0.70 * rat_prog, 4)

    return {
        "current_v":        cv,
        "current_a":        ca,
        "target_v":         tv,
        "target_a":         ta,
        "distance":         round(dist, 4),
        "initial_dist":     round(init_d, 4),
        "progress":         progress,
        "round_num":        s["round_num"],
        "songs_played":     len(s["played_songs"]),
        "buffer_size":      agent.buffer_size(user_id),
        "target_emotion":   s["target_emotion"],
        "emotion_history":  s["emotion_history"],
        "reached_target":   dist < DISTANCE_THRESHOLD,
        "sac_params":       agent.get_hyperparams(),
        "last_update_info": s["last_update_info"],
        "profile":          prof.to_dict(),
    }


# ==================================================================
# RECOMMENDATIONS
# ==================================================================

@app.get("/api/recommendations/{user_id}")
def get_recommendations(user_id: int):
    s    = sess(user_id)
    prof = load_or_create_profile(user_id)

    cv, ca = s["current_v"], s["current_a"]
    tv, ta = s["target_v"],  s["target_a"]

    profile_feats = prof.get_profile_features()
    state = build_state(
        cv, ca, tv, ta,
        s["recent_features"],
        s["recent_ratings"],
        profile_feats,
        n_played=prof.n_played,
    )

    buf_size = agent.buffer_size(user_id)

    # -- Recommendation mode ---------------------------------------
    if buf_size < agent.batch_size and not prof.onboarding_complete:
        recs   = recommender.cold_start_recommend(
            tv, ta, played_songs=s["played_songs"],
            language=prof.language, genres=prof.genres, n=3,
        )
        method = "cold"
        action = recs[recommender.FEATURE_COLS].mean().values

    elif buf_size < agent.batch_size and prof.onboarding_complete:
        recs   = recommender.profile_seeded_recommend(
            prof.audio_pref, tv, ta,
            played_songs=s["played_songs"],
            language=prof.language, genres=prof.genres, n=3,
        )
        method = "profile"
        action = recs[recommender.FEATURE_COLS].mean().values

    else:
        action = agent.select_action(state, deterministic=False)
        recs   = recommender.recommend_from_action(
            action, played_songs=s["played_songs"],
            language=prof.language, genres=prof.genres, n=3,
        )
        method = "sac"

    s["last_state"]  = state
    s["last_action"] = action.tolist() if hasattr(action, "tolist") else list(action)

    # -- Compute Q-values for display -----------------------------
    def q_val(row):
        try:
            feat_cols = recommender.FEATURE_COLS
            a  = np.array([float(row[c]) for c in feat_cols], dtype=np.float32)
            st = torch.tensor(np.array(state, dtype=np.float32)).unsqueeze(0).to(agent.device)
            at = torch.tensor(a).unsqueeze(0).to(agent.device)
            with torch.no_grad():
                return float(min(agent.q1(st, at).item(), agent.q2(st, at).item()))
        except Exception:
            return 0.0

    songs = []
    for _, row in recs.iterrows():
        songs.append({
            "track_name":   str(row["track_name"]),
            "artist_name":  str(row["artist_name"]),
            "genre":        str(row["genre"]),
            "valence":      round(float(row["valence"]),      3),
            "energy":       round(float(row["energy"]),       3),
            "danceability": round(float(row["danceability"]), 3),
            "acousticness": round(float(row["acousticness"]), 3),
            "tempo":        round(float(row["tempo"]),        1),
            "popularity":   round(float(row["popularity"]),   1),
            "q_value":      round(q_val(row),                 3),
            "method":       method,
        })

    return {
        "songs":       songs,
        "method":      method,
        "state":       state,
        "action":      s["last_action"],
        "buffer_size": buf_size,
        "round_num":   s["round_num"] + 1,
    }


# ==================================================================
# FEEDBACK  -- with music-based emotion estimation
# ==================================================================

@app.post("/api/feedback")
def submit_feedback(req: SubmitFeedbackRequest):
    s    = sess(req.user_id)
    prof = load_or_create_profile(req.user_id)

    cv, ca = s["current_v"], s["current_a"]
    tv, ta = s["target_v"],  s["target_a"]

    # -- Step 1: collect song rows + build music-VA signal ---------
    song_rows        = []
    song_va_weighted = []   # (v_in_va_space, a_in_va_space, weight)

    for item in req.feedback:
        mask = df["track_name"] == item.track_name
        if not mask.any():
            continue
        row = df[mask].iloc[0]
        song_rows.append(row)

        if item.status != "Skipped early":
            # Higher rating -> stronger pull toward that song's emotion
            weight = item.rating / 5.0
            # Song valence/energy are in [0,1]; map to [-1,1] VA space
            sv = float(row["valence"]) * 2.0 - 1.0
            sa = float(row["energy"])  * 2.0 - 1.0
            song_va_weighted.append((sv, sa, weight))

    # -- Step 2: compute new emotion -------------------------------
    # Webcam is unreliable on many machines; if it returns ~(0,0) treat as failed
    webcam_v     = req.new_v
    webcam_a     = req.new_a
    webcam_valid = not (abs(webcam_v) < 0.02 and abs(webcam_a) < 0.02)

    if song_va_weighted:
        total_w = sum(w for _, _, w in song_va_weighted) or 1.0
        music_v = sum(v * w for v, _, w in song_va_weighted) / total_w
        music_a = sum(a * w for _, a, w in song_va_weighted) / total_w

        if webcam_valid:
            # Blend: 40% webcam truth + 60% music influence
            blend_v = 0.4 * webcam_v + 0.6 * music_v
            blend_a = 0.4 * webcam_a + 0.6 * music_a
        else:
            # No webcam: shift current emotion toward music's VA by up to 0.25 per round
            step    = 0.25
            blend_v = cv + float(np.clip(music_v - cv, -step, step))
            blend_a = ca + float(np.clip(music_a - ca, -step, step))
    else:
        # All songs skipped -- small drift toward target
        if webcam_valid:
            blend_v, blend_a = webcam_v, webcam_a
        else:
            blend_v = cv + float(np.clip(tv - cv, -0.10, 0.10))
            blend_a = ca + float(np.clip(ta - ca, -0.10, 0.10))

    nv         = float(np.clip(blend_v, -1.0, 1.0))
    na         = float(np.clip(blend_a, -1.0, 1.0))
    expression = req.expression if webcam_valid else "music-estimated"

    save_emotion_check(s["session_id"], "after_round", nv, na, expression)

    # -- Step 3: build next state ----------------------------------
    profile_feats = prof.get_profile_features()
    next_state = build_state(
        nv, na, tv, ta,
        s["recent_features"],
        s["recent_ratings"],
        profile_feats,
        n_played=prof.n_played,
    )

    # -- Step 4: compute rewards and save to DB --------------------
    rewards = []
    for item in req.feedback:
        mask = df["track_name"] == item.track_name
        if not mask.any():
            continue
        row = df[mask].iloc[0]

        reward, improvement, old_d, new_d = calculate_reward(
            cv, ca, nv, na, tv, ta, item.rating, item.status
        )

        save_recommendation(
            s["session_id"], req.user_id, row,
            item.status, item.rating, reward, improvement, old_d, new_d,
            s["last_state"] or next_state,
            s["last_action"] or [0.5] * 5,
            next_state,
        )

        s["played_songs"].add(item.track_name)
        s["recent_features"].append([
            float(row["valence"]), float(row["energy"]), float(row["danceability"])
        ])
        s["recent_ratings"].append(item.rating)
        rewards.append(reward)

    batch_reward = float(np.mean(rewards)) if rewards else 0.0

    # -- Step 5: store transition + train SAC ---------------------
    if s["last_state"] is not None:
        agent.store_transition(
            req.user_id,
            s["last_state"], s["last_action"],
            batch_reward, next_state, done=False,
        )

    update_info = agent.update(req.user_id, gradient_steps=10)

    # -- Step 6: update user profile ------------------------------
    import pandas as pd_
    statuses = [item.status for item in req.feedback]
    ratings  = [item.rating for item in req.feedback]
    if song_rows:
        songs_df = pd_.DataFrame([
            {
                "valence":      float(r["valence"]),
                "energy":       float(r["energy"]),
                "danceability": float(r["danceability"]),
                "genre":        str(r["genre"]),
                "artist_name":  str(r["artist_name"]),
            }
            for r in song_rows
        ])
        prof.update_after_round(songs_df, statuses, ratings, cv, ca, nv, na)

    # -- Step 7: update session state -----------------------------
    s["current_v"]        = nv
    s["current_a"]        = na
    s["emotion_history"].append((nv, na))
    s["round_num"]       += 1
    s["last_state"]       = next_state
    s["last_update_info"] = update_info

    dist = euclidean_distance(nv, na, tv, ta)
    return {
        "new_v":          nv,
        "new_a":          na,
        "expression":     expression,
        "webcam_used":    webcam_valid,
        "distance":       round(dist, 4),
        "batch_reward":   round(batch_reward, 4),
        "update_info":    update_info,
        "round_num":      s["round_num"],
        "reached_target": dist < DISTANCE_THRESHOLD,
        "profile":        prof.to_dict(),
    }


# ==================================================================
# EVALUATION / DASHBOARD
# ==================================================================

@app.get("/api/dashboard/{user_id}")
def dashboard(user_id: int):
    hist     = load_recommendations(user_id)
    emotions = load_emotion_checks(user_id)

    if hist.empty:
        return {"has_data": False}

    ratings      = hist["rating"].astype(int).tolist()
    rewards      = hist["reward"].values
    distances    = hist["new_distance"].values
    old_dists    = hist["old_distance"].values
    improvements = hist["emotion_improvement"].values
    n            = len(hist)
    episodes     = list(range(1, n + 1))

    # Load user profile only as fallback for fields not in DB
    prof = load_or_create_profile(user_id)

    cumulative_reward = np.cumsum(rewards).tolist()
    win               = min(5, n)
    moving_avg        = np.convolve(rewards, np.ones(win) / win, mode="valid").tolist()

    success_flags = (distances <= DISTANCE_THRESHOLD).astype(int)
    success_rate  = float(success_flags.mean())

    # Q-values and entropy from stored states
    q_values  = []
    entropies = []
    for _, row in hist.iterrows():
        try:
            sl = json.loads(row["state_json"])
            al = json.loads(row["action_json"])
            st = torch.tensor(np.array(sl, dtype=np.float32)).unsqueeze(0).to(agent.device)
            at = torch.tensor(np.array(al, dtype=np.float32)).unsqueeze(0).to(agent.device)
            with torch.no_grad():
                q = float(min(agent.q1(st, at).item(), agent.q2(st, at).item()))
                mean_a, log_std_a = agent.actor.forward(st)
                std_a = log_std_a.exp()
                H = float(
                    0.5 * (1.0 + math.log(2 * math.pi)) * std_a.shape[-1]
                    + 0.5 * log_std_a.sum(dim=1).item()
                )
            q_values.append(q)
            entropies.append(H)
        except Exception:
            q_values.append(0.0)
            entropies.append(0.0)

    genre_dist = hist["genre"].value_counts().head(10).to_dict()

    # State visitation heatmap
    va_points = []
    for _, row in hist.iterrows():
        try:
            sl = json.loads(row["state_json"])
            va_points.append([float(sl[0]), float(sl[1])])
        except Exception:
            pass
    if not emotions.empty:
        for _, row in emotions.iterrows():
            va_points.append([float(row["valence"]), float(row["arousal"])])

    heatmap_data = None
    coverage_pct = 0.0
    if len(va_points) >= 2:
        pts = np.clip(np.array(va_points), -1.0, 1.0)
        hm, _, _ = np.histogram2d(
            pts[:, 0], pts[:, 1], bins=10, range=[[-1, 1], [-1, 1]]
        )
        visited      = int((hm > 0).sum())
        over_visited = int((hm > hm[hm > 0].mean() * 2).sum()) if visited > 0 else 0
        coverage_pct = visited / 100.0
        heatmap_data = {
            "grid":          hm.tolist(),
            "visited_cells": visited,
            "dead_zones":    100 - visited,
            "over_visited":  over_visited,
            "coverage_pct":  round(coverage_pct * 100, 1),
            "va_points":     va_points,
        }

    # Convergence episode: first ep where 10-ep rolling success rate >= 70%
    converge_ep = None
    if n >= 10:
        rolling_succ = np.convolve(success_flags, np.ones(10)/10, mode="valid")
        for i, rs in enumerate(rolling_succ):
            if rs >= 0.70:
                converge_ep = episodes[i + 9]
                break

    return {
        "has_data":          True,
        "n":                 n,
        "episodes":          episodes,
        "rewards":           rewards.tolist(),
        "cumulative_reward": cumulative_reward,
        "moving_avg":        moving_avg,
        "moving_avg_window": win,
        "q_values":          q_values,
        "entropies":         entropies,
        "improvements":      improvements.tolist(),
        "old_dists":         old_dists.tolist(),
        "new_dists":         distances.tolist(),
        "success_flags":     success_flags.tolist(),
        "success_rate":      round(success_rate, 4),
        "precision_at_k":    round(precision_at_k(ratings, 5), 4),
        "ndcg_at_k":         round(ndcg_at_k(ratings, 5), 4),
        "diversity":         round(diversity_score(hist), 4),
        "cumul_reward_total":round(float(rewards.sum()), 4),
        "avg_reward":        round(float(rewards.mean()), 4),
        "avg_dist_reduction":round(float((old_dists - distances).mean()), 4),
        "genre_dist":        genre_dist,
        "emotion_history":   emotions[["valence", "arousal", "expression", "created_at"]].to_dict("records") if not emotions.empty else [],
        "heatmap":           heatmap_data,
        "sac_params":        agent.get_hyperparams(),
        # ── Music-specific fields ──────────────────────────────────
        # Computed from DB (hist) — always accurate, never stale
        "n_played":          n,   # total song rows in DB = total played
        "n_skipped":         int((hist["status"].str.lower().str.contains("skip")).sum()) if "status" in hist.columns else prof.n_skipped,
        "n_liked":           int((hist["rating"] >= 4).sum()),
        "unique_artists":    int(hist["artist_name"].nunique()) if "artist_name" in hist.columns else 0,
        "converge_ep":       converge_ep,
    }


@app.get("/api/target-emotions")
def target_emotions():
    return TARGET_EMOTIONS


@app.get("/api/health")
def health():
    return {"status": "ok", "agent_state_dim": 18, "dataset_size": len(df)}


# =====================================================================
# TRAINING / EVALUATION LIFECYCLE ENDPOINTS
# =====================================================================

@app.get("/api/agent/status")
def agent_status():
    """
    Return full training phase status, plateau diagnostics, and eval summary.
    Used by the EvaluationPage to render live charts.
    """
    return {
        "phase":            agent.phase,
        "is_frozen":        agent.is_frozen,
        "freeze_step":      agent.freeze_step,
        "hyperparams":      agent.get_hyperparams(),
        "training_summary": agent.get_training_summary(),
        "eval_summary":     agent.get_eval_summary(),
        "plateau_check":    agent.check_plateau(),
    }


@app.post("/api/agent/freeze")
def freeze_agent():
    """
    Manually freeze the agent (disable gradients, save frozen checkpoint).
    Equivalent to manual plateau trigger.
    """
    result = agent.freeze()
    return result


@app.post("/api/agent/unfreeze")
def unfreeze_agent():
    """
    Re-enable gradients and resume training (use for fine-tuning after evaluation).
    """
    result = agent.unfreeze()
    return result


class EvalRequest(BaseModel):
    user_id:        int
    target_emotion: str
    current_v:      float
    current_a:      float


@app.post("/api/evaluate")
def run_eval_episode(req: EvalRequest):
    """
    Run one evaluation episode using the FROZEN deterministic policy.
    Records the result in agent.eval_log and returns metrics.
    Called from EvaluationPage after freeze.
    """
    if not agent.is_frozen:
        raise HTTPException(400, "Agent is not frozen. Call /api/agent/freeze first.")

    s_key = req.user_id
    if s_key not in _sessions:
        raise HTTPException(404, f"No active session for user {req.user_id}.")

    s    = _sessions[s_key]
    prof = load_or_create_profile(req.user_id)
    tv, ta = s["target_v"], s["target_a"]
    cv, ca = req.current_v, req.current_a

    profile_feats   = prof.get_profile_features()
    recent_features = s.get("recent_features", [])
    recent_ratings  = s.get("recent_ratings", [])

    state = build_state(
        cv, ca, tv, ta,
        recent_features, recent_ratings,
        profile_feats, n_played=prof.n_played,
    )

    # Deterministic action -- no exploration
    action = agent.select_action(state, deterministic=True)

    recs = recommender.recommend_from_action(
        action, played_songs=s.get("played_songs", set()),
        language=prof.language, genres=prof.genres, n=3,
    )

    songs = []
    ratings_for_metrics = []
    for _, row in recs.iterrows():
        songs.append({
            "track_name":   str(row["track_name"]),
            "artist_name":  str(row["artist_name"]),
            "genre":        str(row["genre"]),
            "valence":      round(float(row["valence"]),      3),
            "energy":       round(float(row["energy"]),       3),
            "danceability": round(float(row["danceability"]), 3),
            "tempo":        round(float(row["tempo"]),        1),
            "method":       "sac_eval_frozen",
        })
        ratings_for_metrics.append(3)  # neutral placeholder until real ratings collected

    dist = euclidean_distance(cv, ca, tv, ta)

    episode_result = {
        "user_id":         req.user_id,
        "target_emotion":  req.target_emotion,
        "success":         dist < DISTANCE_THRESHOLD,
        "reward":          0.0,      # updated after real feedback
        "distance":        round(dist, 4),
        "precision_k":     round(precision_at_k(ratings_for_metrics, 3), 4),
        "ndcg_k":          round(ndcg_at_k(ratings_for_metrics, 3), 4),
        "diversity":       0.0,
        "method":          "sac_eval_frozen",
    }
    agent.log_eval_episode(episode_result)

    return {
        "songs":        songs,
        "method":       "sac_eval_frozen",
        "is_frozen":    True,
        "deterministic":True,
        "distance":     round(dist, 4),
        "success":      dist < DISTANCE_THRESHOLD,
        "eval_summary": agent.get_eval_summary(),
    }


@app.get("/api/evaluate/report")
def get_eval_report():
    """
    Return the full eval report: training summary + eval summary + comparison.
    """
    train = agent.get_training_summary()
    evall = agent.get_eval_summary()

    return {
        "training_summary": train,
        "eval_summary":     evall,
        "hyperparams":      agent.get_hyperparams(),
        "phase":            agent.phase,
        "plateau_check":    agent.check_plateau(),
    }
