"""
eval_pipeline.py -- Multi-Agent RL Comparison Pipeline
========================================================
Trains and evaluates: DQN | DDPG | PPO | SAC
Baselines:            Random | Cold-Start

Run:
    python eval_pipeline.py --train-episodes 60 --eval-episodes 30 --verbose

Report saved to: eval_logs/report_v2.json
"""

import argparse, json, os, random
import numpy as np

from utils import (
    load_dataset, target_to_va, euclidean_distance,
    calculate_reward, build_state,
    precision_at_k, ndcg_at_k, diversity_score, DISTANCE_THRESHOLD,
)
from recommender import MusicRecommender
from sac_agent   import SACAgent
from rl_agents   import DQNAgent, PPOAgent


# ── Constants ─────────────────────────────────────────────────────
MIN_STEPS      = 3
MIN_START_DIST = 0.7    # hard starts -- agent must navigate from far away
EVAL_THRESHOLD = 0.35   # tight target -- one lucky song won't win
MAX_RESAMPLE   = 15

TARGET_EMOTIONS = {
    "happy":     {"valence":  0.60, "arousal":  0.30},
    "calm":      {"valence":  0.40, "arousal": -0.40},
    "energetic": {"valence":  0.50, "arousal":  0.70},
    "sad":       {"valence": -0.60, "arousal": -0.20},
    "angry":     {"valence": -0.40, "arousal":  0.60},
}


def sample_start(tv, ta):
    for _ in range(MAX_RESAMPLE):
        cv = float(np.random.uniform(-1, 1))
        ca = float(np.random.uniform(-1, 1))
        if euclidean_distance(cv, ca, tv, ta) >= MIN_START_DIST:
            return cv, ca
    return float(-np.sign(tv) * 0.8 or -0.8), float(-np.sign(ta) * 0.8 or -0.8)


def sim_rating(song_v, song_e, tv, ta):
    sv = song_v * 2 - 1;  sa = song_e * 2 - 1
    d  = euclidean_distance(sv, sa, tv, ta)
    match = 1 - d / (2 * 2**0.5)
    return max(1, min(5, int(match * 5 + 0.5) + random.randint(-1, 1)))


def sim_shift(cv, ca, sv, se, rating):
    sv2 = sv * 2 - 1;  sa2 = se * 2 - 1
    w   = rating / 5.0 * 0.25
    return float(np.clip(cv + w * (sv2 - cv), -1, 1)), float(np.clip(ca + w * (sa2 - ca), -1, 1))


def run_episode(agent, recommender, target_emotion, user_id=0,
                max_rounds=10, mode="training", verbose=False):
    """
    mode: 'training' | 'eval' | 'random' | 'cold'
    """
    tv, ta       = target_to_va(target_emotion)
    cv, ca       = sample_start(tv, ta)
    initial_dist = euclidean_distance(cv, ca, tv, ta)

    profile_feats   = [0.0] * 8
    recent_features = [];  recent_ratings = []
    played_songs    = set()
    all_ratings     = [];  song_rows_all  = []
    round_rewards   = []

    success          = False
    total_reward     = 0.0
    prev_improvement = 0.0
    prev_feats       = None

    for rnd in range(max_rounds):
        state    = build_state(cv, ca, tv, ta, recent_features, recent_ratings,
                               profile_feats, n_played=len(played_songs))
        buf_size = agent.buffer_size(user_id)

        # -- Action selection --
        if mode == "random":
            action = np.random.uniform(0, 1, size=5).astype(np.float32)
            recs   = recommender.recommend_from_action(action, played_songs=played_songs, n=3)
            method = "random"
        elif mode == "cold":
            # BLIND baseline: popularity-only, ZERO knowledge of target VA
            # Cold start gets 1 shot then must continue with the same blind strategy
            # It cannot sequence toward the target because it never sees target VA
            action = np.zeros(5, dtype=np.float32)
            recs   = recommender.popularity_only_recommend(played_songs=played_songs, n=3)
            method = "cold_blind"
        elif mode == "eval" or getattr(agent, "is_frozen", False):
            action = agent.select_action(state, deterministic=True)
            recs   = recommender.recommend_from_action(action, played_songs=played_songs, n=3)
            method = f"{agent.name}_frozen"
        else:
            # training: use agent action if buffer ready, else cold warmup
            if buf_size >= agent.batch_size:
                action = agent.select_action(state, deterministic=False)
                recs   = recommender.recommend_from_action(action, played_songs=played_songs, n=3)
                method = agent.name
            else:
                action = np.zeros(5, dtype=np.float32)
                recs   = recommender.cold_start_recommend(tv, ta, played_songs=played_songs, n=3)
                method = "cold_warmup"

        if recs is None or (hasattr(recs, "empty") and recs.empty):
            break

        round_reward      = 0.0
        round_improvement = 0.0

        for _, row in recs.iterrows():
            rating = sim_rating(float(row["valence"]), float(row["energy"]), tv, ta)
            status = "Played fully" if rating >= 3 else "Skipped early"
            all_ratings.append(rating)
            song_rows_all.append(row)
            played_songs.add(str(row["track_name"]))

            curr_feats = [float(row.get(c, 0)) for c in
                          ["valence", "energy", "danceability", "tempo_scaled", "acousticness"]]
            nv, na = sim_shift(cv, ca, float(row["valence"]), float(row["energy"]), rating)

            # -- Diversity reward: bonus for varied songs, penalty for repetition --
            diversity_bonus = 0.0
            if prev_feats is not None:
                p     = np.array(prev_feats, dtype=float)
                c_arr = np.array(curr_feats, dtype=float)
                pn, cn = np.linalg.norm(p), np.linalg.norm(c_arr)
                if pn > 1e-6 and cn > 1e-6:
                    cos_sim = float(np.dot(p, c_arr) / (pn * cn))
                    if cos_sim > 0.92:       # near-identical -> penalise
                        diversity_bonus = -0.3
                    elif cos_sim < 0.70:     # genuinely diverse -> reward
                        diversity_bonus = +0.2

            reward, _, old_d, new_d = calculate_reward(
                cv, ca, nv, na, tv, ta, rating, status,
                step=rnd,
                prev_improvement=prev_improvement,
                prev_song_features=prev_feats,
                curr_song_features=curr_feats,
            )
            reward += diversity_bonus
            round_reward      += reward
            round_improvement += (old_d - new_d) / (old_d + 1e-6)
            cv, ca             = nv, na
            prev_feats         = curr_feats
            recent_features.append([float(row["valence"]), float(row["energy"]),
                                     float(row["danceability"])])
            recent_ratings.append(rating)

        round_rewards.append(round_reward)
        total_reward    += round_reward
        n_songs          = max(len(list(recs.iterrows())), 1)
        prev_improvement = round_improvement / n_songs
        dist             = euclidean_distance(cv, ca, tv, ta)

        if verbose:
            print(f"    rnd {rnd+1:2d} | {method:14s} | dist={dist:.3f} | "
                  f"rwd={round_reward:+.3f} | impr={prev_improvement:+.3f}")

        # -- Training: store transition --
        if mode == "training" and not getattr(agent, "is_frozen", False):
            ns = build_state(cv, ca, tv, ta, recent_features, recent_ratings,
                             profile_feats, n_played=len(played_songs))
            agent.store_transition(user_id, state, action, round_reward, ns, False)

        # -- Strict success (dist < EVAL_THRESHOLD, steps >= 3, improvement > 50%) --
        total_improvement = (initial_dist - dist) / (initial_dist + 1e-6)
        if dist < EVAL_THRESHOLD and (rnd + 1) >= MIN_STEPS and total_improvement > 0.5:
            success = True
            if verbose:
                print(f"    SUCCESS | dist={dist:.3f} steps={rnd+1} "
                      f"improvement={total_improvement:.2f}")
            break

    # -- Update --
    update_info = {}
    if mode == "training" and not getattr(agent, "is_frozen", False):
        update_info = agent.update(user_id, gradient_steps=10,
                                   episode_reward=total_reward, success=success)

    import pandas as pd
    songs_df = pd.DataFrame(song_rows_all) if song_rows_all else pd.DataFrame()
    div  = round(diversity_score(songs_df), 4) if not songs_df.empty and "genre" in songs_df.columns else 0.0
    prec = round(precision_at_k(all_ratings, 5), 4)
    ndcg = round(ndcg_at_k(all_ratings, 5), 4)

    return {
        "mode": mode, "target_emotion": target_emotion,
        "success": success, "total_reward": round(total_reward, 4),
        "final_distance": round(euclidean_distance(cv, ca, tv, ta), 4),
        "initial_distance": round(initial_dist, 4),
        "dist_reduction": round(initial_dist - euclidean_distance(cv, ca, tv, ta), 4),
        "rounds": len(round_rewards),
        "precision_at_5": prec, "ndcg_at_5": ndcg, "diversity": div,
        "update_info": update_info,
    }


def train_agent(agent, recommender, n_eps, user_id, verbose, label):
    print(f"\n[TRAIN] {label}  ({n_eps} episodes)")
    print("-" * 65)
    results = []
    emotions = list(TARGET_EMOTIONS.keys())
    for ep in range(1, n_eps + 1):
        target = random.choice(emotions)
        r = run_episode(agent, recommender, target, user_id=user_id,
                        max_rounds=10, mode="training", verbose=verbose)
        results.append(r)
        p    = agent.check_plateau()
        succ = float(np.mean([x["success"] for x in results]))
        print(f"  ep {ep:3d} | {target:10s} | rwd={r['total_reward']:+.3f} | "
              f"dist_red={r['dist_reduction']:+.3f} | rds={r['rounds']} | "
              f"succ={int(r['success'])} | cum_succ={succ:.2f} | "
              f"frozen={agent.is_frozen} | plateau={p['plateau']}")
        if agent.is_frozen:
            print(f"  [AUTO-FROZEN] at ep {ep}")
            break

    if not agent.is_frozen:
        print(f"  [FORCE-FREEZE] after {n_eps} eps")
        agent.freeze()
    return results


def eval_agent(agent, recommender, n_eps, user_id, verbose, label):
    print(f"\n[EVAL]  {label}  ({n_eps} episodes, frozen deterministic)")
    print("-" * 65)
    assert getattr(agent, "is_frozen", False), f"{label} must be frozen before eval!"
    results = []
    emotions = list(TARGET_EMOTIONS.keys())
    for ep in range(1, n_eps + 1):
        target = random.choice(emotions)
        r = run_episode(agent, recommender, target, user_id=user_id,
                        max_rounds=10, mode="eval", verbose=verbose)
        results.append(r)
        agent.log_eval_episode({
            "success":       r["success"],
            "reward":        r["total_reward"],
            "distance":      r["final_distance"],
            "dist_reduction":r["dist_reduction"],
            "rounds":        r["rounds"],
            "precision_k":   r["precision_at_5"],
            "ndcg_k":        r["ndcg_at_5"],
            "diversity":     r["diversity"],
        })
        print(f"  ep {ep:3d} | {target:10s} | succ={int(r['success'])} | "
              f"rwd={r['total_reward']:+.3f} | dist_red={r['dist_reduction']:+.3f} | "
              f"rds={r['rounds']} | P@5={r['precision_at_5']:.3f} | "
              f"NDCG={r['ndcg_at_5']:.3f}")
    return results


def run_baseline(mode, recommender, n_eps, agent_dummy, verbose):
    print(f"\n[BASE]  {mode.upper()} ({n_eps} episodes)")
    print("-" * 65)
    results = []
    emotions = list(TARGET_EMOTIONS.keys())
    for ep in range(1, n_eps + 1):
        target = random.choice(emotions)
        r = run_episode(agent_dummy, recommender, target, user_id=888,
                        max_rounds=10, mode=mode, verbose=verbose)
        results.append(r)
        print(f"  ep {ep:3d} | {target:10s} | succ={int(r['success'])} | "
              f"rwd={r['total_reward']:+.3f} | dist_red={r['dist_reduction']:+.3f} | "
              f"rds={r['rounds']}")
    return results


def summarise(results):
    if not results: return {}
    return {
        "n_episodes":    len(results),
        "success_rate":  round(float(np.mean([r["success"]          for r in results])), 4),
        "avg_reward":    round(float(np.mean([r["total_reward"]      for r in results])), 4),
        "avg_dist_red":  round(float(np.mean([r["dist_reduction"]    for r in results])), 4),
        "avg_rounds":    round(float(np.mean([r["rounds"]            for r in results])), 2),
        "precision_at_5":round(float(np.mean([r["precision_at_5"]   for r in results])), 4),
        "ndcg_at_5":     round(float(np.mean([r["ndcg_at_5"]        for r in results])), 4),
        "diversity":     round(float(np.mean([r["diversity"]         for r in results])), 4),
    }


# =====================================================================
# MAIN
# =====================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-episodes", type=int, default=60)
    parser.add_argument("--eval-episodes",  type=int, default=30)
    parser.add_argument("--verbose",        action="store_true")
    args = parser.parse_args()

    print("=" * 65)
    print("  EmoTune Multi-Agent RL Comparison Pipeline")
    print("=" * 65)
    print(f"  Agents : DQN | PPO | SAC")
    print(f"  Baselines: Random | Cold-Start")
    print(f"  Success: dist<{EVAL_THRESHOLD}, steps>={MIN_STEPS}, improvement>50%")

    df          = load_dataset("spotify_data.csv")
    recommender = MusicRecommender(df)

    # Instantiate agents -- each gets its own user_id for buffer isolation
    dqn  = DQNAgent(batch_size=4)
    ppo  = PPOAgent(batch_size=4)
    sac  = SACAgent(batch_size=4)

    AGENTS = [
        (dqn,  "DQN",  101),
        (ppo,  "PPO",  103),
        (sac,  "SAC",  104),
    ]

    # ── PHASE 1: TRAIN ALL ──────────────────────────────────────
    train_summaries = {}
    for agent, label, uid in AGENTS:
        train_agent(agent, recommender, args.train_episodes, uid,
                    args.verbose, label)
        train_summaries[label] = agent.get_training_summary()

    # ── PHASE 2: BASELINES ──────────────────────────────────────
    # Use a dummy frozen SAC for cold/random (agent not used for actions)
    dummy = sac   # just needs select_action callable; mode overrides it
    rand_results = run_baseline("random", recommender, args.eval_episodes, dummy, args.verbose)
    cold_results = run_baseline("cold",   recommender, args.eval_episodes, dummy, args.verbose)

    # ── PHASE 3: EVAL ALL FROZEN ─────────────────────────────────
    eval_results  = {}   # raw episode lists
    eval_summaries = {}
    for agent, label, uid in AGENTS:
        res = eval_agent(agent, recommender, args.eval_episodes, uid, args.verbose, label)
        eval_results[label]   = res
        eval_summaries[label] = summarise(res)   # use same summarise() as baselines

    # ── FINAL REPORT ─────────────────────────────────────────────
    print("\n" + "=" * 85)
    print("  FINAL COMPARISON REPORT")
    print("=" * 85)
    print(f"  Min steps: {MIN_STEPS}  |  Min start dist: {MIN_START_DIST}  |  "
          f"Threshold: {DISTANCE_THRESHOLD}")

    metrics = ["success_rate", "avg_reward", "avg_dist_red",
               "avg_rounds", "precision_at_5", "ndcg_at_5", "diversity"]

    rand_sum = summarise(rand_results)
    cold_sum = summarise(cold_results)

    all_sums = {
        "Random":  rand_sum,
        "Cold":    cold_sum,
        "DQN":     eval_summaries.get("DQN",  {}),
        "PPO":     eval_summaries.get("PPO",  {}),
        "SAC":     eval_summaries.get("SAC",  {}),
    }

    header = f"  {'Metric':<22}" + "".join(f"{k:>11}" for k in all_sums)
    print(f"\n{header}")
    print(f"  {'-'*80}")
    for m in metrics:
        row = f"  {m:<22}"
        for k, s in all_sums.items():
            v = s.get(m, s.get(m.replace("_at_5","_at_k"), 0))
            row += f"{v:>11.4f}"
        print(row)

    # SAC vs others
    print(f"\n  SAC improvement over baselines:")
    sac_succ = eval_summaries.get("SAC", {}).get("success_rate", 0)
    for k, s in all_sums.items():
        if k == "SAC": continue
        delta = sac_succ - s.get("success_rate", 0)
        sign  = "+" if delta >= 0 else ""
        print(f"    SAC vs {k:<8}: {sign}{delta:.4f} success rate")

    # Save report
    report = {
        "config": {
            "min_steps": MIN_STEPS, "min_start_dist": MIN_START_DIST,
        "threshold": EVAL_THRESHOLD,
            "train_episodes": args.train_episodes, "eval_episodes": args.eval_episodes,
        },
        "training_summaries":  train_summaries,
        "random_summary":      rand_sum,
        "cold_summary":        cold_sum,
        "eval_summaries":      eval_summaries,
        "comparison":          all_sums,
        "agent_hyperparams":   {l: a.get_hyperparams() for a, l, _ in AGENTS},
    }
    os.makedirs("eval_logs", exist_ok=True)
    path = os.path.join("eval_logs", "report_v2.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Report saved -> {path}")
    print("=" * 85)


if __name__ == "__main__":
    main()
