"""
hyperparameter_tuning.py -- SAC Hyperparameter Sweep
======================================================
Trains SAC with different hyperparameter combinations and generates:
  1. Learning curves (success rate & reward over episodes)
  2. Bar chart comparing final success rates
  3. Heatmap (lr vs gamma)
  4. Convergence speed bar chart
  5. Summary table (CSV + JSON)

Run:
    python hyperparameter_tuning.py --episodes 80 --eval-eps 30

Output folder: hp_tuning_results/
"""

import argparse, json, os, random, itertools, csv, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Dict, Any

import numpy as np
import matplotlib
matplotlib.use("Agg")          # no display needed
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from utils import (
    load_dataset, target_to_va, euclidean_distance,
    calculate_reward, build_state,
    precision_at_k, ndcg_at_k, diversity_score,
)
from recommender import MusicRecommender
from sac_agent import SACAgent, ReplayBuffer

# ── Env constants (same as eval_pipeline) ─────────────────────────
MIN_STEPS      = 3
MIN_START_DIST = 0.7
EVAL_THRESHOLD = 0.35
MAX_RESAMPLE   = 15

TARGET_EMOTIONS = {
    "happy":     {"valence":  0.60, "arousal":  0.30},
    "calm":      {"valence":  0.40, "arousal": -0.40},
    "energetic": {"valence":  0.50, "arousal":  0.70},
    "sad":       {"valence": -0.60, "arousal": -0.20},
    "angry":     {"valence": -0.40, "arousal":  0.60},
}

OUT_DIR = "hp_tuning_results"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Hyperparameter grid ────────────────────────────────────────────
HP_GRID = {
    "lr":         [1e-4, 3e-4, 1e-3],
    "gamma":      [0.95, 0.99],
    "tau":        [0.005, 0.01],
    "batch_size": [4, 8],
}

# ── Colour palette ─────────────────────────────────────────────────
PALETTE = [
    "#6c63ff", "#00d4b4", "#ff6584", "#ffb347",
    "#56ccf2", "#f2994a", "#27ae60", "#8e44ad",
    "#e74c3c", "#2980b9", "#d35400", "#16a085",
]


# ──────────────────────────────────────────────────────────────────
# Episode helpers (copied/simplified from eval_pipeline)
# ──────────────────────────────────────────────────────────────────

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
                max_rounds=10, mode="training"):
    tv, ta       = target_to_va(target_emotion)
    cv, ca       = sample_start(tv, ta)
    initial_dist = euclidean_distance(cv, ca, tv, ta)

    profile_feats   = [0.0] * 8
    recent_features = []; recent_ratings = []
    played_songs    = set()
    all_ratings     = []; song_rows_all  = []
    round_rewards   = []

    success          = False
    total_reward     = 0.0
    prev_improvement = 0.0
    prev_feats       = None

    for rnd in range(max_rounds):
        state    = build_state(cv, ca, tv, ta, recent_features, recent_ratings,
                               profile_feats, n_played=len(played_songs))
        buf_size = agent.buffer_size(user_id)

        if mode == "eval":
            action = agent.select_action(state, deterministic=True)
            recs   = recommender.recommend_from_action(action, played_songs=played_songs, n=3)
        else:
            if buf_size >= agent.batch_size:
                action = agent.select_action(state, deterministic=False)
                recs   = recommender.recommend_from_action(action, played_songs=played_songs, n=3)
            else:
                action = np.zeros(5, dtype=np.float32)
                recs   = recommender.cold_start_recommend(tv, ta, played_songs=played_songs, n=3)

        if recs is None or (hasattr(recs, "empty") and recs.empty):
            break

        round_reward = 0.0; round_improvement = 0.0

        for _, row in recs.iterrows():
            rating = sim_rating(float(row["valence"]), float(row["energy"]), tv, ta)
            status = "Played fully" if rating >= 3 else "Skipped early"
            all_ratings.append(rating)
            song_rows_all.append(row)
            played_songs.add(str(row["track_name"]))

            curr_feats = [float(row.get(c, 0)) for c in
                          ["valence", "energy", "danceability", "tempo_scaled", "acousticness"]]
            nv, na = sim_shift(cv, ca, float(row["valence"]), float(row["energy"]), rating)

            diversity_bonus = 0.0
            if prev_feats is not None:
                p = np.array(prev_feats, dtype=float)
                c_arr = np.array(curr_feats, dtype=float)
                pn, cn = np.linalg.norm(p), np.linalg.norm(c_arr)
                if pn > 1e-6 and cn > 1e-6:
                    cos_sim = float(np.dot(p, c_arr) / (pn * cn))
                    diversity_bonus = -0.3 if cos_sim > 0.92 else (+0.2 if cos_sim < 0.70 else 0.0)

            reward, _, old_d, new_d = calculate_reward(
                cv, ca, nv, na, tv, ta, rating, status,
                step=rnd, prev_improvement=prev_improvement,
                prev_song_features=prev_feats, curr_song_features=curr_feats,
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

        if mode == "training" and not agent.is_frozen:
            ns = build_state(cv, ca, tv, ta, recent_features, recent_ratings,
                             profile_feats, n_played=len(played_songs))
            agent.store_transition(user_id, state, action, round_reward, ns, False)

        total_improvement = (initial_dist - dist) / (initial_dist + 1e-6)
        if dist < EVAL_THRESHOLD and (rnd + 1) >= MIN_STEPS and total_improvement > 0.5:
            success = True
            break

    if mode == "training" and not agent.is_frozen:
        agent.update(user_id, gradient_steps=10,
                     episode_reward=total_reward, success=success)

    return {"success": success, "total_reward": round(total_reward, 4),
            "rounds": len(round_rewards),
            "dist_reduction": round(initial_dist - euclidean_distance(cv, ca, tv, ta), 4)}


# ──────────────────────────────────────────────────────────────────
# Build a fresh SACAgent with custom hyperparams
# ──────────────────────────────────────────────────────────────────

def build_agent(hp: dict) -> SACAgent:
    """Create a brand-new SACAgent with given hyperparameters."""
    agent = SACAgent(
        gamma=hp["gamma"],
        tau=hp["tau"],
        lr=hp["lr"],
        batch_size=hp["batch_size"],
    )
    # Wipe any loaded checkpoint so each run starts from scratch
    import torch.nn as nn
    def reset_weights(m):
        if hasattr(m, 'reset_parameters'):
            m.reset_parameters()
    agent.actor.apply(reset_weights)
    agent.q1.apply(reset_weights);    agent.q2.apply(reset_weights)
    agent.q1_target.apply(reset_weights); agent.q2_target.apply(reset_weights)
    agent.is_frozen = False
    agent.phase     = "training"
    agent._reward_history  = []
    agent._cumul_rewards   = []
    agent._success_history = []
    agent._update_count    = 0
    agent.training_log     = []
    agent._user_buffers    = {}
    return agent


# ──────────────────────────────────────────────────────────────────
# Run one hyperparameter configuration
# ──────────────────────────────────────────────────────────────────

def run_config(hp: dict, recommender, n_train: int, n_eval: int,
               user_id: int = 200) -> dict:
    label = (f"lr={hp['lr']:.0e} gamma={hp['gamma']} "
             f"tau={hp['tau']} bs={hp['batch_size']}")
    print(f"\n  Config: {label}")

    agent   = build_agent(hp)
    emotions = list(TARGET_EMOTIONS.keys())

    # ── Training ──────────────────────────────────────────────────
    ep_rewards  = []
    ep_success  = []
    converge_ep = None          # first episode where rolling success >= 0.7

    for ep in range(1, n_train + 1):
        target = random.choice(emotions)
        r = run_episode(agent, recommender, target, user_id=user_id,
                        max_rounds=10, mode="training")
        ep_rewards.append(r["total_reward"])
        ep_success.append(int(r["success"]))

        # Convergence: rolling 10-ep success rate >= 0.70
        if converge_ep is None and ep >= 10:
            rolling = float(np.mean(ep_success[-10:]))
            if rolling >= 0.70:
                converge_ep = ep

        if ep % 20 == 0:
            print(f"    ep {ep:4d} | succ={int(r['success'])} | "
                  f"rwd={r['total_reward']:+.2f} | frozen={agent.is_frozen}")

        if agent.is_frozen:
            print(f"    [FROZEN] at ep {ep}")
            break

    if not agent.is_frozen:
        agent.freeze()

    # ── Evaluation ────────────────────────────────────────────────
    eval_success = []; eval_rewards = []
    for _ in range(n_eval):
        target = random.choice(emotions)
        r = run_episode(agent, recommender, target, user_id=user_id,
                        max_rounds=10, mode="eval")
        eval_success.append(int(r["success"]))
        eval_rewards.append(r["total_reward"])

    final_success = float(np.mean(eval_success))
    final_reward  = float(np.mean(eval_rewards))
    print(f"    → eval success={final_success:.3f}  reward={final_reward:.2f}  "
          f"converge_ep={converge_ep or 'never'}")

    return {
        "label":          label,
        "hp":             hp,
        "ep_rewards":     ep_rewards,
        "ep_success":     ep_success,
        "eval_success":   final_success,
        "eval_reward":    final_reward,
        "converge_ep":    converge_ep,
        "frozen_at":      agent.freeze_step,
        "n_trained":      len(ep_rewards),
    }


# ──────────────────────────────────────────────────────────────────
# Plotting helpers
# ──────────────────────────────────────────────────────────────────

STYLE = {
    "figure.facecolor":  "#0d0d1a",
    "axes.facecolor":    "#0d0d1a",
    "axes.edgecolor":    "#2a2a44",
    "axes.labelcolor":   "#ccccee",
    "xtick.color":       "#ccccee",
    "ytick.color":       "#ccccee",
    "text.color":        "#ccccee",
    "grid.color":        "#1e1e35",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "legend.facecolor":  "#13132a",
    "legend.edgecolor":  "#2a2a44",
    "font.family":       "sans-serif",
}


def apply_style():
    plt.rcParams.update(STYLE)


def smooth(vals, w=5):
    """Simple moving average."""
    if len(vals) < w:
        return vals
    return np.convolve(vals, np.ones(w) / w, mode="valid")


# ── Plot 1: Learning curves (success rate per episode) ────────────
def plot_learning_curves(results: List[dict], out: str):
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("SAC Hyperparameter Tuning — Learning Curves",
                 fontsize=13, fontweight="bold", color="#ffffff", y=1.01)

    for i, res in enumerate(results):
        col = PALETTE[i % len(PALETTE)]
        lbl = res["label"]

        # Success rate (smoothed)
        smoothed_s = smooth(res["ep_success"], w=8)
        ax1.plot(smoothed_s, color=col, linewidth=1.6, label=lbl, alpha=0.9)

        # Reward (smoothed)
        smoothed_r = smooth(res["ep_rewards"], w=8)
        ax2.plot(smoothed_r, color=col, linewidth=1.6, label=lbl, alpha=0.9)

    for ax, title, ylabel in [
        (ax1, "Success Rate vs Episodes", "Success Rate (rolling)"),
        (ax2, "Episode Reward vs Episodes", "Avg Episode Reward"),
    ]:
        ax.set_title(title, fontsize=10, color="#aaaacc")
        ax.set_xlabel("Training Episode", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True)
        ax.legend(fontsize=6, loc="lower right", ncol=2)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out}")


# ── Plot 2: Final eval success bar chart ──────────────────────────
def plot_success_bar(results: List[dict], out: str):
    apply_style()
    labels  = [r["label"] for r in results]
    success = [r["eval_success"] for r in results]

    # Sort descending
    paired  = sorted(zip(success, labels), reverse=True)
    success = [p[0] for p in paired]
    labels  = [p[1] for p in paired]
    colours = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.suptitle("Final Eval Success Rate by Hyperparameter Config",
                 fontsize=12, fontweight="bold", color="#ffffff")

    bars = ax.barh(labels, success, color=colours, height=0.55, alpha=0.88)
    for bar, val in zip(bars, success):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8, color="#ffffff")

    ax.set_xlabel("Success Rate (frozen eval)", fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.axvline(x=0.5, color="#ff6584", linewidth=1, linestyle="--",
               alpha=0.6, label="0.5 threshold")
    ax.legend(fontsize=8)
    ax.grid(True, axis="x")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out}")


# ── Plot 3: Heatmap — lr vs gamma (success rate) ──────────────────
def plot_heatmap(results: List[dict], out: str):
    apply_style()
    lrs    = sorted(set(r["hp"]["lr"]    for r in results))
    gammas = sorted(set(r["hp"]["gamma"] for r in results))

    # Average over tau and batch_size for each (lr, gamma) pair
    matrix = np.zeros((len(gammas), len(lrs)))
    counts = np.zeros_like(matrix)
    for res in results:
        gi = gammas.index(res["hp"]["gamma"])
        li = lrs.index(res["hp"]["lr"])
        matrix[gi, li] += res["eval_success"]
        counts[gi, li] += 1
    matrix = np.where(counts > 0, matrix / counts, 0)

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.suptitle("Avg Success Rate Heatmap: Learning Rate vs Gamma",
                 fontsize=11, fontweight="bold", color="#ffffff")

    cmap = plt.cm.RdYlGn
    im   = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(lrs)))
    ax.set_xticklabels([f"{lr:.0e}" for lr in lrs], fontsize=9)
    ax.set_yticks(range(len(gammas)))
    ax.set_yticklabels([str(g) for g in gammas], fontsize=9)
    ax.set_xlabel("Learning Rate", fontsize=9)
    ax.set_ylabel("Gamma (γ)", fontsize=9)

    for gi in range(len(gammas)):
        for li in range(len(lrs)):
            ax.text(li, gi, f"{matrix[gi, li]:.2f}",
                    ha="center", va="center", fontsize=11,
                    color="black" if matrix[gi, li] > 0.5 else "white",
                    fontweight="bold")

    plt.colorbar(im, ax=ax, label="Avg Success Rate")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out}")


# ── Plot 4: Convergence speed bar chart ───────────────────────────
def plot_convergence(results: List[dict], out: str):
    apply_style()
    # Only configs that converged
    conv = [(r["label"], r["converge_ep"]) for r in results if r["converge_ep"] is not None]
    conv.sort(key=lambda x: x[1])   # fastest first

    if not conv:
        print("  No config converged — skipping convergence chart.")
        return

    labels = [c[0] for c in conv]
    eps    = [c[1] for c in conv]
    cols   = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.suptitle("Convergence Speed: Episodes to Reach 70% Success Rate",
                 fontsize=11, fontweight="bold", color="#ffffff")

    bars = ax.barh(labels, eps, color=cols, height=0.5, alpha=0.88)
    for bar, val in zip(bars, eps):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                f"ep {val}", va="center", fontsize=8, color="#ffffff")

    ax.set_xlabel("Episode number", fontsize=9)
    ax.grid(True, axis="x")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out}")


# ── Plot 5: lr sensitivity line chart ─────────────────────────────
def plot_lr_sensitivity(results: List[dict], out: str):
    """Final success vs lr, one line per gamma."""
    apply_style()
    lrs    = sorted(set(r["hp"]["lr"]    for r in results))
    gammas = sorted(set(r["hp"]["gamma"] for r in results))

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.suptitle("Learning Rate Sensitivity (avg over tau & batch_size)",
                 fontsize=11, fontweight="bold", color="#ffffff")

    for gi, gamma in enumerate(gammas):
        y = []
        for lr in lrs:
            vals = [r["eval_success"] for r in results
                    if r["hp"]["lr"] == lr and r["hp"]["gamma"] == gamma]
            y.append(float(np.mean(vals)) if vals else 0.0)
        ax.plot([f"{lr:.0e}" for lr in lrs], y,
                marker="o", linewidth=2, color=PALETTE[gi],
                label=f"γ={gamma}", markersize=7)

    ax.set_xlabel("Learning Rate", fontsize=9)
    ax.set_ylabel("Avg Eval Success Rate", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out}")


# ──────────────────────────────────────────────────────────────────
# Save CSV + JSON table
# ──────────────────────────────────────────────────────────────────

def save_table(results: List[dict], json_out: str, csv_out: str):
    rows = []
    for i, res in enumerate(sorted(results,
                                   key=composite_score,
                                   reverse=True)):
        rows.append({
            "rank":          i + 1,
            "config":        res["label"],
            "lr":            res["hp"]["lr"],
            "gamma":         res["hp"]["gamma"],
            "tau":           res["hp"]["tau"],
            "batch_size":    res["hp"]["batch_size"],
            "eval_success":  round(res["eval_success"],  4),
            "eval_reward":   round(res["eval_reward"],   2),
            "converge_ep":   res["converge_ep"] or "N/A",
            "frozen_at_ep":  res["frozen_at"] or "N/A",
            "episodes_run":  res["n_trained"],
        })

    with open(json_out, "w") as f:
        json.dump(rows, f, indent=2)

    with open(csv_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n  Table saved → {json_out}")
    print(f"  Table saved → {csv_out}")

    # Print to console
    print("\n" + "=" * 90)
    print(f"  {'Rank':<5} {'Config':<45} {'Success':>8} {'Reward':>8} {'Conv.Ep':>8}")
    print("  " + "-" * 80)
    for r in rows:
        print(f"  {r['rank']:<5} {r['config']:<45} "
              f"{r['eval_success']:>8.4f} {r['eval_reward']:>8.2f} "
              f"{str(r['converge_ep']):>8}")
    print("=" * 90)


# ──────────────────────────────────────────────────────────────────
# Best-config summary
# ──────────────────────────────────────────────────────────────────

def composite_score(r: dict) -> tuple:
    """
    Rank by: (1) success rate desc, (2) reward desc, (3) convergence speed asc.
    Returns a tuple so Python's max() breaks ties correctly.
    """
    conv = r["converge_ep"] if r["converge_ep"] is not None else 9999
    return (r["eval_success"], r["eval_reward"], -conv)


def print_best(results: List[dict]):
    # Sort by composite score so ties in success are broken by reward then convergence
    ranked = sorted(results, key=composite_score, reverse=True)
    best   = ranked[0]

    print("\n" + "*" * 55)
    print("  BEST CONFIGURATION (success → reward → convergence):")
    print(f"    {best['label']}")
    print(f"    Eval success : {best['eval_success']:.4f}")
    print(f"    Eval reward  : {best['eval_reward']:.2f}")
    print(f"    Converge ep  : {best['converge_ep'] or 'did not converge'}")
    print("*" * 55)


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes",  type=int, default=80,
                        help="Training episodes per config")
    parser.add_argument("--eval-eps",  type=int, default=30,
                        help="Eval episodes per config (frozen)")
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 65)
    print("  EmoTune — SAC Hyperparameter Tuning")
    print("=" * 65)
    print(f"  Grid: lr={HP_GRID['lr']}  gamma={HP_GRID['gamma']}")
    print(f"        tau={HP_GRID['tau']}  batch_size={HP_GRID['batch_size']}")

    keys   = list(HP_GRID.keys())
    combos = list(itertools.product(*[HP_GRID[k] for k in keys]))
    configs = [dict(zip(keys, combo)) for combo in combos]
    n_total = len(configs)
    print(f"  Total configs : {n_total}  ×  {args.episodes} train + {args.eval_eps} eval eps")
    print(f"  Results dir   : {OUT_DIR}/\n")

    df = load_dataset("spotify_data.csv")
    recommender = MusicRecommender(df)

    results = []
    for i, hp in enumerate(configs, 1):
        print(f"\n[{i}/{n_total}]", end="")
        res = run_config(hp, recommender,
                         n_train=args.episodes,
                         n_eval=args.eval_eps,
                         user_id=300 + i)
        results.append(res)

    # ── Generate all plots ─────────────────────────────────────────
    print("\n\n  Generating plots...")
    plot_learning_curves(results, f"{OUT_DIR}/01_learning_curves.png")
    plot_success_bar    (results, f"{OUT_DIR}/02_success_bar.png")
    plot_heatmap        (results, f"{OUT_DIR}/03_heatmap_lr_gamma.png")
    plot_convergence    (results, f"{OUT_DIR}/04_convergence_speed.png")
    plot_lr_sensitivity (results, f"{OUT_DIR}/05_lr_sensitivity.png")

    # ── Save tables ────────────────────────────────────────────────
    save_table(results,
               f"{OUT_DIR}/hp_results.json",
               f"{OUT_DIR}/hp_results.csv")

    print_best(results)

    print(f"\n  All outputs saved to: {OUT_DIR}/")
    print("=" * 65)


if __name__ == "__main__":
    main()
