"""
sac_agent.py -- Global SAC Agent with Per-User Replay Buffers
=============================================================
Architecture:
  ONE shared Actor + Two Critics (global weights trained on all users)
  Each user has their OWN ReplayBuffer (isolated experience)
  update(buffer) trains the shared weights from a SPECIFIC user's buffer

Training / Evaluation lifecycle:
  - Phase 1 TRAIN: stochastic policy, buffer updates, gradient steps
  - Plateau detection: moving avg reward stabilises, cumulative slope near 0
  - Phase 2 FROZEN: gradients OFF, deterministic policy, no buffer writes
  - Evaluation: frozen policy runs on test episodes, metrics collected
"""

import os
import json
import math
import random
import pickle
from collections import deque
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ── Dimensions ──────────────────────────────────────────────────
STATE_DIM  = 18   # enriched: VA + profile + behavioral + contextual
ACTION_DIM = 5    # [valence, energy, danceability, tempo_scaled, acousticness]

# ── Directories ─────────────────────────────────────────────────
GLOBAL_CKPT_DIR  = "sac_checkpoints"
USER_BUFFER_DIR  = "user_buffers"
EVAL_LOG_DIR     = "eval_logs"
FROZEN_CKPT_NAME = "frozen.pt"

# ── Plateau detection defaults ───────────────────────────────────
PLATEAU_WINDOW         = 15    # episodes to look back
PLATEAU_VAR_THRESHOLD  = 0.005 # reward variance must be below this
PLATEAU_SLOPE_THRESH   = 0.002 # cumulative reward slope (per episode)
PLATEAU_MIN_EPISODES   = 20    # minimum episodes before plateau can fire


class ReplayBuffer:
    """Isolated replay buffer for a single user."""

    def __init__(self, capacity: int = 10_000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.array(state,      dtype=np.float32),
            np.array(action,     dtype=np.float32),
            float(reward),
            np.array(next_state, dtype=np.float32),
            float(done),
        ))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(np.array(states),      dtype=torch.float32),
            torch.tensor(np.array(actions),     dtype=torch.float32),
            torch.tensor(np.array(rewards),     dtype=torch.float32).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(np.array(dones),       dtype=torch.float32).unsqueeze(1),
        )

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(list(self.buffer), f)

    def load(self, path: str):
        if not os.path.exists(path):
            return
        try:
            with open(path, "rb") as f:
                items = pickle.load(f)
            self.buffer.clear()
            for item in items:
                self.buffer.append(item)
        except Exception as e:
            print(f"[ReplayBuffer] Could not load {path}: {e}")

    def __len__(self):
        return len(self.buffer)


class Actor(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM,
                 hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),    nn.LayerNorm(hidden), nn.ReLU(),
        )
        self.mean    = nn.Linear(hidden, action_dim)
        self.log_std = nn.Linear(hidden, action_dim)

    def forward(self, state):
        x = self.net(state)
        mean    = self.mean(x)
        log_std = torch.clamp(self.log_std(x), -20, 2)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std    = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        z      = normal.rsample()
        tanh_z = torch.tanh(z)
        action = (tanh_z + 1.0) / 2.0
        log_prob = (
            normal.log_prob(z) - torch.log(1 - tanh_z.pow(2) + 1e-6)
        ).sum(dim=1, keepdim=True)
        return action, log_prob

    def deterministic(self, state):
        mean, _ = self.forward(state)
        return (torch.tanh(mean) + 1.0) / 2.0


class Critic(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM,
                 hidden: int = 256):
        super().__init__()
        self.q = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),                 nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state, action):
        return self.q(torch.cat([state, action], dim=1))


class SACAgent:
    """
    One global SAC agent. Personalization comes from the enriched state
    vector (which includes user profile features). Training uses ONLY the
    current user's replay buffer so preferences don't collide.

    Lifecycle:
        TRAINING  -> plateau detected -> freeze() -> EVALUATION
    """

    def __init__(
        self,
        gamma:      float = 0.95,
        tau:        float = 0.005,
        alpha:      float = 0.2,
        lr:         float = 1e-3,   # tuned: 1e-3 > 3e-4 (reward 24.5 vs 18.5)
        batch_size: int   = 8,      # tuned: bs=8 > bs=4 (more stable gradients)
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.actor     = Actor().to(self.device)
        self.q1        = Critic().to(self.device)
        self.q2        = Critic().to(self.device)
        self.q1_target = Critic().to(self.device)
        self.q2_target = Critic().to(self.device)

        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.q1_opt    = optim.Adam(self.q1.parameters(),    lr=lr)
        self.q2_opt    = optim.Adam(self.q2.parameters(),    lr=lr)

        # Auto-tune entropy coefficient alpha
        self.target_entropy = -ACTION_DIM
        self.log_alpha      = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha          = alpha
        self.alpha_opt      = optim.Adam([self.log_alpha], lr=lr)

        self.gamma      = gamma
        self.tau        = tau
        self.lr         = lr
        self.batch_size = batch_size
        self.name       = "SAC"   # identifies agent in pipeline


        # Per-user replay buffers stored in memory keyed by user_id
        self._user_buffers: dict[int, ReplayBuffer] = {}

        # ── Training log (global, all users contribute) ────────────
        self.training_log: list[dict] = []   # one entry per update() call
        self.eval_log:     list[dict] = []   # one entry per test episode

        # ── Phase tracking ─────────────────────────────────────────
        self.is_frozen:   bool = False        # True -> no gradient updates
        self.freeze_step: Optional[int] = None
        self.phase:       str  = "training"   # "training" | "frozen" | "evaluating"

        # Plateau tracking
        self._reward_history: list[float] = []   # per-update mean reward
        self._cumul_rewards:  list[float] = []   # cumulative reward over updates
        self._success_history: list[float] = []  # per-update success rate
        self._update_count:   int = 0

        os.makedirs(GLOBAL_CKPT_DIR,  exist_ok=True)
        os.makedirs(USER_BUFFER_DIR,  exist_ok=True)
        os.makedirs(EVAL_LOG_DIR,     exist_ok=True)

        self.load_global()

    # ── Per-user buffer management ──────────────────────────────

    def get_user_buffer(self, user_id: int) -> ReplayBuffer:
        """Return (and lazy-load) the replay buffer for a user."""
        if user_id not in self._user_buffers:
            buf = ReplayBuffer()
            buf.load(self._buffer_path(user_id))
            self._user_buffers[user_id] = buf
        return self._user_buffers[user_id]

    def store_transition(self, user_id: int, state, action, reward, next_state,
                         done: bool = False):
        """Store a transition. Skipped if agent is frozen."""
        if self.is_frozen:
            return   # no buffer writes during evaluation
        self.get_user_buffer(user_id).push(state, action, reward, next_state, done)

    def save_user_buffer(self, user_id: int):
        buf = self._user_buffers.get(user_id)
        if buf:
            buf.save(self._buffer_path(user_id))

    def _buffer_path(self, user_id: int) -> str:
        return os.path.join(USER_BUFFER_DIR, f"user_{user_id}_buffer.pkl")

    # ── Inference ───────────────────────────────────────────────

    def select_action(self, state, deterministic: bool = False) -> np.ndarray:
        """
        Select action.
        - Training phase: stochastic (exploration noise via reparameterization)
        - Frozen/eval phase: always deterministic (mean action, no noise)
        """
        state_t = torch.tensor(
            np.array(state, dtype=np.float32)
        ).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if deterministic or self.is_frozen:
                action = self.actor.deterministic(state_t)
            else:
                action, _ = self.actor.sample(state_t)
        return action.cpu().numpy()[0].clip(0, 1)

    # ── Plateau Detection ────────────────────────────────────────

    def check_plateau(self) -> dict:
        """
        Check if training has plateaued.
        Returns a dict with plateau=True/False and diagnostic fields.
        """
        n = len(self._reward_history)
        if n < PLATEAU_MIN_EPISODES:
            return {
                "plateau": False,
                "reason":  f"Only {n}/{PLATEAU_MIN_EPISODES} episodes completed",
                "n_updates": n,
            }

        recent = self._reward_history[-PLATEAU_WINDOW:]
        variance = float(np.var(recent))

        # Slope of cumulative reward over last PLATEAU_WINDOW updates
        xs = np.arange(len(recent), dtype=np.float32)
        slope = float(np.polyfit(xs, np.cumsum(recent), 1)[0])

        # Success rate improvement
        if len(self._success_history) >= PLATEAU_WINDOW:
            succ_window = self._success_history[-PLATEAU_WINDOW:]
            succ_improvement = float(succ_window[-1] - succ_window[0])
        else:
            succ_improvement = 1.0   # unknown -> not plateaued

        plateau = (
            variance < PLATEAU_VAR_THRESHOLD
            and abs(slope) < PLATEAU_SLOPE_THRESH
            and abs(succ_improvement) < 0.03
        )

        return {
            "plateau":          plateau,
            "n_updates":        n,
            "reward_variance":  round(variance, 5),
            "cumul_slope":      round(slope,    5),
            "succ_improvement": round(succ_improvement, 4),
            "moving_avg_reward":round(float(np.mean(recent)), 4),
            "phase":            self.phase,
        }

    # ── Freeze / Unfreeze ────────────────────────────────────────

    def freeze(self) -> dict:
        """
        Freeze the agent:
          1. Save a dedicated 'frozen.pt' snapshot
          2. Disable all gradients
          3. Switch phase to 'frozen'
        Call this once plateau is confirmed.
        """
        if self.is_frozen:
            return {"status": "already_frozen", "phase": self.phase}

        # Save frozen snapshot
        self.save_global()
        frozen_path = os.path.join(GLOBAL_CKPT_DIR, FROZEN_CKPT_NAME)
        state = {
            "actor":        self.actor.state_dict(),
            "q1":           self.q1.state_dict(),
            "q2":           self.q2.state_dict(),
            "q1_target":    self.q1_target.state_dict(),
            "q2_target":    self.q2_target.state_dict(),
            "log_alpha":    self.log_alpha.item(),
            "freeze_step":  self._update_count,
            "plateau_info": self.check_plateau(),
        }
        torch.save(state, frozen_path)

        # Disable gradient computation across all parameters
        for param in self.actor.parameters():
            param.requires_grad_(False)
        for param in self.q1.parameters():
            param.requires_grad_(False)
        for param in self.q2.parameters():
            param.requires_grad_(False)

        self.is_frozen   = True
        self.freeze_step = self._update_count
        self.phase       = "frozen"

        print(f"[SACAgent] FROZEN at update step {self._update_count}. Saved to {frozen_path}")
        return {
            "status":     "frozen",
            "phase":      self.phase,
            "step":       self._update_count,
            "checkpoint": frozen_path,
        }

    def unfreeze(self) -> dict:
        """Re-enable gradients and resume training (if needed for fine-tuning)."""
        for param in self.actor.parameters():
            param.requires_grad_(True)
        for param in self.q1.parameters():
            param.requires_grad_(True)
        for param in self.q2.parameters():
            param.requires_grad_(True)

        self.is_frozen = False
        self.phase     = "training"
        return {"status": "unfrozen", "phase": self.phase}

    # ── Training ────────────────────────────────────────────────

    def update(self, user_id: int, gradient_steps: int = 10,
               episode_reward: float = 0.0,
               success: bool = False) -> dict:
        """
        Train shared weights using ONLY this user's replay buffer.
        Skipped automatically if agent is frozen.
        Also updates internal plateau tracking.
        """
        if self.is_frozen:
            return {
                "updated": False,
                "reason":  "Agent is frozen (evaluation mode)",
                "phase":   self.phase,
            }

        buf = self.get_user_buffer(user_id)

        if len(buf) < self.batch_size:
            return {
                "updated":     False,
                "reason":      f"Need {self.batch_size} transitions, have {len(buf)}",
                "buffer_size": len(buf),
                "phase":       self.phase,
            }

        last = {}

        for _ in range(gradient_steps):
            states, actions, rewards, next_states, dones = buf.sample(self.batch_size)
            states      = states.to(self.device)
            actions     = actions.to(self.device)
            rewards     = rewards.to(self.device)
            next_states = next_states.to(self.device)
            dones       = dones.to(self.device)

            # -- Critic update --
            with torch.no_grad():
                next_actions, next_log_probs = self.actor.sample(next_states)
                target_q = (
                    torch.min(
                        self.q1_target(next_states, next_actions),
                        self.q2_target(next_states, next_actions),
                    ) - self.alpha * next_log_probs
                )
                y = rewards + self.gamma * (1 - dones) * target_q

            q1_loss = nn.MSELoss()(self.q1(states, actions), y)
            q2_loss = nn.MSELoss()(self.q2(states, actions), y)

            self.q1_opt.zero_grad(); q1_loss.backward(); self.q1_opt.step()
            self.q2_opt.zero_grad(); q2_loss.backward(); self.q2_opt.step()

            # -- Actor update --
            new_actions, log_probs = self.actor.sample(states)
            q_new = torch.min(
                self.q1(states, new_actions),
                self.q2(states, new_actions),
            )
            actor_loss = (self.alpha * log_probs - q_new).mean()
            self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

            # -- Auto-tune alpha --
            alpha_loss = -(
                self.log_alpha * (log_probs + self.target_entropy).detach()
            ).mean()
            self.alpha_opt.zero_grad(); alpha_loss.backward(); self.alpha_opt.step()
            self.alpha = self.log_alpha.exp().item()

            # -- Soft target update --
            self._soft_update(self.q1, self.q1_target)
            self._soft_update(self.q2, self.q2_target)

            last = {
                "updated":     True,
                "q1_loss":     float(q1_loss.item()),
                "q2_loss":     float(q2_loss.item()),
                "actor_loss":  float(actor_loss.item()),
                "alpha":       float(self.alpha),
                "buffer_size": len(buf),
                "phase":       self.phase,
            }

        # -- Track plateau metrics --
        self._update_count += 1
        self._reward_history.append(episode_reward)
        self._cumul_rewards.append(
            (self._cumul_rewards[-1] if self._cumul_rewards else 0.0) + episode_reward
        )
        self._success_history.append(1.0 if success else 0.0)

        # Log entry
        plateau_info = self.check_plateau()
        log_entry = {
            "step":         self._update_count,
            "user_id":      user_id,
            "episode_reward": episode_reward,
            "cumul_reward": self._cumul_rewards[-1],
            "moving_avg_reward": float(np.mean(self._reward_history[-PLATEAU_WINDOW:])),
            "success":      success,
            "success_rate": float(np.mean(self._success_history[-PLATEAU_WINDOW:])),
            **plateau_info,
            **last,
        }
        self.training_log.append(log_entry)

        # Auto-freeze on plateau
        if plateau_info["plateau"] and not self.is_frozen:
            print(f"[SACAgent] Plateau detected at step {self._update_count}. Auto-freezing.")
            self.freeze()
            last["auto_frozen"] = True

        self.save_global()
        self.save_user_buffer(user_id)
        return last

    def _soft_update(self, source: nn.Module, target: nn.Module):
        for src_p, tgt_p in zip(source.parameters(), target.parameters()):
            tgt_p.data.copy_(self.tau * src_p.data + (1.0 - self.tau) * tgt_p.data)

    # ── Evaluation episode logging ───────────────────────────────

    def log_eval_episode(self, episode: dict):
        """
        Record one test episode result (only valid when frozen).
        episode should contain: user_id, success, reward, distance,
                                precision_k, ndcg_k, diversity, method
        """
        entry = {"eval_step": len(self.eval_log), **episode}
        self.eval_log.append(entry)

        # Persist eval log to disk
        path = os.path.join(EVAL_LOG_DIR, "eval_log.json")
        with open(path, "w") as f:
            json.dump(self.eval_log, f, indent=2)

    def get_eval_summary(self) -> dict:
        """Aggregate evaluation metrics across all logged eval episodes."""
        if not self.eval_log:
            return {"has_eval": False}
        success_rate = float(np.mean([e.get("success", 0) for e in self.eval_log]))
        avg_reward   = float(np.mean([e.get("reward", 0)  for e in self.eval_log]))
        avg_dist     = float(np.mean([e.get("distance", 1) for e in self.eval_log]))
        avg_prec     = float(np.mean([e.get("precision_k", 0) for e in self.eval_log]))
        avg_ndcg     = float(np.mean([e.get("ndcg_k", 0)     for e in self.eval_log]))
        avg_div      = float(np.mean([e.get("diversity", 0)   for e in self.eval_log]))
        return {
            "has_eval":    True,
            "n_episodes":  len(self.eval_log),
            "success_rate":  round(success_rate, 4),
            "avg_reward":    round(avg_reward, 4),
            "avg_distance":  round(avg_dist, 4),
            "precision_at_k":round(avg_prec, 4),
            "ndcg_at_k":     round(avg_ndcg, 4),
            "diversity":     round(avg_div, 4),
        }

    # ── Persistence ─────────────────────────────────────────────

    def save_global(self):
        """Save global network weights (shared across all users)."""
        state = {
            "actor":     self.actor.state_dict(),
            "q1":        self.q1.state_dict(),
            "q2":        self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "log_alpha": self.log_alpha.item(),
        }
        torch.save(state, os.path.join(GLOBAL_CKPT_DIR, "global.pt"))

    def load_global(self):
        """Load global network weights if checkpoint exists."""
        path = os.path.join(GLOBAL_CKPT_DIR, "global.pt")
        if not os.path.exists(path):
            return
        try:
            ckpt = torch.load(path, map_location=self.device)
            self.actor.load_state_dict(ckpt["actor"])
            self.q1.load_state_dict(ckpt["q1"])
            self.q2.load_state_dict(ckpt["q2"])
            self.q1_target.load_state_dict(ckpt["q1_target"])
            self.q2_target.load_state_dict(ckpt["q2_target"])
            val = ckpt.get("log_alpha", 0.0)
            with torch.no_grad():
                self.log_alpha.fill_(val)
            self.alpha = float(self.log_alpha.exp().item())
        except Exception as e:
            print(f"[SACAgent] Could not load global checkpoint: {e}")

    # ── Helpers ─────────────────────────────────────────────────

    def buffer_size(self, user_id: int) -> int:
        return len(self.get_user_buffer(user_id))

    def get_hyperparams(self) -> dict:
        return {
            "batch_size": self.batch_size,
            "actor_lr":   self.lr,
            "critic_lr":  self.lr,
            "alpha":      round(self.alpha, 4),
            "gamma":      self.gamma,
            "tau":        self.tau,
            "state_dim":  STATE_DIM,
            "action_dim": ACTION_DIM,
            "phase":      self.phase,
            "is_frozen":  self.is_frozen,
            "freeze_step":self.freeze_step,
        }


    def get_training_summary(self) -> dict:
        """Summary of training log for display in UI."""
        if not self.training_log:
            return {"has_training": False}
        n     = len(self.training_log)
        win   = min(PLATEAU_WINDOW, n)
        last  = self.training_log[-win:]
        return {
            "has_training":     True,
            "total_updates":    n,
            "moving_avg_reward":round(float(np.mean([e.get("episode_reward", 0) for e in last])), 4),
            "cumul_reward":     round(self._cumul_rewards[-1] if self._cumul_rewards else 0.0, 4),
            "success_rate":     round(float(np.mean([e.get("success", 0) for e in last])), 4),
            "reward_variance":  round(float(np.var([e.get("episode_reward", 0) for e in last])), 5),
            "phase":            self.phase,
            "is_frozen":        self.is_frozen,
            "plateau_check":    self.check_plateau(),
            "training_series":  [
                {
                    "step":             e["step"],
                    "episode_reward":   e.get("episode_reward", 0),
                    "cumul_reward":     e.get("cumul_reward", 0),
                    "moving_avg_reward":e.get("moving_avg_reward", 0),
                    "success_rate":     e.get("success_rate", 0),
                    "q1_loss":          e.get("q1_loss", 0),
                    "actor_loss":       e.get("actor_loss", 0),
                    "alpha":            e.get("alpha", 0),
                }
                for e in self.training_log
            ],
        }