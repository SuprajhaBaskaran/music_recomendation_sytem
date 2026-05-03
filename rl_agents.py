"""
rl_agents.py -- DQN, DDPG, PPO Agents for RL Comparison
=========================================================
All agents share the same interface as SACAgent:
    select_action(state, deterministic=False)
    store_transition(user_id, state, action, reward, next_state, done)
    update(user_id, gradient_steps, episode_reward, success)
    freeze() / unfreeze()
    buffer_size(user_id)
    get_hyperparams()
    get_training_summary()
"""

import os, json, math, random, pickle, itertools
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

STATE_DIM  = 18
ACTION_DIM = 5

CKPT_DIR = "sac_checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

PLATEAU_WINDOW = 15
PLATEAU_MIN    = 20
PLATEAU_VAR    = 0.005
PLATEAU_SLOPE  = 0.002


# ── Shared Replay Buffer ─────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity=10_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, d):
        self.buf.append((
            np.array(s, dtype=np.float32),
            np.array(a, dtype=np.float32),
            float(r),
            np.array(s2, dtype=np.float32),
            float(d),
        ))

    def sample(self, n):
        batch = random.sample(self.buf, n)
        s, a, r, s2, d = zip(*batch)
        return (
            torch.tensor(np.array(s),  dtype=torch.float32),
            torch.tensor(np.array(a),  dtype=torch.float32),
            torch.tensor(np.array(r),  dtype=torch.float32).unsqueeze(1),
            torch.tensor(np.array(s2), dtype=torch.float32),
            torch.tensor(np.array(d),  dtype=torch.float32).unsqueeze(1),
        )

    def __len__(self): return len(self.buf)


# ── Shared plateau + freeze mixin ────────────────────────────────

class BaseAgent:
    def _init_tracking(self, name):
        self.name          = name
        self.is_frozen     = False
        self.phase         = "training"
        self.freeze_step   = None
        self._rwd_hist     = []
        self._succ_hist    = []
        self._cumul        = []
        self._update_count = 0
        self.training_log  = []
        self.eval_log      = []
        self._user_bufs: dict[int, ReplayBuffer] = {}

    def get_user_buffer(self, uid):
        if uid not in self._user_bufs:
            self._user_bufs[uid] = ReplayBuffer()
        return self._user_bufs[uid]

    def store_transition(self, uid, s, a, r, s2, done=False):
        if not self.is_frozen:
            self.get_user_buffer(uid).push(s, a, r, s2, done)

    def buffer_size(self, uid):
        return len(self.get_user_buffer(uid))

    def check_plateau(self):
        n = len(self._rwd_hist)
        if n < PLATEAU_MIN:
            return {"plateau": False, "reason": f"{n}/{PLATEAU_MIN} eps", "n_updates": n}
        recent   = self._rwd_hist[-PLATEAU_WINDOW:]
        variance = float(np.var(recent))
        xs       = np.arange(len(recent), dtype=np.float32)
        slope    = float(np.polyfit(xs, np.cumsum(recent), 1)[0])
        si       = self._succ_hist[-PLATEAU_WINDOW:]
        succ_imp = float(si[-1] - si[0]) if len(si) >= PLATEAU_WINDOW else 1.0
        plateau  = (variance < PLATEAU_VAR and abs(slope) < PLATEAU_SLOPE
                    and abs(succ_imp) < 0.03)
        return {"plateau": plateau, "reward_variance": round(variance, 5),
                "cumul_slope": round(slope, 5), "n_updates": n,
                "moving_avg_reward": round(float(np.mean(recent)), 4)}

    def freeze(self):
        if self.is_frozen:
            return {"status": "already_frozen"}
        self._freeze_networks()
        self.is_frozen   = True
        self.phase       = "frozen"
        self.freeze_step = self._update_count
        path = os.path.join(CKPT_DIR, f"{self.name}_frozen.pt")
        torch.save(self._get_state_dict(), path)
        print(f"[{self.name}] FROZEN at step {self._update_count}")
        return {"status": "frozen", "step": self._update_count}

    def unfreeze(self):
        self._unfreeze_networks()
        self.is_frozen = False
        self.phase     = "training"

    def _track(self, ep_reward, success, extra):
        self._update_count += 1
        self._rwd_hist.append(ep_reward)
        self._cumul.append((self._cumul[-1] if self._cumul else 0) + ep_reward)
        self._succ_hist.append(1.0 if success else 0.0)
        p = self.check_plateau()
        entry = {"step": self._update_count, "episode_reward": ep_reward,
                 "cumul_reward": self._cumul[-1],
                 "moving_avg_reward": float(np.mean(self._rwd_hist[-PLATEAU_WINDOW:])),
                 "success_rate": float(np.mean(self._succ_hist[-PLATEAU_WINDOW:])),
                 **p, **extra}
        self.training_log.append(entry)
        if p["plateau"] and not self.is_frozen:
            self.freeze()
            entry["auto_frozen"] = True
        return entry

    def get_training_summary(self):
        if not self.training_log: return {"has_training": False}
        n   = len(self.training_log)
        win = min(PLATEAU_WINDOW, n)
        last = self.training_log[-win:]
        return {
            "has_training": True,
            "total_updates": n,
            "moving_avg_reward": round(float(np.mean([e.get("episode_reward",0) for e in last])), 4),
            "cumul_reward": round(self._cumul[-1] if self._cumul else 0, 4),
            "success_rate": round(float(np.mean([e.get("success_rate",0) for e in last])), 4),
            "reward_variance": round(float(np.var([e.get("episode_reward",0) for e in last])), 4),
            "phase": self.phase,
            "is_frozen": self.is_frozen,
            "plateau_check": self.check_plateau(),
        }

    def get_eval_summary(self):
        if not self.eval_log: return {"has_eval": False}
        return {
            "has_eval":       True,
            "n_episodes":     len(self.eval_log),
            "success_rate":   round(float(np.mean([e.get("success",0)     for e in self.eval_log])), 4),
            "avg_reward":     round(float(np.mean([e.get("reward",0)      for e in self.eval_log])), 4),
            "avg_distance":   round(float(np.mean([e.get("distance",1)    for e in self.eval_log])), 4),
            "precision_at_k": round(float(np.mean([e.get("precision_k",0) for e in self.eval_log])), 4),
            "ndcg_at_k":      round(float(np.mean([e.get("ndcg_k",0)      for e in self.eval_log])), 4),
            "diversity":      round(float(np.mean([e.get("diversity",0)    for e in self.eval_log])), 4),
        }

    def log_eval_episode(self, ep): self.eval_log.append(ep)


# ══════════════════════════════════════════════════════════════════
# DQN
# ══════════════════════════════════════════════════════════════════

# 3 bins per dim → 3^5 = 243 discrete actions
_BINS   = [0.17, 0.50, 0.83]
_ACTS   = list(itertools.product(_BINS, repeat=ACTION_DIM))  # 243 tuples
N_ACTS  = len(_ACTS)
_ACT_T  = torch.tensor(np.array(_ACTS), dtype=torch.float32)


class _QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 256), nn.ReLU(),
            nn.Linear(256, 256),       nn.ReLU(),
            nn.Linear(256, N_ACTS),
        )
    def forward(self, x): return self.net(x)


class DQNAgent(BaseAgent):
    def __init__(self, batch_size=4, lr=1e-3, gamma=0.99, eps_start=1.0,
                 eps_end=0.05, eps_decay=200, target_update=50):
        self._init_tracking("DQN")
        self.device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q           = _QNet().to(self.device)
        self.q_target    = _QNet().to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt         = optim.Adam(self.q.parameters(), lr=lr)
        self.batch_size  = batch_size
        self.gamma       = gamma
        self.eps_start   = eps_start
        self.eps_end     = eps_end
        self.eps_decay   = eps_decay
        self.target_update = target_update
        self._step_eps   = 0

    @property
    def eps(self):
        if self.is_frozen: return 0.0
        return self.eps_end + (self.eps_start - self.eps_end) * \
               math.exp(-self._step_eps / self.eps_decay)

    def select_action(self, state, deterministic=False):
        self._step_eps += 1
        if not deterministic and not self.is_frozen and random.random() < self.eps:
            idx = random.randrange(N_ACTS)
        else:
            st = torch.tensor(np.array(state, dtype=np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                idx = int(self.q(st).argmax(dim=1).item())
        return np.array(_ACTS[idx], dtype=np.float32)

    def store_transition(self, uid, s, a, r, s2, done=False):
        if self.is_frozen: return
        # Convert continuous action back to nearest discrete index
        dists = np.linalg.norm(np.array(_ACTS) - np.array(a), axis=1)
        idx   = int(np.argmin(dists))
        a_idx = np.array([idx], dtype=np.float32)
        self.get_user_buffer(uid).push(s, a_idx, r, s2, done)

    def update(self, uid, gradient_steps=10, episode_reward=0.0, success=False):
        if self.is_frozen:
            return {"updated": False, "reason": "frozen"}
        buf = self.get_user_buffer(uid)
        if len(buf) < self.batch_size:
            return {"updated": False, "reason": f"need {self.batch_size}, have {len(buf)}"}
        last = {}
        for _ in range(gradient_steps):
            states, actions, rewards, next_states, dones = buf.sample(self.batch_size)
            states, next_states = states.to(self.device), next_states.to(self.device)
            rewards, dones      = rewards.to(self.device), dones.to(self.device)
            idx = actions[:, 0].long().to(self.device)

            q_vals = self.q(states).gather(1, idx.unsqueeze(1))
            with torch.no_grad():
                max_next = self.q_target(next_states).max(dim=1)[0].unsqueeze(1)
                target   = rewards + self.gamma * (1 - dones) * max_next
            loss = nn.MSELoss()(q_vals, target)
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            last = {"updated": True, "q_loss": float(loss.item()), "eps": round(self.eps, 3)}

        if self._update_count % self.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())

        return self._track(episode_reward, success, last)

    def _freeze_networks(self):
        for p in self.q.parameters(): p.requires_grad_(False)

    def _unfreeze_networks(self):
        for p in self.q.parameters(): p.requires_grad_(True)

    def _get_state_dict(self):
        return {"q": self.q.state_dict(), "q_target": self.q_target.state_dict()}

    def get_hyperparams(self):
        return {"agent": "DQN", "batch_size": self.batch_size, "gamma": self.gamma,
                "n_actions": N_ACTS, "eps": round(self.eps, 3),
                "phase": self.phase, "is_frozen": self.is_frozen}


# ══════════════════════════════════════════════════════════════════
# DDPG
# ══════════════════════════════════════════════════════════════════

class _DDPGActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 256), nn.ReLU(),
            nn.Linear(256, 256),       nn.ReLU(),
            nn.Linear(256, ACTION_DIM), nn.Sigmoid(),
        )
    def forward(self, x): return self.net(x)


class _DDPGCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM + ACTION_DIM, 256), nn.ReLU(),
            nn.Linear(256, 256),                    nn.ReLU(),
            nn.Linear(256, 1),
        )
    def forward(self, s, a): return self.net(torch.cat([s, a], dim=1))


class OUNoise:
    def __init__(self, size, mu=0.0, theta=0.15, sigma=0.2):
        self.size, self.mu, self.theta, self.sigma = size, mu, theta, sigma
        self.reset()
    def reset(self): self.state = np.ones(self.size) * self.mu
    def sample(self):
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.size)
        self.state += dx
        return self.state.copy()


class DDPGAgent(BaseAgent):
    def __init__(self, batch_size=4, lr_a=1e-4, lr_c=1e-3, gamma=0.99, tau=0.005):
        self._init_tracking("DDPG")
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor      = _DDPGActor().to(self.device)
        self.actor_t    = _DDPGActor().to(self.device)
        self.critic     = _DDPGCritic().to(self.device)
        self.critic_t   = _DDPGCritic().to(self.device)
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.a_opt      = optim.Adam(self.actor.parameters(),  lr=lr_a)
        self.c_opt      = optim.Adam(self.critic.parameters(), lr=lr_c)
        self.batch_size = batch_size
        self.gamma      = gamma
        self.tau        = tau
        self.noise      = OUNoise(ACTION_DIM)

    def select_action(self, state, deterministic=False):
        st = torch.tensor(np.array(state, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            a = self.actor(st).cpu().numpy()[0]
        if not deterministic and not self.is_frozen:
            a = np.clip(a + self.noise.sample() * 0.1, 0, 1)
        return a.astype(np.float32)

    def update(self, uid, gradient_steps=10, episode_reward=0.0, success=False):
        if self.is_frozen: return {"updated": False, "reason": "frozen"}
        buf = self.get_user_buffer(uid)
        if len(buf) < self.batch_size:
            return {"updated": False, "reason": f"need {self.batch_size}"}
        last = {}
        for _ in range(gradient_steps):
            s, a, r, s2, d = buf.sample(self.batch_size)
            s, a, r, s2, d = s.to(self.device), a.to(self.device), r.to(self.device), \
                              s2.to(self.device), d.to(self.device)
            with torch.no_grad():
                a2  = self.actor_t(s2)
                y   = r + self.gamma * (1 - d) * self.critic_t(s2, a2)
            c_loss = nn.MSELoss()(self.critic(s, a), y)
            self.c_opt.zero_grad(); c_loss.backward(); self.c_opt.step()

            a_loss = -self.critic(s, self.actor(s)).mean()
            self.a_opt.zero_grad(); a_loss.backward(); self.a_opt.step()

            for src, tgt in [(self.actor, self.actor_t), (self.critic, self.critic_t)]:
                for sp, tp in zip(src.parameters(), tgt.parameters()):
                    tp.data.copy_(self.tau * sp.data + (1 - self.tau) * tp.data)
            last = {"updated": True, "critic_loss": float(c_loss.item()),
                    "actor_loss": float(a_loss.item())}
        self.noise.reset()
        return self._track(episode_reward, success, last)

    def _freeze_networks(self):
        for p in list(self.actor.parameters()) + list(self.critic.parameters()):
            p.requires_grad_(False)

    def _unfreeze_networks(self):
        for p in list(self.actor.parameters()) + list(self.critic.parameters()):
            p.requires_grad_(True)

    def _get_state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def get_hyperparams(self):
        return {"agent": "DDPG", "batch_size": self.batch_size,
                "gamma": self.gamma, "tau": self.tau,
                "phase": self.phase, "is_frozen": self.is_frozen}


# ══════════════════════════════════════════════════════════════════
# PPO
# ══════════════════════════════════════════════════════════════════

class _PPOActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 256), nn.Tanh(),
            nn.Linear(256, 256),       nn.Tanh(),
        )
        self.mean    = nn.Linear(256, ACTION_DIM)
        self.log_std = nn.Parameter(torch.zeros(ACTION_DIM))

    def forward(self, x):
        h    = self.net(x)
        mean = torch.sigmoid(self.mean(h))
        std  = self.log_std.exp().expand_as(mean)
        return mean, std

    def get_action(self, x, deterministic=False):
        mean, std = self.forward(x)
        if deterministic:
            return mean, None, None
        dist     = torch.distributions.Normal(mean, std)
        action   = dist.sample().clamp(0, 1)
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        return action, log_prob, dist.entropy().sum(dim=-1, keepdim=True)


class _PPOCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 256), nn.Tanh(),
            nn.Linear(256, 256),       nn.Tanh(),
            nn.Linear(256, 1),
        )
    def forward(self, x): return self.net(x)


class PPOAgent(BaseAgent):
    def __init__(self, batch_size=4, lr=3e-4, gamma=0.99, clip=0.2,
                 entropy_coef=0.01, vf_coef=0.5, epochs=4):
        self._init_tracking("PPO")
        self.device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor        = _PPOActor().to(self.device)
        self.critic       = _PPOCritic().to(self.device)
        self.opt          = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
        self.batch_size   = batch_size
        self.gamma        = gamma
        self.clip         = clip
        self.entropy_coef = entropy_coef
        self.vf_coef      = vf_coef
        self.epochs       = epochs
        # On-policy rollout buffer (cleared each update)
        self._rollout: list = []

    def select_action(self, state, deterministic=False):
        st = torch.tensor(np.array(state, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, log_prob, _ = self.actor.get_action(st, deterministic or self.is_frozen)
        a = action.cpu().numpy()[0]
        lp = float(log_prob.item()) if log_prob is not None else 0.0
        self._last_log_prob = lp
        return a.astype(np.float32)

    def store_transition(self, uid, s, a, r, s2, done=False):
        if self.is_frozen: return
        self._rollout.append((s, a, r, s2, done, getattr(self, "_last_log_prob", 0.0)))

    def buffer_size(self, uid): return len(self._rollout)

    def update(self, uid, gradient_steps=4, episode_reward=0.0, success=False):
        if self.is_frozen: return {"updated": False, "reason": "frozen"}
        if len(self._rollout) < self.batch_size:
            return {"updated": False, "reason": f"need {self.batch_size}"}

        # Unpack rollout
        states, actions, rewards, next_states, dones, old_lps = zip(*self._rollout)
        states      = torch.tensor(np.array(states),      dtype=torch.float32).to(self.device)
        actions     = torch.tensor(np.array(actions),     dtype=torch.float32).to(self.device)
        rewards_t   = torch.tensor(np.array(rewards),     dtype=torch.float32).to(self.device).unsqueeze(1)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(self.device)
        dones_t     = torch.tensor(np.array(dones),       dtype=torch.float32).to(self.device).unsqueeze(1)
        old_lps_t   = torch.tensor(np.array(old_lps),     dtype=torch.float32).to(self.device).unsqueeze(1)

        # Compute returns (simple 1-step TD)
        with torch.no_grad():
            values      = self.critic(states)
            next_values = self.critic(next_states)
            returns     = rewards_t + self.gamma * (1 - dones_t) * next_values
            advantages  = (returns - values)
            advantages  = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        last = {}
        for _ in range(self.epochs):
            mean, std = self.actor.forward(states)
            dist      = torch.distributions.Normal(mean, std)
            new_lps   = dist.log_prob(actions.clamp(0, 1)).sum(dim=-1, keepdim=True)
            entropy   = dist.entropy().sum(dim=-1, keepdim=True)

            ratio     = (new_lps - old_lps_t).exp()
            surr1     = ratio * advantages
            surr2     = ratio.clamp(1 - self.clip, 1 + self.clip) * advantages
            actor_loss  = -torch.min(surr1, surr2).mean()
            critic_loss = nn.MSELoss()(self.critic(states), returns)
            loss        = actor_loss + self.vf_coef * critic_loss - self.entropy_coef * entropy.mean()

            self.opt.zero_grad(); loss.backward(); self.opt.step()
            last = {"updated": True, "actor_loss": float(actor_loss.item()),
                    "critic_loss": float(critic_loss.item()),
                    "entropy": float(entropy.mean().item())}

        self._rollout.clear()
        return self._track(episode_reward, success, last)

    def _freeze_networks(self):
        for p in list(self.actor.parameters()) + list(self.critic.parameters()):
            p.requires_grad_(False)

    def _unfreeze_networks(self):
        for p in list(self.actor.parameters()) + list(self.critic.parameters()):
            p.requires_grad_(True)

    def _get_state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def get_hyperparams(self):
        return {"agent": "PPO", "batch_size": self.batch_size, "gamma": self.gamma,
                "clip": self.clip, "entropy_coef": self.entropy_coef,
                "phase": self.phase, "is_frozen": self.is_frozen}
