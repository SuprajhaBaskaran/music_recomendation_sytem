import os
import random
import pickle
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


STATE_DIM = 10
ACTION_DIM = 5


class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.array(state, dtype=np.float32),
            np.array(action, dtype=np.float32),
            float(reward),
            np.array(next_state, dtype=np.float32),
            float(done),
        ))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(np.array(actions), dtype=torch.float32),
            torch.tensor(np.array(rewards), dtype=torch.float32).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(np.array(dones), dtype=torch.float32).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buffer)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        self.mean = nn.Linear(128, ACTION_DIM)
        self.log_std = nn.Linear(128, ACTION_DIM)

    def forward(self, state):
        x = self.net(state)
        mean = self.mean(x)
        log_std = torch.clamp(self.log_std(x), -20, 2)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()

        normal = torch.distributions.Normal(mean, std)
        z = normal.rsample()

        tanh_z = torch.tanh(z)
        action = (tanh_z + 1.0) / 2.0

        log_prob = normal.log_prob(z) - torch.log(
            1 - tanh_z.pow(2) + 1e-6
        )
        log_prob = log_prob.sum(dim=1, keepdim=True)

        return action, log_prob

    def deterministic(self, state):
        mean, _ = self.forward(state)
        action = (torch.tanh(mean) + 1.0) / 2.0
        return action


class Critic(nn.Module):
    def __init__(self):
        super().__init__()

        self.q = nn.Sequential(
            nn.Linear(STATE_DIM + ACTION_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, state, action):
        return self.q(torch.cat([state, action], dim=1))


class SACAgent:
    def __init__(
        self,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        lr=3e-4,
        batch_size=16,
        model_dir="sac_checkpoints",
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.actor = Actor().to(self.device)

        self.q1 = Critic().to(self.device)
        self.q2 = Critic().to(self.device)

        self.q1_target = Critic().to(self.device)
        self.q2_target = Critic().to(self.device)

        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.q1_opt = optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_opt = optim.Adam(self.q2.parameters(), lr=lr)

        self.replay = ReplayBuffer()

        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.batch_size = batch_size
        self.model_dir = model_dir

        os.makedirs(model_dir, exist_ok=True)

        self.load()

    def select_action(self, state, deterministic=False):
        state_t = torch.tensor(
            np.array(state, dtype=np.float32)
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if deterministic:
                action = self.actor.deterministic(state_t)
            else:
                action, _ = self.actor.sample(state_t)

        return action.cpu().numpy()[0].clip(0, 1)

    def store_transition(self, state, action, reward, next_state, done=False):
        self.replay.push(state, action, reward, next_state, done)

    def update(self, gradient_steps=10):
        if len(self.replay) < self.batch_size:
            return {
                "updated": False,
                "reason": f"Need {self.batch_size} transitions, have {len(self.replay)}",
            }

        last = {}

        for _ in range(gradient_steps):
            states, actions, rewards, next_states, dones = self.replay.sample(
                self.batch_size
            )

            states = states.to(self.device)
            actions = actions.to(self.device)
            rewards = rewards.to(self.device)
            next_states = next_states.to(self.device)
            dones = dones.to(self.device)

            with torch.no_grad():
                next_actions, next_log_probs = self.actor.sample(next_states)

                target_q1 = self.q1_target(next_states, next_actions)
                target_q2 = self.q2_target(next_states, next_actions)

                target_q = torch.min(target_q1, target_q2) - (
                    self.alpha * next_log_probs
                )

                y = rewards + self.gamma * (1 - dones) * target_q

            q1_loss = nn.MSELoss()(self.q1(states, actions), y)
            q2_loss = nn.MSELoss()(self.q2(states, actions), y)

            self.q1_opt.zero_grad()
            q1_loss.backward()
            self.q1_opt.step()

            self.q2_opt.zero_grad()
            q2_loss.backward()
            self.q2_opt.step()

            new_actions, log_probs = self.actor.sample(states)

            q1_new = self.q1(states, new_actions)
            q2_new = self.q2(states, new_actions)
            q_new = torch.min(q1_new, q2_new)

            actor_loss = (self.alpha * log_probs - q_new).mean()

            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            self.soft_update(self.q1, self.q1_target)
            self.soft_update(self.q2, self.q2_target)

            last = {
                "updated": True,
                "q1_loss": float(q1_loss.item()),
                "q2_loss": float(q2_loss.item()),
                "actor_loss": float(actor_loss.item()),
                "buffer_size": len(self.replay),
            }

        self.save()
        return last

    def soft_update(self, source, target):
        for src, tgt in zip(source.parameters(), target.parameters()):
            tgt.data.copy_(
                self.tau * src.data + (1.0 - self.tau) * tgt.data
            )

    def save(self):
        torch.save(
            self.actor.state_dict(),
            os.path.join(self.model_dir, "actor.pt"),
        )
        torch.save(
            self.q1.state_dict(),
            os.path.join(self.model_dir, "q1.pt"),
        )
        torch.save(
            self.q2.state_dict(),
            os.path.join(self.model_dir, "q2.pt"),
        )
        torch.save(
            self.q1_target.state_dict(),
            os.path.join(self.model_dir, "q1_target.pt"),
        )
        torch.save(
            self.q2_target.state_dict(),
            os.path.join(self.model_dir, "q2_target.pt"),
        )

        with open(os.path.join(self.model_dir, "replay.pkl"), "wb") as f:
            pickle.dump(list(self.replay.buffer), f)

    def load(self):
        try:
            actor_path = os.path.join(self.model_dir, "actor.pt")
            q1_path = os.path.join(self.model_dir, "q1.pt")
            q2_path = os.path.join(self.model_dir, "q2.pt")
            q1_target_path = os.path.join(self.model_dir, "q1_target.pt")
            q2_target_path = os.path.join(self.model_dir, "q2_target.pt")

            if not os.path.exists(actor_path):
                return

            self.actor.load_state_dict(
                torch.load(actor_path, map_location=self.device)
            )
            self.q1.load_state_dict(
                torch.load(q1_path, map_location=self.device)
            )
            self.q2.load_state_dict(
                torch.load(q2_path, map_location=self.device)
            )
            self.q1_target.load_state_dict(
                torch.load(q1_target_path, map_location=self.device)
            )
            self.q2_target.load_state_dict(
                torch.load(q2_target_path, map_location=self.device)
            )

            replay_path = os.path.join(self.model_dir, "replay.pkl")

            if os.path.exists(replay_path):
                with open(replay_path, "rb") as f:
                    items = pickle.load(f)

                self.replay.buffer.clear()

                for item in items:
                    self.replay.buffer.append(item)

        except Exception as e:
            print("Warning: SAC checkpoint could not be loaded:", e)