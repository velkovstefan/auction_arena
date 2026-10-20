
import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.bidding_config import CATEGORIES, CATEGORY_IDX, ACTIONS, NUM_ACTIONS, action_to_bid
import numpy as np
import random
import torch.nn.functional as F
from collections import deque

NUM_NUMERIC_FEATURES = 6
NUM_CAT = len(CATEGORIES) + 1
INPUT_DIM =  NUM_CAT + NUM_NUMERIC_FEATURES 

class DQNBidder:
    def __init__(self, name: str, budget: int, min_markup_pct: float = 0.1,
                gamma: float = 0.9, epsilon: float = 1.0, lr: float = 1e-3,
                batch_size: int = 64, buffer_size: int = 50000, target_update: int = 200):
        self.name = name
        self.model_name = 'dqn'
        self.initial_budget = budget
        self.budget = budget
        self.min_markup_pct = min_markup_pct
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.target_update = target_update

        self.device = torch.device("cpu")
        self.num_actions = NUM_ACTIONS
        self.model = DQN(input_dim=INPUT_DIM, num_actions=NUM_ACTIONS).to(self.device)
        self.target_model = DQN(input_dim=INPUT_DIM, num_actions=NUM_ACTIONS).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.steps = 0

        # per-episode bookkeeping (same as QLearningBidder)
        self.profit = 0
        self.items_won = []
        self.withdraw = False
        self.explore_mode = True
        self._cur_trajectory = []

        self.recent_losses = deque(maxlen=500)   # last 500 updates
        self.recent_q = deque(maxlen=500)        # mean predicted Q per update

    # ---------------- state ----------------
    def get_features(self, item, highest_bid: int):
        # builds the 17-number vector
        cat_vec = [0.0] * NUM_CAT
        idx = CATEGORY_IDX.get(item.category, len(CATEGORIES))
        cat_vec[idx] = 1.0

        bid_ratio = min(highest_bid / item.price, 3.0) if highest_bid > 0 else 0.0

        numeric = [
            item.condition,
            item.rarity,
            item.brand_tier / 2.0,
            item.price / self.initial_budget,
            bid_ratio,
            self.budget / self.initial_budget,
        ]

        return cat_vec + numeric
    # ---------------- acting ----------------
    def choose_action(self, features, explore: bool = True) -> int:
        if explore and random.random() < self.epsilon:
            return random.randrange(self.num_actions)

        x = torch.tensor(features, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(x)
        return int(q_values.argmax(dim=1).item())
    
    def act(self, item, highest_bid: int, explore: bool = True):
        self.explore_mode = explore

        features = self.get_features(item, highest_bid)
        action = self.choose_action(features, explore=explore)

        action, bid_price = action_to_bid(
            action= action, item= item, highest_bid=highest_bid, budget=self.budget, min_markup_pct=self.min_markup_pct
        );
        self._cur_trajectory.append((features, action))
        return bid_price

    # ---------------- learning ----------------
    def learn(self):           # <- the train function goes here
        if len(self.buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_model(next_states).max(dim=1).values
            target = rewards + self.gamma * next_q * (1 - dones)
        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.optimizer.step()

        self.recent_losses.append(loss.item())
        self.recent_q.append(q.mean().item())

        self.steps += 1
        if self.steps % self.target_update == 0:
            self.target_model.load_state_dict(self.model.state_dict())


    def finish_item(self, won, item=None, winning_bid=None):
        # pushes transitions to the buffer, then calls self.learn()
        traj = self._cur_trajectory
        if not traj:
            return

        terminal_reward = 0
        if won and item is not None and winning_bid is not None:
            terminal_reward = (item.true_value - winning_bid)
            self.profit += terminal_reward
            self.items_won.append((item, winning_bid))
            self.budget -= winning_bid

        for i in range(len(traj) - 1):
            s, a = traj[i]
            s_next, _ = traj[i + 1]
            self.buffer.push(s, a, 0.0, s_next, 0.0)

        s_last, a_last = traj[-1]
        self.buffer.push(s_last, a_last, terminal_reward / 1000.0, s_last, 1.0)

        if self.explore_mode:
            self.learn()

        self._cur_trajectory = []


    def reset_episode(self):
        self.budget = self.initial_budget
        self._cur_trajectory = []
        self.profit = 0
        self.withdraw = False
        self.items_won = []

    # ---------------- persistence ----------------
    def save(self, episode, out_dir='.'):
       os.makedirs(out_dir, exist_ok=True)
       torch.save(self.model.state_dict(), os.path.join(out_dir, f'dqn_{self.name}_{episode}.pt'))

    def load(self, episode):
      self.model.load_state_dict(torch.load(f'dqn_{self.name}_{episode}.pt', map_location=self.device))
      self.target_model.load_state_dict(self.model.state_dict())

    # ---------------- stats ----------------
    def training_stats(self):
        if not self.recent_losses:
            return None
        return {
            'loss': sum(self.recent_losses) / len(self.recent_losses),
            'q': sum(self.recent_q) / len(self.recent_q),
            'updates': self.steps,
        }



class DQN(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, num_actions=NUM_ACTIONS):
        super().__init__()
        self.linear_nn = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions),
        )
    def forward(self, x):
        logits = self.linear_nn(x)
        return logits

class ReplayBuffer():
    def __init__(self, buffer_size: int = 50000):
        self.initial_value = 0
        self.memory  = deque(maxlen=buffer_size)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return [
            torch.tensor(states, dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(next_states, dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        ]

    def __len__(self):
        return len(self.memory)