import os
import random
from collections import deque

import torch
import torch.nn.functional as F
from torch import nn

from src.bidding_config import CATEGORIES, CATEGORY_IDX, ACTIONS, NUM_ACTIONS, action_to_bid
from .item_base import Item
# ---------------- constants ----------------
REWARD_SCALE = 100.0   # set from measure_scale.py (typical |profit| should map to ~1)
REWARD_CLIP = 5.0      # clip scaled rewards to [-5, 5]

# NUM_NUMERIC_FEATURES = 8   # condition, rarity, brand, price, true_value, value/price, bid_ratio, budget_ratio
# NUM_NUMERIC_FEATURES = 7   # condition, rarity, brand, price, true_value, value/price, bid_ratio, budget_ratio
NUM_NUMERIC_FEATURES = 6   # condition, rarity, brand, price, true_value, value/price, bid_ratio, budget_ratio
NUM_CAT = len(CATEGORIES) + 1
INPUT_DIM = NUM_CAT + NUM_NUMERIC_FEATURES


class DQNBidder:
    def __init__(self, name: str, budget: int, min_markup_pct: float = 0.1,
                 gamma: float = 0.9, epsilon: float = 1.0, lr: float = 1e-4,
                 batch_size: int = 64, buffer_size: int = 50000,
                 tau: float = 0.005, learn_start: int = 1000,
                 updates_per_item: int = 1, budget_cost: float = 0.5):
        self.name = name
        self.model_name = 'dqn'
        self.initial_budget = budget
        self.budget = budget
        self.min_markup_pct = min_markup_pct
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.tau = tau
        self.learn_start = max(learn_start, batch_size)
        self.updates_per_item = updates_per_item
        self.budget_cost = budget_cost   # shadow price of budget used in the learning reward only

        self.device = torch.device("cpu")
        self.num_actions = NUM_ACTIONS
        self.model = DQN(input_dim=INPUT_DIM, num_actions=NUM_ACTIONS).to(self.device)
        self.target_model = DQN(input_dim=INPUT_DIM, num_actions=NUM_ACTIONS).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.steps = 0

        # per-episode bookkeeping
        self.profit = 0
        self.items_won = []
        self.withdraw = False
        self.explore_mode = True
        self._cur_trajectory = []

        self.recent_losses = deque(maxlen=500)
        self.recent_q = deque(maxlen=500)

    # ---------------- state ----------------
    def get_features(self, item, highest_bid: int):
        cat_vec = [0.0] * NUM_CAT
        idx = CATEGORY_IDX.get(item.category, len(CATEGORIES))
        cat_vec[idx] = 1.0

        bid_ratio = min(highest_bid / item.price, 3.0) if highest_bid > 0 else 0.0
        value_ratio = min(item.true_value / item.price, 3.0)

        numeric = [
            item.condition,
            item.rarity,
            item.brand_tier / 2.0,
            item.price / self.initial_budget,
            # item.true_value / self.initial_budget,
            # value_ratio / 3.0,
            bid_ratio / 3.0,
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

    def act(self, item: Item, highest_bid: int, explore: bool = True):
        self.explore_mode = explore
        features = self.get_features(item, highest_bid)

        action = self.choose_action(features, explore=explore)
        action, bid_price = action_to_bid(
            action=action, item=item, highest_bid=highest_bid,
            budget=self.budget, min_markup_pct=self.min_markup_pct,
        )
        self._cur_trajectory.append((features, action))
        return bid_price

    # ---------------- learning ----------------
    def learn(self):
        if len(self.buffer) < self.learn_start:
            return

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: online net picks the action, target net evaluates it
            best_next = self.model(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_model(next_states).gather(1, best_next).squeeze(1)
            target = rewards + self.gamma * next_q * (1 - dones)

        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.optimizer.step()

        # soft target update
        with torch.no_grad():
            for tp, p in zip(self.target_model.parameters(), self.model.parameters()):
                tp.data.mul_(1 - self.tau).add_(self.tau * p.data)

        self.recent_losses.append(loss.item())
        self.recent_q.append(q.mean().item())
        self.steps += 1

    def finish_item(self, won, item=None, winning_bid=None):
        traj = self._cur_trajectory
        if not traj:
            return

        reward = 0.0   # what the network learns from (budget-aware)
        if won and item is not None and winning_bid is not None:
            profit = float(item.true_value - winning_bid)
            self.profit += profit                                # real profit, used for plots/eval
            reward = profit - self.budget_cost * winning_bid     # budget is scarce, so spending it has a cost
            self.items_won.append((item, winning_bid))
            self.budget -= winning_bid

        self._cur_trajectory = []

        # evaluation episodes never touch the replay buffer or the network
        if not self.explore_mode:
            return

        for i in range(len(traj) - 1):
            s, a = traj[i]
            s_next, _ = traj[i + 1]
            self.buffer.push(s, a, 0.0, s_next, 0.0)

        # each item is its own episode: the last transition is terminal (done=1),
        # so Q-values stay bounded by the reward scale and cannot feed back on themselves
        scaled = max(-REWARD_CLIP, min(REWARD_CLIP, reward / REWARD_SCALE))
        s_last, a_last = traj[-1]
        self.buffer.push(s_last, a_last, scaled, s_last, 1.0)

        for _ in range(self.updates_per_item):
            self.learn()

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

    def load(self, episode, out_dir='.'):
        path = os.path.join(out_dir, f'dqn_{self.name}_{episode}.pt')
        self.model.load_state_dict(torch.load(path, map_location=self.device))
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
        return self.linear_nn(x)


class ReplayBuffer:
    def __init__(self, buffer_size: int = 50000):
        self.memory = deque(maxlen=buffer_size)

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