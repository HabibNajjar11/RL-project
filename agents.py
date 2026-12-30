"""Agents, agent-state wrappers and model factories.

Agent states for the partially observed setting E3, selected by the run label:
  (default)  the plain observation
  '-hist'    the last 7 observations stacked
  '-trace'   the observation plus a decaying trace of past doses and the change in the blood count
  '-drug'    ablation: the observation plus the true drug level
  '-ident'   ablation: the observation plus the true patient parameters
"""
import json
import os
import re

import gymnasium as gym
import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from gymnasium.wrappers import FrameStackObservation
from stable_baselines3 import A2C, DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from chemo_env import make_chemo_env
from experiments import HIST

NETS = {"small": [64, 64], "medium": [128, 128]}


# ---------------------------------------------------------------- Double DQN
class DDQN(DQN):
    """Double DQN. Identical to SB3's DQN except for the bootstrap target:

        DQN : y = r + gamma * max_a Q_target(s', a)
        DDQN: y = r + gamma * Q_target(s', argmax_a Q_online(s', a))

    Selecting the action with one network and evaluating it with another reduces
    maximisation bias (van Hasselt et al. 2016).
    """

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            with th.no_grad():
                best_next = self.q_net(data.next_observations).argmax(dim=1, keepdim=True)
                next_q = th.gather(self.q_net_target(data.next_observations), 1, best_next)
                target = data.rewards + (1 - data.dones) * self.gamma * next_q
            current = th.gather(self.q_net(data.observations), 1, data.actions.long())
            loss = F.smooth_l1_loss(current, target)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


# ---------------------------------------------------------------- agent-state update
class DoseTraceState(gym.ObservationWrapper):
    """Appends two hand-designed features to the partial observation:
      z_t  = lam * z_{t-1} + dose_{t-1}   decaying trace of past doses (normalized by max dose);
             with lam = 0.6 ~ exp(-drug elimination rate), z tracks the hidden drug level
      dN_t = (N_t - N_{t-1}) * 10         change of the measured blood count since yesterday
    """

    def __init__(self, env, lam=0.6):
        super().__init__(env)
        self.lam = lam
        low = np.concatenate([env.observation_space.low, [0.0, -1.0]]).astype(np.float32)
        high = np.concatenate([env.observation_space.high, [3.0, 1.0]]).astype(np.float32)
        self.observation_space = spaces.Box(low=low, high=high)

    def reset(self, **kw):
        self.z, self.prev_N = 0.0, None
        return super().reset(**kw)

    def observation(self, obs):
        base = self.env.unwrapped
        self.z = self.lam * self.z + base.prev_dose / base.doses.max() if base.t > 0 else 0.0
        dN = 0.0 if self.prev_N is None else 10.0 * (obs[1] - self.prev_N)
        self.prev_N = obs[1]
        return np.concatenate([obs, [self.z, np.clip(dN, -1, 1)]]).astype(np.float32)


class TrueDrugState(gym.ObservationWrapper):
    """Ablation: the observation plus the true drug level C."""

    def __init__(self, env):
        super().__init__(env)
        low = np.concatenate([env.observation_space.low, [0.0]]).astype(np.float32)
        high = np.concatenate([env.observation_space.high, [5.0]]).astype(np.float32)
        self.observation_space = spaces.Box(low=low, high=high)

    def observation(self, obs):
        return np.concatenate([obs, [self.env.unwrapped.state[2]]]).astype(np.float32)


class TrueParamsState(gym.ObservationWrapper):
    """Ablation: the observation plus the patient's true parameters, relative to nominal."""

    KEYS = ("r_T", "r_N", "a_T", "a_N")

    def __init__(self, env):
        super().__init__(env)
        low = np.concatenate([env.observation_space.low, [0.5] * 4]).astype(np.float32)
        high = np.concatenate([env.observation_space.high, [1.5] * 4]).astype(np.float32)
        self.observation_space = spaces.Box(low=low, high=high)

    def observation(self, obs):
        base = self.env.unwrapped
        ratios = [base.p[k] / base.base_params[k] for k in self.KEYS]
        return np.concatenate([obs, ratios]).astype(np.float32)


def state_wrapper(label):
    """Agent-state wrapper for a run label, or None for the plain observation."""
    if "hist" in label:
        return lambda e: FrameStackObservation(e, stack_size=HIST)
    if "trace" in label:
        return DoseTraceState
    if "drug" in label:
        return TrueDrugState
    if "ident" in label:
        return TrueParamsState
    return None


# ---------------------------------------------------------------- factories
CLASSES = {"A2C": A2C, "DQN": DQN, "DDQN": DDQN}

DEFAULTS = {
    "A2C": dict(learning_rate=7e-4, n_steps=8, gamma=0.99, ent_coef=0.01,
                gae_lambda=1.0, net="small"),
    "DQN": dict(learning_rate=5e-4, batch_size=128, gamma=0.99,
                exploration_fraction=0.3, exploration_final_eps=0.02,
                target_update_interval=1000, train_freq=4, net="small"),
    "REINFORCE": dict(learning_rate=1e-3, gamma=0.99, batch_episodes=16, net="small"),
}
DEFAULTS["DDQN"] = dict(DEFAULTS["DQN"])


def algo_of(label):
    """Map a run label (e.g. 'A2C-hist', 'A2C-default') to its algorithm."""
    for algo in ("REINFORCE", "DDQN", "A2C", "DQN"):
        if label.startswith(algo):
            return algo
    raise ValueError(label)


def load_config(algo, path=None):
    cfg = dict(DEFAULTS[algo])
    if path:
        with open(path) as f:
            cfg.update(json.load(f))
    return cfg


def make_env(env_kwargs, label=""):
    """A single (evaluation) env with the agent-state construction of `label`."""
    env = make_chemo_env(**env_kwargs)
    w = state_wrapper(label)
    return w(env) if w else env


def make_model(algo, cfg, seed, env_kwargs, monitor_dir=None, label=""):
    """Build an untrained agent. `label` selects the agent state."""
    cfg = dict(cfg)
    if algo == "REINFORCE":
        from reinforce import Reinforce
        return Reinforce(env_kwargs, cfg, seed=seed, monitor_dir=monitor_dir, label=label)
    net = NETS[cfg.pop("net")]
    wrapper = state_wrapper(label)
    common = dict(seed=seed, verbose=0, device="cpu", policy_kwargs=dict(net_arch=net))
    if algo == "A2C":
        env = make_vec_env(make_chemo_env, n_envs=8, seed=seed, env_kwargs=env_kwargs,
                           monitor_dir=monitor_dir, wrapper_class=wrapper)
        return A2C("MlpPolicy", env, **common, **cfg)
    env = make_chemo_env(**env_kwargs)
    env = Monitor(env, monitor_dir) if monitor_dir else env
    env = wrapper(env) if wrapper else env
    env.reset(seed=seed)
    return CLASSES[algo]("MlpPolicy", env, buffer_size=100_000, learning_starts=5_000, **common, **cfg)


def load_model(path):
    """Load any saved agent; the class is inferred from the file name."""
    if path.endswith(".npz"):
        from tabular import TabularAgent
        return TabularAgent.load(path)
    label = re.match(r"(.+)_s\d+\.", os.path.basename(path)).group(1)
    algo = algo_of(label)
    if algo == "REINFORCE":
        from reinforce import Reinforce
        return Reinforce.load(path)
    return CLASSES[algo].load(path, device="cpu")
