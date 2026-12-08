"""REINFORCE with a learned state-value baseline (Lecture 9; Williams 1992).

Monte-Carlo policy gradient: after each batch of complete episodes,

    theta <- theta + alpha * mean_t [ (G_t - v_w(S_t)) * grad log pi_theta(A_t | S_t) ]
    w     <- w     - alpha * grad mean_t [ (G_t - v_w(S_t))^2 ]          (MC policy evaluation)

G_t is the full discounted return from step t (no bootstrapping), so the gradient is unbiased but
high-variance; the baseline v_w(S_t) reduces variance without adding bias because it does not
depend on the action. As in the lecture we drop the gamma^t factor in front of each term.
The actor-critic A2C replaces G_t with a bootstrapped n-step target, trading variance for bias.
"""
import numpy as np
import torch as th
from torch import nn

from agents import NETS, make_env


def mlp(n_in, hidden, n_out):
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, n_out))


class Reinforce:
    def __init__(self, env_kwargs, cfg, seed=0, monitor_dir=None, label=""):
        cfg = dict(cfg)
        self.cfg, self.env_kwargs, self.label = cfg, env_kwargs, label
        self.gamma = cfg["gamma"]
        self.batch_episodes = int(cfg["batch_episodes"])
        th.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.env = make_env(env_kwargs, label)
        n_obs = int(np.prod(self.env.observation_space.shape))
        n_act = self.env.action_space.n
        hidden = NETS[cfg["net"]]
        self.pi = mlp(n_obs, hidden, n_act)
        self.v = mlp(n_obs, hidden, 1)
        self.opt = th.optim.Adam(list(self.pi.parameters()) + list(self.v.parameters()),
                                 lr=cfg["learning_rate"])
        self.log_path = monitor_dir + ".csv" if monitor_dir else None

    def _flat(self, obs):
        return th.as_tensor(np.asarray(obs, dtype=np.float32).reshape(-1))

    def _episode(self):
        obs, _ = self.env.reset(seed=int(self.rng.integers(1_000_000)))
        S, A, R, done = [], [], [], False
        while not done:
            s = self._flat(obs)
            with th.no_grad():
                a = th.distributions.Categorical(logits=self.pi(s)).sample().item()
            obs, r, term, trunc, _ = self.env.step(a)
            S.append(s), A.append(a), R.append(r)
            done = term or trunc
        G, g = np.zeros(len(R), dtype=np.float32), 0.0
        for t in reversed(range(len(R))):  # discounted return-to-go
            g = R[t] + self.gamma * g
            G[t] = g
        return th.stack(S), th.as_tensor(A), th.as_tensor(G), float(sum(R))

    def learn(self, total_timesteps):
        steps, ep, log = 0, 0, []
        while steps < total_timesteps:
            batch = [self._episode() for _ in range(self.batch_episodes)]
            S = th.cat([b[0] for b in batch])
            A = th.cat([b[1] for b in batch])
            G = th.cat([b[2] for b in batch])
            v = self.v(S).squeeze(-1)
            adv = (G - v).detach()
            logp = th.distributions.Categorical(logits=self.pi(S)).log_prob(A)
            loss = -(adv * logp).mean() + 0.5 * ((G - v) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(self.pi.parameters()) + list(self.v.parameters()), 1.0)
            self.opt.step()
            for b in batch:
                log.append((ep, len(b[1]), b[3]))
                ep += 1
                steps += len(b[1])
        if self.log_path:
            np.savetxt(self.log_path, np.array(log), delimiter=",",
                       header="episode,length,return", comments="")
        return self

    def predict(self, obs, deterministic=True):  # same interface as SB3 models
        with th.no_grad():
            logits = self.pi(self._flat(obs))
        if deterministic:
            return int(logits.argmax()), None
        return int(th.distributions.Categorical(logits=logits).sample()), None

    def save(self, path):
        th.save(dict(pi=self.pi.state_dict(), v=self.v.state_dict(), cfg=self.cfg,
                     env_kwargs=self.env_kwargs, label=self.label), path)

    @classmethod
    def load(cls, path):
        d = th.load(path, weights_only=False)
        agent = cls(d["env_kwargs"], d["cfg"], label=d["label"])
        agent.pi.load_state_dict(d["pi"])
        agent.v.load_state_dict(d["v"])
        return agent
