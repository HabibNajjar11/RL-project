"""Hand-crafted dosing policies used as baselines, and the shared episode runner."""
import numpy as np


def no_treatment(obs, t):
    return 0


def max_dose(obs, t):  # "maximum tolerated dose" every day
    return 2


def constant_low(obs, t):
    return 1


def cyclic(obs, t, on=3, off=4):  # weekly protocol: 3 days on, 4 days off
    return 2 if (t % (on + off)) < on else 0


def threshold(obs, t, n_hi=0.75):  # dose only while healthy cells are high enough
    return 2 if obs[1] > n_hi else 0


BASELINES = {
    "No treatment": no_treatment,
    "Max dose": max_dose,
    "Constant low": constant_low,
    "Weekly 3on/4off": cyclic,
    "Threshold rule": threshold,
}


def _is_recurrent(model):
    return model is not None and type(model).__name__ == "RecurrentPPO"


def run_policy(env, policy, seed=None, sb3_model=None):
    """Run one episode with either a function policy(obs, t) or a model with .predict().

    Recurrent models get their LSTM state carried through the episode.
    Returns the trajectory (T, N, C per day, doses), outcome, return and length.
    """
    obs, info = env.reset(seed=seed)
    st = env.unwrapped.state
    traj = {"T": [st[0]], "N": [st[1]], "C": [st[2]], "dose": []}
    total, t, done = 0.0, 0, False
    recurrent = _is_recurrent(sb3_model)
    lstm_state, episode_start = None, np.ones((1,), dtype=bool)
    while not done:
        if recurrent:
            a, lstm_state = sb3_model.predict(obs, state=lstm_state, episode_start=episode_start,
                                              deterministic=True)
            episode_start = np.zeros((1,), dtype=bool)
        elif sb3_model is not None:
            a, _ = sb3_model.predict(obs, deterministic=True)
        else:
            a = policy(obs, t)
        obs, r, term, trunc, info = env.step(int(a))
        total += r
        t += 1
        done = term or trunc
        for k in ("T", "N", "C"):
            traj[k].append(info[k])
        traj["dose"].append(info["dose"])
    traj["outcome"] = info["outcome"]
    traj["return"] = total
    traj["days"] = t
    return traj
