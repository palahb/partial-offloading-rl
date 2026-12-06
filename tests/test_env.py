"""Sanity checks for the offloading environment. Run with: python -m pytest tests"""
import os

import numpy as np
import pytest

from offload_sim import load_config, make_env
from offload_sim.baselines import Greedy, all_baselines
from offload_sim.evaluate import run_episode

CFG_DIR = os.path.join(os.path.dirname(__file__), "..", "configs")


def cfg(name):
    return load_config(os.path.join(CFG_DIR, f"{name}.yaml"))


def local_action(env, freq=1.0):
    a = np.zeros(env.n_srv + 2)
    a[0] = 1.0
    a[-1] = freq
    return a


def server_action(env, j):
    a = np.zeros(env.n_srv + 2)
    a[1 + j] = 1.0
    a[-1] = 1.0
    return a


def test_spaces_and_obs():
    env = make_env(cfg("stable"))
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert np.all(np.isfinite(obs)) and np.all(obs >= 0)


def test_local_delay_and_energy_match_hand_calc():
    env = make_env(cfg("stable"))
    env.reset(seed=1)
    env.dev_busy[:] = 0.0
    D, C, dl = env.task
    for frac in (1.0, 0.5):
        split, f = env.parse_action(local_action(env, frac))
        res = env.evaluate(split, f)
        f_hz = frac * env.f_dev_max
        assert res["delay"] == pytest.approx(C / f_hz)
        assert res["energy"] == pytest.approx(env.kappa * f_hz ** 2 * C)
        assert res["success"] == (C / f_hz <= dl)


def test_server_delay_matches_hand_calc():
    env = make_env(cfg("stable"))
    env.reset(seed=2)
    D, C, _ = env.task
    j = 1
    env.srv_busy[j] = 0.3
    split, f = env.parse_action(server_action(env, j))
    res = env.evaluate(split, f)
    tx = D / env.rate[j]
    expected = max(0.3, tx) + C / env.f_srv[j]
    assert res["delay"] == pytest.approx(expected)
    assert res["energy"] == pytest.approx(env.p_tx * tx)


def test_split_is_normalised_and_tiny_shares_dropped():
    env = make_env(cfg("stable"))
    env.reset(seed=3)
    split, f = env.parse_action([2.0, 2.0, 0.001, -1.0, 5.0])
    assert split.sum() == pytest.approx(1.0)
    assert split[2] == 0.0 and split[3] == 0.0
    assert split[0] == pytest.approx(0.5)
    assert f == 1.0
    split, f = env.parse_action([0, 0, 0, 0, 0])
    assert split[0] == 1.0 and f == env.min_freq_frac


def test_queues_drain_without_background():
    c = cfg("stable")
    c["background_load"] = [0.0, 0.0, 0.0]
    env = make_env(c)
    env.reset(seed=4)
    env.step(server_action(env, 0))
    busy_after = env.srv_busy[0]
    assert busy_after > 0
    # keep sending work to the device so server 0 only drains
    for _ in range(3):
        env.step(local_action(env))
    assert env.srv_busy[0] == pytest.approx(max(busy_after - 3 * env.slot, 0.0))


def test_episode_length_and_truncation():
    env = make_env(cfg("stable"))
    env.reset(seed=5)
    steps, done = 0, False
    while not done:
        _, r, term, trunc, _ = env.step(local_action(env))
        assert np.isfinite(r)
        done = term or trunc
        steps += 1
    assert steps == env.ep_len


def test_server_failure_makes_pieces_fail():
    env = make_env(cfg("server_failure"))
    env.reset(seed=6)
    j = env.failed_server
    for _ in range(env.failure["step"]):
        env.step(local_action(env))
    assert not env.available[j]
    obs = env._obs()
    assert obs[4 + 2 * env.n_srv + j] == 0.0
    split, f = env.parse_action(server_action(env, j))
    res = env.evaluate(split, f)
    assert not res["success"]
    assert np.isfinite(res["delay"])
    # best server must avoid the dead one
    from offload_sim.baselines import BestServer
    a = BestServer()(env, obs)
    assert a[1 + j] == 0.0


def test_greedy_never_worse_than_its_candidates_on_delay():
    env = make_env(cfg("stable"))
    obs, _ = env.reset(seed=7)
    g = Greedy()
    split, f = env.parse_action(g(env, obs))
    best = env.evaluate(split, f)["delay"]
    for s in g.candidates(env):
        a = np.concatenate([s, [1.0]])
        sp, ff = env.parse_action(a)
        assert best <= env.evaluate(sp, ff)["delay"] + 1e-12


@pytest.mark.parametrize("name", ["stable", "fluctuating", "more_devices", "server_failure"])
def test_all_scenarios_run_with_all_baselines(name):
    env = make_env(cfg(name))
    for pol in all_baselines(seed=0):
        m = run_episode(env, pol, episode_seed=11)
        assert 0.0 <= m["success_rate"] <= 1.0
        assert np.isfinite(m["avg_delay"]) and np.isfinite(m["avg_energy"])


def test_same_seed_same_episode():
    env = make_env(cfg("fluctuating"))
    a = run_episode(env, Greedy(), 42)
    b = run_episode(env, Greedy(), 42)
    assert a == b


def test_greedy_plus_split_beats_greedy_candidates_on_delay():
    # at full device speed the equal-finish split should not be slower than
    # any of greedy's fixed candidates (small slack for dropped tiny shares)
    from offload_sim.baselines import GreedyPlus
    env = make_env(cfg("stable"))
    env.reset(seed=3)
    g, gp = Greedy(), GreedyPlus()
    for _ in range(50):
        split, freq = env.parse_action(np.append(gp.best_split(env, 1.0), 1.0))
        d_plus = env.evaluate(split, freq)["delay"]
        for s in g.candidates(env):
            sp, fr = env.parse_action(np.append(s, 1.0))
            assert d_plus <= env.evaluate(sp, fr)["delay"] * 1.05 + 1e-9
        env.step(gp(env, None))
