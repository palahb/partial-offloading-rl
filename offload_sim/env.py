"""Partial task offloading environment for IoT edge computing.

N IoT devices share M edge servers. At every time step one task arrives from a
random device. The agent splits the task between the device itself and the
servers, and picks the CPU frequency the device uses for its own share.

Modelling choices (kept simple on purpose):
- Time is slotted. A slot lasts `slot_time` seconds.
- Each server and each device keeps a "busy time": how many seconds of queued
  work it still has. It drains by one slot every step.
- Servers also receive background work from other users, so they are not idle
  just because our devices sent nothing.
- A piece sent to server j is uploaded first, then waits until the server is
  free, then runs. Pieces are uploaded in parallel (one channel per server).
- Energy is counted on the device side only: local computation plus radio.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class OffloadEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_dev = int(cfg["n_devices"])
        self.n_srv = int(cfg["n_servers"])
        self.f_srv = np.array(cfg["server_freq_ghz"], dtype=float) * 1e9
        assert len(self.f_srv) == self.n_srv, "need one frequency per server"
        self.f_dev_max = cfg["device_freq_ghz"] * 1e9
        self.min_freq_frac = cfg["min_freq_frac"]
        self.kappa = cfg["kappa"]
        self.p_tx = cfg["tx_power_w"]
        self.bandwidth = cfg["bandwidth_mhz"] * 1e6
        # thermal noise over the whole band, in watts
        self.noise_w = 10 ** ((cfg["noise_dbm_hz"] - 30) / 10) * self.bandwidth
        self.slot = cfg["slot_time"]
        self.ep_len = cfg["episode_len"]
        self.min_share = cfg["min_share"]
        self.bg_load = np.array(cfg["background_load"], dtype=float)
        self.w = cfg["reward"]
        self.fluct = cfg.get("fluctuation", {"enabled": False})
        self.failure = cfg.get("failure", {"enabled": False})

        # scales used to keep observations roughly in [0, 1]
        self.data_max = cfg["task"]["data_mbits"][1] * 1e6
        self.cyc_max = cfg["task"]["cycles_g"][1] * 1e9
        self.dl_max = cfg["task"]["deadline_s"][1]
        self.rate_ref = cfg["rate_ref_mbps"] * 1e6

        # obs: task (3) + local busy (1) + per server: rate, busy, available
        obs_dim = 4 + 3 * self.n_srv
        self.observation_space = spaces.Box(0.0, np.inf, shape=(obs_dim,), dtype=np.float32)
        # action: split over [local, server_1..server_M] then local frequency fraction
        self.action_space = spaces.Box(0.0, 1.0, shape=(self.n_srv + 2,), dtype=np.float32)

    # gym API

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.t = 0
        self.dev_busy = np.zeros(self.n_dev)
        self.srv_busy = np.zeros(self.n_srv)
        self.available = np.ones(self.n_srv, dtype=bool)
        # device to server distances stay fixed during an episode
        lo, hi = self.cfg["distance_km"]
        self.dist = rng.uniform(lo, hi, size=(self.n_dev, self.n_srv))
        self.failed_server = None
        if self.failure.get("enabled", False):
            fs = self.failure.get("server", -1)
            self.failed_server = int(rng.integers(self.n_srv)) if fs < 0 else int(fs)
        # start with some background work already queued
        self.srv_busy += self._background()
        self._new_task()
        return self._obs(), {}

    def step(self, action):
        split, freq_frac = self.parse_action(action)
        res = self.evaluate(split, freq_frac)

        # commit the decision: the chosen pieces occupy the device and servers
        d = self.dev
        if split[0] > 0:
            self.dev_busy[d] = res["local_finish"]
        for j in range(self.n_srv):
            if split[j + 1] > 0 and self.available[j]:
                self.srv_busy[j] = res["server_finish"][j]

        reward = self._reward(res)

        # move to the next slot
        self.t += 1
        self.dev_busy = np.maximum(self.dev_busy - self.slot, 0.0)
        self.srv_busy = np.maximum(self.srv_busy - self.slot, 0.0)
        self.srv_busy += self._background()
        self._check_failure()
        self._new_task()

        truncated = self.t >= self.ep_len
        info = {
            "success": res["success"],
            "delay": res["delay"],
            "energy": res["energy"],
            "split": split,
            "freq": freq_frac,
        }
        return self._obs(), reward, False, truncated, info

    # helpers that baselines may also use

    def parse_action(self, action):
        """Turn a raw action into a valid split and a frequency fraction.

        Negative values are clipped, the split is renormalised, and very small
        shares are dropped so a policy cannot send a 0.1% piece to a server.
        """
        a = np.asarray(action, dtype=float).ravel()
        split = np.clip(a[: self.n_srv + 1], 0.0, None)
        if split.sum() <= 0:
            split = np.zeros(self.n_srv + 1)
            split[0] = 1.0
        split = split / split.sum()
        split[split < self.min_share] = 0.0
        if split.sum() <= 0:
            split[0] = 1.0
        split = split / split.sum()
        freq = float(np.clip(a[self.n_srv + 1], self.min_freq_frac, 1.0))
        return split, freq

    def evaluate(self, split, freq_frac):
        """Delay, energy and success of a decision for the current task.

        Does not change the environment, so greedy baselines can call it to
        compare candidate actions.
        """
        D, C, dl = self.task
        d = self.dev
        f_loc = freq_frac * self.f_dev_max
        piece_delay = []

        local_finish = 0.0
        e_local = 0.0
        if split[0] > 0:
            local_finish = self.dev_busy[d] + split[0] * C / f_loc
            piece_delay.append(local_finish)
            e_local = self.kappa * f_loc ** 2 * split[0] * C

        server_finish = np.zeros(self.n_srv)
        e_tx = 0.0
        lost_piece = False
        for j in range(self.n_srv):
            s = split[j + 1]
            if s <= 0:
                continue
            if not self.available[j]:
                # the piece is lost; the device never gets a result back
                lost_piece = True
                continue
            tx = s * D / self.rate[j]
            start = max(self.srv_busy[j], tx)
            server_finish[j] = start + s * C / self.f_srv[j]
            piece_delay.append(server_finish[j])
            e_tx += self.p_tx * tx

        delay = max(piece_delay) if piece_delay else 0.0
        if lost_piece:
            # count a lost piece as a heavy timeout so metrics stay finite
            delay = max(delay, self.w["delay_cap"] * dl)
        success = (not lost_piece) and delay <= dl
        return {
            "delay": float(delay),
            "energy": float(e_local + e_tx),
            "success": bool(success),
            "local_finish": local_finish,
            "server_finish": server_finish,
        }

    def local_energy_ref(self):
        """Energy of running the current task fully local at max frequency."""
        return self.kappa * self.f_dev_max ** 2 * self.task[1]

    # internals

    def _reward(self, res):
        dl = self.task[2]
        e_norm = res["energy"] / self.local_energy_ref()
        d_norm = min(res["delay"] / dl, self.w["delay_cap"])
        return float(
            self.w["success"] * res["success"]
            - self.w["energy"] * e_norm
            - self.w["delay"] * d_norm
        )

    def _scale(self):
        """Load multiplier for the fluctuating scenario (1.0 otherwise)."""
        if not self.fluct.get("enabled", False):
            return 1.0
        phase = 2 * np.pi * self.t / self.fluct["period_steps"]
        return 1.0 + self.fluct["amplitude"] * np.sin(phase)

    def _background(self):
        # work from other users, in seconds of server time, for one slot
        mean = self.bg_load * self._scale() * self.slot
        work = self.np_random.exponential(1.0, size=self.n_srv) * mean
        return np.where(self.available, work, 0.0)

    def _check_failure(self):
        if self.failed_server is None:
            return
        if self.t == self.failure["step"]:
            j = self.failed_server
            self.available[j] = False
            self.srv_busy[j] = 0.0

    def _new_task(self):
        rng = self.np_random
        tc = self.cfg["task"]
        self.dev = int(rng.integers(self.n_dev))
        D = rng.uniform(*tc["data_mbits"]) * 1e6
        C = rng.uniform(*tc["cycles_g"]) * 1e9
        if self.fluct.get("enabled", False):
            C *= self._scale()
        dl = rng.uniform(*tc["deadline_s"])
        self.task = (D, C, dl)
        self._sample_channel()

    def _sample_channel(self):
        # path loss 128.1 + 37.6 log10(d_km) dB with Rayleigh fading |h|^2 ~ Exp(1)
        d = self.dist[self.dev]
        pl_db = 128.1 + 37.6 * np.log10(d)
        h2 = self.np_random.exponential(1.0, size=self.n_srv)
        gain = 10 ** (-pl_db / 10) * h2
        snr = self.p_tx * gain / self.noise_w
        self.rate = self.bandwidth * np.log2(1.0 + snr)
        self.rate = np.maximum(self.rate, 1e3)  # avoid division by zero in deep fades
        self.rate = np.where(self.available, self.rate, 0.0)

    def _obs(self):
        D, C, dl = self.task
        obs = np.concatenate([
            [D / self.data_max, C / self.cyc_max, dl / self.dl_max],
            [self.dev_busy[self.dev] / self.dl_max],
            self.rate / self.rate_ref,
            self.srv_busy / self.dl_max,
            self.available.astype(float),
        ])
        return np.clip(obs, 0.0, 10.0).astype(np.float32)
