import copy
import os

import yaml


def _merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path):
    """Read a YAML config. A `base` key points to another file to start from."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop("base"))
        cfg = _merge(load_config(base_path), cfg)
    return cfg


def make_env(cfg_or_path):
    from offload_sim.env import OffloadEnv

    cfg = load_config(cfg_or_path) if isinstance(cfg_or_path, str) else cfg_or_path
    return OffloadEnv(cfg)
