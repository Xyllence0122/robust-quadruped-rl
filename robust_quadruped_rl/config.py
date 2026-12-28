"""Experiment config keys shared by training and evaluation."""

from pathlib import Path

import yaml

DEFAULTS = {"action_history": 0, "obs_history": 0, "obs_noise": True, "env_overrides": {}}


def load(path: Path) -> dict:
    """Read an experiment config; a missing file (older runs) gives the defaults."""
    config = yaml.safe_load(path.read_text()) if path.exists() else {}
    return DEFAULTS | config


def apply_env_overrides(env_cfg, config: dict) -> None:
    """Turn off the official observation noise if asked, and set dotted config paths such as
    ``rewards.base_height_l2.params.target_height``."""
    env_cfg.observations.policy.enable_corruption = config["obs_noise"]
    for path, value in config["env_overrides"].items():
        *parents, leaf = path.split(".")
        node = env_cfg
        for key in parents:
            node = node[key] if isinstance(node, dict) else getattr(node, key)
        if isinstance(node, dict):
            if leaf not in node:
                raise KeyError(path)
            node[leaf] = value
        else:
            if not hasattr(node, leaf):
                raise AttributeError(path)
            setattr(node, leaf, value)
