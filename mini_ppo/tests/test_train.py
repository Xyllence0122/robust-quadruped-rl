"""End-to-end checks on a tiny training run (two iterations of 128 steps, a few seconds)."""

import csv

import pytest
import torch

from mini_ppo.networks import GaussianActor
from mini_ppo.train import DEFAULT_CONFIG, load_config, train

TINY = ["total_steps=256", "num_steps=128", "ppo.epochs=1", "ppo.num_minibatches=4"]


def rows(run_dir):
    with (run_dir / "progress.csv").open() as f:
        return [{k: v for k, v in r.items() if k != "time_s"} for r in csv.DictReader(f)]


def test_same_seed_gives_identical_training(tmp_path):
    cfg = load_config(DEFAULT_CONFIG, TINY)
    train(cfg, tmp_path / "a")
    train(cfg, tmp_path / "b")
    assert rows(tmp_path / "a") == rows(tmp_path / "b")


def test_different_seed_changes_training(tmp_path):
    train(load_config(DEFAULT_CONFIG, TINY + ["seed=1"]), tmp_path / "a")
    train(load_config(DEFAULT_CONFIG, TINY + ["seed=2"]), tmp_path / "b")
    assert rows(tmp_path / "a") != rows(tmp_path / "b")


def test_config_overrides_nested_keys_and_parse_types():
    cfg = load_config(DEFAULT_CONFIG, ["ppo.clip=0.5", "gamma=0.9", "normalize_reward=false", "hidden=[32, 32]"])
    assert cfg["ppo"]["clip"] == 0.5 and cfg["gamma"] == 0.9
    assert cfg["normalize_reward"] is False and cfg["hidden"] == [32, 32]
    with pytest.raises(KeyError):
        load_config(DEFAULT_CONFIG, ["ppo.clipp=0.5"])  # typos must fail loudly


def test_checkpoint_loads_into_a_fresh_actor(tmp_path):
    ckpt = torch.load(train(load_config(DEFAULT_CONFIG, TINY), tmp_path / "run"), weights_only=True)
    actor = GaussianActor(ckpt["obs_dim"], ckpt["act_dim"], tuple(ckpt["config"]["hidden"]))
    actor.load_state_dict(ckpt["actor"])
    assert ckpt["global_step"] == 256


def test_existing_run_directory_is_never_overwritten(tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        train(load_config(DEFAULT_CONFIG, TINY), tmp_path / "run")


def test_evaluate_is_deterministic_and_uses_fixed_episodes(tmp_path):
    from mini_ppo.evaluate import evaluate

    ckpt = train(load_config(DEFAULT_CONFIG, TINY), tmp_path / "a")
    first = evaluate(ckpt, episodes=2)
    assert len(first) == 2
    assert first == evaluate(ckpt, episodes=2)
