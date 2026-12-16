import numpy as np
import torch
from gymnasium.wrappers.utils import RunningMeanStd as GymRunningMeanStd

from mini_ppo.normalize import RewardNormalizer, RunningMeanStd


def test_running_stats_match_gymnasium():
    ours, ref = RunningMeanStd(), GymRunningMeanStd(shape=())
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        x = torch.randn(4, generator=g, dtype=torch.float64) * 5 + 3
        ours.update(x)
        ref.update(x.numpy())
    assert np.isclose(ours.mean, ref.mean) and np.isclose(ours.var, ref.var)


def test_scaled_rewards_have_unit_scale_return_and_keep_sign():
    norm = RewardNormalizer(num_envs=1, gamma=0.99)
    raw = torch.full((1,), -8.0)  # Pendulum-like constant penalty
    for _ in range(2000):
        out = norm(raw, torch.zeros(1, dtype=torch.bool))
    assert out.item() < 0  # scale only, no mean subtraction: the sign is preserved
    assert abs(out.item()) < abs(raw.item())  # large raw rewards are shrunk


def test_termination_resets_the_discounted_return():
    norm = RewardNormalizer(num_envs=2, gamma=0.5)
    norm(torch.tensor([1.0, 1.0]), torch.zeros(2, dtype=torch.bool))
    norm(torch.tensor([1.0, 1.0]), torch.tensor([True, False]))
    assert norm.discounted.tolist() == [1.0, 1.5]  # env 0 restarted, env 1 kept accumulating
