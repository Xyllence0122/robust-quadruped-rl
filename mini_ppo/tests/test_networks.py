"""Behavioral tests for mini_ppo.networks, checked against closed-form Gaussian formulas."""

import math

import torch

from mini_ppo.networks import Critic, GaussianActor

OBS_DIM, ACT_DIM, B = 3, 2, 16


def test_shapes():
    actor, critic = GaussianActor(OBS_DIM, ACT_DIM), Critic(OBS_DIM)
    obs = torch.randn(B, OBS_DIM)
    action, logp = actor.act(obs)
    assert action.shape == (B, ACT_DIM)
    assert logp.shape == (B,)
    logp2, ent = actor.evaluate(obs, action)
    assert logp2.shape == ent.shape == (B,)
    assert critic(obs).shape == (B,)


def test_log_prob_matches_diagonal_gaussian_formula():
    torch.manual_seed(0)
    actor = GaussianActor(OBS_DIM, ACT_DIM, init_log_std=-0.5)
    obs, action = torch.randn(B, OBS_DIM), torch.randn(B, ACT_DIM)
    logp, _ = actor.evaluate(obs, action)

    mu, log_std = actor.mean(obs), actor.log_std
    std = log_std.exp()
    # log N(a; mu, std^2) summed over independent dims
    expected = (-((action - mu) ** 2) / (2 * std**2) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
    torch.testing.assert_close(logp, expected)


def test_entropy_matches_formula_and_ignores_obs():
    actor = GaussianActor(OBS_DIM, ACT_DIM, init_log_std=0.3)
    _, ent = actor.evaluate(torch.randn(B, OBS_DIM), torch.zeros(B, ACT_DIM))
    expected = ACT_DIM * (0.3 + 0.5 * math.log(2 * math.pi * math.e))
    torch.testing.assert_close(ent, torch.full((B,), expected))


def test_deterministic_act_returns_mean():
    actor = GaussianActor(OBS_DIM, ACT_DIM)
    obs = torch.randn(B, OBS_DIM)
    action, _ = actor.act(obs, deterministic=True)
    torch.testing.assert_close(action, actor.mean(obs))


def test_initial_policy_mean_is_near_zero():
    # Output gain 0.01 makes the initial policy close to N(0, std): exploration starts unbiased.
    actor = GaussianActor(OBS_DIM, ACT_DIM)
    assert actor.mean(torch.randn(256, OBS_DIM)).abs().max() < 0.1


def test_gradient_reaches_log_std_and_mean():
    actor = GaussianActor(OBS_DIM, ACT_DIM)
    logp, ent = actor.evaluate(torch.randn(B, OBS_DIM), torch.randn(B, ACT_DIM))
    (logp.mean() + ent.mean()).backward()
    assert actor.log_std.grad is not None and actor.log_std.grad.abs().sum() > 0
    assert all(p.grad is not None for p in actor.mean.parameters())


def test_same_seed_same_init_and_samples():
    def run():
        torch.manual_seed(123)
        actor = GaussianActor(OBS_DIM, ACT_DIM)
        return actor.act(torch.ones(4, OBS_DIM))[0]

    torch.testing.assert_close(run(), run())
