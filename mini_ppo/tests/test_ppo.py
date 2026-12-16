"""PPO loss tests: the clipped surrogate in all four (sign of A) x (side of the clip range) cases."""

import pytest
import torch

from mini_ppo.buffer import RolloutBuffer
from mini_ppo.networks import Critic, GaussianActor
from mini_ppo.ppo import PPO, PPOConfig, clipped_surrogate_loss, value_loss

CLIP = 0.2


def objective(ratio: float, adv: float) -> float:
    """The quantity PPO maximizes, min(r*A, clip(r)*A), i.e. minus the loss."""
    return -clipped_surrogate_loss(torch.tensor([ratio]), torch.tensor([adv]), CLIP).item()


def test_good_action_gain_is_capped_at_1_plus_eps():
    assert objective(1.5, 2.0) == pytest.approx(1.2 * 2.0)  # pushing a good action further earns nothing more
    assert objective(1.1, 2.0) == pytest.approx(1.1 * 2.0)  # inside the range: plain ratio * A


def test_bad_action_penalty_is_capped_at_1_minus_eps():
    assert objective(0.5, -2.0) == pytest.approx(0.8 * -2.0)


def test_min_keeps_the_pessimistic_side():
    # Moving the wrong way is never hidden by the clip: full penalty is kept.
    assert objective(1.5, -2.0) == pytest.approx(1.5 * -2.0)  # made a bad action MORE likely
    assert objective(0.5, 2.0) == pytest.approx(0.5 * 2.0)  # made a good action LESS likely


def test_gradient_vanishes_once_clipped_in_the_favourable_direction():
    ratio = torch.tensor([1.5, 0.9], requires_grad=True)
    clipped_surrogate_loss(ratio, torch.tensor([2.0, 2.0]), CLIP).backward()
    assert ratio.grad[0] == 0  # beyond 1+eps with A>0: no more push
    assert ratio.grad[1] != 0  # inside the range: still learning


def test_value_loss_with_and_without_clip():
    new_v, old_v, ret = torch.tensor([3.0]), torch.tensor([1.0]), torch.tensor([3.0])
    assert value_loss(new_v, old_v, ret, None).item() == 0.0
    # clipped prediction is 1.2, error 1.8^2 = 3.24, max(0, 3.24) * 0.5 = 1.62
    torch.testing.assert_close(value_loss(new_v, old_v, ret, CLIP), torch.tensor(1.62))


def make_buffer(actor, critic, T=64, E=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    buf = RolloutBuffer(T, E, 3, 1)
    with torch.no_grad():
        for _ in range(T):
            obs = torch.randn(E, 3, generator=g)
            act, logp = actor.act(obs)
            v = critic(obs)
            buf.add(obs, act, logp, torch.randn(E, generator=g), v, critic(torch.randn(E, 3, generator=g)),
                    torch.zeros(E, dtype=torch.bool), torch.zeros(E, dtype=torch.bool))
    buf.compute_advantages(0.99, 0.95)
    return buf


def test_first_minibatch_starts_on_policy():
    torch.manual_seed(0)
    actor, critic = GaussianActor(3, 1), Critic(3)
    stats = PPO(actor, critic, lr=0.0, cfg=PPOConfig(epochs=1, num_minibatches=4)).update(make_buffer(actor, critic))
    # lr = 0: the policy never moves, so every ratio is exactly 1
    assert abs(stats["approx_kl"]) < 1e-6
    assert stats["clip_fraction"] == 0.0


def test_update_moves_parameters_and_lr_zero_does_not():
    torch.manual_seed(0)
    actor, critic = GaussianActor(3, 1), Critic(3)
    buf = make_buffer(actor, critic)
    before = [p.clone() for p in actor.parameters()]
    PPO(actor, critic, lr=0.0, cfg=PPOConfig(epochs=1, num_minibatches=4)).update(buf)
    assert all(torch.equal(a, b) for a, b in zip(before, actor.parameters()))
    PPO(actor, critic, lr=1e-2, cfg=PPOConfig(epochs=1, num_minibatches=4)).update(buf)
    assert any(not torch.equal(a, b) for a, b in zip(before, actor.parameters()))
