"""GAE and rollout-buffer tests. The first three cases are small enough to check by hand."""

import pytest
import torch

from mini_ppo.buffer import RolloutBuffer, compute_gae

# Hand example: gamma=0.9, lam=0.5 (gamma*lam = 0.45), one environment, three steps.
GAMMA, LAM = 0.9, 0.5
R = torch.tensor([[1.0], [0.0], [2.0]])
V = torch.tensor([[0.5], [0.4], [0.3]])
NEXT_V = torch.tensor([[0.4], [0.3], [0.2]])  # V(s'_t): the value of the state after step t


def flags(*steps):
    """(T=3, E=1) boolean tensor that is True at the given steps."""
    out = torch.zeros(3, 1, dtype=torch.bool)
    for t in steps:
        out[t] = True
    return out


def test_hand_example_no_episode_end():
    # deltas: 1 + 0.9*0.4 - 0.5 = 0.86 ; 0 + 0.9*0.3 - 0.4 = -0.13 ; 2 + 0.9*0.2 - 0.3 = 1.88
    # A2 = 1.88 ; A1 = -0.13 + 0.45*1.88 = 0.716 ; A0 = 0.86 + 0.45*0.716 = 1.1822
    adv, ret = compute_gae(R, V, NEXT_V, flags(), flags(), GAMMA, LAM)
    torch.testing.assert_close(adv, torch.tensor([[1.1822], [0.716], [1.88]]))
    torch.testing.assert_close(ret, torch.tensor([[1.6822], [1.116], [2.18]]))


def test_termination_drops_bootstrap_and_cuts_recursion():
    # Robot falls at t=1: no future value, and A1 must not see step 2 (a new episode).
    # A1 = 0 - 0.4 = -0.4 ; A0 = 0.86 + 0.45*(-0.4) = 0.68 ; A2 unchanged = 1.88
    adv, _ = compute_gae(R, V, NEXT_V, flags(1), flags(1), GAMMA, LAM)
    torch.testing.assert_close(adv, torch.tensor([[0.68], [-0.4], [1.88]]))


def test_truncation_keeps_bootstrap_but_cuts_recursion():
    # Time limit at t=1: the world goes on, so bootstrap from V(s'_1) = 0.3, but still do not
    # look into step 2. A1 = 0 + 0.9*0.3 - 0.4 = -0.13 ; A0 = 0.86 + 0.45*(-0.13) = 0.8015
    adv, _ = compute_gae(R, V, NEXT_V, flags(), flags(1), GAMMA, LAM)
    torch.testing.assert_close(adv, torch.tensor([[0.8015], [-0.13], [1.88]]))


def test_lambda_zero_is_one_step_td_error():
    adv, _ = compute_gae(R, V, NEXT_V, flags(), flags(), GAMMA, 0.0)
    torch.testing.assert_close(adv, R + GAMMA * NEXT_V - V)


def test_lambda_one_is_monte_carlo_return_minus_value():
    # With lam=1 and a consistent value chain (next_values[t] == values[t+1]),
    # A_t = sum_k gamma^k r_{t+k} + gamma^(T-t) V(s_T) - V(s_t).
    v = torch.tensor([[0.5], [0.4], [0.3]])
    next_v = torch.tensor([[0.4], [0.3], [0.2]])
    adv, _ = compute_gae(R, v, next_v, flags(), flags(), GAMMA, 1.0)
    g2 = 2 + GAMMA * 0.2
    g1 = 0 + GAMMA * g2
    g0 = 1 + GAMMA * g1
    torch.testing.assert_close(adv, torch.tensor([[g0], [g1], [g2]]) - v)


def test_parallel_environments_do_not_mix():
    # Env 0 terminates at t=1, env 1 never ends: each column must equal its single-env result.
    r2, v2, nv2 = R.repeat(1, 2), V.repeat(1, 2), NEXT_V.repeat(1, 2)
    term = torch.cat([flags(1), flags()], dim=1)
    adv, _ = compute_gae(r2, v2, nv2, term, term, GAMMA, LAM)
    torch.testing.assert_close(adv[:, :1], compute_gae(R, V, NEXT_V, flags(1), flags(1), GAMMA, LAM)[0])
    torch.testing.assert_close(adv[:, 1:], compute_gae(R, V, NEXT_V, flags(), flags(), GAMMA, LAM)[0])


def filled_buffer(T=8, E=4, obs_dim=3, act_dim=2):
    buf = RolloutBuffer(T, E, obs_dim, act_dim)
    for t in range(T):
        buf.add(torch.full((E, obs_dim), float(t)), torch.zeros(E, act_dim), torch.zeros(E), torch.ones(E),
                torch.zeros(E), torch.zeros(E), torch.zeros(E, dtype=torch.bool), torch.zeros(E, dtype=torch.bool))
    buf.compute_advantages(0.99, 0.95)
    return buf


def test_minibatches_cover_every_sample_exactly_once():
    buf = filled_buffer()
    batches = list(buf.minibatches(4, torch.Generator().manual_seed(0)))
    assert len(batches) == 4
    seen = torch.cat([b["obs"][:, 0] for b in batches]).sort().values
    torch.testing.assert_close(seen, buf.obs[:, :, 0].reshape(-1).sort().values)


def test_minibatch_order_is_reproducible_with_seed():
    buf = filled_buffer()
    a = [b["obs"] for b in buf.minibatches(4, torch.Generator().manual_seed(1))]
    b = [b["obs"] for b in buf.minibatches(4, torch.Generator().manual_seed(1))]
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)


def test_misuse_is_rejected():
    buf = RolloutBuffer(2, 1, 1, 1)
    with pytest.raises(RuntimeError):
        buf.compute_advantages(0.99, 0.95)  # not full yet
    with pytest.raises(RuntimeError):
        next(buf.minibatches(1))  # no advantages yet
