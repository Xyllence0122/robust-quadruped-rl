import pytest
import torch

from robust_quadruped_rl.corruptions.latency import ObservationDelay


def reading(t: int, num_envs: int = 3) -> torch.Tensor:
    """Distinct value per time step and environment: env e at time t reads 100 * e + t."""
    return (100.0 * torch.arange(num_envs) + t).unsqueeze(-1).repeat(1, 2)


@pytest.mark.parametrize("k", [0, 1, 2, 4, 8])
def test_returns_reading_from_k_steps_ago(k):
    delay = ObservationDelay(k, num_envs=3)
    for t in range(20):
        torch.testing.assert_close(delay(reading(t)), reading(max(t - k, 0)))


def test_reset_discards_previous_episode_only_for_that_env():
    delay = ObservationDelay(2, num_envs=3)
    for t in range(5):
        delay(reading(t))
    out = delay(reading(5), reset=torch.tensor([False, True, False]))
    assert out[:, 0].tolist() == [3.0, 105.0, 203.0]
    out = delay(reading(6), reset=torch.zeros(3, dtype=torch.bool))
    assert out[:, 0].tolist() == [4.0, 105.0, 204.0]


def test_each_env_can_have_its_own_delay():
    delay = ObservationDelay(torch.tensor([0, 1, 3]), num_envs=3)
    for t in range(6):
        out = delay(reading(t))
    assert out[:, 0].tolist() == [5.0, 104.0, 202.0]


def test_output_is_not_changed_by_later_readings():
    delay = ObservationDelay(1, num_envs=3)
    first = delay(reading(0))
    saved = first.clone()
    for t in range(1, 5):
        delay(reading(t))
    torch.testing.assert_close(first, saved)


def test_input_buffer_reuse_does_not_corrupt_history():
    # Simulators often overwrite the same observation tensor every step.
    delay, obs = ObservationDelay(1, num_envs=3), reading(0)
    delay(obs)
    obs.copy_(reading(1))
    torch.testing.assert_close(delay(obs), reading(0))


def test_negative_delay_is_rejected():
    with pytest.raises(ValueError):
        ObservationDelay(-1, num_envs=3)


def test_delay_can_change_up_to_max_delay():
    delay = ObservationDelay(0, num_envs=3, max_delay=4)
    for t in range(6):
        delay(reading(t))
    delay.delay[1] = 4
    assert delay(reading(6))[:, 0].tolist() == [6.0, 102.0, 206.0]
