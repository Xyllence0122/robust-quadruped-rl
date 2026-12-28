import torch

from robust_quadruped_rl.corruptions.hold import History, SensorHold

# Columns 0-1 are group 0 ("imu"), column 2 is group 1 ("joints"), column 3 belongs to no group.
GROUPS = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 0]], dtype=torch.bool)


def reading(t: int, num_envs: int = 2) -> torch.Tensor:
    return (100.0 * torch.arange(num_envs) + t).unsqueeze(-1).repeat(1, 4)


def update(*rows) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.bool)


def test_all_updates_pass_readings_through():
    hold = SensorHold(GROUPS)
    for t in range(5):
        torch.testing.assert_close(hold(reading(t), update([1, 1], [1, 1])), reading(t))


def test_missing_group_keeps_last_value_and_others_stay_fresh():
    hold = SensorHold(GROUPS)
    hold(reading(0), update([1, 1], [1, 1]))
    out = hold(reading(1), update([0, 1], [1, 1]))
    assert out[0].tolist() == [0.0, 0.0, 1.0, 1.0]  # imu held, joints and ungrouped fresh
    assert out[1].tolist() == [101.0] * 4
    out = hold(reading(2), update([0, 0], [1, 0]))
    assert out[0].tolist() == [0.0, 0.0, 1.0, 2.0]  # ungrouped column is never held
    assert out[1].tolist() == [102.0, 102.0, 101.0, 102.0]


def test_reset_delivers_the_first_reading_of_the_new_episode():
    hold = SensorHold(GROUPS)
    hold(reading(0), update([1, 1], [1, 1]))
    hold(reading(1), update([0, 0], [0, 0]))
    out = hold(reading(2), update([0, 0], [0, 0]), reset=torch.tensor([False, True]))
    assert out[0].tolist() == [0.0, 0.0, 0.0, 2.0]
    assert out[1].tolist() == [102.0] * 4


def test_history_newest_first_and_reset_fills():
    hist = History(3)
    x = lambda t: torch.tensor([[t], [10.0 + t]])  # noqa: E731
    assert hist(x(0)).tolist() == [[0, 0, 0], [10, 10, 10]]
    hist(x(1))
    assert hist(x(2)).tolist() == [[2, 1, 0], [12, 11, 10]]
    out = hist(x(3), reset=torch.tensor([True, False]))
    assert out.tolist() == [[3, 3, 3], [13, 12, 11]]


def test_history_flattens_time_major_per_env():
    hist = History(2)
    hist(torch.tensor([[1.0, 2.0]]))
    assert hist(torch.tensor([[3.0, 4.0]])).tolist() == [[3.0, 4.0, 1.0, 2.0]]
