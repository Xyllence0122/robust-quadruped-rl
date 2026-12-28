"""Sensor readings that are not always delivered: the controller keeps using the last one it received."""

import torch


class SensorHold:
    """Zero-order hold per environment and per sensor group.

    ``groups`` is a (num_groups, dim) boolean matrix: column j belongs to group g if ``groups[g, j]``.
    Columns outside every group are always passed through. At each call, ``update`` says which
    (environment, group) pairs receive a new reading; the others keep the last delivered value.
    After a reset, the first reading of the new episode is always delivered.
    """

    def __init__(self, groups: torch.Tensor):
        self.groups = groups.bool()
        self._held: torch.Tensor | None = None

    def __call__(self, obs: torch.Tensor, update: torch.Tensor, reset: torch.Tensor | None = None) -> torch.Tensor:
        """Args:
        obs: Current readings, shape (num_envs, dim).
        update: Boolean (num_envs, num_groups), True where the group delivers a new reading.
        reset: Boolean (num_envs,), True where ``obs`` is the first reading of a new episode.
        """
        if self._held is None:
            self._held = obs.clone()
            return obs.clone()
        fresh = (update.float() @ self.groups.float()).bool() | ~self.groups.any(0)
        if reset is not None:
            fresh |= reset.unsqueeze(-1)
        self._held = torch.where(fresh, obs, self._held)
        return self._held.clone()


class History:
    """The last ``length`` readings, newest first, flattened to (num_envs, length * dim).

    After a reset, the first reading of the new episode fills the whole history.
    """

    def __init__(self, length: int):
        if length < 1:
            raise ValueError("length must be at least 1")
        self.length = length
        self._buf: torch.Tensor | None = None  # (length, num_envs, dim)

    def __call__(self, obs: torch.Tensor, reset: torch.Tensor | None = None) -> torch.Tensor:
        if self._buf is None:
            self._buf = obs.expand(self.length, *obs.shape).clone()
        else:
            self._buf = self._buf.roll(1, dims=0)
            self._buf[0] = obs
            if reset is not None:
                self._buf[:, reset] = obs[reset]
        return self._buf.permute(1, 0, 2).reshape(obs.shape[0], -1).clone()
