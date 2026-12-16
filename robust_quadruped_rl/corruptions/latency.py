"""Observation latency: the policy sees the sensor readings from k control steps ago."""

import torch


class ObservationDelay:
    """FIFO delay for a batch of environments, with one delay (in control steps) per environment.

    After a reset, the first reading of the new episode fills the whole history, so an environment
    never sees data from its previous episode. ``delay`` may be changed between calls, up to ``max_delay``.
    """

    def __init__(
        self,
        delay_steps: int | torch.Tensor,
        num_envs: int,
        device: str | torch.device = "cpu",
        max_delay: int | None = None,
    ):
        self.delay = torch.as_tensor(delay_steps, dtype=torch.long, device=device).expand(num_envs).clone()
        if (self.delay < 0).any():
            raise ValueError("delay_steps must be non-negative")
        self.max_delay = int(self.delay.max()) if max_delay is None else max_delay
        self._envs = torch.arange(num_envs, device=device)
        self._history: torch.Tensor | None = None  # (max_delay + 1, num_envs, dim), newest first

    def __call__(self, obs: torch.Tensor, reset: torch.Tensor | None = None) -> torch.Tensor:
        """Push the current reading and return the delayed one.

        Args:
            obs: Current readings, shape (num_envs, dim).
            reset: Boolean mask of environments whose ``obs`` is the first reading of a new episode.
        """
        if self._history is None:
            self._history = obs.expand(self.max_delay + 1, *obs.shape).clone()
        else:
            self._history = self._history.roll(1, dims=0)
            self._history[0] = obs
            if reset is not None:
                self._history[:, reset] = obs[reset]
        return self._history[self.delay, self._envs]
