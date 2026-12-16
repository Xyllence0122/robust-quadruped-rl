"""Isaac Lab environment whose actor sees delayed sensor readings while the critic sees current ones."""

import torch
from tensordict import TensorDict

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from robust_quadruped_rl.corruptions.latency import ObservationDelay

# The controller already knows these values, so they do not pass through a sensor.
NOT_SENSORS = {"velocity_commands", "actions"}


class DelayedObsEnv(RslRlVecEnvWrapper):
    """Adds a per-robot latency, drawn uniformly from ``delay_range`` (control steps, inclusive) at every reset.

    Observation groups: ``policy`` is delayed, ``critic`` is the original observation.
    """

    def __init__(self, env, delay_range: tuple[int, int] = (0, 0), clip_actions: float | None = None):
        super().__init__(env, clip_actions)
        manager = self.unwrapped.observation_manager
        terms = zip(manager.active_terms["policy"], manager.group_obs_term_dim["policy"])
        mask = [name not in NOT_SENSORS for name, shape in terms for _ in range(shape[0])]
        self._sensors = torch.tensor(mask, device=self.device)
        self._start(delay_range)

    def restart(self, delay_range: tuple[int, int], seed: int) -> TensorDict:
        """Reset every robot with a new latency range."""
        self.unwrapped.reset(seed=seed)
        self._start(delay_range)
        return self._obs

    def get_observations(self) -> TensorDict:
        return self._obs

    def step(self, actions: torch.Tensor):
        obs, reward, dones, extras = super().step(actions)
        reset = dones.bool()
        self._delay.delay[reset] = self._sample(int(reset.sum()))
        self._obs = self._corrupt(obs, reset)
        return self._obs, reward, dones, extras

    def _start(self, delay_range: tuple[int, int]):
        self._range = tuple(delay_range)
        self._delay = ObservationDelay(self._sample(self.num_envs), self.num_envs, self.device, max_delay=self._range[1])
        self._obs = self._corrupt(super().get_observations())

    def _sample(self, count: int) -> torch.Tensor:
        low, high = self._range
        if low == high:  # keep the global random stream identical to the official environment
            return torch.full((count,), low, device=self.device)
        return torch.randint(low, high + 1, (count,), device=self.device)

    def _corrupt(self, obs: TensorDict, reset: torch.Tensor | None = None) -> TensorDict:
        policy = obs["policy"].clone()
        policy[:, self._sensors] = self._delay(policy[:, self._sensors], reset)
        return TensorDict({"policy": policy, "critic": obs["policy"].clone()}, batch_size=[self.num_envs])
