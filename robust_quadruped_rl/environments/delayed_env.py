"""Isaac Lab environment whose actor sees corrupted sensor readings while the critic sees the original ones.

Order of corruptions, as on a robot: the sensor reading gets extra noise, may not be delivered
(the controller then keeps the last one), and arrives late. The policy can also receive a history
of its recent actions and of the delayed readings.
"""

from dataclasses import dataclass

import torch
from tensordict import TensorDict

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from robust_quadruped_rl.corruptions.hold import History, SensorHold
from robust_quadruped_rl.corruptions.latency import ObservationDelay

# The controller already knows these values, so they do not pass through a sensor.
NOT_SENSORS = {"velocity_commands", "actions"}
# Readings that arrive together. Base linear velocity is grouped with the IMU because a real
# robot estimates it from the IMU and leg kinematics.
SENSOR_GROUPS = {
    "imu": ("base_lin_vel", "base_ang_vel", "projected_gravity"),
    "joints": ("joint_pos", "joint_vel"),
    "height": ("height_scan",),
}


@dataclass
class Corruption:
    """Corruptions applied on top of the official observation noise and the latency.

    noise_scale: extra uniform noise per term, as a multiple of that term's official noise range.
    dropout: probability, per control step and sensor group, that a reading is lost.
    freeze_groups: sensor groups that stop updating once ``freeze_step`` control steps have passed since reset.
    freeze_step: per-robot step (num_envs,) at which those groups freeze.
    """

    noise_scale: float = 0.0
    dropout: float = 0.0
    freeze_groups: tuple[str, ...] = ()
    freeze_step: torch.Tensor | None = None


class DelayedObsEnv(RslRlVecEnvWrapper):
    """Adds a per-robot latency, drawn uniformly from ``delay_range`` (control steps, inclusive) at every reset.

    Observation groups: ``policy`` is corrupted (and extended with ``action_history`` past actions and
    ``obs_history`` past delayed sensor readings), ``critic`` is the original observation.
    """

    def __init__(
        self,
        env,
        delay_range: tuple[int, int] = (0, 0),
        clip_actions: float | None = None,
        action_history: int = 0,
        obs_history: int = 0,
    ):
        super().__init__(env, clip_actions)
        manager = self.unwrapped.observation_manager
        names = manager.active_terms["policy"]
        dims = [shape[0] for shape in manager.group_obs_term_dim["policy"]]
        cfgs = manager._group_obs_term_cfgs["policy"]
        columns = [name for name, dim in zip(names, dims) for _ in range(dim)]
        noise = [getattr(cfg.noise, "n_max", 0.0) if cfg.noise is not None else 0.0 for cfg in cfgs]

        self._sensors = torch.tensor([name not in NOT_SENSORS for name in columns], device=self.device)
        self._action_columns = torch.tensor([name == "actions" for name in columns], device=self.device)
        self.group_names = [g for g, terms in SENSOR_GROUPS.items() if set(terms) & set(names)]
        self._groups = torch.tensor(
            [[name in SENSOR_GROUPS[g] for name in columns] for g in self.group_names], device=self.device
        )
        self._noise_range = torch.tensor(
            [float(n) for n, dim in zip(noise, dims) for _ in range(dim)], device=self.device
        )
        self.action_history = action_history
        self.obs_history = obs_history
        self.corruption = Corruption()
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(0)
        self._start(delay_range)

    def restart(self, delay_range: tuple[int, int], seed: int, corruption: Corruption | None = None) -> TensorDict:
        """Reset every robot with a new latency range and new corruptions."""
        self.unwrapped.reset(seed=seed)
        self._gen.manual_seed(seed)
        self.corruption = corruption or Corruption()
        self._start(delay_range)
        return self._obs

    def get_observations(self) -> TensorDict:
        return self._obs

    def step(self, actions: torch.Tensor):
        obs, reward, dones, extras = super().step(actions)
        reset = dones.bool()
        self.steps_since_reset += 1
        self.steps_since_reset[reset] = 0
        self._delay.delay[reset] = self._sample(int(reset.sum()))
        self._obs = self._corrupt(obs, reset)
        return self._obs, reward, dones, extras

    def _start(self, delay_range: tuple[int, int]):
        self._range = tuple(delay_range)
        self._delay = ObservationDelay(self._sample(self.num_envs), self.num_envs, self.device, max_delay=self._range[1])
        self._hold = SensorHold(self._groups)
        self._action_buf = History(self.action_history) if self.action_history else None
        self._obs_buf = History(self.obs_history) if self.obs_history else None
        self.steps_since_reset = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._obs = self._corrupt(super().get_observations())

    def _sample(self, count: int) -> torch.Tensor:
        low, high = self._range
        if low == high:  # keep the global random stream identical to the official environment
            return torch.full((count,), low, device=self.device)
        return torch.randint(low, high + 1, (count,), device=self.device)

    def _rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=self._gen, device=self.device)

    def _corrupt(self, obs: TensorDict, reset: torch.Tensor | None = None) -> TensorDict:
        c = self.corruption
        policy = obs["policy"].clone()
        if c.noise_scale:
            policy += c.noise_scale * self._noise_range * (2 * self._rand(*policy.shape) - 1)
        update = torch.ones(self.num_envs, len(self.group_names), dtype=torch.bool, device=self.device)
        if c.dropout:
            update &= self._rand(*update.shape) >= c.dropout
        if c.freeze_groups:
            frozen = self.steps_since_reset >= c.freeze_step
            for g in c.freeze_groups:
                update[:, self.group_names.index(g)] &= ~frozen
        policy = self._hold(policy, update, reset)
        policy[:, self._sensors] = self._delay(policy[:, self._sensors], reset)

        parts = [policy]
        if self._action_buf is not None:
            parts.append(self._action_buf(obs["policy"][:, self._action_columns], reset))
        if self._obs_buf is not None:
            parts.append(self._obs_buf(policy[:, self._sensors], reset))
        return TensorDict(
            {"policy": torch.cat(parts, dim=-1), "critic": obs["policy"].clone()}, batch_size=[self.num_envs]
        )
