#!/usr/bin/env python3
import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple


@dataclass(frozen=True)
class WalkerConfig:
    control_latency_s: float = 0.1
    command_timeout_s: float = 0.5
    linear_acceleration_m_s2: float = 0.8
    angular_acceleration_rad_s2: float = 2.0
    max_linear_speed_m_s: float = 1.0
    max_angular_speed_rad_s: float = 1.57
    velocity_noise_fraction: float = 0.05
    yaw_drift_deg_s: float = 0.05


class SimulatedWalker:
    def __init__(
        self,
        pose: Tuple[float, float, float],
        config: WalkerConfig,
        seed: int = 0,
    ):
        self.x, self.y, self.yaw = pose
        self.config = config
        self.random = random.Random(seed)
        self.linear_speed = 0.0
        self.angular_speed = 0.0
        self.last_command_time = float("-inf")
        self.pending_commands: Deque[Tuple[float, float, float]] = deque()

    def command(self, now_s: float, linear_x: float, angular_z: float) -> None:
        self.last_command_time = now_s
        self.pending_commands.append((
            now_s + self.config.control_latency_s,
            max(-self.config.max_linear_speed_m_s,
                min(self.config.max_linear_speed_m_s, linear_x)),
            max(-self.config.max_angular_speed_rad_s,
                min(self.config.max_angular_speed_rad_s, angular_z)),
        ))

    @staticmethod
    def _approach(value: float, target: float, max_delta: float) -> float:
        return max(value - max_delta, min(value + max_delta, target))

    def step(self, now_s: float, dt_s: float) -> Tuple[float, float, float]:
        if dt_s <= 0.0:
            raise ValueError("simulation step must be positive")
        if now_s - self.last_command_time > self.config.command_timeout_s:
            self.force_stop()
            target_linear = 0.0
            target_angular = 0.0
        else:
            target_linear = self.linear_speed
            target_angular = self.angular_speed
            while (
                self.pending_commands
                and self.pending_commands[0][0] <= now_s
            ):
                _, target_linear, target_angular = self.pending_commands.popleft()

        self.linear_speed = self._approach(
            self.linear_speed,
            target_linear,
            self.config.linear_acceleration_m_s2 * dt_s,
        )
        self.angular_speed = self._approach(
            self.angular_speed,
            target_angular,
            self.config.angular_acceleration_rad_s2 * dt_s,
        )

        noisy_linear = self.linear_speed * (
            1.0 + self.random.gauss(
                0.0,
                self.config.velocity_noise_fraction,
            )
        )
        noisy_angular = self.angular_speed + math.radians(
            self.config.yaw_drift_deg_s
        )
        midpoint_yaw = self.yaw + noisy_angular * dt_s * 0.5
        self.x += noisy_linear * math.cos(midpoint_yaw) * dt_s
        self.y += noisy_linear * math.sin(midpoint_yaw) * dt_s
        self.yaw = (
            self.yaw + noisy_angular * dt_s + math.pi
        ) % (2.0 * math.pi) - math.pi
        return self.x, self.y, self.yaw

    def force_stop(self) -> None:
        self.linear_speed = 0.0
        self.angular_speed = 0.0
        self.pending_commands.clear()
        self.last_command_time = float("-inf")
