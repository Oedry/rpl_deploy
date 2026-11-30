#!/usr/bin/env python3
import math
import random
from typing import Protocol


class MotionAdapter(Protocol):
    def go_to(self, base_pose) -> object:
        ...


class TeleportMotionAdapter:
    def __init__(self, mujo, pose_noise_position_m=0.0,
                 pose_noise_yaw_deg=0.0, seed=0):
        self.model = mujo.model
        self.data = mujo.data
        self.pose_noise_position_m = pose_noise_position_m
        self.pose_noise_yaw_deg = pose_noise_yaw_deg
        self.random = random.Random(seed)

    def go_to(self, base_pose):
        x, y, yaw = base_pose
        noise_x = self.random.uniform(
            -self.pose_noise_position_m,
            self.pose_noise_position_m,
        )
        noise_y = self.random.uniform(
            -self.pose_noise_position_m,
            self.pose_noise_position_m,
        )
        noise_yaw = math.radians(
            self.random.uniform(
                -self.pose_noise_yaw_deg,
                self.pose_noise_yaw_deg,
            )
        )
        x += noise_x
        y += noise_y
        yaw += noise_yaw
        return (x, y, yaw)
