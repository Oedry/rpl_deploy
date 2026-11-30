#!/usr/bin/env python3
import math
import time


class CmdVelMotionAdapter:
    """Closed-loop unicycle pose follower using injected ROS-facing callbacks."""

    def __init__(
        self,
        pose_provider,
        command_publisher,
        cancelled=lambda: False,
        fallen=lambda: False,
        max_vx=1.0,
        max_wz=1.57,
        position_tolerance_m=0.1,
        yaw_tolerance_deg=10.0,
        timeout_s=60.0,
        period_s=0.05,
    ):
        if pose_provider is None or command_publisher is None:
            raise ValueError("pose_provider and command_publisher are required")
        if timeout_s <= 0 or period_s <= 0:
            raise ValueError("timeout and control period must be positive")
        self.pose_provider = pose_provider
        self.command_publisher = command_publisher
        self.cancelled = cancelled
        self.fallen = fallen
        self.max_vx = float(max_vx)
        self.max_wz = float(max_wz)
        self.position_tolerance_m = float(position_tolerance_m)
        self.yaw_tolerance_rad = math.radians(float(yaw_tolerance_deg))
        self.timeout_s = float(timeout_s)
        self.period_s = float(period_s)

    def _stop(self):
        self.command_publisher(0.0, 0.0, 0.0)

    def go_to(self, base_pose):
        from g1_recon.scan_route import Pose2, unicycle_command, wrap_angle

        target = Pose2(*(float(value) for value in base_pose))
        deadline = time.monotonic() + self.timeout_s
        try:
            while time.monotonic() < deadline:
                if self.cancelled():
                    raise RuntimeError("motion cancelled by manual control or E-stop")
                if self.fallen():
                    raise RuntimeError("motion aborted: pelvis height below 0.5 m")
                current = self.pose_provider()
                pose = Pose2(*(float(value) for value in current))
                position_error = math.hypot(target.x - pose.x, target.y - pose.y)
                yaw_error = abs(wrap_angle(target.yaw - pose.yaw))
                if (
                    position_error <= self.position_tolerance_m
                    and yaw_error <= self.yaw_tolerance_rad
                ):
                    return pose
                vx, wz = unicycle_command(
                    pose,
                    target,
                    max_vx=self.max_vx,
                    max_wz=self.max_wz,
                    position_tolerance_m=self.position_tolerance_m,
                    yaw_tolerance_rad=self.yaw_tolerance_rad,
                )
                self.command_publisher(vx, 0.0, wz)
                time.sleep(self.period_s)
            raise TimeoutError(f"pose target not reached within {self.timeout_s:.1f} s")
        finally:
            self._stop()
