import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig


@dataclass
class SlowRobotConfig:
    port: str
    robot_id: str
    max_angular_velocity_deg_per_sec: float = 120.0
    control_frequency_hz: float = 50.0
    calibration_dir: Path | None = None


class SlowRobot:
    """Rate-limited wrapper around SOFollower that interpolates toward goal positions."""

    JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    POSITION_TOLERANCE_DEG = 3.0

    def __init__(self, config: SlowRobotConfig):
        self.config = config
        self.max_velocity = config.max_angular_velocity_deg_per_sec
        self.dt = 1.0 / config.control_frequency_hz
        self.max_step = self.max_velocity * self.dt

        follower_config = SOFollowerRobotConfig(
            port=config.port,
            id=config.robot_id,
            use_degrees=True,
            calibration_dir=config.calibration_dir,
        )

        self._robot = SOFollower(follower_config)
        self._connected = False

    def connect(self, calibrate: bool = True):
        self._robot.connect(calibrate=calibrate)
        self._robot.bus.enable_torque()
        self._connected = True

    def disconnect(self):
        if self._connected:
            self._robot.disconnect()
            self._connected = False

    def get_current_position_degrees(self) -> np.ndarray:
        """Read all 6 joint positions from the hardware."""
        obs = self._robot.get_observation()
        return np.array([obs[f"{name}.pos"] for name in self.JOINT_NAMES])

    def _position_to_action(self, position: np.ndarray) -> dict[str, float]:
        return {f"{name}.pos": float(position[i]) for i, name in enumerate(self.JOINT_NAMES)}

    def set_goal_position_degrees(self, goal_degrees: np.ndarray, verbose: bool = False):
        """Move to goal by sending velocity-limited incremental steps until within tolerance."""
        goal = np.array(goal_degrees, dtype=np.float64)
        if len(goal) != len(self.JOINT_NAMES):
            raise ValueError(f"Expected {len(self.JOINT_NAMES)} joint values, got {len(goal)}")

        current = self.get_current_position_degrees()

        while True:
            diff = goal - current
            max_diff = np.max(np.abs(diff))

            if max_diff < self.POSITION_TOLERANCE_DEG:
                break

            step = np.clip(diff, -self.max_step, self.max_step)
            next_position = current + step

            if verbose:
                print(f"Current: {current.round(1)} -> Next: {next_position.round(1)} (max diff: {max_diff:.1f})")

            self._robot.send_action(self._position_to_action(next_position))

            time.sleep(self.dt)
            current = self.get_current_position_degrees()

        self._robot.send_action(self._position_to_action(goal))

        if verbose:
            print(f"Reached goal: {goal.round(1)}")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False


def main():
    HOME_POSITION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 50.0])

    config = SlowRobotConfig(
        port="/dev/tty.usbmodem5AB01576941",
        robot_id="right",
        max_angular_velocity_deg_per_sec=360.0,
        control_frequency_hz=50.0,
        calibration_dir=Path("./robot_calibration_data"),
    )

    with SlowRobot(config) as robot:
        print("Connected to robot")

        initial_position = robot.get_current_position_degrees()
        print(f"Initial position: {initial_position.round(1)}")

        print("\n--- Moving to HOME position ---")
        robot.set_goal_position_degrees(HOME_POSITION, verbose=True)

        time.sleep(1.0)

        print("\n--- Moving back to initial position ---")
        robot.set_goal_position_degrees(initial_position, verbose=True)

        print("\nDone!")


if __name__ == "__main__":
    main()
