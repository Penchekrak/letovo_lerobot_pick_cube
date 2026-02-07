import numpy as np

L1 = 0.1159  # sqrt(0.11257² + 0.028²) — effective shoulder-to-elbow
L2 = 0.1350  # sqrt(0.1349² + 0.0052²) — effective elbow-to-wrist
BASE_OFFSET = np.array([0.0388353, 0.0, 0.0624])

THETA1_OFF = np.arctan2(0.028, 0.11257)
THETA2_OFF = np.arctan2(0.0052, 0.1349) + THETA1_OFF

D_MIN = abs(L1 - L2)
D_MAX = L1 + L2


def inverse_kinematics_downward_gripper(
    x: float, y: float, z: float, xy_angle_deg: float = 0.0, gripper_deg: float = 50.0,
) -> np.ndarray:
    """Solve IK for a 5-DOF arm with the gripper pointing straight down.

    Computes j1..j4 so the wrist reaches (x, y, z) with a vertical gripper,
    then sets j5 (wrist roll) to achieve the desired world-frame yaw:
        j5 = xy_angle_deg - j1
    so that j1 + j5 equals the requested orientation.

    Returns [j1, j2, j3, j4, j5, gripper] in degrees.
    """
    bx, by, bz = BASE_OFFSET

    j1_rad = np.arctan2(y - by, x - bx)

    x_tilde = x - bx
    y_tilde = y - by
    z_tilde = z - bz

    r = np.sqrt(x_tilde**2 + y_tilde**2)
    d = np.sqrt(r**2 + z_tilde**2)
    d = np.clip(d, D_MIN, D_MAX)

    cos_theta3 = (L1**2 + L2**2 - d**2) / (2 * L1 * L2)
    cos_theta3 = np.clip(cos_theta3, -1.0, 1.0)
    theta3 = np.arccos(cos_theta3)

    beta = np.arctan2(z_tilde, r)
    gamma = np.arctan2(L2 * np.sin(theta3), L1 + L2 * np.cos(theta3))
    theta2 = beta + gamma

    j2_deg = 90.0 - np.degrees(theta2 + THETA1_OFF)
    j3_deg = np.degrees(theta3 + THETA2_OFF) - 90.0

    phi_forearm = theta2 - theta3
    j4_deg = np.degrees(-np.pi / 2 - phi_forearm)

    j1_deg = np.degrees(j1_rad)
    j5_deg = xy_angle_deg - j1_deg

    return np.array([j1_deg, j2_deg, j3_deg, j4_deg, j5_deg, gripper_deg])
