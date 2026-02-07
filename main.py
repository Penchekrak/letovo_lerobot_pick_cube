import enum
from pathlib import Path

import cv2
import numpy as np

from camera_feed import (
    FisheyeUndistorter,
    load_calibration,
    detect_aruco_markers,
    estimate_aruco_poses,
    ARUCO_MARKER_SIDE_M,
)
from slow_robot import SlowRobot, SlowRobotConfig
from kinematics import inverse_kinematics_downward_gripper

CAMERA_SOURCE = 1
CALIBRATION_PATH = "camera_calibration_data/cam3.json"
ROBOT_PORT = "/dev/tty.usbmodem5AB01576941"
ROBOT_ID = "right"
ROBOT_CALIBRATION_DIR = Path("./robot_calibration_data")

HOME_POSE = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 50.0])
BASE_MARKER_ID = 0
OBJECT_MARKER_ID = 1
HOVER_HEIGHT_M = 0.20
GRASP_Z_OFFSET = 0.16
GRIPPER_OPEN = 50.0
GRIPPER_CLOSED = -10.0
BASE_MARKER_OFFSET = np.array([-0.00526, 0.0, 0.0697])
MARKER_YAW_OFFSET = 0.0
MARKER_Y_SIGN = -1.0


class State(enum.Enum):
    LOOKING_FOR_BASE = "looking_for_base"
    BASE_FOUND = "base_found"
    LOOKING_FOR_OBJECT = "looking_for_object"
    MOVING_ABOVE = "moving_above"
    DESCENDING = "descending"
    GRASPING = "grasping"
    DONE = "done"


def find_marker_pose(
    frame: np.ndarray,
    undistorter: FisheyeUndistorter,
    target_id: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Undistort frame and return (rvec, tvec) for target_id, or None if not found."""
    undistorted = undistorter.undistort(frame)
    corners, ids = detect_aruco_markers(undistorted, target_ids={target_id})
    if len(corners) == 0:
        return None
    K_rect = undistorter.rectified_camera_matrix
    rvecs, tvecs = estimate_aruco_poses(
        corners, K_rect, ARUCO_MARKER_SIDE_M, dist_coeffs=np.zeros((4, 1))
    )
    idx = list(ids.flatten()).index(target_id)
    return rvecs[idx], tvecs[idx]


def rotation_z(angle_rad: float) -> np.ndarray:
    """3x3 rotation matrix around Z axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ])


def camera_point_to_robot_frame(
    p_camera: np.ndarray,
    R_cam_marker: np.ndarray,
    t_cam_marker: np.ndarray,
) -> np.ndarray:
    """Transform a 3D point from camera frame to robot base frame via the base marker."""
    p_in_marker = R_cam_marker.T @ (p_camera - t_cam_marker)
    p_in_marker[1] *= MARKER_Y_SIGN
    R_yaw = rotation_z(MARKER_YAW_OFFSET)
    return BASE_MARKER_OFFSET + R_yaw @ p_in_marker


def object_xy_angle_in_robot_frame(
    R_obj_cam: np.ndarray,
    R_base_cam: np.ndarray,
) -> float:
    """Compute object yaw in robot XY plane from camera-frame rotation matrices."""
    R_rel = R_base_cam.T @ R_obj_cam
    angle = np.arctan2(R_rel[1, 0], R_rel[0, 0])
    return MARKER_Y_SIGN * angle + MARKER_YAW_OFFSET


def annotate_and_show(
    frame: np.ndarray,
    undistorter: FisheyeUndistorter,
    state: State,
    target_id: int | None = None,
) -> bool:
    """Undistort, detect markers, draw overlays, and display. Returns True if user pressed 'q'."""
    undistorted = undistorter.undistort(frame)
    corners, ids = detect_aruco_markers(undistorted)
    if len(corners) > 0:
        cv2.aruco.drawDetectedMarkers(undistorted, corners, ids)
        K_rect = undistorter.rectified_camera_matrix
        rvecs, tvecs = estimate_aruco_poses(
            corners, K_rect, ARUCO_MARKER_SIDE_M, dist_coeffs=np.zeros((4, 1))
        )
        for rvec, tvec in zip(rvecs, tvecs):
            cv2.drawFrameAxes(
                undistorted, K_rect, np.zeros((4, 1)), rvec, tvec, ARUCO_MARKER_SIDE_M
            )
    label = f"State: {state.value}"
    if target_id is not None:
        label += f"  |  looking for id={target_id}"
    cv2.putText(undistorted, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("main", undistorted)
    return (cv2.waitKey(1) & 0xFF) == ord("q")


def scan_for_marker(
    cap: cv2.VideoCapture,
    undistorter: FisheyeUndistorter,
    state: State,
    target_id: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read frames in a loop until target_id is detected. Returns (rvec, tvec) or None on quit."""
    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")
        if annotate_and_show(frame, undistorter, state, target_id):
            return None
        result = find_marker_pose(frame, undistorter, target_id)
        if result is not None:
            return result


def main():
    K, D = load_calibration(CALIBRATION_PATH)
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Failed to read from camera")
    h, w = frame.shape[:2]
    undistorter = FisheyeUndistorter(K, D, (w, h))

    robot_config = SlowRobotConfig(
        port=ROBOT_PORT,
        robot_id=ROBOT_ID,
        max_angular_velocity_deg_per_sec=360.0,
        control_frequency_hz=50.0,
        calibration_dir=ROBOT_CALIBRATION_DIR,
    )

    def grab_and_show(current_state: State, target_id: int | None = None) -> bool:
        ok, frm = cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")
        return annotate_and_show(frm, undistorter, current_state, target_id)

    state = State.LOOKING_FOR_BASE
    R_base: np.ndarray | None = None
    t_base: np.ndarray | None = None
    object_pos_robot: np.ndarray | None = None
    object_xy_angle_rad: float = 0.0

    with SlowRobot(robot_config) as robot:
        initial_pose = robot.get_current_position_degrees()
        print(f"Initial pose: {initial_pose.round(1)}")

        while state != State.DONE:

            if state == State.LOOKING_FOR_BASE:
                print(f"\n[{state.value}] Moving to HOME pose...")
                robot.set_goal_position_degrees(HOME_POSE)
                print(f"[{state.value}] At HOME. Scanning for base marker (id={BASE_MARKER_ID})...")

                result = scan_for_marker(cap, undistorter, state, BASE_MARKER_ID)
                if result is None:
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                rvec, tvec = result
                R_base, _ = cv2.Rodrigues(rvec)
                t_base = tvec.flatten()
                print(f"  Base marker detected! tvec={t_base.round(4)}")
                state = State.BASE_FOUND

            elif state == State.BASE_FOUND:
                print(f"\n[{state.value}] Camera-to-marker transform stored.")
                print(f"  R_cam_marker:\n{R_base.round(4)}")
                print(f"  t_cam_marker: {t_base.round(4)}")
                print(f"  Marker offset in robot frame: {BASE_MARKER_OFFSET}")
                print(f"[{state.value}] Returning to initial pose...")
                robot.set_goal_position_degrees(initial_pose)
                grab_and_show(state)
                print(f"[{state.value}] At initial pose.")
                state = State.LOOKING_FOR_OBJECT

            elif state == State.LOOKING_FOR_OBJECT:
                print(f"[{state.value}] Scanning for object marker (id={OBJECT_MARKER_ID})...")

                result = scan_for_marker(cap, undistorter, state, OBJECT_MARKER_ID)
                if result is None:
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                rvec_obj, tvec_obj = result
                t_obj_cam = tvec_obj.flatten()
                R_obj_cam, _ = cv2.Rodrigues(rvec_obj)
                object_pos_robot = camera_point_to_robot_frame(
                    t_obj_cam, R_base, t_base,
                )
                object_xy_angle_rad = object_xy_angle_in_robot_frame(
                    R_obj_cam, R_base,
                )
                print(f"  Object marker detected! tvec_cam={t_obj_cam.round(4)}")
                print(f"  Object in robot frame: {object_pos_robot.round(4)}")
                print(f"  Object XY angle: {np.degrees(object_xy_angle_rad):.1f} deg")
                state = State.MOVING_ABOVE

            elif state == State.MOVING_ABOVE:
                target_x = object_pos_robot[0]
                target_y = object_pos_robot[1]
                target_z = HOVER_HEIGHT_M

                xy_angle_deg = np.degrees(object_xy_angle_rad)
                print(f"\n[{state.value}] Object in robot frame: {object_pos_robot.round(4)}")
                print(f"  IK target: x={target_x:.4f}, y={target_y:.4f}, z={target_z:.4f}, xy_angle={xy_angle_deg:.1f}")
                joint_angles = inverse_kinematics_downward_gripper(
                    target_x, target_y, target_z,
                    xy_angle_deg=xy_angle_deg, gripper_deg=GRIPPER_OPEN,
                )
                print(f"  IK solution (deg): {joint_angles.round(1)}")

                if np.any(np.isnan(joint_angles)) or np.any(np.isinf(joint_angles)):
                    print("  ERROR: IK produced invalid angles, aborting move.")
                    state = State.DONE
                    continue

                current_pos = robot.get_current_position_degrees()
                print(f"  Current position: {current_pos.round(1)}")
                print("  Moving robot above object...")
                robot.set_goal_position_degrees(joint_angles)
                grab_and_show(state)

                final_pos = robot.get_current_position_degrees()
                print(f"  Final position:  {final_pos.round(1)}")
                state = State.DONE

        print(f"\n[{state.value}] Hovering above object. Done!")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
