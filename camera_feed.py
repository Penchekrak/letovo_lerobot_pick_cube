import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ARUCO_DICT_6X6 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
ARUCO_DETECTOR = cv2.aruco.ArucoDetector(
    ARUCO_DICT_6X6, cv2.aruco.DetectorParameters()
)
TARGET_ARUCO_IDS = {0, 1}
ARUCO_MARKER_SIDE_M = 0.03


def load_calibration(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load fisheye camera intrinsic K and distortion D from a JSON file."""
    with open(path) as f:
        data = json.load(f)
    K = np.array(data["intrinsic"], dtype=np.float64)
    D = np.array(data["distortion"], dtype=np.float64)
    if D.ndim == 1:
        D = D.reshape(-1, 1)
    return K, D


class FisheyeUndistorter:
    """Lazily computes a rectified camera matrix and undistorts fisheye frames."""

    def __init__(
        self,
        intrinsic: np.ndarray,
        distortion: np.ndarray,
        image_size: tuple[int, int],
        balance: float = 0.0,
    ):
        self.intrinsic = np.asarray(intrinsic, dtype=np.float64)
        self.distortion = np.asarray(distortion, dtype=np.float64)
        if self.distortion.ndim == 1:
            self.distortion = self.distortion.reshape(-1, 1)
        self.image_size = image_size
        self._new_K: np.ndarray | None = None
        self._balance = balance

    def _ensure_new_K(self) -> np.ndarray:
        if self._new_K is None:
            self._new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                self.intrinsic,
                self.distortion,
                self.image_size,
                np.eye(3),
                balance=self._balance,
                fov_scale=1.0,
            )
        return self._new_K

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        """Remove fisheye distortion. Recomputes the rectified matrix if frame size changed."""
        h, w = frame.shape[:2]
        if (w, h) != self.image_size:
            self.image_size = (w, h)
            self._new_K = None
        Knew = self._ensure_new_K()
        return cv2.fisheye.undistortImage(
            frame, self.intrinsic, self.distortion, Knew=Knew
        )

    @property
    def rectified_camera_matrix(self) -> np.ndarray:
        return self._ensure_new_K()


@lru_cache(maxsize=4)
def _get_marker_obj_points(side: float) -> np.ndarray:
    half = side / 2.0
    return np.array([
        [-half,  half, 0],
        [ half,  half, 0],
        [ half, -half, 0],
        [-half, -half, 0],
    ], dtype=np.float64)


def estimate_aruco_poses(
    corners_list: list[np.ndarray],
    camera_matrix: np.ndarray,
    marker_side_m: float = ARUCO_MARKER_SIDE_M,
    dist_coeffs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run solvePnP on each detected marker and return (rvecs, tvecs) arrays."""
    if dist_coeffs is None:
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    obj_points = _get_marker_obj_points(marker_side_m)
    rvecs = []
    tvecs = []
    for corners in corners_list:
        img_pts = corners.reshape(-1, 2).astype(np.float64)
        _, rvec, tvec = cv2.solvePnP(obj_points, img_pts, camera_matrix, dist_coeffs)
        rvecs.append(rvec.reshape(1, 3))
        tvecs.append(tvec.reshape(1, 3))
    return np.array(rvecs), np.array(tvecs)


def detect_aruco_markers(
    frame: np.ndarray,
    detector: cv2.aruco.ArucoDetector = ARUCO_DETECTOR,
    target_ids: set[int] | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Detect ArUco markers and return only those whose IDs are in target_ids."""
    target_ids = target_ids or TARGET_ARUCO_IDS
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners_list, ids_list, _ = detector.detectMarkers(gray)
    if ids_list is None or len(ids_list) == 0:
        return [], np.array([], dtype=np.int32)
    ids_flat = ids_list.flatten()
    filtered_corners = [c for c, i in zip(corners_list, ids_flat) if i in target_ids]
    filtered_ids = np.array([i for i in ids_flat if i in target_ids], dtype=np.int32)
    if len(filtered_ids) == 0:
        return [], np.array([], dtype=np.int32)
    return filtered_corners, filtered_ids.reshape(-1, 1)


def _parse_source(value: str) -> int | str:
    if value.isdigit():
        return int(value)
    return value


def run_feed_demo(
    source: int | str,
    calibration_path: str | Path,
    show_side_by_side: bool = True,
) -> None:
    """Open camera, undistort frames, detect/annotate ArUco markers, and display live."""
    K, D = load_calibration(calibration_path)
    cap = cv2.VideoCapture(source)
    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Failed to read from video source")
        h, w = frame.shape[:2]
        undistorter = FisheyeUndistorter(K, D, (w, h))

        while True:
            ok, frame = cap.read()
            if not ok:
                break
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
            if show_side_by_side:
                display = np.vstack((frame, undistorted))
            else:
                display = undistorted
            cv2.imshow("camera_feed", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=_parse_source, default=0, help="Camera device index or video path")
    parser.add_argument(
        "--calibration",
        type=str,
        default="camera_calibration_data/cam1.json",
        help="Path to calibration JSON",
    )
    parser.add_argument(
        "--no-side-by-side",
        action="store_true",
        help="Show only processed feed",
    )
    args = parser.parse_args()
    run_feed_demo(
        args.source,
        args.calibration,
        show_side_by_side=not args.no_side_by_side,
    )
