import cv2
import numpy as np

BOARD_SIZE = 800
COARSE_SIZE = 960
COARSE_PAD = 80


def create_default_camera_params(frame_shape):
    h, w = frame_shape[:2]
    focal = float(max(w, h))
    camera_matrix = np.array([
        [focal, 0.0, w / 2.0],
        [0.0, focal, h / 2.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)
    dist_coeffs = np.zeros((5, 1), dtype=np.float32)
    return camera_matrix, dist_coeffs


def save_calibration(camera_matrix, dist_coeffs, homography, corners, output_path='calibration.npz'):
    np.savez(
        output_path,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        homography=homography,
        corners=corners
    )


def preprocess_frame(frame, camera_matrix=None, dist_coeffs=None):
    if camera_matrix is not None and dist_coeffs is not None:
        frame = cv2.undistort(frame, camera_matrix, dist_coeffs)
    return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)


def order_corners(pts):
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)]
    ], dtype=np.float32)