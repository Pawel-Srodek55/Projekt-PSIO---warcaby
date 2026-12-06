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

def _detect_light_squares_box(equalized):
    h, w = equalized.shape[:2]
    frame_area = float(w * h)
    blurred = cv2.GaussianBlur(equalized, (5, 5), 0)

    block_size = max(51, (min(w, h) // 12) | 1)
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, -12
    )
    cleaned = cv2.morphologyEx(
        adaptive, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    )
    cleaned = cv2.morphologyEx(
        cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    )

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_sq_area = 0.0018 * frame_area
    max_sq_area = 0.025 * frame_area

    square_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_sq_area < area < max_sq_area):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / float(bh) if bh > 0 else 0.0
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        solidity = area / hull_area if hull_area > 0 else 0.0
        if 0.65 <= aspect <= 1.50 and solidity > 0.80:
            square_contours.append(cnt)

    if len(square_contours) >= 12:
        all_pts = np.vstack(square_contours)
        rect_box = cv2.minAreaRect(all_pts)
        return cv2.boxPoints(rect_box).astype(np.float32)

    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 45))
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if 0.20 * frame_area < cv2.contourArea(c) < 0.85 * frame_area]
    if not valid:
        raise RuntimeError("Nie udalo sie automatycznie wykryc warcabnicy.")
    rect_box = cv2.minAreaRect(max(valid, key=cv2.contourArea))
    return cv2.boxPoints(rect_box).astype(np.float32)


def _fit_9_grid_lines(profile_1d, expected_start=COARSE_PAD, expected_end=COARSE_SIZE - COARSE_PAD):
    smooth = np.convolve(profile_1d, [0.15, 0.7, 0.15], mode='same')
    expected_span = float(expected_end - expected_start)
    best_score = -1e9
    best_pair = (expected_start, expected_end)

    for p0 in range(max(10, expected_start - 55), expected_start + 55):
        for p1 in range(expected_end - 55, min(len(profile_1d) - 10, expected_end + 55)):
            idx = np.rint(np.linspace(p0, p1, 9)).astype(np.int32)
            span_penalty = 0.02 * abs((p1 - p0) - expected_span)
            score = float(smooth[idx].mean()) - span_penalty
            if score > best_score:
                best_score = score
                best_pair = (p0, p1)

    return float(best_pair[0]), float(best_pair[1])


def _line_intersection(p1, p2, p3, p4):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return np.array([x1, y3], dtype=np.float32)

    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return np.array([px, py], dtype=np.float32)