import os
from collections import deque, Counter
import cv2
import numpy as np

BOARD_SIZE = 800
COARSE_SIZE = 960
COARSE_PAD = 80
MAX_PIECES_PER_SIDE = 12

EMPTY = 'empty'
WHITE_PAWN = 'white_pawn'
BLACK_PAWN = 'black_pawn'
WHITE_KING = 'white_king'
BLACK_KING = 'black_king'

WHITE_PIECES = (WHITE_PAWN, WHITE_KING)
BLACK_PIECES = (BLACK_PAWN, BLACK_KING)

PIECE_COLORS = {
    WHITE_PAWN: (80, 180, 255),
    WHITE_KING: (0, 230, 255),
    BLACK_PAWN: (70, 70, 240),
    BLACK_KING: (220, 60, 220),
}

PIECE_SHORT = {
    WHITE_PAWN: 'BR',
    WHITE_KING: 'BR-K',
    BLACK_PAWN: 'BL',
    BLACK_KING: 'BL-K',
}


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


def create_undistort_maps(frame_shape, camera_matrix, dist_coeffs):
    if not np.any(dist_coeffs):
        return None

    h, w = frame_shape[:2]
    return cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, None, camera_matrix, (w, h), cv2.CV_16SC2
    )


def preprocess_frame(frame, camera_matrix=None, dist_coeffs=None, *, undistort_maps=None):
    if undistort_maps is not None:
        frame = cv2.remap(frame, *undistort_maps, interpolation=cv2.INTER_LINEAR)
    elif camera_matrix is not None and dist_coeffs is not None and np.any(dist_coeffs):
        frame = cv2.undistort(frame, camera_matrix, dist_coeffs)
    return frame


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


def _refine_trapezoid_corners(warped_eq):
    gx = np.abs(cv2.Sobel(warped_eq, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(warped_eq, cv2.CV_32F, 0, 1, ksize=3))

    bh_v = cv2.morphologyEx(warped_eq, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))).astype(np.float32)
    bh_h = cv2.morphologyEx(warped_eq, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11))).astype(np.float32)

    energy_x = gx + 1.5 * bh_v
    energy_y = gy + 1.5 * bh_h

    pad = COARSE_PAD + 15
    mid = COARSE_SIZE // 2

    prof_x_top = energy_x[pad:mid, :].mean(axis=0)
    prof_x_bot = energy_x[mid:COARSE_SIZE - pad, :].mean(axis=0)
    x_top_0, x_top_8 = _fit_9_grid_lines(prof_x_top)
    x_bot_0, x_bot_8 = _fit_9_grid_lines(prof_x_bot)
    y_top_ref = 0.5 * (pad + mid)
    y_bot_ref = 0.5 * (mid + COARSE_SIZE - pad)

    prof_y_left = energy_y[:, pad:mid].mean(axis=1)
    prof_y_right = energy_y[:, mid:COARSE_SIZE - pad].mean(axis=1)
    y_left_0, y_left_8 = _fit_9_grid_lines(prof_y_left)
    y_right_0, y_right_8 = _fit_9_grid_lines(prof_y_right)
    x_left_ref = 0.5 * (pad + mid)
    x_right_ref = 0.5 * (mid + COARSE_SIZE - pad)

    c_a8 = _line_intersection((x_top_0, y_top_ref), (x_bot_0, y_bot_ref), (x_left_ref, y_left_0), (x_right_ref, y_right_0))
    c_h8 = _line_intersection((x_top_8, y_top_ref), (x_bot_8, y_bot_ref), (x_left_ref, y_left_0), (x_right_ref, y_right_0))
    c_h1 = _line_intersection((x_top_8, y_top_ref), (x_bot_8, y_bot_ref), (x_left_ref, y_left_8), (x_right_ref, y_right_8))
    c_a1 = _line_intersection((x_top_0, y_top_ref), (x_bot_0, y_bot_ref), (x_left_ref, y_left_8), (x_right_ref, y_right_8))

    return np.array([c_a8, c_h8, c_h1, c_a1], dtype=np.float32)


def find_board_homography(frame, board_size=BOARD_SIZE):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    equalized = clahe.apply(gray)

    coarse_corners = order_corners(_detect_light_squares_box(equalized))
    coarse_dst = np.array([
        [COARSE_PAD, COARSE_PAD],
        [COARSE_SIZE - COARSE_PAD, COARSE_PAD],
        [COARSE_SIZE - COARSE_PAD, COARSE_SIZE - COARSE_PAD],
        [COARSE_PAD, COARSE_SIZE - COARSE_PAD]
    ], dtype=np.float32)

    current_corners = coarse_corners
    for _ in range(2):
        H_step = cv2.getPerspectiveTransform(current_corners, coarse_dst)
        warped_eq = cv2.warpPerspective(equalized, H_step, (COARSE_SIZE, COARSE_SIZE))
        refined_warped = _refine_trapezoid_corners(warped_eq)
        H_inv = np.linalg.inv(H_step)
        current_corners = order_corners(cv2.perspectiveTransform(refined_warped[None, :, :], H_inv)[0])

    dst_corners = np.array([
        [0, 0],
        [board_size - 1, 0],
        [board_size - 1, board_size - 1],
        [0, board_size - 1]
    ], dtype=np.float32)

    H = cv2.getPerspectiveTransform(current_corners, dst_corners)
    return H, current_corners


def detect_active_parity(ref_frame, H, board_size=BOARD_SIZE):
    board_8x8 = cv2.warpPerspective(ref_frame, H, (board_size, board_size))
    gray = cv2.cvtColor(board_8x8, cv2.COLOR_BGR2GRAY)
    cell_size = board_size // 8
    luma_by_parity = {0: [], 1: []}

    for r in range(8):
        for c in range(8):
            x1, y1 = c * cell_size, r * cell_size
            roi = gray[y1 + 10:y1 + cell_size - 10, x1 + 10:x1 + cell_size - 10]
            luma_by_parity[(r + c) % 2].append(float(np.percentile(roi, 75)))

    return 0 if np.mean(luma_by_parity[0]) < np.mean(luma_by_parity[1]) else 1


def normalize_board_illumination(board_8x8, active_parity=1):
    h, w = board_8x8.shape[:2]
    cell_h, cell_w = h // 8, w // 8
    pad_y, pad_x = max(10, cell_h // 6), max(10, cell_w // 6)

    grid = np.zeros((8, 8, 3), dtype=np.float32)
    known = np.zeros((8, 8), dtype=bool)

    for r in range(8):
        for c in range(8):
            if (r + c) % 2 != active_parity:
                y1, y2 = r * cell_h + pad_y, (r + 1) * cell_h - pad_y
                x1, x2 = c * cell_w + pad_x, (c + 1) * cell_w - pad_x
                patch = board_8x8[y1:y2, x1:x2].reshape(-1, 3)
                grid[r, c] = np.median(patch, axis=0)
                known[r, c] = True

    for r in range(8):
        for c in range(8):
            if not known[r, c]:
                neighbors = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8 and known[nr, nc]:
                        neighbors.append(grid[nr, nc])
                grid[r, c] = np.mean(neighbors, axis=0)

    illum_map = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    target_bgr = np.mean(grid[known], axis=0)
    # Reuse the full-size buffer for the gain and then the normalized pixels.
    np.maximum(illum_map, 25.0, out=illum_map)
    np.divide(target_bgr, illum_map, out=illum_map)
    np.multiply(board_8x8, illum_map, out=illum_map, dtype=np.float32)
    return np.clip(illum_map, 0, 255, out=illum_map).astype(np.uint8)


def warp_and_split_board(frame, H, board_size=BOARD_SIZE, active_parity=1):
    raw_board = cv2.warpPerspective(frame, H, (board_size, board_size))
    board_8x8 = normalize_board_illumination(raw_board, active_parity=active_parity)
    return board_8x8, split_board(board_8x8, active_parity=active_parity)


def split_board(board_8x8, active_parity=1):
    cell_size = board_8x8.shape[0] // 8
    fields = {}

    for r in range(8):
        for c in range(8):
            x1, y1 = c * cell_size, r * cell_size
            x2, y2 = x1 + cell_size, y1 + cell_size
            field_name = f"{chr(ord('a') + c)}{8 - r}"
            fields[field_name] = {
                'roi': board_8x8[y1:y2, x1:x2],
                'bbox': (x1, y1, x2, y2),
                'row': r,
                'col': c,
                'is_dark': (r + c) % 2 == active_parity,
                'piece': EMPTY,
                'conf': 0.0,
                'center': (cell_size // 2, cell_size // 2)
            }

    return fields


def calibrate_piece_colors(ref_frame, H, active_parity=1, board_size=BOARD_SIZE):
    _, fields = warp_and_split_board(ref_frame, H, board_size=board_size, active_parity=active_parity)

    empty_vals = []
    black_samples = []
    brown_samples = []

    for info in fields.values():
        if not info['is_dark']:
            continue
        roi = info['roi']
        r_idx = info['row']
        bgr = roi.astype(np.float32)
        val = np.max(bgr, axis=2)
        chroma = val - np.min(bgr, axis=2)
        h, w = roi.shape[:2]

        if r_idx in (3, 4):
            empty_vals.append(float(np.median(val[15:h - 15, 15:w - 15])))
        elif r_idx in (0, 1, 2):
            mask = (val[8:h - 8, 8:w - 8] < 36.0) & (chroma[8:h - 8, 8:w - 8] <= 18.0)
            if np.count_nonzero(mask) >= 700:
                sub_bgr = bgr[8:h - 8, 8:w - 8][mask]
                sub_val = val[8:h - 8, 8:w - 8][mask]
                black_samples.append((np.median(sub_bgr, axis=0), float(np.percentile(sub_val, 25))))
        elif r_idx in (5, 6, 7):
            b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
            b_score = (r - b) + 0.8 * (r - g)
            mask = (
                (b_score[6:h - 6, 6:w - 6] > 18.0)
                & ((r[6:h - 6, 6:w - 6] - b[6:h - 6, 6:w - 6]) > 10.0)
                & (val[6:h - 6, 6:w - 6] < 130.0)
            )
            if np.count_nonzero(mask) >= 700:
                sub_bgr = bgr[6:h - 6, 6:w - 6][mask]
                sub_score = b_score[6:h - 6, 6:w - 6][mask]
                sub_val = val[6:h - 6, 6:w - 6][mask]
                brown_samples.append((
                    np.median(sub_bgr, axis=0),
                    float(np.median(sub_score)),
                    float(np.percentile(sub_val, 75))
                ))

    empty_val = float(np.median(empty_vals)) if empty_vals else 52.0
    if black_samples:
        black_bgr = np.median([s[0] for s in black_samples], axis=0)
        black_q25 = float(np.median([s[1] for s in black_samples]))
    else:
        black_bgr = np.array([18.0, 18.0, 18.0], dtype=np.float32)
        black_q25 = 18.0

    if brown_samples:
        brown_bgr = np.median([s[0] for s in brown_samples], axis=0)
        brown_score = float(np.median([s[1] for s in brown_samples]))
        brown_val = float(np.median([s[2] for s in brown_samples]))
    else:
        brown_bgr = np.array([38.0, 48.0, 72.0], dtype=np.float32)
        brown_score = 34.0
        brown_val = 80.0

    return {
        'empty_val': empty_val,
        'black_bgr': black_bgr,
        'black_q25': black_q25,
        'brown_bgr': brown_bgr,
        'brown_score': brown_score,
        'brown_val': brown_val,
        'max_white': MAX_PIECES_PER_SIDE,
        'max_black': MAX_PIECES_PER_SIDE,
    }


def load_piece_detector(model_path='best.pt'):
    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        try:
            from ultralytics import YOLO
            return YOLO(model_path)
        except Exception as exc:
            print(f"[INFO] Nie zaladowano YOLO ({exc}), uzywam klasycznej analizy obrazu.")
    return None


def classify_piece_shape(roi, center, is_light, interior=None):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - center[0], yy - center[1])
    core, ring_start, ring_end = (0.13, 0.22, 0.33) if is_light else (0.12, 0.18, 0.32)
    core_mask = dist <= core * w
    ring_mask = (dist >= ring_start * w) & (dist <= ring_end * w)
    if interior is not None:
        # A regular pawn also has a strong edge where it meets the board.
        core_mask &= interior
        ring_mask &= interior
    is_king = (
        np.any(core_mask) and np.any(ring_mask)
        and np.mean(lap[core_mask]) < 1.8 and np.mean(lap[ring_mask]) > 10.0
    )
    if is_light:
        return WHITE_KING if is_king else WHITE_PAWN
    return BLACK_KING if is_king else BLACK_PAWN


def _detect_brown_piece(roi, bgr, val, color_ref=None, margin=6):
    h, w = roi.shape[:2]
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]

    min_score = 18.0
    max_val = 128.0
    if color_ref is not None:
        min_score = float(np.clip(0.55 * color_ref['brown_score'], 16.0, 22.0))
        max_val = float(np.clip(color_ref.get('brown_val', 80.0) + 40.0, 110.0, 138.0))

    brown_score = (r - b) + 0.8 * (r - g)
    mask = np.zeros((h, w), dtype=np.uint8)
    inner = (
        (brown_score[margin:h - margin, margin:w - margin] > min_score)
        & ((r[margin:h - margin, margin:w - margin] - b[margin:h - margin, margin:w - margin]) > 10.0)
        & ((r[margin:h - margin, margin:w - margin] - g[margin:h - margin, margin:w - margin]) > 3.0)
        & (val[margin:h - margin, margin:w - margin] < max_val)
    )
    mask[margin:h - margin, margin:w - margin] = inner.astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    best_conf = -1.0
    best_center = None

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 900 or bw < 28 or bh < 28:
            continue
        aspect = bw / float(bh)
        if not (0.55 <= aspect <= 1.85):
            continue

        comp_bgr = np.median(bgr[labels == lbl], axis=0)
        if color_ref is not None:
            color_dist = float(np.linalg.norm(comp_bgr - color_ref['brown_bgr']))
        else:
            color_dist = 15.0

        conf = min(0.99, max(0.30, 0.82 + area / 12000.0 - 0.008 * color_dist))
        if conf > best_conf:
            best_conf = conf
            best_center = (int(round(centroids[lbl][0])), int(round(centroids[lbl][1])))

    if best_center is None:
        return None

    return classify_piece_shape(roi, best_center, is_light=True), best_conf, best_center


def _detect_black_piece(roi, bgr, val, color_ref=None, margin=8):
    h, w = roi.shape[:2]
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    chroma = val - np.minimum(np.minimum(b, g), r)

    if color_ref is not None:
        empty_val = color_ref['empty_val']
        black_q25 = color_ref['black_q25']
        val_thresh = float(np.clip(0.5 * (empty_val + black_q25) + 3.0, 22.0, empty_val - 10.0))
    else:
        val_thresh = 32.0

    mask = np.zeros((h, w), dtype=np.uint8)
    inner = (
        (val[margin:h - margin, margin:w - margin] < val_thresh)
        & (chroma[margin:h - margin, margin:w - margin] <= 18.0)
    )
    mask[margin:h - margin, margin:w - margin] = inner.astype(np.uint8) * 255

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    yy, xx = np.mgrid[:h, :w]
    best_area = 0
    best_center = None

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 900 or bw < 34 or bh < 34:
            continue
        aspect = bw / float(bh)
        if not (0.62 <= aspect <= 1.60):
            continue

        cx_cand = int(round(centroids[lbl][0]))
        cy_cand = int(round(centroids[lbl][1]))
        disk = np.hypot(xx - cx_cand, yy - cy_cand) <= 0.30 * w
        disk_vals = val[disk]

        q15 = float(np.percentile(disk_vals, 15))
        q90 = float(np.percentile(disk_vals, 90))
        if (q90 - q15) < 22.0:
            continue

        if area > best_area:
            best_area = area
            best_center = (cx_cand, cy_cand)

    if best_center is None:
        return None

    conf = min(0.99, 0.72 + best_area / 10000.0)
    return classify_piece_shape(roi, best_center, is_light=False), conf, best_center


def _classify_field_classic(roi, color_ref=None):
    bgr = roi.astype(np.float32)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    val = np.maximum(np.maximum(b, g), r)
    brown_res = _detect_brown_piece(roi, bgr, val, color_ref=color_ref)
    if brown_res is not None:
        return brown_res

    black_res = _detect_black_piece(roi, bgr, val, color_ref=color_ref)
    if black_res is not None:
        return black_res

    h, w = roi.shape[:2]
    return EMPTY, 0.92, (w // 2, h // 2)


def enforce_piece_count_limit(board_state, fields, max_white=MAX_PIECES_PER_SIDE, max_black=MAX_PIECES_PER_SIDE):
    for piece_group, limit in ((WHITE_PIECES, max_white), (BLACK_PIECES, max_black)):
        detected = [
            (fields[name].get('conf', 0.0), name)
            for name, label in board_state.items()
            if label in piece_group
        ]
        if len(detected) > limit:
            detected.sort(reverse=True)
            for _, drop_name in detected[limit:]:
                board_state[drop_name] = EMPTY
                fields[drop_name]['piece'] = EMPTY
                fields[drop_name]['conf'] = 0.0
    return board_state, fields


def detect_pieces(board_8x8, fields, yolo_model=None, color_ref=None, conf_thresh=0.45):
    board_state = {name: EMPTY for name in fields}
    cell_size = board_8x8.shape[0] // 8

    max_white = color_ref.get('max_white', MAX_PIECES_PER_SIDE) if color_ref else MAX_PIECES_PER_SIDE
    max_black = color_ref.get('max_black', MAX_PIECES_PER_SIDE) if color_ref else MAX_PIECES_PER_SIDE

    if yolo_model is not None:
        results = yolo_model.predict(board_8x8, conf=conf_thresh, verbose=False)[0]
        names_map = results.names

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            col = int(np.clip(cx // cell_size, 0, 7))
            row = int(np.clip(cy // cell_size, 0, 7))
            field_name = f"{chr(ord('a') + col)}{8 - row}"
            if not fields[field_name]['is_dark']:
                continue

            cls_name = str(names_map[int(box.cls[0])]).lower()
            conf = float(box.conf[0])
            if 'white' in cls_name or 'brown' in cls_name or 'braz' in cls_name or 'bial' in cls_name:
                label = WHITE_KING if ('king' in cls_name or 'damk' in cls_name) else WHITE_PAWN
            else:
                label = BLACK_KING if ('king' in cls_name or 'damk' in cls_name) else BLACK_PAWN

            if conf > fields[field_name]['conf']:
                fields[field_name]['piece'] = label
                fields[field_name]['conf'] = conf
                fields[field_name]['center'] = (int(cx - col * cell_size), int(cy - row * cell_size))
                board_state[field_name] = label
        return enforce_piece_count_limit(board_state, fields, max_white=max_white, max_black=max_black)

    for name, info in fields.items():
        if not info['is_dark']:
            continue
        label, conf, center_xy = _classify_field_classic(info['roi'], color_ref=color_ref)
        info['piece'] = label
        info['conf'] = conf
        info['center'] = center_xy
        board_state[name] = label

    return enforce_piece_count_limit(board_state, fields, max_white=max_white, max_black=max_black)


class BoardStateSmoother:
    def __init__(self, window_size=5, max_white=MAX_PIECES_PER_SIDE, max_black=MAX_PIECES_PER_SIDE):
        self.history = deque(maxlen=window_size)
        self.max_white = max_white
        self.max_black = max_black

    def update(self, board_state, fields):
        self.history.append({
            name: (label, fields[name]['conf'], fields[name]['center'])
            for name, label in board_state.items()
        })
        stable_state = {}
        for name in board_state:
            votes = Counter(frame_state[name][0] for frame_state in self.history)
            winner = votes.most_common(1)[0][0]
            _, conf, center = next(
                frame_state[name] for frame_state in reversed(self.history)
                if frame_state[name][0] == winner
            )
            stable_state[name] = winner
            fields[name]['piece'] = winner
            fields[name]['conf'] = conf
            fields[name]['center'] = center
        return enforce_piece_count_limit(stable_state, fields, max_white=self.max_white, max_black=self.max_black)


def draw_detected_pieces(vis_grid, fields, logical_state=None):
    """Draw detections, preferring the rules engine's king identity.

    This is only a display correction.  The game state itself is normalised
    and validated independently by the rules engine.
    """
    logical_state = logical_state or {}
    for name, info in fields.items():
        piece = info.get('piece', EMPTY)
        logical_piece = logical_state.get(name, EMPTY)
        if logical_piece == WHITE_KING and piece in (WHITE_PAWN, WHITE_KING):
            piece = WHITE_KING
        elif logical_piece == BLACK_KING and piece in (BLACK_PAWN, BLACK_KING):
            piece = BLACK_KING
        if piece == EMPTY:
            continue
        x1, y1, x2, y2 = info['bbox']
        off_x, off_y = info.get('center', ((x2 - x1) // 2, (y2 - y1) // 2))
        cx, cy = x1 + off_x, y1 + off_y
        radius = int(0.32 * (x2 - x1))
        color = PIECE_COLORS[piece]

        cv2.circle(vis_grid, (cx, cy), radius, color, 2)
        if piece in (WHITE_KING, BLACK_KING):
            cv2.circle(vis_grid, (cx, cy), max(4, radius - 7), color, 2)

        tag = PIECE_SHORT[piece]
        cv2.putText(vis_grid, tag, (cx - 14, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
    return vis_grid


# -----------------------------------------------------------------------------
# ETAP 3. Rekonstrukcja przebiegu partii warcabów
# Zasady: warcaby angielskie na planszy 8x8 (12 pionków na stronę).
# Pionki poruszają się i biją do przodu, damki o jedno pole po przekątnej
# w obu kierunkach. Bicie jest opcjonalne; pojedynczy skok może zakończyć ruch.
# Kolejne skoki są łączone w bicie wielokrotne, jeśli gracz je wykona.
# Po dojściu pionka do ostatniego rzędu następuje promocja.
# -----------------------------------------------------------------------------


def square_to_coords(square):
    """Convert notation (for example 'c3') to (row, column), top-left origin."""
    if not isinstance(square, str) or len(square) != 2:
        raise ValueError(f"Nieprawidlowe pole: {square!r}")
    file_name, rank_name = square[0].lower(), square[1]
    if file_name < 'a' or file_name > 'h' or rank_name < '1' or rank_name > '8':
        raise ValueError(f"Nieprawidlowe pole: {square!r}")
    return 8 - int(rank_name), ord(file_name) - ord('a')


def coords_to_square(row, col):
    """Convert (row, column), top-left origin, to notation (for example 'c3')."""
    if not (0 <= row < 8 and 0 <= col < 8):
        raise ValueError(f"Wspolrzedne poza plansza: {(row, col)}")
    return f"{chr(ord('a') + col)}{8 - row}"


def _piece_side(piece):
    if piece in WHITE_PIECES:
        return 'white'
    if piece in BLACK_PIECES:
        return 'black'
    return None


def _opposite_side(side):
    return 'black' if side == 'white' else 'white'


def _promotion_row(side):
    return 0 if side == 'white' else 7


def _king_for_side(side):
    return WHITE_KING if side == 'white' else BLACK_KING


def _normalise_board_state(board_state):
    """Return a logical 64-square position and apply mandatory promotion.

    Crown detection is deliberately not used here.  In this project a man is
    promoted by its destination square: a white man reaching rank 8 (row 0),
    or a black man reaching rank 1 (row 7), becomes a king automatically.
    This also corrects a camera classification that still calls the crowned
    piece a pawn.
    """
    state = {f'{chr(ord("a") + col)}{8 - row}': board_state.get(
        f'{chr(ord("a") + col)}{8 - row}', EMPTY
    ) for row in range(8) for col in range(8)}

    for square, piece in state.items():
        row, _ = square_to_coords(square)
        if piece == WHITE_PAWN and row == _promotion_row('white'):
            state[square] = WHITE_KING
        elif piece == BLACK_PAWN and row == _promotion_row('black'):
            state[square] = BLACK_KING
    return state


def _preserve_known_king_identity(observed_state, reference_state):
    """Keep a logically crowned piece a king if vision calls it a pawn.

    Once the rules engine has crowned a checker, its identity is permanent.
    The camera may fail to see the crown after it moves away from the back row;
    in that case the trusted logical state wins over the visual shape label.
    """
    state = _normalise_board_state(observed_state)
    if reference_state is None:
        return state

    for square, known_piece in reference_state.items():
        if known_piece == WHITE_KING and state[square] == WHITE_PAWN:
            state[square] = WHITE_KING
        elif known_piece == BLACK_KING and state[square] == BLACK_PAWN:
            state[square] = BLACK_KING
    return state


def _same_board_state(first, second):
    return all(first.get(square, EMPTY) == second.get(square, EMPTY)
               for square in first.keys() | second.keys())


def _capture_moves_for_piece(board_state, start_square, piece):
    """Generate capture routes for men and flying kings.

    Men capture one opposing piece by jumping over it in any diagonal
    direction (forward or backward). Kings are flying kings: they may cross
    any number of empty squares, capture the first opposing piece on a
    diagonal, and land on any empty square beyond it.

    Captures remain optional in this project's rule variant. Each jump is
    recorded as a possible stopping point, while longer continuations are
    explored as one multi-capture move.
    """
    side = _piece_side(piece)
    start_row, start_col = square_to_coords(start_square)
    results = []
    diagonal_directions = ((-1, -1), (-1, 1), (1, -1), (1, 1))

    def add_capture_step(current_state, row, col, current_piece,
                         landing_row, landing_col, captured_square,
                         path, captured, states_after, promoted):
        """Apply one capture and return the data needed for recursion."""
        current_square = coords_to_square(row, col)
        landing_square = coords_to_square(landing_row, landing_col)
        next_state = current_state.copy()
        next_state[current_square] = EMPTY
        next_state[captured_square] = EMPTY

        # A man reaching either far edge by a capture is crowned. This keeps
        # the ordinary forward promotion row, and additionally supports the
        # requested backward-capture promotion: white to rank 1, black to 8.
        capture_promotion = (
            current_piece in (WHITE_PAWN, BLACK_PAWN)
            and landing_row in (0, 7)
        )
        next_piece = _king_for_side(side) if capture_promotion else current_piece
        next_state[landing_square] = next_piece

        next_path = path + [landing_square]
        next_captured = captured + [captured_square]
        next_states = states_after + [next_state]
        next_promoted = promoted or capture_promotion

        results.append({
            'side': side,
            'from': start_square,
            'to': landing_square,
            'path': next_path,
            'captured': next_captured,
            'promotion': next_promoted,
            'states_after': next_states,
        })

        # If a man is crowned during a capture, it immediately continues as a
        # flying king. Captured pieces have already been removed from the
        # intermediate state, so they cannot be captured twice.
        explore(next_state, landing_row, landing_col, next_piece,
                next_path, next_captured, next_states, next_promoted)

    def explore(current_state, row, col, current_piece, path, captured,
                states_after, promoted):
        if current_piece in (WHITE_PAWN, BLACK_PAWN):
            # Men capture both forward and backward.
            for dr, dc in diagonal_directions:
                middle_row, middle_col = row + dr, col + dc
                landing_row, landing_col = row + 2 * dr, col + 2 * dc
                if not (0 <= middle_row < 8 and 0 <= middle_col < 8
                        and 0 <= landing_row < 8 and 0 <= landing_col < 8):
                    continue

                middle_square = coords_to_square(middle_row, middle_col)
                landing_square = coords_to_square(landing_row, landing_col)
                middle_piece = current_state.get(middle_square, EMPTY)
                if (_piece_side(middle_piece) != _opposite_side(side)
                        or current_state.get(landing_square, EMPTY) != EMPTY):
                    continue

                add_capture_step(
                    current_state, row, col, current_piece,
                    landing_row, landing_col, middle_square,
                    path, captured, states_after, promoted,
                )
            return

        # Flying king: scan each diagonal until the first occupied square.
        # If it is an opponent, every empty square beyond it is a valid
        # landing square; a second occupied square blocks the ray.
        for dr, dc in diagonal_directions:
            scan_row, scan_col = row + dr, col + dc
            while 0 <= scan_row < 8 and 0 <= scan_col < 8:
                scanned_square = coords_to_square(scan_row, scan_col)
                scanned_piece = current_state.get(scanned_square, EMPTY)
                if scanned_piece == EMPTY:
                    scan_row += dr
                    scan_col += dc
                    continue

                if _piece_side(scanned_piece) != _opposite_side(side):
                    break

                landing_row, landing_col = scan_row + dr, scan_col + dc
                while 0 <= landing_row < 8 and 0 <= landing_col < 8:
                    landing_square = coords_to_square(landing_row, landing_col)
                    if current_state.get(landing_square, EMPTY) != EMPTY:
                        break
                    add_capture_step(
                        current_state, row, col, current_piece,
                        landing_row, landing_col, scanned_square,
                        path, captured, states_after, promoted,
                    )
                    landing_row += dr
                    landing_col += dc
                break

    explore(board_state.copy(), start_row, start_col, piece,
            [start_square], [], [], False)
    return results


def generate_legal_moves(board_state, side_to_move=None):
    """Generate ordinary moves and captures for the selected side(s).

    Rules implemented for this 8x8 variant:
    - men move one diagonal square forward;
    - men capture one opponent in any diagonal direction;
    - kings move any distance along a clear diagonal;
    - flying kings capture the first opponent on a diagonal and may land on
      any free square beyond it;
    - captures are optional, and a capture route may end after any jump;
    - a man reaching its normal promotion edge on a quiet move is crowned;
      a man reaching either edge by capture is crowned and continues as a king.
    """
    state = _normalise_board_state(board_state)
    sides = (side_to_move,) if side_to_move in ('white', 'black') else ('white', 'black')
    moves = []
    diagonal_directions = ((-1, -1), (-1, 1), (1, -1), (1, 1))

    for side in sides:
        for square, piece in state.items():
            if _piece_side(piece) == side:
                moves.extend(_capture_moves_for_piece(state, square, piece))

        # Captures are optional: quiet moves remain available even if a
        # capture exists elsewhere on the board.
        forward = -1 if side == 'white' else 1
        for square, piece in state.items():
            if _piece_side(piece) != side:
                continue
            row, col = square_to_coords(square)
            if piece in (WHITE_PAWN, BLACK_PAWN):
                directions = ((forward, -1), (forward, 1))
                for dr, dc in directions:
                    target_row, target_col = row + dr, col + dc
                    if not (0 <= target_row < 8 and 0 <= target_col < 8):
                        continue
                    target = coords_to_square(target_row, target_col)
                    if state[target] != EMPTY:
                        continue

                    next_state = state.copy()
                    next_state[square] = EMPTY
                    promoted = target_row == _promotion_row(side)
                    next_state[target] = _king_for_side(side) if promoted else piece
                    moves.append({
                        'side': side,
                        'from': square,
                        'to': target,
                        'path': [square, target],
                        'captured': [],
                        'promotion': promoted,
                        'states_after': [next_state],
                    })
            else:
                # Flying king quiet moves: all empty squares along each ray.
                for dr, dc in diagonal_directions:
                    target_row, target_col = row + dr, col + dc
                    while 0 <= target_row < 8 and 0 <= target_col < 8:
                        target = coords_to_square(target_row, target_col)
                        if state[target] != EMPTY:
                            break
                        next_state = state.copy()
                        next_state[square] = EMPTY
                        next_state[target] = piece
                        moves.append({
                            'side': side,
                            'from': square,
                            'to': target,
                            'path': [square, target],
                            'captured': [],
                            'promotion': False,
                            'states_after': [next_state],
                        })
                        target_row += dr
                        target_col += dc
    return moves

def _changed_squares(before, after):
    return [square for square in before
            if before.get(square, EMPTY) != after.get(square, EMPTY)]


def format_move(move):
    """Create a readable move description in Polish."""
    separator = ' x ' if move['captured'] else ' -> '
    route = separator.join(move['path'])
    details = []
    if len(move['captured']) > 1:
        details.append(f"bicie wielokrotne: {len(move['captured'])}")
    elif move['captured']:
        details.append('bicie')
    if move['promotion']:
        details.append('promocja na damke')
    suffix = f" ({', '.join(details)})" if details else ''
    return f"{route}{suffix}"


class GameReconstructor:
    """Reconstruct consecutive turns from confirmed board states."""

    # One or two isolated wrong squares can occur when a piece is briefly
    # missed by the visual detector.  Such squares may be corrected only when
    # they are outside the squares changed by the candidate move.  A wrong
    # source, landing or captured square is never silently corrected.
    MAX_UNRELATED_DETECTION_ERRORS = 1

    def __init__(self, *, wait_for_start_position=False):
        self.initial_wait_for_start_position = wait_for_start_position
        self.wait_for_start_position = wait_for_start_position
        self.history = []
        self.unresolved = []
        self.previous_state = None
        self.side_to_move = None
        self.pending = []
        self.last_unrecognized_state = None

    def reset(self, *, wait_for_start_position=None):
        """Start a new recording/seek segment and clear reconstructed moves."""
        self.history.clear()
        self.unresolved.clear()
        self.previous_state = None
        self.side_to_move = None
        self.pending = []
        self.last_unrecognized_state = None
        self.wait_for_start_position = (
            self.initial_wait_for_start_position
            if wait_for_start_position is None else wait_for_start_position
        )

    def _ready_to_start(self, state):
        if not self.wait_for_start_position:
            return True
        white_count = sum(piece in WHITE_PIECES for piece in state.values())
        black_count = sum(piece in BLACK_PIECES for piece in state.values())
        # When an empty-board reference is used, do not mistake the empty board
        # or a partially arranged setup for the initial position of the game.
        return white_count >= 8 and black_count >= 8

    def _allowed_sides(self):
        if self.side_to_move in ('white', 'black'):
            return (self.side_to_move,)
        return ('white', 'black')

    def _match_expected_state(self, expected_state, observed_state):
        """Match a move state, applying known promotion identity first.

        If a candidate says a crowned king is on a square, a visual 'pawn'
        label on that same square is treated as the same logical king.  This
        lets promotion and later king moves work even without crown detection.
        """
        observed_state = _preserve_known_king_identity(
            observed_state, expected_state
        )
        mismatches = _changed_squares(expected_state, observed_state)
        if not mismatches:
            return True, []

        changed_by_move = set(_changed_squares(self.previous_state, expected_state))
        unrelated = [square for square in mismatches if square not in changed_by_move]
        if (len(unrelated) == len(mismatches)
                and len(unrelated) <= self.MAX_UNRELATED_DETECTION_ERRORS):
            return True, unrelated
        return False, []

    def _record_completed_move(self, source_move, expected_state, detection_noise=None):
        """Append one rule-validated move and advance the trusted position."""
        detection_noise = list(detection_noise or [])
        move = source_move.copy()
        move.pop('states_after', None)
        move['number'] = len(self.history) + 1
        move['notation'] = format_move(move)
        move['type'] = 'move'
        if detection_noise:
            move['corrected_detection_squares'] = detection_noise
        self.history.append(move)
        # Keep a rules-consistent state instead of the possibly noisy camera read.
        self.previous_state = expected_state.copy()
        self.side_to_move = _opposite_side(move['side'])
        move['message'] = f"Ruch {move['number']}: {move['notation']}"
        if detection_noise:
            move['message'] += (
                f" [odfiltrowano bledna detekcje: {', '.join(detection_noise)}]"
            )
        return move

    def _accept_move(self, candidates):
        completed = [candidate for candidate in candidates
                     if candidate['progress'] >= len(candidate['move']['states_after'])]
        if not completed:
            self.pending = candidates
            return None

        # Remove duplicate descriptions while preserving generation order.
        unique = {}
        for candidate in completed:
            move = candidate['move']
            key = (move['side'], tuple(move['path']), tuple(move['captured']), move['promotion'])
            unique[key] = candidate
        if len(unique) != 1:
            event = {
                'type': 'ambiguous',
                'changed_squares': _changed_squares(
                    self.previous_state, completed[0]['observed_state']
                ),
                'message': 'Nie mozna jednoznacznie rozpoznac ruchu.',
            }
            self._remember_unrecognized(event, completed[0]['observed_state'])
            return None

        accepted = next(iter(unique.values()))
        move = self._record_completed_move(
            accepted['move'], accepted['expected_state'], accepted['noise_squares']
        )
        self.pending = []
        self.last_unrecognized_state = None
        return move

    def _recover_two_plies(self, observed_state):
        """Recover two consecutive turns if an intermediate stable board was missed.

        This prevents one flickering/missed frame from permanently desynchronising
        the turn order.  Recovery is accepted only when exactly one legal pair
        of moves reaches the observed position (allowing the normal tiny amount
        of unrelated detector noise).
        """
        if self.side_to_move not in ('white', 'black') or self.previous_state is None:
            return None
        # A pending first jump may turn out to be a complete single capture
        # followed by the opponent's move.  In that case recover the exact
        # two-ply sequence rather than waiting forever for another jump.
        first_side = self.side_to_move
        second_side = _opposite_side(first_side)
        matches = []
        for first_move in generate_legal_moves(self.previous_state, first_side):
            after_first = first_move['states_after'][-1]
            for second_move in generate_legal_moves(after_first, second_side):
                after_second = second_move['states_after'][-1]
                matched, noise = self._match_expected_state(after_second, observed_state)
                if matched:
                    matches.append((first_move, after_first, second_move, after_second, noise))

        # More than one legal explanation is ambiguous; never guess a score.
        unique = {}
        for item in matches:
            first_move, _, second_move, _, noise = item
            key = (
                first_move['side'], tuple(first_move['path']), tuple(first_move['captured']),
                second_move['side'], tuple(second_move['path']), tuple(second_move['captured']),
                tuple(noise),
            )
            unique[key] = item
        if len(unique) != 1:
            return None

        first_move, after_first, second_move, after_second, noise = next(iter(unique.values()))
        first_record = self._record_completed_move(first_move, after_first)
        second_record = self._record_completed_move(second_move, after_second, noise)
        self.pending = []
        self.last_unrecognized_state = None
        return {
            'type': 'recovered',
            'moves': [first_record, second_record],
            'message': 'Odzyskano dwa kolejne ruchy po pominiętym stanie planszy.',
        }

    def _remember_unrecognized(self, event, state):
        """Remember an anomaly once, without resynchronising to a bad frame."""
        if self.last_unrecognized_state != state:
            self.unresolved.append(event)
            self.last_unrecognized_state = state.copy()

    def update(self, board_state):
        """Process a confirmed board state and return a move/event or None."""
        # First promote by destination row, then preserve every king already
        # established by the rules engine even if the camera misses its crown.
        state = _preserve_known_king_identity(board_state, self.previous_state)
        if self.previous_state is None:
            if self._ready_to_start(state):
                self.previous_state = state
            return None
        if _same_board_state(self.previous_state, state):
            return None

        if self.pending:
            matches = []
            for candidate in self.pending:
                move = candidate['move']
                progress = candidate['progress']
                # More than one jump may have happened between stable reads.
                for step_index in range(progress, len(move['states_after'])):
                    expected_state = move['states_after'][step_index]
                    matched, noise = self._match_expected_state(expected_state, state)
                    if matched:
                        matches.append({
                            'move': move,
                            'progress': step_index + 1,
                            'expected_state': expected_state,
                            'noise_squares': noise,
                            'observed_state': state,
                        })
            if matches:
                best_noise = min(len(item['noise_squares']) for item in matches)
                matches = [item for item in matches
                           if len(item['noise_squares']) == best_noise]
                completed_matches = [item for item in matches
                                     if item['progress'] >= len(item['move']['states_after'])]
                incomplete_matches = [item for item in matches
                                      if item['progress'] < len(item['move']['states_after'])]
                if completed_matches and not incomplete_matches:
                    return self._accept_move(completed_matches)
                # Keep waiting when this square can be either the end of a
                # single capture or the first jump of a longer capture.
                self.pending = matches
                return None

            # If no further jump was observed, the player may have ended the
            # capture here and the opponent may already have moved.  Accept
            # only an unambiguous exact pair of legal moves from the original
            # trusted position.  Otherwise keep waiting for a cleaner read.
            recovered = self._recover_two_plies(state)
            if recovered is not None:
                return recovered
            return None

        candidates = []
        for side in self._allowed_sides():
            for move in generate_legal_moves(self.previous_state, side):
                for step_index, expected_state in enumerate(move['states_after']):
                    matched, noise = self._match_expected_state(expected_state, state)
                    if matched:
                        candidates.append({
                            'move': move,
                            'progress': step_index + 1,
                            'expected_state': expected_state,
                            'noise_squares': noise,
                            'observed_state': state,
                        })
                        break

        if candidates:
            completed = [item for item in candidates
                         if item['progress'] >= len(item['move']['states_after'])]
            incomplete = [item for item in candidates
                          if item['progress'] < len(item['move']['states_after'])]
            exact_completed = [item for item in completed if not item['noise_squares']]
            if completed and incomplete:
                # The observed board can be either a finished single capture
                # or an intermediate square in a multi-capture. Defer the
                # decision until the next stable state disambiguates it,
                # including when one unrelated square is temporarily noisy.
                self.pending = candidates
                return None
            if exact_completed:
                return self._accept_move(exact_completed)

            # An incomplete capture is already in progress. Keep its route
            # rather than interpreting the intermediate square as a new turn.
            if not completed:
                return self._accept_move(candidates)

        # Try exact two-ply recovery before accepting a fuzzy one-ply match.
        # Otherwise the two squares of the opponent's next move could be
        # mistaken for two unrelated detector errors on the previous move.
        recovered = self._recover_two_plies(state)
        if recovered is not None:
            return recovered

        if candidates:
            best_noise = min(len(item['noise_squares']) for item in completed)
            candidates = [item for item in completed
                          if len(item['noise_squares']) == best_noise]
            return self._accept_move(candidates)

        event = {
            'type': 'unrecognized',
            'changed_squares': _changed_squares(self.previous_state, state),
            'message': 'Zmiana planszy nie pasuje do legalnego ruchu warcabowego.',
        }
        # A bad detection must not become the new reference position: doing so
        # can reverse the turn, create phantom captures and corrupt all later
        # moves.  Keep the last rule-consistent state and wait for a better read.
        self._remember_unrecognized(event, state)
        return None

    def algebraic_notation(self):
        """Return the reconstructed game as numbered lines of notation."""
        return '\n'.join(
            f"{move['number']}. {move['notation']}" for move in self.history
        )


def save_game_notation(game_history, output_path='partia.txt'):
    """Save the currently reconstructed moves as a simple text score."""
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    lines = [
        f"Ruch {move['number']}: {move['notation']}"
        for move in game_history
    ]
    with open(output_path, 'w', encoding='utf-8') as output_file:
        output_file.write('\n'.join(lines))
        if lines:
            output_file.write('\n')
