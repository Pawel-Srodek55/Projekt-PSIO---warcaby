import cv2
import numpy as np

import utils


class ReferencePieceDetector:
    """Find pieces against the same board captured with all fields empty."""

    CELL_SIZE = 50

    def __init__(self, empty_board, active_parity):
        self.active_parity = active_parity
        self.empty_lab = self._analysis_image(empty_board)
        size = self.CELL_SIZE
        self.rim = np.ones((size, size), dtype=bool)
        self.rim[6:-6, 6:-6] = False
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _analysis_image(self, board):
        size = 8 * self.CELL_SIZE
        small = cv2.resize(board, (size, size), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)

    def detect(self, board):
        fields = utils.split_board(board, active_parity=self.active_parity)
        state = dict.fromkeys(fields, utils.EMPTY)
        lab = self._analysis_image(board)
        difference = cv2.GaussianBlur(lab - self.empty_lab, (5, 5), 0)
        size = self.CELL_SIZE

        for name, info in fields.items():
            if not info['is_dark']:
                continue
            x, y = info['col'] * size, info['row'] * size
            cell = lab[y:y + size, x:x + size]
            delta = difference[y:y + size, x:x + size]
            # A local shift seen along the rim is likely due to lighting.
            shift = np.median(delta[self.rim], axis=0)
            foreground = self._find_piece(np.abs(delta - shift))
            if foreground is None:
                continue

            contour, center, confidence = foreground
            inside = np.zeros((size, size), dtype=np.uint8)
            cv2.drawContours(inside, [contour], -1, 255, cv2.FILLED)
            # Sample the inside of the piece, away from the board and its edge.
            inside = cv2.erode(inside, self.kernel, iterations=2)
            lightness, a, b = np.median(cell[inside != 0], axis=0) - shift
            is_light = lightness >= 100 or (a >= 132 and b >= 132)
            h, w = info['roi'].shape[:2]
            center = (int(round(center[0] * w / size)), int(round(center[1] * h / size)))
            interior = cv2.resize(inside, (w, h), interpolation=cv2.INTER_NEAREST) != 0
            label = utils.classify_piece_shape(info['roi'], center, is_light, interior)
            info.update(piece=label, center=center, conf=confidence)
            state[name] = label

        return utils.enforce_piece_count_limit(state, fields)

    def _find_piece(self, delta):
        size = self.CELL_SIZE
        changed = (delta[:, :, 0] >= 13) | (delta[:, :, 1] >= 9) | (delta[:, :, 2] >= 9)
        mask = np.zeros((size, size), dtype=np.uint8)
        mask[4:-4, 4:-4] = changed[4:-4, 4:-4] * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 0.12 * size**2 <= area <= 0.62 * size**2:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            center = (x + (w - 1) / 2, y + (h - 1) / 2)
            offset_from_center = max(abs(c - (size - 1) / 2) for c in center)
            if not 0.70 <= w / h <= 1.43 or offset_from_center > 0.23 * size:
                continue
            roundness = 4 * np.pi * area / cv2.arcLength(contour, True)**2
            if roundness >= 0.58 and (best is None or roundness > best[2]):
                best = (contour, center, roundness)
        return best


class StableBoardTracker:
    """Keep the last confirmed board while a hand covers it or it is moving."""

    CELL_SIZE = 32

    def __init__(self, initial_board, required_reads=3):
        self.reference = self._motion_image(initial_board)
        self.previous = self.reference
        self.required_reads = required_reads
        self.candidate = None
        self.reads = 0
        self.state = None
        self.fields = None
        self.blocked = False

    def _motion_image(self, board):
        size = 8 * self.CELL_SIZE
        small = cv2.resize(board, (size, size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (3, 3), 0).astype(np.int16)

    def _has_large_change(self, image, reference, min_area):
        delta = image - reference
        mask = (np.abs(delta - np.median(delta)) > 18).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        return np.any(stats[1:, cv2.CC_STAT_AREA] >= min_area * self.CELL_SIZE**2)

    def update(self, board, detect):
        image = self._motion_image(board)
        self.blocked = (
            self._has_large_change(image, self.previous, min_area=0.65)
            or self._has_large_change(image, self.reference, min_area=1.6)
        )
        self.previous = image
        if self.blocked:
            self.candidate = None
            self.reads = 0
            return self.fields

        state, fields = detect(board)
        self.reads = self.reads + 1 if state == self.candidate else 1
        self.candidate = state
        if self.reads >= self.required_reads:
            self.state, self.fields = state, fields
            self.reference = image
        return self.fields
