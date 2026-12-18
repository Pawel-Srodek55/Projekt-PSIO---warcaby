import cv2
import numpy as np
from collections import Counter, deque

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
    LIGHTING_READS = 12

    def __init__(self, initial_board, required_reads=3, *, active_parity=1,
                 smoothing_window=5):
        self.required_reads = required_reads
        self.smoothing_window = max(3, int(smoothing_window))
        self.detection_history = deque(maxlen=self.smoothing_window)
        self.motion_kernel = np.ones((7, 7), dtype=np.uint8)
        anchor = self._motion_image(initial_board)
        self._prepare_visibility_samples(anchor, active_parity)
        self.reset()

    def reset(self):
        """Forget the current shot without treating its first frame as clear."""
        self.previous = None
        self.lighting_reference = self.anchor_tiles
        self.candidate = None
        self.reads = 0
        self.state = None
        self.fields = None
        self.blocked = False
        self.block_reason = None
        self.unstable = False
        self.detection_history.clear()

    def _smooth_detection(self, state, fields):
        """Vote per square so one-frame classification flicker is suppressed."""
        metadata = {
            name: (
                float(info.get('conf', 0.0)),
                tuple(info.get('center', (0, 0))),
            )
            for name, info in fields.items()
        }
        self.detection_history.append((dict(state), metadata))

        smoothed = {}
        for name in state:
            votes = [frame_state.get(name, utils.EMPTY)
                     for frame_state, _ in self.detection_history]
            counts = Counter(votes)
            highest = max(counts.values())
            tied = {label for label, count in counts.items() if count == highest}
            # On a tie prefer the newest read. This avoids adding latency when
            # a real piece has just moved to a different square.
            winner = next(label for label in reversed(votes) if label in tied)
            smoothed[name] = winner

            for frame_state, frame_metadata in reversed(self.detection_history):
                if frame_state.get(name, utils.EMPTY) == winner:
                    conf, center = frame_metadata[name]
                    fields[name]['piece'] = winner
                    fields[name]['conf'] = conf
                    fields[name]['center'] = center
                    break
        return smoothed, fields

    def _motion_image(self, board):
        size = 8 * self.CELL_SIZE
        small = cv2.resize(board, (size, size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (3, 3), 0).astype(np.int16)

    def _prepare_visibility_samples(self, anchor, active_parity):
        size = self.CELL_SIZE
        rows, cols = np.indices((8, 8))
        light_rows, light_cols = np.where((rows + cols) % 2 != active_parity)
        interior = np.arange(5, size - 5, 2)
        self.light_samples = (
            light_rows[:, None, None] * size + interior[None, :, None],
            light_cols[:, None, None] * size + interior[None, None, :],
        )
        self.anchor_tiles = anchor[self.light_samples]
        self.anchor_levels = np.maximum(np.median(self.anchor_tiles, axis=(1, 2)), 1)

        # Probe both sides of each boundary near its ends, away from pieces.
        along = np.r_[5:13, size - 12:size - 4]
        light_edges, dark_edges, owners = [], [], []
        for tile, (row, col) in enumerate(zip(light_rows, light_cols)):
            y, x = row * size, col * size
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if not (0 <= row + dy < 8 and 0 <= col + dx < 8):
                    continue
                inset = 3 if dy < 0 or dx < 0 else size - 4
                if dy:
                    ys = np.full_like(along, y + inset)
                    light_edges.append((ys, x + along))
                    dark_edges.append((ys + dy * 7, x + along))
                else:
                    xs = np.full_like(along, x + inset)
                    light_edges.append((y + along, xs))
                    dark_edges.append((y + along, xs + dx * 7))
                owners.append(tile)
        self.light_edges = tuple(np.asarray(light_edges).transpose(1, 0, 2))
        self.dark_edges = tuple(np.asarray(dark_edges).transpose(1, 0, 2))
        self.edge_owners = np.asarray(owners)
        contrast = anchor[self.light_edges] - anchor[self.dark_edges]
        reliable = (contrast >= 12) & (anchor[self.light_edges] < 242)
        self.edge_samples = reliable
        self.edge_counts = reliable.sum(axis=1)
        self.edge_min_contrast = np.maximum(4, contrast * 0.23)

    def _has_motion(self, image, previous):
        # Estimate a global gain and offset from the same structural samples.
        light = np.median(image[self.light_edges])
        dark = np.median(image[self.dark_edges])
        prev_light = np.median(previous[self.light_edges])
        prev_dark = np.median(previous[self.dark_edges])
        prev_contrast = prev_light - prev_dark
        gain = np.clip((light - dark) / prev_contrast, 0.25, 4) if prev_contrast >= 12 else 1
        delta = image - light - gain * (previous - prev_light)
        mask = (np.abs(delta) > 18).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.motion_kernel)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        return np.any(stats[1:, cv2.CC_STAT_AREA] >= 0.65 * self.CELL_SIZE**2)

    def _changed_tiles(self, tiles, reference):
        levels = np.median(tiles, axis=(1, 2), keepdims=True)
        baseline = np.median(reference, axis=(1, 2), keepdims=True)
        gain = np.clip(levels / np.maximum(baseline, 1), 0.25, 4)
        variation = np.abs((tiles - levels) - gain * (reference - baseline))
        usable = (reference < 242) & (tiles < 242)
        return np.mean(usable & (variation > 22), axis=(1, 2)) >= 0.24

    def _visibility(self, image, tiles):
        contrast = image[self.light_edges] - image[self.dark_edges]
        preserved = (self.edge_samples & (contrast >= self.edge_min_contrast)).sum(axis=1)
        lost = (self.edge_counts >= 6) & (preserved < self.edge_counts * 0.5)
        lost_by_tile = np.bincount(self.edge_owners[lost], minlength=len(tiles))

        changed_from_anchor = self._changed_tiles(tiles, self.anchor_tiles)
        unfamiliar = changed_from_anchor & self._changed_tiles(tiles, self.lighting_reference)
        hidden_tiles = (lost_by_tile >= 2) | ((lost_by_tile > 0) & unfamiliar)
        obscured = np.count_nonzero(hidden_tiles) >= 2 or np.any(lost_by_tile >= 3)

        # Only learn lighting when the anchor still corroborates the grid and
        # no local patch has lost too much information to shadow or clipping.
        levels = np.median(tiles, axis=(1, 2))
        relative = levels / self.anchor_levels
        dark_patch = (levels < 24) | (relative < np.median(relative) * 0.55)
        safe_to_adapt = not (
            np.any(lost) or np.any(changed_from_anchor) or np.any(dark_patch) or np.any(levels > 235)
        )
        poor_lighting = np.any((lost_by_tile > 0) & (dark_patch | (levels > 235)))
        return obscured, safe_to_adapt, poor_lighting

    def update(self, board, detect):
        image = self._motion_image(board)
        tiles = image[self.light_samples]
        obscured, safe_to_adapt, poor_lighting = self._visibility(image, tiles)
        self.block_reason = None
        if obscured:
            self.block_reason = 'visibility' if poor_lighting else 'occlusion'
        elif self.previous is not None and self._has_motion(image, self.previous):
            self.block_reason = 'motion'
        self.blocked = self.block_reason is not None
        self.previous = image
        if self.blocked:
            self.candidate = None
            self.reads = 0
            self.unstable = False
            # Keep recent reliable square classifications.  Clearing this
            # window on a single motion/occlusion frame made the first noisy
            # frame after a hand or a blinking piece become the new baseline.
            # The rolling window naturally replaces old samples after a few
            # clear frames; an explicit reset/seek still clears it in reset().
            return self.fields

        state, fields = detect(board)
        state, fields = self._smooth_detection(state, fields)
        if state != self.candidate and 0 < self.reads < self.required_reads:
            self.unstable = True
        self.reads = self.reads + 1 if state == self.candidate else 1
        self.candidate = state
        if self.reads >= self.required_reads:
            self.state, self.fields = state, fields
            self.unstable = False
            if safe_to_adapt and self.reads >= self.LIGHTING_READS:
                self.lighting_reference = tiles
        return self.fields
