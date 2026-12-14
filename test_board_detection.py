import unittest

import cv2
import numpy as np

import utils
from board_detection import ReferencePieceDetector, StableBoardTracker


class BoardDetectionTest(unittest.TestCase):
    def setUp(self):
        self.empty = np.empty((400, 400, 3), dtype=np.uint8)
        for field in utils.split_board(self.empty, active_parity=0).values():
            field['roi'][:] = (43, 46, 48) if field['is_dark'] else (148, 166, 174)
        self.detector = ReferencePieceDetector(self.empty, active_parity=0)

    def test_preprocess_preserves_original_orientation(self):
        frame = np.arange(60, dtype=np.uint8).reshape((4, 5, 3))
        matrix, distortion = utils.create_default_camera_params(frame.shape)
        maps = utils.create_undistort_maps(frame.shape, matrix, distortion)
        result = utils.preprocess_frame(frame, undistort_maps=maps)
        np.testing.assert_array_equal(result, frame)

    def board_with_pieces(self, pieces):
        board = self.empty.copy()
        fields = utils.split_board(board, active_parity=0)
        for name, color, inner_ring in pieces:
            roi = fields[name]['roi']
            cv2.circle(roi, (25, 25), 16, color, -1, cv2.LINE_AA)
            if inner_ring is not None:
                cv2.circle(roi, (25, 25), 11, inner_ring, 2)
        return board

    def test_uniform_light_change_does_not_add_pieces(self):
        for shift in (-15, 15):
            board = (self.empty.astype(np.int16) + shift).astype(np.uint8)
            state, _ = self.detector.detect(board)
            self.assertEqual(len(state), 64)
            self.assertEqual(set(state.values()), {utils.EMPTY})

    def test_pawn_outline_does_not_count_as_a_king_ring(self):
        board = self.board_with_pieces([
            ('a8', (18, 18, 18), None),
            ('c8', (180, 195, 220), None),
            ('e8', (18, 18, 18), (70, 70, 70)),
            ('g8', (38, 48, 80), (65, 82, 132)),
        ])
        state, _ = self.detector.detect(board)
        self.assertEqual(
            {name: label for name, label in state.items() if label != utils.EMPTY},
            {'a8': utils.BLACK_PAWN, 'c8': utils.WHITE_PAWN,
             'e8': utils.BLACK_KING, 'g8': utils.WHITE_KING},
        )

    def test_stationary_occlusion_retains_state_until_three_clear_reads(self):
        start = self.board_with_pieces([('a8', (18, 18, 18), None)])
        after = self.board_with_pieces([('b7', (18, 18, 18), None)])
        blocked = start.copy()
        cv2.ellipse(blocked, (120, 110), (85, 48), 20, 0, 360, (70, 127, 185), -1)
        tracker = StableBoardTracker(self.empty, active_parity=0)

        for _ in range(3):
            tracker.update(start, self.detector.detect)
        self.assertEqual(tracker.state['a8'], utils.BLACK_PAWN)
        accepted = tracker.fields

        for _ in range(8):
            self.assertIs(tracker.update(blocked, self.detector.detect), accepted)
            self.assertTrue(tracker.blocked)

        tracker.update(after, self.detector.detect)
        self.assertTrue(tracker.blocked)
        for _ in range(2):
            self.assertIs(tracker.update(after, self.detector.detect), accepted)
            self.assertFalse(tracker.blocked)
        tracker.update(after, self.detector.detect)
        self.assertEqual(tracker.state['a8'], utils.EMPTY)
        self.assertEqual(tracker.state['b7'], utils.BLACK_PAWN)

    def test_seek_reset_accepts_a_full_board_but_not_a_covered_one(self):
        pieces = [
            (name, (18, 18, 18) if field['row'] < 3 else (38, 48, 80), None)
            for name, field in utils.split_board(self.empty, active_parity=0).items()
            if field['is_dark'] and field['row'] not in (3, 4)
        ]
        opening = self.board_with_pieces(pieces)
        covered = opening.copy()
        cv2.ellipse(covered, (120, 110), (85, 48), 20, 0, 360, (70, 127, 185), -1)
        tracker = StableBoardTracker(self.empty, active_parity=0)

        for _ in range(tracker.required_reads):
            tracker.update(opening, self.detector.detect)
        self.assertEqual(sum(piece != utils.EMPTY for piece in tracker.state.values()), 24)

        tracker.reset()
        for _ in range(tracker.LIGHTING_READS):
            self.assertIsNone(tracker.update(covered, self.detector.detect))
            self.assertTrue(tracker.blocked)
        self.assertIs(tracker.lighting_reference, tracker.anchor_tiles)

    def test_tracker_recovers_after_a_lighting_gradient_and_shadow(self):
        tracker = StableBoardTracker(self.empty, active_parity=0)

        def detect_empty(board):
            return {'a8': utils.EMPTY}, {'a8': {'piece': utils.EMPTY}}

        for _ in range(tracker.required_reads):
            tracker.update(self.empty, detect_empty)

        gains = np.linspace(0.65, 1.0, self.empty.shape[1])
        dim = (self.empty * gains[None, :, None]).astype(np.uint8)
        for _ in range(tracker.LIGHTING_READS + 2):
            tracker.update(dim, detect_empty)
        self.assertFalse(tracker.blocked)
        self.assertGreaterEqual(tracker.reads, tracker.required_reads)
        self.assertFalse(np.array_equal(tracker.lighting_reference, tracker.anchor_tiles))

        learned = tracker.lighting_reference
        shadow = dim.copy()
        shadow[200:, :150] //= 6
        for _ in range(tracker.LIGHTING_READS + 2):
            tracker.update(shadow, detect_empty)
        self.assertIs(tracker.lighting_reference, learned)
        for _ in range(tracker.required_reads + 1):
            tracker.update(self.empty, detect_empty)
        self.assertFalse(tracker.blocked)
        self.assertGreaterEqual(tracker.reads, tracker.required_reads)

    def test_uniform_exposure_change_does_not_count_as_motion(self):
        tracker = StableBoardTracker(self.empty, active_parity=0)
        tracker.update(self.empty, self.detector.detect)
        for factor in (0.6, 1.4, 1.0):
            board = np.clip(self.empty * factor, 0, 255).astype(np.uint8)
            tracker.update(board, self.detector.detect)
            self.assertFalse(tracker.blocked)

    def test_tracker_reports_conflicting_reads_until_confirmation(self):
        tracker = StableBoardTracker(self.empty, active_parity=0)
        readings = iter([utils.WHITE_PAWN, utils.BLACK_PAWN, utils.BLACK_PAWN, utils.BLACK_PAWN])

        def detect(board):
            piece = next(readings)
            return {'a8': piece}, {'a8': {'piece': piece}}

        self.assertIsNone(tracker.update(self.empty, detect))
        self.assertFalse(tracker.unstable)
        self.assertIsNone(tracker.update(self.empty, detect))
        self.assertTrue(tracker.unstable)
        self.assertEqual(tracker.reads, 1)
        self.assertIsNone(tracker.update(self.empty, detect))
        tracker.update(self.empty, detect)
        self.assertFalse(tracker.unstable)
        self.assertEqual(tracker.state['a8'], utils.BLACK_PAWN)


if __name__ == '__main__':
    unittest.main()
