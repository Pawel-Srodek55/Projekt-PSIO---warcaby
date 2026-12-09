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
        tracker = StableBoardTracker(self.empty)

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


if __name__ == '__main__':
    unittest.main()
