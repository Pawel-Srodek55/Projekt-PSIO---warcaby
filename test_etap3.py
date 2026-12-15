"""Synthetic tests for Stage 3 game reconstruction."""
import tempfile
from pathlib import Path
from collections import deque

import numpy as np

import utils
from board_detection import StableBoardTracker


EMPTY_STATE = {
    f'{chr(ord("a") + col)}{8 - row}': utils.EMPTY
    for row in range(8)
    for col in range(8)
}


def board(**pieces):
    state = EMPTY_STATE.copy()
    state.update(pieces)
    return state


def test_ordinary_moves():
    start = board(c3=utils.WHITE_PAWN, f6=utils.BLACK_PAWN)
    game = utils.GameReconstructor()
    assert game.update(start) is None

    after_white = start.copy()
    after_white.update(c3=utils.EMPTY, d4=utils.WHITE_PAWN)
    move = game.update(after_white)
    assert move and move['notation'] == 'c3 -> d4'

    after_black = after_white.copy()
    after_black.update(f6=utils.EMPTY, e5=utils.BLACK_PAWN)
    move = game.update(after_black)
    assert move and move['notation'] == 'f6 -> e5'


def test_men_can_capture_backward_and_promote_on_the_opposite_edge():
    # White captures backwards from rank 3 to rank 1 and becomes a king.
    white_position = board(b3=utils.WHITE_PAWN, c2=utils.BLACK_PAWN)
    white_capture = next(
        move for move in utils.generate_legal_moves(white_position, 'white')
        if move['path'] == ['b3', 'd1']
    )
    assert white_capture['captured'] == ['c2']
    assert white_capture['promotion'] is True
    assert white_capture['states_after'][-1]['d1'] == utils.WHITE_KING

    # Black captures backwards from rank 6 to rank 8 and becomes a king.
    black_position = board(b6=utils.BLACK_PAWN, c7=utils.WHITE_PAWN)
    black_capture = next(
        move for move in utils.generate_legal_moves(black_position, 'black')
        if move['path'] == ['b6', 'd8']
    )
    assert black_capture['captured'] == ['c7']
    assert black_capture['promotion'] is True
    assert black_capture['states_after'][-1]['d8'] == utils.BLACK_KING


def test_men_capture_in_both_diagonal_directions():
    white_position = board(c5=utils.WHITE_PAWN, d4=utils.BLACK_PAWN)
    white_moves = utils.generate_legal_moves(white_position, 'white')
    assert any(move['path'] == ['c5', 'e3'] and move['captured'] == ['d4']
               for move in white_moves)

    black_position = board(c4=utils.BLACK_PAWN, d5=utils.WHITE_PAWN)
    black_moves = utils.generate_legal_moves(black_position, 'black')
    assert any(move['path'] == ['c4', 'e6'] and move['captured'] == ['d5']
               for move in black_moves)


def test_flying_king_can_move_multiple_squares():
    position = board(c3=utils.WHITE_KING)
    moves = utils.generate_legal_moves(position, 'white')
    assert any(move['path'] == ['c3', 'f6'] and not move['captured']
               for move in moves)
    assert any(move['path'] == ['c3', 'a1'] and not move['captured']
               for move in moves)


def test_flying_king_capture_can_land_on_any_empty_square_beyond_piece():
    position = board(b2=utils.WHITE_KING, e5=utils.BLACK_PAWN)
    moves = utils.generate_legal_moves(position, 'white')
    landing_squares = {
        move['to'] for move in moves
        if move['path'][0] == 'b2' and move['captured'] == ['e5']
    }
    assert landing_squares == {'f6', 'g7', 'h8'}


def test_flying_king_can_make_multiple_captures():
    position = board(
        b2=utils.WHITE_KING,
        e5=utils.BLACK_PAWN,
        g7=utils.BLACK_PAWN,
    )
    move = next(
        move for move in utils.generate_legal_moves(position, 'white')
        if move['path'] == ['b2', 'f6', 'h8']
    )
    assert move['captured'] == ['e5', 'g7']
    assert len(move['states_after']) == 2
    assert move['states_after'][-1]['h8'] == utils.WHITE_KING


def test_backward_capture_promotion_continues_as_flying_king():
    position = board(
        b3=utils.WHITE_PAWN,
        c2=utils.BLACK_PAWN,
        e2=utils.BLACK_PAWN,
    )
    move = next(
        move for move in utils.generate_legal_moves(position, 'white')
        if move['path'] == ['b3', 'd1', 'f3']
    )
    assert move['captured'] == ['c2', 'e2']
    assert move['promotion'] is True
    assert move['states_after'][0]['d1'] == utils.WHITE_KING
    assert move['states_after'][-1]['f3'] == utils.WHITE_KING


def test_reconstructor_accepts_flying_king_move():
    start = board(c3=utils.WHITE_KING, h8=utils.BLACK_PAWN)
    move_def = next(
        move for move in utils.generate_legal_moves(start, 'white')
        if move['path'] == ['c3', 'f6']
    )
    game = utils.GameReconstructor()
    game.update(start)
    accepted = game.update(move_def['states_after'][-1])
    assert accepted is not None
    assert accepted['path'] == ['c3', 'f6']
    assert game.previous_state['f6'] == utils.WHITE_KING


def test_reconstructor_accepts_flying_king_capture():
    start = board(b2=utils.WHITE_KING, e5=utils.BLACK_PAWN)
    move_def = next(
        move for move in utils.generate_legal_moves(start, 'white')
        if move['path'] == ['b2', 'h8'] and move['captured'] == ['e5']
    )
    game = utils.GameReconstructor()
    game.update(start)
    accepted = game.update(move_def['states_after'][-1])
    assert accepted is not None
    assert accepted['path'] == ['b2', 'h8']
    assert accepted['captured'] == ['e5']
    assert game.previous_state['h8'] == utils.WHITE_KING
    assert game.previous_state['e5'] == utils.EMPTY


def test_reconstructor_keeps_king_after_backward_capture_promotion():
    start = board(
        b3=utils.WHITE_PAWN,
        c2=utils.BLACK_PAWN,
        h6=utils.BLACK_PAWN,
    )
    game = utils.GameReconstructor()
    game.update(start)

    promotion = next(
        move for move in utils.generate_legal_moves(start, 'white')
        if move['path'] == ['b3', 'd1']
    )
    camera_after_promotion = promotion['states_after'][-1].copy()
    camera_after_promotion['d1'] = utils.WHITE_PAWN
    accepted_promotion = game.update(camera_after_promotion)
    assert accepted_promotion and accepted_promotion['promotion']
    assert game.previous_state['d1'] == utils.WHITE_KING

    black_move = next(
        move for move in utils.generate_legal_moves(game.previous_state, 'black')
        if move['path'] == ['h6', 'g5']
    )
    camera_after_black = black_move['states_after'][-1].copy()
    camera_after_black['d1'] = utils.WHITE_PAWN
    assert game.update(camera_after_black) is not None
    assert game.previous_state['d1'] == utils.WHITE_KING

    king_move = next(
        move for move in utils.generate_legal_moves(game.previous_state, 'white')
        if move['path'] == ['d1', 'g4']
    )
    camera_after_king_move = king_move['states_after'][-1].copy()
    camera_after_king_move['g4'] = utils.WHITE_PAWN
    accepted_king_move = game.update(camera_after_king_move)
    assert accepted_king_move is not None
    assert accepted_king_move['path'] == ['d1', 'g4']
    assert game.previous_state['g4'] == utils.WHITE_KING



def test_capture_is_optional_when_another_piece_can_move_normally():
    """An available capture must not suppress a different piece's quiet move."""
    position = board(
        b4=utils.WHITE_PAWN,
        c5=utils.BLACK_PAWN,
        e3=utils.WHITE_PAWN,
    )
    moves = utils.generate_legal_moves(position, 'white')
    quiet_move = next(
        (move for move in moves if move['path'] == ['e3', 'd4']), None
    )
    capture_move = next(
        (move for move in moves if move['path'] == ['b4', 'd6']), None
    )
    assert quiet_move is not None
    assert capture_move is not None
    assert capture_move['captured'] == ['c5']


def test_reported_sequence_continues_after_sixth_move_with_optional_capture():
    """The e3-d4 move must be accepted despite b4xd6 being available."""
    start = board(
        c3=utils.WHITE_PAWN,
        a3=utils.WHITE_PAWN,
        e3=utils.WHITE_PAWN,
        f6=utils.BLACK_PAWN,
        g7=utils.BLACK_PAWN,
        d6=utils.BLACK_PAWN,
    )
    game = utils.GameReconstructor()
    assert game.update(start) is None

    sequence = [
        ('white', ['c3', 'd4']),
        ('black', ['f6', 'e5']),
        ('white', ['d4', 'f6']),
        ('black', ['g7', 'e5']),
        ('white', ['a3', 'b4']),
        ('black', ['d6', 'c5']),
        ('white', ['e3', 'd4']),
    ]
    state = start
    for side, expected_path in sequence:
        move = next(
            move for move in utils.generate_legal_moves(state, side)
            if move['path'] == expected_path
        )
        state = move['states_after'][-1]
        result = game.update(state)
        # After the first jump of a possible multi-capture, the result is
        # deliberately delayed until the next side's move disambiguates it.
        if expected_path == ['d4', 'f6']:
            assert result is None
            continue
        assert result is not None, f"Ruch {expected_path} nie zostal rozpoznany"
        if result.get('type') == 'recovered':
            recovered_paths = [move['path'] for move in result['moves']]
            assert recovered_paths == [['d4', 'f6'], ['g7', 'e5']]
        else:
            assert result['path'] == expected_path

    assert len(game.history) == 7
    assert game.history[-1]['notation'] == 'e3 -> d4'

def test_multiple_capture():
    start = board(c3=utils.WHITE_PAWN,
                  d4=utils.BLACK_PAWN,
                  f6=utils.BLACK_PAWN)
    route = next(
        move for move in utils.generate_legal_moves(start, 'white')
        if move['path'] == ['c3', 'e5', 'g7']
    )

    game = utils.GameReconstructor()
    game.update(start)
    # First landing is ambiguous: it may be a complete single capture or
    # the beginning of a multiple capture. Do not commit it prematurely.
    assert game.update(route['states_after'][0]) is None
    move = game.update(route['states_after'][1])
    assert move and move['captured'] == ['d4', 'f6']
    assert 'bicie wielokrotne: 2' in move['notation']


def test_multiple_capture_final_state_only():
    """The complete route must be found even if the intermediate frame is missed."""
    start = board(c3=utils.WHITE_PAWN,
                  d4=utils.BLACK_PAWN,
                  f6=utils.BLACK_PAWN)
    route = next(
        move for move in utils.generate_legal_moves(start, 'white')
        if move['path'] == ['c3', 'e5', 'g7']
    )

    game = utils.GameReconstructor()
    game.update(start)
    move = game.update(route['states_after'][-1])
    assert move is not None
    assert move['path'] == ['c3', 'e5', 'g7']
    assert move['captured'] == ['d4', 'f6']


def test_multiple_capture_survives_noisy_intermediate_read():
    start = board(c3=utils.WHITE_PAWN,
                  d4=utils.BLACK_PAWN,
                  f6=utils.BLACK_PAWN)
    route = next(
        move for move in utils.generate_legal_moves(start, 'white')
        if move['path'] == ['c3', 'e5', 'g7']
    )

    game = utils.GameReconstructor()
    game.update(start)
    noisy_intermediate = route['states_after'][0].copy()
    noisy_intermediate['a1'] = utils.WHITE_PAWN
    assert game.update(noisy_intermediate) is None
    assert game.pending

    noisy_final = route['states_after'][-1].copy()
    noisy_final['a1'] = utils.WHITE_PAWN
    move = game.update(noisy_final)
    assert move is not None
    assert move['path'] == ['c3', 'e5', 'g7']
    assert move['captured'] == ['d4', 'f6']


def test_noise_does_not_change_position_or_turn():
    """A transient false detection must not reset whose turn it is."""
    start = board(c3=utils.WHITE_PAWN, f6=utils.BLACK_PAWN)
    after_white = start.copy()
    after_white.update(c3=utils.EMPTY, d4=utils.WHITE_PAWN)
    after_black = after_white.copy()
    after_black.update(f6=utils.EMPTY, e5=utils.BLACK_PAWN)

    game = utils.GameReconstructor()
    game.update(start)
    first = game.update(after_white)
    assert first and first['notation'] == 'c3 -> d4'
    expected_position = game.previous_state.copy()

    noisy = after_white.copy()
    noisy['a1'] = utils.WHITE_PAWN  # false positive on a square not involved
    assert game.update(noisy) is None
    assert game.previous_state == expected_position
    assert game.side_to_move == 'black'
    # Repeated noisy reads are ignored instead of producing console warnings.
    assert game.update(noisy) is None

    second = game.update(after_black)
    assert second and second['notation'] == 'f6 -> e5'


def test_isolated_false_square_is_corrected():
    start = board(c3=utils.WHITE_PAWN, f6=utils.BLACK_PAWN)
    after_white = start.copy()
    after_white.update(c3=utils.EMPTY, d4=utils.WHITE_PAWN)
    noisy_after_white = after_white.copy()
    noisy_after_white['a1'] = utils.WHITE_PAWN

    game = utils.GameReconstructor()
    game.update(start)
    move = game.update(noisy_after_white)
    assert move and move['notation'] == 'c3 -> d4'
    assert move['corrected_detection_squares'] == ['a1']
    assert game.previous_state == after_white


def test_wrong_side_move_is_not_accepted_after_noise():
    start = board(c3=utils.WHITE_PAWN, f6=utils.BLACK_PAWN,
                  g7=utils.BLACK_PAWN, f4=utils.WHITE_PAWN)
    after_white = start.copy()
    after_white.update(c3=utils.EMPTY, d4=utils.WHITE_PAWN)
    # It is black's turn now. A legal-looking white move must not be accepted.
    wrong_white = after_white.copy()
    wrong_white.update(f4=utils.EMPTY, e5=utils.WHITE_PAWN)

    game = utils.GameReconstructor()
    game.update(start)
    assert game.update(after_white)['side'] == 'white'
    assert game.update(wrong_white) is None
    assert game.side_to_move == 'black'
    assert len(game.history) == 1


def test_one_frame_piece_flicker_is_smoothed():
    tracker = StableBoardTracker.__new__(StableBoardTracker)
    tracker.smoothing_window = 5
    tracker.detection_history = deque(maxlen=tracker.smoothing_window)

    start = board(c3=utils.WHITE_PAWN)
    noisy = start.copy()
    noisy['c3'] = utils.EMPTY

    def fields_for(state):
        return {
            square: {'piece': piece, 'conf': 0.9, 'center': (25, 25)}
            for square, piece in state.items()
        }

    for _ in range(3):
        tracker._smooth_detection(start, fields_for(start))
    smoothed, _ = tracker._smooth_detection(noisy, fields_for(noisy))
    assert smoothed['c3'] == utils.WHITE_PAWN
    smoothed, _ = tracker._smooth_detection(start, fields_for(start))
    assert smoothed['c3'] == utils.WHITE_PAWN


def test_promotion():
    start = board(f7=utils.WHITE_PAWN)
    route = next(
        move for move in utils.generate_legal_moves(start, 'white')
        if move['path'] == ['f7', 'g8']
    )
    game = utils.GameReconstructor()
    game.update(start)
    move = game.update(route['states_after'][0])
    assert move and move['promotion']
    assert route['states_after'][0]['g8'] == utils.WHITE_KING



def test_promotion_uses_back_rank_not_visual_crown_detection():
    """A pawn reported by the camera on the crown row is logically a king."""
    start = board(f7=utils.WHITE_PAWN, a6=utils.BLACK_PAWN)
    game = utils.GameReconstructor()
    game.update(start)

    promotion = next(
        move for move in utils.generate_legal_moves(start, 'white')
        if move['path'] == ['f7', 'g8']
    )
    camera_after_promotion = promotion['states_after'][-1].copy()
    camera_after_promotion['g8'] = utils.WHITE_PAWN  # camera misses the crown

    move = game.update(camera_after_promotion)
    assert move is not None
    assert move['promotion'] is True
    assert 'promocja na damke' in move['notation']
    assert game.previous_state['g8'] == utils.WHITE_KING

    # The black move confirms the turn switch. The camera still labels g8 as
    # an ordinary pawn, but the rules engine must retain its king identity.
    black_move = next(
        move for move in utils.generate_legal_moves(game.previous_state, 'black')
        if move['path'] == ['a6', 'b5']
    )
    camera_after_black = black_move['states_after'][-1].copy()
    camera_after_black['g8'] = utils.WHITE_PAWN
    accepted_black = game.update(camera_after_black)
    assert accepted_black and accepted_black['path'] == ['a6', 'b5']
    assert game.previous_state['g8'] == utils.WHITE_KING

    # A crowned piece must move as a king even when it leaves the back row
    # and the vision model continues to call it a pawn.
    king_move = next(
        move for move in utils.generate_legal_moves(game.previous_state, 'white')
        if move['path'] == ['g8', 'f7']
    )
    camera_after_king_move = king_move['states_after'][-1].copy()
    camera_after_king_move['f7'] = utils.WHITE_PAWN
    accepted_king = game.update(camera_after_king_move)
    assert accepted_king and accepted_king['path'] == ['g8', 'f7']
    assert game.previous_state['f7'] == utils.WHITE_KING



def test_capture_onto_king_row_promotes_without_crown_detection():
    start = board(b6=utils.WHITE_PAWN, c7=utils.BLACK_PAWN, h6=utils.BLACK_PAWN)
    game = utils.GameReconstructor()
    game.update(start)

    capture = next(
        move for move in utils.generate_legal_moves(start, 'white')
        if move['path'] == ['b6', 'd8']
    )
    assert capture['promotion'] is True
    camera_state = capture['states_after'][-1].copy()
    camera_state['d8'] = utils.WHITE_PAWN  # vision still reports an ordinary man

    accepted = game.update(camera_state)
    assert accepted is not None
    assert accepted['captured'] == ['c7']
    assert accepted['promotion'] is True
    assert game.previous_state['d8'] == utils.WHITE_KING
    assert game.previous_state['c7'] == utils.EMPTY


def test_black_pawn_is_promoted_on_rank_one_by_rules():
    position = board(a3=utils.WHITE_PAWN, b1=utils.BLACK_PAWN)
    logical = utils._normalise_board_state(position)
    assert logical['b1'] == utils.BLACK_KING


def test_wait_for_initial_position():
    game = utils.GameReconstructor(wait_for_start_position=True)
    assert game.update(EMPTY_STATE) is None
    partial = board(a3=utils.WHITE_PAWN, h6=utils.BLACK_PAWN)
    assert game.update(partial) is None
    assert game.previous_state is None


def test_save_notation():
    start = board(c3=utils.WHITE_PAWN)
    route = next(
        move for move in utils.generate_legal_moves(start, 'white')
        if move['path'] == ['c3', 'd4']
    )
    game = utils.GameReconstructor()
    game.update(start)
    game.update(route['states_after'][0])
    with tempfile.TemporaryDirectory() as temp_dir:
        output = Path(temp_dir) / 'partia.txt'
        utils.save_game_notation(game.history, output)
        assert output.read_text(encoding='utf-8').strip() == 'Ruch 1: c3 -> d4'



def test_recover_two_plies_after_a_missed_board_state():
    """A missed/flickering intermediate board must not stop later moves."""
    start = board(c3=utils.WHITE_PAWN, f6=utils.BLACK_PAWN,
                  a3=utils.WHITE_PAWN)
    after_white = start.copy()
    after_white.update(c3=utils.EMPTY, d4=utils.WHITE_PAWN)

    game = utils.GameReconstructor()
    game.update(start)
    first = game.update(after_white)
    assert first and first['notation'] == 'c3 -> d4'

    # The black move is not supplied as a separate observation.  The camera
    # only sees the position after black and white have both moved.
    after_black = after_white.copy()
    after_black.update(f6=utils.EMPTY, g5=utils.BLACK_PAWN)
    after_second_white = after_black.copy()
    after_second_white.update(a3=utils.EMPTY, b4=utils.WHITE_PAWN)

    noisy_final = after_second_white.copy()
    noisy_final['a1'] = utils.WHITE_PAWN  # one unrelated flickering detection
    recovered = game.update(noisy_final)
    assert recovered and recovered['type'] == 'recovered'
    assert [move['notation'] for move in recovered['moves']] == [
        'f6 -> g5', 'a3 -> b4'
    ]
    assert len(game.history) == 3
    assert game.side_to_move == 'black'
    assert game.previous_state == after_second_white


def test_tracker_keeps_vote_history_during_temporary_block():
    """A single hand/motion block should not erase the last good detections."""
    initial = np.zeros((256, 256, 3), dtype=np.uint8)
    tracker = StableBoardTracker(initial)
    sample_state = board(c3=utils.WHITE_PAWN)
    metadata = {
        square: (0.9, (25, 25)) for square in sample_state
    }
    tracker.detection_history.append((sample_state, metadata))
    history_size = len(tracker.detection_history)
    tracker._visibility = lambda image, tiles: (True, False, False)

    tracker.update(initial, lambda unused: (sample_state, {}))

    assert tracker.blocked
    assert len(tracker.detection_history) == history_size
    assert tracker.required_reads == 3

def run_tests():
    test_ordinary_moves()
    test_men_can_capture_backward_and_promote_on_the_opposite_edge()
    test_men_capture_in_both_diagonal_directions()
    test_flying_king_can_move_multiple_squares()
    test_flying_king_capture_can_land_on_any_empty_square_beyond_piece()
    test_flying_king_can_make_multiple_captures()
    test_backward_capture_promotion_continues_as_flying_king()
    test_reconstructor_accepts_flying_king_move()
    test_reconstructor_accepts_flying_king_capture()
    test_reconstructor_keeps_king_after_backward_capture_promotion()
    test_capture_is_optional_when_another_piece_can_move_normally()
    test_reported_sequence_continues_after_sixth_move_with_optional_capture()
    test_multiple_capture()
    test_multiple_capture_final_state_only()
    test_multiple_capture_survives_noisy_intermediate_read()
    test_noise_does_not_change_position_or_turn()
    test_isolated_false_square_is_corrected()
    test_wrong_side_move_is_not_accepted_after_noise()
    test_one_frame_piece_flicker_is_smoothed()
    test_promotion()
    test_promotion_uses_back_rank_not_visual_crown_detection()
    test_capture_onto_king_row_promotes_without_crown_detection()
    test_black_pawn_is_promoted_on_rank_one_by_rules()
    test_wait_for_initial_position()
    test_save_notation()
    test_recover_two_plies_after_a_missed_board_state()
    test_tracker_keeps_vote_history_during_temporary_block()
    print('Wszystkie testy etapu 3 zakonczone poprawnie.')


if __name__ == '__main__':
    run_tests()
