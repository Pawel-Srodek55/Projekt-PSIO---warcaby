import argparse

import cv2
import numpy as np

import utils
from board_detection import ReferencePieceDetector, StableBoardTracker


PREVIEW_WINDOW = 'Automatyczna detekcja siatki'


def video_position(cap, fps):
    index = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
    milliseconds = cap.get(cv2.CAP_PROP_POS_MSEC)
    seconds = milliseconds / 1000 if np.isfinite(milliseconds) and milliseconds > 0 else None
    if seconds is None and fps:
        seconds = index / fps
    return index, seconds


def draw_debug_view(grid, fields, tracker, show_raw, index, seconds, confirmation, logical_state=None):
    height = grid.shape[0]
    view = cv2.copyMakeBorder(grid, 0, 68, 0, 0, cv2.BORDER_CONSTANT)
    if fields is not None:
        utils.draw_detected_pieces(view, fields, logical_state=logical_state)

    time_display = '--:--.---'
    if seconds is not None:
        minutes, remainder = divmod(round(seconds * 1000), 60_000)
        whole_seconds, milliseconds = divmod(remainder, 1000)
        time_display = f'{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}'

    mode = 'Surowa detekcja' if show_raw else 'Stan zatwierdzony'
    if not show_raw and fields is None:
        mode = 'Brak zatwierdzonego stanu'
    reasons = {'motion': 'Ruch', 'occlusion': 'Zasloniecie siatki',
               'visibility': 'Slaba widocznosc siatki'}
    if tracker.blocked:
        status = reasons[tracker.block_reason] + ' - aktualizacja wstrzymana'
    elif tracker.reads >= tracker.required_reads:
        status = 'Stan potwierdzony'
    elif tracker.unstable:
        status = 'Niestabilny wynik'
    else:
        status = confirmation if tracker.state is None else 'Potwierdzanie nowego stanu'
    progress = min(tracker.reads, tracker.required_reads)
    cv2.putText(view, f'Klatka {index + 1}  |  {time_display}  |  {mode}  |  D: widok',
                (12, height + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1)
    cv2.putText(view, f'{status}  |  Zgodne odczyty: {progress}/{tracker.required_reads}',
                (12, height + 51), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 1)
    return view


def median_reference(cap, first_frame, undistort_maps):
    frames = [utils.preprocess_frame(first_frame, undistort_maps=undistort_maps)]
    for idx in range(1, 30):
        ok, raw = cap.read()
        if not ok:
            break
        if idx % 2 == 0:
            frames.append(utils.preprocess_frame(raw, undistort_maps=undistort_maps))
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def capture_empty_reference(cap, first_frame, undistort_maps):
    raw = first_frame
    while True:
        frame = utils.preprocess_frame(raw, undistort_maps=undistort_maps)
        preview = cv2.resize(frame, (0, 0), fx=0.48, fy=0.48)
        cv2.putText(preview, 'Oproznij plansze i nacisnij E. Esc konczy.',
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow(PREVIEW_WINDOW, preview)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord('e'), ord('E')):
            return frame
        if key == 27:
            return None
        ok, raw = cap.read()
        if not ok:
            raise RuntimeError('Nie mozna odczytac klatki z kamery.')


def run(cap, use_camera, reference_path, *, debug=False, moves_output='partia.txt',
        analysis_output='analiza_strategiczna.txt', engine_depth=3):
    ok, raw = cap.read()
    if not ok:
        raise RuntimeError('Brak klatek w zrodle obrazu.')
    camera_matrix, dist_coeffs = utils.create_default_camera_params(raw.shape)
    undistort_maps = utils.create_undistort_maps(raw.shape, camera_matrix, dist_coeffs)

    has_empty_reference = reference_path is not None or use_camera
    if reference_path is not None:
        image = cv2.imread(reference_path)
        if image is None or image.shape != raw.shape:
            raise RuntimeError('Wzorzec musi byc klatka w tej samej rozdzielczosci co zrodlo obrazu.')
        ref_frame = utils.preprocess_frame(image, undistort_maps=undistort_maps)
    elif use_camera:
        ref_frame = capture_empty_reference(cap, raw, undistort_maps)
        if ref_frame is None:
            return
    else:
        ref_frame = median_reference(cap, raw, undistort_maps)

    H, corners = utils.find_board_homography(ref_frame)
    active_parity = utils.detect_active_parity(ref_frame, H)
    board_dimensions = (utils.BOARD_SIZE, utils.BOARD_SIZE)
    initial_board = cv2.warpPerspective(ref_frame, H, board_dimensions)
    layout = utils.split_board(initial_board, active_parity=active_parity)
    utils.save_calibration(camera_matrix, dist_coeffs, H, corners)
    if has_empty_reference:
        detect = ReferencePieceDetector(initial_board, active_parity).detect
        if use_camera:
            print('Wzorzec gotowy. Mozesz ustawic pionki.')
    else:
        color_ref = utils.calibrate_piece_colors(ref_frame, H, active_parity=active_parity)
        yolo_model = utils.load_piece_detector()

        def detect(board):
            board = utils.normalize_board_illumination(board, active_parity=active_parity)
            fields = utils.split_board(board, active_parity=active_parity)
            return utils.detect_pieces(board, fields, yolo_model=yolo_model, color_ref=color_ref)

    H_inv = np.linalg.inv(H)
    tracker = StableBoardTracker(initial_board, active_parity=active_parity)
    reconstructor = utils.GameReconstructor(wait_for_start_position=has_empty_reference)
    strategic_analysis = []
    utils.save_game_notation(reconstructor.history, moves_output)
    utils.save_strategic_analysis(strategic_analysis, analysis_output)
    print(f'Notacja partii bedzie zapisywana do: {moves_output}')
    print(f'Analiza strategiczna bedzie zapisywana do: {analysis_output}')
    paused = False
    show_raw = False
    raw_fields = None
    confirmation = 'Potwierdzanie po starcie'
    detect_for_tracker = detect
    if not use_camera:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if debug:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else None
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        def detect_for_tracker(board):
            nonlocal raw_fields
            state, raw_fields = detect(board)
            return state, raw_fields

    while True:
        ok, raw_frame = cap.read()
        if not ok:
            break

        frame = utils.preprocess_frame(raw_frame, undistort_maps=undistort_maps)
        board = cv2.warpPerspective(frame, H, board_dimensions)
        raw_fields = None
        fields = tracker.update(board, detect_for_tracker)

        if (not tracker.blocked and tracker.state is not None
                and tracker.reads >= tracker.required_reads):
            board_before = (
                reconstructor.previous_state.copy()
                if reconstructor.previous_state is not None else None
            )
            game_event = reconstructor.update(tracker.state)
            if game_event is not None:
                if game_event['type'] == 'move':
                    print(game_event['message'])
                    utils.save_game_notation(reconstructor.history, moves_output)
                    if board_before is not None:
                        analysis = utils.analyze_move(board_before, game_event, depth=engine_depth)
                        strategic_analysis.append(analysis)
                        utils.save_strategic_analysis(strategic_analysis, analysis_output)
                        print(f"[ETAP 4] Silnik: {analysis['best_notation']} ({analysis['best_score']:.1f}) | "
                              f"Gracz: {analysis['player_score']:.1f} | roznica: {analysis['score_diff']:+.1f}")
                elif game_event['type'] == 'recovered':
                    print('[REKONSTRUKCJA] ' + game_event['message'])
                    state_cursor = board_before
                    for recovered_move in game_event['moves']:
                        print(recovered_move['message'])
                        if state_cursor is not None:
                            analysis = utils.analyze_move(state_cursor, recovered_move, depth=engine_depth)
                            strategic_analysis.append(analysis)
                            print(f"[ETAP 4] Silnik: {analysis['best_notation']} ({analysis['best_score']:.1f}) | "
                                  f"Gracz: {analysis['player_score']:.1f} | roznica: {analysis['score_diff']:+.1f}")
                            legal = utils.generate_legal_moves(state_cursor, recovered_move['side'])
                            key = (tuple(recovered_move['path']), tuple(recovered_move['captured']), recovered_move['promotion'])
                            matched = next((m for m in legal if (tuple(m['path']), tuple(m['captured']), m['promotion']) == key), None)
                            state_cursor = matched['states_after'][-1] if matched is not None else None
                    utils.save_game_notation(reconstructor.history, moves_output)
                    utils.save_strategic_analysis(strategic_analysis, analysis_output)
                else:
                    squares = ', '.join(game_event.get('changed_squares', []))
                    print(f"[REKONSTRUKCJA] {game_event['message']} Zmienione pola: {squares}")

        preview = frame.copy()
        for i in range(9):
            pos = i * (utils.BOARD_SIZE / 8.0)
            line_pts = np.array(
                [[[pos, 0]], [[pos, utils.BOARD_SIZE]], [[0, pos]], [[utils.BOARD_SIZE, pos]]],
                dtype=np.float32
            )
            proj = cv2.perspectiveTransform(line_pts, H_inv).reshape(4, 2).astype(np.int32)
            col = (0, 255, 0) if i in (0, 8) else (0, 200, 120)
            thick = 3 if i in (0, 8) else 1
            cv2.line(preview, tuple(proj[0]), tuple(proj[1]), col, thick)
            cv2.line(preview, tuple(proj[2]), tuple(proj[3]), col, thick)

        preview_small = cv2.resize(preview, (0, 0), fx=0.48, fy=0.48)

        vis_grid = board.copy()
        for name, info in layout.items():
            x1, y1, x2, y2 = info['bbox']
            cv2.rectangle(vis_grid, (x1, y1), (x2, y2), (0, 255, 0), 1)
            if info['is_dark']:
                cv2.putText(vis_grid, name, (x1 + 8, y1 + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow(PREVIEW_WINDOW, preview_small)

        if not debug:
            if fields is not None:
                utils.draw_detected_pieces(vis_grid, fields, logical_state=reconstructor.previous_state)
            if tracker.blocked:
                cv2.putText(vis_grid, 'Ruch lub zasloniecie - stan wstrzymany', (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.64, (0, 255, 255), 2)
            cv2.imshow('Wyprostowana plansza 8x8', vis_grid)
            if cv2.waitKey(1 if use_camera else 20) & 0xFF == 27:
                return
            continue

        index, seconds = video_position(cap, fps)
        redraw = True
        while True:
            if redraw:
                if show_raw and raw_fields is None:
                    _, raw_fields = detect(board)
                displayed_fields = raw_fields if show_raw else fields
                logical_state = None if show_raw else reconstructor.previous_state
                view = draw_debug_view(vis_grid, displayed_fields, tracker, show_raw, index, seconds, confirmation, logical_state)
                cv2.imshow('Wyprostowana plansza 8x8', view)
                redraw = False
            key = cv2.waitKey(0 if paused else 20) & 0xFF
            if key == 27:
                return
            if key in (ord('d'), ord('D')):
                show_raw = not show_raw
                redraw = True
                continue
            if key == ord(' '):
                paused = not paused
            elif key in (ord('n'), ord('N')):
                paused = True
                if frame_count <= 0 or index < frame_count - 1:
                    break
            elif key in (ord('p'), ord('P')):
                paused = True
                if index > 0 and cap.set(cv2.CAP_PROP_POS_FRAMES, index - 1):
                    tracker.reset()
                    reconstructor.reset(wait_for_start_position=False)
                    strategic_analysis.clear()
                    utils.save_game_notation(reconstructor.history, moves_output)
                    utils.save_strategic_analysis(strategic_analysis, analysis_output)
                    confirmation = 'Potwierdzanie po cofnieciu'
                    break
            elif key in (ord('j'), ord('J'), ord('l'), ord('L')):
                if fps is None:
                    print('Skok o 10 s wymaga informacji o FPS nagrania.')
                else:
                    direction = -1 if key in (ord('j'), ord('J')) else 1
                    target = max(0, index + direction * round(10 * fps))
                    if frame_count > 0:
                        target = min(target, frame_count - 1)
                    if target != index and cap.set(cv2.CAP_PROP_POS_FRAMES, target):
                        tracker.reset()
                        reconstructor.reset(wait_for_start_position=False)
                        strategic_analysis.clear()
                        utils.save_game_notation(reconstructor.history, moves_output)
                        utils.save_strategic_analysis(strategic_analysis, analysis_output)
                        confirmation = 'Potwierdzanie po skoku'
                        break
            if not paused:
                break


def main():
    parser = argparse.ArgumentParser(description='Detekcja pionkow na planszy warcabowej.')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--video', default='partia.mp4', help='plik wideo (domyslnie partia.mp4)')
    source.add_argument('--camera', type=int, nargs='?', const=0, help='indeks kamery (domyslnie 0)')
    parser.add_argument('--empty-reference', help='pelna klatka z pusta plansza, w ukladzie zrodla')
    parser.add_argument('--debug', action='store_true', help='skroty i licznik klatek w pliku wideo')
    parser.add_argument('--moves-output', default='partia.txt', help='plik z odtworzona notacja partii')
    parser.add_argument('--analysis-output', default='analiza_strategiczna.txt', help='plik z analiza strategiczna etapu 4')
    parser.add_argument('--engine-depth', type=int, default=3, help='glebokosc przeszukiwania silnika Minimax')
    args = parser.parse_args()

    use_camera = args.camera is not None
    if args.debug and use_camera:
        parser.error('--debug jest dostepny tylko dla nagran wideo')
    cap = cv2.VideoCapture(args.camera if use_camera else args.video)
    try:
        if not cap.isOpened():
            raise RuntimeError('Nie mozna otworzyc zrodla obrazu.')
        if not use_camera:
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        run(cap, use_camera, args.empty_reference, debug=args.debug,
            moves_output=args.moves_output, analysis_output=args.analysis_output,
            engine_depth=args.engine_depth)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
