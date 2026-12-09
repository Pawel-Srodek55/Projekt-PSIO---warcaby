import argparse

import cv2
import numpy as np

import utils
from board_detection import ReferencePieceDetector, StableBoardTracker


PREVIEW_WINDOW = 'Automatyczna detekcja siatki'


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


def run(cap, use_camera, reference_path):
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
    tracker = StableBoardTracker(initial_board)
    if not use_camera:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:
        ok, raw_frame = cap.read()
        if not ok:
            if use_camera or not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                break
            ok, raw_frame = cap.read()
            if not ok:
                break
            tracker = StableBoardTracker(initial_board)

        frame = utils.preprocess_frame(raw_frame, undistort_maps=undistort_maps)
        board = cv2.warpPerspective(frame, H, board_dimensions)
        fields = tracker.update(board, detect)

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

        if fields is not None:
            utils.draw_detected_pieces(vis_grid, fields)
        if tracker.blocked:
            cv2.putText(vis_grid, 'Ruch lub zasloniecie - stan wstrzymany', (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.64, (0, 255, 255), 2)

        cv2.imshow(PREVIEW_WINDOW, preview_small)
        cv2.imshow('Wyprostowana plansza 8x8', vis_grid)

        if cv2.waitKey(1 if use_camera else 20) & 0xFF == 27:
            break


def main():
    parser = argparse.ArgumentParser(description='Detekcja pionkow na planszy warcabowej.')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--video', default='partia.mp4', help='plik wideo (domyslnie partia.mp4)')
    source.add_argument('--camera', type=int, nargs='?', const=0, help='indeks kamery (domyslnie 0)')
    parser.add_argument('--empty-reference', help='pelna klatka z pusta plansza, w ukladzie zrodla')
    args = parser.parse_args()

    use_camera = args.camera is not None
    cap = cv2.VideoCapture(args.camera if use_camera else args.video)
    try:
        if not cap.isOpened():
            raise RuntimeError('Nie mozna otworzyc zrodla obrazu.')
        run(cap, use_camera, args.empty_reference)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
