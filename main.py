import cv2
import numpy as np
import utils


def main():
    video_path = 'partia.mp4'
    calib_path = 'calibration.npz'
    model_path = 'best.pt'

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Nie mozna otworzyc pliku partia.mp4")

    init_frames = []
    camera_matrix, dist_coeffs = None, None
    undistort_maps = None
    for idx in range(30):
        ret, raw = cap.read()
        if not ret:
            break
        if camera_matrix is None:
            camera_matrix, dist_coeffs = utils.create_default_camera_params(raw.shape)
            undistort_maps = utils.create_undistort_maps(raw.shape, camera_matrix, dist_coeffs)
        if idx % 2 == 0:
            init_frames.append(utils.preprocess_frame(raw, undistort_maps=undistort_maps))

    if not init_frames:
        raise RuntimeError("Plik partia.mp4 nie zawiera klatek wideo.")

    ref_frame = np.median(np.stack(init_frames, axis=0), axis=0).astype(np.uint8)
    H, corners = utils.find_board_homography(ref_frame)
    active_parity = utils.detect_active_parity(ref_frame, H)
    color_ref = utils.calibrate_piece_colors(ref_frame, H, active_parity=active_parity)
    utils.save_calibration(camera_matrix, dist_coeffs, H, corners, output_path=calib_path)

    yolo_model = utils.load_piece_detector(model_path)
    smoother = utils.BoardStateSmoother(window_size=5)

    H_inv = np.linalg.inv(H)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame = utils.preprocess_frame(raw_frame, undistort_maps=undistort_maps)
        board_8x8, fields = utils.warp_and_split_board(frame, H, active_parity=active_parity)
        board_state, fields = utils.detect_pieces(
            board_8x8, fields, yolo_model=yolo_model, color_ref=color_ref
        )
        board_state, fields = smoother.update(board_state, fields)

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

        vis_grid = board_8x8.copy()
        for name, info in fields.items():
            x1, y1, x2, y2 = info['bbox']
            cv2.rectangle(vis_grid, (x1, y1), (x2, y2), (0, 255, 0), 1)
            if info['is_dark']:
                cv2.putText(vis_grid, name, (x1 + 8, y1 + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        vis_grid = utils.draw_detected_pieces(vis_grid, fields)

        cv2.imshow('Automatyczna detekcja siatki', preview_small)
        cv2.imshow('Wyprostowana plansza 8x8', vis_grid)

        if cv2.waitKey(20) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()