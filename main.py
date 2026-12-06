import cv2
import numpy as np
import utils


def main():
    video_path = 'partia.mp4'
    calib_path = 'calibration.npz'

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Nie mozna otworzyc pliku partia.mp4")

    init_frames = []
    camera_matrix, dist_coeffs = None, None
    for idx in range(30):
        ret, raw = cap.read()
        if not ret:
            break
        if camera_matrix is None:
            camera_matrix, dist_coeffs = utils.create_default_camera_params(raw.shape)
        if idx % 2 == 0:
            init_frames.append(utils.preprocess_frame(raw, camera_matrix, dist_coeffs))

    if not init_frames:
        raise RuntimeError("Plik partia.mp4 nie zawiera klatek wideo.")

    ref_frame = np.median(np.stack(init_frames, axis=0), axis=0).astype(np.uint8)
    H, corners = utils.find_board_homography(ref_frame)
    utils.save_calibration(camera_matrix, dist_coeffs, H, corners, output_path=calib_path)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame = utils.preprocess_frame(raw_frame, camera_matrix, dist_coeffs)
        board_8x8, fields = utils.warp_and_split_board(frame, H)

        cv2.imshow('Wyprostowana plansza 8x8', board_8x8)

        if cv2.waitKey(20) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()