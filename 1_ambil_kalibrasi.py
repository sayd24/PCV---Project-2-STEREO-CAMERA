import os
import glob
import time
import cv2
import numpy as np
import config
import common


def main():
    common.ensure_directories()
    cap_l = common.open_camera(config.CAM_LEFT_ID)
    cap_r = common.open_camera(config.CAM_RIGHT_ID)
    if not cap_l.isOpened() or not cap_r.isOpened():
        raise RuntimeError("Kamera kiri/kanan gagal dibuka. Jalankan tools/cek_kamera.py dulu.")

    existing = sorted(glob.glob(os.path.join(config.DATASET_LEFT_DIR, "pair_*.png")))
    count = len(existing)
    auto_mode = False
    last_auto_ts = 0.0
    board_size = tuple(config.CHESSBOARD_SIZE)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    state = {"clicked": False}
    win_name = "1. Ambil Citra Kalibrasi Chessboard"
    cv2.namedWindow(win_name)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["clicked"] = True

    cv2.setMouseCallback(win_name, on_mouse)

    print("=== 1. AMBIL CITRA KALIBRASI CHESSBOARD ===")
    print(f"Inner corners papan catur : {board_size} | Ukuran kotak : {config.SQUARE_SIZE_CM} cm")
    print("[Klik Kiri / SPASI] Simpan Pasangan | [A] Toggle Auto-Capture | [Q] Keluar")

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()
        if not ret_l or not ret_r:
            continue

        gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

        found_l, corners_l = cv2.findChessboardCorners(gray_l, board_size, None)
        found_r, corners_r = cv2.findChessboardCorners(gray_r, board_size, None)

        vis_l = frame_l.copy()
        vis_r = frame_r.copy()
        if found_l:
            corners_l_sub = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(vis_l, board_size, corners_l_sub, found_l)
        if found_r:
            corners_r_sub = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(vis_r, board_size, corners_r_sub, found_r)

        both_ok = bool(found_l and found_r)
        now = time.time()
        should_save = False

        if state["clicked"]:
            state["clicked"] = False
            if both_ok:
                should_save = True
            else:
                print("[INFO] Sudut chessboard belum terdeteksi lengkap di kedua kamera.")

        if auto_mode and both_ok and (now - last_auto_ts) >= 1.5:
            should_save = True
            last_auto_ts = now

        combined = np.hstack([vis_l, vis_r])
        mode_txt = "AUTO: ON" if auto_mode else "AUTO: OFF"
        status_txt = "SIAP SIMPAN (TAHAN DIAM)" if both_ok else "ARAHKAN CHESSBOARD KE KEDUA KAMERA"
        common.draw_label_box(
            combined,
            f"Tersimpan: {count} | {mode_txt} | {status_txt} | [Klik Kiri] Capture [A] Auto [Q] Keluar",
            (12, 28),
            bg_color=(0, 120, 0) if both_ok else (30, 30, 30),
        )
        cv2.imshow(win_name, combined)
        key = cv2.waitKey(20) & 0xFF

        if key == ord(" ") and both_ok:
            should_save = True
        elif key == ord("a"):
            auto_mode = not auto_mode
        elif key in (ord("q"), 27):
            break

        if should_save:
            count += 1
            fname = f"pair_{count:03d}.png"
            cv2.imwrite(os.path.join(config.DATASET_LEFT_DIR, fname), frame_l)
            cv2.imwrite(os.path.join(config.DATASET_RIGHT_DIR, fname), frame_r)
            print(f"[OK] Tersimpan pasangan #{count}: {fname}")

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
