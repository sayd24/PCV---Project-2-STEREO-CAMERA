import os
import re
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import common


def scan_cameras(max_idx=5):
    available = []
    for idx in range(max_idx + 1):
        cap = common.open_camera(idx)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                available.append((idx, frame.shape[1], frame.shape[0]))
        cap.release()
    return available


def simpan_id_ke_config(left_id, right_id):
    cfg_path = os.path.join(config.BASE_DIR, "config.py")
    with open(cfg_path, "r", encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"^CAM_LEFT_ID\s*=\s*\d+", f"CAM_LEFT_ID = {int(left_id)}", text, flags=re.MULTILINE)
    text = re.sub(r"^CAM_RIGHT_ID\s*=\s*\d+", f"CAM_RIGHT_ID = {int(right_id)}", text, flags=re.MULTILINE)
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    print("=== PEMINDAIAN KAMERA AKTIF ===")
    cams = scan_cameras(5)
    if not cams:
        print("Tidak ada kamera yang terdeteksi.")
        return
    for idx, w, h in cams:
        print(f" - Kamera ID {idx}: {w}x{h}")

    left_id = config.CAM_LEFT_ID
    right_id = config.CAM_RIGHT_ID
    print(f"Membuka preview Kiri={left_id}, Kanan={right_id}")
    print("[X] Tukar ID Kiri/Kanan | [S] Simpan ID ke config.py | [Q] Keluar")

    cap_l = common.open_camera(left_id)
    cap_r = common.open_camera(right_id)

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()

        if not ret_l:
            frame_l = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), dtype=np.uint8)
            common.draw_label_box(frame_l, f"Kamera Kiri (ID {left_id}) Tidak Terbaca", (20, 40), bg_color=(0, 0, 180))
        else:
            common.draw_label_box(frame_l, f"KIRI (ID {left_id})", (15, 30), bg_color=(0, 120, 0))

        if not ret_r:
            frame_r = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), dtype=np.uint8)
            common.draw_label_box(frame_r, f"Kamera Kanan (ID {right_id}) Tidak Terbaca", (20, 40), bg_color=(0, 0, 180))
        else:
            common.draw_label_box(frame_r, f"KANAN (ID {right_id})", (15, 30), bg_color=(180, 80, 0))

        combined = np.hstack([frame_l, frame_r])
        common.draw_label_box(
            combined,
            "[X] Tukar Kiri/Kanan | [S] Simpan ke config.py | [Q] Keluar",
            (15, combined.shape[0] - 15),
        )
        cv2.imshow("Cek Kamera Stereo", combined)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("x"):
            cap_l.release()
            cap_r.release()
            left_id, right_id = right_id, left_id
            print(f"Ditukar -> Kiri={left_id}, Kanan={right_id}")
            cap_l = common.open_camera(left_id)
            cap_r = common.open_camera(right_id)
        elif key == ord("s"):
            simpan_id_ke_config(left_id, right_id)
            print(f"[OK] Disimpan ke config.py: CAM_LEFT_ID={left_id}, CAM_RIGHT_ID={right_id}")
        elif key in (ord("q"), 27):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
