import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import common


def main():
    cap_l = common.open_camera(config.CAM_LEFT_ID)
    cap_r = common.open_camera(config.CAM_RIGHT_ID)
    if not cap_l.isOpened() or not cap_r.isOpened():
        raise RuntimeError("Gagal membuka kamera kiri/kanan. Jalankan tools/cek_kamera.py terlebih dahulu.")

    print("=== CEK KESEJAJARAN FISIK STEREO ===")
    print("Pastikan objek yang sama berada pada garis horizontal hijau yang sama. Tekan [Q] keluar.")

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()
        if not ret_l or not ret_r:
            continue

        combined = np.hstack([frame_l, frame_r])
        h, w = combined.shape[:2]
        for y in range(40, h, 40):
            cv2.line(combined, (0, y), (w, y), (0, 255, 0), 1)

        common.draw_label_box(combined, "Sejajarkan tinggi objek pada garis hijau | [Q] Keluar", (15, 28))
        cv2.imshow("Cek Kesejajaran Kamera Stereo", combined)
        if (cv2.waitKey(20) & 0xFF) in (ord("q"), 27):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
