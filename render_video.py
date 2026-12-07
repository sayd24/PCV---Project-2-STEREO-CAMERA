import os
import csv
import cv2
import numpy as np
import config
import common


def main():
    calib = common.load_calibration()
    if calib is None:
        raise RuntimeError("Kalibrasi belum ditemukan di result/stereo_params.npz")

    if not os.path.exists(config.CSV_HASIL_PATH):
        raise RuntimeError("File hasil/hasil_ukur.csv belum ditemukan")

    records = {}
    with open(config.CSV_HASIL_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            records[r["kategori"]] = r

    cap = cv2.VideoCapture(config.DEFAULT_VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Video tidak bisa dibuka: {config.DEFAULT_VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0:
        fps = config.RECORD_FPS

    w, h = config.FRAME_WIDTH, config.FRAME_HEIGHT
    out_path = os.path.join(config.HASIL_DIR, "rekaman_hasil.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 2, h))
    stereo = common.create_sgbm_matcher()

    warna = {
        "subjek_tinggi": (60, 230, 60),
        "objek_panjang": (235, 70, 235),
        "objek_lebar": (0, 225, 255),
        "objek_tinggi": (255, 160, 40),
    }

    idx = 0
    print("Merender video hasil dari kategori:", list(records.keys()))
    while True:
        ret, pair = cap.read()
        if not ret:
            break
        mid_x = pair.shape[1] // 2
        rl, rr = common.rectify_pair(pair[:, :mid_x], pair[:, mid_x:], calib)
        disp = common.compute_disparity(stereo, rl, rr)
        dvis = common.render_disparity_colormap(disp)
        vis = rl.copy()

        common.draw_label_box(
            vis,
            f"t={idx / fps:.1f}s | fx={calib['fx']:.0f}px | B={calib['baseline_cm']:.2f}cm",
            (12, 26),
            (15, 15, 15),
            (0, 255, 255),
            0.48,
        )

        for k, r in records.items():
            p1 = (int(float(r["x1_px"])), int(float(r["y1_px"])))
            p2 = (int(float(r["x2_px"])), int(float(r["y2_px"])))
            c = warna.get(k, (0, 255, 255))
            cv2.line(vis, p1, p2, c, 2, cv2.LINE_AA)
            cv2.circle(vis, p1, 4, c, -1)
            cv2.circle(vis, p2, 4, c, -1)

        if "subjek_tinggi" in records:
            rs = records["subjek_tinggi"]
            sx = min(w - 220, max(int(float(rs["x1_px"])), int(float(rs["x2_px"]))) + 16)
            sy = (int(float(rs["y1_px"])) + int(float(rs["y2_px"]))) // 2
            common.draw_label_box(
                vis,
                f"Tinggi: {float(rs['ukuran_cm']):.1f} cm | Z={float(rs['jarak_kamera_cm']):.1f} cm",
                (sx, sy),
                (20, 20, 20),
                (60, 230, 60),
                0.45,
            )

        objs = [
            f"{float(records[k]['ukuran_cm']):.1f}"
            for k in ("objek_panjang", "objek_lebar", "objek_tinggi")
            if k in records
        ]
        if objs:
            ro = records.get("objek_panjang", list(records.values())[0])
            ox = max(10, min(w - 220, int(float(ro["x1_px"])) - 40))
            oy = min(h - 20, int(float(ro["y1_px"])) + 25)
            common.draw_label_box(
                vis,
                f"Objek: {' x '.join(objs)} cm | Z={float(ro['jarak_kamera_cm']):.1f} cm",
                (ox, oy),
                (25, 15, 25),
                (245, 120, 245),
                0.45,
            )

        common.draw_label_box(dvis, "disparity (SGBM)", (12, 26), (15, 15, 15), (255, 255, 255), 0.48)
        writer.write(np.hstack([vis, dvis]))
        idx += 1

    cap.release()
    writer.release()
    print(f"Selesai! Total frame dirender: {idx} -> {out_path}")


if __name__ == "__main__":
    main()
