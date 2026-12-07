import os
import csv
import argparse
from datetime import datetime
import cv2
import numpy as np
import config
import common


CSV_FIELDS = [
    "kategori",
    "label",
    "frame_ke",
    "disparity_px",
    "jarak_kamera_cm",
    "z_titik1_cm",
    "z_titik2_cm",
    "x1_px",
    "y1_px",
    "x2_px",
    "y2_px",
    "jarak_px",
    "ukuran_cm",
    "waktu",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Disparity, Jarak & Pengukuran Subjek + Objek (cm)")
    parser.add_argument("--video", type=str, default=config.DEFAULT_VIDEO_PATH, help="Path file video stereo")
    return parser.parse_args()


def hitung_titik_3d_rectified(ur, vr, disparity, calib):
    fx = calib["fx"]
    fy = calib["fy"]
    cx = calib["cx"]
    cy = calib["cy"]
    B = calib["baseline_cm"]
    h_img, w_img = disparity.shape[:2]

    ur_i = int(round(float(ur)))
    vr_i = int(round(float(vr)))
    if not (0 <= ur_i < w_img and 0 <= vr_i < h_img):
        return None

    for r in (10, 20, 35):
        x1, y1 = max(0, ur_i - r), max(0, vr_i - r)
        x2, y2 = min(w_img, ur_i + r + 1), min(h_img, vr_i + r + 1)
        patch = disparity[y1:y2, x1:x2]
        valid = patch[patch >= float(config.MIN_DISP_VALID)]
        if valid.size >= 6:
            d_med = float(np.median(valid))
            if d_med >= float(config.MIN_DISP_VALID):
                Z = (fx * B) / d_med
                if float(config.MIN_DEPTH_CM) <= Z <= float(config.MAX_DEPTH_CM):
                    X = ((float(ur) - cx) * Z) / fx
                    Y = ((float(vr) - cy) * Z) / fy
                    return np.array([X, Y, Z], dtype=np.float64), Z, d_med
    return None


def baca_hasil_tersimpan(csv_path):
    records = {}
    if not os.path.exists(csv_path):
        return records
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            records[row["kategori"]] = row
    return records


def simpan_semua_hasil(csv_path, records):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for kat_key, _ in common.KATEGORI_URUTAN:
            if kat_key in records:
                writer.writerow(records[kat_key])


def main():
    args = parse_args()
    common.ensure_directories()

    if not os.path.exists(args.video) or os.path.getsize(args.video) < 1024:
        raise FileNotFoundError(f"File video '{args.video}' tidak ditemukan atau kosong. Rekam dulu via 4_rekam_video.py.")

    calib = common.load_calibration()
    if calib is None:
        raise FileNotFoundError("Parameter kalibrasi belum ada. Jalankan 2_kalibrasi.py terlebih dahulu.")

    stereo = common.create_sgbm_matcher()
    cap = cv2.VideoCapture(args.video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise RuntimeError(f"Video '{args.video}' tidak memiliki frame yang bisa dibaca.")

    csv_path = config.CSV_HASIL_PATH
    records = baca_hasil_tersimpan(csv_path)

    state = {
        "paused": False,
        "frame_idx": 0,
        "pts": [],
        "kat_idx": 0,
        "show_disp": False,
        "need_seek": False,
        "updating_bar": False,
        "cached_idx": -1,
        "cached_rect_l": None,
        "cached_rect_r": None,
        "cached_disp": None,
        "cached_disp_vis": None,
    }

    # Pilih otomatis kategori pertama yang belum terukur
    for idx_k, (k_key, _) in enumerate(common.KATEGORI_URUTAN):
        if k_key not in records:
            state["kat_idx"] = idx_k
            break

    win_name = "5. Disparity, Jarak & Pengukuran Subjek/Objek (cm)"
    cv2.namedWindow(win_name)

    def on_trackbar(val):
        if state["updating_bar"]:
            return
        state["frame_idx"] = int(val)
        state["paused"] = True
        state["pts"] = []
        state["need_seek"] = True

    cv2.createTrackbar("Frame", win_name, 0, max(1, total_frames - 1), on_trackbar)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["paused"] = True
            # Jika mode berdampingan dengan disparity aktif, batasi klik pada area kamera kiri
            w_cam = config.FRAME_WIDTH
            if state["cached_rect_l"] is not None:
                w_cam = state["cached_rect_l"].shape[1]
            if x >= w_cam:
                return
            if len(state["pts"]) >= 2:
                state["pts"] = [(x, y)]
            else:
                state["pts"].append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["pts"] = []

    cv2.setMouseCallback(win_name, on_mouse)

    print("=== 5. DISPARITY, JARAK & PENGUKURAN SUBJEK DAN OBJEK ===")
    print(f"Video      : {args.video}")
    print(f"Baseline   : {calib['baseline_cm']:.2f} cm | Focal Length fx : {calib['fx']:.2f} px")
    print(f"CSV Output : {csv_path}")
    print("\nKontrol:")
    print("  [SPASI]      : Play / Pause video")
    print("  [A] / [D]    : Geser frame mundur / maju")
    print("  [1..4]       : Pilih target (1=Tinggi Subjek, 2=Panjang Objek, 3=Lebar Objek, 4=Tinggi Objek)")
    print("  [Klik Kiri]  : Tandai 2 titik ujung (A lalu B) pada frame kiri ([Klik Kanan] Reset)")
    print("  [ENTER]      : Simpan ukuran & jarak ke CSV + simpan gambar bukti")
    print("  [V]          : Toggle tampilan berdampingan dengan Disparity Map")
    print("  [M]          : Simpan Disparity Map ke hasil/disparity_map.png")
    print("  [Q]          : Keluar")

    ret, pair = cap.read()
    if not ret:
        raise RuntimeError("Gagal membaca frame pertama video.")

    while True:
        if not state["paused"]:
            ret, new_pair = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                state["frame_idx"] = 0
                ret, new_pair = cap.read()
            else:
                state["frame_idx"] = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            pair = new_pair
            state["updating_bar"] = True
            cv2.setTrackbarPos("Frame", win_name, max(0, min(total_frames - 1, state["frame_idx"])))
            state["updating_bar"] = False
        elif state["need_seek"]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, state["frame_idx"])
            ret, new_pair = cap.read()
            if ret:
                pair = new_pair
            state["need_seek"] = False

        mid_x = pair.shape[1] // 2
        frame_l = pair[:, :mid_x]
        frame_r = pair[:, mid_x:]

        # Hitung rektifikasi dan disparity pada frame aktif
        if state["cached_idx"] != state["frame_idx"]:
            rect_l, rect_r = common.rectify_pair(frame_l, frame_r, calib)
            disp = common.compute_disparity(stereo, rect_l, rect_r)
            disp_vis = common.render_disparity_colormap(disp)
            state["cached_rect_l"] = rect_l
            state["cached_rect_r"] = rect_r
            state["cached_disp"] = disp
            state["cached_disp_vis"] = disp_vis
            state["cached_idx"] = state["frame_idx"]

        rect_l = state["cached_rect_l"]
        disp = state["cached_disp"]
        disp_vis = state["cached_disp_vis"].copy()
        view = rect_l.copy()

        kat_key, kat_label = common.KATEGORI_URUTAN[state["kat_idx"]]
        hasil_ukur = None

        if len(state["pts"]) >= 1:
            p1 = state["pts"][0]
            cv2.circle(view, p1, 6, (0, 0, 255), -1)
            cv2.circle(disp_vis, p1, 6, (255, 255, 255), 2)
            common.draw_label_box(view, "A", (p1[0] + 8, p1[1] - 6), bg_color=(0, 0, 180))

        if len(state["pts"]) == 2:
            p1, p2 = state["pts"][0], state["pts"][1]
            cv2.circle(view, p2, 6, (255, 100, 0), -1)
            cv2.circle(disp_vis, p2, 6, (255, 255, 255), 2)
            cv2.line(view, p1, p2, (0, 255, 255), 2)
            cv2.line(disp_vis, p1, p2, (255, 255, 255), 2)
            common.draw_label_box(view, "B", (p2[0] + 8, p2[1] - 6), bg_color=(180, 80, 0))

            res1 = hitung_titik_3d_rectified(p1[0], p1[1], disp, calib)
            res2 = hitung_titik_3d_rectified(p2[0], p2[1], disp, calib)
            jarak_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))

            if res1 is not None and res2 is not None:
                pos1, z1, d1 = res1
                pos2, z2, d2 = res2
                jarak_3d_cm = float(np.linalg.norm(pos2 - pos1))
                z_rata = 0.5 * (z1 + z2)
                d_rata = 0.5 * (d1 + d2)

                hasil_ukur = {
                    "disparity_px": d_rata,
                    "jarak_kamera_cm": z_rata,
                    "z1": z1,
                    "z2": z2,
                    "jarak_px": jarak_px,
                    "ukuran_cm": jarak_3d_cm,
                }

                tengah = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                common.draw_label_box(
                    view,
                    f"{kat_label}: {jarak_3d_cm:.2f} cm | Jarak Kamera Z: {z_rata:.1f} cm",
                    (max(10, tengah[0] - 120), max(60, tengah[1] - 12)),
                    bg_color=(0, 130, 0),
                )
            else:
                common.draw_label_box(
                    view,
                    "Disparity titik tidak valid (geser titik ke area bertekstur)",
                    (15, 65),
                    bg_color=(0, 0, 180),
                )

        # Status bar atas & checklist 4 item di pojok kiri bawah
        status = "PAUSE" if state["paused"] else "PLAY"
        common.draw_label_box(
            view,
            f"[{status}] Frame {state['frame_idx']}/{total_frames - 1} | Target [{state['kat_idx'] + 1}/4]: {kat_label}",
            (10, 24),
            bg_color=(20, 20, 20),
            text_color=(0, 255, 255),
            font_scale=0.45,
        )

        y_list = view.shape[0] - 88
        for idx_k, (k_key, k_lbl) in enumerate(common.KATEGORI_URUTAN):
            if k_key in records:
                r_item = records[k_key]
                txt = f"[{idx_k + 1}] {k_lbl}: {r_item['ukuran_cm']} cm (Z={r_item['jarak_kamera_cm']} cm)"
                col = (120, 255, 120)
            else:
                txt = f"[{idx_k + 1}] {k_lbl}: belum diukur"
                col = (0, 255, 255) if idx_k == state["kat_idx"] else (210, 210, 210)
            common.draw_label_box(view, txt, (10, y_list + idx_k * 22), bg_color=(25, 25, 25), text_color=col, font_scale=0.42)

        if state["show_disp"]:
            common.draw_label_box(disp_vis, "Disparity Map (StereoSGBM) | [V] Tutup", (10, 24), bg_color=(20, 20, 20))
            display_frame = np.hstack([view, disp_vis])
        else:
            display_frame = view

        cv2.imshow(win_name, display_frame)
        key = cv2.waitKey(30) & 0xFF

        if key == ord(" "):
            state["paused"] = not state["paused"]
            if not state["paused"]:
                state["pts"] = []
        elif key in (ord("a"), 81):
            state["paused"] = True
            state["frame_idx"] = max(0, state["frame_idx"] - 1)
            state["pts"] = []
            state["need_seek"] = True
            state["updating_bar"] = True
            cv2.setTrackbarPos("Frame", win_name, state["frame_idx"])
            state["updating_bar"] = False
        elif key in (ord("d"), 83):
            state["paused"] = True
            state["frame_idx"] = min(total_frames - 1, state["frame_idx"] + 1)
            state["pts"] = []
            state["need_seek"] = True
            state["updating_bar"] = True
            cv2.setTrackbarPos("Frame", win_name, state["frame_idx"])
            state["updating_bar"] = False
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
            state["kat_idx"] = int(chr(key)) - 1
            state["pts"] = []
            print(f"[TARGET] Aktif: {common.KATEGORI_URUTAN[state['kat_idx']][1]}")
        elif key == ord("v"):
            state["show_disp"] = not state["show_disp"]
        elif key == ord("m"):
            disp_pair_img = np.hstack([view, disp_vis])
            disp_out = os.path.join(config.HASIL_DIR, "disparity_map.png")
            cv2.imwrite(disp_out, disp_pair_img)
            print(f"[OK] Disparity map disimpan ke: {disp_out}")
        elif key in (13, ord("s")):
            if hasil_ukur is not None:
                records[kat_key] = {
                    "kategori": kat_key,
                    "label": kat_label,
                    "frame_ke": state["frame_idx"],
                    "disparity_px": round(hasil_ukur["disparity_px"], 2),
                    "jarak_kamera_cm": round(hasil_ukur["jarak_kamera_cm"], 2),
                    "z_titik1_cm": round(hasil_ukur["z1"], 2),
                    "z_titik2_cm": round(hasil_ukur["z2"], 2),
                    "x1_px": state["pts"][0][0],
                    "y1_px": state["pts"][0][1],
                    "x2_px": state["pts"][1][0],
                    "y2_px": state["pts"][1][1],
                    "jarak_px": round(hasil_ukur["jarak_px"], 2),
                    "ukuran_cm": round(hasil_ukur["ukuran_cm"], 2),
                    "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                simpan_semua_hasil(csv_path, records)

                img_bukti = os.path.join(config.HASIL_DIR, f"ukur_{kat_key}.png")
                cv2.imwrite(img_bukti, view)

                disp_pair_img = np.hstack([view, disp_vis])
                cv2.imwrite(os.path.join(config.HASIL_DIR, "disparity_map.png"), disp_pair_img)

                print(
                    f"[TERSIMPAN] {kat_label}: Ukuran = {records[kat_key]['ukuran_cm']} cm | "
                    f"Jarak Kamera = {records[kat_key]['jarak_kamera_cm']} cm (disp={records[kat_key]['disparity_px']} px)"
                )

                # Otomatis pindah ke kategori berikutnya bila belum semua terukur
                state["pts"] = []
                for next_idx in range(len(common.KATEGORI_URUTAN)):
                    cand_key = common.KATEGORI_URUTAN[next_idx][0]
                    if cand_key not in records:
                        state["kat_idx"] = next_idx
                        break
            else:
                print("[INFO] Klik 2 titik ujung (A dan B) yang valid sebelum menekan ENTER.")
        elif key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
