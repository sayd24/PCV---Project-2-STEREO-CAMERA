import os
import glob
import argparse
import cv2
import numpy as np
import config
import common


def parse_args():
    parser = argparse.ArgumentParser(description="Rectification & Verifikasi Kesejajaran Baris Epipolar")
    parser.add_argument("--video", type=str, default=config.DEFAULT_VIDEO_PATH, help="Path file video stereo")
    parser.add_argument("--frame", type=int, default=-1, help="Indeks frame video yang dicek (-1 = frame tengah)")
    return parser.parse_args()


def cari_titik_korespondensi_video(rect_l, rect_r, max_pts=6):
    gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
    h, w = gray_l.shape[:2]

    corners = cv2.goodFeaturesToTrack(gray_l, maxCorners=80, qualityLevel=0.02, minDistance=35)
    if corners is None or len(corners) == 0:
        return []

    pts_r, status, _ = cv2.calcOpticalFlowPyrLK(gray_l, gray_r, corners, None, winSize=(21, 21), maxLevel=3)
    matches = []
    for pt_l, pt_r, st in zip(corners.reshape(-1, 2), pts_r.reshape(-1, 2), status.reshape(-1)):
        if st != 1:
            continue
        xl, yl = float(pt_l[0]), float(pt_l[1])
        xr, yr = float(pt_r[0]), float(pt_r[1])
        if 25 <= xl <= w - 25 and 25 <= xr <= w - 25 and 30 <= yl <= h - 30:
            if (xl - xr) > 2.0 and abs(yl - yr) <= 5.0:
                matches.append((xl, yl, xr, yr, abs(yl - yr)))

    matches.sort(key=lambda m: m[1])
    if len(matches) <= max_pts:
        return matches
    step = len(matches) / float(max_pts)
    return [matches[int(i * step)] for i in range(max_pts)]


def gambar_bukti_rektifikasi(rect_l, rect_r, matches, judul):
    h, w = rect_l.shape[:2]
    vis = np.hstack([rect_l.copy(), rect_r.copy()])

    for y in range(32, h, 32):
        cv2.line(vis, (0, y), (w * 2 - 1, y), (0, 220, 0), 1)
        cv2.putText(vis, f"y={y}", (6, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA)

    cv2.line(vis, (w, 0), (w, h - 1), (255, 255, 255), 2)

    palette = [
        (0, 0, 255),
        (255, 120, 0),
        (0, 220, 255),
        (255, 0, 220),
        (255, 255, 0),
        (0, 140, 255),
    ]

    for idx, (xl, yl, xr, yr, dy) in enumerate(matches):
        color = palette[idx % len(palette)]
        p_l = (int(round(xl)), int(round(yl)))
        p_r = (int(round(xr)) + w, int(round(yr)))
        cv2.circle(vis, p_l, 5, color, -1)
        cv2.circle(vis, p_r, 5, color, -1)
        cv2.line(vis, p_l, p_r, color, 1, cv2.LINE_AA)
        common.draw_label_box(
            vis,
            f"P{idx + 1} (yL={yl:.1f}, yR={yr:.1f}, dy={dy:.1f})",
            (max(8, p_l[0] - 20), max(22, p_l[1] - 10)),
            bg_color=(20, 20, 20),
            text_color=color,
            font_scale=0.38,
        )

    mean_dy = float(np.mean([m[4] for m in matches])) if matches else 0.0
    common.draw_label_box(
        vis,
        f"{judul} | Rata-rata selisih baris |yL - yR| = {mean_dy:.2f} px",
        (12, 24),
        bg_color=(15, 15, 15),
        text_color=(0, 255, 255),
        font_scale=0.48,
    )
    return vis, mean_dy


def main():
    args = parse_args()
    common.ensure_directories()
    calib = common.load_calibration()
    if calib is None:
        raise FileNotFoundError("File kalibrasi belum ada. Jalankan 2_kalibrasi.py terlebih dahulu.")

    print("=== 3. RECTIFICATION & BUKTI BARIS EPIPOLAR SEJAJAR ===")
    saved_outputs = []
    preview_img = None

    left_files = sorted(glob.glob(os.path.join(config.DATASET_LEFT_DIR, "*.png")))
    right_files = sorted(glob.glob(os.path.join(config.DATASET_RIGHT_DIR, "*.png")))
    if left_files and right_files:
        img_l = cv2.imread(left_files[0])
        img_r = cv2.imread(right_files[0])
        rect_l, rect_r = common.rectify_pair(img_l, img_r, calib)
        board_size = tuple(config.CHESSBOARD_SIZE)
        ret_l, c_l = cv2.findChessboardCorners(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY), board_size, None)
        ret_r, c_r = cv2.findChessboardCorners(cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY), board_size, None)
        matches_cb = []
        if ret_l and ret_r:
            c_l = np.asarray(c_l, dtype=np.float64).reshape(-1, 2)
            c_r = np.asarray(c_r, dtype=np.float64).reshape(-1, 2)
            picks = [0, board_size[0] - 1, len(c_l) // 2, len(c_l) - board_size[0], len(c_l) - 1]
            for pi in picks:
                xl, yl = float(c_l[pi, 0]), float(c_l[pi, 1])
                xr, yr = float(c_r[pi, 0]), float(c_r[pi, 1])
                matches_cb.append((xl, yl, xr, yr, abs(yl - yr)))
        vis_cb, dy_cb = gambar_bukti_rektifikasi(rect_l, rect_r, matches_cb, "Rectified Chessboard")
        out_cb = os.path.join(config.HASIL_DIR, "rectification_chessboard.png")
        cv2.imwrite(out_cb, vis_cb)
        saved_outputs.append((out_cb, matches_cb, dy_cb))
        preview_img = vis_cb

    if os.path.exists(args.video) and os.path.getsize(args.video) > 1024:
        cap = cv2.VideoCapture(args.video)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_idx = (total_frames // 2) if args.frame < 0 else max(0, min(total_frames - 1, args.frame))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ret, pair = cap.read()
        cap.release()
        if ret and pair is not None:
            mid_x = pair.shape[1] // 2
            frame_l, frame_r = pair[:, :mid_x], pair[:, mid_x:]
            rect_l, rect_r = common.rectify_pair(frame_l, frame_r, calib)
            matches_vid = cari_titik_korespondensi_video(rect_l, rect_r, max_pts=6)
            vis_vid, dy_vid = gambar_bukti_rektifikasi(rect_l, rect_r, matches_vid, f"Rectified Video (Frame {target_idx})")
            out_vid = os.path.join(config.HASIL_DIR, "rectification_video.png")
            cv2.imwrite(out_vid, vis_vid)
            saved_outputs.append((out_vid, matches_vid, dy_vid))
            preview_img = vis_vid

    if not saved_outputs:
        raise FileNotFoundError("Tidak ditemukan citra chessboard maupun file video untuk direktifikasi.")

    for path_out, m_list, mean_dy in saved_outputs:
        print(f"\n[OK] Tersimpan bukti rektifikasi: {path_out}")
        for idx, (xl, yl, xr, yr, dy) in enumerate(m_list):
            print(f"   Titik P{idx + 1}: Kiri=({xl:.1f}, {yl:.1f}) | Kanan=({xr:.1f}, {yr:.1f}) | Selisih baris dy = {dy:.2f} px")
        print(f"   -> Rata-rata selisih baris vertikal (dy) = {mean_dy:.2f} px")

    if preview_img is not None:
        win = "3. Bukti Rectification (Titik Sama pada Baris Sama) - [Q] Keluar"
        cv2.imshow(win, preview_img)
        while True:
            if (cv2.waitKey(30) & 0xFF) in (ord("q"), 27):
                break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()