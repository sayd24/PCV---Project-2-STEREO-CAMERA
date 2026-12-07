import os
import glob
import argparse
import cv2
import numpy as np
import config
import common


def parse_args():
    parser = argparse.ArgumentParser(description="Kalibrasi Kamera Individual & Stereo")
    parser.add_argument(
        "--max-error",
        type=float,
        default=1.0,
        help="Batas maksimal error per pasang foto (px) sebelum dianggap outlier (default: 1.0)",
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=10,
        help="Jumlah minimal pasangan foto terbaik yang tetap dipertahankan (default: 10)",
    )
    return parser.parse_args()


def kumpulkan_pasangan_citra():
    exts = ("*.png", "*.jpg", "*.jpeg")
    left_files = []
    right_files = []
    for ext in exts:
        left_files.extend(glob.glob(os.path.join(config.DATASET_LEFT_DIR, ext)))
        right_files.extend(glob.glob(os.path.join(config.DATASET_RIGHT_DIR, ext)))
    return sorted(left_files), sorted(right_files)


def hitung_error_per_pasangan(objpoints, imgpoints_l, imgpoints_r, K1, D1, rvecs_l, tvecs_l, K2, D2, rvecs_r, tvecs_r):
    errors = []
    for i in range(len(objpoints)):
        proj_l, _ = cv2.projectPoints(objpoints[i], rvecs_l[i], tvecs_l[i], K1, D1)
        proj_r, _ = cv2.projectPoints(objpoints[i], rvecs_r[i], tvecs_r[i], K2, D2)

        pts_l = np.asarray(imgpoints_l[i], dtype=np.float64).reshape(-1, 2)
        pts_r = np.asarray(imgpoints_r[i], dtype=np.float64).reshape(-1, 2)
        pr_l = np.asarray(proj_l, dtype=np.float64).reshape(-1, 2)
        pr_r = np.asarray(proj_r, dtype=np.float64).reshape(-1, 2)

        err_l = float(np.sqrt(np.mean(np.sum((pts_l - pr_l) ** 2, axis=1))))
        err_r = float(np.sqrt(np.mean(np.sum((pts_r - pr_r) ** 2, axis=1))))
        rms_pair = float(np.sqrt(0.5 * (err_l ** 2 + err_r ** 2)))
        errors.append((i, err_l, err_r, rms_pair))
    return errors


def hitung_error_epipolar(imgpoints_l, imgpoints_r, K1, D1, R1, P1, K2, D2, R2, P2):
    dy_all = []
    for c_l, c_r in zip(imgpoints_l, imgpoints_r):
        rect_l = cv2.undistortPoints(c_l, K1, D1, R=R1, P=P1).reshape(-1, 2)
        rect_r = cv2.undistortPoints(c_r, K2, D2, R=R2, P=P2).reshape(-1, 2)
        dy = np.abs(rect_l[:, 1] - rect_r[:, 1])
        dy_all.append(dy)
    if not dy_all:
        return 0.0
    return float(np.mean(np.concatenate(dy_all)))


def main():
    args = parse_args()
    common.ensure_directories()

    left_files, right_files = kumpulkan_pasangan_citra()
    if len(left_files) < 5 or len(left_files) != len(right_files):
        raise RuntimeError(
            f"Jumlah citra kalibrasi kurang atau tidak seimbang (Kiri={len(left_files)}, Kanan={len(right_files)}). Minimal 5 pasang."
        )

    board_size = tuple(config.CHESSBOARD_SIZE)
    sq_size = float(config.SQUARE_SIZE_CM)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2) * sq_size

    valid_names = []
    objpoints = []
    imgpoints_l = []
    imgpoints_r = []
    img_size = None

    print("=== 2. KALIBRASI TIAP KAMERA & KALIBRASI STEREO ===")
    for lp, rp in zip(left_files, right_files):
        img_l = cv2.imread(lp)
        img_r = cv2.imread(rp)
        if img_l is None or img_r is None:
            continue
        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = (gray_l.shape[1], gray_l.shape[0])

        ret_l, corners_l = cv2.findChessboardCorners(gray_l, board_size, None)
        ret_r, corners_r = cv2.findChessboardCorners(gray_r, board_size, None)
        if ret_l and ret_r:
            c_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
            c_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)
            valid_names.append(os.path.basename(lp))
            objpoints.append(objp)
            imgpoints_l.append(c_l)
            imgpoints_r.append(c_r)
        else:
            print(f"[SKIP] Sudut chessboard tidak lengkap: {os.path.basename(lp)}")

    total_valid = len(objpoints)
    if total_valid < 5:
        raise RuntimeError("Pasangan foto dengan sudut terdeteksi kurang dari 5.")

    cam_flags = cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_ASPECT_RATIO
    rms_l_raw, K1, D1, rvecs_l, tvecs_l = cv2.calibrateCamera(
        objpoints, imgpoints_l, img_size, None, None, flags=cam_flags
    )
    rms_r_raw, K2, D2, rvecs_r, tvecs_r = cv2.calibrateCamera(
        objpoints, imgpoints_r, img_size, None, None, flags=cam_flags
    )

    pair_errors = hitung_error_per_pasangan(
        objpoints, imgpoints_l, imgpoints_r, K1, D1, rvecs_l, tvecs_l, K2, D2, rvecs_r, tvecs_r
    )

    print("\n--- Evaluasi Error per Pasangan Foto ---")
    for idx, err_l, err_r, rms_p in sorted(pair_errors, key=lambda x: x[3], reverse=True):
        tag = "OUTLIER" if rms_p > args.max_error else "OK"
        print(f"  {valid_names[idx]:<18} | L={err_l:.3f} px | R={err_r:.3f} px | Gabungan={rms_p:.3f} px [{tag}]")

    clean_indices = [idx for idx, _, _, rms_p in pair_errors if rms_p <= args.max_error]
    if len(clean_indices) < min(args.min_pairs, total_valid):
        sorted_by_err = sorted(pair_errors, key=lambda x: x[3])
        keep_n = min(args.min_pairs, total_valid)
        clean_indices = sorted([x[0] for x in sorted_by_err[:keep_n]])

    clean_indices = sorted(clean_indices)
    dropped_names = [valid_names[i] for i in range(total_valid) if i not in clean_indices]

    obj_clean = [objpoints[i] for i in clean_indices]
    img_l_clean = [imgpoints_l[i] for i in clean_indices]
    img_r_clean = [imgpoints_r[i] for i in clean_indices]

    rms_cam_l, K1, D1, _, _ = cv2.calibrateCamera(
        obj_clean, img_l_clean, img_size, None, None, flags=cam_flags
    )
    rms_cam_r, K2, D2, _, _ = cv2.calibrateCamera(
        obj_clean, img_r_clean, img_size, None, None, flags=cam_flags
    )

    stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_clean,
        img_l_clean,
        img_r_clean,
        K1,
        D1,
        K2,
        D2,
        img_size,
        criteria=stereo_criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, img_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )

    epipolar_dy = hitung_error_epipolar(img_l_clean, img_r_clean, K1, D1, R1, P1, K2, D2, R2, P2)
    common.save_calibration(K1, D1, K2, D2, R, T, E, F, R1, R2, P1, P2, Q, img_size, rms_stereo, epipolar_dy)
    baseline_cm = float(np.linalg.norm(T))

    print("\n=== HASIL KALIBRASI KAMERA & STEREO ===")
    print(f"Pasangan dipakai       : {len(clean_indices)} dari {total_valid} valid")
    if dropped_names:
        print(f"Outlier dibuang        : {', '.join(dropped_names)}")
    print(f"RMS Kamera Kiri        : {rms_cam_l:.4f} px")
    print(f"RMS Kamera Kanan       : {rms_cam_r:.4f} px")
    print(f"RMS Stereo Gabungan    : {rms_stereo:.4f} px")
    print(f"Selisih Baris Epipolar : {epipolar_dy:.4f} px")
    print(f"Estimasi Baseline      : {baseline_cm:.2f} cm")
    print(f"Focal Length (fx)      : {P1[0, 0]:.2f} px")
    print(f"Disimpan ke            : {config.CALIB_NPZ_PATH} & {config.CALIB_YAML_PATH}")


if __name__ == "__main__":
    main()