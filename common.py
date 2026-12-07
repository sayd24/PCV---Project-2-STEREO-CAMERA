import os
import platform
import cv2
import numpy as np
import config


KATEGORI_URUTAN = [
    ("subjek_tinggi", "Tinggi Subjek (Orang)"),
    ("objek_panjang", "Panjang Objek"),
    ("objek_lebar", "Lebar Objek"),
    ("objek_tinggi", "Tinggi Objek"),
]


def ensure_directories():
    for d in [
        config.DATASET_LEFT_DIR,
        config.DATASET_RIGHT_DIR,
        config.VIDEO_DIR,
        config.RESULT_DIR,
        config.HASIL_DIR,
        config.TOOLS_DIR,
    ]:
        os.makedirs(d, exist_ok=True)


def open_camera(cam_id, width=None, height=None):
    w = config.FRAME_WIDTH if width is None else int(width)
    h = config.FRAME_HEIGHT if height is None else int(height)
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(int(cam_id), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(cam_id))
    else:
        cap = cv2.VideoCapture(int(cam_id))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap


def create_sgbm_matcher(min_disp=None, num_disp=None, block_size=None):
    min_d = config.SGBM_MIN_DISP if min_disp is None else int(min_disp)
    num_d = config.SGBM_NUM_DISP if num_disp is None else int(num_disp)
    num_d = max(16, (num_d // 16) * 16)
    blk = config.SGBM_BLOCK_SIZE if block_size is None else int(block_size)
    if blk % 2 == 0:
        blk += 1

    return cv2.StereoSGBM_create(
        minDisparity=min_d,
        numDisparities=num_d,
        blockSize=blk,
        P1=8 * 3 * blk * blk,
        P2=32 * 3 * blk * blk,
        disp12MaxDiff=1,
        preFilterCap=31,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def save_calibration(K1, D1, K2, D2, R, T, E, F, R1, R2, P1, P2, Q, image_size, rms_error, epipolar_dy=0.0):
    ensure_directories()
    fx = float(P1[0, 0])
    fy = float(P1[1, 1])
    cx = float(P1[0, 2])
    cy = float(P1[1, 2])
    baseline_cm = float(np.linalg.norm(T))

    np.savez(
        config.CALIB_NPZ_PATH,
        K1=K1,
        D1=D1,
        K2=K2,
        D2=D2,
        R=R,
        T=T,
        E=E,
        F=F,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        image_size=np.array(image_size, dtype=np.int32),
        rms_error=np.array([rms_error], dtype=np.float64),
        epipolar_dy=np.array([epipolar_dy], dtype=np.float64),
        baseline_cm=np.array([baseline_cm], dtype=np.float64),
    )

    fs = cv2.FileStorage(config.CALIB_YAML_PATH, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", int(image_size[0]))
    fs.write("image_height", int(image_size[1]))
    fs.write("rms_error", float(rms_error))
    fs.write("epipolar_dy", float(epipolar_dy))
    fs.write("baseline_cm", float(baseline_cm))
    fs.write("fx", fx)
    fs.write("fy", fy)
    fs.write("cx", cx)
    fs.write("cy", cy)
    fs.write("K1", np.asarray(K1, dtype=np.float64))
    fs.write("D1", np.asarray(D1, dtype=np.float64))
    fs.write("K2", np.asarray(K2, dtype=np.float64))
    fs.write("D2", np.asarray(D2, dtype=np.float64))
    fs.write("R", np.asarray(R, dtype=np.float64))
    fs.write("T", np.asarray(T, dtype=np.float64))
    fs.write("E", np.asarray(E, dtype=np.float64))
    fs.write("F", np.asarray(F, dtype=np.float64))
    fs.write("R1", np.asarray(R1, dtype=np.float64))
    fs.write("R2", np.asarray(R2, dtype=np.float64))
    fs.write("P1", np.asarray(P1, dtype=np.float64))
    fs.write("P2", np.asarray(P2, dtype=np.float64))
    fs.write("Q", np.asarray(Q, dtype=np.float64))
    fs.release()


def load_calibration(npz_path=None):
    path = config.CALIB_NPZ_PATH if npz_path is None else npz_path
    if not os.path.exists(path):
        return None
    data = np.load(path)
    P1 = data["P1"]
    P2 = data["P2"]
    Q = data["Q"]
    fx = float(P1[0, 0])
    fy = float(P1[1, 1])
    cx = float(P1[0, 2])
    cy = float(P1[1, 2])
    if "baseline_cm" in data:
        baseline_cm = float(data["baseline_cm"][0])
    else:
        baseline_cm = abs(1.0 / float(Q[3, 2])) if abs(float(Q[3, 2])) > 1e-9 else 10.0

    rms_error = float(data["rms_error"][0]) if "rms_error" in data else 0.0
    epipolar_dy = float(data["epipolar_dy"][0]) if "epipolar_dy" in data else 0.0
    image_size = tuple(int(x) for x in data["image_size"]) if "image_size" in data else (config.FRAME_WIDTH, config.FRAME_HEIGHT)

    return {
        "K1": data["K1"],
        "D1": data["D1"],
        "K2": data["K2"],
        "D2": data["D2"],
        "R1": data["R1"],
        "R2": data["R2"],
        "P1": P1,
        "P2": P2,
        "Q": Q,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "baseline_cm": baseline_cm,
        "rms_error": rms_error,
        "epipolar_dy": epipolar_dy,
        "image_size": image_size,
    }


def rectify_pair(frame_l, frame_r, calib):
    if calib is None:
        return frame_l, frame_r
    h, w = frame_l.shape[:2]
    map1_x, map1_y = cv2.initUndistortRectifyMap(
        calib["K1"], calib["D1"], calib["R1"], calib["P1"], (w, h), cv2.CV_32FC1
    )
    map2_x, map2_y = cv2.initUndistortRectifyMap(
        calib["K2"], calib["D2"], calib["R2"], calib["P2"], (w, h), cv2.CV_32FC1
    )
    rect_l = cv2.remap(frame_l, map1_x, map1_y, cv2.INTER_LINEAR)
    rect_r = cv2.remap(frame_r, map2_x, map2_y, cv2.INTER_LINEAR)
    return rect_l, rect_r


def compute_disparity(matcher, rect_l, rect_r):
    gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
    return matcher.compute(gray_l, gray_r).astype(np.float32) / 16.0


def render_disparity_colormap(disparity, max_disp=None):
    h, w = disparity.shape[:2]
    if max_disp is None:
        max_disp = float(config.SGBM_NUM_DISP)
    valid = disparity >= float(config.MIN_DISP_VALID)
    norm = np.zeros((h, w), dtype=np.uint8)
    if np.any(valid):
        hi = max(16.0, float(np.percentile(disparity[valid], 98)))
        scaled = np.clip((disparity / hi) * 255.0, 0, 255)
        norm[valid] = scaled[valid].astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    colored[~valid] = (20, 20, 20)
    return colored


def draw_label_box(img, text, org, bg_color=(25, 25, 25), text_color=(255, 255, 255), font_scale=0.48):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = int(org[0]), int(org[1])
    pad = 4
    pt1 = (max(0, x - pad), max(0, y - th - pad))
    pt2 = (min(img.shape[1] - 1, x + tw + pad), min(img.shape[0] - 1, y + baseline + pad))
    cv2.rectangle(img, pt1, pt2, bg_color, -1)
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)
