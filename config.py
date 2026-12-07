import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Direktori proyek
DATASET_LEFT_DIR = os.path.join(BASE_DIR, "dataset", "left")
DATASET_RIGHT_DIR = os.path.join(BASE_DIR, "dataset", "right")
VIDEO_DIR = os.path.join(BASE_DIR, "video")
RESULT_DIR = os.path.join(BASE_DIR, "result")
HASIL_DIR = os.path.join(BASE_DIR, "hasil")
TOOLS_DIR = os.path.join(BASE_DIR, "tools")

# Path file utama
DEFAULT_VIDEO_PATH = os.path.join(VIDEO_DIR, "rekaman_stereo.mp4")
CALIB_NPZ_PATH = os.path.join(RESULT_DIR, "stereo_params.npz")
CALIB_YAML_PATH = os.path.join(RESULT_DIR, "stereo_calibration.yaml")
CSV_HASIL_PATH = os.path.join(HASIL_DIR, "hasil_ukur.csv")
CSV_EVALUASI_PATH = os.path.join(HASIL_DIR, "evaluasi.csv")
GROUND_TRUTH_PATH = os.path.join(BASE_DIR, "ground_truth.json")
README_PATH = os.path.join(BASE_DIR, "README.md")

# Konfigurasi Kamera Stereo
CAM_LEFT_ID = 1
CAM_RIGHT_ID = 2
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
RECORD_FPS = 20.0

# Konfigurasi Papan Catur (jumlah inner corners: kolom, baris; ukuran kotak dalam cm)
CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE_CM = 2.5

# Parameter StereoSGBM
SGBM_MIN_DISP = 0
SGBM_NUM_DISP = 128
SGBM_BLOCK_SIZE = 7

# Batas kewajaran disparitas & kedalaman (cm)
MIN_DISP_VALID = 2.0
MIN_DEPTH_CM = 20.0
MAX_DEPTH_CM = 600.0
