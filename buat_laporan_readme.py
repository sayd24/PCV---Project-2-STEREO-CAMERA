import os
import csv
import json
import numpy as np
import config
import common


def read_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_float(row, keys, default=0.0):
    for k in keys:
        if k in row and row[k] not in (None, ""):
            try:
                return float(row[k])
            except ValueError:
                pass
    return float(default)


def main():
    calib = common.load_calibration()
    gt = {}
    if os.path.exists(config.GROUND_TRUTH_PATH):
        with open(config.GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
            gt = json.load(f)

    ukur_rows = read_csv_rows(config.CSV_HASIL_PATH)
    eval_rows = read_csv_rows(config.CSV_EVALUASI_PATH)
    ukur_by_kat = {r.get("kategori", ""): r for r in ukur_rows}

    fx = calib["fx"] if calib else 0.0
    fy = calib["fy"] if calib else 0.0
    baseline = calib["baseline_cm"] if calib else 0.0
    rms = calib["rms_error"] if calib else 0.0
    dy_cal = calib["epipolar_dy"] if calib else 0.0
    img_w, img_h = calib["image_size"] if calib else (config.FRAME_WIDTH, config.FRAME_HEIGHT)

    lines = []
    lines.append("# Laporan Proyek 2 PCV: Pengukuran Subjek & Objek Menggunakan Stereo Camera")
    lines.append("")
    lines.append("## 1. Ringkasan Proyek")
    lines.append(
        "Proyek ini mengimplementasikan sistem *stereo vision* berbasis pasangan kamera stereo pada resolusi "
        f"`{img_w}x{img_h}` untuk melakukan kalibrasi intrinsik-ekstrinsik, *stereo rectification*, "
        "perhitungan *disparity map* menggunakan **StereoSGBM**, estimasi kedalaman ($Z$), serta "
        "pengukuran dimensi fisik subjek (tinggi badan) dan objek (kotak 3D)."
    )
    lines.append("")

    lines.append("## 2. Parameter Kalibrasi Stereo")
    lines.append("| Parameter | Nilai Terkalibrasi | Keterangan |")
    lines.append("| :--- | :---: | :--- |")
    lines.append(f"| Resolusi Citra | `{img_w} x {img_h} px` | Per kamera (Kiri & Kanan) |")
    lines.append(f"| Focal Length ($f_x$, $f_y$) | `{fx:.2f} px`, `{fy:.2f} px` | Matriks proyeksi rektifikasi $P_1$ |")
    lines.append(f"| Baseline ($B$) | `{baseline:.2f} cm` | Jarak antar pusat optik kamera kiri-kanan |")
    lines.append(f"| RMS Stereo Gabungan | `{rms:.4f} px` | *Root Mean Square reprojection error* |")
    lines.append(f"| Selisih Baris Epipolar ($\\Delta y$) | `{dy_cal:.4f} px` | Rata-rata deviasi vertikal pasca-rektifikasi |")
    lines.append("")

    lines.append("## 3. Hasil Pengukuran & Evaluasi vs Ground Truth")
    source_rows = eval_rows if eval_rows else ukur_rows

    if source_rows:
        lines.append("| Kategori | Label | Frame | Disparity (px) | Jarak Z (cm) | Terukur (cm) | Asli (cm) | Selisih (cm) | Error (%) | Akurasi (%) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        errs = []
        accs = []
        for r in source_rows:
            kat = r.get("kategori", "-")
            u_row = ukur_by_kat.get(kat, {})
            lbl = r.get("label") or u_row.get("label") or kat
            frame_ke = r.get("frame_ke") or u_row.get("frame_ke") or "-"
            disp_px = pick_float(r, ["disparity_px"], pick_float(u_row, ["disparity_px"], 0.0))
            z_cm = pick_float(r, ["jarak_kamera_cm"], pick_float(u_row, ["jarak_kamera_cm"], 0.0))
            terukur = pick_float(r, ["ukuran_program_cm", "ukuran_cm"], pick_float(u_row, ["ukuran_cm"], 0.0))
            asli = pick_float(r, ["ukuran_asli_cm"], 0.0)
            selisih = pick_float(r, ["selisih_cm"], abs(terukur - asli))
            err_pct = pick_float(r, ["error_persen"], (selisih / asli * 100.0) if asli > 0 else 0.0)
            acc_pct = pick_float(r, ["akurasi_persen"], max(0.0, 100.0 - err_pct))
            errs.append(err_pct)
            accs.append(acc_pct)
            lines.append(
                f"| `{kat}` | {lbl} | `{frame_ke}` | `{disp_px:.2f}` | `{z_cm:.2f}` | "
                f"`{terukur:.2f}` | `{asli:.2f}` | `{selisih:.2f}` | `{err_pct:.2f}%` | `{acc_pct:.2f}%` |"
            )
        if errs:
            lines.append("")
            lines.append(f"- **Rata-rata Error (MAPE):** `{np.mean(errs):.2f}%`")
            lines.append(f"- **Rata-rata Akurasi:** `{np.mean(accs):.2f}%`")
    else:
        lines.append("_Belum ada data pengukuran yang terbaca._")

    if gt:
        lines.append("")
        lines.append("### Referensi Ground Truth (`ground_truth.json`)")
        lines.append("```json")
        lines.append(json.dumps(gt, indent=2))
        lines.append("```")
    lines.append("")

    lines.append("## 4. Dokumentasi Visual & Berkas Hasil")
    visual_items = [
        ("Verifikasi Rectification (Video)", "hasil/rectification_video.png"),
        ("Verifikasi Rectification (Chessboard)", "hasil/rectification_chessboard.png"),
        ("Disparity Map (SGBM)", "hasil/disparity_map.png"),
        ("Grafik Evaluasi Pengukuran", "hasil/grafik_evaluasi.png"),
    ]
    for title, rel_path in visual_items:
        full_p = os.path.join(config.BASE_DIR, rel_path)
        if os.path.exists(full_p):
            lines.append(f"### {title}")
            lines.append(f"![{title}]({rel_path})")
            lines.append("")

    ukur_imgs = sorted(
        [
            f for f in os.listdir(config.HASIL_DIR)
            if f.startswith("ukur_") and f.endswith(".png")
        ]
    ) if os.path.exists(config.HASIL_DIR) else []
    for fname in ukur_imgs:
        rel_p = f"hasil/{fname}"
        lines.append(f"### Bukti Pengukuran: `{fname}`")
        lines.append(f"![{fname}]({rel_p})")
        lines.append("")

    lines.append("### Rekaman Video Proyek")
    lines.append("- **Video Rekaman Mentah:** `video/rekaman_stereo.mp4` *(drag-and-drop ke editor GitHub agar tersemat)*")
    lines.append("- **Video Hasil Pengukuran & Disparity:** `hasil/rekaman_hasil.mp4` *(drag-and-drop ke editor GitHub agar tersemat)*")
    lines.append("")

    lines.append("## 5. Struktur Repositori & Data")
    lines.append("- `result/stereo_params.npz` & `result/stereo_calibration.yaml`: parameter kalibrasi & rektifikasi stereo.")
    lines.append("- `hasil/hasil_ukur.csv`: rekap koordinat piksel, disparity, jarak $Z$, dan ukuran terukur.")
    lines.append("- `hasil/evaluasi.csv`: perbandingan ukuran terukur terhadap ground truth, error, dan akurasi.")
    lines.append("- `hasil/grafik_evaluasi.png`: grafik perbandingan ukuran terukur vs ukuran asli.")

    with open(config.README_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).strip() + "\n")
    print("[OK] README.md berhasil diperbarui dengan angka akurat dari CSV.")


if __name__ == "__main__":
    main()
