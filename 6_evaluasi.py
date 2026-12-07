import os
import csv
import json
import cv2
import numpy as np
import config
import common


def baca_hasil_ukur(path):
    if not os.path.exists(path):
        return {}
    hasil = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hasil[row["kategori"]] = row
    return hasil


def buat_tabel_markdown(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def gambar_grafik_batang_opencv(out_path, items):
    """
    Menggambar grafik batang perbandingan Hasil Program (cm) vs Ukuran Asli (cm)
    sepenuhnya menggunakan NumPy dan OpenCV.
    """
    W, H = 980, 560
    ml, mr, mt, mb = 85, 45, 80, 95
    pw = W - ml - mr
    ph = H - mt - mb

    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(
        canvas,
        "Evaluasi Ukuran Program Stereo vs Ukuran Asli Manual (cm)",
        (ml, 42),
        font,
        0.72,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )

    if not items:
        cv2.imwrite(out_path, canvas)
        return

    max_val = max(max(x["program_cm"], x["asli_cm"]) for x in items) * 1.18
    if max_val <= 0:
        max_val = 100.0

    # Grid & sumbu Y
    for i in range(6):
        val = (i / 5.0) * max_val
        py = (H - mb) - int(round((val / max_val) * ph))
        cv2.line(canvas, (ml, py), (W - mr, py), (228, 228, 228), 1)
        cv2.putText(canvas, f"{val:.0f}", (24, py + 5), font, 0.48, (70, 70, 70), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (ml, mt), (W - mr, H - mb), (90, 90, 90), 1)
    cv2.putText(canvas, "Ukuran (cm)", (16, mt - 16), font, 0.5, (30, 30, 30), 1, cv2.LINE_AA)

    n = len(items)
    group_w = pw / float(n)
    bar_w = min(56, int(group_w * 0.28))

    color_prog = (205, 95, 25)   # Biru-Oranye BGR -> Biru tua
    color_asli = (55, 165, 55)   # Hijau

    for idx, it in enumerate(items):
        cx = int(round(ml + (idx + 0.5) * group_w))
        y_base = H - mb

        h_prog = int(round((it["program_cm"] / max_val) * ph))
        h_asli = int(round((it["asli_cm"] / max_val) * ph))

        # Batang 1: Hasil Program
        p1_tl = (cx - bar_w - 4, y_base - h_prog)
        p1_br = (cx - 4, y_base)
        cv2.rectangle(canvas, p1_tl, p1_br, color_prog, -1)
        cv2.putText(canvas, f"{it['program_cm']:.1f}", (p1_tl[0], max(mt + 15, p1_tl[1] - 6)), font, 0.44, color_prog, 1, cv2.LINE_AA)

        # Batang 2: Ukuran Asli
        p2_tl = (cx + 4, y_base - h_asli)
        p2_br = (cx + bar_w + 4, y_base)
        cv2.rectangle(canvas, p2_tl, p2_br, color_asli, -1)
        cv2.putText(canvas, f"{it['asli_cm']:.1f}", (p2_tl[0], max(mt + 15, p2_tl[1] - 6)), font, 0.44, color_asli, 1, cv2.LINE_AA)

        # Label kategori & error di bawah sumbu X
        lbl_short = it["label"].replace(" (Orang di Video)", "").replace(" (Orang)", "")
        cv2.putText(canvas, lbl_short, (cx - 65, y_base + 24), font, 0.46, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Err: {it['error_pct']:.2f}%", (cx - 45, y_base + 46), font, 0.43, (40, 40, 180), 1, cv2.LINE_AA)

    # Legenda
    lx, ly = ml + 15, mt + 24
    cv2.rectangle(canvas, (lx, ly - 11), (lx + 16, ly + 3), color_prog, -1)
    cv2.putText(canvas, "Hasil Program Stereo (cm)", (lx + 24, ly), font, 0.48, (30, 30, 30), 1, cv2.LINE_AA)

    lx += 265
    cv2.rectangle(canvas, (lx, ly - 11), (lx + 16, ly + 3), color_asli, -1)
    cv2.putText(canvas, "Ukuran Asli Manual (cm)", (lx + 24, ly), font, 0.48, (30, 30, 30), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, canvas)


def main():
    common.ensure_directories()
    ukur_map = baca_hasil_ukur(config.CSV_HASIL_PATH)
    if not ukur_map:
        raise RuntimeError("Data di hasil/hasil_ukur.csv masih kosong. Jalankan 5_ukur_subjek_objek.py terlebih dahulu.")

    gt_json = {"nama_objek": "Objek Pilihan", "link_video_rekaman": "", "pengukuran": {}}
    if os.path.exists(config.GROUND_TRUTH_PATH):
        with open(config.GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
            gt_json = json.load(f)

    pengukuran_gt = gt_json.get("pengukuran", {})

    print("=== 6. EVALUASI HASIL PROGRAM VS UKURAN ASLI MANUAL ===")
    print("Tekan [ENTER] untuk memakai nilai dari ground_truth.json, atau ketik angka baru (cm):\n")

    eval_items = []
    for kat_key, default_lbl in common.KATEGORI_URUTAN:
        if kat_key not in ukur_map:
            continue
        row_prog = ukur_map[kat_key]
        prog_cm = float(row_prog["ukuran_cm"])
        jarak_z = float(row_prog["jarak_kamera_cm"])
        disp_px = float(row_prog["disparity_px"])

        gt_entry = pengukuran_gt.get(kat_key, {})
        lbl = gt_entry.get("label", default_lbl)
        asli_default = float(gt_entry.get("ukuran_asli_cm", prog_cm))

        raw_in = input(f" - {lbl} (Program={prog_cm:.2f} cm) | Ukuran asli [{asli_default:.2f} cm]: ").strip()
        if raw_in:
            try:
                asli_cm = float(raw_in)
            except ValueError:
                asli_cm = asli_default
        else:
            asli_cm = asli_default

        pengukuran_gt[kat_key] = {"label": lbl, "ukuran_asli_cm": round(asli_cm, 2)}

        err_cm = abs(prog_cm - asli_cm)
        err_pct = (err_cm / asli_cm * 100.0) if asli_cm > 0 else 0.0
        akurasi_pct = max(0.0, 100.0 - err_pct)

        eval_items.append({
            "kategori": kat_key,
            "label": lbl,
            "jarak_kamera_cm": jarak_z,
            "disparity_px": disp_px,
            "program_cm": prog_cm,
            "asli_cm": asli_cm,
            "error_cm": err_cm,
            "error_pct": err_pct,
            "akurasi_pct": akurasi_pct,
        })

    # Simpan pembaruan ground_truth.json
    gt_json["pengukuran"] = pengukuran_gt
    with open(config.GROUND_TRUTH_PATH, "w", encoding="utf-8") as f:
        json.dump(gt_json, f, indent=2)

    # Simpan hasil/evaluasi.csv
    eval_fields = [
        "kategori",
        "label",
        "jarak_kamera_cm",
        "disparity_px",
        "ukuran_program_cm",
        "ukuran_asli_cm",
        "selisih_cm",
        "error_persen",
        "akurasi_persen",
    ]
    with open(config.CSV_EVALUASI_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=eval_fields)
        writer.writeheader()
        for it in eval_items:
            writer.writerow({
                "kategori": it["kategori"],
                "label": it["label"],
                "jarak_kamera_cm": round(it["jarak_kamera_cm"], 2),
                "disparity_px": round(it["disparity_px"], 2),
                "ukuran_program_cm": round(it["program_cm"], 2),
                "ukuran_asli_cm": round(it["asli_cm"], 2),
                "selisih_cm": round(it["error_cm"], 2),
                "error_persen": round(it["error_pct"], 2),
                "akurasi_persen": round(it["akurasi_pct"], 2),
            })

    # Simpan grafik evaluasi murni OpenCV + NumPy
    chart_path = os.path.join(config.HASIL_DIR, "grafik_evaluasi.png")
    gambar_grafik_batang_opencv(chart_path, eval_items)

    # Susun laporan Markdown otomatis di README.md agar siap di-push ke GitHub
    calib = common.load_calibration()
    mape = float(np.mean([x["error_pct"] for x in eval_items])) if eval_items else 0.0
    mean_acc = max(0.0, 100.0 - mape)

    tabel_rows = []
    for it in eval_items:
        tabel_rows.append([
            it["label"],
            f"{it['jarak_kamera_cm']:.2f} cm",
            f"{it['disparity_px']:.2f} px",
            f"{it['program_cm']:.2f} cm",
            f"{it['asli_cm']:.2f} cm",
            f"{it['error_cm']:.2f} cm",
            f"{it['error_pct']:.2f}%",
        ])

    readme_lines = [
        "# Proyek 2 — Pengukuran Subjek dan Objek dengan Stereo Camera",
        "",
        "Implementasi sistem pengukuran dimensi nyata (satuan sentimeter) untuk **subjek (tinggi orang)** dan **objek yang dipegang (panjang, lebar, tinggi)** menggunakan pasangan *stereo camera* terkalibrasi, *rectification*, dan *stereo disparity* (`OpenCV` & `NumPy`).",
        "",
        "## Video Rekaman Pengujian",
        f"- Tautan Video Rekaman: {gt_json.get('link_video_rekaman', '(Tambahkan tautan video rekaman di sini)')}",
        "",
        "## 1. Kalibrasi Kamera & Stereo",
    ]

    if calib is not None:
        readme_lines.extend([
            f"- **Resolusi Kamera:** `{calib['image_size'][0]} x {calib['image_size'][1]}` piksel",
            f"- **Ukuran Pola Chessboard:** `{config.CHESSBOARD_SIZE[0]} x {config.CHESSBOARD_SIZE[1]}` *inner corners* (`{config.SQUARE_SIZE_CM} cm` per kotak)",
            f"- **Baseline Stereo ($B$):** `{calib['baseline_cm']:.2f} cm`",
            f"- **Focal Length ($f_x$):** `{calib['fx']:.2f} px`",
            f"- **RMS Reprojection Error:** `{calib['rms_error']:.4f} px`",
            f"- **File Parameter:** `result/stereo_params.npz` & `result/stereo_calibration.yaml`",
        ])

    readme_lines.extend([
        "",
        "## 2. Stereo Rectification (Kesejajaran Baris Epipolar)",
        "Citra kamera kiri dan kanan disejajarkan menggunakan matriks rektifikasi (`R1, R2, P1, P2`) sehingga titik fitur yang berkorespondensi berada pada baris vertikal ($y$) yang sama:",
        "",
        "![Bukti Rectification](hasil/rectification_video.png)",
        "",
        "## 3. Disparity Map & Estimasi Jarak ke Kamera",
        "Peta disparitas dihitung menggunakan `cv2.StereoSGBM_create` dan dikonversi menjadi kedalaman kamera $Z = \\frac{f_x \\cdot B}{d}$ untuk menentukan jarak subjek dan jarak objek dari kamera:",
        "",
        "![Disparity Map](hasil/disparity_map.png)",
        "",
        "## 4. Hasil Pengukuran & Evaluasi (Program vs Ukuran Asli)",
        f"- **Rata-rata Galat (MAPE):** `{mape:.2f}%` (Rata-rata Akurasi: `{mean_acc:.2f}%`)",
        "",
        buat_tabel_markdown(
            ["Dimensi Diukur", "Jarak Kamera (Z)", "Disparity (d)", "Hasil Program", "Ukuran Asli", "Selisih", "Error (%)"],
            tabel_rows,
        ),
        "",
        "![Grafik Evaluasi](hasil/grafik_evaluasi.png)",
        "",
        "## 5. Cara Menjalankan Program",
        "```bash",
        "pip install -r requirements.txt",
        "python main.py",
        "```",
    ])

    with open(config.README_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(readme_lines) + "\n")

    print("\n=== RINGKASAN EVALUASI ===")
    print(buat_tabel_markdown(
        ["Dimensi", "Jarak Z", "Program", "Asli", "Selisih", "Error"],
        [[x["label"], f"{x['jarak_kamera_cm']:.1f}cm", f"{x['program_cm']:.2f}cm", f"{x['asli_cm']:.2f}cm", f"{x['error_cm']:.2f}cm", f"{x['error_pct']:.2f}%"] for x in eval_items],
    ))
    print(f"\n[OK] CSV Evaluasi    : {config.CSV_EVALUASI_PATH}")
    print(f"[OK] Grafik Evaluasi : {chart_path}")
    print(f"[OK] Laporan README  : {config.README_PATH}")


if __name__ == "__main__":
    main()
