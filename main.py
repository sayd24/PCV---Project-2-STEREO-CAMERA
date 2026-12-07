import os
import sys
import subprocess


MENU_ITEMS = [
    ("1", "Cek Indeks & Kesejajaran Kamera (tools/cek_kamera.py)", os.path.join("tools", "cek_kamera.py")),
    ("2", "Ambil Citra Kalibrasi Chessboard (1_ambil_kalibrasi.py)", "1_ambil_kalibrasi.py"),
    ("3", "Hitung Kalibrasi Kamera & Stereo (2_kalibrasi.py)", "2_kalibrasi.py"),
    ("4", "Verifikasi Rectification & Garis Epipolar (3_cek_rektifikasi.py)", "3_cek_rektifikasi.py"),
    ("5", "Rekam Video Subjek & Objek (4_rekam_video.py)", "4_rekam_video.py"),
    ("6", "Disparity, Jarak & Pengukuran Subjek/Objek (5_ukur_subjek_objek.py)", "5_ukur_subjek_objek.py"),
    ("7", "Evaluasi Hasil vs Ukuran Asli & Buat README (6_evaluasi.py)", "6_evaluasi.py"),
]


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    while True:
        print("\n============================================================")
        print("  PROYEK 2 PCV - PENGUKURAN SUBJEK & OBJEK (STEREO CAMERA)  ")
        print("============================================================")
        for kode, judul, _ in MENU_ITEMS:
            print(f"  [{kode}] {judul}")
        print("  [0] Keluar")
        pilih = input("\nPilih menu [0-7]: ").strip()

        if pilih == "0":
            break

        target = None
        for kode, _, script_rel in MENU_ITEMS:
            if pilih == kode:
                target = os.path.join(base_dir, script_rel)
                break

        if target is None:
            print("Pilihan tidak valid.")
            continue

        subprocess.run([sys.executable, target], cwd=base_dir)


if __name__ == "__main__":
    main()
