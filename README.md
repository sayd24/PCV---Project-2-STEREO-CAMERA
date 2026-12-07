# Laporan Proyek 2 PCV: Pengukuran Subjek & Objek Menggunakan Stereo Camera

## Identitas
| Keterangan | Detail |
| :--- | :--- |
| **Mata Kuliah** | Pengolahan Citra dan Video |
| **Dosen Pengampu** | Arta Kusuma Hernanda, S.T., M.T. |
| **Nama** | Muhammad Sayyid Tsabit |
| **NRP** | 5024241013 |
| **Program Studi** | Teknik Komputer - Institut Teknologi Sepuluh Nopember (ITS) |
| **Repositori** | `sayd24/PCV---Project-2-STEREO-CAMERA` |

## 1. Ringkasan Proyek
Proyek ini mengimplementasikan sistem *stereo vision* berbasis pasangan kamera stereo pada resolusi `640x480` untuk melakukan kalibrasi intrinsik-ekstrinsik, *stereo rectification*, perhitungan *disparity map* menggunakan **StereoSGBM**, estimasi kedalaman ($Z$), serta pengukuran dimensi fisik subjek (tinggi badan) dan objek (kotak 3D).

## 2. Parameter Kalibrasi Stereo
| Parameter | Nilai Terkalibrasi | Keterangan |
| :--- | :---: | :--- |
| Resolusi Citra | `640 x 480 px` | Per kamera (Kiri & Kanan) |
| Focal Length ($f_x$, $f_y$) | `546.86 px`, `546.86 px` | Matriks proyeksi rektifikasi $P_1$ |
| Baseline ($B$) | `10.45 cm` | Jarak antar pusat optik kamera kiri-kanan |
| RMS Stereo Gabungan | `0.3627 px` | *Root Mean Square reprojection error* |
| Selisih Baris Epipolar ($\Delta y$) | `0.2189 px` | Rata-rata deviasi vertikal pasca-rektifikasi |

## 3. Hasil Pengukuran & Evaluasi vs Ground Truth
| Kategori | Label | Frame | Disparity (px) | Jarak Z (cm) | Terukur (cm) | Asli (cm) | Selisih (cm) | Error (%) | Akurasi (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `subjek_tinggi` | Tinggi Subjek (Orang di Video) | `349` | `20.28` | `281.71` | `161.57` | `163.00` | `1.43` | `0.88%` | `99.12%` |
| `objek_panjang` | Panjang Objek | `349` | `20.22` | `282.58` | `22.16` | `21.00` | `1.16` | `5.52%` | `94.48%` |
| `objek_lebar` | Lebar Objek | `352` | `21.69` | `263.49` | `22.12` | `21.50` | `0.62` | `2.88%` | `97.12%` |
| `objek_tinggi` | Tinggi Objek | `564` | `21.50` | `265.77` | `11.82` | `12.00` | `0.18` | `1.50%` | `98.50%` |

- **Rata-rata Error (MAPE):** `2.69%`
- **Rata-rata Akurasi:** `97.31%`

### Referensi Ground Truth (`ground_truth.json`)
```json
{
  "keterangan": "Isi ukuran asli (cm) hasil pengukuran manual dengan meteran atau penggaris",
  "nama_objek": "Kotak / Benda Pilihan",
  "link_video_rekaman": "[https://github.com/sayd24/PCV---Project-2-STEREO-CAMERA](https://github.com/sayd24/PCV---Project-2-STEREO-CAMERA)",
  "pengukuran": {
    "subjek_tinggi": {
      "label": "Tinggi Subjek (Orang di Video)",
      "ukuran_asli_cm": 163.0
    },
    "objek_panjang": {
      "label": "Panjang Objek",
      "ukuran_asli_cm": 21.0
    },
    "objek_lebar": {
      "label": "Lebar Objek",
      "ukuran_asli_cm": 21.5
    },
    "objek_tinggi": {
      "label": "Tinggi Objek",
      "ukuran_asli_cm": 12.0
    }
  }
}
```

## 4. Dokumentasi Visual & Berkas Hasil
### Verifikasi Rectification (Video)
![Verifikasi Rectification (Video)](hasil/rectification_video.png)

### Verifikasi Rectification (Chessboard)
![Verifikasi Rectification (Chessboard)](hasil/rectification_chessboard.png)

### Disparity Map (SGBM)
![Disparity Map (SGBM)](hasil/disparity_map.png)

### Grafik Evaluasi Pengukuran
![Grafik Evaluasi Pengukuran](hasil/grafik_evaluasi.png)

### Bukti Pengukuran: `ukur_objek_lebar.png`
![ukur_objek_lebar.png](hasil/ukur_objek_lebar.png)

### Bukti Pengukuran: `ukur_objek_panjang.png`
![ukur_objek_panjang.png](hasil/ukur_objek_panjang.png)

### Bukti Pengukuran: `ukur_objek_tinggi.png`
![ukur_objek_tinggi.png](hasil/ukur_objek_tinggi.png)

### Bukti Pengukuran: `ukur_subjek_tinggi.png`
![ukur_subjek_tinggi.png](hasil/ukur_subjek_tinggi.png)

### Rekaman Video Proyek
- **Video Rekaman Mentah:**

https://github.com/user-attachments/assets/4c47ea8a-b809-4893-ab00-6c25e2d113c2

- **Video Hasil Pengukuran & Disparity:**

https://github.com/user-attachments/assets/de590deb-a381-41c0-aa2a-e9eecf0193a4

## 5. Struktur Repositori & Data
- `result/stereo_params.npz` & `result/stereo_calibration.yaml`: parameter kalibrasi & rektifikasi stereo.
- `hasil/hasil_ukur.csv`: rekap koordinat piksel, disparity, jarak $Z$, dan ukuran terukur.
- `hasil/evaluasi.csv`: perbandingan ukuran terukur terhadap ground truth, error, dan akurasi.
- `hasil/grafik_evaluasi.png`: grafik perbandingan ukuran terukur vs ukuran asli.
