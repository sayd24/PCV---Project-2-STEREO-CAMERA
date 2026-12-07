import os
import time
import cv2
import numpy as np
import config
import common


def main():
    common.ensure_directories()
    cap_l = common.open_camera(config.CAM_LEFT_ID)
    cap_r = common.open_camera(config.CAM_RIGHT_ID)
    if not cap_l.isOpened() or not cap_r.isOpened():
        raise RuntimeError("Kamera kiri/kanan gagal dibuka. Cek config.py.")

    out_path = config.DEFAULT_VIDEO_PATH
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_size = (config.FRAME_WIDTH * 2, config.FRAME_HEIGHT)
    writer = cv2.VideoWriter(out_path, fourcc, config.RECORD_FPS, out_size)

    recording = False
    countdown_end = 0.0
    recorded_frames = 0

    print("=== 4. REKAM VIDEO SUBJEK & OBJEK (STEREO) ===")
    print(f"Output : {out_path}")
    print("[SPASI] Mulai/Jeda Rekam Langsung | [C] Hitung Mundur 5 Detik (Untuk Rekam Sendiri) | [Q] Selesai & Simpan")

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()
        if not ret_l or not ret_r:
            continue

        frame_l = cv2.resize(frame_l, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
        frame_r = cv2.resize(frame_r, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
        pair = np.hstack([frame_l, frame_r])

        now = time.time()
        if countdown_end > 0.0:
            sisa = countdown_end - now
            if sisa <= 0.0:
                countdown_end = 0.0
                recording = True
                print("[REC] Hitung mundur selesai, mulai merekam!")

        if recording:
            writer.write(pair)
            recorded_frames += 1

        preview = pair.copy()
        if countdown_end > 0.0:
            sisa_detik = max(1, int(np.ceil(countdown_end - now)))
            status = f"SIAP-SIAP: {sisa_detik} DETIK"
            bg = (0, 140, 220)
        elif recording:
            status = f"MEREKAM ({recorded_frames} frames)"
            bg = (0, 0, 200)
        else:
            status = f"STANDBY ({recorded_frames} frames)"
            bg = (30, 30, 30)

        common.draw_label_box(
            preview,
            f"[{status}] | [SPASI] Rekam/Jeda | [C] Timer 5s | [Q] Simpan & Keluar",
            (15, 28),
            bg_color=bg,
        )
        cv2.imshow("4. Rekam Video Stereo (Subjek + Objek)", preview)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord(" "), ord("r")):
            countdown_end = 0.0
            recording = not recording
            print("Status rekam:", "MEREKAM" if recording else "JEDA")
        elif key == ord("c"):
            if not recording:
                countdown_end = time.time() + 5.0
                print("[TIMER] Hitung mundur 5 detik dimulai — silakan berdiri di depan kamera sambil memegang objek.")
        elif key in (ord("q"), 27):
            break

    writer.release()
    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()
    print(f"[SELESAI] Total {recorded_frames} frame disimpan ke: {out_path}")


if __name__ == "__main__":
    main()
