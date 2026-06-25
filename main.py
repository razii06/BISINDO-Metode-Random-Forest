import csv
import time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- 1. Definisi Koneksi Tangan Manual (Fix AttributeError) ---
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), 
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

# --- 2. Konfigurasi deteksi tangan MediaPipe ---
latest_result = None

def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    result_callback=result_callback
)
detector = vision.HandLandmarker.create_from_options(options)

def extract_landmarks(result):
    data = []
    if result and result.hand_landmarks:
        # Ambil maksimal 2 tangan
        for hand_landmarks in result.hand_landmarks[:2]:
            for lm in hand_landmarks:
                data.extend([lm.x, lm.y, lm.z])
    # Padding jika hanya 1 tangan atau 0 tangan agar tetap 126 fitur
    while len(data) < 126:
        data.extend([0, 0, 0])
    return data[:126]

# --- 3. Inisialisasi webcam dan CSV ---
current_label = ""
typing_label = ""
typing_mode = True
output_csv = 'dataset.csv'

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("=== PANDUAN PENGUMPULAN DATA ===")
print("1. Ketik label langsung di layar kamera (contoh: Halo).")
print("2. Tekan ENTER untuk mengunci label tersebut.")
print("3. Tahan SPACE untuk merekam data tangan (spamming).")
print("4. Tekan ENTER lagi jika ingin mengganti label.")
print("5. Tekan Q untuk keluar.")

with open(output_csv, 'a', newline='') as f:
    writer = csv.writer(f)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)
        detector.detect_async(mp_image, timestamp_ms)

        # --- UI Overlay ---
        h, w, _ = frame.shape
        if typing_mode:
            cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 0), -1)
            cv2.putText(frame, "MODE KETIK: Masukkan Nama Kata/Huruf", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Input: {typing_label}_", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        else:
            cv2.rectangle(frame, (0, 0), (w, 80), (0, 100, 0), -1)
            cv2.putText(frame, f"LABEL AKTIF: {current_label}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, "TAHAN 'SPACE' UNTUK REKAM DATA", (w-500, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # --- Gambar Visualisasi Tangan ---
        if latest_result and latest_result.hand_landmarks:
            for hand_landmarks in latest_result.hand_landmarks:
                # Gambar Garis menggunakan list manual kita (TIDAK ADA mp.solutions LAGI)
                for connection in HAND_CONNECTIONS:
                    p1, p2 = connection
                    cx1, cy1 = int(hand_landmarks[p1].x * w), int(hand_landmarks[p1].y * h)
                    cx2, cy2 = int(hand_landmarks[p2].x * w), int(hand_landmarks[p2].y * h)
                    cv2.line(frame, (cx1, cy1), (cx2, cy2), (0, 255, 0), 2)
                # Gambar Titik
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), cv2.FILLED)

        cv2.imshow("Koleksi Data BISINDO", frame)

        # --- Logika Keyboard ---
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
            
        elif key == ord(' '): # Tahan Space untuk Rekam
            if not typing_mode and current_label != "":
                if latest_result and latest_result.hand_landmarks:
                    landmarks_input = extract_landmarks(latest_result)
                    row = landmarks_input + [current_label]
                    writer.writerow(row)
                    print(f"[OK] Merekam: {current_label}")
                else:
                    print("[!] Tangan tidak terlihat!")
            elif typing_mode:
                print("[!] Tekan ENTER dulu untuk kunci label!")

        elif key in (13, 10): # Tombol ENTER
            if typing_mode:
                if typing_label.strip() != "":
                    current_label = typing_label.strip()
                    typing_mode = False
                    print(f"[*] Label terkunci: {current_label}")
            else:
                typing_mode = True
                typing_label = "" # Reset untuk ketik baru

        elif typing_mode:
            if key == 8: # Backspace
                typing_label = typing_label[:-1]
            elif 32 <= key <= 126: # Karakter biasa
                typing_label += chr(key)

cap.release()
detector.close()
cv2.destroyAllWindows()