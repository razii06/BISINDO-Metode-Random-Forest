from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

app = Flask(__name__)

# Memuat model
model = joblib.load('bisindo_rf.pkl')

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), 
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

latest_result = None
current_prediction = {"kata": "Tidak ada deteksi", "akurasi": 0}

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
        for hand_landmarks in result.hand_landmarks[:2]:
            for lm in hand_landmarks:
                data.extend([lm.x, lm.y, lm.z])
    while len(data) < 126:
        data.extend([0, 0, 0])
    return np.array(data[:126]).reshape(1, -1)

def generate_frames():
    global current_prediction
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)
        
        detector.detect_async(mp_image, timestamp_ms)

        if latest_result and latest_result.hand_landmarks:
            h, w, _ = frame.shape
            for hand_landmarks in latest_result.hand_landmarks:
                # Gambar koneksi dan titik
                for connection in HAND_CONNECTIONS:
                    p1, p2 = connection
                    cx1, cy1 = int(hand_landmarks[p1].x * w), int(hand_landmarks[p1].y * h)
                    cx2, cy2 = int(hand_landmarks[p2].x * w), int(hand_landmarks[p2].y * h)
                    cv2.line(frame, (cx1, cy1), (cx2, cy2), (168, 230, 207), 3) # Hijau pastel
                
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 6, (253, 228, 156), cv2.FILLED) # Kuning cream

            # Prediksi
            landmarks_input = extract_landmarks(latest_result)
            prediction = model.predict(landmarks_input)[0]
            try:
                probs = model.predict_proba(landmarks_input)[0]
                accuracy = round(max(probs) * 100, 1)
            except:
                accuracy = 100.0

            # Update data global untuk API
            current_prediction = {"kata": prediction, "akurasi": accuracy}
            
            # Hapus overlay OpenCV di sini, kita tampilkan secara elegan di Web!
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_prediction')
def get_prediction():
    return jsonify(current_prediction)

if __name__ == '__main__':
    app.run(debug=True, threaded=True)