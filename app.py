from flask import Flask, render_template, Response, jsonify, request
import cv2
from ultralytics import YOLO
import mediapipe as mp
import os

# ✅ Arduino
import serial
import time

app = Flask(__name__)

# -------- FOLDER --------
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------- MODELS --------
model = YOLO("yolov8n.pt")

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh()

# -------- CAMERA --------
cap = cv2.VideoCapture(0)

current_status = "SAFE"
history = []

# ✅ SETTINGS (ADDED ONLY)
settings_data = {
    "drowsy_threshold": 0.22,
    "alert": "ON"
}

# ✅ Arduino connection
try:
    arduino = serial.Serial('/dev/cu.usbmodem1401', 9600)
    time.sleep(2)
except:
    arduino = None


# -------- EYE FUNCTION --------
def eye_ratio(lm, eye):
    p1,p2,p3,p4 = lm[eye[0]], lm[eye[1]], lm[eye[2]], lm[eye[3]]
    return abs(p2.y - p4.y) / abs(p1.x - p3.x)


# -------- LIVE CAMERA --------
def generate_frames():
    global current_status, history

    while True:
        success, frame = cap.read()
        if not success:
            continue

        h, w, _ = frame.shape
        label = "SAFE"

        # -------- FACE --------
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        face_detected = False
        ratio = 1
        face_center_x = w / 2
        face_center_y = h * 0.4

        if res.multi_face_landmarks:
            face_detected = True

            for face in res.multi_face_landmarks:
                lm = face.landmark

                ratio = (eye_ratio(lm,[33,160,158,133]) +
                         eye_ratio(lm,[362,385,387,263])) / 2

                left_eye = lm[33].x * w
                right_eye = lm[263].x * w
                face_center_x = (left_eye + right_eye) / 2

        # -------- YOLO --------
        phone_detected = False
        phone_y = None

        try:
            small = cv2.resize(frame, (640,480))
            results = model(small, conf=0.4)

            for r in results:
                for box in r.boxes:
                    name = model.names[int(box.cls[0])]

                    if name == "cell phone":
                        phone_detected = True
                        x1,y1,x2,y2 = map(int, box.xyxy[0])
                        phone_y = (y1+y2)//2
                        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)
        except:
            pass

        # -------- LOGIC (UNCHANGED except threshold from settings) --------
        if ratio < settings_data["drowsy_threshold"]:
            label = "DROWSY"

        elif phone_detected and face_detected:
            dy = phone_y - face_center_y

            if -80 <= dy <= 80:
                label = "CALLING"
            elif dy > 80:
                label = "TEXTING"
            else:
                label = "DISTRACTED"

        elif face_detected:
            if face_center_x < w/2 - 180:
                label = "LOOKING LEFT"
            elif face_center_x > w/2 + 180:
                label = "LOOKING RIGHT"

        # -------- STORE --------
        current_status = label
        history.append(label)
        if len(history) > 100:
            history.pop(0)

        # -------- ARDUINO (CONNECTED TO SETTINGS) --------
        if arduino and settings_data["alert"] == "ON":
            try:
                if label == "SAFE":
                    arduino.write(b'S')
                else:
                    arduino.write(b'D')
            except:
                pass

        # -------- DISPLAY --------
        color = (0,255,0) if label=="SAFE" else (0,0,255)

        cv2.putText(frame, label, (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX,1,color,2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# -------- VIDEO PROCESS (UNCHANGED) --------
def process_video(path):
    cap = cv2.VideoCapture(path)

    dangerous_frames = 0
    total_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1
        label = "SAFE"

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        ratio = 1
        face_center_y = h * 0.4

        if res.multi_face_landmarks:
            for face in res.multi_face_landmarks:
                lm = face.landmark

                ratio = (eye_ratio(lm,[33,160,158,133]) +
                         eye_ratio(lm,[362,385,387,263])) / 2

        phone_detected = False
        phone_y = None

        try:
            small = cv2.resize(frame, (640,480))
            results = model(small, conf=0.4)

            for r in results:
                for box in r.boxes:
                    name = model.names[int(box.cls[0])]

                    if name == "cell phone":
                        phone_detected = True
                        x1,y1,x2,y2 = map(int, box.xyxy[0])
                        phone_y = (y1+y2)//2
        except:
            pass

        if ratio < 0.22:
            label = "DROWSY"

        elif phone_detected:
            dy = phone_y - face_center_y

            if -80 <= dy <= 80:
                label = "CALLING"
            elif dy > 80:
                label = "TEXTING"
            else:
                label = "DISTRACTED"

        if label != "SAFE":
            dangerous_frames += 1

    cap.release()

    if total_frames == 0:
        return "ERROR ❌"

    danger_ratio = dangerous_frames / total_frames

    if danger_ratio > 0.08:
        return "DANGEROUS 🚨"
    else:
        return "SAFE ✅"


# -------- ROUTES --------
@app.route('/')
def dashboard():
    return render_template("dashboard.html")

@app.route('/dashboard')
def dash():
    return render_template("dashboard.html")

@app.route('/analytics')
def analytics():
    return render_template("analytics.html")

@app.route('/settings')
def settings():
    return render_template("settings.html", settings=settings_data)

@app.route('/save_settings', methods=['POST'])
def save_settings():
    global settings_data

    settings_data["drowsy_threshold"] = float(request.form.get("drowsy"))
    settings_data["alert"] = request.form.get("alert")

    return "Saved ✅"

@app.route('/reports')
def reports():
    return render_template("dashboard.html")

@app.route('/video')
def video():
    return Response(generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    return jsonify({"status": current_status})

@app.route('/stats')
def stats():
    return jsonify({
        "SAFE": history.count("SAFE"),
        "TEXTING": history.count("TEXTING"),
        "CALLING": history.count("CALLING"),
        "DROWSY": history.count("DROWSY"),
        "LEFT": history.count("LOOKING LEFT"),
        "RIGHT": history.count("LOOKING RIGHT"),
    })

# -------- UPLOAD (UNCHANGED) --------
@app.route('/upload_video', methods=['POST'])
def upload_video():
    file = request.files['video']

    if not file:
        return "No file"

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    return process_video(path)


# -------- RUN --------
if __name__ == "__main__":
    app.run(debug=True, port=8000)