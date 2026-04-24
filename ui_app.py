import cv2
from ultralytics import YOLO
from collections import deque
import time

# ---------------- INIT ----------------
model = YOLO("yolov8n.pt")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

history = deque(maxlen=15)
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    label = "SAFE"

    # ---------------- FACE ----------------
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) > 0:
        (x, y, fw, fh) = faces[0]

        face_left = x
        face_right = x + fw
        face_top = y
        face_bottom = y + fh

        cv2.rectangle(frame, (x,y),(x+fw,y+fh),(255,0,0),2)
    else:
        fw = fh = 0
        face_left = face_right = face_top = face_bottom = 0

    # ---------------- YOLO ----------------
    results = model(frame, conf=0.5)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = model.names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw object
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,255),2)

            # ---------------- PHONE LOGIC (FINAL FIX) ----------------
            if name == "cell phone" and fw != 0:

                phone_left = x1
                phone_right = x2
                phone_top = y1
                phone_bottom = y2

                phone_center_x = (phone_left + phone_right) // 2
                phone_center_y = (phone_top + phone_bottom) // 2

                face_center_x = (face_left + face_right) // 2
                face_center_y = (face_top + face_bottom) // 2

                dx = abs(phone_center_x - face_center_x)
                dy = abs(phone_center_y - face_center_y)

                # ✅ CALLING
                if (
                    dx > fw * 0.25
                    and dy < fh * 0.6
                    and phone_top < face_bottom
                ):
                    label = "CALLING"

                # ✅ TEXTING
                elif phone_top > face_bottom:
                    label = "TEXTING"

                else:
                    label = "TEXTING"

            # ---------------- EATING ----------------
            if name in ["banana", "apple", "sandwich"]:
                label = "EATING"

    # ---------------- SMOOTHING ----------------
    history.append(label)

    if "CALLING" in history:
        final_label = "CALLING"
    elif "TEXTING" in history:
        final_label = "TEXTING"
    elif "EATING" in history:
        final_label = "EATING"
    else:
        final_label = "SAFE"

    # ---------------- UI ----------------
    green = (0,255,0)
    red = (0,0,255)
    white = (255,255,255)

    color = green if final_label == "SAFE" else red

    # Top panel
    cv2.rectangle(frame, (0,0), (w,100), (0,0,0), -1)

    cv2.putText(frame, "AI DRIVER MONITORING SYSTEM",
                (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, white, 2)

    cv2.putText(frame, f"STATUS: {final_label}",
                (20,80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    # Warning
    if final_label != "SAFE":
        cv2.putText(frame, "⚠ DANGEROUS DRIVING",
                    (w//2 - 200, h-40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, red, 3)

    # Safety bar
    bar_x = 20
    bar_y = h - 80
    bar_width = 300
    bar_height = 20

    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_width, bar_y + bar_height),
                  (50,50,50), -1)

    if final_label == "SAFE":
        fill = bar_width
        bar_color = green
    else:
        fill = int(bar_width * 0.3)
        bar_color = red

    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + fill, bar_y + bar_height),
                  bar_color, -1)

    cv2.putText(frame, "Driver Safety Level",
                (bar_x, bar_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, white, 2)

    # FPS
    curr_time = time.time()
    fps = int(1/(curr_time - prev_time))
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {fps}",
                (w-120,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, white, 2)

    cv2.imshow("Smart Driver Monitoring System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()