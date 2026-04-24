import cv2
from ultralytics import YOLO
from collections import deque

# ---------------- LOAD MODEL ----------------
model = YOLO("yolov8n.pt")

# ---------------- FACE DETECTOR ----------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

# ---------------- SMOOTHING ----------------
history = deque(maxlen=15)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    label = "SAFE"

    # ---------------- FACE DETECTION ----------------
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) > 0:
        (x, y, fw, fh) = faces[0]

        face_left = x
        face_right = x + fw
        face_top = y
        face_bottom = y + fh

        # Draw face
        cv2.rectangle(frame, (x, y), (x+fw, y+fh), (255, 0, 0), 2)

    else:
        face_left = face_right = face_top = face_bottom = 0
        fw = fh = 0

    # ---------------- YOLO DETECTION ----------------
    results = model(frame, conf=0.5)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = model.names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw object
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

            # ---------------- PHONE LOGIC ----------------
            if name == "cell phone" and fw != 0:

                phone_left = x1
                phone_right = x2
                phone_top = y1
                phone_bottom = y2

                # Distance from face sides
                dist_left = abs(phone_right - face_left)
                dist_right = abs(phone_left - face_right)

                # Vertical overlap
                vertical_overlap = not (
                    phone_bottom < face_top or phone_top > face_bottom
                )

                # 🔥 CALLING
                if (dist_left < 70 or dist_right < 70) and vertical_overlap:
                    label = "CALLING"

                # 🔥 TEXTING
                elif phone_top > face_bottom:
                    label = "TEXTING"

                else:
                    label = "TEXTING"

            # ---------------- EATING ----------------
            if name in ["banana", "apple", "sandwich"]:
                label = "EATING"

    # ---------------- SMOOTHING ----------------
    history.append(label)

    # Majority voting
    final_label = max(set(history), key=history.count)

    # Priority logic
    if "CALLING" in history:
        final_label = "CALLING"
    elif "TEXTING" in history:
        final_label = "TEXTING"
    elif "EATING" in history:
        final_label = "EATING"
    else:
        final_label = "SAFE"

    # ---------------- DISPLAY ----------------
    color = (0, 255, 0) if final_label == "SAFE" else (0, 0, 255)

    cv2.putText(frame, f"STATUS: {final_label}", (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    if final_label != "SAFE":
        cv2.putText(frame, "⚠ DANGEROUS DRIVING", (40, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Smart Driver Monitoring System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()