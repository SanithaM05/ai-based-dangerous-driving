import cv2
import mediapipe as mp
import math

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

cap = cv2.VideoCapture(0)

counter = 0

def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    h, w, _ = frame.shape

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # LEFT EYE
            lt = face_landmarks.landmark[159]
            lb = face_landmarks.landmark[145]

            # RIGHT EYE
            rt = face_landmarks.landmark[386]
            rb = face_landmarks.landmark[374]

            # Convert to pixel
            lt = (int(lt.x * w), int(lt.y * h))
            lb = (int(lb.x * w), int(lb.y * h))
            rt = (int(rt.x * w), int(rt.y * h))
            rb = (int(rb.x * w), int(rb.y * h))

            # Draw points
            cv2.circle(frame, lt, 3, (0,255,0), -1)
            cv2.circle(frame, lb, 3, (0,255,0), -1)
            cv2.circle(frame, rt, 3, (0,255,0), -1)
            cv2.circle(frame, rb, 3, (0,255,0), -1)

            # Calculate distances
            left_eye = dist(lt, lb)
            right_eye = dist(rt, rb)

            eye_avg = (left_eye + right_eye) / 2

            # 👇 PRINT VALUE (IMPORTANT FOR DEBUG)
            print("Eye distance:", eye_avg)

            # Threshold (auto adjust using print)
            if eye_avg < 15:
                counter += 1
            else:
                counter = 0

            if counter > 8:
                cv2.putText(frame, "DROWSY ALERT!", (50,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

    cv2.imshow("Drowsiness FINAL", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()