import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose(min_detection_confidence=0.7,min_tracking_confidence=0.7)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    label = "Tidak Terdeteksi"

    if results.pose_landmarks:
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        landmarks = results.pose_landmarks.landmark

        hip_y = landmarks[mp_pose.PoseLandmark.LEFT_HIP].y
        knee_y = landmarks[mp_pose.PoseLandmark.LEFT_KNEE].y

        diff = knee_y - hip_y

        if diff > 0.15:
            label = "Berdiri"
        else:
            label = "Duduk"

    cv2.putText(frame, label,(30,50),cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,225,0),3)

    cv2.imshow("Deteksi Posisi Tubuh",frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

