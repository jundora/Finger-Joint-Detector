import cv2
import mediapipe as mp
import numpy as np
import serial
import time
import serial.tools.list_ports



mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return np.degrees(angle)




def map_angle(angle, in_min=50, in_max=170, out_min=0, out_max=100):
    angle = max(min(angle, in_max), in_min)
    return int(np.interp(angle, [in_min, in_max], [out_min, out_max]))

def map_thumb(angle, in_min=140, in_max=180, out_min=0, out_max=120):
    angle = max(min(angle, in_max), in_min)
    return int(np.interp(angle, [in_min, in_max], [out_min, out_max]))






last_sent = [None, None, None, None, None]


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            landmarks = hand_landmarks.landmark
            h, w, _ = frame.shape
            coords = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]



            index_angle = calculate_angle(coords[5], coords[6], coords[7])
            middle_angle = calculate_angle(coords[9], coords[10], coords[11])
            ring_angle = calculate_angle(coords[13], coords[14], coords[15])
            pinky_angle = calculate_angle(coords[17], coords[18], coords[19])
            thumb_angle = calculate_angle(coords[1], coords[2], coords[3]) 


            cv2.putText(frame, f'Index: {int(index_angle)}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.putText(frame, f'Middle: {int(middle_angle)}', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.putText(frame, f'Ring: {int(ring_angle)}', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.putText(frame, f'Pinky: {int(pinky_angle)}', (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.putText(frame, f'Thumb: {int(thumb_angle)}', (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
 
    cv2.imshow('Hand Tracking', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()



