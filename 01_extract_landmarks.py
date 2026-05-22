import cv2
import numpy as np
import os
import mediapipe as mp

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

DATA_PATH = os.path.join('asl_data_v2') 
actions = np.array(['accident', 'book', 'bowling', 'candy', 'chair']) # Add all 19 signs
no_sequences = 30 
sequence_length = 30 

def extract_landmarks(results):
    # Reduced features (258 total) for 90%+ accuracy
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, lh, rh])

cap = cv2.VideoCapture(0)
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    for action in actions:
        for sequence in range(no_sequences):
            for frame_num in range(sequence_length):
                ret, frame = cap.read()
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(image)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                keypoints = extract_landmarks(results)
                path = os.path.join(DATA_PATH, action, str(sequence))
                if not os.path.exists(path): os.makedirs(path)
                np.save(os.path.join(path, str(frame_num)), keypoints)

                cv2.imshow('Recording...', image)
                if cv2.waitKey(10) & 0xFF == ord('q'): break
    cap.release()
    cv2.destroyAllWindows()