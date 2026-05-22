import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# --- 1. SETUP ---
model = load_model('cnn_lstm_model.h5')
actions = np.load('actions.npy')

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# --- 2. LOGIC VARIABLES ---
sequence = []
sentence = []
predictions = []
threshold = 0.5  # Sensitivity: Lower = easier to detect, Higher = fewer false positives

def extract_landmarks(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(132)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(1404)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(63)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(63)
    return np.concatenate([pose, face, lh, rh])

cap = cv2.VideoCapture(0)
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Extract & Sequence
        keypoints = extract_landmarks(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]

        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            predictions.append(np.argmax(res))
            
            # --- IMPROVED DETECTION LOGIC ---
            # 1. Stability Check: Is the same word predicted for the last 10 frames?
            if len(predictions) >= 10:
                recent_preds = predictions[-10:]
                if len(set(recent_preds)) == 1: # All 10 frames agree
                    if res[np.argmax(res)] > threshold:
                        word = actions[np.argmax(res)]
                        
                        # 2. Prevent Double Printing
                        if len(sentence) > 0:
                            if word != sentence[-1]:
                                sentence.append(word)
                        else:
                            sentence.append(word)

            # --- VISUAL PROBABILITY MONITOR ---
            # Shows you the confidence of the current guess in real-time
            cv2.putText(image, f'CONFIDENCE: {res[np.argmax(res)]:.2f}', (10, 450), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Keep sentence display clean
        if len(sentence) > 5:
            sentence = sentence[-5:]

        # UI Overlay
        cv2.rectangle(image, (0,0), (640, 45), (245, 117, 16), -1)
        cv2.putText(image, ' '.join(sentence), (15, 32), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('ASL CNN-LSTM PRO', image)
        if cv2.waitKey(10) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()