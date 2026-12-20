import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import os

# --- 1. ROBUST IMPORT GATE ---
try:
    import tf_keras as keras
except ImportError:
    try:
        from tensorflow import keras
    except ImportError:
        import keras

# --- 2. DEFINE ARCHITECTURE MANUALLY ---
# Matches your 97% accuracy project logic
def build_model(output_units):
    model = keras.Sequential([
        keras.layers.Input(shape=(30, 258)),
        keras.layers.LSTM(128, return_sequences=True, activation='tanh'),
        keras.layers.Dropout(0.5), 
        keras.layers.LSTM(256, return_sequences=True, activation='tanh'),
        keras.layers.Dropout(0.5),
        keras.layers.LSTM(128, return_sequences=False, activation='tanh'),
        keras.layers.BatchNormalization(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(output_units, activation='softmax')
    ])
    return model

# --- 3. SETUP & WEIGHT LOADING ---
actions = np.load('actions.npy')
model = build_model(len(actions))

# Load only weights to bypass the Keras 3 'batch_shape' metadata crash
model.load_weights('action_model.h5')
print("SignConnect Engine: Active. Weights Loaded.")

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def extract_landmarks(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, lh, rh])

# --- 4. CONFIGURATION FOR EXACTNESS ---
sequence = []
sentence = []
predictions = []
threshold = 0.95        # 95% Confidence (Requirement: Exact Detection)
consistency_frames = 15 # Stable detection window (~0.5s)

cap = cv2.VideoCapture(0)
with mp_holistic.Holistic(min_detection_confidence=0.8, min_tracking_confidence=0.8) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # CORE PROCESSING
        keypoints = extract_landmarks(results)[:258]
        
        # IDLE GATE: Reset if no hands detected (No signing = No text)
        hands_visible = results.left_hand_landmarks or results.right_hand_landmarks
        
        if hands_visible:
            normalized_keypoints = keypoints - np.mean(keypoints)
            sequence.append(normalized_keypoints)
            sequence = sequence[-30:] # Maintain 30-frame window
            
            if len(sequence) == 30:
                # LSTM temporal inference
                res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                idx = np.argmax(res)
                confidence = res[idx]
                predictions.append(idx)
                
                # Stability logic: Ensure sign is consistent before showing
                if len(np.unique(predictions[-consistency_frames:])) == 1:
                    if confidence > threshold:
                        if len(sentence) > 0:
                            if actions[idx] != sentence[-1]:
                                sentence.append(actions[idx])
                        else:
                            sentence.append(actions[idx])
                
                # Visual Feedback 
                color = (0, 255, 0) if confidence > threshold else (0, 165, 255)
                cv2.rectangle(image, (5, 55), (250, 105), (0, 0, 0), -1)
                cv2.putText(image, f'DETECT: {actions[idx].upper()}', (15, 75), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(image, f'CONF: {confidence*100:.1f}%', (15, 95), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            # RESET: Clear memory when idle to prevent ghost detections
            sequence = []
            cv2.putText(image, "IDLE - READY", (15, 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # RENDERING
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        cv2.rectangle(image, (0,0), (640, 45), (245, 117, 16), -1)
        cv2.putText(image, ' '.join(sentence), (15,35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Exact SignConnect Interface', image)
        
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'): break
        elif key == ord('c'): sentence = []

cap.release()
cv2.destroyAllWindows()