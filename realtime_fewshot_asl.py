import cv2
import numpy as np
import mediapipe as mp
from sklearn.preprocessing import normalize

# ============================
# LOAD PROTOTYPES
# ============================
prototypes = np.load("prototypes.npy", allow_pickle=True).item()
labels = list(prototypes.keys())
vectors = np.array(list(prototypes.values()))

# ============================
# MEDIAPIPE (WINDOWS SAFE)
# ============================
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose

hands = mp_hands.Hands(
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
    max_num_hands=2
)

pose = mp_pose.Pose(
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

def extract_keypoints(hand_results, pose_results):
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)
    pose_kp = np.zeros(33 * 4)

    if hand_results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
            points = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
            if idx == 0:
                lh = points
            elif idx == 1:
                rh = points

    if pose_results.pose_landmarks:
        pose_kp = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in pose_results.pose_landmarks.landmark]
        ).flatten()

    return np.concatenate([pose_kp, lh, rh])

# ============================
# REALTIME
# ============================
sequence = []
sentence = []

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hand_results = hands.process(image)
    pose_results = pose.process(image)

    keypoints = extract_keypoints(hand_results, pose_results)

    sequence.append(keypoints)
    sequence = sequence[-30:]

    if len(sequence) == 30:
        seq_vec = np.array(sequence).flatten()
        seq_vec = normalize(seq_vec.reshape(1, -1))[0]

        sims = np.dot(vectors, seq_vec)
        word = labels[np.argmax(sims)]

        if len(sentence) == 0 or word != sentence[-1]:
            sentence.append(word)

    cv2.rectangle(frame, (0, 0), (640, 40), (0, 0, 0), -1)
    cv2.putText(
        frame,
        " ".join(sentence[-5:]),
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.imshow("Few-Shot ASL Recognition", frame)

    if cv2.waitKey(10) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
