"""Live ASL sign recognition from a webcam with the trained models from the paper.

MediaPipe Holistic tracks the face, body and hands in every frame. While a hand is
visible the frames are collected; when the hands go down (or SPACE is pressed) the
collected frames are turned into the same 66-landmark layout and 221 features used in
training, and the five fold models of the chosen architecture vote on the sign.

    python demo/webcam_demo.py                      # webcam, RNN-LSTM
    python demo/webcam_demo.py --model CNN-LSTM     # or CNN
    python demo/webcam_demo.py --video clip.mp4     # classify a video file instead

Keys: SPACE classify now, C clear the sentence, Q or ESC quit.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CODE = os.path.join(ROOT, "rerun_common_test", "numpy_impl")
RESULTS = os.path.join(ROOT, "rerun_common_test", "results_gislr_sd")
sys.path.insert(0, CODE)
import nn  # noqa: E402  (the three architectures, NumPy only)
import train2  # noqa: E402  (feature extraction exactly as in training)

# The 66 landmarks of the GISLR training data, as indices into MediaPipe Holistic's 543:
# face 0-467, left hand 468-488, pose 489-521, right hand 522-542.
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
LEFT_HAND, RIGHT_HAND = list(range(468, 489)), list(range(522, 543))
LEFT_ARM, RIGHT_ARM = [502, 504, 506, 508, 510], [503, 505, 507, 509, 511]  # elbow, wrist, pinky, index, thumb
MAX_FRAMES = 64

MIN_SIGN_FRAMES = 8      # shorter hand appearances are ignored
END_AFTER_NO_HAND = 8    # frames without a hand that end a sign
MAX_SIGN_FRAMES = 150    # a sign longer than this is classified anyway
# Confidence levels, set on WLASL videos (161 of the 19 signs, 159 of other signs):
SURE = 0.60              # at or above: shown in green and added to the sentence
UNKNOWN = 0.35           # below: shown as probably not one of the 19 signs
CAMERA_RETRIES = 50      # failed reads in a row (about 5 s) before giving up on the camera


def holistic_to_array(res):
    """MediaPipe Holistic result -> (543, 3) array, NaN where a part was not found."""
    out = np.full((543, 3), np.nan, np.float32)
    for part, start in ((res.face_landmarks, 0), (res.left_hand_landmarks, 468),
                        (res.pose_landmarks, 489), (res.right_hand_landmarks, 522)):
        if part is not None:
            pts = np.array([(p.x, p.y, p.z) for p in part.landmark], np.float32)
            out[start:start + min(len(pts), 543 - start)] = pts[:543 - start]
    return out


def to_training_layout(frames):
    """(n, 543, 3) frames -> (k, 66, 3) in the layout of the training data, or None.

    The dominant hand is the one seen in more frames; frames without it are dropped.
    For a right-dominant signer the hand and arm (not the lips) are mirrored, x -> 1 - x,
    as in the preprocessed GISLR data. Longer sequences are averaged down to 64 frames.
    """
    frames = np.asarray(frames, np.float32)
    left_n = (~np.isnan(frames[:, LEFT_HAND, 0])).any(1)
    right_n = (~np.isnan(frames[:, RIGHT_HAND, 0])).any(1)
    left = left_n.sum() >= right_n.sum()
    keep = left_n if left else right_n
    if keep.sum() == 0:
        return None
    x = frames[keep][:, LIPS + (LEFT_HAND + LEFT_ARM if left else RIGHT_HAND + RIGHT_ARM)].copy()
    if not left:
        x[:, 40:, 0] = 1 - x[:, 40:, 0]
    if len(x) > MAX_FRAMES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            x = np.stack([np.nanmean(x[b], 0) for b in np.array_split(np.arange(len(x)), MAX_FRAMES)])
    return np.nan_to_num(x)


class Recognizer:
    """The five fold models of one architecture; their probabilities are averaged."""

    def __init__(self, name="RNN-LSTM"):
        self.classes = json.load(open(os.path.join(RESULTS, "folds.json")))["classes"]
        self.models = []
        for k in range(1, 6):
            m = nn.BUILDERS[name](np.random.default_rng(0), train2.T, train2.FD, len(self.classes))
            mu, sd = train2.load_state(m, os.path.join(RESULTS, f"weights_{name}_fold{k}.npz"))
            self.models.append((m, mu, sd))

    def predict(self, seq66):
        """seq66: (k, 66, 3) -> probabilities over the 19 signs."""
        n = min(len(seq66), MAX_FRAMES)
        X = np.zeros((1, MAX_FRAMES, 66, 3), np.float32)
        X[0, :n] = seq66[:n]
        F = train2.feats_batch(X, np.array([0]), np.array([n]))
        with np.errstate(over="ignore"):
            p = [m.predict_proba(np.clip((F - mu) / sd, -5, 5).astype(np.float32), 1)[0]
                 for m, mu, sd in self.models]
        return np.mean(p, 0)

    def top(self, p, k=3):
        i = np.argsort(p)[::-1][:k]
        return [(self.classes[j], float(p[j])) for j in i]


def make_holistic():
    import mediapipe as mp
    return mp.solutions.holistic.Holistic(model_complexity=1, refine_face_landmarks=False,
                                          min_detection_confidence=0.5, min_tracking_confidence=0.5)


def classify_video(path, rec, start=1, end=-1):
    """Runs the pipeline on a video file (frames start..end, 1-based, -1 = to the end)."""
    import cv2
    cap = cv2.VideoCapture(path)
    frames, i = [], 0
    with make_holistic() as hol:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            i += 1
            if i < start:
                continue
            if end > 0 and i > end:
                break
            frames.append(holistic_to_array(hol.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))))
    cap.release()
    seq = to_training_layout(frames) if frames else None
    if seq is None:
        return None, len(frames)
    return rec.predict(seq), len(frames)


def draw_panel(img, status, result, sentence, model_name, hand_side):
    import cv2
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 92), (30, 30, 30), -1)
    if result:
        (sign, p0), rest = result[0], result[1:]
        if p0 < UNKNOWN:
            cv2.putText(img, "Not one of the 19 signs?", (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 120, 255), 2)
            cv2.putText(img, f"closest: {sign} {p0:.0%}", (14, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            rest = []
        else:
            word = sign.upper() if p0 >= SURE else f"{sign.upper()}?"
            cv2.putText(img, word, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                        (80, 220, 120) if p0 >= SURE else (0, 200, 255), 3)
            cv2.putText(img, f"{p0:.0%}", (14, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
        x = 420
        for s, p in rest:
            cv2.putText(img, f"{s} {p:.0%}", (x, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            x += 170
    else:
        cv2.putText(img, "Sign one of the 19 words", (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
    cv2.putText(img, status, (w - 300, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
    cv2.rectangle(img, (0, h - 64), (w, h), (30, 30, 30), -1)
    cv2.putText(img, " ".join(sentence[-8:]).upper(), (14, h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(img, f"{model_name} | hand: {hand_side} | SPACE classify  C clear  Q quit",
                (14, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1)


def run_webcam(rec, model_name, camera, flip):
    import cv2
    import mediapipe as mp
    draw, styles = mp.solutions.drawing_utils, mp.solutions.holistic
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera}. Try --camera 1, or close other apps using the camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    buf, no_hand, result, sentence, hand_side, t_last = [], 0, None, [], "-", 0.0
    got_frame, failed = False, 0
    print(__doc__.split("\n\n")[-1])
    print("Signs:", ", ".join(rec.classes))
    with make_holistic() as hol:
        while True:
            ok, img = cap.read()
            if not ok:
                failed += 1
                if failed < CAMERA_RETRIES:  # cameras often drop a few frames, especially at start-up
                    time.sleep(0.1)
                    continue
                cap.release()
                cv2.destroyAllWindows()
                if got_frame:
                    sys.exit("The camera stopped sending images (unplugged, or taken by another app). "
                             "Start the demo again.")
                sys.exit(f"Camera {camera} opened but sent no images. Close other apps that use the camera "
                         "(Teams, Zoom, the Camera app), check the camera privacy setting in Windows, "
                         "or try --camera 1.")
            got_frame, failed = True, 0
            if flip:
                img = cv2.flip(img, 1)
            res = hol.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            a = holistic_to_array(res)
            has_left, has_right = not np.isnan(a[468, 0]), not np.isnan(a[522, 0])
            if has_left or has_right:
                hand_side = "right" if has_right and not has_left else "left" if has_left and not has_right else "both"
            key = cv2.waitKey(1) & 0xFF
            classify = key == ord(" ")
            if has_left or has_right:
                buf.append(a); no_hand = 0
            elif buf:
                no_hand += 1
                buf.append(a)
                classify |= no_hand >= END_AFTER_NO_HAND
            classify |= len(buf) >= MAX_SIGN_FRAMES
            if classify and buf:
                seq = to_training_layout(buf)
                if seq is not None and len(seq) >= MIN_SIGN_FRAMES:
                    result = rec.top(rec.predict(seq))
                    if result[0][1] >= SURE:
                        sentence.append(result[0][0])
                    t_last = time.time()
                buf, no_hand = [], 0
            for lm, conn in ((res.left_hand_landmarks, styles.HAND_CONNECTIONS),
                             (res.right_hand_landmarks, styles.HAND_CONNECTIONS),
                             (res.pose_landmarks, styles.POSE_CONNECTIONS)):
                if lm is not None:
                    draw.draw_landmarks(img, lm, conn)
            view = cv2.flip(img, 1)  # shown like a mirror; the model sees the unflipped frame
            status = f"recording {len(buf)} frames" if buf else ("" if time.time() - t_last > 2 else "classified")
            draw_panel(view, status, result, sentence, model_name, hand_side)
            cv2.imshow("ASL Sign Language Translator", view)
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                sentence, result = [], None
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="RNN-LSTM", choices=list(nn.BUILDERS))
    ap.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    ap.add_argument("--flip", action="store_true",
                    help="use if the demo shows the wrong hand side (some cameras send mirrored frames)")
    ap.add_argument("--video", help="classify this video file instead of using the webcam")
    args = ap.parse_args()
    rec = Recognizer(args.model)
    if args.video:
        p, n = classify_video(args.video, rec)
        if p is None:
            sys.exit(f"No hand found in {n} frames.")
        print(f"{n} frames ->", ", ".join(f"{s} {q:.0%}" for s, q in rec.top(p, 5)))
    else:
        run_webcam(rec, args.model, args.camera, args.flip)


if __name__ == "__main__":
    main()
