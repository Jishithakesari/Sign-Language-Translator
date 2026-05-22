import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import load_model

# --- 1. LOAD MODEL & LABELS ---
MODEL_PATH = 'action_model.h5'
ACTIONS_PATH = 'actions.npy'
HISTORY_PATH = 'training_history.csv'

model = load_model(MODEL_PATH)
actions = np.load(ACTIONS_PATH)

# --- 2. PLOT LEARNING CURVES (From History File) ---
# This proves your model converged during training
if os.path.exists(HISTORY_PATH):
    history = pd.read_csv(HISTORY_PATH)
    
    plt.figure(figsize=(12, 5))
    
    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(history['categorical_accuracy'], label='Train Accuracy', linewidth=2)
    plt.plot(history['val_categorical_accuracy'], label='Val Accuracy', linewidth=2)
    plt.title('RNN-LSTM Accuracy Curve', fontsize=14)
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], label='Train Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Val Loss', linewidth=2)
    plt.title('RNN-LSTM Loss Curve', fontsize=14)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('accuracy_loss_curves.png', dpi=300)
    plt.show()
    print("✅ Saved: accuracy_loss_curves.png")

# --- 3. GENERATE CLASSIFICATION METRICS (Precision/Recall/F1) ---
# We use the Classification Report to prove statistical validity
DATA_PATH = 'asl_data_v2'
y_true, y_pred = [], []

print("🔍 Evaluating test samples...")

for action_idx, action in enumerate(actions):
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path): continue
    
    npy_files = [f for f in os.listdir(action_path) if f.endswith('.npy')]
    npy_files.sort()

    for i in range(0, len(npy_files), 30):
        window_batch = npy_files[i:i+30]
        if len(window_batch) == 30: # Only use full sequences for "Exact" metrics
            window_data = [np.load(os.path.join(action_path, f)).flatten()[:1662] for f in window_batch]
            
            # Predict (Shape: 1, 30, 1662)
            res = model.predict(np.expand_dims(window_data, axis=0), verbose=0)
            y_pred.append(np.argmax(res))
            y_true.append(action_idx)

# Save Text Metrics
report = classification_report(y_true, y_pred, target_names=actions)
with open("precision_recall_f1.txt", "w") as f:
    f.write(report)
print("\n--- CLASSIFICATION REPORT ---")
print(report)

# --- 4. PLOT CONFUSION MATRIX ---
# This visualizes inter-class confusion for the paper

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=actions, yticklabels=actions)
plt.title('RNN-LSTM Confusion Matrix', fontsize=16)
plt.ylabel('Ground Truth')
plt.xlabel('Predicted Sign')
plt.savefig('confusion_matrix.png', dpi=300)
plt.show()
print("✅ Saved: confusion_matrix.png and precision_recall_f1.txt")