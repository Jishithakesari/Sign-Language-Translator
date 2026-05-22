import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, recall_score
from tensorflow.keras.models import load_model

# --- 1. CONFIGURATION ---
MODEL_PATH = 'action_model.h5' 
ACTIONS_PATH = 'actions.npy'
DATA_PATH = 'asl_data_v2'
HISTORY_PATH = 'training_history.csv'

model = load_model(MODEL_PATH)
actions = np.load(ACTIONS_PATH)
y_true, y_pred = [], []

print("🔍 Generating Full IEEE Metrics Suite...")

# --- 2. EVALUATION LOOP ---
for action_idx, action in enumerate(actions):
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path): continue
    npy_files = sorted([f for f in os.listdir(action_path) if f.endswith('.npy')])

    for i in range(0, len(npy_files), 30):
        window_batch = npy_files[i:i+30]
        if len(window_batch) >= 15:
            window_data = []
            for f in window_batch:
                try:
                    res = np.load(os.path.join(action_path, f)).flatten()[:258]
                    res = res - np.mean(res)
                    window_data.append(res)
                except: continue
            
            if len(window_data) > 0:
                while len(window_data) < 30: window_data.append(window_data[-1])
                input_data = np.expand_dims(np.array(window_data[:30]), axis=0)
                y_pred.append(np.argmax(model.predict(input_data, verbose=0)))
                y_true.append(action_idx)

# --- 3. SAVE TEXT REPORT (Precision & F1) ---
report = classification_report(y_true, y_pred, target_names=actions)
with open("precision_f1_report.txt", "w") as f:
    f.write(report)
print("✅ Saved: precision_f1_report.txt")

# --- 4. SAVE CONFUSION MATRIX (PNG) ---
plt.figure(figsize=(12, 10))
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=actions, yticklabels=actions)
plt.title('RNN-LSTM Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ Saved: confusion_matrix.png")

# --- 5. SAVE RECALL BAR CHART (PNG) ---
recalls = recall_score(y_true, y_pred, average=None)
plt.figure(figsize=(12, 6))
plt.bar(actions, recalls, color='teal')
plt.title('Per-Class Recall Scores')
plt.xticks(rotation=45)
plt.ylabel('Recall Score')
plt.ylim(0, 1.1)
plt.tight_layout()
plt.savefig('recall_per_class.png', dpi=300)
plt.close()
print("✅ Saved: recall_per_class.png")

# --- 6. SAVE TRAINING CURVES (PNG) ---
if os.path.exists(HISTORY_PATH):
    h = pd.read_csv(HISTORY_PATH)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    ax1.plot(h['categorical_accuracy'], label='Train Acc', color='blue')
    ax1.plot(h['val_categorical_accuracy'], label='Val Acc', color='orange')
    ax1.set_title('Model Accuracy'); ax1.legend(); ax1.grid(True)

    ax2.plot(h['loss'], label='Train Loss', color='blue')
    ax2.plot(h['val_loss'], label='Val Loss', color='orange')
    ax2.set_title('Model Loss'); ax2.legend(); ax2.grid(True)

    plt.savefig('accuracy_loss_curves.png', dpi=300)
    plt.close()
    print("✅ Saved: accuracy_loss_curves.png")

print("\n🚀 All research assets generated successfully.")