import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from tensorflow.keras.models import load_model

# --- 1. SETUP ---
DATA_PATH = 'asl_data_v2'
model = load_model('cnn_lstm_model.h5')
actions = np.load('actions.npy')

# --- 2. LOAD TEST DATA ---
sequences, labels = [], []
for num, action in enumerate(actions):
    path = os.path.join(DATA_PATH, action)
    for f in os.listdir(path):
        sequences.append(np.load(os.path.join(path, f)))
        labels.append(num)

X_test, y_true = np.array(sequences), np.array(labels)

# --- 3. PREDICT & EVALUATE ---
y_pred = np.argmax(model.predict(X_test), axis=1)

# Save Confusion Matrix
plt.figure(figsize=(12, 10))
sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', 
            xticklabels=actions, yticklabels=actions, cmap='viridis')
plt.title('CNN-LSTM Confusion Matrix')
plt.savefig('cnn_lstm_confusion_matrix.png')
print("✅ Confusion Matrix PNG saved.")

# Save F1-Score Document
report = classification_report(y_true, y_pred, target_names=actions)
with open('cnn_lstm_report.txt', 'w') as f:
    f.write(f"Weighted F1-Score: {f1_score(y_true, y_pred, average='weighted'):.4f}\n\n")
    f.write(report)
print("✅ F1-Score report saved to 'cnn_lstm_report.txt'")