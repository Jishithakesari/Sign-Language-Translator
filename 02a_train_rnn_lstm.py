import os
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, CSVLogger
from tensorflow.keras.optimizers import Adam

# --- 1. DATA PREPARATION ---
DATA_PATH = 'asl_data_v2'
actions = np.array([d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))])
label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []

for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    npy_files = sorted([f for f in os.listdir(action_path) if f.endswith('.npy')])

    for i in range(0, len(npy_files), 30):
        window_batch = npy_files[i:i+30]
        if len(window_batch) >= 15:
            window_data = []
            for f in window_batch:
                try:
                    res = np.load(os.path.join(action_path, f)).flatten()[:258]
                    res = res - np.mean(res) # Spatial Normalization
                    window_data.append(res)
                except: continue
            
            if len(window_data) > 0:
                while len(window_data) < 30: window_data.append(window_data[-1])
                sequences.append(window_data[:30])
                labels.append(label_map[action])

# DYNAMIC BALANCING: Ensure at least 4 sequences per class
# We duplicate more here to give the test split enough samples to satisfy stratify
counts = Counter(labels)
for label, count in counts.items():
    while count < 4:
        idx = labels.index(label)
        sequences.append(sequences[idx])
        labels.append(label)
        count += 1

X = np.array(sequences)
y = to_categorical(labels).astype('float32')

# --- THE FIX: INCREASE TEST SIZE ---
# We use 0.5 (50%) to ensure the test set has enough samples for all 19 classes
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, stratify=labels)

# --- 2. THE 90% ARCHITECTURE ---

model = Sequential([
    Input(shape=(30, 258)),
    LSTM(128, return_sequences=True, activation='tanh'),
    Dropout(0.5), 
    LSTM(256, return_sequences=True, activation='tanh'),
    Dropout(0.5),
    LSTM(128, return_sequences=False, activation='tanh'),
    BatchNormalization(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(len(actions), activation='softmax')
])

# --- 3. TRAINING ---
optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['categorical_accuracy'])

lr_sched = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=0.00001)
early_stop = EarlyStopping(monitor='val_loss', patience=60, restore_best_weights=True)
csv_logger = CSVLogger('training_history.csv')

print(f"🚀 Training on {len(X_train)} samples, Validating on {len(X_test)} samples...")
model.fit(X_train, y_train, epochs=500, batch_size=16, 
          validation_data=(X_test, y_test), callbacks=[lr_sched, early_stop, csv_logger])

model.save('action_model.h5')
np.save('actions.npy', actions)
print("✅ Done! Run your evaluator now.")