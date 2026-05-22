import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input, Conv1D, MaxPooling1D, Flatten, TimeDistributed, Reshape
from tensorflow.keras.callbacks import EarlyStopping

# --- 1. CONFIGURATION ---
DATA_PATH = 'asl_data_v2'
target_frames = 30
num_features = 1662

sequences, labels = [], []
actions_list = []

print("--- Auditing and Loading Data ---")

if not os.path.exists(DATA_PATH):
    print(f"❌ Folder {DATA_PATH} does not exist!")
    exit()

# Get action folders
action_folders = [d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))]

for action_name in action_folders:
    action_path = os.path.join(DATA_PATH, action_name)
    sub_items = os.listdir(action_path)
    
    action_sequences = []

    # Check for subfolders (e.g., accident/0/0.npy)
    subfolders = [d for d in sub_items if os.path.isdir(os.path.join(action_path, d))]
    for seq in subfolders:
        seq_path = os.path.join(action_path, seq)
        # Find all .npy files regardless of naming
        npy_files = [f for f in os.listdir(seq_path) if f.endswith('.npy')]
        
        if len(npy_files) > 0:
            # Sort them numerically if possible
            try:
                npy_files.sort(key=lambda x: int(''.join(filter(str.isdigit, x))))
            except:
                npy_files.sort()
                
            window = [np.load(os.path.join(seq_path, f)) for f in npy_files]
            action_sequences.append(window)

    # Check for direct .npy files (e.g., accident/video1.npy)
    direct_npy = [f for f in sub_items if f.endswith('.npy')]
    for npy_file in direct_npy:
        data = np.load(os.path.join(action_path, npy_file))
        if hasattr(data, 'shape') and len(data.shape) == 2:
            action_sequences.append(list(data))

    # --- PADDING / TRUNCATING LOGIC ---
    for window in action_sequences:
        if len(window) == 0: continue
        
        # Ensure every window is exactly 30 frames
        if len(window) > target_frames:
            window = window[:target_frames]
        else:
            # Pad by repeating the last frame
            last_frame = window[-1]
            while len(window) < target_frames:
                window.append(last_frame)
        
        sequences.append(window)
        if action_name not in actions_list:
            actions_list.append(action_name)
        labels.append(actions_list.index(action_name))

# --- 2. VALIDATION ---
if len(sequences) == 0:
    print("❌ Error: Still no valid data found.")
    print(f"Check: G:\\ASL_Translation_App_WSASL_CNNLSTM\\{DATA_PATH}\\accident")
    print("Do you see folders with .npy files inside them?")
    exit()

actions = np.array(actions_list)
X = np.array(sequences)
y = to_categorical(labels).astype('float32')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=labels)

print(f"✅ Successfully loaded {len(sequences)} sequences across {len(actions)} classes.")

# --- 3. MEMORY-EFFICIENT CNN-LSTM ---

model = Sequential([
    Input(shape=(target_frames, num_features)), 
    # Spatial extraction
    TimeDistributed(Reshape((num_features, 1))),
    TimeDistributed(Conv1D(32, 3, activation='relu', padding='same')),
    TimeDistributed(MaxPooling1D(4)), 
    TimeDistributed(Conv1D(64, 3, activation='relu', padding='same')),
    TimeDistributed(MaxPooling1D(4)),
    TimeDistributed(Flatten()),
    # Temporal extraction
    LSTM(64, return_sequences=True, activation='tanh'),
    BatchNormalization(),
    LSTM(32, return_sequences=False, activation='tanh'),
    # Classification
    Dense(32, activation='relu'),
    Dropout(0.5),
    Dense(len(actions), activation='softmax')
])

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# --- 4. TRAINING ---
early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
print(f"--- Starting Training on {len(actions)} classes ---")
model.fit(X_train, y_train, epochs=100, batch_size=8, validation_data=(X_test, y_test), callbacks=[early_stop])

model.save('cnn_lstm_model.h5')
np.save('actions.npy', actions)
print("✅ Done! Model and actions.npy saved.")