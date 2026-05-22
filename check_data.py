# check_data.py
import os
import numpy as np

DATA_PATH = 'train_ready_npy'

if not os.path.exists(DATA_PATH):
    print(f"Error: {DATA_PATH} folder does not exist!")
else:
    actions = [d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))]
    print(f"Found {len(actions)} signs: {actions}")
    
    for action in actions:
        files = os.listdir(os.path.join(DATA_PATH, action))
        print(f" - {action}: {len(files)} sequences found.")
        if len(files) > 0:
            sample = np.load(os.path.join(DATA_PATH, action, files[0]))
            print(f"   Shape of sample: {sample.shape}")