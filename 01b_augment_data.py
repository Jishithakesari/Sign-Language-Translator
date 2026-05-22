import numpy as np
import os

# --- 1. CONFIGURATION ---
DATA_PATH = 'asl_data_v2'
# Only process actual folders
actions = [d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))]

def add_noise(data, noise_factor=0.008):
    """Adds Gaussian noise to landmarks to simulate jitter."""
    noise = np.random.randn(*data.shape) * noise_factor
    return data + noise

print("🚀 Starting Flat-File Data Augmentation...")

# --- 2. AUGMENTATION LOOP ---
for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    # Get all existing .npy files that aren't already augmented
    npy_files = [f for f in os.listdir(action_path) if f.endswith('.npy') and not f.startswith('aug_')]
    
    print(f"Processing '{action}': Found {len(npy_files)} files...")
    
    for f_name in npy_files:
        try:
            # Load the original frame
            file_path = os.path.join(action_path, f_name)
            frame = np.load(file_path)
            
            # Create a noisy version
            noisy_frame = add_noise(frame)
            
            # Save with 'aug_' prefix in the same folder
            new_f_name = f"aug_{f_name}"
            np.save(os.path.join(action_path, new_f_name), noisy_frame)
        except Exception as e:
            print(f"Error processing {f_name}: {e}")

print("\n✅ Augmentation Complete! Your dataset size has doubled.")