import os
import shutil

# --- CONFIGURATION ---
SOURCE_PATH = 'backup_npy'
NEW_DATA_PATH = 'asl_data_v2'  # The new name for your exact recognition data
MIN_SAMPLES = 10 

def create_filtered_dataset():
    if not os.path.exists(SOURCE_PATH):
        print(f"Error: Source folder '{SOURCE_PATH}' not found!")
        return

    # Create the new folder if it doesn't exist
    if not os.path.exists(NEW_DATA_PATH):
        os.makedirs(NEW_DATA_PATH)
        print(f"Created new folder: {NEW_DATA_PATH}")

    print(f"{'Sign Name':<20} | {'Count':<6} | {'Status'}")
    print("-" * 40)

    actions = [d for d in os.listdir(SOURCE_PATH) if os.path.isdir(os.path.join(SOURCE_PATH, d))]
    
    for action in sorted(actions):
        src_action_path = os.path.join(SOURCE_PATH, action)
        files = [f for f in os.listdir(src_action_path) if f.endswith('.npy')]
        count = len(files)
        
        if count >= MIN_SAMPLES:
            # Copy high-quality data to the new folder
            dest_action_path = os.path.join(NEW_DATA_PATH, action)
            if not os.path.exists(dest_action_path):
                shutil.copytree(src_action_path, dest_action_path)
            
            print(f"{action:<20} | {count:<6} | MOVED ✅")
        else:
            print(f"{action:<20} | {count:<6} | SKIPPED ❌")

    print("-" * 40)
    print(f"Done! Your filtered data is now in: {NEW_DATA_PATH}")

if __name__ == "__main__":
    create_filtered_dataset()