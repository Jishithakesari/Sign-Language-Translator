import os
import json
import yt_dlp
from multiprocessing.pool import ThreadPool

# --- CONFIGURATION ---
JSON_PATH = 'WLASL_v0.3.json'
VIDEO_DIR = 'videos'
# Increase this for more speed (4-8 is usually safe)
MAX_CONCURRENT_DOWNLOADS = 5 

if not os.path.exists(VIDEO_DIR):
    os.makedirs(VIDEO_DIR)

# Points to ffmpeg.exe in your current project folder
FFMPEG_PATH = os.getcwd() 

def download_single_video(task):
    """Function run by each worker thread"""
    video_id, url, gloss = task
    save_path = os.path.join(VIDEO_DIR, f"{video_id}.mp4")

    # 1. SKIP LOGIC: If file exists, do nothing
    if os.path.exists(save_path):
        return f"Skipped: {video_id} (Already exists)"

    # 2. SKIP DEAD LINKS/SWF
    if 'aslpro' in url or url.endswith('.swf'):
        return f"Skipped: {video_id} (Dead link or Flash)"

    ydl_opts = {
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/mp4',
        'merge_output_format': 'mp4',
        'ffmpeg_location': FFMPEG_PATH,
        'outtmpl': os.path.join(VIDEO_DIR, f"{video_id}.%(ext)s"),
        'quiet': True,
        'no_warnings': True,
        'ignoreerrors': True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        return f"Success: {video_id} ({gloss})"
    except Exception:
        return f"Failed: {video_id}"

if __name__ == "__main__":
    # Load JSON
    with open(JSON_PATH, 'r') as f:
        data = json.load(f)

    # Flatten JSON into a list of tasks
    all_tasks = []
    for entry in data:
        gloss = entry['gloss']
        for instance in entry['instances']:
            all_tasks.append((instance['video_id'], instance['url'], gloss))

    print(f"Starting parallel download with {MAX_CONCURRENT_DOWNLOADS} workers...")
    
    # Use ThreadPool for I/O bound tasks like downloading
    with ThreadPool(MAX_CONCURRENT_DOWNLOADS) as pool:
        # imap_unordered is faster as it processes as soon as a worker is free
        for result in pool.imap_unordered(download_single_video, all_tasks):
            if "Success" in result or "Failed" in result:
                print(result)

    print("\nBatch download session complete.")