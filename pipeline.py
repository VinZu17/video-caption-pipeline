import cv2
import json
from tqdm import tqdm

def extract_keyframes(video_path, interval=2):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    keyframes = []
    frame_count = 0
    while frame_count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        current_time = frame_count / fps
        if current_time % interval < 1/fps:  # Check if it's the start of the interval
            keyframe_time = int(current_time)
            keyframes.append((keyframe_time, keyframe_time + interval, frame))
        frame_count += 1
    cap.release()
    return keyframes

def main(video_path, output_path):
    keyframes = extract_keyframes(video_path)
    timeline = []
    
    for start, end, frame in tqdm(keyframes, desc="Processing frames"):
        # Simulate VLM captioning (replace with actual model inference in real use)
        caption = f"Keyframe at {start}s: Video content description here"
        timeline.append({
            "start": start,
            "end": end,
            "caption": caption
        })
    
    with open(output_path, 'w') as f:
        json.dump(timeline, f, indent=2)

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python pipeline.py <video_path> <output_json_path>")
        sys.exit(1)
    video_path = sys.argv[1]
    output_path = sys.argv[2]
    main(video_path, output_path)