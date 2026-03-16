import os
import cv2
from tqdm import tqdm

VIDEO_DIR = "dataset/val"
OUTPUT_DIR = "frames/val"
FRAMES_PER_VIDEO = 10

def extract_frames_from_video(video_path, save_folder):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // FRAMES_PER_VIDEO, 1)

    count = 0
    frame_id = 0

    while cap.isOpened() and count < FRAMES_PER_VIDEO:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % step == 0:
            frame = cv2.resize(frame, (224, 224))
            cv2.imwrite(os.path.join(save_folder, f"{count}.jpg"), frame)
            count += 1

        frame_id += 1

    cap.release()


for label in ["real", "fake"]:
    input_path = os.path.join(VIDEO_DIR, label)
    output_path = os.path.join(OUTPUT_DIR, label)
    os.makedirs(output_path, exist_ok=True)

    for video in tqdm(os.listdir(input_path)):
        video_path = os.path.join(input_path, video)
        save_folder = os.path.join(output_path, video.split(".")[0])
        os.makedirs(save_folder, exist_ok=True)

        extract_frames_from_video(video_path, save_folder)

print("Frame extraction completed!")