import cv2
import os
import sys

def extract_frames(video_path, save_dir, max_frames=50):
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret or saved >= max_frames:
            break

        frame_file = os.path.join(save_dir, f"frame_{saved:05d}.jpg")
        cv2.imwrite(frame_file, frame)
        saved += 1

    cap.release()
    print(f"Extracted {saved} frames → {save_dir}")


def process_all(root_raw, root_out):
    for label in ["real", "fake"]:
        raw_dir = os.path.join(root_raw, label)
        out_dir = os.path.join(root_out, label)
        os.makedirs(out_dir, exist_ok=True)

        for vid in os.listdir(raw_dir):
            if not vid.endswith(".mp4"):
                continue

            video_path = os.path.join(raw_dir, vid)
            vid_name = vid.split(".")[0]

            save_dir = os.path.join(out_dir, vid_name)
            extract_frames(video_path, save_dir)


if __name__ == "__main__":
    raw = "data/raw"
    out = "data/processed/train"
    process_all(raw, out)
