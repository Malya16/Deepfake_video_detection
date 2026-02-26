# preprocessing/face_crop.py
import os
from PIL import Image
from facenet_pytorch import MTCNN
import torch
from torchvision import transforms

# --- Paths ---
input_dir = "data/processed/train"  # raw frames/videos
output_dir = "data/processed_cropped/train"  # folder to save cropped faces
os.makedirs(output_dir, exist_ok=True)

# --- Initialize MTCNN ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
mtcnn = MTCNN(keep_all=True, device=device)

# --- Parameters ---
MIN_FACE_SIZE = 40           # minimum width/height of face box
CONFIDENCE_THRESHOLD = 0.90  # minimum detection confidence

# --- Loop over each class ---
for label in ["real", "fake"]:
    class_input = os.path.join(input_dir, label)
    class_output = os.path.join(output_dir, label)
    os.makedirs(class_output, exist_ok=True)

    if not os.path.isdir(class_input):
        print(f"[SKIP] Missing class folder: {class_input}")
        continue

    for video in os.listdir(class_input):
        video_input = os.path.join(class_input, video)
        if not os.path.isdir(video_input):
            print(f"[SKIP] Missing video folder: {video_input}")
            continue

        video_output = os.path.join(class_output, video)
        os.makedirs(video_output, exist_ok=True)

        for idx, frame_file in enumerate(sorted(os.listdir(video_input))):
            frame_path = os.path.join(video_input, frame_file)
            try:
                img = Image.open(frame_path).convert('RGB')
            except:
                continue

            # Detect faces with probabilities
            boxes, probs = mtcnn.detect(img)
            if boxes is None:
                continue  # skip frames with no detection

            # Filter faces by confidence and size
            for i, box in enumerate(boxes):
                if probs[i] < CONFIDENCE_THRESHOLD:
                    continue  # skip low confidence

                x1, y1, x2, y2 = [int(coord) for coord in box]
                w, h = x2 - x1, y2 - y1
                if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
                    continue  # skip tiny boxes

                face_crop = img.crop((x1, y1, x2, y2))
                face_crop = face_crop.resize((224, 224))

                save_path = os.path.join(video_output, f"{idx:04d}_{i}.jpg")
                face_crop.save(save_path)

        print(f"[OK] Faces saved in: {video_output}")
