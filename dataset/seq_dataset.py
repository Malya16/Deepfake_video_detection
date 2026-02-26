# dataset/seq_dataset.py
import os
import random
import cv2
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class VideoFrameSequenceDataset(Dataset):
    def __init__(self, root_dir, seq_len=16, transform=None):
        """
        root_dir/
            real/
                video1/
                    frame_00001.jpg
            fake/
                video2/
                    frame_00001.jpg
        """
        self.seq_len = seq_len
        self.transform = transform
        self.samples = []

        # Load all frame directories
        for label_name, label_value in [('real', 0), ('fake', 1)]:
            label_path = os.path.join(root_dir, label_name)
            if not os.path.exists(label_path):
                continue

            for video_folder in os.listdir(label_path):
                video_path = os.path.join(label_path, video_folder)

                if not os.path.isdir(video_path):
                    continue

                frames = sorted([
                    os.path.join(video_path, f)
                    for f in os.listdir(video_path)
                    if f.endswith('.jpg')
                ])

                # Only use sequences with enough frames
                if len(frames) >= seq_len:
                    self.samples.append((frames, label_value))

        print(f"[INFO] Loaded {len(self.samples)} samples from {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame_paths, label = self.samples[idx]

        # Random start index
        start = random.randint(0, len(frame_paths) - self.seq_len)
        selected = frame_paths[start:start + self.seq_len]

        frames_tensor = []

        for path in selected:
            img = cv2.imread(path)

            # safety check
            if img is None:
                # Create a blank fallback image to avoid crash
                img = np.zeros((224,224,3), dtype=np.uint8)

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Convert NumPy → PIL
            img = Image.fromarray(img)

            if self.transform:
                img = self.transform(img)
            else:
                # Default simple tensor conversion
                img = torch.from_numpy(np.array(img)).permute(2, 0, 1) / 255.0

            frames_tensor.append(img)

        # Final tensor shape → [seq_len, C, H, W]
        seq_tensor = torch.stack(frames_tensor)

        return seq_tensor, torch.tensor(label, dtype=torch.long)
