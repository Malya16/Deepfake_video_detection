import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class DeepfakeDataset(Dataset):
    def __init__(self, root_dir, seq_len=10):
        self.root_dir = root_dir
        self.seq_len = seq_len
        self.samples = []

        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        for label, category in enumerate(["real", "fake"]):
            category_path = os.path.join(root_dir, category)
            for video in os.listdir(category_path):
                video_path = os.path.join(category_path, video)
                self.samples.append((video_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]

        frames = sorted(os.listdir(video_path))[:self.seq_len]
        images = []

        for frame in frames:
            img = Image.open(os.path.join(video_path, frame)).convert("RGB")
            img = self.transform(img)
            images.append(img)

        while len(images) < self.seq_len:
            images.append(images[-1])

        frames_tensor = torch.stack(images)

        return frames_tensor, torch.tensor(label)