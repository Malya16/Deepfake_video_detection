# model/evaluate.py
import sys, os
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import confusion_matrix
from dataset.seq_dataset import VideoFrameSequenceDataset
from model.model import DeepfakeModel

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Transform
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# Dataset & Loader
test_dataset = VideoFrameSequenceDataset(
    "data/processed_cropped/test",
    seq_len=16,
    transform=transform
)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# Load Model
model = DeepfakeModel().to(device)
model.load_state_dict(torch.load("results/model_epoch10.pth", map_location=device))
model.eval()

all_labels = []
all_preds = []

print("\n=== SAMPLE-WISE PREDICTIONS ===\n")

with torch.no_grad():
    for i, (seq, label) in enumerate(test_loader):

        seq = seq.to(device)
        label = label.to(device)

        logits = model(seq).flatten()
        prob = torch.sigmoid(logits).item()
        pred = 1 if prob >= 0.5 else 0

        all_labels.append(label.item())
        all_preds.append(pred)

        # Extract folder (video) name
        frame_path = test_dataset.samples[i][0][0]
        video_folder = os.path.basename(os.path.dirname(frame_path))

        print(f"Sample {i+1}: Video={video_folder} | Actual={label.item()} | Pred={pred} | Score={prob:.4f}")

        # Show 2 frames
        seq_cpu = seq[0].cpu()
        for f_idx in range(min(2, seq_cpu.shape[0])):
            frame = seq_cpu[f_idx].permute(1,2,0).numpy()

            frame = np.clip(
                frame * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406]),
                0, 1
            )

            plt.imshow(frame)
            plt.title(f"Video {i+1} - Frame {f_idx+1}")
            plt.axis("off")
            plt.show()

# Accuracy
correct = sum([1 if p == t else 0 for p, t in zip(all_preds, all_labels)])
accuracy = correct / len(all_labels)

print(f"\nFinal Accuracy: {accuracy*100:.2f}%  ({correct}/{len(all_labels)})")

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
print("\nConfusion Matrix:")
print(cm)
