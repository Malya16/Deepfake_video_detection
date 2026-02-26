# model/train.py
import sys, os
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset.seq_dataset import VideoFrameSequenceDataset
from model.model import DeepfakeModel
from tqdm import tqdm


def train(train_loader, model, criterion, optimizer, device):
    model.train()
    total_loss = 0

    for seq, label in tqdm(train_loader):

        seq = seq.to(device)                 # [B, T, C, H, W]
        label = label.float().to(device)      # [B]

        optimizer.zero_grad()

        output = model(seq).flatten()         # raw logits
        loss = criterion(output, label)       # BCEWithLogitsLoss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)



def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # Dataset directory
    train_dir = "data/processed_cropped/train"

    # Transform for frames
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    train_dataset = VideoFrameSequenceDataset(
        train_dir,
        seq_len=16,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0
    )

    # Model + Optimizer + Loss
    model = DeepfakeModel().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    criterion = nn.BCEWithLogitsLoss()

    os.makedirs("results", exist_ok=True)

    # Training loop
    for epoch in range(10):
        loss = train(train_loader, model, criterion, optimizer, device)
        print(f"Epoch {epoch+1}: Loss = {loss:.4f}")

        # Save model
        torch.save(model.state_dict(), f"results/model_epoch{epoch+1}.pth")


if __name__ == "__main__":
    main()
