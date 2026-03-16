import torch
from dataset_loader import DeepfakeDataset
from model import HybridModel
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

val_dataset = DeepfakeDataset("frames/val")
val_loader = DataLoader(val_dataset, batch_size=4)

model = HybridModel().to(device)
model.load_state_dict(torch.load("models/deepfake_model.pth"))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for frames, labels in val_loader:
        frames = frames.to(device)
        outputs = model(frames).squeeze()
        preds = (outputs > 0.5).int().cpu()

        all_preds.extend(preds)
        all_labels.extend(labels)

print(classification_report(all_labels, all_preds))