import torch
import cv2
from torchvision import transforms
from PIL import Image
import numpy as np
import os

from model import HybridAdvancedModel
from forensic_analysis import (
    frequency_score,
    boundary_score,
    temporal_score,
    mouth_score
)
from gradcam import GradCAM


# ==========================================================
# DEVICE + MODEL LOAD
# ==========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = HybridAdvancedModel().to(device)
model.load_state_dict(torch.load("models/best_model.pth", map_location=device))
model.eval()

gradcam = GradCAM(model)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

os.makedirs("static", exist_ok=True)


# ==========================================================
# PREDICT FUNCTION
# ==========================================================
def predict_video(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return {"error": "Cannot open video file"}

    frames_tensor = []
    original_frames = []
    prev_frame = None

    freq_scores = []
    boundary_scores = []
    temporal_scores = []
    mouth_scores = []

    count = 0

    # ----------------------------
    # FRAME EXTRACTION
    # ----------------------------
    while count < 10:
        ret, frame = cap.read()
        if not ret:
            break

        original_frames.append(frame.copy())

        # MODEL INPUT
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img = transform(img)
        frames_tensor.append(img)

        # FORENSIC SCORES
        freq_scores.append(frequency_score(frame))
        boundary_scores.append(boundary_score(frame))
        mouth_scores.append(mouth_score(frame))

        if prev_frame is not None:
            temporal_scores.append(temporal_score(prev_frame, frame))

        prev_frame = frame
        count += 1

    cap.release()

    if len(frames_tensor) == 0:
        return {"error": "No frames extracted"}

    # Pad if less than 10 frames
    while len(frames_tensor) < 10:
        frames_tensor.append(frames_tensor[-1])

    frames_tensor = torch.stack(frames_tensor).unsqueeze(0).to(device)

    # ==========================================================
    # MODEL PREDICTION
    # ==========================================================
    output = model(frames_tensor)
    confidence = output.item()  # already sigmoid applied in model

    threshold = 0.60

    if confidence > threshold:
        label = "FAKE"
        final_conf = confidence * 100
    else:
        label = "REAL"
        final_conf = (1 - confidence) * 100

    # ==========================================================
    # GRAD-CAM GENERATION
    # ==========================================================
    model.zero_grad()
    output.backward()

    heatmap = gradcam.generate(frames_tensor)

    # Safe normalization
    heatmap = heatmap.astype(np.float32)
    heatmap -= heatmap.min()
    heatmap /= (heatmap.max() + 1e-8)

    heatmap_img = (heatmap * 255).astype(np.uint8)

    if len(heatmap_img.shape) == 3:
        heatmap_img = heatmap_img[:, :, 0]

    heatmap_img = cv2.applyColorMap(heatmap_img, cv2.COLORMAP_JET)

    original = cv2.resize(original_frames[0], (224,224))
    superimposed = cv2.addWeighted(original, 0.6, heatmap_img, 0.4, 0)

    heatmap_path = "static/heatmap.jpg"
    cv2.imwrite(heatmap_path, superimposed)

    # ==========================================================
    # FORENSIC AVERAGES
    # ==========================================================
    avg_freq = float(np.mean(freq_scores)) if freq_scores else 0
    avg_boundary = float(np.mean(boundary_scores)) if boundary_scores else 0
    avg_temporal = float(np.mean(temporal_scores)) if temporal_scores else 0
    avg_mouth = float(np.mean(mouth_scores)) if mouth_scores else 0

    # ==========================================================
    # SMART FAKE TYPE DETECTION
    # ==========================================================
    fake_type = "NONE"

    if label == "FAKE":

        scores = {
            "LIP_SYNC_MANIPULATION": avg_mouth,
            "FACE_SWAP_MANIPULATION": avg_boundary,
            "GAN_GENERATED_FAKE": avg_freq
        }

        fake_type = max(scores, key=scores.get)

        # If very weak forensic evidence
        if scores[fake_type] < 0.15:
            fake_type = "LOW_FORENSIC_EVIDENCE"

    # ==========================================================
    # RISK LEVEL
    # ==========================================================
    if confidence > 0.8:
        risk = "HIGH"
    elif confidence > threshold:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    # ==========================================================
    return {
        "prediction": label,
        "confidence": round(final_conf, 2),
        "risk": risk,
        "fake_type": fake_type,
        "frequency_score": round(avg_freq, 3),
        "boundary_score": round(avg_boundary, 3),
        "temporal_score": round(avg_temporal, 3),
        "mouth_score": round(avg_mouth, 3),
        "heatmap_path": heatmap_path
    }


# ==========================================================
if __name__ == "__main__":
    result = predict_video(r"C:\Users\Malya\OneDrive\Desktop\deep\dataset\val\real\ahqqqilsxt.mp4")

    print("\n--- FORENSIC REPORT ---")
    for k, v in result.items():
        print(f"{k}: {v}")