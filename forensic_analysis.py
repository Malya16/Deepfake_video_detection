import cv2
import numpy as np

# -------------------------------
# Frequency Artifact Score
# -------------------------------
def frequency_score(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fshift) + 1)

    score = np.mean(magnitude) / 255
    return min(score, 1.0)


# -------------------------------
# Face Boundary Artifact Score
# -------------------------------
def boundary_score(frame):
    edges = cv2.Canny(frame, 100, 200)
    score = np.mean(edges) / 255
    return min(score, 1.0)


# -------------------------------
# Temporal Instability Score
# -------------------------------
def temporal_score(prev_frame, curr_frame):
    diff = cv2.absdiff(prev_frame, curr_frame)
    score = np.mean(diff) / 255
    return min(score, 1.0)


# -------------------------------
# Mouth Region Instability
# -------------------------------
def mouth_score(frame):
    h, w, _ = frame.shape
    mouth_region = frame[int(h*0.6):int(h*0.85), int(w*0.3):int(w*0.7)]
    score = np.var(mouth_region) / 10000
    return min(score, 1.0)