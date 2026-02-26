# model/model.py
import torch
import torch.nn as nn
import torchvision.models as models

class CNNBackbone(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1280, out_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.act(self.fc(x))
        return x

class DeepfakeModel(nn.Module):
    def __init__(self, feat_dim=256, hidden_dim=256, seq_len=16):
        super().__init__()
        self.cnn = CNNBackbone(out_dim=feat_dim)

        # GRU for sequence learning
        self.gru = nn.GRU(feat_dim, hidden_dim, batch_first=True)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # Final classifier
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        B, S, C, H, W = x.shape
        x = x.view(B*S, C, H, W)
        features = self.cnn(x)
        features = features.view(B, S, -1)

        out, _ = self.gru(features)
        out = self.transformer(out)
        out = out.mean(dim=1)

        return self.fc(out)
