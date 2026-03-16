import torch
import torch.nn as nn
import timm

class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        context = torch.sum(weights * x, dim=1)
        return context


class HybridAdvancedModel(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()

        # Spatial branch
        self.cnn_spatial = timm.create_model("efficientnet_b0", pretrained=True)
        self.cnn_spatial.classifier = nn.Identity()

        # Frequency branch
        self.cnn_freq = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )

        self.gru = nn.GRU(
            input_size=1280 + 32,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.attention = AttentionLayer(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        B, T, C, H, W = x.size()
        x = x.view(B*T, C, H, W)

        spatial = self.cnn_spatial(x)

        fft_images = torch.fft.fft2(x)
        fft_images = torch.abs(fft_images)
        freq = self.cnn_freq(fft_images).view(B*T, -1)

        combined = torch.cat([spatial, freq], dim=1)
        combined = combined.view(B, T, -1)

        gru_out, _ = self.gru(combined)

        attn_out = self.attention(gru_out)

        output = self.classifier(attn_out)

        return output