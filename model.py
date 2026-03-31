import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        # Load pre-trained ViT-B/16
        self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        # Strip the classification head
        self.vit.heads = nn.Identity()
        # Freeze the backbone
        for param in self.vit.parameters():
            param.requires_grad = False

    def forward(self, x):
        # Extract features (768-dim)
        return self.vit(x)

class ReconstructionNet(nn.Module):
    def __init__(self, input_dim=768):
        super(ReconstructionNet, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, input_dim)
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction

class OODDetector(nn.Module):
    def __init__(self):
        super(OODDetector, self).__init__()
        self.extractor = FeatureExtractor()
        self.reconstructor = ReconstructionNet()

    def forward(self, x):
        features = self.extractor(x)
        reconstructed = self.reconstructor(features)
        return features, reconstructed
