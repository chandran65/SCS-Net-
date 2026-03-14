"""
predict.py — Run inference with best_scsnet_chexpert.pt (SCSNet, CheXpert 14-class)

Architecture reverse-engineered from checkpoint keys/shapes:
  features.0  : SharpCosSim2d(3→32,  3×3, padding=1)
  features.3  : SharpCosSim2d(32→16, 3×3, padding=1)
  MaxPool2d(2) between features.3 and features.6 (implicit, deduced from spatial dims)
  features.6  : SharpCosSim2d(16→16, 3×3, padding=1)
  No BatchNorm layers in features block.
  classifier:
      Flatten → Linear(12544→512) → ReLU → Dropout
                → Linear(512→256) → ReLU → Dropout
                → Linear(256→14)

Usage:
    python predict.py <image_path> [image_path2 ...]

Example:
    python predict.py chest_xray.jpg
    python predict.py imgs/img1.jpg imgs/img2.jpg
"""

import sys
import os
import argparse
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

# ─────────────────────────────────────────────
# 0. Constants
# ─────────────────────────────────────────────
CHEXPERT14 = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
]

BEST_THRESHOLDS = {
    "No Finding": 0.70, "Enlarged Cardiomediastinum": 0.50,
    "Cardiomegaly": 0.70, "Lung Opacity": 0.35, "Lung Lesion": 0.60,
    "Edema": 0.55, "Consolidation": 0.60, "Pneumonia": 0.45,
    "Atelectasis": 0.55, "Pneumothorax": 0.75, "Pleural Effusion": 0.45,
    "Pleural Other": 0.45, "Fracture": 0.45, "Support Devices": 0.40,
}

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]
IMG_SIZE = 224

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_scsnet_chexpert.pt")


# ─────────────────────────────────────────────
# 1. Architecture (matched exactly to checkpoint)
# ─────────────────────────────────────────────
class SharpCosSim2d(nn.Module):
    """
    Sharp Cosine Similarity 2D convolution layer.
    Learnable per-channel sharpness (p) and soft-normalisation (q).
    """
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=0, p_init=0.7, q_init=1.0,
                 p_scale=5.0, q_scale=0.3, eps=1e-6):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size  = kernel_size
        self.stride       = stride
        self.padding      = padding
        self.eps          = eps
        self.p_scale      = p_scale
        self.q_scale      = q_scale
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.p = nn.Parameter(torch.full((out_channels,), p_init * p_scale))
        self.q = nn.Parameter(torch.tensor(q_init * q_scale))

    def forward(self, x):
        B  = x.size(0)
        xu = F.unfold(x, self.kernel_size,
                      stride=self.stride, padding=self.padding).transpose(1, 2)
        w  = self.weight.view(self.out_channels, -1)
        p  = torch.exp(self.p.clamp(-10, 10) / self.p_scale)
        q  = torch.exp(-self.q.clamp(-10, 10) / self.q_scale)
        xn = xu / (xu.norm(dim=2, keepdim=True) + q + self.eps)
        wn = w  / (w.norm(dim=1,  keepdim=True) + self.eps)
        cs = torch.matmul(xn, wn.t())
        out = cs.sign() * torch.pow(cs.abs().clamp(self.eps), p.view(1, 1, -1))
        oh = (x.size(2) + 2 * self.padding - self.kernel_size) // self.stride + 1
        ow = (x.size(3) + 2 * self.padding - self.kernel_size) // self.stride + 1
        return out.transpose(1, 2).view(B, self.out_channels, oh, ow)


class SCSNet(nn.Module):
    """
    Exact architecture stored in best_scsnet_chexpert.pt.

    Input:  (B, 3, 224, 224)

    features:
        [0] SharpCosSim2d(3→32,  3×3, padding=1)   → (B, 32, 224, 224)
        [1] ReLU
        [2] MaxPool2d(2)                             → (B, 32, 112, 112)
        [3] SharpCosSim2d(32→16, 3×3, padding=1)    → (B, 16, 112, 112)
        [4] ReLU
        [5] MaxPool2d(2)                             → (B, 16,  56,  56)
        [6] SharpCosSim2d(16→16, 3×3, padding=1)    → (B, 16,  56,  56)
        [7] ReLU
        [8] MaxPool2d(2)                             → (B, 16,  28,  28)

    classifier:
        [0] Flatten                                  → (B, 16*28*28=12544)
        [1] Linear(12544→512)
        [2] ReLU
        [3] Dropout
        [4] Linear(512→256)
        [5] ReLU
        [6] Dropout
        [7] Linear(256→14)
    """
    def __init__(self, num_classes=14, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            SharpCosSim2d(3,  32, kernel_size=3, padding=1),   # idx 0
            nn.ReLU(),                                          # idx 1
            nn.MaxPool2d(2),                                    # idx 2
            SharpCosSim2d(32, 16, kernel_size=3, padding=1),   # idx 3
            nn.ReLU(),                                          # idx 4
            nn.MaxPool2d(2),                                    # idx 5
            SharpCosSim2d(16, 16, kernel_size=3, padding=1),   # idx 6
            nn.ReLU(),                                          # idx 7
            nn.MaxPool2d(2),                                    # idx 8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                                       # idx 0
            nn.Linear(12544, 512),                             # idx 1  (16*28*28=12544)
            nn.ReLU(),                                          # idx 2
            nn.Dropout(dropout),                               # idx 3
            nn.Linear(512, 256),                               # idx 4
            nn.ReLU(),                                          # idx 5
            nn.Dropout(dropout),                               # idx 6
            nn.Linear(256, num_classes),                       # idx 7
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ─────────────────────────────────────────────
# 2. Helpers
# ─────────────────────────────────────────────
def load_model(model_path: str, device: torch.device) -> SCSNet:
    model = SCSNet(num_classes=14)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def preprocess(image_path: str) -> torch.Tensor:
    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMG_MEAN, IMG_STD),
    ])
    img = Image.open(image_path).convert("RGB")
    return tfm(img).unsqueeze(0)   # → [1, 3, 224, 224]


def predict(model: SCSNet, tensor: torch.Tensor, device: torch.device) -> np.ndarray:
    tensor = tensor.to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.sigmoid(logits).cpu().numpy()[0]   # → (14,)
    return probs


def format_results(probs: np.ndarray,
                   labels=CHEXPERT14,
                   thresholds=BEST_THRESHOLDS) -> str:
    lines = [
        f"{'Pathology':<35} {'Prob':>6}  {'Result':>6}  {'Threshold':>9}",
        "─" * 62,
    ]
    for name, prob in zip(labels, probs):
        thr  = thresholds.get(name, 0.5)
        flag = "✅ YES" if prob >= thr else "  no  "
        lines.append(f"{name:<35} {prob:>6.3f}  {flag}  (thr={thr:.2f})")
    return "\n".join(lines)


# ─────────────────────────────────────────────
# 3. Main
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="SCSNet CheXpert inference — predict pathologies from chest X-ray images."
    )
    parser.add_argument(
        "images", nargs="+", metavar="IMAGE",
        help="Path(s) to chest X-ray image file(s) (.jpg, .png, .jpeg, ...)",
    )
    parser.add_argument(
        "--model", default=MODEL_PATH, metavar="MODEL_PATH",
        help=f"Path to model weights .pt file (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--device", default=None,
        help="Device override: 'cpu', 'cuda', 'mps' (auto-detected if not set)",
    )
    args = parser.parse_args()

    # ── Device selection ──
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device       : {device}")

    # ── Load model ──
    if not os.path.exists(args.model):
        print(f"ERROR: Model file not found: {args.model}", file=sys.stderr)
        sys.exit(1)
    print(f"Model        : {args.model}")
    model = load_model(args.model, device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters   : {total_params:,}")
    print()

    # ── Inference loop ──
    for img_path in args.images:
        print(f"{'═' * 64}")
        print(f"Image: {img_path}")
        if not os.path.exists(img_path):
            print("  ⚠️  File not found, skipping.")
            continue
        try:
            tensor = preprocess(img_path)
            probs  = predict(model, tensor, device)
            print(format_results(probs))
        except Exception as exc:
            print(f"  ⚠️  Error: {exc}")
        print()


if __name__ == "__main__":
    main()
