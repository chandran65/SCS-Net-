import streamlit as st
import torch
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import os
import pandas as pd

# Define the model architecture exactly as inferred
class SharpCosSim2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=0, p_init=0.7, q_init=1.0,
                 p_scale=5.0, q_scale=0.3, eps=1e-6):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.eps = eps
        self.p_scale = p_scale
        self.q_scale = q_scale
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.p = nn.Parameter(torch.full((out_channels,), p_init * p_scale))
        self.q = nn.Parameter(torch.tensor(q_init * q_scale))

    def forward(self, x):
        B = x.size(0)
        xu = F.unfold(x, self.kernel_size,
                      stride=self.stride, padding=self.padding).transpose(1, 2)
        w = self.weight.view(self.out_channels, -1)
        p = torch.exp(self.p.clamp(-10, 10) / self.p_scale)
        q = torch.exp(-self.q.clamp(-10, 10) / self.q_scale)
        xn = xu / (xu.norm(dim=2, keepdim=True) + q + self.eps)
        wn = w / (w.norm(dim=1, keepdim=True) + self.eps)
        cs = torch.matmul(xn, wn.t())
        out = cs.sign() * torch.pow(cs.abs().clamp(self.eps), p.view(1, 1, -1))
        oh = (x.size(2) + 2 * self.padding - self.kernel_size) // self.stride + 1
        ow = (x.size(3) + 2 * self.padding - self.kernel_size) // self.stride + 1
        return out.transpose(1, 2).view(B, self.out_channels, oh, ow)

class SCSNet(nn.Module):
    def __init__(self, num_classes=14, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            SharpCosSim2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            SharpCosSim2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            SharpCosSim2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(12544, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# Model configuration
CHEXPERT14 = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"
]

BEST_THRESHOLDS = {
    "No Finding": 0.70, "Enlarged Cardiomediastinum": 0.50,
    "Cardiomegaly": 0.70, "Lung Opacity": 0.35, "Lung Lesion": 0.60,
    "Edema": 0.55, "Consolidation": 0.60, "Pneumonia": 0.45,
    "Atelectasis": 0.55, "Pneumothorax": 0.75, "Pleural Effusion": 0.45,
    "Pleural Other": 0.45, "Fracture": 0.45, "Support Devices": 0.40,
}

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224

@st.cache_resource
def load_model():
    model_path = "best_scsnet_chexpert.pt"
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = SCSNet(num_classes=14)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, device

def preprocess_image(image):
    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMG_MEAN, IMG_STD),
    ])
    img = image.convert("RGB")
    return tfm(img).unsqueeze(0)

# --- Streamlit UI ---
st.set_page_config(page_title="CheXpert SCSNet", page_icon="🫁", layout="wide")

# Custom CSS for styling
st.markdown("""
    <style>
    .stApp {
        background-color: #f8f9fa;
    }
    .main-header {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        color: #2c3e50;
        text-align: center;
        padding-bottom: 2rem;
    }
    .findings-yes {
        color: #d35400;
        font-weight: bold;
        background-color: #fadbd8;
        padding: 4px 8px;
        border-radius: 4px;
        display: inline-block;
        margin-bottom: 4px;
    }
    .findings-no {
        color: #27ae60;
        font-weight: bold;
        background-color: #d5f5e3;
        padding: 4px 8px;
        border-radius: 4px;
        display: inline-block;
        margin-bottom: 4px;
    }
    .stat-box {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-bottom: 20px;
    }
    .stat-value {
        font-size: 24px;
        font-weight: bold;
        color: #2980b9;
    }
    .stat-label {
        font-size: 14px;
        color: #7f8c8d;
        text-transform: uppercase;
    }
    .stDataFrame {
         margin: 0 auto;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>🫁 SCS-Net Chest X-Ray Analysis</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #7f8c8d; font-size: 18px;'>Upload a chest X-ray image to detect 14 specific pathologies using the SCSNet model.</p>", unsafe_allow_html=True)

# Main layout
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📸 Upload Image")
    uploaded_file = st.file_uploader("Choose a Chest X-Ray image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded X-Ray", use_container_width=True)

with col2:
    if uploaded_file is not None:
        st.markdown("### 🔬 Analysis Results")
        
        with st.spinner("Analyzing image..."):
            try:
                model, device = load_model()
                tensor = preprocess_image(image).to(device)
                
                with torch.no_grad():
                    logits = model(tensor)
                    probs = torch.sigmoid(logits).cpu().numpy()[0]
                
                # Prepare data
                results = []
                positive_findings = []
                
                for name, prob in zip(CHEXPERT14, probs):
                    thr = BEST_THRESHOLDS.get(name, 0.5)
                    is_positive = prob >= thr
                    
                    if is_positive and name != "No Finding":
                        positive_findings.append(name)
                        
                    results.append({
                        "Pathology": name,
                        "Probability": float(prob),
                        "Threshold": float(thr),
                        "Finding": "Positive" if is_positive else "Negative"
                    })
                
                df = pd.DataFrame(results)
                
                # Check for "No Finding" specifically
                no_finding_prob = probs[0]
                no_finding_thr = BEST_THRESHOLDS["No Finding"]
                
                # High-level Summary
                st.markdown("<div class='stat-box'>", unsafe_allow_html=True)
                if len(positive_findings) == 0 and no_finding_prob >= no_finding_thr:
                    st.markdown("<div class='stat-value' style='color:#27ae60;'>N/A</div>", unsafe_allow_html=True)
                    st.markdown("<div class='stat-label'>No Abnormalities Detected</div>", unsafe_allow_html=True)
                elif len(positive_findings) > 0:
                    st.markdown(f"<div class='stat-value' style='color:#e74c3c;'>{len(positive_findings)}</div>", unsafe_allow_html=True)
                    st.markdown("<div class='stat-label'>Potential Abnormalities Detected</div>", unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    st.markdown("#### Key Findings:")
                    for finding in positive_findings:
                        st.markdown(f"<span class='findings-yes'>⚠️ {finding}</span>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='stat-value' style='color:#f39c12;'>Indeterminate</div>", unsafe_allow_html=True)
                    st.markdown("<div class='stat-label'>Please review detailed probabilities</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
                # Detailed Table
                st.markdown("#### Detailed Probability Breakdown")
                
                def highlight_status(row):
                    if row['Finding'] == 'Positive':
                        if row['Pathology'] == 'No Finding':
                            return ['background-color: #d5f5e3; color: #27ae60; font-weight: bold'] * len(row)
                        return ['background-color: #fadbd8; color: #c0392b; font-weight: bold'] * len(row)
                    return [''] * len(row)

                styled_df = df.style.apply(highlight_status, axis=1).format({
                    'Probability': '{:.1%}',
                    'Threshold': '{:.1%}'
                })
                
                st.dataframe(styled_df, use_container_width=True, hide_index=True)
                
            except Exception as e:
                st.error(f"Error during analysis: {str(e)}")
    else:
        st.info("Plese upload an image using the panel on the left to see the analysis results.")
