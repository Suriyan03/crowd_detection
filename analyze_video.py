import torch
import torch.nn as nn
from torchvision import models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import time

# --- Configuration ---
VIDEO_PATH = 'crowd1.mp4'  # Put your video filename here
CHECKPOINT_PATH = 'model_epoch_100.pth'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# --- End Configuration ---

# 1. Define the Model (Must match training)
class CrowdCounter(nn.Module):
    def __init__(self):
        super(CrowdCounter, self).__init__()
        vgg = models.vgg16(weights=None)
        self.features = vgg.features[:23]
        self.reg_head = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.reg_head(x)
        return x

# 2. Load Model
print(f"Loading model on {DEVICE}...")
model = CrowdCounter().to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
model.eval()

# 3. Define Transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 4. Open Video
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"Error: Could not open video {VIDEO_PATH}")
    exit()

print("Starting video analysis... Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Get frame dimensions
    h, w = frame.shape[:2]
    
    # --- PRE-PROCESS ---
    # Convert OpenCV (BGR) to PIL (RGB)
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # Apply transforms and add batch dimension
    img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

    # --- INFERENCE ---
    with torch.no_grad():
        output = model(img_tensor)

    # --- POST-PROCESS ---
    # Get density map from GPU
    density_map = output.cpu().squeeze().numpy()
    
    # Calculate total people count
    count = np.sum(density_map)

    # --- VISUALIZATION ---
    # 1. Resize density map to match original video frame size
    density_map = cv2.resize(density_map, (w, h))
    
    # 2. Normalize density map to 0-255 for visualization
    # We scale it up so the heatmap is visible
    density_map_norm = 255 * ((density_map - density_map.min()) / (density_map.max() - density_map.min() + 1e-5))
    density_map_norm = np.uint8(density_map_norm)
    
    # 3. Apply Color Map (Jet = Blue to Red)
    heatmap = cv2.applyColorMap(density_map_norm, cv2.COLORMAP_JET)
    
    # 4. Overlay Heatmap on Original Frame
    # alpha=0.6 (original), beta=0.4 (heatmap)
    overlay = cv2.addWeighted(frame, 0.6, heatmap, 0.4, 0)
    
    # 5. Draw Count Text
    text = f"Count: {int(count)}"
    cv2.rectangle(overlay, (0, 0), (250, 60), (0, 0, 0), -1) # Black background box
    cv2.putText(overlay, text, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)

    # Show result
    cv2.imshow('Crowd Counting Analysis', overlay)

    # Press 'q' to exit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()