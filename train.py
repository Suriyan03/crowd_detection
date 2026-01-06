import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import glob
from tqdm import tqdm
import cv2
# --- Configuration ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DATA_ROOT = './ShanghaiTech' # UPDATED
TRAIN_PART = 'part_B' # UPDATED (or 'part_A' if you want)
LEARNING_RATE = 1e-5
BATCH_SIZE = 2       
NUM_EPOCHS = 300 # This is your setting
# --- End Configuration ---

class ShanghaiTechDataset(Dataset):
    """
    Custom PyTorch Dataset for loading ShanghaiTech data.
    This assumes you have run preprocess.py first.
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # Find all image files
        self.image_paths = glob.glob(os.path.join(self.root_dir, 'images', '*.jpg'))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Load corresponding density map
        base_name = os.path.basename(img_path).replace('.jpg', '')
        npy_path = os.path.join(self.root_dir, 'density_maps_npy', f'{base_name}.npy')
        density_map = np.load(npy_path).astype(np.float32)
        
        # The model output will be 1/8th size, so we downsample the density map
        # and scale the values to preserve the count.
        h, w = density_map.shape
        density_map = cv2.resize(density_map, (w // 8, h // 8), interpolation=cv2.INTER_LINEAR)
        density_map *= 64  # (8 * 8)
        
        # Convert density map to tensor
        density_map = torch.from_numpy(density_map).unsqueeze(0) # Add channel dim

        # Apply transforms to image
        if self.transform:
            image = self.transform(image)
            
        return image, density_map

class CrowdCounter(nn.Module):
    """
    Simple crowd counting model based on VGG16.
    This uses the first 10 conv layers of a pre-trained VGG16 as a feature extractor.
    """
    def __init__(self):
        super(CrowdCounter, self).__init__()
        # Load pre-trained VGG16 features
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        self.features = vgg.features[:23] # Use first 10 conv layers
        
        # Define the regression head
        self.reg_head = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1) # Output 1-channel density map
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.reg_head(x)
        return x

# --- Main Training ---
if __name__ == "__main__":
    print(f"--- Starting training on {DEVICE} ---")
    
    # 1. Define Transforms
    # Images must be normalized as VGG16 expects
    image_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    # 2. Create Datasets and DataLoaders
    train_data_path = os.path.join(DATA_ROOT, TRAIN_PART, 'train_data')
    
    # Use num_workers and pin_memory for FASTER data loading
    train_dataset = ShanghaiTechDataset(train_data_path, transform=image_transform)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=4, # Use multiple CPU cores to load data
        pin_memory=True # Speeds up CPU-to-GPU data transfer
    )
    
    # 3. Initialize Model, Loss, and Optimizer
    model = CrowdCounter().to(DEVICE)
    criterion = nn.MSELoss(reduction='sum') # MSE is standard for density maps
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    for epoch in range(NUM_EPOCHS):
        model.train() # Set model to training mode
        epoch_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        
        for images, density_maps in progress_bar:
            # Move data to GPU
            images = images.to(DEVICE)
            density_maps = density_maps.to(DEVICE)
            
            # --- Forward pass ---
            outputs = model(images)
            loss = criterion(outputs, density_maps)
            
            # --- Backward pass and optimization ---
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.2f}'})
        
        print(f"Epoch {epoch+1} Complete: Avg Loss: {epoch_loss / len(train_loader):.2f}")
        
        # (Optional) Save a model checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f'model_epoch_{epoch+1}.pth')
            print(f"Saved model checkpoint at epoch {epoch+1}")

    print("--- Training COMPLETE ---")