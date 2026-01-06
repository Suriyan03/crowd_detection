import os
import cv2
import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter
import glob
from tqdm import tqdm

# --- Configuration ---
# UPDATED to match your paths
ROOT_DATA_DIR = './ShanghaiTech' 
PART_A_TRAIN = os.path.join(ROOT_DATA_DIR, 'part_A', 'train_data')
PART_A_TEST = os.path.join(ROOT_DATA_DIR, 'part_A', 'test_data')
PART_B_TRAIN = os.path.join(ROOT_DATA_DIR, 'part_B', 'train_data')
PART_B_TEST = os.path.join(ROOT_DATA_DIR, 'part_B', 'test_data')
# --- End Configuration ---

def create_density_map(image, points):
    """
    Generates a density map from an image and head locations.
    """
    h, w = image.shape[:2]
    density_map = np.zeros((h, w), dtype=np.float32)
    
    if len(points) == 0:
        return density_map

    for x, y in points:
        x, y = int(x), int(y)
        if 0 <= y < h and 0 <= x < w:
            density_map[y, x] = 1.0
            
    density_map = gaussian_filter(density_map, sigma=15)
    
    return density_map

def process_dataset(data_path):
    """
    Processes a single dataset part (e.g., Part_A_Train).
    """
    image_dir = os.path.join(data_path, 'images')
    # UPDATED to use 'ground_truth' (with underscore)
    gt_dir = os.path.join(data_path, 'ground_truth') 
    
    # Create a new folder to store our .npy density maps
    density_map_dir = os.path.join(data_path, 'density_maps_npy')
    os.makedirs(density_map_dir, exist_ok=True)
    
    image_files = glob.glob(os.path.join(image_dir, '*.jpg'))
    
    print(f"Processing {len(image_files)} images in {data_path}...")
    
    for img_path in tqdm(image_files):
        try:
            # Load the .mat ground truth file
            base_name = os.path.basename(img_path).replace('.jpg', '')
            gt_path = os.path.join(gt_dir, f'GT_{base_name}.mat')
            mat = sio.loadmat(gt_path)
            
            # Load the image to get its shape
            image = cv2.imread(img_path)
            h, w = image.shape[:2]

            # Get head locations from .mat file
            points = mat['image_info'][0][0][0][0][0]
            
            # Create the density map
            density_map = create_density_map(image, points)
            
            # Define path to save the .npy file
            npy_path = os.path.join(density_map_dir, f'{base_name}.npy')
            
            # Save the map
            np.save(npy_path, density_map)
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

if __name__ == "__main__":
    datasets_to_process = [PART_A_TRAIN, PART_A_TEST, PART_B_TRAIN, PART_B_TEST]
    for dset in datasets_to_process:
        # Check if the path exists before processing
        if os.path.exists(dset):
            process_dataset(dset)
        else:
            print(f"Warning: Path does not exist, skipping: {dset}")
            
    print("--- Data Pre-processing COMPLETE ---")