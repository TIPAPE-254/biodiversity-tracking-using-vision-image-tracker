"""
Download herbivore images from iNaturalist CSV dataset
"""
import os
import pandas as pd
import requests
from urllib.parse import urlparse
from tqdm import tqdm
import time

# Configuration
CSV_PATH = "/home/elvis/Desktop/dataset/observations-691925.csv"
OUTPUT_DIR = "dataset"
MAX_IMAGES_PER_CLASS = 50  # Limit to avoid long download times

# Class mapping - map common names to folder names
CLASS_MAPPING = {
    'Cape Buffalo': 'buffalo',
    'Plains Zebra': 'zebra',
    'Grant\'s Zebra': 'zebra',
    'Grévy\'s Zebra': 'zebra',
    'Thomson\'s Gazelle': 'gazelle',
    'Bright\'s Gazelle': 'gazelle',
    'Southern Grant\'s Gazelle': 'gazelle',
    'Eastern White-bearded Wildebeest': 'wildebeest',
    'Western White-bearded Wildebeest': 'wildebeest',
    'Common Wildebeest': 'wildebeest',
    'East African Eland': 'eland',
    'Common Eland': 'eland',
}

def download_image(url, save_path, max_retries=3):
    """Download a single image with retry logic"""
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                with open(save_path, 'wb') as f:
                    f.write(response.content)
                return True
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)
            else:
                print(f"Failed to download {url}: {e}")
    return False

def main():
    print("Loading CSV data...")
    df = pd.read_csv(CSV_PATH)
    
    # Filter for our target classes
    target_classes = list(CLASS_MAPPING.keys())
    df_filtered = df[df['common_name'].isin(target_classes)]
    
    print(f"Found {len(df_filtered)} total observations for target classes")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Group by class and download
    downloaded_count = {}
    
    for common_name, folder_name in CLASS_MAPPING.items():
        class_df = df_filtered[df_filtered['common_name'] == common_name]
        
        # Create class folder
        class_dir = os.path.join(OUTPUT_DIR, folder_name)
        os.makedirs(class_dir, exist_ok=True)
        
        print(f"\nDownloading {common_name} ({len(class_df)} images)...")
        
        count = 0
        for idx, row in tqdm(class_df.iterrows(), total=len(class_df), desc=common_name):
            if count >= MAX_IMAGES_PER_CLASS:
                break
                
            image_url = row.get('image_url')
            if pd.isna(image_url):
                continue
                
            # Generate filename
            obs_id = row['id']
            ext = os.path.splitext(urlparse(image_url).path)[1]
            if not ext:
                ext = '.jpg'
            filename = f"{common_name.replace(' ', '_')}_{obs_id}{ext}"
            filepath = os.path.join(class_dir, filename)
            
            # Skip if already exists
            if os.path.exists(filepath):
                count += 1
                continue
                
            # Download
            if download_image(image_url, filepath):
                count += 1
                # Small delay to be nice to the server
                time.sleep(0.1)
        
        downloaded_count[folder_name] = count
        print(f"  Downloaded {count} images to {class_dir}")
    
    # Summary
    print("\n" + "="*50)
    print("Download Summary:")
    print("="*50)
    total = 0
    for class_name, count in downloaded_count.items():
        print(f"  {class_name}: {count} images")
        total += count
    print(f"  Total: {total} images")
    print(f"\nDataset saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
