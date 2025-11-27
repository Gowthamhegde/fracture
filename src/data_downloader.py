import os
import requests
import zipfile
import shutil
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import json

class FractureDataDownloader:
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.images_dir = self.data_dir / "images"
        self.images_dir.mkdir(exist_ok=True)
        
    def download_file(self, url, filename):
        """Download a file with progress bar"""
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(filename, 'wb') as file, tqdm(
                desc=filename.name,
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for chunk in response.iter_content(chunk_size=8192):
                    size = file.write(chunk)
                    bar.update(size)
                    
            return True
        except Exception as e:
            print(f"Error downloading {url}: {e}")
            return False
    
    def download_sample_fracture_dataset(self):
        """Download sample fracture detection dataset"""
        print("Setting up sample fracture detection dataset...")
        
        # Create sample dataset structure
        dataset_structure = {
            "fractured": [
                "ankle_fracture_001.jpg",
                "wrist_fracture_002.jpg", 
                "arm_fracture_003.jpg",
                "leg_fracture_004.jpg",
                "rib_fracture_005.jpg"
            ],
            "normal": [
                "normal_ankle_001.jpg",
                "normal_wrist_002.jpg",
                "normal_arm_003.jpg", 
                "normal_leg_004.jpg",
                "normal_rib_005.jpg"
            ]
        }
        
        # Create directories
        for category in dataset_structure.keys():
            category_dir = self.images_dir / category
            category_dir.mkdir(exist_ok=True)
        
        # Create sample metadata
        metadata = []
        for category, files in dataset_structure.items():
            for file in files:
                metadata.append({
                    "image_path": f"images/{category}/{file}",
                    "category": category,
                    "fracture_type": self._get_fracture_type(file),
                    "severity": self._get_severity(file),
                    "body_part": self._get_body_part(file)
                })
        
        # Save metadata
        df = pd.DataFrame(metadata)
        df.to_csv(self.data_dir / "metadata.csv", index=False)
        
        print(f"Dataset structure created at {self.data_dir}")
        print(f"Total images: {len(metadata)}")
        print(f"Categories: {list(dataset_structure.keys())}")
        
        return True
    
    def _get_fracture_type(self, filename):
        """Extract fracture type from filename"""
        if "normal" in filename:
            return "none"
        elif "ankle" in filename:
            return "ankle_fracture"
        elif "wrist" in filename:
            return "wrist_fracture"
        elif "arm" in filename:
            return "arm_fracture"
        elif "leg" in filename:
            return "leg_fracture"
        elif "rib" in filename:
            return "rib_fracture"
        return "unknown"
    
    def _get_severity(self, filename):
        """Assign severity level"""
        if "normal" in filename:
            return "none"
        # Simple severity assignment based on fracture type
        severity_map = {
            "rib": "high",
            "leg": "high", 
            "arm": "medium",
            "wrist": "medium",
            "ankle": "low"
        }
        for part, severity in severity_map.items():
            if part in filename:
                return severity
        return "medium"
    
    def _get_body_part(self, filename):
        """Extract body part from filename"""
        parts = ["ankle", "wrist", "arm", "leg", "rib"]
        for part in parts:
            if part in filename:
                return part
        return "unknown"
    
    def download_public_datasets(self):
        """Download publicly available medical datasets"""
        print("Note: For real medical datasets, you would need to:")
        print("1. Register with medical data providers")
        print("2. Obtain proper permissions and ethics approval")
        print("3. Use datasets like:")
        print("   - MURA (Stanford) - Musculoskeletal Radiographs")
        print("   - FracAtlas - Fracture Detection Dataset")
        print("   - Kaggle Bone Fracture Detection datasets")
        print("\nFor this demo, we'll use the sample dataset structure.")
        
        return self.download_sample_fracture_dataset()

def main():
    downloader = FractureDataDownloader()
    success = downloader.download_public_datasets()
    
    if success:
        print("\nDataset setup completed successfully!")
        print("Next steps:")
        print("1. Add real medical images to the created directory structure")
        print("2. Run the model training script")
        print("3. Test the fracture detection system")
    else:
        print("Failed to setup dataset")

if __name__ == "__main__":
    main()
