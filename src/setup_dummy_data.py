import os
import shutil
from PIL import Image, ImageDraw
import random

def setup_dummy_dataset():
    base_path = r"c:\Users\Owner\OneDrive\Desktop\AI model\datasets\CivicIssues"
    
    dirs = [
        os.path.join(base_path, "images", "train"),
        os.path.join(base_path, "images", "val"),
        os.path.join(base_path, "labels", "train"),
        os.path.join(base_path, "labels", "val"),
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"Created: {d}")

    # Create dummy images
    # We need at least one image to run training
    for phase in ["train", "val"]:
        for i in range(5): # Create 5 dummy images per fold
            img_name = f"dummy_{phase}_{i}.jpg"
            lbl_name = f"dummy_{phase}_{i}.txt"
            
            # Create a simplified image (gray background with a "pothole" circle)
            img = Image.new('RGB', (640, 640), color = (100, 100, 100))
            draw = ImageDraw.Draw(img)
            # Draw a dark circle (pothole)
            draw.ellipse((200, 200, 440, 440), fill=(50, 50, 50), outline=(0, 0, 0))
            
            img_path = os.path.join(base_path, "images", phase, img_name)
            img.save(img_path)
            
            # Create corresponding label
            # Class 0 (pothole), center x, center y, width, height (all normalized)
            # Circle at 200,200 to 440,440. Center=(320,320). Size=240x240.
            # Normalized: Center=(0.5, 0.5), Size=(240/640, 240/640) = (0.375, 0.375)
            label_content = "0 0.5 0.5 0.375 0.375"
            
            lbl_path = os.path.join(base_path, "labels", phase, lbl_name)
            with open(lbl_path, "w") as f:
                f.write(label_content)

    print("Dummy dataset created successfully.")

if __name__ == "__main__":
    setup_dummy_dataset()
