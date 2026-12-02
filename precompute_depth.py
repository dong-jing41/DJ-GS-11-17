import os 
import cv2
import torch
import numpy as np
from tqdm import tqdm

from depth_anything_v2.dpt import DepthAnythingV2 

def main():
    DATASET_PATH = "/2TB/water-splatting.3/undistorted_seathrunerf_dataset/IUI3-RedSea"
    IMG_DIR = os.path.join(DATASET_PATH, "images")
    DEPTH_DIR = os.path.join(DATASET_PATH, "depths")
    os.makedirs(DEPTH_DIR, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_configs = {'v2-large':
                     {'encoder': 'vitl', 'features':256, 'out_channels': [256, 512, 1024, 1024]}}
    model = DepthAnythingV2(**model_configs['v2-large']).to(device).eval()

    model.load_state_dict(torch.load('/2TB/dj/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth', map_location=device))
    print(f"yujisuan shendutu, baocunzhi: {DEPTH_DIR}")

    for img_name in tqdm(os.listdir(IMG_DIR)):
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        img_path = os.path.join(IMG_DIR, img_name)
        raw_img = cv2.imread(img_path)

        with torch.no_grad():
            depth = model.infer_image(raw_img)

            depth_tensor = torch.from_numpy(depth).unsqueeze(0).half()

            save_name = os.path.splitext(img_name)[0] + ".pt"
            torch.save(depth_tensor, os.path.join(DEPTH_DIR, save_name))

if __name__ == "__main__":
    main()