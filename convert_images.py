from PIL import Image
import os
from tqdm import tqdm

source_path = "/root/autodl-tmp/SeathruNeRF_dataset/Curasao"  # 修改为你的路径
input_dir = os.path.join(source_path, "images")
output_dir = os.path.join(source_path, "images_jpg")

os.makedirs(output_dir, exist_ok=True)

files = [f for f in os.listdir(input_dir) if f.endswith('.png')]

for file in tqdm(files):
    try:
        img_path = os.path.join(input_dir, file)
        img = Image.open(img_path)
        
        # 转换为 RGB（去除 alpha 通道）
        if img.mode in ('RGBA', 'LA', 'P'):
            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
            rgb_img.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
            img = rgb_img
        elif img.mode != 'RGB':
            img = img.convert('RGB')
        
        # 保存为 JPG
        output_path = os.path.join(output_dir, file.replace('.png', '.jpg'))
        img.save(output_path, 'JPEG', quality=95)
        print(f"Converted: {file}")
    except Exception as e:
        print(f"Failed to convert {file}: {e}")

print("Conversion complete!")