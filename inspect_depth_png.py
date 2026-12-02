from pathlib import Path

import numpy as np
from PIL import Image

SCENE = Path(
    "/2TB/water-splatting.3/underwater dataset/coral_undistorted"
)

files = sorted((SCENE / "depths").glob("*.png"))
if not files:
    raise FileNotFoundError("No PNG files found in depths")

for path in files[:3]:
    with Image.open(path) as image:
        mode = image.mode
        array = np.array(image)

    print("\nFile:", path.name)
    print("Image mode:", mode)
    print("Shape:", array.shape)
    print("Data type:", array.dtype)
    print("Min/max:", array.min(), array.max())
    print("Unique values:", np.unique(array).size)