from pathlib import Path

import numpy as np
import torch
from PIL import Image

SCENE = Path(
    "/2TB/water-splatting.3/underwater dataset/coral_undistorted"
)

source_dir = SCENE / "depths"
output_dir = SCENE / "depths_png_check"

files = sorted(source_dir.glob("*.png"))
if not files:
    raise FileNotFoundError(f"No PNG priors: {source_dir}")

# Use a separate directory and avoid overwriting previous outputs.
output_dir.mkdir(exist_ok=False)

for path in files:
    with Image.open(path) as image:
        array = np.array(image)

    if array.ndim != 2:
        raise ValueError(
            f"Expected a single-channel prior: "
            f"{path.name}, shape={array.shape}"
        )

    array = array.astype(np.float32)

    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite values: {path.name}")

    if np.ptp(array) <= 0:
        raise ValueError(f"Constant prior: {path.name}")

    tensor = torch.from_numpy(array).unsqueeze(0)
    output_path = output_dir / f"{path.stem}.pt"
    torch.save(tensor, output_path)

print(f"Converted {len(files)} priors.")
print(f"Saved to: {output_dir}")