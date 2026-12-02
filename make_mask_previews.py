from pathlib import Path

import cv2
import numpy as np

from check_depth_geometry import SCENE


mask_dir = SCENE / "masks_aligned_composite_v2"
image_dir = SCENE / "images"
output_dir = SCENE / "masks_aligned_preview"
output_dir.mkdir(exist_ok=True)

mask_files = sorted(mask_dir.glob("*.png"))
if not mask_files:
    raise FileNotFoundError(f"No masks found: {mask_dir}")

saved = 0

for mask_path in mask_files:
    image_path = None

    for candidate in image_dir.iterdir():
        if (
            candidate.stem == mask_path.stem
            and candidate.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ):
            image_path = candidate
            break

    if image_path is None:
        raise FileNotFoundError(
            f"No original image for {mask_path.name}"
        )

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        raise ValueError(f"Cannot read: {image_path} or {mask_path}")

    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Size mismatch: {image.shape[:2]} vs {mask.shape}"
        )

    keep = mask > 127
    overlay = image.copy()
    green = np.array([0, 255, 0], dtype=np.float32)

    overlay[keep] = (
        0.6 * image[keep].astype(np.float32) + 0.4 * green
    ).astype(np.uint8)

    output_path = output_dir / (mask_path.stem + ".jpg")

    if not cv2.imwrite(str(output_path), overlay):
        raise IOError(f"Failed to save: {output_path}")

    saved += 1
    print(f"{output_path.name}: kept={keep.mean():.1%}")

print("Saved previews:", saved)
print("Preview directory:", output_dir)