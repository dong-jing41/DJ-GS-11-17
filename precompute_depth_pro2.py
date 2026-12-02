"""Generate COLMAP-compatible inverse-depth priors with Apple Depth Pro 2."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--images", default="images")
    parser.add_argument("--model", default="depthpro2-s")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    args = parser.parse_args()

    import numpy as np
    import torch
    from depth_pro_2 import create_model_and_transforms
    from PIL import Image

    image_dir = args.scene / args.images
    images = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not images:
        parser.error(f"No PNG or JPEG images found in {image_dir}")
    if len({path.stem for path in images}) != len(images):
        parser.error(f"Duplicate image stems in {image_dir}")

    output_dir = args.scene / "depths_pro2"
    if output_dir.exists():
        parser.error(f"Move the existing output directory before rerunning: {output_dir}")

    precision = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    model, transform = create_model_and_transforms(
        args.model, device=args.device, precision=precision[args.precision]
    )
    output_dir.mkdir()
    with torch.inference_mode():
        for index, path in enumerate(images, 1):
            with Image.open(path) as source:
                # Match the stored pixel orientation used by the COLMAP reader.
                image = np.array(source.convert("RGB"))
            # We only use normalized inverse depth. Supplying a focal length
            # skips the focal estimator without affecting inverse_depth.
            prediction = model.infer(transform(image), f_px=float(image.shape[1]))
            depth = prediction["inverse_depth"].float().cpu()
            if depth.shape != image.shape[:2] or not torch.isfinite(depth).all():
                raise ValueError(f"Invalid inverse-depth map for {path}: {tuple(depth.shape)}")
            torch.save(depth.unsqueeze(0), output_dir / f"{path.stem}.pt")
            print(f"[{index}/{len(images)}] {path.name}", flush=True)


if __name__ == "__main__":
    main()
