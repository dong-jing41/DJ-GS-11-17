import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def srgb_to_linear(x):
    return np.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4,
    )


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * x ** (1.0 / 2.4) - 0.055,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True,
                        help="Original image directory")
    parser.add_argument("--output", required=True,
                        help="New output directory")
    parser.add_argument("--distance", type=float, default=3.0,
                        help="Constant distance when depth is unavailable")
    parser.add_argument("--strength", type=float, default=1.0,
                        help="Overall degradation strength")
    parser.add_argument("--depth-dir", type=Path, default=None,
                        help="Optional aligned camera-to-point range maps")
    parser.add_argument("--depth-scale", type=float, default=1.0,
                        help="One shared multiplier for all range maps")
    args = parser.parse_args()

    source = Path(args.input).resolve()
    output = Path(args.output).resolve()

    if not source.is_dir():
        raise FileNotFoundError(source)

    if output == source or source in output.parents:
        raise ValueError(
            "Use an output directory outside the input directory."
        )

    if args.distance <= 0 or args.depth_scale <= 0:
        raise ValueError("Distance and depth scale must be positive.")
    if args.strength < 0:
        raise ValueError("Strength must be nonnegative.")

    extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    files = sorted(
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )
    if not files:
        raise FileNotFoundError(f"No images found in {source}")

    # RGB channel order.
    # Larger red attenuation produces a blue-green color cast.
    beta_direct = np.array(
        [0.45, 0.16, 0.10], dtype=np.float32
    )
    beta_backscatter = np.array(
        [0.25, 0.18, 0.14], dtype=np.float32
    )

    # Backscatter color specified in sRGB, then converted to linear RGB.
    water_color_srgb = np.array(
        [0.12, 0.42, 0.48], dtype=np.float32
    )
    water_color = srgb_to_linear(water_color_srgb)

    # Refuse to overwrite an existing experiment.
    output.mkdir(parents=True, exist_ok=False)

    config = {
        "input": str(source),
        "output": str(output),
        "mode": (
            "aligned_range" if args.depth_dir is not None
            else "constant_distance_approximation"
        ),
        "constant_distance": args.distance,
        "strength": args.strength,
        "depth_scale": args.depth_scale,
        "beta_direct_rgb": beta_direct.tolist(),
        "beta_backscatter_rgb": beta_backscatter.tolist(),
        "water_color_srgb": water_color_srgb.tolist(),
        "image_count": len(files),
    }
    with (output / "degradation_config.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    for index, path in enumerate(files, start=1):
        relative = path.relative_to(source)

        with Image.open(path) as image:
            rgb = np.asarray(
                image.convert("RGB"), dtype=np.float32
            ) / 255.0

        height, width = rgb.shape[:2]

        if args.depth_dir is None:
            distance = np.full(
                (height, width), args.distance, dtype=np.float32
            )
        else:
            # Example: images/001.jpg -> range_maps/001.npy
            depth_path = args.depth_dir / relative.with_suffix(".npy")
            if not depth_path.is_file():
                raise FileNotFoundError(
                    f"Missing range map: {depth_path}"
                )

            distance = np.load(
           depth_path, allow_pickle=False
            ).astype(np.float32)

            if distance.shape != (height, width):
                raise ValueError(
                    f"Range/image shape mismatch for {relative}: "
                    f"{distance.shape} vs {(height, width)}"
                )

            if not np.isfinite(distance).all():
                raise ValueError(
                    f"Non-finite range values: {depth_path}"
                )
            if np.any(distance <= 0):
                raise ValueError(
                    f"Non-positive range values: {depth_path}"
                )

            # Use the same scale across the entire scene.
            distance = distance * args.depth_scale

        optical_distance = (
            distance[..., None] * args.strength
        )

        transmission = np.exp(
            -optical_distance * beta_direct
        )
        backscatter = water_color * (
            1.0 - np.exp(
                -optical_distance * beta_backscatter
            )
        )

        clean_linear = srgb_to_linear(rgb)
        degraded_linear = (
            clean_linear * transmission + backscatter
        )
        degraded_srgb = linear_to_srgb(degraded_linear)

        result = Image.fromarray(
            np.round(degraded_srgb * 255.0).astype(np.uint8)
        )

        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.suffix.lower() in {".jpg", ".jpeg"}:
            result.save(destination, quality=98, subsampling=0)
        else:
            result.save(destination)

        print(f"[{index}/{len(files)}] {relative}")

    print(f"\nFinished. Images saved to: {output}")


if __name__ == "__main__":
    main()