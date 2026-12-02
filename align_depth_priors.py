import argparse
import json
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
import torch

from check_depth_geometry import (
    SCENE,
    loader,
    read_point_map,
    robust_fit,
)


# Match the current training setup.
EVAL = True
LLFFHOLD = 8

# Current script uses the original COLMAP scale.
# The uploaded training code defaults to rescale_units=1.0.
RESCALE_UNITS = 1.0


def main():
    parser = argparse.ArgumentParser(description="Align inverse-depth priors to COLMAP.")
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--prior-dir", default="depths")
    parser.add_argument("--output-dir", default="depths_aligned_composite_v2")
    parser.add_argument("--eval", action=argparse.BooleanOptionalAction, default=EVAL)
    parser.add_argument("--rescale-units", type=float, default=RESCALE_UNITS)
    args = parser.parse_args()
    if not np.isfinite(args.rescale_units) or args.rescale_units <= 0:
        parser.error("--rescale-units must be finite and positive")

    prior_dir = args.scene / args.prior_dir
    sparse = args.scene / "sparse" / "0"

    cameras = loader.read_intrinsics_binary(
        str(sparse / "cameras.bin")
    )
    images = loader.read_extrinsics_binary(
        str(sparse / "images.bin")
    )
    points = read_point_map(sparse / "points3D.bin")

    ordered = sorted(
        images.values(),
        key=lambda image: (
            image.name.split("/")[-1].split(".")[0]
        ),
    )

    # This matches the current reader's default split.
    train_views = [
        image
        for index, image in enumerate(ordered)
        if not args.eval or index % LLFFHOLD != 0
    ]

    output_dir = args.scene / args.output_dir

    # Avoid mixing this run with an existing alignment.
    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}. "
            "Use a new output directory."
        )

    output_dir.mkdir()
    reports = []
    rng = np.random.default_rng(0)

    print("Scene:", args.scene)
    print("Training views:", len(train_views))
    print("Output:", output_dir)

    for image in train_views:
        camera = cameras[image.camera_id]
        stem = image.name.split("/")[-1].rsplit(".", 1)[0]
        pt_path = prior_dir / (stem + ".pt")
        npy_path = prior_dir / (stem + ".npy")
        png_path = prior_dir / (stem + ".png")

        if pt_path.is_file() and npy_path.is_file():
            raise RuntimeError(
                f"Both .pt and .npy exist for {stem}; "
                "confirm which prior should be used."
            )

        if pt_path.is_file():
            prior_path = pt_path
            tensor = torch.load(
                str(prior_path),
                map_location="cpu",
                weights_only=True,
            )

        elif npy_path.is_file():
            prior_path = npy_path
            array = np.load(
                str(prior_path),
                allow_pickle=False,
            )

            if not np.issubdtype(array.dtype, np.number):
                raise TypeError(
                    f"Non-numeric prior: {prior_path}"
                )

            tensor = torch.from_numpy(array)

        elif png_path.is_file():
            prior_path = png_path

            with Image.open(prior_path) as png_image:
                array = np.array(png_image)

            if array.ndim != 2:
                raise ValueError(
                    f"Expected single-channel PNG: "
                    f"{prior_path}, shape={array.shape}"
                )

            tensor = torch.from_numpy(array.astype(np.float32))

        else:
            raise FileNotFoundError(
                f"Missing prior: {pt_path} or {npy_path} or {png_path}"
            )

        print("Reading prior:", prior_path)

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Not a tensor: {prior_path}")

        if tensor.ndim == 3 and tensor.shape[0] == 1:
            tensor = tensor[0]

        if tensor.ndim != 2:
            raise ValueError(f"Invalid shape: {prior_path}")

        prior = tensor.float().numpy()

        if prior.shape != (camera.height, camera.width):
            raise ValueError(
                f"{image.name}: prior/COLMAP size mismatch."
            )

        if not np.isfinite(prior).all():
            raise ValueError(f"Non-finite prior: {prior_path}")

        height, width = prior.shape
        rotation = loader.qvec2rotmat(image.qvec)
        x_samples = []
        z_samples = []

        for xy, point_id in zip(image.xys, image.point3D_ids):
            if point_id not in points:
                continue

            xyz_camera = (
                rotation @ points[point_id] + image.tvec
            )
            z = xyz_camera[2]
            u, v = xy

            if not (
                np.isfinite(z) and z > 0
                and np.isfinite(u) and np.isfinite(v)
                and 0 <= u < width - 1
                and 0 <= v < height - 1
            ):
                continue

            value = cv2.remap(
                prior,
                np.array([[u]], dtype=np.float32),
                np.array([[v]], dtype=np.float32),
                interpolation=cv2.INTER_LINEAR,
            )[0, 0]

            x_samples.append(float(value))
            z_samples.append(float(z))

        x = np.asarray(x_samples)
        z = np.asarray(z_samples)

        if len(x) < 50:
            raise ValueError(
                f"{image.name}: only {len(x)} correspondences."
            )

                # Validate using held-out sparse correspondences.
        order = rng.permutation(len(x))
        split = int(0.8 * len(x))
        fit_ids = order[:split]
        val_ids = order[split:]

        a_val, b_val = robust_fit(
            x[fit_ids], 1.0 / z[fit_ids]
        )

        inverse_val = a_val * x[val_ids] + b_val
        positive = (
            np.isfinite(inverse_val) & (inverse_val > 0)
        )
        positive_fraction = float(positive.mean())

        if positive.any():
            predicted_z = 1.0 / inverse_val[positive]
            median_error = float(np.median(
                np.abs(predicted_z - z[val_ids][positive])
                / z[val_ids][positive]
            ))
        else:
            median_error = None

        reasons = []

        if not np.isfinite(a_val) or a_val <= 0:
            reasons.append("invalid_validation_slope")

        if positive_fraction < 0.95:
            reasons.append("insufficient_positive_predictions")

        if (
            median_error is None
            or not np.isfinite(median_error)
            or median_error > 0.10
        ):
            reasons.append("heldout_error_exceeds_threshold")

        # Refit using all sparse correspondences.
        a, b = robust_fit(x, 1.0 / z)

        if (
            not np.isfinite(a)
            or not np.isfinite(b)
            or a <= 0
        ):
            raise ValueError(
                f"{image.name}: invalid final inverse-depth fit."
            )

        inverse_map = a * prior.astype(np.float64) + b

        # Conservative support range inferred from sparse observations.
        # This is a heuristic validity filter, not ground-truth geometry.
        # Values outside the range are invalidated, not clipped.
        z_low = float(np.percentile(z, 1) * 0.5)
        z_high = float(np.percentile(z, 99) * 2.0)

        if not (
            np.isfinite(z_low)
            and np.isfinite(z_high)
            and 0 < z_low < z_high
            ):
            raise ValueError(
                f"{image.name}: invalid sparse depth range."
            )

        valid = (
            np.isfinite(inverse_map)
            & (inverse_map >= 1.0 / z_high)
            & (inverse_map <= 1.0 / z_low)
        )

        if not valid.any():
            raise ValueError(
                f"{image.name}: no valid depth after range filtering."
            )

        aligned = np.zeros(prior.shape, dtype=np.float32)

        converted = args.rescale_units / inverse_map[valid]

        if (
            not np.isfinite(converted).all()
            or np.any(converted <= 0)
            or np.any(converted > np.finfo(np.float32).max)
        ):
            raise ValueError(
                f"{image.name}: invalid converted depth."
            )

        aligned[valid] = converted.astype(np.float32)

        depth_supervision_enabled = len(reasons) == 0

        # Save a depth file for every training view.
        # Rejected views will receive an all-zero support mask.
        torch.save(
            torch.from_numpy(aligned).unsqueeze(0),
            output_dir / (stem + ".pt"),
        )

        valid_depth = aligned[valid]
        error_text = (
            f"{median_error:.3f}"
            if median_error is not None
            else "unavailable"
        )

        print(
            f"{image.name}: "
            f"heldout_med_rel={error_text}, "
            f"depth_enabled={depth_supervision_enabled}, "
            f"valid={valid.mean():.1%}, "
            f"Z min/median/max="
            f"{valid_depth.min():.4g}/"
            f"{np.median(valid_depth):.4g}/"
            f"{valid_depth.max():.4g}"
        )

        if reasons:
            print("  Depth supervision disabled:", ", ".join(reasons))

        reports.append({
            "image": image.name,
            "pairs": len(x),
            "a": float(a),
            "b": float(b),
            "heldout_median_relative_error": median_error,
            "heldout_positive_fraction": positive_fraction,
            "valid_fraction": float(valid.mean()),
            "depth_supervision_enabled": depth_supervision_enabled,
            "rejection_reasons": reasons,
            "valid_z_range_before_rescale": [z_low, z_high],
        })

    report = {
        "scene": str(args.scene),
        "formula": "Z = rescale_units / (a * prediction + b)",
        "rescale_units": args.rescale_units,
        "eval": args.eval,
        "llffhold": LLFFHOLD,
        "views": reports,
    }

    (output_dir / "alignment_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nSaved aligned training views:", len(reports))
    print("Original priors and masks were not modified.")


if __name__ == "__main__":
    main()
