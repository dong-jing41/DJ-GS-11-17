import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from check_depth_geometry import SCENE, loader


THRESHOLD = 0.2
MIN_SUPPORT = 2
MAX_NEIGHBORS = 4
CHUNK_SIZE = 65536

ALIGNED_DIR = SCENE / "depths_aligned"
def get_intrinsics(camera):
    p = camera.params

    if camera.model == "SIMPLE_PINHOLE":
        fx = fy = p[0]
        cx, cy = p[1:3]

    elif camera.model == "PINHOLE":
        fx, fy, cx, cy = p[:4]

    elif camera.model == "OPENCV":
        # This script expects undistorted images.
        if not np.allclose(p[4:], 0, atol=1e-8):
            raise ValueError(
                "Nonzero distortion: use the undistorted COLMAP model."
            )
        fx, fy, cx, cy = p[:4]

    else:
        raise ValueError(
            f"Unsupported camera model: {camera.model}"
        )

    return np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1],
    ], dtype=np.float32)


@torch.no_grad()
def compute_mask(current, neighbors, device):
    depth = current["depth"]
    height, width = depth.shape
    flat = depth.flatten()

    counts = torch.zeros(
        flat.numel(), dtype=torch.int32, device=device
    )

    current_inverse_pose = torch.linalg.inv(current["pose"])
    inverse_k = torch.linalg.inv(current["K"])

    stats = [
        {"name": view["name"], "checked": 0, "supported": 0}
        for view in neighbors
    ]

    for start in range(0, flat.numel(), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, flat.numel())
        index = torch.arange(start, end, device=device)

        u = (index % width).float()
        v = torch.div(
            index, width, rounding_mode="floor"
        ).float()
        z = flat[start:end]

        valid_current = torch.isfinite(z) & (z > 0)
        safe_z = torch.where(valid_current, z, 0.0)

        pixels = torch.stack(
            [u, v, torch.ones_like(u)], dim=0
        )
        xyz = (inverse_k @ pixels) * safe_z.unsqueeze(0)
        homogeneous = torch.cat(
            [xyz, torch.ones_like(u).unsqueeze(0)], dim=0
        )
        world = current_inverse_pose @ homogeneous

        chunk_counts = torch.zeros(
            end - start, dtype=torch.int32, device=device
        )

        for neighbor_index, view in enumerate(neighbors):
            xyz_j = (view["pose"] @ world)[:3]
            z_projected = xyz_j[2]
            projected = view["K"] @ xyz_j

            denominator = z_projected.clamp_min(1e-8)
            uj = projected[0] / denominator
            vj = projected[1] / denominator

            hj, wj = view["depth"].shape

            in_bounds = (
                valid_current
                & torch.isfinite(uj)
                & torch.isfinite(vj)
                & (z_projected > 0)
                & (uj >= 0)
                & (uj <= wj - 1)
                & (vj >= 0)
                & (vj <= hj - 1)
            )

            # Invalid projections sample outside the image.
            gx = torch.where(
                in_bounds, 2 * uj / (wj - 1) - 1, 2.0
            )
            gy = torch.where(
                in_bounds, 2 * vj / (hj - 1) - 1, 2.0
            )
            grid = torch.stack(
                [gx, gy], dim=-1
            ).reshape(1, 1, -1, 2)

            sampled_depth = F.grid_sample(
                view["depth"][None, None],
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).flatten()

            sampled_valid = F.grid_sample(
                view["valid"][None, None],
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).flatten()

            checked = (
                in_bounds
                & (sampled_valid >= 0.999)
                & torch.isfinite(sampled_depth)
                & (sampled_depth > 0)
            )

            relative_error = (
                torch.abs(z_projected - sampled_depth)
                / sampled_depth.clamp_min(1e-8)
            )

            supported = checked & (relative_error < THRESHOLD)
            chunk_counts += supported.int()

            stats[neighbor_index]["checked"] += checked.sum().item()
            stats[neighbor_index]["supported"] += supported.sum().item()

        counts[start:end] = chunk_counts

    mask = (counts >= MIN_SUPPORT).reshape(height, width)
    return mask.cpu().numpy(), stats


def main():
    report_path = ALIGNED_DIR / "alignment_report.json"
    
    alignment = json.loads(report_path.read_text())
    scale = float(alignment["rescale_units"])

    alignment_rows = {
        row["image"]: row for row in alignment["views"]
    }
    # Use only the training views listed by the alignment script.
    train_names = {
        row["image"] for row in alignment["views"]
    }

    sparse = SCENE / "sparse" / "0"
    cameras = loader.read_intrinsics_binary(
        str(sparse / "cameras.bin")
    )
    images = loader.read_extrinsics_binary(
        str(sparse / "images.bin")
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    views = []

    for image in sorted(images.values(), key=lambda item: item.name):
        if image.name not in train_names:
            continue

        camera = cameras[image.camera_id]
        stem = Path(image.name).stem
        tensor = torch.load(
            str(ALIGNED_DIR / (stem + ".pt")),
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Not a tensor: {image.name}")

        if tensor.ndim == 3 and tensor.shape[0] == 1:
            tensor = tensor[0]

        if tensor.ndim != 2:
            raise ValueError(f"Invalid depth shape: {image.name}")

        depth = tensor.float().to(device)

        if tuple(depth.shape) != (camera.height, camera.width):
            raise ValueError(f"Depth/COLMAP size mismatch: {image.name}")

        if not torch.isfinite(depth).all().item():
            raise ValueError(f"Non-finite depth: {image.name}")

        rotation = loader.qvec2rotmat(image.qvec)
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = rotation
        pose[:3, 3] = image.tvec * scale

        views.append({
            "name": image.name,
            "stem": stem,
            "depth_enabled": bool(alignment_rows[image.name].get("depth_supervision_enabled", True)),
            "depth": depth,
            "valid": (depth > 0).float(),
            "pose": torch.tensor(pose, device=device),
            "K": torch.tensor(get_intrinsics(camera), device=device),
            "tracks": set(
                int(point_id)
                for point_id in image.point3D_ids
                if point_id >= 0
            ),
        })

    if len(views) != len(train_names):
        raise ValueError("Training-view list does not match COLMAP.")

    output_dir = SCENE / "masks_aligned_tau020"
    preview_dir = SCENE / "masks_aligned_preview_tau020"

    if output_dir.exists() or preview_dir.exists():
        raise FileExistsError(
            "Output directory already exists. Use new directory names."
        )

    output_dir.mkdir()
    preview_dir.mkdir()
    results = []

    print("Device:", device)
    print("Training views:", len(views))

    for current in views:
        candidates = []

        if current["depth_enabled"]:
            for other in views:
                if other is current:
                    continue

                # Rejected views cannot provide depth support.
                if not other["depth_enabled"]:
                    continue

                shared = len(
                    current["tracks"] & other["tracks"]
                )

                if shared > 0:
                    candidates.append((shared, other))

        candidates.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        neighbors = [
            view for _, view in candidates[:MAX_NEIGHBORS]
        ]

        if (
            not current["depth_enabled"]
            or len(neighbors) < MIN_SUPPORT
        ):
            mask = np.zeros(
                tuple(current["depth"].shape),
                dtype=bool,
            )
            stats = []

            print(
                f"{current['name']}: no depth supervision; "
                f"accepted_neighbors={len(neighbors)}"
            )
        else:
            mask, stats = compute_mask(
                current, neighbors, device
            )
        mask_image = mask.astype(np.uint8) * 255

        mask_path = output_dir / (current["stem"] + ".png")
        if not cv2.imwrite(str(mask_path), mask_image):
            raise IOError(f"Failed to save: {preview_path}")

        kept = float(mask.mean())
        print(f"\n{current['name']}: kept={kept:.1%}")

        for item in stats:
            checked = item["checked"]
            supported = item["supported"]
            ratio = supported / checked if checked else 0.0
            print(
                f"  neighbor={item['name']}, "
                f"checked={checked}, supported={supported}, "
                f"support_ratio={ratio:.1%}"
            )

        results.append({
            "image": current["name"],
            "kept_fraction": kept,
            "neighbors": stats,
        })

    (output_dir / "mask_report.json").write_text(
        json.dumps({
            "threshold": THRESHOLD,
            "minimum_support": MIN_SUPPORT,
            "maximum_neighbors": MAX_NEIGHBORS,
            "views": results,
        }, indent=2),
        encoding="utf-8",
    )

    print("\nSaved masks:", len(results))
    print("Masks:", output_dir)
    print("Previews:", preview_dir)


if __name__ == "__main__":
    main()
   