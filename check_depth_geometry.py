import struct
import importlib.util
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
import torch


# Current scene.
SCENE = Path(
    "/2TB/water-splatting.3/underwater dataset/coral_undistorted"
)

# Load this file directly, avoiding scene/__init__.py.
loader_path = Path(__file__).parent / "scene" / "colmap_loader.py"
spec = importlib.util.spec_from_file_location("colmap_check", loader_path)
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)


def read_point_map(path):
    # Preserve point IDs and track lengths.
    points = {}
    with open(path, "rb") as f:
        count = struct.unpack("<Q", f.read(8))[0]
        for _ in range(count):
            values = struct.unpack("<QdddBBBd", f.read(43))
            track_length = struct.unpack("<Q", f.read(8))[0]
            f.seek(8 * track_length, 1)

            point_id = values[0]
            xyz = np.array(values[1:4], dtype=np.float64)
            error = values[7]

            if error <= 2.0 and track_length >= 3:
                points[point_id] = xyz

    return points


def robust_fit(x, y):
    # Fit y = a*x + b with robust residual weighting.
    center = x.mean()
    scale = x.std()

    if scale < 1e-10:
        raise ValueError("Sparse prior samples are constant.")

    xn = (x - center) / scale
    design = np.column_stack([xn, np.ones_like(xn)])
    weights = np.ones_like(xn)

    for _ in range(10):
        sqrt_w = np.sqrt(weights)
        coeff = np.linalg.lstsq(
            design * sqrt_w[:, None],
            y * sqrt_w,
            rcond=None,
        )[0]

        residual = y - design @ coeff
        median = np.median(residual)
        mad = np.median(np.abs(residual - median))
        delta = max(1.345 * 1.4826 * mad, 1e-10)
        weights = np.minimum(
            1.0, delta / (np.abs(residual) + 1e-10)
        )

    a = coeff[0] / scale
    b = coeff[1] - a * center
    return float(a), float(b)


def check_candidate(label, x_train, z_train, x_test, z_test, prior):
    inverse = label == "inverse"
    target = 1.0 / z_train if inverse else z_train
    a, b = robust_fit(x_train, target)

    predicted = a * x_test + b
    valid = np.isfinite(predicted) & (predicted > 0)

    # Fraction of the entire map with a positive fitted value.
    mapped = a * prior + b
    map_valid = np.isfinite(mapped) & (mapped > 0)

    if valid.any():
        z_pred = (
            1.0 / predicted[valid]
            if inverse else predicted[valid]
        )
        relative_error = np.abs(
            z_pred - z_test[valid]
        ) / z_test[valid]

        median_error = np.median(relative_error)
        within_10 = np.mean(relative_error < 0.10)
    else:
        median_error = float("nan")
        within_10 = 0.0

    print(
        f"  {label}: a={a:.6g}, b={b:.6g}, "
        f"heldout_med_rel={median_error:.3f}, "
        f"within10={within_10:.1%}, "
        f"heldout_positive={valid.mean():.1%}, "
        f"map_positive={map_valid.mean():.1%}"
    )


def main():
    sparse = SCENE / "sparse" / "0"
    cameras = loader.read_intrinsics_binary(
        str(sparse / "cameras.bin")
    )
    images = loader.read_extrinsics_binary(
        str(sparse / "images.bin")
    )
    points = read_point_map(sparse / "points3D.bin")

    print("Scene:", SCENE)
    print("Registered images:", len(images))
    print("Filtered sparse points:", len(points))

    checked = 0
    rng = np.random.default_rng(0)

    for image in sorted(images.values(), key=lambda item: item.name):
        camera = cameras[image.camera_id]
        prior_path = SCENE / "depths" / (
            Path(image.name).stem + ".pt"
        )

        stem = image.name.split("/")[-1].rsplit(".", 1)[0]
        pt_path = SCENE / "depths" / (stem + ".pt")
        npy_path = SCENE / "depths" / (stem + ".npy")
        png_path = SCENE / "depths" / (stem + ".png")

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
        expected = (camera.height, camera.width)

        if prior.shape != expected:
            raise ValueError(
                f"{image.name}: prior {prior.shape} "
                f"vs COLMAP {expected}"
            )

        if not np.isfinite(prior).all():
            raise ValueError(f"Non-finite prior: {prior_path}")

        rotation = loader.qvec2rotmat(image.qvec)
        x_samples = []
        z_samples = []
        height, width = prior.shape

        for xy, point_id in zip(image.xys, image.point3D_ids):
            if point_id not in points:
                continue

            # COLMAP world-to-camera coordinates.
            xyz_camera = rotation @ points[point_id] + image.tvec
            z = xyz_camera[2]
            u, v = xy

            if not (
                np.isfinite(z) and z > 0
                and np.isfinite(u) and np.isfinite(v)
                and 0 <= u < width - 1
                and 0 <= v < height - 1
            ):
                continue

            # Bilinear sampling at the tracked image observation.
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
        print(f"\n{image.name}: pairs={len(x)}")

        if len(x) < 50:
            print("  SKIP: too few sparse correspondences.")
            continue

        order = rng.permutation(len(x))
        split = int(0.8 * len(x))
        train_ids = order[:split]
        test_ids = order[split:]

        print(
            f"  COLMAP Z min/median/max: "
            f"{z.min():.4g}/{np.median(z):.4g}/{z.max():.4g}"
        )

        for label in ("depth", "inverse"):
            check_candidate(
                label,
                x[train_ids], z[train_ids],
                x[test_ids], z[test_ids],
                prior,
            )

        checked += 1

    print("\nChecked views:", checked)
    print("Diagnostic only: no depth or mask files were written.")


if __name__ == "__main__":
    main()