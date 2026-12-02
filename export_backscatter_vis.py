from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 改成你的 backscatter 文件夹路径。
INPUT_DIR = Path(
    "/2TB/water-splatting.3/undistorted_seathrunerf_dataset/"
    "Curasao/experiments/Good-FullModel-evalcheck20261011_213714/"
    "test/backscatter"
)

# 新目录，不覆盖原始图片。
OUTPUT_DIR = INPUT_DIR.parent / "backscatter_vis"

files = sorted(INPUT_DIR.glob("*.png"))
if not files:
    raise FileNotFoundError(f"No PNG images: {INPUT_DIR}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

# 整个文件夹使用同一个显示范围，便于比较不同视角。
samples = []
for path in files:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    intensity = rgb.mean(axis=2)
    samples.append(intensity[::8, ::8].ravel())

low, high = np.percentile(np.concatenate(samples), [1, 99])
if high <= low:
    raise ValueError("Images have no usable intensity variation.")

print(f"Shared display range: {low:.6f} to {high:.6f}")

for path in files:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0

    intensity = rgb.mean(axis=2)
    normalized = np.clip(
        (intensity - low) / (high - low), 0.0, 1.0
    )

    # 灰度增强图。
    gray = np.round(normalized * 255).astype(np.uint8)
    Image.fromarray(gray).save(
        OUTPUT_DIR / f"{path.stem}_gray.png"
    )

    # 无边框伪彩色图，适合插入流程图。
    color = plt.get_cmap("viridis")(normalized)[..., :3]
    color = np.round(color * 255).astype(np.uint8)
    Image.fromarray(color).save(
        OUTPUT_DIR / f"{path.stem}_color.png"
    )

    # 带色条的分析图，色条对应原 PNG 的通道均值。
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(
        intensity, cmap="viridis", vmin=low, vmax=high
    )
    ax.axis("off")
    fig.colorbar(
        im, ax=ax, fraction=0.035, pad=0.02,
        label="Mean RGB backscatter (PNG values)"
    )
    fig.savefig(
        OUTPUT_DIR / f"{path.stem}_colorbar.png",
        dpi=300, bbox_inches="tight", pad_inches=0.03
    )
    plt.close(fig)

print(f"Exported {len(files)} images to: {OUTPUT_DIR}")