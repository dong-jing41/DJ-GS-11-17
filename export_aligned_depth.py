from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt

src = Path(
    "/2TB/water-splatting.3/undistorted_seathrunerf_dataset/Curasao/depths/MTN_1296.pt"
)
folder = src.parent
data = torch.load(src, map_location="cpu", weights_only=True)

# 如果文件保存的是字典，查找深度字段
if isinstance(data, dict):
    for key in ("depth", "aligned_depth", "depth_aligned"):
        if key in data:
            data = data[key]
            break
    else:
        raise ValueError(f"请检查深度字段：{list(data.keys())}")

if torch.is_tensor(data):
    data = data.detach().cpu().float().numpy()

depth = np.asarray(data).squeeze()
if depth.ndim != 2:
    raise ValueError(f"深度形状不是二维：{depth.shape}")

valid = np.isfinite(depth) & (depth > 0)
if not valid.any():
    raise ValueError("没有有效的正深度")

low, high = np.percentile(depth[valid], [2, 98])
if high <= low:
    high = low + 1e-6

output = folder / "preview"
output.mkdir(exist_ok=True)
dst = output / f"{src.stem}.png"

plt.imsave(
    dst, np.ma.masked_where(~valid, depth),
    cmap="turbo", vmin=low, vmax=high
)
print("图片已保存：", dst)