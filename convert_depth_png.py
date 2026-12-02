#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将深度 PNG 重新着色；彩色图通过反查 viridis 色表近似转换。

安装：python -m pip install numpy pillow matplotlib
运行：python convert_depth_png.py
或：  python convert_depth_png.py "/path/depth.png"
反转：python convert_depth_png.py "/path/depth.png" --reverse

默认 viridis -> jet_r（假设原色表低值为近处，高值为远处）。
只改变显示配色，不恢复真实深度，不用于深度定量评估。
所有处理在本机进行，不上传图片。请使用原始 PNG，不使用截图。
"""

import argparse
from pathlib import Path
import sys

try:
    import numpy as np
    from PIL import Image
    import matplotlib
except ImportError:
    raise SystemExit("缺少依赖，请运行：python -m pip install numpy pillow matplotlib")


def convert(input_path, output_path=None, reverse=False, source_cmap="viridis"):
    src = Path(input_path).expanduser()
    if not src.is_file():
        raise ValueError(f"图片不存在：{src}")
    with Image.open(src) as im:
        if im.format != "PNG":
            raise ValueError("请输入 PNG 原始图片。")
        raw = np.asarray(im)
        rgba = np.asarray(im.convert("RGBA")).copy()
        grayscale = im.mode in ("1", "L", "I", "F", "I;16", "I;16B", "I;16L")

    if grayscale:
        depth = raw.astype(np.float64)
        valid = np.isfinite(depth) & (rgba[..., 3] > 0)
        if not valid.any():
            raise ValueError("没有有效像素。")
        lo, hi = depth[valid].min(), depth[valid].max()
        if hi <= lo:
            raise ValueError("深度图是常量，无法归一化。")
        normalized = np.zeros(depth.shape, dtype=np.float32)
        normalized[valid] = (depth[valid] - lo) / (hi - lo)
        print("检测到单通道 PNG：按全图有效值范围归一化，未推断深度单位。")
    else:
        rgb = rgba[..., :3]
        # 保留纯黑/纯白边缘及透明区；其余像素匹配原始色表。
        valid = ((rgba[..., 3] > 0) & ~np.all(rgb == 0, axis=-1)
                 & ~np.all(rgb == 255, axis=-1))
        if not valid.any():
            raise ValueError("没有可转换的彩色像素。")
        lut = matplotlib.colormaps[source_cmap](np.linspace(0, 1, 256))[:, :3]
        # 同时匹配 PNG 常见的截断和四舍五入两种量化方式。
        palette = np.concatenate([(lut * 255).astype(np.uint8),
                                 np.rint(lut * 255).astype(np.uint8)])
        colors, inverse = np.unique(rgb[valid], axis=0, return_inverse=True)
        indices = np.empty(len(colors), dtype=np.int32)
        residual = np.empty(len(colors), dtype=np.float32)
        pal = palette.astype(np.float32)
        for start in range(0, len(colors), 2048):
            block = colors[start:start + 2048].astype(np.float32)
            distance = ((block[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
            best = distance.argmin(axis=1)
            indices[start:start + len(block)] = best % 256
            residual[start:start + len(block)] = np.sqrt(
            distance[np.arange(len(block)), best] / 3
            )
            normalized = np.zeros(valid.shape, dtype=np.float32)
        normalized[valid] = indices[inverse] / 255.0
        mismatch = float(np.mean(residual[inverse] > 12))
        print(f"彩色 PNG：按 {source_cmap} 色表近似反查；色表偏差较大像素占 {mismatch:.1%}。")
        if mismatch > 0.1:
            print("提示：原图可能使用了其他色表，或含文字/截图边框。转换结果可能不准确。")
    target = "jet" if reverse else "jet_r"
    recolored = matplotlib.colormaps[target](normalized, bytes=True)[..., :3]
    rgba[..., :3][valid] = recolored[valid]
    if output_path:
        dest = Path(output_path).expanduser()
        if dest.suffix.lower() != ".png":
            raise ValueError("输出文件名必须以 .png 结尾。")
    else:
        dest = src.with_name(src.stem + "_" + target + ".png")
        n = 1
        while dest.exists():
            dest = src.with_name(f"{src.stem}_{target}_{n}.png")
            n += 1
        if dest.resolve() == src.resolve():
            raise ValueError("输出路径不能与原图相同。")
        dest.parent.mkdir(parents=True, exist_ok=True)
        result = Image.fromarray(rgba)
        if np.all(rgba[..., 3] == 255):
            result = result.convert("RGB")
        with dest.open("xb") as output:
            result.save(output, format="PNG")
        print(f"转换完成：{dest.resolve()}")
        print("原图已保留，输出分辨率不变。此结果仅用于可视化，不代表深度精度提升。")
        return dest
def main():
    parser = argparse.ArgumentParser(description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", help="深度 PNG 路径；不填则交互输入")
    parser.add_argument("-o", "--output", help="可选：输出 PNG 路径，不覆盖已有文件")
    parser.add_argument("--reverse", action="store_true", help="反转红蓝方向")
    parser.add_argument("--source-cmap", default="viridis", help="原图色表，默认 viridis")
    args =  parser.parse_args()

    try:
        path = args.input or input("请输入原始深度 PNG 路径：").strip().strip("\"'")
        convert(path, args.output, args.reverse, args.source_cmap)
    except (OSError, ValueError, KeyError, EOFError) as exc:
        print(f"转换失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())