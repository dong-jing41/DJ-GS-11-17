# Data Processing Guide

## Overview

This document describes how to prepare data for training the underwater 3DGS model.

## Pipeline

```
Raw Images (16-bit PNG)
        │
        ▼
[1] convert_16to8.py  ──────►  8-bit PNG images
        │
        ▼
[2] convert.py (COLMAP)  ────►  Camera poses + sparse point cloud
        │
        ▼
[3] train.py  ───────────────►  Trained 3DGS model
```

## Step 1: Image Format Conversion (if needed)

SeaThru-NeRF dataset uses 16-bit PNG images, but COLMAP requires 8-bit images.

```bash
python convert_16to8.py --input png --output images
```

**Parameters:**
- `--input`, `-i`: Input folder with 16-bit PNGs (default: `png`)
- `--output`, `-o`: Output folder for 8-bit PNGs (default: `images`)

**Notes:**
- Conversion: `img_8bit = (img_16bit / 256).astype('uint8')`
- Information loss is negligible for training purposes

## Step 2: COLMAP Processing

Run COLMAP to extract camera poses and create sparse reconstruction.

```bash
python convert.py -s /path/to/dataset --images images
```

**Parameters:**
- `--source_path`, `-s`: Path to dataset folder (required)
- `--images`: Image folder name (default: `images`)
- `--camera`: Camera model (default: `OPENCV`)
- `--no_gpu`: Disable GPU for feature extraction/matching
- `--skip_matching`: Skip feature extraction and matching
- `--skip_undistortion`: Skip image undistortion
- `--resize`: Create multi-resolution images (images_2, images_4, images_8)

**COLMAP Steps:**
1. **Feature Extraction** - Extract SIFT features from all images
2. **Feature Matching** - Exhaustive matching between image pairs
3. **Bundle Adjustment** - Sparse 3D reconstruction (SfM)
4. **Image Undistortion** - Convert to ideal pinhole camera model

## Step 3: Verify Directory Structure

After processing, your dataset should have this structure:

```
dataset/
├── images/              # 8-bit images (used for training)
├── sparse/
│   └── 0/
│       ├── cameras.bin  # Camera intrinsics
│       ├── images.bin   # Camera extrinsics (poses)
│       └── points3D.bin # Sparse point cloud
├── distorted/           # COLMAP intermediate files (can be deleted)
│   ├── database.db
│   └── sparse/
└── png/                 # Original 16-bit images (optional, can be deleted)
```

## Step 4: Training

```bash
# Quick start with default parameters
python train.py --source_path /path/to/dataset --model_path output/

# Full training with learned interpolation (recommended)
bash train_learned_interp.sh my_experiment_name
```

## Dataset-Specific Notes

### SeaThru-NeRF Dataset

Download from: [SeaThru-NeRF GitHub](https://github.com/drorsimon/SeaThru-NeRF)

Available scenes:
- Curasao
- IUI3
- Japanese Gardens
- Panama

Each scene includes:
- `png/` - 16-bit raw images
- Pre-computed COLMAP data (may need regeneration)

### Custom Underwater Data

For your own underwater footage:

1. **Extract frames** from video (if applicable):
   ```bash
   ffmpeg -i video.mp4 -vf "fps=2" images/frame_%04d.png
   ```

2. **Ensure consistent exposure** - avoid auto-exposure changes between frames

3. **Sufficient overlap** - each image should share >60% content with neighbors

4. **Run COLMAP** as described above

## Troubleshooting

### COLMAP fails to find matches

- Check image quality (blur, low contrast)
- Try different camera model: `--camera SIMPLE_RADIAL`
- Reduce image resolution before processing

### Not enough registered images

- Increase overlap between consecutive frames
- Check for extreme lighting changes
- Try sequential matching instead of exhaustive

### Out of memory during feature matching

- Use `--no_gpu` flag
- Reduce number of images
- Close other GPU applications

## Auto-Downscaling

During training, images larger than 1600px width are automatically downscaled:

```python
# In utils/camera_utils.py
if orig_w > 1600:
    global_down = orig_w / 1600
```

This can be overridden with `--resolution` flag.

## Training Scripts

| Script | Description |
|--------|-------------|
| `train_learned_interp.sh` | **Recommended** - Full training with optimal parameters |
| `run_ablation.sh` | Run ablation experiments on 2 GPUs |
| `train_physical_50k.sh` | Extended 50k iteration training |

## Quick Reference

```bash
# Complete pipeline for new dataset
cd /path/to/dataset

# 1. Convert 16-bit to 8-bit (if needed)
python convert_16to8.py -i png -o images

# 2. Run COLMAP
python convert.py -s . --images images

# 3. Train model
bash train_learned_interp.sh my_experiment
```
