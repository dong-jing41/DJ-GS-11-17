# SeaSplat Code Modifications

This document describes the modifications made to the original SeaSplat codebase to support physical underwater models.

## Overview

The main changes add support for physics-based underwater image formation models alongside the original learned conv-based models.

---

## Modified Files

### 1. `train.py`

#### Added imports (lines 46-53):
```python
from deepseecolor.models_physical import (
    BackscatterNetPhysical,
    AttenuateNetPhysical,
)
from deepseecolor.models_physical_v2 import (
    BackscatterNetPhysicalV2,
    AttenuateNetPhysicalV2,
)
```

#### Added loss imports (lines 64-66):
```python
UnderwaterColorPriorLoss,
WhiteBalanceLoss,
```

#### Model initialization (lines 94-173):
- Added support for `use_physical_model` and `use_physical_model_v2` flags
- When these flags are set, physical models are used instead of learned models
- Physical models have explicit parameters (Bs, beta, beta_D, etc.)

#### Checkpoint loading (lines 195-234):
- Added loading of physical model checkpoints when `use_physical_model=True`
- Loads `backscatter_{iter}.pth` and `attenuate_{iter}.pth`

#### Debug logging (lines 409-442):
- Added periodic logging of backscatter/attenuation statistics every 100 iterations
- Only prints physical model parameters if using physical models (hasattr check)

#### Alpha background loss (lines 494-513):
- Added `hasattr(bs_model, 'B_inf')` check before using B_inf
- Changed `bg_from_bs` path to use `backscatter` instead of `learned_bg` for physical models

#### White balance loss (lines 605-617):
- Added optional white balance loss for physical models
- Only applied when `use_physical_model=True` and `use_wb_loss=True`

#### Fixed bug (line 197):
- Removed redundant `import os` inside conditional block that caused `UnboundLocalError`

---

### 2. `arguments/__init__.py`

#### Kept original default (line 130):
```python
self.depth_smooth_lambda = 2.0  # original value, do not change
```
**Note:** This was temporarily changed to 5.0 but reverted to 2.0 as it may cause overfitting.

#### Added parameters (lines 186-191):
```python
self.use_physical_model = False       # use physics-based underwater model
self.use_physical_model_v2 = False    # use conv-based model with physical constraints
self.use_wb_loss = True               # use white balance loss (for physical model)
self.wb_loss_lambda = 0.1             # lambda for white balance loss
```

---

### 3. `render_uw.py`

#### Added imports (lines 24-27):
```python
from deepseecolor.models_physical import (
    BackscatterNetPhysical,
    AttenuateNetPhysical,
)
```

#### Added physical model support (lines 235-256):
- Added `use_physical_model` parameter to `render_sets()`
- When `use_physical_model=True`, loads physical models instead of learned models

#### Added CLI argument (line 283):
```python
parser.add_argument("--use_physical_model", action="store_true")
```

---

### 4. New Files

#### `deepseecolor/models_physical.py`
- `BackscatterNetPhysical`: Physics-based backscatter model with explicit parameters
- `AttenuateNetPhysical`: Physics-based attenuation model

#### `deepseecolor/models_physical_v2.py`
- `BackscatterNetPhysicalV2`: Hybrid conv-based model with physical constraints
- `AttenuateNetPhysicalV2`: Hybrid conv-based attenuation model

#### `deepseecolor/losses.py` additions:
- `UnderwaterColorPriorLoss`: Enforces physical color ordering (B > G > R for Bs)
- `WhiteBalanceLoss`: White balance constraint for restored images

---

## Usage

### Original learned models (default):
```bash
python train.py -s DATASET_PATH --do_seathru --seathru_from_iter 10000 --eval
```

### Physical models:
```bash
python train.py -s DATASET_PATH --do_seathru --seathru_from_iter 10000 --eval --use_physical_model
```

### Physical models V2 (hybrid):
```bash
python train.py -s DATASET_PATH --do_seathru --seathru_from_iter 10000 --eval --use_physical_model_v2
```

---

## Bug Fixes

1. **`UnboundLocalError: local variable 'os' referenced before assignment`** (train.py line 197)
   - Removed redundant `import os` inside conditional block
   - The module-level import at line 12 is sufficient

2. **`AttributeError: 'BackscatterNetV2' object has no attribute 'Bs'`** (train.py line 438)
   - Added `hasattr` check before accessing physical model attributes
   - Only prints physical model params when using physical models

---

## Notes

- `depth_smooth_lambda` should remain at 2.0 (original value) for learned models
- When using learned models (default), behavior should match original SeaSplat
- Physical models require proper initialization of underwater optical parameters

---

## Benchmarks (Curasao dataset)

| Model | Train SSIM | Test SSIM | Train PSNR | Test PSNR |
|-------|------------|-----------|------------|-----------|
| Original SeaSplat (01132026) | 0.929 | **0.932** | 33.47 | 34.54 |
| Modified (from checkpoint) | 0.952 | 0.789 | 35.35 | 27.90 |
| Modified (fresh training) | 0.940 | 0.803 | 34.50 | 28.50 |

**Important:** When resuming from checkpoint, ensure fresh training produces similar results to original.
Run `train_fresh_start.bat` to verify.

---

## Diagnostic Experiment: Training vs Rendering

To determine whether the low Test SSIM was caused by training code or rendering code, the following experiment was conducted:

### Experiment Setup
Used the **same modified rendering code** (`render_uw.py`) to render two different trained models:

### Results

| Experiment | Model Used | Render Code | Test SSIM | Conclusion |
|------------|------------|-------------|-----------|------------|
| 1 | Original (01132026) | Modified | **0.932** | Render code works correctly |
| 2 | Modified (01262026) | Modified | 0.789 | Model itself has issues |
| 3 | Fresh training | Modified | 0.803 | Training code causes overfitting |

### Conclusion
- **Experiment 1 vs 2**: Same render code produces different results depending on which model is loaded
  - Original model → Test SSIM 0.932 ✓
  - Modified model → Test SSIM 0.789 ✗
  - **This proves the rendering code is NOT the problem**

- **Experiment 3**: Fresh training from scratch with modified code still produces overfitting
  - Train SSIM 0.940 (high) vs Test SSIM 0.803 (low)
  - **This proves it's a training code issue, not a checkpoint resume issue**

### Next Steps
Identify which specific modification in `train.py` causes the overfitting behavior. Possible suspects:
1. Changes to loss functions
2. Changes to model parameter handling
3. Changes to optimization settings

---

## Bug Fix: alpha_bg_loss Affecting Learned Models (2026-01-29)

### Problem Found
The `alpha_bg_loss` calculation was modified to use `backscatter` instead of `learned_bg`:

**Original code:**
```python
alpha_bg_loss = alpha_bg_criterion(underwater_image.squeeze().detach(),
                                  torch.sigmoid(learned_bg.detach()),  # ← original
                                  image_alpha)
```

**Modified code (WRONG for learned models):**
```python
alpha_bg_loss = alpha_bg_criterion(underwater_image.squeeze().detach(),
                                  backscatter.squeeze().detach(),  # ← changed
                                  image_alpha)
```

### Why This Caused Overfitting
- `bg_from_bs=True` is the **default value**
- This means the modification affected **ALL** seathru training, not just physical models
- Using `backscatter` (a spatially-varying tensor) instead of `learned_bg` (a constant 3-value vector) completely changes the loss behavior
- This caused the model to overfit to training data

### Fix Applied (train.py lines 504-517)
```python
elif opt_params.bg_from_bs:
    if opt_params.turn_off_bg_loss:
        alpha_bg_loss = torch.Tensor([0.0]).squeeze().cuda()
    else:
        # For physical model, use backscatter as spatially-varying background
        # For learned model, use learned_bg (original behavior)
        if opt_params.use_physical_model:
            alpha_bg_loss = alpha_bg_criterion(underwater_image.squeeze().detach(),
                                              backscatter.squeeze().detach(),
                                              image_alpha)
        else:
            alpha_bg_loss = alpha_bg_criterion(underwater_image.squeeze().detach(),
                                              torch.sigmoid(learned_bg.detach()),
                                              image_alpha)
```

### Verification Required
Run fresh training with this fix and compare Test SSIM with original (expected ~0.93):
```bash
python train.py -s "G:\DATASET\SeathruNeRF_dataset\Curasao" --exp fresh_start_fixed --do_seathru --seathru_from_iter 10000 --eval
```

---

## 2026-02-06 更新

### 1. convert.py - 支持 PNG 格式

**修改内容：**
- 添加 `--images` 参数，允许指定图像文件夹名称
- 之前硬编码为 `images_jpg`，现在可以灵活指定

```bash
# 使用方法
python convert.py -s DATASET_PATH --images images_png
```

---

### 2. convert_16to8.py - 新增 16-bit 转 8-bit 脚本

COLMAP 不支持 16-bit PNG，需要先转换：

```python
import cv2
img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
img_8bit = (img / 256).astype('uint8')
cv2.imwrite(output_path, img_8bit)
```

---

### 3. camera_utils.py - 移除 1600px 自动降采样

**问题：** 原代码会自动将大于 1600px 的图像降采样，影响 SSIM。

**修改 (utils/camera_utils.py)：**
```python
# 之前
if orig_w > 1600:
    global_down = orig_w / 1600

# 之后
global_down = 1  # 使用原始分辨率
```

---

### 4. WhiteBalanceLoss 改进 (deepseecolor/losses.py)

**问题：**
- 只使用 1 个最亮像素，不稳定
- 错误地 `.detach()` 了整个表达式

**修复：**
```python
class WhiteBalanceLoss(nn.Module):
    def __init__(self, percentile=97.0, top_k=16):  # 使用 top-16 像素
        ...

    def forward(self, restored_image, attenuation_map):
        # 使用 L1 loss 而不是 L2
        # 不再 detach attenuation_map
```

---

### 5. 新增 Loss 函数 (deepseecolor/losses.py)

基于 MATLAB `fitalver2_1.m` 代码实现：

| Loss | 说明 | 参数 |
|------|------|------|
| `LowPercentileConsistencyLoss` | 暗区应接近黑色且无色偏 | `--use_lp_loss --lp_loss_lambda 0.1` |
| `VarianceConsistencyLoss` | Var(J) × A² 应在不同深度一致 | `--use_var_loss --var_loss_lambda 0.01` |
| `ChannelRatioLoss` | R/G, B/G 比例应空间均匀 | `--use_channel_ratio_loss --channel_ratio_lambda 0.05` |

---

### 6. train.py - 修复 .detach() 问题

**问题：** 多处错误使用 `.detach()` 导致梯度无法流向 backscatter 模型

**修复位置：**

| 行号 | 问题 | 修复 |
|------|------|------|
| wb_loss | `(gt - backscatter).detach()` 切断了 bs_model 梯度 | 移除 `.detach()` |
| dsc_at_loss | 同上 | 移除 `.detach()` |
| dcp_loss | `gt_rgb_batch.detach()` 多余 | gt 本来就无梯度 |

---

### 7. arguments/__init__.py - 新增参数

```python
# 新 Loss 开关
self.use_lp_loss = False
self.lp_loss_lambda = 0.1
self.use_var_loss = False
self.var_loss_lambda = 0.01
self.use_channel_ratio_loss = False
self.channel_ratio_lambda = 0.05

# Learned Interpolation
self.use_learned_interpolation = False
self.interp_hidden_dim = 64
self.interp_num_heads = 4
self.interp_k = 5
self.interp_loss_lambda = 0.1
```

---

### 8. arguments/__init__.py - 支持 --no-xxx 语法

**问题：** Bool 参数默认为 True 时，无法通过命令行关闭

**修复：** 使用 `BooleanOptionalAction`

```python
from argparse import BooleanOptionalAction

# 现在支持
--use_wb_loss      # 开启
--no-use_wb_loss   # 关闭
```

---

### 9. 消融实验脚本

#### run_ablation.sh
- 8 个实验，2 张 GPU 并行
- 自动按实验名称创建文件夹
- 文件夹存在时询问是否覆盖
- 自动生成 README.md 和 ABLATION_REPORT.md

```bash
bash run_ablation.sh ablation_v1
```

**实验列表：**
| 实验 | 配置 |
|------|------|
| exp01_baseline | dcp + gw + rgb_sat + wb |
| exp02_no_wb | 去掉 wb_loss |
| exp03_add_lp | 添加 lp_loss |
| exp04_add_channel_ratio | 添加 channel_ratio_loss |
| exp05_add_lp_and_cr | 添加 lp + channel_ratio |
| exp06_no_dcp | 去掉 dcp_loss |
| exp07_sat_lambda_3 | sat_loss_lambda = 3.0 |
| exp08_wb_lambda_0.05 | wb_loss_lambda = 0.05 |

#### compare_results.py
- 解析训练日志提取 SSIM/PSNR/LPIPS
- 生成 Markdown 对比报告
- 标记最佳配置

---

### 10. train_learned_interp.sh

训练 Learned Embedding Interpolation 的脚本：

```bash
bash train_learned_interp.sh test_interp_v1
```

---

### 11. 文档重组

创建 `docs/` 文件夹，移入所有文档：

```
docs/
├── APPEARANCE_EMBEDDING.md
├── LOSS_FUNCTIONS.md
├── MODIFICATIONS.md (本文件)
├── PHYSICAL_MODEL_USAGE.md
├── REGULARIZED_LOSS_USAGE.md
├── SEATHRU_WARMUP_USAGE.md
├── UNITS_CONVENTION.md
├── WATER_SPLATTING_COMPARISON.md
└── WATER_SPLATTING_KEY_INSIGHTS.md
```

---

## Loss 完整参数表

| Loss 名称 | 开关参数 | 权重参数 | 默认开关 | 默认权重 |
|-----------|----------|----------|----------|----------|
| L1 Loss | - | - | 开 | 0.8 |
| D-SSIM Loss | - | `--lambda_dssim` | 开 | 0.2 |
| Depth Smooth | `--use_depth_smooth_loss` | `--depth_smooth_lambda` | 开 | 2.0 |
| White Balance | `--use_wb_loss` | `--wb_loss_lambda` | 开 | 0.1 |
| Gray World | `--use_gw_loss` | `--gw_loss_lambda` | 开 | 0.1 |
| RGB Saturation | `--use_rgb_sat_loss` | `--sat_loss_lambda` | 开 | 2.0 |
| DCP Loss | `--use_dcp_loss` | `--dcp_loss_lambda` | 开 | 1.0 |
| Low Percentile | `--use_lp_loss` | `--lp_loss_lambda` | 关 | 0.1 |
| Channel Ratio | `--use_channel_ratio_loss` | `--channel_ratio_lambda` | 关 | 0.05 |
| Variance | `--use_var_loss` | `--var_loss_lambda` | 关 | 0.01 |

---

## Git 提交历史 (2026-02-06)

```
d65b440 Fix: support --no-xxx flags for boolean arguments
686434a Move documentation files to docs/ folder
d8138cb Use experiment name for folder naming instead of timestamp
4c721e8 Add train_learned_interp.sh with auto-timestamp and description
eadce96 Add auto-timestamp folders and experiment description to ablation script
cd28be1 Update LOSS_FUNCTIONS.md with complete parameter table
347407b Add ablation study scripts for hyperparameter tuning
2fb92f3 Fix detach issues and add LOSS_FUNCTIONS.md documentation
ba487a5 Add new losses based on MATLAB fitalver2_1.m
fb369a7 Fix wb_loss and remove 1600px auto-downscale
```
