# Regularized Loss 使用说明

## 概述

实现了Water-Splatting论文中的Regularized Loss，用于提升HDR和低光场景的重建质量，特别是SSIM指标。

论文证明：使用Regularized D-SSIM后，SSIM从0.915提升到0.930。

## 核心原理

### 1. Regularized L2 Loss (像素级)

**公式**：
```
LReg-L2 = ((pred - gt) / (pred.detach() + ε))^2
```

**作用**：
- 给暗区更高的权重（因为除以pred值）
- 让网络平等对待亮区和暗区
- 关注相对误差而非绝对误差

### 2. Regularized D-SSIM Loss (帧级)

**公式**：
```
W = 1 / (pred.detach() + ε)
LReg-DSSIM = D-SSIM(W ⊙ gt, W ⊙ pred)
```

**作用**（论文原话）：
> "LReg-DSSIM prioritizes structural similarity and perceptual fidelity, particularly in dark regions where human perception is more sensitive. This is particularly critical for 3DGS optimization due to the discrete nature of its primitives."

**关键创新**：
- 不仅对像素值做归一化，对SSIM的输入也做归一化
- 这让SSIM更关注暗区的结构相似性
- 对3DGS特别重要（离散基元需要结构正则化）

### 3. 最终损失

**公式**：
```
Loss = (1 - λ) * LReg-L2 + λ * LReg-DSSIM
```

默认 λ = 0.2 (与原3DGS相同)

## 参数说明

### arguments/__init__.py 新增参数

```python
self.use_regularized_loss = False    # 启用Regularized Loss
self.reg_loss_epsilon = 1e-3         # ε值，控制权重范围
self.use_reg_l2 = True               # 使用Regularized L2 (vs L1)
self.use_reg_dssim = True            # 使用Regularized D-SSIM (vs 标准SSIM)
```

### 参数组合

**推荐配置**（Water-Splatting论文）：
```bash
--use_regularized_loss ^
--use_reg_l2 ^           # Regularized L2
--use_reg_dssim ^        # Regularized D-SSIM
--reg_loss_epsilon 0.001
```

**也可以单独测试**：
```bash
# 只用Regularized L2，标准SSIM
--use_regularized_loss ^
--use_reg_l2 ^
--reg_loss_epsilon 0.001

# 只用Regularized D-SSIM，标准L1
--use_regularized_loss ^
--use_reg_dssim ^
--reg_loss_epsilon 0.001
```

## 使用方法

### 快速测试

直接运行提供的脚本：
```bash
train_15k_water_splatting_style.bat
```

这个脚本配置了：
- ✅ Regularized L2 + Regularized D-SSIM
- ✅ 15k迭代（vs 30k）
- ✅ 跳过warmup（节省3000次迭代）
- ✅ 关闭所有物理损失（测试baseline）

### 自定义训练

在你自己的训练脚本中添加：

```batch
%PYTHON_EXE% train.py ^
    --source_path %DATASET_PATH% ^
    --model_path %OUTPUT_PATH% ^
    --use_regularized_loss ^
    --use_reg_l2 ^
    --use_reg_dssim ^
    --reg_loss_epsilon 0.001 ^
    ... (其他参数)
```

## 预期效果

根据Water-Splatting论文的Ablation Study（表3）：

| 配置 | PSNR | SSIM | LPIPS |
|------|------|------|-------|
| L1 + DSSIM | 29.219 | 0.915 | 0.161 |
| L1 + LReg-DSSIM | 29.574 | **0.929** | 0.121 |
| LReg-L2 + LReg-DSSIM | 29.687 | **0.930** | 0.119 |

**关键提升**：
- SSIM: 0.915 → 0.930 (+0.015)
- LPIPS: 0.161 → 0.119 (更好的感知质量)

## 代码实现细节

### train.py 中的改动

```python
# 像素级Regularized L2
epsilon = opt_params.reg_loss_epsilon
Ll1 = (((pred_image - gt_image) / (pred_image.detach() + epsilon)) ** 2).mean()

# 帧级Regularized D-SSIM
with torch.no_grad():
    W = 1.0 / (pred_image.detach() + epsilon)
gt_weighted = W * gt_image
pred_weighted = W * pred_image
l_ssim = ssim(pred_weighted, gt_weighted)

# 最终损失
loss = (1.0 - opt_params.lambda_dssim) * Ll1 + opt_params.lambda_dssim * (1.0 - l_ssim)
```

### 关键技术点

1. **pred.detach()**：
   - 阻止梯度回传到权重计算
   - 避免除法导致的梯度不稳定

2. **torch.no_grad()**：
   - 权重W的计算不需要梯度
   - 节省显存和计算

3. **epsilon = 1e-3**：
   - 防止除零
   - 控制权重的最大值（1/ε = 1000）

## 与原损失的对比

### 标准Loss（原代码）
```python
L1 = |pred - gt|
SSIM = SSIM(pred, gt)
Loss = (1-λ) * L1 + λ * (1 - SSIM)
```

**问题**：
- 绝对误差对暗区不敏感
- SSIM在低光下效果差

### Regularized Loss（Water-Splatting）
```python
LReg-L2 = ((pred - gt) / (pred + ε))^2
W = 1 / (pred + ε)
LReg-DSSIM = SSIM(W⊙gt, W⊙pred)
Loss = (1-λ) * LReg-L2 + λ * (1 - LReg-DSSIM)
```

**优势**：
- 相对误差，暗区权重高
- SSIM也归一化，关注暗区结构

## 论文引用

Water-Splatting论文第4页：
> "By introducing the weight W to the loss function of 3DGS composing of L1 and D-SSIM loss, we have the regularized L1 loss and the regularized D-SSIM loss. LReg-DSSIM prioritizes structural similarity and perceptual fidelity, particularly in dark regions where human perception is more sensitive."

论文第5页：
> "Integrating regularization into the LReg-DSSIM formulation becomes particularly critical for 3DGS optimization due to the discrete nature of its primitives, necessitating structural regularization to maintain perceptual consistency across independently optimized elements."

## Ablation Study结果

论文图6清楚展示了Regularized D-SSIM的效果：
- 远处细节显著改善
- 暗区的重建质量大幅提升
- 结构相似性更好

## 注意事项

1. **与depth_weighted_loss冲突**：
   - 启用regularized_loss后，depth_weighted_l1/l2会被忽略
   - 两者都是对损失做加权，功能重复

2. **epsilon值调节**：
   - 默认1e-3适用于大多数场景
   - 如果图像整体很暗，可以尝试1e-2
   - 如果图像整体很亮，可以尝试1e-4

3. **配合其他优化**：
   - 建议配合 `--skip_seathru_warmup` 使用
   - 建议关闭冗余物理损失（wb/dcp/gw/sat lambda设为0）
   - 建议减少迭代次数到15k

## 故障排查

### 训练不稳定/Loss爆炸
- 检查epsilon是否太小（试试1e-2）
- 检查学习率是否太大

### SSIM提升不明显
- 确认 `--use_reg_dssim` 已启用
- 确认场景有明显的明暗对比
- 尝试调整lambda_dssim（默认0.2，可以试0.3）

### 效果不如预期
- Water-Splatting在水下场景效果最好
- 如果场景光照均匀，Regularized Loss优势不明显
- 建议对比训练前后的暗区细节

## 下一步优化

如果Regularized Loss效果好，可以继续尝试：
1. 实现简化的介质MLP（单网络替换双网络）
2. 修改opacity管理策略（500步重置 vs 3000步）
3. 渐进式分辨率训练（从1/4 → 1/2 → 全分辨率）

详见 `WATER_SPLATTING_KEY_INSIGHTS.md`
