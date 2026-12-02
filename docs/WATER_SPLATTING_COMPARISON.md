# Water-Splatting vs DeScatterSplat 对比分析

## 核心差异总结

| 特性 | Water-Splatting | DeScatterSplat (当前) |
|------|----------------|---------------------|
| **训练迭代次数** | 15,000 | 30,000 |
| **介质建模方式** | 学习MLP | 物理模型 (TPAMI 2025) |
| **主损失函数** | Regularized L1/L2 | L1 + SSIM + 多个物理损失 |
| **预热循环** | 无 | 3000次 (1000 bs/at + 2000 gs color) |
| **分辨率策略** | 渐进式 (1/4→1/2→全分辨率) | 固定分辨率 |
| **网络复杂度** | 单个MLP (9输出) | 多个网络 (bs_net, at_net) |

---

## 1. 训练效率差异

### Water-Splatting (快速)
```python
# 配置: water_splatting/water_splatting.py:88
num_steps: int = 15000  # 仅需一半迭代
warmup_length: int = 500  # 简单预热
resolution_schedule: int = 3000  # 渐进式分辨率
```

**分辨率调度策略**:
- 0-3000 迭代: 1/4 分辨率 (4x faster per iter)
- 3000-6000 迭代: 1/2 分辨率 (2x faster per iter)
- 6000+ 迭代: 全分辨率

**实际训练时间估算**: ~2-3小时 (vs 10+小时)

### DeScatterSplat (慢)
- 30,000 固定全分辨率迭代
- 3000次预热循环 (从seathru_from_iter开始)
- 每100次gs更新后，50次bs/at模型更新

---

## 2. 介质建模方式对比

### Water-Splatting: 学习式MLP
```python
# water_splatting.py:200-213
self.medium_mlp = MLP(
    in_dim=self.direction_encoding.get_out_dim(),  # 方向编码
    num_layers=num_layers_medium,
    layer_width=hidden_dim_medium,
    out_dim=9,  # 输出9个值
    activation=nn.Sigmoid(),
    out_activation=None,
)

# 输出含义:
# medium_rgb[3]: 介质颜色
# medium_bs[3]: 后向散射系数 (通过Softplus激活)
# medium_attn[3]: 衰减系数 (通过Softplus激活)
```

**渲染方程** (line 898):
```python
rgb = rgb_object + rgb_medium
```

**优势**:
- 自适应学习介质特性，无需物理假设
- 单个网络，参数量少，训练快
- 隐式处理复杂的水下光传播

### DeScatterSplat: 物理模型
```python
# models_physical.py
# 基于TPAMI 2025论文的物理方程:
# J = (I - B∞(1-t)) / max(t, t0)
# 其中: t = exp(-β_d * depth), β_d = attenuation coefficient
```

**网络架构**:
- `BackscatterNet`: 预测后向散射 B∞
- `AttenuationNet`: 预测衰减系数 β_d
- 使用物理约束和正则化损失

**优势**:
- 可解释性强，符合物理规律
- 适合科学研究和论文发表
- 可以迁移到传统方法

---

## 3. 损失函数对比

### Water-Splatting: 简化损失
```python
# water_splatting.py:976-990
if self.config.main_loss == "reg_l1":
    # 关键: 除以pred.detach()进行归一化
    recon_loss = torch.abs((gt_img - pred_img) / (pred_img.detach() + 1e-3)).mean()

if self.config.ssim_loss == "reg_ssim":
    # SSIM也进行归一化
    simloss = 1 - self.ssim(
        (gt_img / (pred_img.detach() + 1e-3)).permute(2, 0, 1)[None, ...],
        (pred_img / (pred_img.detach() + 1e-3)).permute(2, 0, 1)[None, ...]
    )

main_loss = (1 - ssim_lambda) * recon_loss + ssim_lambda * simloss
```

**核心思想**: 归一化损失 `(gt - pred) / (pred + ε)`
- 自动处理水下图像的亮度变化
- 减少对绝对亮度的依赖
- 更关注相对误差而非绝对误差

### DeScatterSplat: 多物理损失
```python
# 主损失
loss = (1 - lambda_dssim) * l1_loss + lambda_dssim * ssim_loss

# 额外物理损失
+ wb_loss_lambda * wb_loss          # 白平衡损失
+ dcp_loss_lambda * dcp_loss        # 暗通道先验
+ gw_loss_lambda * gw_loss          # 灰度世界假设
+ sat_loss_lambda * sat_loss        # RGB饱和度损失
+ depth_smooth_lambda * depth_loss  # 深度平滑
```

**问题**:
- 损失项过多，需要仔细调参
- 训练不稳定，容易陷入局部最优
- 计算开销大

---

## 4. 为什么Water-Splatting更快更好？

### 速度优势
1. **一半迭代次数**: 15k vs 30k
2. **渐进式分辨率**: 前6000次迭代使用低分辨率
3. **无预热循环**: 没有3000次额外的warmup
4. **简单网络**: 单个MLP vs 多个物理模型网络

**实际加速比估算**:
```
低分辨率加速:
- 0-3000次 (1/4分辨率): 4x faster
- 3000-6000次 (1/2分辨率): 2x faster
- 6000-15000次 (全分辨率): 1x

等效全分辨率迭代数:
3000/4 + 3000/2 + 9000 = 750 + 1500 + 9000 = 11,250次

vs DeScatterSplat: 30,000 + 3000 (warmup) = 33,000次

加速比: 33,000 / 11,250 ≈ 3倍
```

### 效果优势
1. **归一化损失**: 更适合水下场景的亮度变化
2. **数据驱动**: MLP自动学习最优介质参数，不受物理假设限制
3. **端到端优化**: 单个网络，梯度流畅

---

## 5. 推荐改进方案

### 方案A: 最小改动 (立即可用)
**目标**: 2-3倍加速，保留物理模型

1. **减少迭代次数**: 30k → 15k
   ```python
   self.iterations = 15_000
   self.seathru_from_iter = 2000  # 从3000改为2000
   ```

2. **启用skip_warmup**:
   ```bash
   --skip_seathru_warmup
   ```

3. **渐进式分辨率**:
   ```python
   # 在arguments/__init__.py添加
   self.use_resolution_schedule = True
   self.resolution_schedule_steps = 2000  # 每2000次提升分辨率
   self.num_downscales = 2  # 从1/4开始
   ```

4. **使用归一化损失**:
   ```python
   # 在train.py修改L1损失
   Ll1 = torch.abs((image - gt_image) / (gt_image.detach() + 1e-3)).mean()
   ```

### 方案B: 中等改动 (推荐)
**目标**: 接近water-splatting的速度和效果

在方案A基础上:

5. **简化物理模型为单MLP**:
   - 创建 `SimpleMediumNet` 替换 `BackscatterNet + AttenuationNet`
   - 输出9个值: [medium_rgb(3), bs_sigma(3), attn_sigma(3)]

6. **移除多余的物理损失**:
   - 保留主损失 (L1 + SSIM)
   - 移除: wb_loss, dcp_loss, gw_loss, sat_loss
   - 或将所有额外损失权重设为0

### 方案C: 完全重构 (最优，工作量大)
**目标**: 完全采用water-splatting架构

- 克隆water-splatting代码库
- 在其基础上添加你的数据集支持
- 可选择性保留一些物理约束作为regularization

---

## 6. 立即可测试的快速实验

创建新训练脚本 `train_15k_fast.bat`:

```batch
@echo off
set DATASET_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao
set OUTPUT_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\02042026\train_15k_fast
set PYTHON_EXE=D:\software\anaconda3\envs\seasplat_py310\python.exe

%PYTHON_EXE% train.py ^
    --source_path %DATASET_PATH% ^
    --model_path %OUTPUT_PATH% ^
    --eval ^
    --do_seathru ^
    --use_physical_model ^
    --seathru_from_iter 2000 ^
    --iterations 15000 ^
    --test_iterations 15000 ^
    --save_iterations 5000 10000 15000 ^
    --checkpoint_iterations 5000 10000 15000 ^
    --bs_at_lr 0.001 ^
    --skip_seathru_warmup ^
    --use_wb_loss ^
    --wb_loss_lambda 0.0 ^
    --use_dcp_loss ^
    --dcp_loss_lambda 0.0 ^
    --use_gw_loss ^
    --gw_loss_lambda 0.0 ^
    --use_rgb_sat_loss ^
    --sat_loss_lambda 0.0 ^
    --exp train_15k_fast

echo Training completed!
pause
```

**预期**: 训练时间减少到 ~3-4小时

---

## 7. 技术细节补充

### Regularized Loss的数学原理

标准L1损失:
```
L1 = |gt - pred|
```

问题: 水下图像整体偏暗，绝对误差小但相对误差大

Regularized L1:
```
Reg_L1 = |(gt - pred) / (pred + ε)|
```

优势:
- 相对误差度量，不受整体亮度影响
- pred.detach()阻止梯度，避免除法不稳定
- 自动平衡不同亮度区域的损失权重

### Water-Splatting的渐进训练

```python
def _get_downscale_factor(self):
    if self.training:
        return 2 ** max(
            self.config.num_downscales -
            self.step // self.config.resolution_schedule,
            0
        )
    return 1
```

**示例** (num_downscales=2, schedule=3000):
- Step 0-2999: downscale = 2^(2-0) = 4 (1/4分辨率)
- Step 3000-5999: downscale = 2^(2-1) = 2 (1/2分辨率)
- Step 6000+: downscale = 2^0 = 1 (全分辨率)

---

## 总结建议

**当前问题根源**:
1. 迭代次数过多 (30k)
2. 全程全分辨率训练
3. 3000次预热循环
4. 多个物理损失项增加计算开销

**立即行动**:
1. 运行 `train_15k_fast.bat` (减少迭代 + 跳过预热)
2. 观察PSNR/SSIM是否下降明显
3. 如果效果可接受，采用方案A作为baseline
4. 逐步测试归一化损失和渐进式分辨率

**长期优化** (如果需要进一步改进):
- 考虑用单MLP替换双网络架构
- 采用water-splatting的渐进式分辨率策略
- 简化损失函数，移除冗余的物理约束
