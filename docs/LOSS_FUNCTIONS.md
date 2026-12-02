# Loss Functions 说明文档

## 1. `.detach()` 的含义和使用

### 1.1 什么是 detach()

```python
y = model(x)           # y 有梯度，连接到 model
z = y.detach()         # z 的值 = y，但切断了与 model 的梯度连接

loss = f(z)
loss.backward()        # 梯度不会流回 model
```

### 1.2 常见使用场景

| 场景 | 是否 detach | 原因 |
|------|------------|------|
| Ground truth (gt_image) | 不需要 | 本来就没有梯度 |
| 作为固定权重使用 | 需要 | 不希望权重影响优化目标 |
| 只想优化部分模型 | 需要 | 选择性地切断梯度流 |

### 1.3 当前代码中的问题

**问题代码 (train.py line 791):**
```python
direct_reversefromgt_detached = (gt_rgb_batch - backscatter).detach()
```

**问题分析:**
- `gt_rgb_batch` 是 ground truth，本来就没有梯度
- `backscatter` 是 bs_model 的输出，有梯度
- `.detach()` 在整个表达式上，导致 backscatter 的梯度被切断
- 结果：这个 loss 不会优化 bs_model，只优化 at_model

**应该的写法（如果想同时优化两个模型）:**
```python
direct_reversefromgt = gt_rgb_batch - backscatter  # 不 detach
```

**或者（如果只想优化 at_model）:**
```python
direct_reversefromgt = gt_rgb_batch - backscatter.detach()  # 只 detach backscatter
```

---

## 2. 物理模型背景

### 2.1 水下图像形成模型

```
I(x) = J(x) × exp(-β_D × z(x)) + B_∞ × (1 - exp(-β_B × z(x)))
       \_____________________/   \________________________________/
              直接分量 D                    后向散射 B
              (Direct)                    (Backscatter)
```

其中：
- `I(x)` = 观测到的水下图像
- `J(x)` = 真实的清晰图像（我们想恢复的）
- `z(x)` = 深度
- `β_D` = 衰减系数（红 > 绿 > 蓝，因为红光衰减最快）
- `β_B` = 后向散射系数
- `B_∞` = 无穷远处的背景光（通常偏蓝绿色）

### 2.2 图像恢复

```
J(x) = (I(x) - Backscatter) / Attenuation
     = (I(x) - B_∞ × (1 - exp(-β_B × z))) × exp(β_D × z)
```

---

## 3. Loss Functions 数学原理

### 3.1 WhiteBalanceLoss (白平衡损失)

**来源**: MATLAB `fitalver2_1.m` 中的 photonEQ 计算

**原理**: 在恢复后的清晰图像 J 中，最亮的像素（如白色物体）应该具有平衡的 RGB 通道。

**数学公式**:
```
对于最亮的 top-k 像素:
    ratio_R = J_R / J_G
    ratio_B = J_B / J_G

Loss = |mean(ratio_R) - 1| + |mean(ratio_B) - 1|
```

**MATLAB 对应代码**:
```matlab
mat = Ihpf(maxloc,:) ./ Ihpf(maxloc,2);  % [R/G, 1, B/G]
mat = mat / max(mat);
photonEQ = (1./mat) * whitefactor;
```

**物理意义**: 白色物体反射所有波长的光均匀，所以 R:G:B ≈ 1:1:1

---

### 3.2 LowPercentileConsistencyLoss (低亮度一致性损失)

**来源**: MATLAB 代码中对低百分位数的拟合权重是高百分位数的 3 倍

```matlab
myfun = @(m)[
    1 * (Ihp(:,i) - model),   % 高百分位，权重 1
    3 * (Ilp(:,i) - model),   % 低百分位，权重 3  ← 更重要！
    1 * (Imean(:,i) - model)
];
```

**原理**:
1. 恢复后的图像 J 的暗区应该接近纯黑 (0, 0, 0)
2. 暗区不应该有色偏（R ≈ G ≈ B ≈ 0）

**数学公式**:
```
对于最暗的 top-k 像素:
    mean_dark = mean(J[dark_pixels])  # [R, G, B]

Loss = |mean_dark|_1 + Var(mean_dark)
       \_________/     \____________/
       接近零            无色偏
```

**物理意义**:
- 阴影区域应该是黑色的，不是偏蓝或偏绿
- 如果暗区有色偏，说明 backscatter 估计不准确

---

### 3.3 VarianceConsistencyLoss (方差一致性损失)

**来源**: 物理模型中方差的传播

**原理**: 如果 `J = (I - B) / A`，其中 A = exp(-β_D × z)，那么：

```
Var(J) = Var(I - B) / A²
       = Var(I - B) × exp(2 × β_D × z)
```

因此：
```
Var(J) × A² = Var(I - B) = 常数（与深度无关）
```

**数学公式**:
```
将图像分成 patches，对每个 patch:
    normalized_var = Var(J_patch) × (A_patch)²

Loss = Var(normalized_var across patches)
```

如果衰减估计正确，归一化后的方差在不同深度的 patches 之间应该一致。

**物理意义**:
- 浅水区方差大（更多细节），深水区方差小（细节被衰减）
- 除以 A² 后，应该恢复出一致的方差

---

### 3.4 ChannelRatioLoss (通道比例损失)

**原理**: 恢复后的图像 J 应该没有深度相关的色偏。

**数学公式**:
```
ratio_RG = J_R / J_G  (每个像素)
ratio_BG = J_B / J_G  (每个像素)

Loss = Var(ratio_RG) + Var(ratio_BG) + 0.1 × (|mean(ratio_RG) - 1| + |mean(ratio_BG) - 1|)
       \____________________________/   \_____________________________________________/
       空间上应该均匀                      整体应该接近 1（白平衡）
```

**物理意义**:
- 在原始水下图像中，通道比例随深度变化（因为不同颜色衰减速率不同）
- 正确恢复后，通道比例应该在整个图像上均匀

---

## 4. Loss 完整参数表

### 4.1 所有 Loss 开关与权重

| Loss 名称 | 开关参数 | 权重参数 | 默认开关 | 默认权重 | 说明 |
|-----------|----------|----------|----------|----------|------|
| **主重建 Loss** |
| L1 Loss | - | - | 开 | 1.0 | 像素级 L1 损失 |
| SSIM Loss | - | `--lambda_dssim` | 开 | 0.2 | 结构相似性损失 |
| **深度相关** |
| Depth Smooth | `--use_depth_smooth_loss` | `--depth_smooth_lambda` | **开** | 2.0 | 深度图平滑约束 |
| Depth L1 | `--use_depth_l1_loss` | - | 关 | - | 深度重建 L1 |
| Alpha Smooth | `--use_alpha_smooth_loss` | `--alpha_smooth_lambda` | 关 | 1.0 | Alpha 图平滑 |
| **颜色/白平衡** |
| White Balance | `--use_wb_loss` | `--wb_loss_lambda` | **开** | 0.1 | 白平衡约束（亮区 RGB 平衡）|
| Gray World | `--use_gw_loss` | `--gw_loss_lambda` | **开** | 0.1 | 灰度世界假设 |
| RGB Saturation | `--use_rgb_sat_loss` | `--sat_loss_lambda` | **开** | 2.0 | 防止过饱和 |
| Channel Ratio | `--use_channel_ratio_loss` | `--channel_ratio_lambda` | 关 | 0.05 | 通道比例均匀 |
| **暗通道/先验** |
| DCP Loss | `--use_dcp_loss` | `--dcp_loss_lambda` | **开** | 1.0 | 暗通道先验 |
| Low Percentile | `--use_lp_loss` | `--lp_loss_lambda` | 关 | 0.1 | 暗区一致性 |
| **物理约束** |
| Variance | `--use_var_loss` | `--var_loss_lambda` | 关 | 0.01 | 方差一致性（计算量大）|
| DSC Attenuation | `--use_dsc_at_loss` | `--dsc_at_lambda` | 关 | 1.0 | DeepSeeColor 衰减约束 |
| B_inf | `--use_binf_loss` | `--binf_loss_lambda` | 关 | 1.0 | 背景光约束 |
| RGB SV | `--use_rgb_sv_loss` | - | 关 | 0.01 | RGB 空间变化 |
| **正则化** |
| Regularized | `--use_regularized_loss` | `--reg_loss_epsilon` | 关 | 1e-3 | HDR/低光场景正则化 |

### 4.2 默认启用的 Loss（推荐配置）

```bash
# 这些是默认开启的，不需要显式指定
--use_depth_smooth_loss   # 深度平滑
--use_wb_loss             # 白平衡
--use_gw_loss             # 灰度世界
--use_rgb_sat_loss        # RGB 饱和度
--use_dcp_loss            # 暗通道先验
```

### 4.3 推荐的额外 Loss

```bash
# 可以尝试添加这些
--use_lp_loss --lp_loss_lambda 0.1           # 暗区一致性
--use_channel_ratio_loss --channel_ratio_lambda 0.05  # 通道比例
```

### 4.4 不推荐使用的 Loss

| Loss | 原因 |
|------|------|
| `--use_var_loss` | 计算量大，效果不明确 |
| `--use_dsc_at_loss` | 假设太强（mean=0.5 不通用）|
| `--use_binf_loss` | 仅对特定模型架构有用 |
| `--use_rgb_sv_loss` | 与其他 loss 可能冲突 |

### 4.5 调参建议

| 情况 | 建议 |
|------|------|
| SSIM 不涨 | 降低 `--sat_loss_lambda`（如 1.0）|
| 颜色偏蓝/绿 | 增加 `--wb_loss_lambda`（如 0.2）|
| 暗区有色偏 | 启用 `--use_lp_loss` |
| 训练不稳定 | 降低各 loss 的 lambda |
| 过饱和 | 增加 `--sat_loss_lambda`（如 3.0）|

---

## 5. 代码中需要修复的 detach 问题

### 5.1 dsc_at_loss 部分 (line 791)

**当前代码**:
```python
direct_reversefromgt_detached = (gt_rgb_batch - backscatter).detach()
```

**问题**: 整个表达式被 detach，backscatter 不会收到梯度

**修复建议**:
- 如果只想优化 at_model: `direct = gt_rgb_batch - backscatter.detach()`
- 如果想同时优化两个模型: `direct = gt_rgb_batch - backscatter`

### 5.2 dcp_loss 部分 (line 778)

**当前代码**:
```python
direct_reversefromgt_through_bsmodel_batch = gt_rgb_batch.detach() - backscatter_depth_detached
```

这里 `backscatter_depth_detached` 已经是 detach 过的（depth 作为输入被 detach）。
`gt_rgb_batch.detach()` 是多余的，因为 gt 本来就没有梯度。

---

## 6. 总结

1. **detach 的作用**: 切断梯度流，控制哪些参数被优化
2. **Ground truth 不需要 detach**: 因为它本来就不是模型输出
3. **新 Loss 的核心思想**:
   - WhiteBalance: 最亮像素 RGB 平衡
   - LowPercentile: 最暗像素接近零且无色偏
   - Variance: 归一化方差在不同深度一致
   - ChannelRatio: RGB 比例在空间上均匀
