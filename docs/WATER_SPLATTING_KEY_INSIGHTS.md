# Water-Splatting 核心技术分析与借鉴方案

## 论文关键指标

**性能表现**（SeaThru-NeRF数据集）：
- Curasao场景: PSNR **32.672**, SSIM **0.957**
- 平均训练时间: **9.4分钟** (vs SeaThru-NeRF 10小时)
- 渲染速度: **41.8 FPS** (vs SeaThru-NeRF 0.07 FPS)

---

## 一、达到0.95+ SSIM的核心技术

### 1. **Regularized D-SSIM Loss (最关键！)**

这是Water-Splatting最重要的创新，直接提升SSIM。

**论文第4页公式20-21**：
```python
# 像素级权重
W = {w_i,j}, 其中 w_i,j = (sg(ŷ_i,j) + ε)^(-1)

# Regularized L1
LReg-L1 = |W ⊙ (ŷ - y)|

# Regularized D-SSIM (关键！)
LReg-DSSIM = D-SSIM(W ⊙ y, W ⊙ ŷ)

# 最终损失
LReg = (1 - λ) * LReg-L2 + λ * LReg-DSSIM
```

**为什么有效？**
- 权重 `W` 给暗区更高的权重，让网络平等对待亮暗区域
- **对SSIM也应用归一化**，这是和代码中 `reg_l1` 不同的地方
- 论文强调：对3DGS来说，frame-level的正则化比pixel-level更重要

**Ablation Study证明效果**（论文表3）：
```
配置                    PSNR    SSIM    LPIPS
L1 + DSSIM            29.219  0.915   0.161
L1 + LReg-DSSIM       29.574  0.929   0.121  ← SSIM提升0.014
LReg-L2 + LReg-DSSIM  29.687  0.930   0.119  ← 最佳配置
```

**关键发现**：引入 `LReg-DSSIM` 后，SSIM从0.915 → 0.929，这是**最显著的提升**！

---

### 2. **简化的介质建模**

**论文第3.2节（公式15-18）**：

渲染方程：
```
C(r) = Σ C_obj_i(r) + Σ C_med_i(r) + C_med_∞(r)

其中：
C_obj_i(r) = T_obj_i × α_i × c_i × exp(-σ_attn × s_i)
C_med_i(r) = T_obj_i × c_med × [exp(-σ_bs × s_{i-1}) - exp(-σ_bs × s_i)]
```

**关键点**：
- 物体和介质分开渲染，最后**相加**（不是复杂的物理变换）
- `σ_attn` 和 `σ_bs` 通过MLP学习（不是物理公式约束）
- **每像素只查询一次**介质MLP（不是沿射线多次采样）

**介质MLP架构**（论文第4节）：
```python
# 输入：球谐编码的射线方向
Input: SH_encoding(ray_direction)

# 网络：2层MLP，128隐藏单元
MLP: 2 linear layers, 128 hidden units, Sigmoid activation

# 输出：
c_med: Sigmoid激活 (介质颜色)
σ_attn: Softplus激活 (衰减系数)
σ_bs: Softplus激活 (后向散射系数)
```

对比你的代码：
- **你的**: BackscatterNet + AttenuationNet（多个网络）
- **他们的**: 单个MLP输出9个值
- **优势**: 更简单，更快，参数更少

---

### 3. **训练技巧**

**论文第4节实现细节**：

1. **Opacity管理**：
   - 每500步重置opacity为0.5（vs 你的3000步）
   - 每100步剪枝opacity < 0.5的高斯球
   - 阈值设为0.5（鼓励建模不透明物体）

2. **优化器重置**：
   - 每次densification和pruning后，**重置Adam优化器的移动平均**
   - 确保后续迭代的独立性

3. **无warmup循环**：
   - 没有你代码中的3000次预热循环
   - 直接端到端训练

---

## 二、对比分析：你的代码 vs Water-Splatting

| 特性 | DeScatterSplat (你的) | Water-Splatting |
|------|---------------------|----------------|
| **训练迭代** | 30,000 | 15,000 |
| **预热循环** | 3,000次 (1000+2000) | 无 |
| **介质建模** | BackscatterNet + AttenuationNet | 单MLP (9输出) |
| **损失函数** | L1 + SSIM + 多个物理损失 | LReg-L2 + LReg-DSSIM |
| **SSIM处理** | 标准SSIM | **归一化SSIM** |
| **训练时间** | 10+小时 | ~10分钟 |

---

## 三、可以立即借鉴的技术（按重要性排序）

### 方案1：实现 Regularized D-SSIM (最重要！)

**预期提升**: SSIM +0.01~0.02

这是最关键的改动，论文证明能显著提升SSIM。

**实现步骤**：

1. 在 `train.py` 中修改损失计算：

```python
# 原来：
Ll1 = l1_loss(image, gt_image)
loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

# 改为：
# 计算像素级权重（阻止梯度回传到weight）
with torch.no_grad():
    W = 1.0 / (image.detach() + 1e-3)  # [3, H, W]

# Regularized L2 loss
LReg_L2 = (((gt_image - image) / (image.detach() + 1e-3)) ** 2).mean()

# Regularized D-SSIM loss
# 对gt和pred都应用权重W
gt_weighted = W * gt_image
pred_weighted = W * image
LReg_DSSIM = 1.0 - ssim(pred_weighted, gt_weighted)

# 最终损失
loss = (1.0 - opt.lambda_dssim) * LReg_L2 + opt.lambda_dssim * LReg_DSSIM
```

2. 在 `arguments/__init__.py` 添加开关：
```python
self.use_regularized_loss = False  # 启用Regularized Loss
```

**为什么这个最重要？**
- 论文的Ablation Study明确证明：这是SSIM提升的最大贡献
- 改动最小，只需要修改损失函数
- 不改变模型架构，不影响现有训练好的checkpoint

---

### 方案2：优化Opacity管理

**预期提升**: 训练稳定性，可能轻微提升指标

**改动**：

在 `train.py` 中：
```python
# 原来：
if iteration % opt.opacity_reset_interval == 0:  # 3000步
    reset_opacity(...)

# 改为：
if iteration % 500 == 0:  # 每500步重置
    gaussians.reset_opacity()

# 每100步剪枝
if iteration % 100 == 0:
    gaussians.prune_points(min_opacity=0.5)  # 阈值提高到0.5
```

---

### 方案3：简化介质MLP (工作量较大)

**预期提升**: 训练速度2-3倍，SSIM可能略有提升

**改动**：

在 `models_physical.py` 中创建新的 `SimpleMediumNet`：

```python
class SimpleMediumNet(nn.Module):
    """Water-Splatting风格的单MLP介质网络"""
    def __init__(self):
        super().__init__()

        # 球谐编码（4阶）
        self.direction_encoding = SHEncoding(levels=4)

        # 简单的2层MLP
        self.mlp = nn.Sequential(
            nn.Linear(self.direction_encoding.get_out_dim(), 128),
            nn.Sigmoid(),
            nn.Linear(128, 9)  # 输出9个值
        )

    def forward(self, ray_direction):
        """
        输入: ray_direction [B, 3]
        输出:
            - c_med [B, 3]: 介质颜色
            - sigma_attn [B, 3]: 衰减系数
            - sigma_bs [B, 3]: 后向散射系数
        """
        encoded = self.direction_encoding(ray_direction)
        out = self.mlp(encoded)  # [B, 9]

        c_med = torch.sigmoid(out[:, 0:3])
        sigma_attn = F.softplus(out[:, 3:6])
        sigma_bs = F.softplus(out[:, 6:9])

        return c_med, sigma_attn, sigma_bs
```

---

### 方案4：移除冗余物理损失

**预期提升**: 训练速度提升，可能提升SSIM（过度约束有害）

**改动**：

在训练脚本中：
```bash
--use_wb_loss ^
--wb_loss_lambda 0.0 ^   # 关闭
--use_dcp_loss ^
--dcp_loss_lambda 0.0 ^  # 关闭
--use_gw_loss ^
--gw_loss_lambda 0.0 ^   # 关闭
--use_rgb_sat_loss ^
--sat_loss_lambda 0.0 ^  # 关闭
```

**论文证据**：Water-Splatting只用了 `LReg-L2 + LReg-DSSIM`，没有任何额外的物理损失，却达到了0.95+ SSIM。

---

## 四、推荐实施路线

### 第一阶段：最小改动，验证效果 (1-2小时)

1. ✅ 实现 `Regularized D-SSIM` 损失
2. ✅ 关闭所有物理损失（lambda设为0）
3. ✅ 减少迭代到15k
4. ✅ 启用 `--skip_seathru_warmup`

创建 `train_15k_reg_dssim.bat`:
```batch
%PYTHON_EXE% train.py ^
    --source_path %DATASET_PATH% ^
    --model_path %OUTPUT_PATH% ^
    --eval ^
    --do_seathru ^
    --use_physical_model ^
    --use_regularized_loss ^
    --seathru_from_iter 2000 ^
    --iterations 15000 ^
    --skip_seathru_warmup ^
    --use_wb_loss ^
    --wb_loss_lambda 0.0 ^
    --use_dcp_loss ^
    --dcp_loss_lambda 0.0 ^
    --use_gw_loss ^
    --gw_loss_lambda 0.0 ^
    --use_rgb_sat_loss ^
    --sat_loss_lambda 0.0 ^
    --exp train_15k_reg_dssim
```

**预期效果**：
- 训练时间: 10+小时 → ~3-4小时
- SSIM: 可能提升0.01-0.02

---

### 第二阶段：优化训练策略 (2-3小时)

1. ✅ 修改opacity重置间隔（3000 → 500）
2. ✅ 修改剪枝间隔和阈值
3. ✅ 在densification后重置Adam优化器

---

### 第三阶段：架构简化 (1-2天)

1. ✅ 实现 `SimpleMediumNet` 替换现有双网络
2. ✅ 修改渲染方程为加法形式
3. ✅ 测试端到端效果

---

## 五、核心结论

**Water-Splatting达到0.95 SSIM的秘诀**：

1. **Regularized D-SSIM Loss** (最关键，贡献最大)
2. **简化的介质建模** (单MLP，每像素查询一次)
3. **无冗余约束** (只用主损失，无物理损失)
4. **更少的迭代** (15k vs 30k)
5. **频繁的opacity管理** (500步 vs 3000步)

**最值得立即实施的**：
- ✅ 实现 Regularized D-SSIM (改几十行代码，效果最明显)
- ✅ 关闭冗余物理损失 (改配置文件，立即见效)
- ✅ 减少迭代次数 (训练时间减半)

**论文关键引用**：
- 第4页："LReg-DSSIM prioritizes structural similarity and perceptual fidelity, particularly in dark regions where human perception is more sensitive."
- 第7页表3：引入LReg-DSSIM后，SSIM从0.915提升到0.929
- 论文强调："Integrating regularization into the LReg-DSSIM formulation becomes particularly critical for 3DGS optimization"

---

## 六、代码对比：关键差异

### Water-Splatting (简洁高效)
```python
# 损失函数
W = 1 / (pred.detach() + 1e-3)
LReg_L2 = (((gt - pred) / (pred.detach() + 1e-3)) ** 2).mean()
LReg_DSSIM = DSSIM(W * gt, W * pred)
loss = (1 - λ) * LReg_L2 + λ * LReg_DSSIM

# 介质网络
medium_output = MLP(direction)  # 9个输出
c_med = sigmoid(output[0:3])
σ_attn = softplus(output[3:6])
σ_bs = softplus(output[6:9])

# 渲染
rgb = rgb_object + rgb_medium
```

### DeScatterSplat (复杂)
```python
# 损失函数
loss = L1 + λ_dssim * SSIM
     + λ_wb * wb_loss
     + λ_dcp * dcp_loss
     + λ_gw * gw_loss
     + λ_sat * sat_loss

# 介质网络
B_inf = BackscatterNet(...)
β_d = AttenuationNet(...)

# 渲染（物理模型）
J = (I - B_inf * (1 - t)) / max(t, t0)
```

**结论**：简单 = 更好。Water-Splatting用更简单的方法达到了更好的效果。
