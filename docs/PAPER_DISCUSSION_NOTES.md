# Paper Discussion Notes (论文讨论记录)

**目标**: ECCV 2026 投稿 (DDL: March 5, 2026)

---

## 1. Abstract 写作要点

### 已确认的写作原则

1. **不能说"introduce"物理模型** — 物理模型不是这篇论文提出的，是基于之前的工作（Jaffe-McGlamery 模型等）。应该用"integrate"或"embed"之类的措辞。

2. **不能暗示只有我们用物理模型** — SeaThru-NeRF 等其他论文也用了 physics-based 方法，区别在于具体的物理建模方式不同。我们用的是完整的 Jaffe-McGlamery + Fournier-Forand 相位函数，和 SeaThru 的物理模型不同。

3. **不要说"现有方法能做 NVS 但 restoration 有问题"** — 这个 claim 太强，去掉。

4. **保持原始写作风格** — 用户偏好自己的风格，不要过度改写。辅助修改时保留原有语气。

5. **贡献要明确具体** — 不要用笼统的"our framework achieves..."结尾，每条贡献要有实质内容。

6. **喜欢"leave-one-out"这个说法** — 描述 learned interpolation 的训练方式时使用 leave-one-out 术语。

### Abstract 关键元素

- 水下成像的挑战（wavelength-dependent absorption, scattering）
- 物理模型的 view-dependent 特性（取决于 sun-camera 相对方向）
- 核心洞察：3DGS 的相机位姿 R 天然提供了物理模型需要的信息
  - `L_cam = R @ L_world`
  - 全局学一次太阳位置，R 自动处理 view-dependent
- Per-image appearance embedding 捕捉残差变化（δθ_Z, δθ_A）
- Leave-one-out learned interpolation 解决测试时 embedding 问题
- 自监督：无需 GT clean image

---

## 2. 核心 Insight / Selling Point

### 主打叙事：Physics-Geometry Synergy

> "The sun doesn't move between frames; only the camera does. 3DGS already knows where the camera points—we simply teach it where the sun is."

- 物理模型需要光照参数 (θ_Z, θ_A)
- 光照参数在相机坐标系下取决于相机位姿 R
- 不同相机 → 不同的有效光照角度（物理上合理）
- Appearance Embedding 学习额外的 δθ 微调
- 测试时通过 Learned Interpolation 从邻居插值

### 与其他方法的区别

| 方法 | 物理模型 | 关键区别 |
|------|----------|----------|
| SeaThru-NeRF | SeaThru 物理模型 | 不同的物理方程，NeRF 架构 |
| WaterSplatting | 有水体介质建模 | 具体建模方式不同 |
| Ours | Jaffe-McGlamery + FF 相位函数 | 利用相机 R 关联物理参数，per-image embedding |

---

## 3. 贡献点梳理（论文 Contributions）

### 建议的 4 条贡献

1. **Physics-Geometry Synergy**: Camera poses in 3DGS naturally enable learning physical scattering parameters (θ_Z, θ_A) — transforming ill-posed single-image estimation into well-constrained multi-view optimization via `L_cam = R @ L_world`.

2. **End-to-End Physics Integration**: Embed a complete underwater image formation model (Jaffe-McGlamery + Fournier-Forand phase function) into 3DGS rendering pipeline, jointly optimizing scene geometry and physical parameters without preprocessing.

3. **Physics-Residual Appearance Embedding with Leave-One-Out Learned Interpolation**: Per-image embeddings output physically meaningful residuals (δθ_Z, δθ_A, δBs, δβ_D) rather than arbitrary latent codes. Test-time embeddings predicted via attention-based interpolation trained with leave-one-out strategy.

4. **State-of-the-Art Results**: Superior NVS quality on real underwater datasets with physically interpretable parameter recovery (sun direction, attenuation, backscatter).

### 完整技术亮点（47 条，详见 contributions.md）

写论文时按以下策略分配：
- **Introduction contributions**: 精简版 4 条（上面）
- **Method 详细展开**: 物理模型 (#5-12), embedding (#13-17), interpolation (#18-22), losses (#23-31)
- **Ablation 重点消融**: R vs 不用 R, 物理残差 vs 任意 latent, learned interp vs 逆距离加权, 各 loss 开关
- **Supplementary**: 训练细节 (#42-47), 可视化所有输出 (#33-41)

---

## 4. Gemini 版本分析

Gemini 生成了一版 abstract 和 intro，以下是对比分析：

### Gemini 的优点
- 提出了"Physics-Residual Appearance Embedding"这个命名，把物理残差输出和 embedding 结合成一个概念
- Introduction 结构清晰，逐段推进逻辑
- 强调了自监督（无需 GT clean image）

### Gemini 的问题
- 某些 claim 可能过强（需要实验支持）
- 命名可能过于 fancy，需要实验证明 "physics-residual" 确实比普通 embedding 好
- 部分措辞不够精准

### 可借鉴的元素
- "Physics-Residual Appearance Embedding" 命名（如果 ablation 证明物理残差优于任意 latent）
- 自监督的强调
- 输出副产品（clean image + depth + 物理参数）作为卖点

---

## 5. 公式记录

### 太阳方向公式
```latex
\mathbf{L}_{\text{cam}} = \mathbf{R} \cdot \mathbf{L}_{\text{world}}
```

其中：
```latex
\mathbf{L}_{\text{world}} = \begin{pmatrix}
\sin\theta_Z \cos\theta_A \\
\sin\theta_Z \sin\theta_A \\
\cos\theta_Z
\end{pmatrix}
```

### 水下成像方程
```latex
I = J \cdot \exp(-\beta_D \cdot z) + B_\infty \cdot (1 - \exp(-\beta_B \cdot z))
```

### Embedding MLP 输出
```latex
(\delta\theta_Z,\, \delta\theta_A,\, \delta B_s,\, \delta\beta_D) = \text{MLP}(e_i,\, \bar{z},\, \theta_Z^{\text{base}},\, \theta_A^{\text{base}})
```

---

## 6. ECCV 2026 LaTeX 相关

### 推荐 packages
```latex
% ECCV 标准
\usepackage{eccv2026}

% 数学
\usepackage{amsmath, amssymb, amsfonts}

% 图表
\usepackage{graphicx}
\usepackage{booktabs}      % 专业表格
\usepackage{multirow}
\usepackage{subcaption}    % 子图

% 格式
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{cleveref}      % 智能引用 (\cref)

% 算法（可选）
\usepackage{algorithm}
\usepackage{algorithmic}

% 其他
\usepackage{bm}            % 粗体数学符号
\usepackage{siunitx}       % 单位格式
```

### ECCV 模板来源
- 官方模板通常在 ECCV 官网发布
- 也可从 Overleaf 搜索 "ECCV 2026 template"

---

## 7. 论文结构建议

### Method Section 结构
1. **Overview / Problem Formulation**
   - 水下成像方程
   - 3DGS 基础
2. **Physics-Integrated Rendering**
   - 全局太阳方向参数化
   - 相机 R 变换
   - 衰减 + 散射计算
3. **Appearance Embedding**
   - Per-image embedding
   - 物理残差输出 (δθ)
   - Sigmoid clamping
4. **Leave-One-Out Learned Interpolation**
   - Attention-based 网络
   - 训练策略
5. **Training Objectives**
   - 重建 loss (L1 + D-SSIM)
   - 物理先验 losses (DCP, GW, Sat, WB)
   - Depth smoothness
   - Interpolation loss

### Experiment Section 结构
1. **Setup**: 数据集 (SeathruNeRF 4 scenes), metrics (PSNR/SSIM/LPIPS), baselines
2. **Comparison**: Table 1 — vs 3DGS, SeaThru-NeRF, WaterSplatting
3. **Ablation**: Table 2 — 组件消融 (w/o physical, w/o embedding, w/o R, w/o learned interp, w/o losses)
4. **Analysis**:
   - 学到的物理参数可视化（太阳方向、β_D、β_B）
   - Clean image 质量
   - Depth map 质量
5. **Qualitative Results**: 视觉对比图

---

## 8. 待确认事项

- [ ] 方法名称（Method Name）还未确定
- [ ] "Physics-Residual Appearance Embedding" 命名是否采用（需 ablation 支持）
- [ ] 是否需要和 WaterSplatting 做定量对比（取决于能否复现）
- [ ] SeaThru-NeRF 结果是直接引用论文还是自己复现
- [ ] 消融表的最终内容（取决于实验结果）
