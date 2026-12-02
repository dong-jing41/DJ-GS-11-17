# Per-Image Appearance Embedding 完整公式说明

> 用于画主图和写论文 Method Section 的参考文档。
> 所有公式均已和代码 `deepseecolor/models_physical.py` 逐行验证。

---

## 为什么需要 Per-Image Embedding？

水下场景中，光照经过水体后到达不同相机的路径不同。同一个太阳，拍摄方向不同、水深不同，看到的散射和衰减效果就不同。我们的物理模型需要知道**"光从哪个方向来"**才能算出正确的散射/衰减，但每张图片看到的光方向是不一样的。

此外，仅靠几何关系还不够——现实中每张图拍摄时水体浑浊度、浮游生物密度、微小的光线变化都不同。Per-image embedding 就是用来捕捉这些**几何之外的 per-image 差异**。

**核心想法：一个全局太阳 + 每张图的微调。**

---

## 总览流程

```
全局太阳方向 (θ_Z^w, θ_A^w)           ← Step 0: 两个可学习标量，所有图片共享
        │
        ▼
    球面→直角坐标 L_world               ← Step 1: 变成三维单位向量
        │
        ▼
    相机旋转变换 L_cam = R_i × L_world  ← Step 2a: 每张图不同的 R_i
        │
        ▼
    反解基础角度 (θ_Z^base, θ_A^base)   ← Step 2b: 几何决定，不需要学习
        │
        ├────────────────────┐
        ▼                    ▼
   e_i (32D)       [z̄, θ_Z^base/90, θ_A^base/360]    ← Step 3, 4
        │                    │
        └─────────┬──────────┘
                  ▼
          MLP: 35 → 64 → 64 → 2                       ← Step 5: 共享权重
                  │
                  ▼
          Sigmoid 软限幅 → (δθ_Z, δθ_A)                ← Step 6: 有界输出
                  │
                  ▼
          θ_final = θ_base + δθ                         ← Step 7: 最终光照角度
                  │
                  ▼
          送入物理模型 → 衰减 & 散射计算
```

**信息流一句话概括**：
```
全局太阳(θ_Z^w, θ_A^w) → 相机旋转R_i → base角度 → + δθ(来自embedding+MLP) → final角度 → 物理模型
```

---

## Step 0: 全局可学习参数

两个标量，**所有图片共享**，通过训练学出：

| 参数 | 符号 | 含义 | 范围 |
|------|------|------|------|
| 太阳天顶角 | θ_Z^world | 太阳与 Y 轴（竖直向上）的夹角 | [0°, 180°] |
| 太阳方位角 | θ_A^world | 太阳在 XZ 平面的投影角度 | [0°, 360°] |

**物理含义**：太阳在水面上方的位置。
- 0° 天顶角 = 太阳在正头顶
- 90° 天顶角 = 太阳在地平线
- 方位角 0° = 正北，90° = 正东

这两个参数在代码里是 `nn.Parameter`，初始化为某个值，然后跟着整个训练一起优化。因为太阳只有一个，所以所有图片共享。

**代码位置**: `BackscatterNetPhysical.__init__()` 中的 `self.theta_Z` 和 `self.theta_A`

---

## Step 1: 球面坐标 → 世界坐标系光方向向量

两个角度只是一种表示方式，物理上太阳方向是一个三维单位向量。转换公式（Y 轴朝上的球面坐标约定）：

```
            ┌ sin(θ_Z) · sin(θ_A) ┐     ← X 分量
L_world  =  │ cos(θ_Z)             │     ← Y 分量 (竖直方向)
            └ sin(θ_Z) · cos(θ_A) ┘     ← Z 分量
```

**举例理解**：
- θ_Z = 0°（太阳在正头顶）：sin(0)=0, cos(0)=1 → L_world = [0, 1, 0]，竖直向上
- θ_Z = 90°, θ_A = 0°（太阳在地平线正北）：L_world = [0, 0, 1]
- θ_Z = 90°, θ_A = 90°（太阳在地平线正东）：L_world = [1, 0, 0]

**代码** (`models_physical.py:39-43`):
```python
L_world = torch.stack([
    torch.sin(theta_Z_rad) * torch.sin(theta_A_rad),  # X
    torch.cos(theta_Z_rad),                            # Y (up)
    torch.sin(theta_Z_rad) * torch.cos(theta_A_rad)   # Z
]).squeeze().to(device)
```

---

## Step 2: 相机旋转变换

这一步是**最关键的物理洞察**。

每张图片 i 是从不同角度拍的，COLMAP 给了我们每张图片的相机旋转矩阵 R_i（3×3，world-to-camera 变换）。

### 2a. 变换到相机坐标系

```
L_cam = R_i · L_world       (3×3 矩阵乘 3×1 向量)
```

**物理含义**：站在相机的视角看，太阳在哪个方向？
- 如果相机朝北拍，太阳在东边，那 L_cam 就指向相机的右边
- 如果相机朝东拍，太阳就在正前方
- 如果相机朝南拍，太阳在左边

**代码** (`models_physical.py:47-48`):
```python
camera_R = camera_R.to(device).float()
L_cam = camera_R @ L_world
```

### 2b. 反解相机坐标系下的角度

先归一化（虽然理论上已经是单位向量，但 +1e-8 防止数值误差导致 NaN）：

```
L̂_cam = L_cam / (||L_cam|| + ε)
```

然后反解角度（直角坐标 → 球面坐标）：

```
θ_Z^base = arccos( clamp(L̂_cam[1], -1, 1) ) × 180/π

θ_A^base = atan2( L̂_cam[0],  L̂_cam[2] ) × 180/π

if θ_A^base < 0:
    θ_A^base += 360°
```

- arccos 的输入 clamp 到 [-1, 1] 防止浮点误差导致 NaN
- atan2 输出范围 [-180°, 180°]，加 360° 确保方位角在 [0°, 360°]

**代码** (`models_physical.py:53-60`):
```python
L_cam_normalized = L_cam / (torch.norm(L_cam) + 1e-8)
theta_Z_cam = torch.acos(torch.clamp(L_cam_normalized[1], -1.0, 1.0)) * 180.0 / math.pi
theta_A_cam = torch.atan2(L_cam_normalized[0], L_cam_normalized[2]) * 180.0 / math.pi
if theta_A_cam < 0:
    theta_A_cam = theta_A_cam + 360.0
```

### 结果

每张图片 i 得到一组自己的 **(θ_Z^base_i, θ_A^base_i)**。不同图片因为 R_i 不同，base 角度也不同。**这完全由几何决定，不需要学习。**

**关键洞察**: 同一个太阳方向 (θ_Z^world, θ_A^world)，不同相机朝向 R_i → 不同的 base 角度。这是物理上自然的：相机朝左拍和朝右拍，太阳相对方向当然不同。

---

## Step 3: Per-Image Embedding

每张训练图 i 分配一个**可学习的 32 维向量**：

```
e_i ∈ ℝ^32      (i = 1, 2, ..., N，N = 训练图数量)
```

存储在 `nn.Embedding(N, 32)` 查找表中，初始化为很小的随机值 N(0, 0.01)。

### Embedding 的本质：表征每张图的"浮动"

**这个 embedding 到底在干什么？** 它是一个**per-image 的可学习隐码（latent code）**，表征每张图片相对于全局平均情况的浮动/差异。具体来说：

全局太阳方向 + 相机旋转只能建模**几何上的**光照变化（不同相机朝向看到的太阳方向不同）。但现实中还有大量**非几何的 per-image 差异**，比如：
- 水体浑浊度可能不同（刚好有鱼游过、搅动沉积物）
- 浮游生物密度不同
- 微小的光线变化（云层遮挡、水面波动导致焦散变化）
- 相机曝光/白平衡差异
- 不同水深处的散射特性差异

这些差异无法从相机姿态推算出来，但会导致同一个太阳方向在不同图片上产生不同的视觉效果。**embedding e_i 就是用来编码这些 per-image 浮动的**——通过 MLP，它被转化为角度调整量 δθ，从而让每张图有自己微调后的光照参数。

**类比理解**：
- 全局太阳 (θ_Z^w, θ_A^w) → "平均情况下太阳在哪"
- 相机旋转 R_i → "这个相机朝向，几何上应该看到太阳在哪"（base 角度）
- embedding e_i → "这张图的实际拍摄条件和平均情况有什么不同"（微调量 δθ）

**初始化为什么要小（std=0.01）？** 因为我们希望一开始 embedding 几乎不起作用（δθ ≈ 0），让模型先学好全局太阳方向，然后 embedding 再慢慢学出每张图的微调。如果初始化太大，可能一上来就把全局太阳方向带偏。

**代码** (`models_physical.py:308, 339`):
```python
self.embeddings = nn.Embedding(num_images, embed_dim)
nn.init.normal_(self.embeddings.weight, mean=0.0, std=0.01)
```

---

## Step 4 & 5: MLP 输入 → 输出（核心转换）

这是整个 pipeline 的核心：一个 MLP 把 per-image 信息转换成光照角度的调整量。

### MLP 的完整输入输出总结

```
┌──────────────────────────────────────────────────────────┐
│                    MLP 输入 (35D)                          │
│                                                           │
│  ┌─────────────────────┐  ┌───┐  ┌──────┐  ┌──────┐     │
│  │  e_i (32D)          │  │z̄ │  │θZ/90 │  │θA/360│     │
│  │  per-image embedding│  │1D │  │ 1D   │  │ 1D   │     │
│  │  (可学习)            │  │   │  │      │  │      │     │
│  └─────────────────────┘  └───┘  └──────┘  └──────┘     │
│            ↓                ↓        ↓         ↓          │
│         concat → [35D 向量]                               │
│            ↓                                              │
│    ┌──────────────────┐                                   │
│    │ Linear(35→64)    │                                   │
│    │ ReLU             │                                   │
│    │ Linear(64→64)    │  ← 所有图片共享同一组权重          │
│    │ ReLU             │                                   │
│    │ Linear(64→2)     │  ← 小初始化 N(0,0.01)            │
│    └──────────────────┘                                   │
│            ↓                                              │
│                    MLP 输出 (2D)                           │
│                                                           │
│       r = (r_Z, r_A)   两个无界实数 ∈ (-∞, +∞)           │
│       → 经 sigmoid 限幅后变成 (δθ_Z, δθ_A)               │
└──────────────────────────────────────────────────────────┘
```

### 输入各分量详解

```
x = [ e_i,  z̄,  θ_Z^base/90,  θ_A^base/360 ]  ∈ ℝ^35
      ----  --  -----------  ------------
      32D   1D     1D            1D
```

| 分量 | 维度 | 数值范围 | 含义 | 为什么需要 |
|------|:----:|:--------:|------|-----------|
| e_i | 32 | 初始≈0，训练后约±0.1 | 这张图独有的可学习表示 | 编码 per-image 环境浮动（核心输入） |
| z̄ | 1 | 取决于场景深度 | 当前渲染深度图的均值 | 告诉网络"场景大概多深"，深度越大水体效果越强 |
| θ_Z^base / 90 | 1 | [0, ~2] | 归一化天顶角 | 让网络知道这个相机看到的 base 太阳高度 |
| θ_A^base / 360 | 1 | [0, 1] | 归一化方位角 | 让网络知道这个相机看到的 base 太阳方位 |

**重要细节**：
- z̄ 是 **detach** 的（`torch.no_grad()`），不会把梯度传回深度渲染。这是为了防止 embedding 网络影响 3DGS 的几何学习。
- θ_Z / 90 和 θ_A / 360 是归一化，让数值范围和 embedding 量级接近，方便网络学习。

### 输出详解

```
r = (r_Z, r_A) ∈ ℝ^2      两个无界实数
```

| 输出 | 含义 | 经 sigmoid 限幅后 |
|------|------|------------------|
| r_Z | 天顶角调整的原始值 | δθ_Z ∈ [-20°, +20°] |
| r_A | 方位角调整的原始值 | δθ_A ∈ [-90°, +90°] |

**直觉**：MLP 看到 embedding + 深度 + base角度，输出"这张图的光照应该往哪个方向微调、调多少"。

### MLP 的数学表达

三层全连接网络，**所有图片共享同一组权重**：

```
h₁ = ReLU( W₁ · x + b₁ )       W₁ ∈ ℝ^{64×35}     → h₁ ∈ ℝ^64
h₂ = ReLU( W₂ · h₁ + b₂ )     W₂ ∈ ℝ^{64×64}     → h₂ ∈ ℝ^64
r  = W₃ · h₂ + b₃              W₃ ∈ ℝ^{2×64}      → r ∈ ℝ^2
```

注意最后一层**没有激活函数**，输出是无界的 (-∞, +∞)。下一步的 sigmoid 负责把它压到有界范围。

**关键初始化策略**：最后一层 W₃ 用 N(0, 0.01) 初始化，b₃ 初始化为 0。
- 这意味着训练初期 r ≈ 0，也就是 δθ ≈ 0，网络一开始不做调整
- 这很重要——让全局太阳方向先收敛，再慢慢学 per-image 的微调
- 前两层用默认的 Kaiming 初始化

**代码** (`models_physical.py:437-456` 输入拼接, `318-324` MLP定义, `347-349` 初始化):
```python
# 输入拼接
with torch.no_grad():
    depth_mean = depth.mean().unsqueeze(0)
input_parts = [embed.squeeze(0), depth_mean]

norm_theta_Z = (base_theta_Z_cam / 90.0).unsqueeze(0)
norm_theta_A = (base_theta_A_cam / 360.0).unsqueeze(0)
input_parts.extend([norm_theta_Z, norm_theta_A])

physical_input = torch.cat(input_parts).unsqueeze(0)  # [1, 35]

# MLP 定义
self.physical_mlp = nn.Sequential(
    nn.Linear(physical_input_dim, hidden_dim),   # 35 → 64
    nn.ReLU(inplace=True),
    nn.Linear(hidden_dim, hidden_dim),           # 64 → 64
    nn.ReLU(inplace=True),
    nn.Linear(hidden_dim, 2),                    # 64 → 2  (无激活函数！)
)
# 关键：最后一层小初始化，确保初始 δθ ≈ 0
nn.init.normal_(self.physical_mlp[-1].weight, mean=0.0, std=0.01)
nn.init.zeros_(self.physical_mlp[-1].bias)

# 前向传播
physical_out = self.physical_mlp(physical_input)       # [1, 2]
r_Z = physical_out[0, 0]   # 无界实数
r_A = physical_out[0, 1]   # 无界实数
```

---

## Step 6: Sigmoid 软限幅

这一步是设计上**最精巧的部分**。我们不希望网络输出任意大的角度偏移（那没有物理意义），但又不想用 hard clamp（梯度会断，落在 clamp 边界上就学不动了）。

### 公式

```
δθ_Z = S_Z × ( 2σ(r_Z) - 1 )      ∈ [-S_Z, +S_Z]
δθ_A = S_A × ( 2σ(r_A) - 1 )      ∈ [-S_A, +S_A]
```

其中 σ(x) = 1/(1+e^{-x}) 是 sigmoid 函数。默认 **S_Z = 20°，S_A = 90°**。

### 映射过程分解

```
r (无界实数)
  → σ(r) ∈ (0, 1)            sigmoid 压缩
  → 2σ(r) - 1 ∈ (-1, +1)    平移到零中心
  → S × (2σ(r) - 1) ∈ (-S, +S)  放大到目标范围
```

所以 **δθ_Z 永远不会超过 ±20°，δθ_A 永远不会超过 ±90°**。
物理上这很合理：每张图的光照角度不应该和全局太阳方向差太多。

### 数值示例 (S_Z = 20°)

| MLP 输出 r_Z | σ(r_Z) | 2σ-1 | 最终 δθ_Z |
|:---:|:---:|:---:|:---:|
| -3.0 | 0.047 | -0.906 | **-18.1°** (接近下界) |
| -1.0 | 0.269 | -0.462 | **-9.2°** |
| 0.0 | 0.500 | 0.000 | **0.0°** (不调整) |
| +1.0 | 0.731 | +0.462 | **+9.2°** |
| +3.0 | 0.953 | +0.906 | **+18.1°** (接近上界) |

可以看到：
- r=0 时完全不调整（初始状态）
- r 越大/越小，调整越多，但永远不会超过 ±20°
- 梯度在所有位置都存在，不会出现 dead gradient
- 接近边界时梯度自然变小（sigmoid 饱和），防止过调

### 为什么用 sigmoid 而不是 tanh？

效果完全等价：S × (2σ(x) - 1) = S × tanh(x/2)。代码中选择 sigmoid 写法，梯度行为相同。

**代码** (`models_physical.py:461-466`):
```python
raw_Z = physical_out[0, 0]
raw_A = physical_out[0, 1]
delta_theta_Z = self.zenith_scale * (2 * torch.sigmoid(raw_Z) - 1)
delta_theta_A = self.azimuth_scale * (2 * torch.sigmoid(raw_A) - 1)
```

---

## Step 7: 最终角度

直接把 base 角度和调整量加起来：

```
θ_Z^final = θ_Z^base + δθ_Z
θ_A^final = θ_A^base + δθ_A
```

这组 (θ_Z^final, θ_A^final) 就是**这张图片实际使用的光照方向角度**，送入物理水下成像模型去计算每个像素的散射（backscatter）和衰减（attenuation）。

**梯度流向**：
```
重建loss → 物理模型 → θ_final → δθ → MLP权重 + embedding e_i → 更新
                              → θ_base → L_world → 全局太阳(θ_Z^w, θ_A^w) → 更新
```

也就是说，重建 loss 同时优化：
1. 全局太阳方向 (θ_Z^world, θ_A^world)
2. 每张图的 embedding e_i
3. MLP 的共享权重 W₁, W₂, W₃

---

## Step 8: 测试时 — Leave-One-Out Learned Interpolation

### 问题

训练图每张都有自己的 e_i，但**测试图没有 embedding**（测试图在训练时从未见过）。测试时需要一种方法来估计测试相机的 embedding。

### 简单方法（逆距离加权）

最简单的方式是用距离加权平均：ê = Σ(w_j × e_j) / Σ(w_j)，其中 w_j = 1/d_j。但这只看"有多远"，忽略了方向信息和更复杂的空间关系。

### 我们的方法：Learned Interpolation Network

用一个小型注意力网络来学习如何从邻居 embedding 预测当前相机的 embedding。

### 8a. 找到 K 个最近邻

给定测试相机位置 T_query，计算它到所有训练相机的欧氏距离，取最近的 **K=5** 个训练相机。

### 8b. 构造每个邻居的特征向量

对每个邻居 j (j = 1, ..., K)：

```
Δp_j = T_j - T_query          ← 相对位置向量 ∈ ℝ^3
d_j  = ||Δp_j||               ← 欧氏距离 (标量)
p̂_j  = Δp_j / (d_j + ε)      ← 归一化方向 ∈ ℝ^3
```

拼接成邻居特征向量：

```
f_j = [ e_j,  p̂_j,  d_j ]  ∈ ℝ^36
       ----  ----  ----
       32D    3D    1D
```

**为什么要归一化方向和距离分开？** 因为"邻居在哪个方向"和"邻居有多远"是两个独立的信息。合在一起 (Δp_j) 的话，近的邻居方向信息被缩小了，远的被放大了，不利于网络学习。

**代码** (`models_physical.py:978-991`):
```python
rel_pos = neighbor_Ts - query_T.unsqueeze(0)          # [k, 3]
dists = torch.norm(rel_pos, dim=1, keepdim=True)      # [k, 1]
rel_pos_normalized = rel_pos / (dists + 1e-8)         # [k, 3]
neighbor_features = torch.cat([
    neighbor_embeds, rel_pos_normalized, dists
], dim=1)                                              # [k, 36]
```

### 8c. Encoder（编码器）

每个邻居**独立地**过同一个两层 MLP：

```
g_j = ReLU( W₅ · ReLU( W₄ · f_j + b₄ ) + b₅ )  ∈ ℝ^64
```

W₄ ∈ ℝ^{64×36}, W₅ ∈ ℝ^{64×64}。5 个邻居共享同一组 encoder 权重，得到 5 个 64 维的隐藏表示 g₁, g₂, ..., g₅。

**代码** (`models_physical.py:927-932, 994`):
```python
self.neighbor_encoder = nn.Sequential(
    nn.Linear(embed_dim + 4, hidden_dim),   # 36 → 64
    nn.ReLU(inplace=True),
    nn.Linear(hidden_dim, hidden_dim),      # 64 → 64
    nn.ReLU(inplace=True),
)
encoded = self.neighbor_encoder(neighbor_features)     # [k, 64]
```

### 8d. Multi-Head Attention（多头注意力）

这是替代简单逆距离加权的核心。用 **4 头注意力**来自适应地决定每个邻居的权重：

```
query = mean(g₁, ..., g_K)   ∈ ℝ^64     ← 所有邻居均值作为 query
key   = [g₁, ..., g_K]      ∈ ℝ^{K×64}  ← 所有邻居作为 key
value = [g₁, ..., g_K]      ∈ ℝ^{K×64}  ← 所有邻居作为 value

o, w = MultiHeadAttention(query, key, value)
       o ∈ ℝ^64    ← 加权输出
       w ∈ ℝ^K     ← 注意力权重 (可视化哪个邻居贡献最大)
```

**为什么比逆距离加权好？**
- 逆距离加权只看"有多远"
- 注意力机制能同时学到"哪个方向的邻居更有参考价值"
- 例如：两个相邻的相机朝向差不多，它们的 embedding 应该很相似，注意力机制能学到给朝向类似的邻居更高权重
- 注意力权重 w 加起来等于 1，可以可视化来理解网络在关注哪些邻居

**代码** (`models_physical.py:997-1002`):
```python
query = encoded.mean(dim=1, keepdim=True)              # [1, 1, 64]
attn_out, attn_weights = self.attention(
    query, encoded, encoded
)                                                       # [1, 1, 64], [1, 1, k]
```

### 8e. Decoder（解码器）

把注意力输出解码回 embedding 空间：

```
ê_query = W₇ · ReLU( W₆ · o + b₆ ) + b₇  ∈ ℝ^32
```

这个 ê_query 就是预测出来的 32D embedding，可以直接送进 Step 4 的 MLP 继续走完 Step 5-7，算出测试图的 (δθ_Z, δθ_A)。

**代码** (`models_physical.py:942-946, 1005`):
```python
self.decoder = nn.Sequential(
    nn.Linear(hidden_dim, hidden_dim),      # 64 → 64
    nn.ReLU(inplace=True),
    nn.Linear(hidden_dim, embed_dim),       # 64 → 32
)
predicted_embed = self.decoder(attn_out.squeeze(1))    # [1, 32]
```

### 8f. Leave-One-Out 训练策略

测试时才用 interpolation，但训练时怎么训练这个 interpolation 网络？

**留一法（Leave-One-Out）**：训练时，对每张训练图 i：
1. 假装图 i 是"测试图"，遮住它的 embedding
2. 用其余 K=5 个最近邻的 embedding 通过 interpolation 网络预测 ê_i
3. 用真实的 e_i 作为监督信号，计算 loss：

```
L_interp = ||ê_i - e_i||₂²
```

总 loss 加权:
```
loss_total = loss_recon + λ_interp × L_interp
```

默认 **λ_interp = 0.5**。

**巧妙之处**：训练时既在优化每张图的真实 embedding e_i，又在训练 interpolation 网络学会从邻居预测 embedding。两者同步进行、互相促进。

---

## 完整参数汇总

| 参数 | 默认值 | 命令行 flag | 说明 |
|------|:------:|------------|------|
| embed_dim | 32 | `--embed_dim` | embedding 向量维度 |
| zenith_scale (S_Z) | 20° | `--zenith_scale` | δθ_Z 的最大范围 |
| azimuth_scale (S_A) | 90° | `--azimuth_scale` | δθ_A 的最大范围 |
| K (邻居数) | 5 | `--interp_k` | interpolation 用几个邻居 |
| λ_interp | 0.5 | `--interp_loss_lambda` | interpolation loss 权重 |
| hidden_dim | 64 | `--interp_hidden_dim` | interpolation 网络隐藏层维度 |
| num_heads | 4 | `--interp_num_heads` | 注意力头数 |

---

## 主图建议标注

画主图时建议标注以下关键信息：

1. **全局参数**: "Learnable global sun direction (θ_Z, θ_A)" — 只学一次，所有图共享
2. **R 变换**: "L_cam = R_i × L_world" — 每个相机不同的 base 角度（几何决定）
3. **Embedding**: "Per-image learnable embedding e_i ∈ ℝ^32" — 捕捉环境微扰
4. **MLP**: "Shared MLP: 35→64→64→2" — 共享权重，输出无界
5. **Sigmoid**: "Bounded output: δθ_Z ∈ [-20°, +20°]" — 物理上有意义的残差
6. **残差加法**: "θ_final = θ_base + δθ" — 最终送入物理模型
7. **测试时插值**: "Leave-one-out learned interpolation (K=5, attention-based)"

### 建议的图示分区

```
┌─────────────────────────────────────────────────────────────┐
│                     Training Pipeline                        │
│                                                              │
│  ┌──────────┐     ┌──────────┐     ┌────────────────────┐   │
│  │ Global   │     │ Camera   │     │ Per-Image          │   │
│  │ Sun Dir  │────→│ Rotation │────→│ Embedding + MLP    │   │
│  │ (θZ,θA)  │     │ R_i      │     │ → δθ (bounded)     │   │
│  └──────────┘     └──────────┘     └────────────────────┘   │
│       ↑                                      ↓               │
│   Learnable              θ_final = θ_base + δθ              │
│   (shared)                       ↓                           │
│                          Physical Model                      │
│                    (Backscatter + Attenuation)               │
├─────────────────────────────────────────────────────────────┤
│                     Test Pipeline                            │
│                                                              │
│  ┌──────────────────────────────────────────────┐            │
│  │ K=5 Nearest Neighbor Embeddings              │            │
│  │    → Encoder → Attention → Decoder           │            │
│  │    → Predicted ê_query                       │            │
│  └──────────────────────────────────────────────┘            │
│       ↓ (replaces e_i, rest of pipeline same)                │
└─────────────────────────────────────────────────────────────┘
```

---

## 文件引用

| 组件 | 文件 | 行号 |
|------|------|------|
| `compute_light_direction_in_camera()` | `models_physical.py` | 15-62 |
| `AppearanceEmbedding` 类 | `models_physical.py` | 270-486 |
| `AppearanceEmbedding.__init__()` | `models_physical.py` | 287-334 |
| `AppearanceEmbedding.forward()` | `models_physical.py` | 401-479 |
| `EmbeddingInterpolationNet` 类 | `models_physical.py` | 901-1031 |
| `EmbeddingInterpolationNet.forward()` | `models_physical.py` | 963-1007 |
