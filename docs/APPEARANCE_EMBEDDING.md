# Per-Image Appearance Embedding

基于 TPAMI 2025 论文 "A Novel Image Formation Model for Descattering" 和 NeRF-W 的 per-image embedding 方法。

## 1. 设计示意图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      Per-Image Appearance Embedding                          │
│                    (结合相机旋转矩阵 + 学习embedding)                         │
└─────────────────────────────────────────────────────────────────────────────┘

                    ┌─────────────────────────────────┐
                    │  全局参数 (物理模型中学习)        │
                    │  theta_Z_world, theta_A_world   │
                    │  (太阳在世界坐标系中的方向)       │
                    └───────────────┬─────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
        ▼                           ▼                           ▼
   ┌─────────┐               ┌─────────┐               ┌─────────┐
   │Camera 1 │               │Camera 2 │               │Camera 3 │
   │  R_1    │               │  R_2    │               │  R_3    │
   └────┬────┘               └────┬────┘               └────┬────┘
        │                         │                         │
        ▼                         ▼                         ▼
┌───────────────┐       ┌───────────────┐       ┌───────────────┐
│ L_cam = R @ L │       │ L_cam = R @ L │       │ L_cam = R @ L │
│               │       │               │       │               │
│ base_θZ_cam   │       │ base_θZ_cam   │       │ base_θZ_cam   │
│ base_θA_cam   │       │ base_θA_cam   │       │ base_θA_cam   │
└───────┬───────┘       └───────┬───────┘       └───────┬───────┘
        │                       │                       │
        │      ┌────────────────┴────────────────┐      │
        │      │                                 │      │
        ▼      ▼                                 ▼      ▼
┌─────────────────────────────────────────────────────────────────┐
│                    AppearanceEmbedding MLP                       │
│                                                                  │
│  Input:  [per-image embedding] + [depth_mean] + [base_θZ, θA]   │
│           (32-dim)              (1-dim)        (2-dim)          │
│                            ↓                                     │
│                    Hidden: 64 → 64                               │
│                            ↓                                     │
│  Output: delta_θZ (±20°), delta_θA (±90°)                       │
└─────────────────────────────────────────────────────────────────┘
        │                       │                       │
        ▼                       ▼                       ▼
┌───────────────┐       ┌───────────────┐       ┌───────────────┐
│ final_θZ_cam  │       │ final_θZ_cam  │       │ final_θZ_cam  │
│ = base + δ    │       │ = base + δ    │       │ = base + δ    │
│ final_θA_cam  │       │ final_θA_cam  │       │ final_θA_cam  │
│ = base + δ    │       │ = base + δ    │       │ = base + δ    │
└───────────────┘       └───────────────┘       └───────────────┘
        │                       │                       │
        ▼                       ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│              Physical Models (Attenuation + Backscatter)         │
│                                                                  │
│  使用 final_θZ_cam 和 final_θA_cam 计算每张图的水下效果          │
└─────────────────────────────────────────────────────────────────┘
```

## 2. 核心思想

### 2.1 为什么需要 Per-Image 参数?

水下图像受光照条件影响很大，即使是同一场景的不同图片：
- **相机朝向不同** → 相对于太阳的角度不同
- **拍摄时间不同** → 太阳位置可能变化
- **水体条件变化** → 散射/衰减特性略有差异

### 2.2 两种 Per-Image 方法对比

| 方法 | 原理 | 优点 | 缺点 |
|------|------|------|------|
| **仅 camera_R** | 用相机旋转矩阵把世界坐标系的光源方向转到相机坐标系 | 物理正确，无需额外学习 | 只能建模相机朝向差异 |
| **仅 Embedding** | 每张图学一个embedding向量，MLP预测delta | 灵活，能建模任意差异 | 可能与物理模型冲突 |
| **camera_R + Embedding** (本实现) | 先用camera_R算base角度，再用embedding学delta调整 | 物理+学习结合，更稳定 | 稍复杂 |

## 3. 代码架构

### 3.1 文件结构

```
deepseecolor/
├── models_physical.py
│   ├── compute_light_direction_in_camera()  # 世界→相机坐标变换
│   ├── AppearanceEmbedding                  # Per-image embedding模块
│   ├── BackscatterNetPhysical               # 后向散射物理模型
│   └── AttenuateNetPhysical                 # 衰减物理模型
```

### 3.2 AppearanceEmbedding 类

```python
class AppearanceEmbedding(nn.Module):
    def __init__(self,
                 num_images,           # 训练图片数量
                 embed_dim=32,         # embedding维度
                 hidden_dim=64,        # MLP隐藏层维度
                 zenith_scale=20.0,    # θZ调整范围 ±20°
                 azimuth_scale=90.0,   # θA调整范围 ±90°
                 use_camera_rotation=False):  # 是否使用camera_R

        # Per-image embedding table
        self.embeddings = nn.Embedding(num_images, embed_dim)

        # MLP: [embed + depth_mean (+ base_angles)] -> [delta_θZ, delta_θA]
        input_dim = embed_dim + 1 + (2 if use_camera_rotation else 0)
        self.physical_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, image_idx, depth, camera_R=None, theta_Z_world=None, theta_A_world=None):
        # 1. 获取该图片的embedding
        embed = self.embeddings(image_idx)

        # 2. 计算depth统计量
        depth_mean = depth.mean()

        # 3. (可选) 计算base角度
        if use_camera_rotation and camera_R is not None:
            base_θZ, base_θA = compute_light_direction_in_camera(
                theta_Z_world, theta_A_world, camera_R
            )

        # 4. MLP预测delta
        input = [embed, depth_mean, normalized_base_angles]
        delta_θZ, delta_θA = self.physical_mlp(input)

        # 5. Sigmoid soft-clamp
        delta_θZ = zenith_scale * (2 * sigmoid(delta_θZ) - 1)   # [-20, +20]
        delta_θA = azimuth_scale * (2 * sigmoid(delta_θA) - 1)  # [-90, +90]

        return {'delta_theta_Z': delta_θZ, 'delta_theta_A': delta_θA}
```

### 3.3 物理模型中使用

```python
# BackscatterNetPhysical.forward()
def forward(self, depth, camera_R=None, delta_theta_Z=None, delta_theta_A=None):
    if use_per_image_params and camera_R is not None:
        # 世界坐标 → 相机坐标
        θZ_cam, θA_cam = compute_light_direction_in_camera(
            self.theta_Z_world, self.theta_A_world, camera_R
        )
        # 加上embedding预测的delta
        θZ_final = θZ_cam + delta_theta_Z
        θA_final = θA_cam + delta_theta_A
    else:
        θZ_final = self.theta_Z + delta_theta_Z
        θA_final = self.theta_A + delta_theta_A

    # 使用最终角度计算散射
    cos_alpha = compute_scattering_angle(..., θZ_final, θA_final)
    ...
```

## 4. 训练时使用方法

### 4.1 命令行参数

```bash
python train.py \
    --use_physical_model \
    --use_appearance_embedding \      # 启用per-image embedding
    --use_embed_camera_rotation \     # 启用camera_R变换
    --embed_dim 32 \
    --zenith_scale 20.0 \
    --azimuth_scale 90.0 \
    ...
```

### 4.2 训练循环中的调用

```python
# 1. 初始化embedding
appearance_embedding = AppearanceEmbedding(
    num_images=len(train_cameras),
    embed_dim=32,
    use_camera_rotation=True,
).cuda()

# 2. 建立 image_uid -> index 映射
uid_to_idx = {cam.uid: i for i, cam in enumerate(train_cameras)}

# 3. 训练循环
for viewpoint_cam in train_cameras:
    # 获取camera_R
    camera_R = torch.from_numpy(viewpoint_cam.R).float().cuda()

    # 获取embedding输出
    img_idx = uid_to_idx[viewpoint_cam.uid]
    embed_out = appearance_embedding(
        img_idx, depth,
        camera_R=camera_R,
        theta_Z_world=bs_model.theta_Z_world,
        theta_A_world=bs_model.theta_A_world
    )

    # 传递给物理模型
    backscatter = bs_model(
        depth,
        camera_R=camera_R,
        delta_theta_Z=embed_out['delta_theta_Z'],
        delta_theta_A=embed_out['delta_theta_A']
    )
    attenuation = at_model(
        depth,
        camera_R=camera_R,
        delta_theta_Z=embed_out['delta_theta_Z']
    )
```

## 5. 物理参数说明

| 参数 | 符号 | 范围 | 说明 |
|------|------|------|------|
| 天顶角 | θZ | 0-90° | 光源与垂直方向的夹角，0°=正上方 |
| 方位角 | θA | 0-360° | 光源在水平面的方向 |
| 天顶角调整 | δθZ | ±20° | embedding预测的天顶角微调 |
| 方位角调整 | δθA | ±90° | embedding预测的方位角微调 |

## 6. 关键数学公式

### 6.1 世界坐标到相机坐标变换

```
L_world = [sin(θZ_w) * sin(θA_w),   # X
           cos(θZ_w),                # Y (up)
           sin(θZ_w) * cos(θA_w)]   # Z

L_cam = R @ L_world   # R是相机旋转矩阵

θZ_cam = arccos(L_cam[1])
θA_cam = atan2(L_cam[0], L_cam[2])
```

### 6.2 最终角度

```
θZ_final = θZ_cam + δθZ_embedding
θA_final = θA_cam + δθA_embedding
```

## 7. train.py 集成代码

### 7.1 在模型初始化处添加 (约131行附近)

```python
# === 在 use_physical_model 分支内，创建物理模型之后 ===

# Per-image appearance embedding (可选)
appearance_embedding = None
uid_to_idx = None

if hasattr(opt_params, 'use_appearance_embedding') and opt_params.use_appearance_embedding:
    from deepseecolor.models_physical import AppearanceEmbedding

    # 获取训练图片数量
    num_images = len(scene.getTrainCameras())

    # 创建 uid -> index 映射
    train_cameras = scene.getTrainCameras()
    uid_to_idx = {cam.uid: i for i, cam in enumerate(train_cameras)}

    # 获取参数
    embed_dim = getattr(opt_params, 'embed_dim', 32)
    zenith_scale = getattr(opt_params, 'zenith_scale', 20.0)
    azimuth_scale = getattr(opt_params, 'azimuth_scale', 90.0)
    use_embed_camera_rotation = getattr(opt_params, 'use_embed_camera_rotation', False)

    appearance_embedding = AppearanceEmbedding(
        num_images=num_images,
        embed_dim=embed_dim,
        zenith_scale=zenith_scale,
        azimuth_scale=azimuth_scale,
        use_camera_rotation=use_embed_camera_rotation,
    ).cuda()

    print(f"Created AppearanceEmbedding: {num_images} images, embed_dim={embed_dim}")
    if use_embed_camera_rotation:
        print(f"  -> Using camera_R to compute base angles from world coords")

    # 添加到优化器
    embedding_lr = opt_params.bs_at_lr * 0.1  # 比物理模型学习率低
    optimizer_embedding = torch.optim.Adam(appearance_embedding.parameters(), lr=embedding_lr)
```

### 7.2 在训练循环中使用 (约389行和408行)

```python
# === 在计算 attenuation 和 backscatter 之前 ===

# 获取per-image参数
delta_theta_Z = None
delta_theta_A = None
camera_R = None

if appearance_embedding is not None and uid_to_idx is not None:
    # 获取 camera_R
    camera_R = torch.from_numpy(viewpoint_cam.R).float().cuda()

    # 获取该图片的embedding输出
    img_idx = uid_to_idx.get(viewpoint_cam.uid, 0)

    use_embed_camera_rotation = getattr(opt_params, 'use_embed_camera_rotation', False)
    if use_embed_camera_rotation:
        embed_output = appearance_embedding(
            img_idx, depth_image_batch,
            camera_R=camera_R,
            theta_Z_world=bs_model.theta_Z_world,
            theta_A_world=bs_model.theta_A_world
        )
    else:
        embed_output = appearance_embedding(img_idx, depth_image_batch)

    delta_theta_Z = embed_output['delta_theta_Z']
    delta_theta_A = embed_output['delta_theta_A']

    # 日志 (每500次迭代打印一次)
    if iteration % 500 == 0:
        print(f"[Iter {iteration}] Image {viewpoint_cam.uid} (idx={img_idx}):")
        print(f"  delta_theta_Z={delta_theta_Z.item():.2f}°, delta_theta_A={delta_theta_A.item():.2f}°")

# === 修改物理模型调用 ===
# 原来:
#   attenuation_map = at_model(depth_image_batch)
#   backscatter = bs_model(depth_image_batch)
#
# 改为:
attenuation_map = at_model(depth_image_batch, camera_R=camera_R, delta_theta_Z=delta_theta_Z)
backscatter = bs_model(depth_image_batch, camera_R=camera_R,
                       delta_theta_Z=delta_theta_Z, delta_theta_A=delta_theta_A)
```

### 7.3 更新优化器步骤

```python
# === 在 bs_at 更新的地方，同时更新 embedding ===

if appearance_embedding is not None:
    optimizer_embedding.step()
    optimizer_embedding.zero_grad()
```

### 7.4 保存和加载 checkpoint

```python
# === 保存 ===
if appearance_embedding is not None:
    torch.save(appearance_embedding.state_dict(),
               os.path.join(model_path, f"appearance_embedding_{iteration}.pth"))

# === 加载 ===
if appearance_embedding is not None:
    embed_checkpoint = os.path.join(checkpoint_dir, f"appearance_embedding_{checkpoint_iter}.pth")
    if os.path.exists(embed_checkpoint):
        appearance_embedding.load_state_dict(torch.load(embed_checkpoint))
        print(f"Loaded appearance embedding from {embed_checkpoint}")
```

## 8. 测试验证

运行 `python test_embedding.py` 验证功能：

```
============================================================
Test 2: Embedding with Camera Rotation
============================================================
World coords: theta_Z=40.0°, theta_A=180.0°

  Camera: Identity
    base_theta: Z=40.00°, A=180.00°
    delta_theta: Z=-0.00°, A=+0.10°

  Camera: Rotated 30°
    base_theta: Z=40.00°, A=210.00°     <-- A变化30°，正确！
    delta_theta: Z=-0.00°, A=+0.06°

============================================================
Test 3: Physical Models with Per-Image Params
============================================================
  Without per-image: bs_mean=0.0554
  With per-image:    bs_mean=0.0801    <-- 有变化！
  Difference: bs=0.024639

[SUCCESS] Per-image parameters affect output!
```

## 9. 训练命令示例

```bash
# 基础物理模型 (不用per-image)
python train.py -s <source> -m <model> --eval \
    --do_seathru --use_physical_model \
    --seathru_from_iter 3000 --iterations 30000

# 物理模型 + camera_R变换
python train.py -s <source> -m <model> --eval \
    --do_seathru --use_physical_model \
    --use_per_image_params \
    --seathru_from_iter 3000 --iterations 30000

# 物理模型 + AppearanceEmbedding (不用camera_R)
python train.py -s <source> -m <model> --eval \
    --do_seathru --use_physical_model \
    --use_appearance_embedding --embed_dim 32 \
    --seathru_from_iter 3000 --iterations 30000

# 物理模型 + AppearanceEmbedding + camera_R (推荐)
python train.py -s <source> -m <model> --eval \
    --do_seathru --use_physical_model \
    --use_appearance_embedding --embed_dim 32 \
    --use_embed_camera_rotation \
    --seathru_from_iter 3000 --iterations 30000
```

## 10. 测试图像的 Embedding 插值

训练时每张图有自己的 embedding，但测试图像没有。需要从邻近训练相机插值。

### 10.1 简单插值法（逆距离加权）

```python
def interpolate_embedding(self, query_T, train_positions, k=3):
    """
    Args:
        query_T: [3] 测试相机位置
        train_positions: [N, 3] 所有训练相机位置
        k: 使用最近的 k 个邻居

    Returns:
        [1, embed_dim] 插值后的 embedding
    """
    # 计算距离
    dists = torch.norm(train_positions - query_T.unsqueeze(0), dim=1)  # [N]

    # 找 k 个最近邻
    topk_dists, topk_indices = torch.topk(dists, k, largest=False)

    # 逆距离权重
    weights = 1.0 / (topk_dists + 1e-8)
    weights = weights / weights.sum()  # 归一化

    # 加权平均
    neighbor_embeds = self.embeddings.weight[topk_indices]  # [k, embed_dim]
    interpolated = (weights.unsqueeze(1) * neighbor_embeds).sum(dim=0)  # [embed_dim]

    return interpolated
```

**优点：** 简单、无需额外训练
**缺点：** 固定权重，不考虑相机朝向差异

### 10.2 可学习插值网络（EmbeddingInterpolationNet）

用注意力机制学习如何从邻近相机插值，替代固定的逆距离权重。

#### 网络架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    EmbeddingInterpolationNet                                 │
└─────────────────────────────────────────────────────────────────────────────┘

输入（每个邻居）:
┌─────────────────────────────────────────────────────────────────────────────┐
│  neighbor_embed [embed_dim=32]  +  rel_pos_normalized [3]  +  dist [1]     │
│                                                                              │
│  rel_pos = neighbor_T - query_T                                             │
│  rel_pos_normalized = rel_pos / ||rel_pos||                                 │
│  dist = ||rel_pos||                                                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Neighbor Encoder MLP:  [36] → [64] → ReLU → [64] → ReLU                   │
│                                                                              │
│  对每个邻居独立编码                                                          │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Multi-Head Attention:                                                       │
│    Query = mean(encoded_neighbors)  [1, 64]                                 │
│    Key = Value = encoded_neighbors  [k, 64]                                 │
│                                                                              │
│  学习哪些邻居更重要（替代固定的逆距离权重）                                    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Decoder MLP:  [64] → [64] → ReLU → [32]                                   │
│                                                                              │
│  输出预测的 embedding                                                        │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### 训练策略：Leave-One-Out

```python
# 每次迭代随机选一个训练图像作为 "query"
query_idx = random.randint(0, num_train - 1)
query_T = train_camera_positions[query_idx]
true_embed = appearance_embedding.embeddings.weight[query_idx]

# 用其他图像的 embedding 预测这个图像的 embedding
dists = torch.norm(train_camera_positions - query_T, dim=1)
dists[query_idx] = float('inf')  # 排除自己
_, neighbor_indices = torch.topk(dists, k=5, largest=False)

neighbor_Ts = train_camera_positions[neighbor_indices]
neighbor_embeds = appearance_embedding.embeddings.weight[neighbor_indices].detach()

# 预测
pred_embed = interp_net(query_T, neighbor_Ts, neighbor_embeds)

# Loss: 预测 embedding 应接近真实 embedding
interp_loss = F.mse_loss(pred_embed, true_embed.detach())
```

#### 命令行参数

```bash
--use_learned_interpolation    # 启用可学习插值
--interp_hidden_dim 64         # 隐藏层维度
--interp_num_heads 4           # 注意力头数
--interp_k 5                   # 邻居数量
--interp_loss_lambda 0.1       # 插值 loss 权重
```

#### 训练命令示例

```bash
python train.py \
    --source_path /path/to/data \
    --model_path /path/to/output \
    --eval \
    --do_seathru \
    --use_physical_model \
    --use_appearance_embedding \
    --use_embed_camera_rotation \
    --use_learned_interpolation \
    --interp_k 5 \
    --interp_loss_lambda 0.1 \
    --seathru_from_iter 10000 \
    --iterations 30000 \
    --checkpoint_iterations 10000 20000 30000
```

### 10.3 Camera UID 到 Embedding Index 的映射

**问题：** 训练时 `Scene` 用 `shuffle=True`，camera 列表被随机打乱。每个 camera 的 `uid` = 它在打乱后列表中的位置。但 `render_uw.py` 创建 `Scene` 时 `shuffle=False`，camera 顺序不同，导致同一个物理相机在训练和渲染时有不同的 uid。

**解决方案：** 保存 `image_name → embedding_index` 映射文件。

```python
# 训练时保存（train.py）
name_to_idx = {cam.image_name: cam.uid for cam in train_cameras}
with open(f"{model_path}/name_to_idx_{iteration}.json", 'w') as f:
    json.dump(name_to_idx, f)

# 渲染时加载（render_uw.py）
with open(f"{model_path}/name_to_idx_{iteration}.json", 'r') as f:
    name_to_idx = json.load(f)

# 通过 image_name 找到正确的 embedding index
uid_to_idx = {}
for cam in train_cameras:
    uid_to_idx[cam.uid] = name_to_idx[cam.image_name]
```

## 11. 实验对比 TODO

- [ ] 不用per-image (baseline)
- [ ] 仅用camera_R (use_per_image_params=True)
- [ ] 仅用embedding (use_appearance_embedding=True)
- [ ] camera_R + embedding (use_appearance_embedding=True + use_embed_camera_rotation=True)
- [ ] camera_R + embedding + 简单插值
- [ ] camera_R + embedding + 可学习插值


● WildGaussians 的完整架构

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │                           WildGaussians 架构                                 │
  └─────────────────────────────────────────────────────────────────────────────┘

  Per-Gaussian 部分：
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  每个 Gaussian 有:                                                           │
  │    - 位置 xyz                                                                │
  │    - 颜色特征 features (SH系数)                                              │
  │    - Gaussian embedding [embed_dim]  ← 每个点独立的embedding                │
  └─────────────────────────────────────────────────────────────────────────────┘

  Per-Image 部分：
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  每张图有:                                                                   │
  │    - appearance_embedding [appearance_embed_dim]  ← 每张图独立              │
  └─────────────────────────────────────────────────────────────────────────────┘

  Appearance MLP (调整颜色):
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  Input:  [per-Gaussian embed] + [per-image embed] + [color features]       │
  │          [embed_dim]           [app_embed_dim]      [SH_dim * 3]           │
  │                                                                              │
  │  Output: offset[3] + mul[3] → 每个Gaussian的颜色调整                         │
  │                                                                              │
  │  colors_toned = colors * mul + offset                                        │
  └─────────────────────────────────────────────────────────────────────────────┘