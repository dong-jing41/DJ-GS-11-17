"""
Per-Image Appearance Embedding V2
Based on WildGaussians approach: directly learnable per-image parameters

简化版：直接学习每张图的 delta_theta，不需要 MLP
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def compute_light_direction_in_camera(theta_Z_world, theta_A_world, camera_R, device):
    """
    Compute light source direction in camera coordinate system.
    """
    theta_Z_rad = theta_Z_world * math.pi / 180.0
    theta_A_rad = theta_A_world * math.pi / 180.0

    L_world = torch.stack([
        torch.sin(theta_Z_rad) * torch.sin(theta_A_rad),
        torch.cos(theta_Z_rad),
        torch.sin(theta_Z_rad) * torch.cos(theta_A_rad)
    ]).squeeze().to(device)

    camera_R = camera_R.to(device).float()
    L_cam = camera_R @ L_world

    L_cam_normalized = L_cam / (torch.norm(L_cam) + 1e-8)

    theta_Z_cam = torch.acos(torch.clamp(L_cam_normalized[1], -1.0, 1.0)) * 180.0 / math.pi
    theta_A_cam = torch.atan2(L_cam_normalized[0], L_cam_normalized[2]) * 180.0 / math.pi

    if theta_A_cam < 0:
        theta_A_cam = theta_A_cam + 360.0

    return theta_Z_cam, theta_A_cam


class AppearanceEmbeddingDirect(nn.Module):
    """
    最简单的 per-image embedding: 直接学习每张图的 delta 值

    类似 WildGaussians: embedding 就是可学习的参数，不需要 MLP

    优点：
    - 简单，容易优化
    - 每张图有独立的 delta，不会相互干扰
    - 梯度直接更新 delta 值

    缺点：
    - 不能泛化到新图片
    - 参数量 = 2 * num_images
    """

    def __init__(self, num_images, zenith_scale=20.0, azimuth_scale=90.0):
        """
        Args:
            num_images: 训练图片数量
            zenith_scale: θZ 的范围 ±degrees
            azimuth_scale: θA 的范围 ±degrees
        """
        super().__init__()

        self.num_images = num_images
        self.zenith_scale = zenith_scale
        self.azimuth_scale = azimuth_scale

        # 直接学习每张图的 delta (初始化为0)
        # 使用 raw 值，通过 tanh 映射到 [-1, 1]
        self.delta_Z_raw = nn.Parameter(torch.zeros(num_images))
        self.delta_A_raw = nn.Parameter(torch.zeros(num_images))

        print(f"Initialized AppearanceEmbeddingDirect:")
        print(f"  num_images={num_images}")
        print(f"  zenith_scale=±{zenith_scale}° (θZ)")
        print(f"  azimuth_scale=±{azimuth_scale}° (θA)")
        print(f"  Total params: {2 * num_images}")

    def forward(self, image_idx):
        """
        Args:
            image_idx: int, index of the image (0 to num_images-1)

        Returns:
            dict containing delta_theta_Z and delta_theta_A in degrees
        """
        # 使用 tanh 软限制范围
        delta_theta_Z = self.zenith_scale * torch.tanh(self.delta_Z_raw[image_idx])
        delta_theta_A = self.azimuth_scale * torch.tanh(self.delta_A_raw[image_idx])

        return {
            'delta_theta_Z': delta_theta_Z,
            'delta_theta_A': delta_theta_A,
            'raw_Z': self.delta_Z_raw[image_idx],
            'raw_A': self.delta_A_raw[image_idx],
        }

    def get_all_deltas(self):
        """获取所有图片的 delta 值 (用于可视化)"""
        with torch.no_grad():
            delta_Z = self.zenith_scale * torch.tanh(self.delta_Z_raw)
            delta_A = self.azimuth_scale * torch.tanh(self.delta_A_raw)
        return delta_Z.cpu().numpy(), delta_A.cpu().numpy()


class AppearanceEmbeddingCNN(nn.Module):
    """
    CNN-based per-image embedding: 使用 depth 特征来预测 delta

    更接近 WildGaussians 的 AppearanceModel 设计

    架构:
    - CNN encoder 处理 depth map -> 全局特征
    - 结合 per-image embedding + camera_R
    - MLP 预测 delta_theta

    优点：
    - 使用场景信息 (depth) 来预测
    - 更有物理意义

    缺点：
    - 更复杂，更难训练
    """

    def __init__(self, num_images, embed_dim=32, hidden_dim=64,
                 zenith_scale=20.0, azimuth_scale=90.0):
        super().__init__()

        self.num_images = num_images
        self.embed_dim = embed_dim
        self.zenith_scale = zenith_scale
        self.azimuth_scale = azimuth_scale

        # Per-image embedding
        self.embeddings = nn.Embedding(num_images, embed_dim)
        nn.init.normal_(self.embeddings.weight, 0, 0.01)

        # Depth encoder: 把 depth map 编码成全局特征
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 7, stride=4, padding=3),   # /4
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 5, stride=4, padding=2),  # /16
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # /32
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # -> [B, 128, 1, 1]
        )

        # MLP: 结合 depth特征 + embedding + camera_R
        # Input: 128 (depth) + embed_dim + 9 (camera_R flatten)
        mlp_input_dim = 128 + embed_dim + 9
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),
        )

        # 初始化最后一层为小权重
        nn.init.normal_(self.mlp[-1].weight, 0, 0.01)
        nn.init.zeros_(self.mlp[-1].bias)

        print(f"Initialized AppearanceEmbeddingCNN:")
        print(f"  num_images={num_images}, embed_dim={embed_dim}")
        print(f"  Depth encoder: 1 -> 32 -> 64 -> 128 -> global_pool")
        print(f"  MLP: [{mlp_input_dim} -> {hidden_dim} -> {hidden_dim} -> 2]")
        print(f"  zenith_scale=±{zenith_scale}° (θZ), azimuth_scale=±{azimuth_scale}° (θA)")

    def forward(self, image_idx, depth, camera_R):
        """
        Args:
            image_idx: int, image index
            depth: [B, 1, H, W] depth map
            camera_R: [3, 3] camera rotation matrix

        Returns:
            dict with delta_theta_Z, delta_theta_A
        """
        device = depth.device

        if isinstance(image_idx, int):
            image_idx = torch.tensor([image_idx], device=device)

        # Encode depth
        depth_feat = self.depth_encoder(depth)  # [B, 128, 1, 1]
        depth_feat = depth_feat.flatten(1)  # [B, 128]

        # Get embedding
        embed = self.embeddings(image_idx)  # [1, embed_dim]

        # Flatten camera_R
        camera_feat = camera_R.flatten().unsqueeze(0)  # [1, 9]

        # Concatenate all features
        x = torch.cat([depth_feat, embed, camera_feat], dim=-1)  # [1, 128+embed+9]

        # MLP
        out = self.mlp(x)  # [1, 2]

        # Soft clamp
        raw_Z = out[0, 0]
        raw_A = out[0, 1]
        delta_theta_Z = self.zenith_scale * torch.tanh(raw_Z)
        delta_theta_A = self.azimuth_scale * torch.tanh(raw_A)

        return {
            'delta_theta_Z': delta_theta_Z,
            'delta_theta_A': delta_theta_A,
            'raw_Z': raw_Z,
            'raw_A': raw_A,
        }


# ============================================================
# 测试代码
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("Testing AppearanceEmbedding V2")
    print("="*60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    num_images = 18

    # Test 1: Direct embedding
    print("\n" + "="*60)
    print("Test 1: AppearanceEmbeddingDirect")
    print("="*60)

    embed_direct = AppearanceEmbeddingDirect(num_images).to(device)

    for i in [0, 5, 10, 17]:
        out = embed_direct(i)
        print(f"  Image {i}: delta_Z={out['delta_theta_Z'].item():+.2f}°, delta_A={out['delta_theta_A'].item():+.2f}°")

    # Simulate gradient update
    print("\n  Simulating gradient update for image 5...")
    optimizer = torch.optim.Adam(embed_direct.parameters(), lr=0.1)

    for step in range(5):
        optimizer.zero_grad()
        out = embed_direct(5)
        # Fake loss: we want delta_Z = 10, delta_A = -30
        loss = (out['delta_theta_Z'] - 10.0)**2 + (out['delta_theta_A'] + 30.0)**2
        loss.backward()
        optimizer.step()
        print(f"    Step {step+1}: delta_Z={out['delta_theta_Z'].item():+.2f}°, delta_A={out['delta_theta_A'].item():+.2f}°, loss={loss.item():.4f}")

    # Test 2: CNN embedding
    print("\n" + "="*60)
    print("Test 2: AppearanceEmbeddingCNN")
    print("="*60)

    embed_cnn = AppearanceEmbeddingCNN(num_images).to(device)

    depth = torch.rand(1, 1, 256, 256, device=device)
    camera_R = torch.eye(3, device=device)

    for i in [0, 5, 10]:
        out = embed_cnn(i, depth, camera_R)
        print(f"  Image {i}: delta_Z={out['delta_theta_Z'].item():+.2f}°, delta_A={out['delta_theta_A'].item():+.2f}°")

    # Test with different camera_R
    camera_R_rotated = torch.tensor([
        [0.866, 0, 0.5],
        [0, 1, 0],
        [-0.5, 0, 0.866]
    ], device=device)

    out1 = embed_cnn(0, depth, camera_R)
    out2 = embed_cnn(0, depth, camera_R_rotated)
    print(f"\n  Same image, different camera_R:")
    print(f"    Identity:   delta_Z={out1['delta_theta_Z'].item():+.2f}°, delta_A={out1['delta_theta_A'].item():+.2f}°")
    print(f"    Rotated:    delta_Z={out2['delta_theta_Z'].item():+.2f}°, delta_A={out2['delta_theta_A'].item():+.2f}°")

    print("\n" + "="*60)
    print("All tests completed!")
    print("="*60)
