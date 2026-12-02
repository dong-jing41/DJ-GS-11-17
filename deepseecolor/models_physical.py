"""
Physical-based underwater image formation models
Based on TPAMI 2025 paper: "A Novel Image Formation Model for Descattering"

Supports per-image physical parameters through:
1. Camera rotation matrix (world to camera transform)
2. Per-image appearance embedding (NeRF-W style)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def compute_light_direction_in_camera(theta_Z_world, theta_A_world, camera_R, device):
    """
    Compute light source direction in camera coordinate system.

    The light source (sun) has a fixed direction in world coordinates.
    Given the camera's rotation matrix, we transform this direction
    to the camera's local coordinate system.

    Args:
        theta_Z_world: zenith angle in world coords (degrees), scalar or [1]
        theta_A_world: azimuth angle in world coords (degrees), scalar or [1]
        camera_R: [3, 3] camera rotation matrix (world to camera)
        device: torch device

    Returns:
        theta_Z_cam: zenith angle in camera coords (degrees)
        theta_A_cam: azimuth angle in camera coords (degrees)
    """
    # Convert to radians
    theta_Z_rad = theta_Z_world * math.pi / 180.0
    theta_A_rad = theta_A_world * math.pi / 180.0

    # Light direction in world coordinates (unit vector)
    # Convention: Y is up, Z is forward
    L_world = torch.stack([
        torch.sin(theta_Z_rad) * torch.sin(theta_A_rad),  # X
        torch.cos(theta_Z_rad),                            # Y (up)
        torch.sin(theta_Z_rad) * torch.cos(theta_A_rad)   # Z
    ]).squeeze().to(device)  # [3]

    # Transform to camera coordinates
    # camera_R transforms world coords to camera coords
    camera_R = camera_R.to(device).float()
    L_cam = camera_R @ L_world  # [3]

    # Extract angles in camera coordinate system
    # theta_Z_cam: angle from Y-axis (up in camera)
    # theta_A_cam: angle in XZ plane
    L_cam_normalized = L_cam / (torch.norm(L_cam) + 1e-8)

    theta_Z_cam = torch.acos(torch.clamp(L_cam_normalized[1], -1.0, 1.0)) * 180.0 / math.pi
    theta_A_cam = torch.atan2(L_cam_normalized[0], L_cam_normalized[2]) * 180.0 / math.pi

    # Ensure theta_A is in [0, 360]
    if theta_A_cam < 0:
        theta_A_cam = theta_A_cam + 360.0

    return theta_Z_cam, theta_A_cam


class PerImageColorCorrection(nn.Module):
    """
    Simple per-image color correction (white balance style).

    Based on the insight that underwater images mainly suffer from color cast,
    which can be corrected with simple per-channel multipliers.

    Inspired by WB loss: at bright regions, R:G:B should be close to 1:1:1
    This module learns the inverse: what multipliers make the ratios balanced.

    Args:
        num_images: Number of training images
        init_mul: Initial multiplier values [R, G, B], default [1, 1, 1]
    """
    def __init__(self, num_images, init_mul=None):
        super().__init__()

        self.num_images = num_images

        # Per-image color multipliers [num_images, 3]
        # Initialized to [1, 1, 1] (no correction)
        if init_mul is None:
            init_mul = [1.0, 1.0, 1.0]

        # Use log-space for stable learning: actual_mul = exp(log_mul)
        # This ensures mul > 0 always
        init_log_mul = torch.log(torch.tensor(init_mul))
        self.log_mul = nn.Parameter(
            init_log_mul.unsqueeze(0).expand(num_images, 3).clone()
        )

        print(f"Initialized PerImageColorCorrection:")
        print(f"  num_images={num_images}")
        print(f"  init_mul={init_mul}")

    def get_mul(self, image_idx):
        """Get color multiplier for a specific image."""
        return torch.exp(self.log_mul[image_idx])  # [3]

    def forward(self, image, image_idx):
        """
        Apply color correction to rendered image.

        Args:
            image: [3, H, W] or [B, 3, H, W] rendered image
            image_idx: int, image index

        Returns:
            corrected_image: same shape as input
        """
        mul = self.get_mul(image_idx)  # [3]

        if image.dim() == 3:
            # [3, H, W]
            return image * mul.view(3, 1, 1)
        else:
            # [B, 3, H, W]
            return image * mul.view(1, 3, 1, 1)

    def get_regularization_loss(self):
        """
        Regularization to keep multipliers close to 1.
        Prevents extreme color shifts.
        """
        mul = torch.exp(self.log_mul)  # [num_images, 3]
        # L2 distance from [1, 1, 1]
        return torch.mean((mul - 1.0) ** 2)

    def print_stats(self):
        """Print current multiplier statistics."""
        with torch.no_grad():
            mul = torch.exp(self.log_mul)  # [num_images, 3]
            print(f"Color multipliers - mean: R={mul[:,0].mean():.3f}, G={mul[:,1].mean():.3f}, B={mul[:,2].mean():.3f}")
            print(f"                    std:  R={mul[:,0].std():.3f}, G={mul[:,1].std():.3f}, B={mul[:,2].std():.3f}")


class PerImageSunAngles(nn.Module):
    """
    Per-image sun angle adjustments (theta_Z, theta_A).

    Hybrid approach combining:
    - Method A: Learn per-image delta corrections
    - Method B: Compute base angles from camera pose (optional)

    Final angles = base_angles (from camera or default) + learned_deltas

    Args:
        num_images: Number of training images
        camera_Rs: Optional list of camera rotation matrices [num_images, 3, 3]
                   If provided, compute base angles from camera poses
        global_base_Z: Global base zenith angle (degrees), default 40.0
        global_base_A: Global base azimuth angle (degrees), default 180.0
        max_delta_Z: Maximum delta for theta_Z (±degrees), default 20.0
        max_delta_A: Maximum delta for theta_A (±degrees), default 90.0
        use_camera_base: If True, use camera poses for base angles (Method B)
    """
    def __init__(self, num_images, camera_Rs=None,
                 global_base_Z=40.0, global_base_A=180.0,
                 max_delta_Z=20.0, max_delta_A=90.0,
                 use_camera_base=False):
        super().__init__()

        self.num_images = num_images
        self.global_base_Z = global_base_Z
        self.global_base_A = global_base_A
        self.max_delta_Z = max_delta_Z
        self.max_delta_A = max_delta_A
        self.use_camera_base = use_camera_base

        # Compute base angles from camera poses (Method B)
        if use_camera_base and camera_Rs is not None:
            print(f"Computing base sun angles from camera poses...")
            base_angles = []
            for i, R in enumerate(camera_Rs):
                theta_Z, theta_A = compute_theta_from_camera(R)
                base_angles.append([theta_Z, theta_A])
            self.base_angles = torch.tensor(base_angles, dtype=torch.float32)  # [num_images, 2]
            print(f"  Computed from {len(camera_Rs)} camera poses")
            print(f"  theta_Z range: [{self.base_angles[:,0].min():.1f}°, {self.base_angles[:,0].max():.1f}°]")
            print(f"  theta_A range: [{self.base_angles[:,1].min():.1f}°, {self.base_angles[:,1].max():.1f}°]")
        else:
            # Use global default (Method A only)
            self.base_angles = torch.tensor(
                [[global_base_Z, global_base_A]] * num_images,
                dtype=torch.float32
            )  # [num_images, 2]
            print(f"Using global base angles: theta_Z={global_base_Z}°, theta_A={global_base_A}°")

        # Per-image learned deltas [num_images, 2]
        # Initialized to 0 (no adjustment)
        # We learn raw values and apply tanh to bound them
        self.raw_deltas = nn.Parameter(
            torch.zeros(num_images, 2)  # [delta_Z, delta_A]
        )

        print(f"Initialized PerImageSunAngles:")
        print(f"  num_images={num_images}")
        print(f"  use_camera_base={use_camera_base}")
        print(f"  max_delta: ±{max_delta_Z}° (Z), ±{max_delta_A}° (A)")

    def get_angles(self, image_idx):
        """
        Get sun angles for a specific image.

        Returns:
            theta_Z: zenith angle (degrees)
            theta_A: azimuth angle (degrees)
        """
        # Base angles (from camera or global default)
        base_Z = self.base_angles[image_idx, 0]
        base_A = self.base_angles[image_idx, 1]

        # Apply tanh to bound deltas to [-1, 1], then scale
        bounded_deltas = torch.tanh(self.raw_deltas[image_idx])  # [-1, 1]

        delta_Z = bounded_deltas[0] * self.max_delta_Z
        delta_A = bounded_deltas[1] * self.max_delta_A

        # Final angles = base + delta
        theta_Z = base_Z + delta_Z
        theta_A = base_A + delta_A

        return theta_Z, theta_A

    def forward(self, image_idx, camera_R=None):
        """
        Forward pass to get angles.

        Args:
            image_idx: int, image index
            camera_R: Optional camera rotation matrix (not used, for compatibility)

        Returns:
            (theta_Z, theta_A): tuple of angles in degrees
        """
        return self.get_angles(image_idx)

    def get_regularization_loss(self):
        """
        Regularization to keep deltas small.
        Prevents extreme angle adjustments.
        """
        # L2 penalty on raw deltas (before tanh)
        return torch.mean(self.raw_deltas ** 2)

    def print_stats(self):
        """Print current angle statistics."""
        with torch.no_grad():
            all_theta_Z = []
            all_theta_A = []
            for i in range(self.num_images):
                theta_Z, theta_A = self.get_angles(i)
                all_theta_Z.append(theta_Z.item())
                all_theta_A.append(theta_A.item())

            import numpy as np
            theta_Z_arr = np.array(all_theta_Z)
            theta_A_arr = np.array(all_theta_A)

            print(f"Sun angles - theta_Z: mean={theta_Z_arr.mean():.1f}°, std={theta_Z_arr.std():.1f}°, "
                  f"range=[{theta_Z_arr.min():.1f}°, {theta_Z_arr.max():.1f}°]")
            print(f"             theta_A: mean={theta_A_arr.mean():.1f}°, std={theta_A_arr.std():.1f}°, "
                  f"range=[{theta_A_arr.min():.1f}°, {theta_A_arr.max():.1f}°]")


class AppearanceEmbedding(nn.Module):
    """
    Per-image appearance embedding for physical parameter adjustments.

    Inspired by NeRF-W and WildGaussians, combined with physics-based
    camera rotation transform.

    Architecture:
        - Per-image learnable embedding (like NeRF-W)
        - Optional: use camera_R to compute base angles from world coords
        - MLP: [embedding + depth_mean (+ base_angles)] -> (delta_theta_Z, delta_theta_A)
        - Uses sigmoid soft-clamp for smooth gradient flow

    The embedding learns to REFINE the camera-space angles rather than
    predicting from scratch, making optimization more stable.
    """

    def __init__(self, num_images, embed_dim=32, hidden_dim=64,
                 zenith_scale=20.0, azimuth_scale=90.0,
                 use_camera_rotation=False):
        """
        Args:
            num_images: Number of training images
            embed_dim: Dimension of per-image embedding vectors
            hidden_dim: Hidden layer dimension in MLP
            zenith_scale: Maximum zenith angle adjustment (±degrees), default ±20°
            azimuth_scale: Maximum azimuth angle adjustment (±degrees), default ±90°
            use_camera_rotation: Whether to use camera_R to compute base angles
        """
        super().__init__()

        self.num_images = num_images
        self.embed_dim = embed_dim
        self.zenith_scale = zenith_scale
        self.azimuth_scale = azimuth_scale
        self.use_camera_rotation = use_camera_rotation

        # Per-image appearance embedding (learnable)
        self.embeddings = nn.Embedding(num_images, embed_dim)

        # Physical MLP input dimension
        # embed_dim + 1 (depth_mean) + optional 2 (base_theta_Z_cam, base_theta_A_cam)
        if use_camera_rotation:
            physical_input_dim = embed_dim + 1 + 2
        else:
            physical_input_dim = embed_dim + 1

        self.physical_input_dim = physical_input_dim
        self.physical_mlp = nn.Sequential(
            nn.Linear(physical_input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),  # delta_theta_Z, delta_theta_A
        )

        # Initialize weights
        self._init_weights()

        camera_mode = "WITH camera_R" if use_camera_rotation else "WITHOUT camera_R"
        print(f"Initialized AppearanceEmbedding:")
        print(f"  num_images={num_images}, embed_dim={embed_dim}")
        print(f"  Camera mode: {camera_mode}")
        print(f"  Physical MLP: [{physical_input_dim} -> {hidden_dim} -> {hidden_dim} -> 2]")
        print(f"  zenith_scale=±{zenith_scale}° (θZ), azimuth_scale=±{azimuth_scale}° (θA)")

    def _init_weights(self):
        """Initialize embedding and MLP weights for stable training."""
        # Initialize embeddings with small random values
        nn.init.normal_(self.embeddings.weight, mean=0.0, std=0.01)

        # Initialize physical MLP with xavier
        for module in self.physical_mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        # Last layer: small weights so initial deltas are near zero
        nn.init.normal_(self.physical_mlp[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.physical_mlp[-1].bias)

    def get_mean_embedding(self):
        """Get mean of all trained embedding vectors (for unseen images)."""
        return self.embeddings.weight.mean(dim=0, keepdim=True)  # [1, embed_dim]

    def interpolate_embedding(self, query_T, train_positions, k=3):
        """
        Interpolate embedding for an unseen viewpoint from nearest training cameras.

        Args:
            query_T: [3] camera position of the test image
            train_positions: [N, 3] camera positions of all training images
            k: number of nearest neighbors to interpolate

        Returns:
            [1, embed_dim] interpolated embedding
        """
        # Compute distances
        dists = torch.norm(train_positions - query_T.unsqueeze(0), dim=1)  # [N]

        # Find k nearest
        k = min(k, len(dists))
        topk_dists, topk_indices = torch.topk(dists, k, largest=False)

        # Inverse distance weights (avoid division by zero)
        eps = 1e-8
        weights = 1.0 / (topk_dists + eps)  # [k]
        weights = weights / weights.sum()    # normalize to sum=1

        # Weighted average of embeddings
        neighbor_embeds = self.embeddings.weight[topk_indices]  # [k, embed_dim]
        interpolated = (weights.unsqueeze(1) * neighbor_embeds).sum(dim=0, keepdim=True)  # [1, embed_dim]

        return interpolated

    def learned_interpolate_embedding(self, query_T, neighbor_Ts, neighbor_indices, interp_net):
        """
        Use a learned network to interpolate embedding for an unseen viewpoint.

        Args:
            query_T: [3] camera position of the test image
            neighbor_Ts: [k, 3] camera positions of neighbor training images
            neighbor_indices: [k] indices of neighbor training images
            interp_net: EmbeddingInterpolationNet instance

        Returns:
            [1, embed_dim] predicted embedding
        """
        neighbor_embeds = self.embeddings.weight[neighbor_indices]  # [k, embed_dim]
        return interp_net(query_T, neighbor_Ts, neighbor_embeds)

    def forward(self, image_idx, depth, camera_R=None, theta_Z_world=None, theta_A_world=None,
                use_mean_embedding=False, embedding_override=None):
        """
        Compute per-image physical parameter adjustments.

        Args:
            image_idx: int or tensor, index of the image (0 to num_images-1)
            depth: [B, 1, H, W] depth map
            camera_R: [3, 3] camera rotation matrix (optional, for camera_rotation mode)
            theta_Z_world: scalar, zenith angle in world coords (optional)
            theta_A_world: scalar, azimuth angle in world coords (optional)
            use_mean_embedding: if True, use mean of all embeddings (fallback)
            embedding_override: [1, embed_dim] tensor, directly use this embedding
                                (e.g. interpolated from nearest training cameras)

        Returns:
            dict containing:
                - 'delta_theta_Z': zenith angle adjustment in degrees
                - 'delta_theta_A': azimuth angle adjustment in degrees
                - 'base_theta_Z_cam': base theta from camera transform (if camera_R provided)
                - 'base_theta_A_cam': base theta from camera transform (if camera_R provided)
        """
        B, _, H, W = depth.shape
        device = depth.device

        # Get embedding: priority = override > mean > per-image lookup
        if embedding_override is not None:
            embed = embedding_override.to(device)  # [1, embed_dim]
        elif use_mean_embedding:
            embed = self.get_mean_embedding().to(device)  # [1, embed_dim]
        else:
            if isinstance(image_idx, int):
                image_idx = torch.tensor([image_idx], device=device)
            embed = self.embeddings(image_idx)  # [1, embed_dim]

        # Compute depth mean
        with torch.no_grad():
            depth_mean = depth.mean().unsqueeze(0)  # [1]

        # Build MLP input
        input_parts = [embed.squeeze(0), depth_mean]

        # Compute base angles from camera rotation if enabled
        base_theta_Z_cam = None
        base_theta_A_cam = None

        if self.use_camera_rotation and camera_R is not None and theta_Z_world is not None:
            base_theta_Z_cam, base_theta_A_cam = compute_light_direction_in_camera(
                theta_Z_world, theta_A_world, camera_R, device
            )
            # Normalize to [0, 1] for MLP input
            norm_theta_Z = (base_theta_Z_cam / 90.0).unsqueeze(0)
            norm_theta_A = (base_theta_A_cam / 360.0).unsqueeze(0)
            input_parts.extend([norm_theta_Z, norm_theta_A])

        physical_input = torch.cat(input_parts).unsqueeze(0)  # [1, input_dim]

        # Forward through MLP
        physical_out = self.physical_mlp(physical_input)  # [1, 2]

        # Soft clamp using sigmoid: output in [-scale, +scale]
        raw_Z = physical_out[0, 0]
        raw_A = physical_out[0, 1]

        delta_theta_Z = self.zenith_scale * (2 * torch.sigmoid(raw_Z) - 1)
        delta_theta_A = self.azimuth_scale * (2 * torch.sigmoid(raw_A) - 1)

        result = {
            'delta_theta_Z': delta_theta_Z,
            'delta_theta_A': delta_theta_A,
            'raw_Z': raw_Z,
            'raw_A': raw_A,
        }

        if base_theta_Z_cam is not None:
            result['base_theta_Z_cam'] = base_theta_Z_cam
            result['base_theta_A_cam'] = base_theta_A_cam

        return result

    def get_embedding(self, image_idx):
        """Get the raw embedding vector for an image."""
        if isinstance(image_idx, int):
            image_idx = torch.tensor([image_idx], device=self.embeddings.weight.device)
        return self.embeddings(image_idx)


def fournier_forand_phase_function(cos_alpha, miu, n):
    """
    Fournier-Forand phase function

    Args:
        cos_alpha: cosine of scattering angle, shape [B, 1, H, W]
        miu: Junge slope parameter (3-5), learnable parameter
        n: refraction index (1.33-1.47 for water), learnable parameter

    Returns:
        P: phase function value
    """
    # alpha in degrees
    alpha_deg = torch.acos(torch.clamp(cos_alpha, -1.0, 1.0)) * 180.0 / math.pi

    v = (3.0 - miu) / 2.0
    v = torch.clamp(v, -0.25, 0.25)  # Clamp v to reasonable range

    # delta(alpha)
    sin_half_alpha = torch.sin(alpha_deg / 2.0 * math.pi / 180.0)
    sin_half_alpha = torch.clamp(sin_half_alpha, 1e-6, 1.0)  # Avoid zero

    delta = 4.0 * (sin_half_alpha ** 2) / (3.0 * (n - 1.0) ** 2 + 1e-8)
    delta = torch.clamp(delta, 1e-6, 0.99)  # Prevent delta = 1.0 or extreme values

    # delta(180)
    delta_180 = 4.0 * (torch.sin(torch.tensor(90.0 * math.pi / 180.0, device=cos_alpha.device)) ** 2) / (3.0 * (n - 1.0) ** 2 + 1e-8)
    delta_180 = torch.clamp(delta_180, 1e-6, 0.99)

    # First term with numerical stability
    term1_num_part1 = v * (1 - delta) - (1 - delta ** torch.clamp(v, -10, 10))
    term1_num_part2 = (delta * (1 - delta ** torch.clamp(v, -10, 10)) - v * (1 - delta)) / (sin_half_alpha ** 2 + 1e-6)
    term1_num = term1_num_part1 + term1_num_part2

    term1_denom = 4.0 * math.pi * ((1 - delta) ** 2 + 1e-8) * (delta ** torch.clamp(v, -10, 10) + 1e-8)
    term1 = term1_num / (term1_denom + 1e-8)

    # Second term with numerical stability
    cos_alpha_sq = cos_alpha ** 2
    term2_num = (1 - delta_180 ** torch.clamp(v, -10, 10)) * (3.0 * cos_alpha_sq - 1.0)
    term2_denom = 16.0 * math.pi * (delta_180 - 1.0 + 1e-8) * (delta_180 ** torch.clamp(v, -10, 10) + 1e-8)
    term2 = term2_num / (term2_denom + 1e-8)

    P = term1 + term2

    # Clamp to reasonable range
    P = torch.clamp(P, 1e-6, 100.0)

    return P


class BackscatterNetPhysical(nn.Module):
    """
    Physical backscatter model based on:
    I_b(x,y) = Bs * f * P(psi) * eta * (1 - exp(-beta * z * feta / f)) / feta

    where:
    - eta = sqrt(xn^2 + yn^2 + f^2) / f
    - feta = f * eta - yn * sec(theta_Z)
    - P(psi) = Fournier-Forand phase function
    - psi = scattering angle computed from light direction and pixel direction

    Supports per-image parameters:
    - camera_R: transforms global theta_world to camera-specific theta_cam
    - delta_theta_Z/A: additional per-image adjustments from embedding
    """

    def __init__(self,
                 init_focal_length=100.0,  # mm
                 init_theta_Z=40.0,  # degrees
                 init_theta_A=180.0,  # degrees
                 init_miu=3.7,  # dimensionless
                 init_n=1.34,  # dimensionless
                 init_Zs=10000.0,  # mm (scene max depth, e.g., 10000mm = 10m)
                 ccd_pixel_size=0.0045,  # mm/pixel
                 use_residual=False,
                 use_per_image_params=False):
        super().__init__()

        # UNIT CONVENTION: All lengths in millimeters (mm)
        self.use_per_image_params = use_per_image_params

        # Learnable physical parameters
        self.Bs = nn.Parameter(torch.tensor([0.5, 1.5, 5.0]).reshape(3, 1, 1))  # R < G < B
        self.beta = nn.Parameter(torch.tensor([0.005, 0.003, 0.001]).reshape(3, 1, 1, 1))  # 1/m, R > G > B

        # Light source parameters (learnable)
        # When use_per_image_params=True, these are WORLD coordinates
        # When use_per_image_params=False, these are CAMERA coordinates
        self.theta_Z = nn.Parameter(torch.tensor([init_theta_Z]))  # degrees
        self.theta_A = nn.Parameter(torch.tensor([init_theta_A]))  # degrees

        # Aliases for per-image mode
        self.theta_Z_world = self.theta_Z
        self.theta_A_world = self.theta_A

        # Camera parameters (learnable)
        self.focal_length = nn.Parameter(torch.tensor([init_focal_length]))  # mm

        # Phase function parameters (learnable)
        self.miu = nn.Parameter(torch.tensor([init_miu]))  # Junge slope (3-5)
        self.n = nn.Parameter(torch.tensor([init_n]))  # Refraction index (1.33-1.47)

        # Maximum scene depth (learnable)
        self.Zs = nn.Parameter(torch.tensor([init_Zs]))  # Scene max depth (mm)

        self.ccd_pixel_size = ccd_pixel_size
        self.use_residual = use_residual
        self._first_forward = True
# =============================================
        # self.ms_compensation = None
#=================================================

        mode_str = "PER-IMAGE (world coords)" if use_per_image_params else "GLOBAL (camera coords)"
        print(f"Initialized BackscatterNetPhysical with:")
        print(f"  Mode: {mode_str}")
        print(f"  focal_length={init_focal_length}mm, theta_Z={init_theta_Z}deg, theta_A={init_theta_A}deg")
        print(f"  miu={init_miu}, n={init_n}, Zs={init_Zs}mm ({init_Zs/1000:.1f}m)")

    def compute_scattering_angle(self, H, W, depth, device, theta_Z=None, theta_A=None):
        """
        Compute scattering angle for each pixel

        Args:
            H, W: image dimensions
            depth: [B, 1, H, W] depth map
            device: torch device
            theta_Z: zenith angle (degrees), if None uses self.theta_Z
            theta_A: azimuth angle (degrees), if None uses self.theta_A

        Returns:
            cos_alpha: [B, 1, H, W]
            xn, yn: physical pixel coordinates
        """
        # Use provided angles or default to stored parameters
        if theta_Z is None:
            theta_Z = self.theta_Z
        if theta_A is None:
            theta_A = self.theta_A

        # Pixel coordinates (centered at image center)
        y_coords = torch.arange(H, device=device).float() - (H - 1) / 2.0
        x_coords = torch.arange(W, device=device).float() - (W - 1) / 2.0

        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')

        # Physical coordinates (mm)
        xn = xx * self.ccd_pixel_size
        yn = -yy * self.ccd_pixel_size

        # Light source direction unit vector
        theta_Z_rad = theta_Z * math.pi / 180.0
        theta_A_rad = theta_A * math.pi / 180.0

        u = torch.stack([
            torch.sin(theta_Z_rad) * torch.sin(theta_A_rad),
            torch.cos(theta_Z_rad),
            torch.sin(theta_Z_rad) * torch.cos(theta_A_rad)
        ], dim=0)

        # 3D position of pixel
        X_x = yn.unsqueeze(0).unsqueeze(0) / self.focal_length * depth
        X_y = xn.unsqueeze(0).unsqueeze(0) / self.focal_length * depth
        X_z = -depth

        # cos(alpha) = u · X / |X|
        dot_product = (u[0] * X_x + u[1] * X_y + u[2] * X_z)
        norm_X = torch.sqrt(X_x**2 + X_y**2 + X_z**2 + 1e-8)
        cos_alpha = dot_product / norm_X

        return cos_alpha, xn, yn

    def forward(self, depth, camera_R=None, delta_theta_Z=None, delta_theta_A=None):
        """
        Args:
            depth: [B, 1, H, W] depth map
            camera_R: [3, 3] camera rotation matrix (optional, for per-image mode)
            delta_theta_Z: scalar, additional zenith adjustment from embedding (optional)
            delta_theta_A: scalar, additional azimuth adjustment from embedding (optional)

        Returns:
            backscatter: [B, 3, H, W]
        """
        B, _, H, W = depth.shape
        device = depth.device

        # Clamp parameters to reasonable ranges
        with torch.no_grad():
            self.Bs.data = torch.clamp(self.Bs.data, 0.01, 100.0)
            self.beta.data = torch.clamp(self.beta.data, 0.001, 1.0)  # Increased from 0.6 to 1.5 for turbid water
            self.focal_length.data = torch.clamp(self.focal_length.data, 10.0, 200.0)
            self.miu.data = torch.clamp(self.miu.data, 3.5, 4.0)
            self.n.data = torch.clamp(self.n.data, 1.33, 1.36)
            self.theta_A.data = torch.clamp(self.theta_A.data, 0.0, 360.0)
            self.theta_Z.data = torch.clamp(self.theta_Z.data, 0.0, 80.0)
            self.Zs.data = torch.clamp(self.Zs.data, 100.0, 50000.0)

        # Print parameters on first forward
        if self._first_forward:
            print("\n" + "="*80)
            print("BACKSCATTER MODEL - First Forward Call")
            print("="*80)
            print(f"Bs: R={self.Bs[0,0,0].item():.4f}, G={self.Bs[1,0,0].item():.4f}, B={self.Bs[2,0,0].item():.4f}")
            print(f"beta (1/m): R={self.beta[0,0,0,0].item():.6f}, G={self.beta[1,0,0,0].item():.6f}, B={self.beta[2,0,0,0].item():.6f}")
            print(f"Zs: {self.Zs.item():.1f}mm, f: {self.focal_length.item():.2f}mm")
            print(f"theta_Z: {self.theta_Z.item():.2f}°, theta_A: {self.theta_A.item():.2f}°")
            print(f"Per-image mode: {self.use_per_image_params}")
            print("="*80 + "\n")
            self._first_forward = False

        # Determine theta_Z and theta_A for this forward pass
        if self.use_per_image_params and camera_R is not None:
            # Transform world angles to camera coordinates
            theta_Z_cam, theta_A_cam = compute_light_direction_in_camera(
                self.theta_Z_world, self.theta_A_world, camera_R, device
            )
            # Add delta from embedding if provided
            if delta_theta_Z is not None:
                theta_Z_cam = theta_Z_cam + delta_theta_Z
            if delta_theta_A is not None:
                theta_A_cam = theta_A_cam + delta_theta_A
            theta_Z_use = theta_Z_cam
            theta_A_use = theta_A_cam
        elif delta_theta_Z is not None or delta_theta_A is not None:
            # No camera_R but have delta: add delta to global theta
            theta_Z_use = self.theta_Z + (delta_theta_Z if delta_theta_Z is not None else 0)
            theta_A_use = self.theta_A + (delta_theta_A if delta_theta_A is not None else 0)
        else:
            # Original mode: use global theta directly
            theta_Z_use = None
            theta_A_use = None

        # Convert normalized depth to physical depth in mm
        depth_physical = depth * self.Zs

        # Compute scattering angle using appropriate theta values
        cos_alpha, xn, yn = self.compute_scattering_angle(H, W, depth_physical, device, theta_Z_use, theta_A_use)

        # Compute phase function (same for all channels)
        P = fournier_forand_phase_function(cos_alpha, self.miu, self.n)  # [B, 1, H, W]
        P = torch.clamp(P, 1e-8, 1e2)  # Clamp phase function to reasonable range

        # Compute eta and feta
        xn_batch = xn.unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1)  # [B, 1, H, W]
        yn_batch = yn.unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1)

        eta = torch.sqrt(xn_batch**2 + yn_batch**2 + self.focal_length**2) / self.focal_length

        # Use per-image theta_Z if available, otherwise use global
        theta_Z_for_feta = theta_Z_use if theta_Z_use is not None else self.theta_Z
        theta_Z_rad = theta_Z_for_feta * math.pi / 180.0
        sec_theta_Z = 1.0 / torch.clamp(torch.cos(theta_Z_rad), 0.1, 1.0)
        feta = self.focal_length * eta - yn_batch * sec_theta_Z
        feta = torch.clamp(feta, 0.1, 1e4)

        # Compute backscatter for each channel
        backscatter_list = []
        for c in range(3):
            # Convert beta from 1/m to 1/mm for unit consistency (all lengths in mm)
            # beta: 1/m → beta/1000: 1/mm
            beta_per_mm = self.beta[c] / 1000.0  # 1/m ÷ 1000 = 1/mm

            # Now all units are in mm:
            # beta_per_mm: 1/mm, depth_physical: mm, feta: mm, focal_length: mm
            exponent = beta_per_mm * depth_physical * feta / self.focal_length
            exponent = torch.clamp(exponent, 0.0, 20.0)  # Prevent exp overflow

            # Bs * f * P * eta * (1 - exp(-exponent)) / feta
            # Use Bs directly without scaling (physical formula)
            bs_c = self.Bs[c] * self.focal_length * P * eta * (1.0 - torch.exp(-exponent)) / feta
            backscatter_list.append(bs_c)

        backscatter = torch.cat(backscatter_list, dim=1)  # [B, 3, H, W]

        # Clamp to [0, 1] range (backscatter is a physical intensity)
        backscatter = torch.clamp(backscatter, 0.0, 1.0)
        # ============================================================
        # if hasattr(self, 'ms_compensation') and self.ms_compensation is not None:
        #     depth_for_ms = depth if depth.max() > 1.0 else depth * self.Zs
        #     backscatter = self.ms_compensation.apply_compensation(backscatter, depth_for_ms)
        # =============================================================
        return backscatter


class AttenuateNetPhysical(nn.Module):
    """
    Physical attenuation model based on:
    attenuation_map = exp(-beta_D * othz)

    where:
    othz = z * eta (simplified version)

    Supports per-image parameters through camera_R and delta_theta_Z.
    """

    def __init__(self,
                 init_focal_length=100.0,  # mm
                 init_theta_Z=40.0,  # degrees
                 init_Yu=4000.0,  # mm
                 init_Zs=10000.0,  # mm
                 ccd_pixel_size=0.0045,
                 use_per_image_params=False):
        super().__init__()

        self.use_per_image_params = use_per_image_params

        # Learnable parameters
        self.beta_D = nn.Parameter(torch.tensor([0.05, 0.03, 0.01]).reshape(3, 1, 1, 1))  # 1/m
        self.Yu = nn.Parameter(torch.tensor([init_Yu]))  # mm
        self.theta_Z = nn.Parameter(torch.tensor([init_theta_Z]))  # degrees
        self.focal_length = nn.Parameter(torch.tensor([init_focal_length]))  # mm
        self.Zs = nn.Parameter(torch.tensor([init_Zs]))  # mm

        # Alias for per-image mode
        self.theta_Z_world = self.theta_Z

        self.ccd_pixel_size = ccd_pixel_size
        self._first_forward = True

        mode_str = "PER-IMAGE" if use_per_image_params else "GLOBAL"
        print(f"Initialized AttenuateNetPhysical with:")
        print(f"  Mode: {mode_str}")
        print(f"  focal_length={init_focal_length}mm, theta_Z={init_theta_Z}deg, Yu={init_Yu}mm, Zs={init_Zs}mm")
        print(f"  beta_D: [0.05, 0.03, 0.01] for R,G,B (1/m)")

    def compute_othz(self, H, W, depth, device):
        """
        Compute optical path length for attenuation
        Simplified: othz = z * eta (removed Yu term for easier optimization)
        Original full formula was: othz = (Yu - yn/f * z) * sec(theta_Z) + z * eta
        """
        # Pixel coordinates
        y_coords = torch.arange(H, device=device).float() - (H - 1) / 2.0
        x_coords = torch.arange(W, device=device).float() - (W - 1) / 2.0

        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')

        # Physical coordinates (mm)
        xn = xx * self.ccd_pixel_size
        yn = -yy * self.ccd_pixel_size

        # Expand to batch
        B = depth.shape[0]
        xn_batch = xn.unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1)
        yn_batch = yn.unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1)

        # Compute eta
        eta = torch.sqrt(xn_batch**2 + yn_batch**2 + self.focal_length**2) / self.focal_length

        # Simplified: only use depth * eta term
        # (removed the Yu term: (Yu - yn/f * z) * sec(theta_Z))
        othz = depth * eta  # [B, 1, H, W]
        othz = torch.clamp(othz, 0.0, 1e4)  # Prevent negative or extreme values

        return othz

    def forward(self, depth, camera_R=None, delta_theta_Z=None):
        """
        Args:
            depth: [B, 1, H, W]
            camera_R: [3, 3] camera rotation matrix (optional)
            delta_theta_Z: scalar, additional zenith adjustment (optional)

        Returns:
            attenuation_map: [B, 3, H, W]
        """
        B, _, H, W = depth.shape
        device = depth.device

        # Clamp parameters to reasonable ranges
        with torch.no_grad():
            self.beta_D.data = torch.clamp(self.beta_D.data, 0.001, 1.5)  # Increased from 0.5 to 1.5 for turbid water
            self.Yu.data = torch.clamp(self.Yu.data, 1000.0, 12000.0)
            self.theta_Z.data = torch.clamp(self.theta_Z.data, 0.0, 80.0)
            self.focal_length.data = torch.clamp(self.focal_length.data, 10.0, 200.0)
            self.Zs.data = torch.clamp(self.Zs.data, 1000.0, 50000.0)

        # Print parameters on first forward
        if self._first_forward:
            print("\n" + "="*80)
            print("ATTENUATION MODEL - First Forward Call")
            print("="*80)
            print(f"beta_D (attenuation 1/m): R={self.beta_D[0,0,0,0].item():.6f}, G={self.beta_D[1,0,0,0].item():.6f}, B={self.beta_D[2,0,0,0].item():.6f}")
            print(f"Zs (scene depth):   {self.Zs.item():.1f}mm = {self.Zs.item()/1000:.2f}m")
            print(f"Yu (to water surface): {self.Yu.item():.1f}mm = {self.Yu.item()/1000:.2f}m")
            print(f"focal_length:       {self.focal_length.item():.2f}mm")
            print(f"theta_Z (zenith):   {self.theta_Z.item():.2f}°")
            print(f"Note: beta_D is constant (not depth-dependent)")
            print("="*80 + "\n")
            self._first_forward = False

        # Convert normalized depth [0,1] to physical depth in mm
        # In MATLAB: z = Zs * depth_map_value
        depth_physical = depth * self.Zs  # [B, 1, H, W], in mm (matches focal_length, xn, yn units)

        # Compute optical path using physical depth
        othz = self.compute_othz(H, W, depth_physical, device)  # [B, 1, H, W]
        othz = torch.clamp(othz, 0.0, 1e4)  # Prevent extreme values

        # Compute attenuation for each channel using constant beta_D
        # attenuation = exp(-beta_D * othz_meters)
        # Convert othz from mm to meters, beta_D is already in 1/m
        attenuation_list = []
        for c in range(3):
            # Convert beta_D from 1/m to 1/mm for unit consistency (all lengths in mm)
            beta_D_per_mm = self.beta_D[c] / 1000.0  # 1/m ÷ 1000 = 1/mm

            # Now all units are in mm: beta_D_per_mm (1/mm), othz (mm)
            exponent = beta_D_per_mm * othz  # (1/mm) * mm = dimensionless
            exponent = torch.clamp(exponent, 0.0, 20.0)  # Prevent exp overflow

            atten_c = torch.exp(-exponent)
            atten_c = torch.clamp(atten_c, 1e-6, 1.0)  # Ensure attenuation is in valid range
            attenuation_list.append(atten_c)

        attenuation_map = torch.cat(attenuation_list, dim=1)  # [B, 3, H, W]

        return attenuation_map


class EmbeddingInterpolationNet(nn.Module):
    """
    Learnable network for interpolating embeddings from nearby camera embeddings.

    Instead of simple inverse-distance weighting, this network learns to:
    1. Encode each neighbor's embedding + relative position
    2. Use attention to weight neighbors adaptively
    3. Decode to predict the target embedding

    Training: Leave-one-out strategy - predict each training camera's embedding
    from its neighbors, supervised by the true learned embedding.
    """

    def __init__(self, embed_dim=32, hidden_dim=64, num_heads=4):
        """
        Args:
            embed_dim: Dimension of appearance embeddings
            hidden_dim: Hidden dimension for encoder/decoder MLPs
            num_heads: Number of attention heads
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        # Neighbor feature encoder: [embed_dim + 4] -> [hidden_dim]
        # 4 = 3 (relative position) + 1 (distance)
        self.neighbor_encoder = nn.Sequential(
            nn.Linear(embed_dim + 4, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Multi-head attention for adaptive neighbor weighting
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # Output decoder: [hidden_dim] -> [embed_dim]
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embed_dim),
        )

        # Initialize weights
        self._init_weights()

        print(f"Initialized EmbeddingInterpolationNet:")
        print(f"  embed_dim={embed_dim}, hidden_dim={hidden_dim}, num_heads={num_heads}")
        print(f"  Input: neighbor_embed[{embed_dim}] + rel_pos[3] + dist[1]")

    def _init_weights(self):
        """Initialize weights for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, query_T, neighbor_Ts, neighbor_embeds):
        """
        Predict embedding for a query camera position from neighbor embeddings.

        Args:
            query_T: [3] target camera position (world coords)
            neighbor_Ts: [k, 3] neighbor camera positions
            neighbor_embeds: [k, embed_dim] neighbor embedding vectors

        Returns:
            [1, embed_dim] predicted embedding for query camera
        """
        k = neighbor_Ts.shape[0]
        device = query_T.device

        # Compute relative positions and distances
        rel_pos = neighbor_Ts - query_T.unsqueeze(0)  # [k, 3]
        dists = torch.norm(rel_pos, dim=1, keepdim=True)  # [k, 1]

        # Normalize relative position for better learning
        rel_pos_normalized = rel_pos / (dists + 1e-8)  # [k, 3] unit vectors

        # Concatenate neighbor features: [embed, rel_pos_normalized, dist]
        # Note: we use normalized direction + raw distance for better generalization
        neighbor_features = torch.cat([
            neighbor_embeds,           # [k, embed_dim]
            rel_pos_normalized,        # [k, 3]
            dists,                     # [k, 1]
        ], dim=1)  # [k, embed_dim + 4]

        # Encode each neighbor
        encoded = self.neighbor_encoder(neighbor_features)  # [k, hidden_dim]
        encoded = encoded.unsqueeze(0)  # [1, k, hidden_dim] for attention

        # Self-attention: use mean as query, all neighbors as key/value
        # This learns adaptive weighting of neighbors
        query = encoded.mean(dim=1, keepdim=True)  # [1, 1, hidden_dim]
        attn_out, attn_weights = self.attention(
            query, encoded, encoded
        )  # attn_out: [1, 1, hidden_dim], attn_weights: [1, 1, k]

        # Decode to embedding space
        predicted_embed = self.decoder(attn_out.squeeze(1))  # [1, embed_dim]

        return predicted_embed

    def get_attention_weights(self, query_T, neighbor_Ts, neighbor_embeds):
        """
        Get attention weights for visualization/analysis.
        Returns the same as forward() but also returns attention weights.
        """
        k = neighbor_Ts.shape[0]

        rel_pos = neighbor_Ts - query_T.unsqueeze(0)
        dists = torch.norm(rel_pos, dim=1, keepdim=True)
        rel_pos_normalized = rel_pos / (dists + 1e-8)

        neighbor_features = torch.cat([
            neighbor_embeds, rel_pos_normalized, dists
        ], dim=1)

        encoded = self.neighbor_encoder(neighbor_features).unsqueeze(0)
        query = encoded.mean(dim=1, keepdim=True)

        attn_out, attn_weights = self.attention(query, encoded, encoded)
        predicted_embed = self.decoder(attn_out.squeeze(1))

        return predicted_embed, attn_weights.squeeze()  # [k]

#=======================================================================
# class MultipleScatteringCompensation(nn.Module):
#     def __init__(self, hidden_dim=32):
#         super().__init()
#         self.ms_estimator = nn.Sequential(
#             nn.Conv2d(4, hidden_dim, kernel_size=3, padding=1),
#             nn.Relu(inplace=True),
#             nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(hidden_dim, 1, kernel_size=1),
#             nn.Sigmoid()
#         )
#         print(f"Initialized MultipleScatteringCompensation (hidden_dim={hidden_dim})")

#     def forward(self, depth, intensity):
#         x = torch.cat([depth, intensity], dim=1)
#         ms_ratio = self.ms_estimator(x) * 0.4

#     def apply_compensation(self, backscatter, depth):
#         ms_ratio = self.forward(depth, backscatter.mean(dim=1, keepdim=True))
#         compensated = backscatter * (1.0 + ms_ratio)
#         return torch.colamp(compensated, 0, 1)