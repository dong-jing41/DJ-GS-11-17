import math

from kornia.color import rgb_to_lab
import torch
import torch.nn as nn

class AttenuateLoss(nn.Module):
    def __init__(self, override=None):
        super().__init__()
        self.mse = nn.MSELoss()
        self.relu = nn.ReLU()
        self.target_intensity = 0.5
        self.override=override

    def forward(self, direct, J):
        if self.override is not None:
            return self.override

        # dxy: this doesn't seem to do much (just pushes to be between 0-1)
        saturation_loss = (self.relu(-J) + self.relu(J - 1)).square().mean()
        init_spatial = torch.std(direct, dim=[2, 3])
        channel_intensities = torch.mean(J, dim=[2, 3], keepdim=True)
        channel_spatial = torch.std(J, dim=[2, 3])
        intensity_loss = (channel_intensities - self.target_intensity).square().mean()
        spatial_variation_loss = self.mse(channel_spatial, init_spatial)
        if torch.any(torch.isnan(saturation_loss)):
            print("NaN saturation loss!")
        if torch.any(torch.isnan(intensity_loss)):
            print("NaN intensity loss!")
        if torch.any(torch.isnan(spatial_variation_loss)):
            print("NaN spatial variation loss!")
        return intensity_loss + spatial_variation_loss + saturation_loss

class BackscatterLoss(nn.Module):
    def __init__(self, override=None, cost_ratio=1000.):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.2)
        self.mse = nn.MSELoss()
        self.relu = nn.ReLU()
        self.cost_ratio = cost_ratio
        self.override=override

    def forward(self, direct, depth=None):
        if self.override is not None:
            return self.override

        pos = self.l1(self.relu(direct), torch.zeros_like(direct))
        neg = self.smooth_l1(self.relu(-direct), torch.zeros_like(direct))
        if (neg > 0):
            print(f"negative values inducing loss: {neg}")
        bs_loss = self.cost_ratio * neg + pos
        return bs_loss

class DarkChannelPriorLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_size = 41
        self.padding = self.patch_size // 2
        self.rgb_max = nn.MaxPool3d(
            kernel_size=(3, self.patch_size, self.patch_size),
            stride=1,
            padding=(0, self.padding, self.padding))
        self.l1 = nn.L1Loss()

    def forward(self, rgb, d=None):
        '''
        Following the procedure from:
        (1) Single image haze removal using dark channel prior (2009)

        * Run a 15x15 kernel across the whole image and take the minimum
        between all color channels

        Assumes rgb is in BCHW
        '''
        dcp = torch.abs(self.rgb_max(-rgb))
        loss = self.l1(dcp, torch.zeros_like(dcp))
        return loss, dcp

class DarkChannelPriorLossV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.num_depth_bins = 10
        self.pct = 0.01

    def rgb2gray(self, rgb):
        # https://docs.opencv.org/3.4/de/d25/imgproc_color_conversions.html
        # let's just use opencv standard values
        bs, _, h, w = rgb.size()
        gray = torch.zeros((bs, 1, h, w)).to(rgb.device)
        gray[:] = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        return gray

    def forward(self, rgb, d):
        '''
        Following the procedure from:
        (1) Single image haze removal using dark channel prior (2009)
        (2) A Method for Removing Water From Underwater Images (2019)

        * Bin up depth
        * Estimate darkest 1% color intensity value in each bin
        * Push these pixels to be black

        Assumes rgb is in BCHW
        '''
        d_min, d_max = d.min(), d.max()
        d_range = d_max - d_min

        loss = 0.0

        gray = self.rgb2gray(rgb)
        dcp = torch.zeros_like(gray)

        for i in range(self.num_depth_bins):
            # yes i'm creating a copy of the gray image every time
            gray = self.rgb2gray(rgb)

            lo = d_min + i * d_range / self.num_depth_bins
            hi = d_min + (i + 1) * d_range / self.num_depth_bins

            d_mask = torch.logical_and(d >= lo, d < hi)
            num_vals = torch.sum(d_mask)

            if num_vals == 0:
                print(f"empty depth bin")
                continue

            gray_bin = gray[d_mask]
            sorted_gray_bin, _ = torch.sort(gray_bin)

            try:
                gray_threshold = sorted_gray_bin[math.ceil(num_vals * self.pct) - 1]
            except:
                import pdb; pdb.set_trace()

            lt_gray_thresh = gray <= gray_threshold

            dcp_mask = torch.logical_and(d_mask, lt_gray_thresh)
            dcp[dcp_mask] = gray[dcp_mask]

        loss = self.l1(dcp, torch.zeros_like(dcp))

        return loss, dcp

class DarkChannelPriorLossV3(nn.Module):
    def __init__(self, cost_ratio=1000.):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.2)
        self.mse = nn.MSELoss()
        self.relu = nn.ReLU()
        self.cost_ratio = cost_ratio

    def forward(self, direct, depth=None):
        pos = self.l1(self.relu(direct), torch.zeros_like(direct))
        neg = self.smooth_l1(self.relu(-direct), torch.zeros_like(direct))
        # if (neg > 0):
        #     print(f"negative values inducing loss: {neg}")
        bs_loss = self.cost_ratio * neg + pos
        return bs_loss, torch.zeros_like(direct)

class DeattenuateLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.relu = nn.ReLU()
        self.target_intensity = 0.5

    def forward(self, direct, J):
        saturation_loss = (self.relu(-J) + self.relu(J - 1)).square().mean()
        init_spatial = torch.std(direct, dim=[2, 3])
        channel_intensities = torch.mean(J, dim=[2, 3], keepdim=True)
        channel_spatial = torch.std(J, dim=[2, 3])
        intensity_loss = (channel_intensities - self.target_intensity).square().mean()
        spatial_variation_loss = self.mse(channel_spatial, init_spatial)
        if torch.any(torch.isnan(saturation_loss)):
            print("NaN saturation loss!")
        if torch.any(torch.isnan(intensity_loss)):
            print("NaN intensity loss!")
        if torch.any(torch.isnan(spatial_variation_loss)):
            print("NaN spatial variation loss!")
        return saturation_loss + intensity_loss + spatial_variation_loss

class GrayWorldPriorLoss(nn.Module):
    def __init__(self, target_intensity=0.5):
        super().__init__()
        self.target_intensity = target_intensity

    def forward(self, J):
        '''
        J: bchw or bc(flat)
        '''
        if len(J.size()) == 4:
            channel_intensities = torch.mean(J, dim=[-2, -1], keepdim=True)
        elif len(J.size()) == 3:
            channel_intensities = torch.mean(J, dim=[-1])
        else:
            assert False
        intensity_loss = (channel_intensities - self.target_intensity).square().mean()
        if torch.any(torch.isnan(intensity_loss)):
            print("NaN intensity loss!")
        return intensity_loss

class RgbSpatialVariationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, J, direct):
        init_spatial = torch.std(direct, dim=[2, 3])
        channel_spatial = torch.std(J, dim=[2, 3])
        spatial_variation_loss = self.mse(channel_spatial, init_spatial)
        if torch.any(torch.isnan(spatial_variation_loss)):
            print("NaN spatial variation loss!")
        return spatial_variation_loss

class RgbSaturationLoss(nn.Module):
    '''
    useful for keeping tensor values corresponding to an image within a range
    e.g. to penalize for being outside of [0, 1] set saturation val to 1.0
    '''
    def __init__(self, saturation_val: float):
        super().__init__()
        self.relu = nn.ReLU()
        self.saturation_val = saturation_val

    def forward(self, rgb):
        saturation_loss = (self.relu(-rgb) + self.relu(rgb - self.saturation_val)).square().mean()
        if torch.any(torch.isnan(saturation_loss)):
            print("NaN saturation loss!")
        return saturation_loss

class AlphaBackgroundLoss(nn.Module):
    '''
    penalize alpha mask for values close (by L2 norm RGB) to the background color

    should probably detach rgb and background when they come into this
    '''
    def __init__(self, use_kornia: bool = False):
        super().__init__()
        self.use_kornia = use_kornia
        if use_kornia:
            self.range = math.sqrt(100 * 100 + 255 * 255 + 255 * 255)
            self.threshold = 50
        else:
            self.range = math.sqrt(3)
            self.threshold = 0.2 * math.sqrt(3)
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def forward(self, rgb, background, alpha):
        if self.use_kornia:
            lab_background = rgb_to_lab(background.reshape(3, 1, 1))
            lab_image = rgb_to_lab(rgb)
            diff = lab_image - lab_background
            dist = torch.linalg.vector_norm(diff, dim=0)
        else:
            if len(rgb.size()) == 2:
                diff = rgb - background
                dist = torch.linalg.vector_norm(diff, dim=1)
            else:
                # Support both fixed background (3,) and spatially-varying background (3, H, W)
                if background.numel() == 3:  # Fixed background color
                    diff = rgb - background.reshape(3, 1, 1)
                else:  # Spatially-varying background (e.g., backscatter)
                    diff = rgb - background
                dist = torch.linalg.vector_norm(diff, dim=0)

        # other approach
        new_approach = False
        if new_approach:
            clamped_diff = torch.max(dist - self.threshold, torch.Tensor([0.0]).cuda())
            if self.use_kornia:
                mask = torch.exp(-clamped_diff / 10)
            else:
                mask = torch.exp(-clamped_diff / 0.05)
            masked_alpha = alpha * mask
            try:
                if torch.sum(mask) == 0:
                    loss = torch.Tensor([0.0]).squeeze().cuda()
                else:
                    loss = self.mse(masked_alpha, torch.zeros_like(masked_alpha))
            except:
                import pdb; pdb.set_trace()
        else:
            mask = dist < self.threshold
            if len(alpha.size()) == 1:
                masked_alpha = alpha[mask]
            else:
                masked_alpha = alpha[:, mask]
            try:
                if torch.sum(mask) == 0:
                    loss = torch.Tensor([0.0]).squeeze().cuda()
                else:
                    loss = self.l1(masked_alpha, torch.zeros_like(masked_alpha))
            except:
                import pdb; pdb.set_trace()
        return loss


def mixture_of_laplacians_loss(x):
    lp1 = torch.exp(-torch.abs(x)/0.1)
    lp2 = torch.exp(-torch.abs(1-x)/0.1)
    return -torch.mean(torch.log(lp1 + lp2))


class UnderwaterColorPriorLoss(nn.Module):
    """
    Color prior loss for underwater physical parameters

    Enforces physical constraints on color channels:
    1. Backscatter Bs: Blue/Green > Red (water scatters blue-green more)
       Constraint: Bs_B > Bs_G > Bs_R
    2. Attenuation beta: Red > Green > Blue (red attenuates faster)
       Constraint: beta_R > beta_G > beta_B
    """
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()

    def forward(self, Bs, beta):
        """
        Args:
            Bs: Backscatter strength [3, 1, 1] or [3, 1, 1, 1]
            beta: Attenuation coefficient [3, 1, 1, 1]

        Returns:
            loss: Color prior loss value
        """
        # Flatten to [3]
        Bs_flat = Bs.flatten()[:3]  # [R, G, B]
        beta_flat = beta.flatten()[:3]  # [R, G, B]

        # Constraint 1: Bs_B > Bs_G > Bs_R (blue scatters most)
        # Penalize if Bs_R >= Bs_G or Bs_G >= Bs_B
        bs_loss = self.relu(Bs_flat[0] - Bs_flat[1] + 0.01) + \
                  self.relu(Bs_flat[1] - Bs_flat[2] + 0.01)

        # Constraint 2: beta_R > beta_G > beta_B (red attenuates fastest)
        # Penalize if beta_G >= beta_R or beta_B >= beta_G
        beta_loss = self.relu(beta_flat[1] - beta_flat[0] + 0.001) + \
                    self.relu(beta_flat[2] - beta_flat[1] + 0.001)

        return bs_loss + beta_loss


class WhiteBalanceLoss(nn.Module):
    """
    White balance loss based on photonEQ calculation from TPAMI paper
    Implements the approach from fitalver2_1.m lines 138-159

    Instead of using pre-computed photonEQ, this loss encourages the restored
    image J to have balanced channel ratios in high-intensity regions (peaks).

    The key insight from MATLAB code:
    1. After removing backscatter and attenuation, find peaks in Ihpf
    2. At peak locations, channel ratios should be balanced
    3. mat = Ihpf(maxloc,:) / Ihpf(maxloc,2) should be close to [1, 1, 1]
    """
    def __init__(self, percentile=97.0):
        super().__init__()
        self.percentile = percentile
        self.mse = nn.MSELoss()

    def forward(self, J):
        """
        Args:
            J: Restored clear image after removing backscatter and attenuation [B, 3, H, W]
                In MATLAB this corresponds to Ihpf after:
                Ihpf = (I - Bs*(1-exp(-betab*z)) - C) * exp(betaD_correction)

        Returns:
            loss: White balance loss value
        """
        B, C, H, W = J.shape
        device = J.device

        total_loss = 0.0

        for b in range(B):
            # Get single image [3, H, W]
            img = J[b]  # [3, H, W]

            # Flatten spatial dimensions
            img_flat = img.reshape(3, -1)  # [3, H*W]

            # Find high-percentile pixels for each channel (similar to findpeaks)
            # We use high percentile as proxy for peak regions
            percentile_vals = torch.zeros(3, device=device)
            for c in range(3):
                percentile_vals[c] = torch.quantile(img_flat[c], self.percentile / 100.0)

            # Find locations that are high-intensity across all channels
            # This mimics: hplocs = intersect(intersect(hp(1).locs, hp(2).locs), hp(3).locs)
            high_mask = torch.ones(H * W, dtype=torch.bool, device=device)
            for c in range(3):
                high_mask = high_mask & (img_flat[c] >= percentile_vals[c])

            # If we have common high-intensity pixels
            if high_mask.sum() > 0:
                # Get the pixel with maximum L2 norm among high-intensity pixels
                # This mimics: [~,maxloc] = max(vecnorm(Ihpf(hplocs,:), 2, 2))
                high_pixels = img_flat[:, high_mask]  # [3, N_high]
                norms = torch.norm(high_pixels, dim=0)  # [N_high]
                max_idx = torch.argmax(norms)
                pixel_at_peak = high_pixels[:, max_idx]  # [3]
            else:
                # Fallback: use pixel with maximum L2 norm globally
                # This mimics: [~,maxloc] = max(vecnorm(Ihpf(:,:), 2, 2))
                norms = torch.norm(img_flat, dim=0)  # [H*W]
                max_idx = torch.argmax(norms)
                pixel_at_peak = img_flat[:, max_idx]  # [3]

            # Compute channel ratios relative to green channel
            # mat = Ihpf(maxloc,:) / Ihpf(maxloc,2)
            green_val = pixel_at_peak[1] + 1e-8
            channel_ratios = pixel_at_peak / green_val  # [3]

            # After white balance, ratios should be [1, 1, 1]
            # mat = mat / max(mat) should give [~1, 1, ~1]
            # photonEQ = (1./mat) * whitefactor makes the final result balanced
            # So we directly push channel_ratios toward [1, 1, 1]
            expected_ratios = torch.ones(3, device=device)

            # Loss: encourage balanced ratios at peak locations
            loss = self.mse(channel_ratios, expected_ratios)
            total_loss += loss

        return total_loss / B


class LowPercentileConsistencyLoss(nn.Module):
    """
    Low-percentile consistency loss based on MATLAB code.

    The MATLAB code weights low-percentile fitting 3x more than high-percentile:
        3 * (Ilp - model) vs 1 * (Ihp - model)

    This loss encourages the restored image J to have consistent behavior
    in dark regions, not just bright regions.
    """
    def __init__(self, percentile=5.0, top_k=16):
        super().__init__()
        self.percentile = percentile
        self.top_k = top_k

    def forward(self, J):
        """
        Args:
            J: Restored clear image [B, 3, H, W]
        Returns:
            loss: Low percentile consistency loss
        """
        B, C, H, W = J.shape
        device = J.device
        total_loss = 0.0

        for b in range(B):
            img = J[b]  # [3, H, W]
            img_flat = img.reshape(3, -1)  # [3, H*W]

            # Find low-percentile threshold for each channel
            percentile_vals = torch.zeros(3, device=device)
            for c in range(3):
                percentile_vals[c] = torch.quantile(img_flat[c], self.percentile / 100.0)

            # Find pixels that are low-intensity across all channels
            low_mask = torch.ones(H * W, dtype=torch.bool, device=device)
            for c in range(3):
                low_mask = low_mask & (img_flat[c] <= percentile_vals[c])

            if low_mask.sum() > 0:
                low_pixels = img_flat[:, low_mask]  # [3, N_low]
                # For dark regions, we want minimum variance (consistent dark level)
                # Use bottom-k darkest pixels
                norms = torch.norm(low_pixels, dim=0)
                k = min(self.top_k, low_pixels.shape[1])
                _, bottom_indices = torch.topk(norms, k, largest=False)
                bottom_pixels = low_pixels[:, bottom_indices]  # [3, k]
            else:
                # Fallback: use globally darkest pixels
                norms = torch.norm(img_flat, dim=0)
                k = min(self.top_k, img_flat.shape[1])
                _, bottom_indices = torch.topk(norms, k, largest=False)
                bottom_pixels = img_flat[:, bottom_indices]

            # Dark regions after restoration should be close to zero (black level)
            # and have balanced channels (no color cast in shadows)
            mean_dark = bottom_pixels.mean(dim=1)  # [3]

            # Loss 1: Dark regions should be close to zero
            dark_level_loss = torch.abs(mean_dark).mean()

            # Loss 2: Dark regions should have balanced RGB (no color cast)
            # Variance across channels should be low
            channel_variance = torch.var(mean_dark)

            loss = dark_level_loss + channel_variance
            total_loss += loss

        return total_loss / B


class VarianceConsistencyLoss(nn.Module):
    """
    Variance consistency loss based on MATLAB fitalver2_1.m

    The restored image variance should follow the physical model:
        Var(J) = Var(I) * exp(2 * beta_D * z)

    After removing backscatter and attenuation, the variance should be
    consistent with the depth-dependent attenuation model.
    """
    def __init__(self, patch_size=32):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, J, depth, attenuation_map):
        """
        Args:
            J: Restored clear image [B, 3, H, W]
            depth: Depth map [B, 1, H, W]
            attenuation_map: exp(-beta_D * depth) [B, 3, H, W]
        Returns:
            loss: Variance consistency loss
        """
        B, C, H, W = J.shape
        device = J.device

        # Compute local variance using patches
        # Unfold into patches
        ps = self.patch_size
        if H < ps or W < ps:
            ps = min(H, W) // 2
            if ps < 4:
                return torch.tensor(0.0, device=device)

        # Pad to make divisible by patch_size
        pad_h = (ps - H % ps) % ps
        pad_w = (ps - W % ps) % ps
        J_padded = torch.nn.functional.pad(J, (0, pad_w, 0, pad_h), mode='reflect')
        depth_padded = torch.nn.functional.pad(depth, (0, pad_w, 0, pad_h), mode='reflect')
        atten_padded = torch.nn.functional.pad(attenuation_map, (0, pad_w, 0, pad_h), mode='reflect')

        # Reshape into patches
        H_new, W_new = H + pad_h, W + pad_w
        n_h, n_w = H_new // ps, W_new // ps

        J_patches = J_padded.reshape(B, C, n_h, ps, n_w, ps).permute(0, 2, 4, 1, 3, 5)  # [B, n_h, n_w, C, ps, ps]
        depth_patches = depth_padded.reshape(B, 1, n_h, ps, n_w, ps).permute(0, 2, 4, 1, 3, 5)
        atten_patches = atten_padded.reshape(B, C, n_h, ps, n_w, ps).permute(0, 2, 4, 1, 3, 5)

        # Compute variance per patch per channel
        J_var = J_patches.var(dim=(-2, -1))  # [B, n_h, n_w, C]
        atten_mean = atten_patches.mean(dim=(-2, -1))  # [B, n_h, n_w, C]

        # According to physical model: Var(I_restored) should scale with attenuation^2
        # Var(J) = Var(I) / attenuation^2
        # So Var(J) * attenuation^2 should be consistent across patches

        # Normalize variance by attenuation squared
        normalized_var = J_var * (atten_mean ** 2 + 1e-8)  # [B, n_h, n_w, C]

        # Loss: variance after normalization should be consistent (low variance across patches)
        # This encourages the model to correctly estimate depth-dependent attenuation
        var_consistency = normalized_var.var(dim=(1, 2)).mean()  # variance across spatial patches

        return var_consistency


class ChannelRatioLoss(nn.Module):
    """
    Channel ratio loss for ensuring physical consistency.

    In underwater images, channel ratios change with depth due to
    wavelength-dependent attenuation. This loss encourages the model
    to produce physically plausible channel relationships.
    """
    def __init__(self):
        super().__init__()

    def forward(self, J, depth):
        """
        Args:
            J: Restored clear image [B, 3, H, W]
            depth: Depth map [B, 1, H, W]
        Returns:
            loss: Channel ratio loss
        """
        B, C, H, W = J.shape
        device = J.device

        # Compute channel ratios
        eps = 1e-8
        R, G, B_ch = J[:, 0:1], J[:, 1:2], J[:, 2:3]

        # R/G and B/G ratios
        rg_ratio = R / (G + eps)
        bg_ratio = B_ch / (G + eps)

        # After proper restoration, ratios should be more uniform
        # (less depth-dependent variation)

        # Compute spatial variance of ratios (should be low for good restoration)
        rg_var = rg_ratio.var(dim=(2, 3)).mean()
        bg_var = bg_ratio.var(dim=(2, 3)).mean()

        # Also encourage ratios to be close to 1 (white balance)
        rg_deviation = torch.abs(rg_ratio.mean() - 1.0)
        bg_deviation = torch.abs(bg_ratio.mean() - 1.0)

        return rg_var + bg_var + 0.1 * (rg_deviation + bg_deviation)

