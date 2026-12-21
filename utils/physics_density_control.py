"""Optional, detached density-score compensation for underwater Gaussian splatting.

The attenuation map is a surface-level observation, not a per-Gaussian
transmission estimate. Sample it only at projected centres supported by
the rendered surface; joint mode also requires a consistent aligned prior.
No change to rendering, losses, optimizer gradients, or pruning.
"""

import math

import torch


MODES = ("joint", "attenuation", "reliability", "depth")


def validate_density_options(opt):
    if not opt.use_physics_density:
        return
    if opt.physics_density_mode not in MODES:
        raise ValueError(f"physics_density_mode must be one of {MODES}")
    if not all(math.isfinite(v) for v in (
        opt.physics_density_lambda, opt.physics_density_max_weight,
        opt.physics_density_depth_sigma, opt.physics_density_min_confidence,
        opt.physics_density_surface_tol, opt.physics_density_min_alpha,
    )):
        raise ValueError("Physics density options must be finite")
    if opt.physics_density_lambda < 0 or opt.physics_density_max_weight < 1:
        raise ValueError("Physics density lambda must be >= 0 and max_weight >= 1")
    if opt.physics_density_depth_sigma <= 0 or opt.physics_density_surface_tol <= 0:
        raise ValueError("Physics density depth sigma and surface tolerance must be positive")
    if not 0 <= opt.physics_density_min_confidence <= 1:
        raise ValueError("Physics density confidence must be in [0, 1]")
    if not 0 < opt.physics_density_min_alpha <= 1:
        raise ValueError("Physics density min_alpha must be in (0, 1]")
    if opt.physics_density_start_iter < 0 or opt.physics_density_warmup < 0:
        raise ValueError("Physics density start/warmup must be nonnegative")
    if not (opt.do_seathru and opt.use_physical_model and not opt.use_physical_model_v2
            and not opt.disable_attenuation):
        raise ValueError("Physics density requires --do_seathru --use_physical_model with attenuation enabled")
    if not opt.seathru_from_iter < opt.physics_density_start_iter < min(opt.densify_until_iter, opt.iterations):
        raise ValueError("Physics density start must be after physical-model activation and before densification ends")
    if opt.densification_interval <= 0:
        raise ValueError("Densification interval must be positive")
    first = max(opt.physics_density_start_iter, opt.densify_from_iter + 1)
    first_event = ((first + opt.densification_interval - 1) // opt.densification_interval) * opt.densification_interval
    if first_event >= min(opt.densify_until_iter, opt.iterations):
        raise ValueError("Physics density has no scheduled densification event")
    if opt.physics_density_mode in ("joint", "reliability") and not opt.use_multiview_mask:
        raise ValueError("Joint/reliability density requires --use_multiview_mask")
    if opt.physics_density_mode == "depth" and (not opt.filter_depth or not opt.norm_depth_max or opt.use_gt_depth):
        raise ValueError("Depth-only ablation requires normalized rendered depth")


def ramp_strength(iteration, start, warmup):
    if iteration < start:
        return 0.0
    return min(1.0, (iteration - start + 1) / max(1, warmup))


def _image_map(value, channels, height, width, device):
    if value is None:
        return None
    value = value.detach().to(device=device, dtype=torch.float32)
    if value.ndim == 4 and value.shape[0] == 1:
        value = value[0]
    if value.ndim == 2:
        value = value.unsqueeze(0)
    if tuple(value.shape) != (channels, height, width):
        raise ValueError(f"Density map must be {(channels, height, width)}, got {tuple(value.shape)}")
    return value


@torch.no_grad()
def compute_density_weights(xyz, visible, camera, raw_depth, alpha, background,
                            attenuation, normalized_depth, opt, strength=1.0):
    """Return [N_visible,1] weights in the same order as xyz[visible].

    raw_depth is alpha-composited camera-space z (before normalization).
    Remove the rendered background contribution before dividing by alpha.
    Projection matches the renderer's transposed matrices and ndc2Pix.
    Invalid, occluded or unsupported observations receive weight one.
    Diagnostics count observations, not distinct Gaussians across views.
    """
    xyz = xyz.detach()[visible].float()
    device = xyz.device
    height, width = int(camera.image_height), int(camera.image_width)
    weights = torch.ones((xyz.shape[0], 1), dtype=torch.float32, device=device)
    stats = torch.zeros(8, dtype=torch.float32, device=device)
    stats[0] = xyz.shape[0]
    stats[4] = xyz.shape[0]  # sum of weights including neutral observations
    if xyz.numel() == 0 or strength <= 0:
        return weights, stats

    points = torch.cat((xyz, torch.ones_like(xyz[:, :1])), dim=1)
    cam_z = (points @ camera.world_view_transform.detach().float())[:, 2]
    clip = points @ camera.full_proj_transform.detach().float()
    clip_w = clip[:, 3]
    safe_w = torch.where(clip_w.abs() > 1e-8, clip_w, torch.ones_like(clip_w))
    ndc = clip[:, :2] / safe_w[:, None]
    valid = (torch.isfinite(ndc).all(dim=1) & torch.isfinite(cam_z)
             & torch.isfinite(clip_w) & (clip_w > 1e-8)
             & (cam_z > camera.znear) & (cam_z < camera.zfar)
             & (ndc.abs() < 1).all(dim=1))
    # ndc2Pix(v,S) = ((v + 1) * S - 1) / 2; nearest pixel.
    # Clamp only for safe indexing; the original frustum mask still applies.
    safe_ndc = torch.nan_to_num(ndc, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
    u = ((safe_ndc[:, 0] + 1) * width * 0.5).floor().long().clamp(0, width - 1)
    v = ((safe_ndc[:, 1] + 1) * height * 0.5).floor().long().clamp(0, height - 1)

    a = _image_map(alpha, 1, height, width, device)[0, v, u]
    raw = _image_map(raw_depth, 1, height, width, device)[0, v, u]
    surface_z = (raw - background.detach().flatten()[0] * (1 - a)) / a.clamp_min(1e-6)
    surface_error = (cam_z - surface_z).abs() / surface_z.clamp_min(1e-6)
    surface_ok = (valid & torch.isfinite(a) & (a >= opt.physics_density_min_alpha)
                  & (a <= 1.0001) & torch.isfinite(surface_z) & (surface_z > 0)
                  & (surface_error <= opt.physics_density_surface_tol))
    stats[1] = surface_ok.sum()

    mode = opt.physics_density_mode
    if mode in ("joint", "attenuation"):
        transmission = _image_map(attenuation, 3, height, width, device)
        if transmission is None:
            return weights, stats
        t = transmission[:, v, u]
        attenuation_ok = torch.isfinite(t).all(dim=0) & ((t >= 0) & (t <= 1.0001)).all(dim=0)
        severity = (1 - t.mean(dim=0)).clamp(0, 1)
        stats[5] = torch.where(surface_ok & attenuation_ok, severity, 0.0).sum()
        stats[6] = (surface_ok & attenuation_ok).sum()
    else:
        attenuation_ok = torch.ones_like(surface_ok)
        severity = torch.ones_like(cam_z)

    if mode in ("joint", "reliability"):
        prior = _image_map(getattr(camera, "original_depth_image", None), 1, height, width, device)
        mask = _image_map(getattr(camera, "wat3r_mask", None), 1, height, width, device)
        if prior is None or mask is None:
            return weights, stats
        d = prior[0, v, u]
        # Camera stores masks from PILtoTorch in [0,1]; allow legacy byte masks.
        m = mask[0, v, u]
        m = torch.where(mask.amax() > 1.1, m / 255.0, m)
        e = (cam_z - d).abs() / d.clamp_min(1e-6)
        confidence = torch.exp(-e / opt.physics_density_depth_sigma)
        prior_ok = (torch.isfinite(d) & (d > 0) & torch.isfinite(m) & (m > 0.5)
                    & torch.isfinite(confidence) & (confidence >= opt.physics_density_min_confidence))
        stats[2] = (surface_ok & prior_ok).sum()
        stats[7] = torch.where(surface_ok & prior_ok, confidence, 0.0).sum()
    else:
        prior_ok = torch.ones_like(surface_ok)
        confidence = torch.ones_like(cam_z)

    if mode == "depth":
        # UCD-inspired control, NOT an exact reproduction of OceanXL/SPSA.
        # Three ranges of the existing normalized rendered-depth map.
        d_norm = _image_map(normalized_depth, 1, height, width, device)[0, v, u]
        severity = torch.where(d_norm >= 2/3, 1.0, torch.where(d_norm >= 1/3, 0.5, 0.0))
        attenuation_ok = torch.isfinite(d_norm) & (d_norm >= 0) & (d_norm <= 1.0001)

    supported = surface_ok & attenuation_ok & prior_ok
    bonus = torch.where(supported, severity * confidence, 0.0)
    w = (1 + opt.physics_density_lambda * strength * bonus).clamp(1, opt.physics_density_max_weight)
    weights[:, 0] = w
    stats[3] = (w > 1).sum()
    stats[4] = w.sum()
    return weights, stats


class DensityDiagnostics:
    """Aggregate diagnostics without synchronizing CUDA at each training step."""

    def __init__(self):
        self.stats = None
        self.steps = 0

    def add(self, stats):
        self.stats = stats.clone() if self.stats is None else self.stats + stats
        self.steps += 1

    def report(self, iteration, before, after, writer=None):
        if self.stats is None:
            return
        visible, surface, prior, boosted, weight_sum, severity_sum, severity_n, confidence_sum = self.stats.tolist()
        metrics = {
            "steps": self.steps,
            "visible_observations": int(visible),
            "surface_fraction": surface / max(visible, 1),
            "reliable_fraction": prior / max(visible, 1),
            "boosted_fraction": boosted / max(visible, 1),
            "mean_weight": weight_sum / max(visible, 1),
            "mean_attenuation": severity_sum / max(severity_n, 1),
            "mean_confidence": confidence_sum / max(prior, 1),
            "points_before": before,
            "points_after": after,
        }
        print(f"[physics-density {iteration}] " + " ".join(f"{k}={v:.6g}" for k, v in metrics.items()))
        if writer is not None:
            for key, value in metrics.items():
                writer.add_scalar("physics_density/" + key, value, iteration)
        self.stats = None
        self.steps = 0
