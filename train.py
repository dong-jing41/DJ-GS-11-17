#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
from datetime import datetime
import glob
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from typing import List
from random import randint
# from utils.loss_utils import l1_loss, ssim, depth_weighted_l1_loss, depth_weighted_l2_loss
#xiudai 21hang
from utils.loss_utils import l1_loss, ssim, depth_weighted_l1_loss, depth_weighted_l2_loss, mask_weighted_l1_loss, depth_gradient_loss
from gaussian_renderer import render, render_depth, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.general_utils import inverse_sigmoid
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import torchvision
from PIL import Image
import torchvision.transforms.functional as TF
from deepseecolor.losses import RgbSaturationLoss

# ===========================================================================
def compute_depth_loss(rendered_depth, prior_depth):
    rendered_f = rendered_depth.view(-1).float()
    prior_f = prior_depth.view(-1).float()
    A = torch.stack([rendered_f, torch.ones_like(rendered_f)], dim=-1)
    sol = torch.linalg.lstsq(A, prior_f.unsqueeze(-1)).solution
    s, t = sol[0, 0], sol[1, 0]

    aligned_depth = s * rendered_depth + t
    return torch.mean(torch.abs(aligned_depth - prior_depth))
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

# import kornia.morphology as morph
from deepseecolor.models import (
    AttenuateNet,
    AttenuateNetV2,
    AttenuateNetV3,
    BackscatterNet,
    BackscatterNetV2,
)
from deepseecolor.models_physical import (
    BackscatterNetPhysical,
    AttenuateNetPhysical,
)

from deepseecolor.losses import (
    AlphaBackgroundLoss,
    AttenuateLoss,
    BackscatterLoss,
    DarkChannelPriorLoss,
    DarkChannelPriorLossV2,
    DarkChannelPriorLossV3,
    GrayWorldPriorLoss,
    RgbSpatialVariationLoss,
    RgbSaturationLoss,
    UnderwaterColorPriorLoss,
    WhiteBalanceLoss,
    LowPercentileConsistencyLoss,
    VarianceConsistencyLoss,
    ChannelRatioLoss,
    mixture_of_laplacians_loss
)
from deepseecolor.depth_losses import SmoothDepthLoss

from lpipsPyTorch import lpips
from metrics import readImages, read_image
from render_uw import estimate_atmospheric_light, render_set
from utils.sh_utils import SH2RGB
from utils.physics_density_control import (
    DensityDiagnostics, compute_density_weights, ramp_strength, validate_density_options,
)

def training(model_params, opt_params, pipe_params, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    
    if model_params.do_scene_bb:
        scene_bounds_xxyyzz = [
            model_params.bb_xlo,
            model_params.bb_xhi,
            model_params.bb_ylo,
            model_params.bb_yhi,
            model_params.bb_zlo,
            model_params.bb_zhi,
        ]
        print(f"boundaries for camera/pcd: {scene_bounds_xxyyzz}")
        model_params.scene_bounds_xxyyzz = scene_bounds_xxyyzz

    validate_density_options(opt_params)
    if opt_params.use_physics_density and checkpoint:
        raise ValueError("Start a fresh run for physics-density experiments; the legacy resume loop does not restore the density schedule.")
    density_diagnostics = DensityDiagnostics() if opt_params.use_physics_density else None
    first_iter = 0
    tb_writer = prepare_output_and_logger(model_params)
    gaussians = GaussianModel(model_params.sh_degree, opt_params.do_isotropic)
    scene = Scene(model_params, gaussians, shuffle=opt_params.shuffle)

    # deep see color
    if opt_params.do_seathru:
        # Use physical models V2 (conv-based with physical constraints)
        if hasattr(opt_params, 'use_physical_model_v2') and opt_params.use_physical_model_v2:
            print("Using physical underwater models V2 (conv-based with physical constraints)")

            # Physical parameters (same as models_physical.py)
            focal_length = 100.0  # mm
            theta_Z = 40.0  # degrees
            theta_A = 180.0  # degrees
            Yu = 4000.0  # mm
            Zs = 10000.0  # mm (10m scene depth)
            g = 0.924  # Henyey-Greenstein asymmetry parameter (0.7-0.95 for ocean water)
            ccd_pixel_size = 0.0045  # mm/pixel

            bs_model = BackscatterNetPhysicalV2(
                init_focal_length=focal_length,
                init_theta_Z=theta_Z,
                init_theta_A=theta_A,
                init_g=g,
                init_Zs=Zs,
                ccd_pixel_size=ccd_pixel_size,
                use_residual=opt_params.use_bs_residual,
                scale=opt_params.bs_scale,
                do_sigmoid=opt_params.do_sigmoid_bs
            ).cuda()

            at_model = AttenuateNetPhysicalV2(
                init_focal_length=focal_length,
                init_theta_Z=theta_Z,
                init_Yu=Yu,
                init_Zs=Zs,
                ccd_pixel_size=ccd_pixel_size,
                scale=opt_params.at_scale,
                do_sigmoid=opt_params.do_sigmoid_at,
                init_vals=True
            ).cuda()
        # Use physical models based on TPAMI 2025 paper
        elif hasattr(opt_params, 'use_physical_model') and opt_params.use_physical_model:
            print("Using physical underwater image formation models (TPAMI 2025)")
            # UNIT CONVENTION: All lengths in millimeters (mm)
            # Beta coefficients in models use 1/meter (standard for underwater optics)
            # Conversion happens inside the models: depth_mm / 1000.0 = depth_m

            focal_length = 100.0  # mm (typical underwater camera)
            theta_Z = 40.0  # degrees (light zenith angle, sun elevation)
            theta_A = 180.0  # degrees (light azimuth angle, sun direction)
            Yu = 4000.0  # mm (distance to water surface from camera)
            Zs = 10000.0  # mm (scene max depth: 10000mm = 10m)
            miu = 3.7  # dimensionless (Junge slope parameter, range 3-5)
            n = 1.34  # dimensionless (water refraction index, range 1.33-1.47)
            ccd_pixel_size = 0.0045  # mm/pixel (CCD sensor pixel size)

            # Check if per-image params mode is enabled
            use_per_image = getattr(opt_params, 'use_per_image_params', False)

            bs_model = BackscatterNetPhysical(
                init_focal_length=focal_length,
                init_theta_Z=theta_Z,
                init_theta_A=theta_A,
                init_miu=miu,
                init_n=n,
                init_Zs=Zs,
                ccd_pixel_size=ccd_pixel_size,
                use_residual=opt_params.use_bs_residual,
                use_per_image_params=use_per_image
            ).cuda()

            at_model = AttenuateNetPhysical(
                init_focal_length=focal_length,
                init_theta_Z=theta_Z,
                init_Yu=Yu,
                init_Zs=Zs,
                ccd_pixel_size=ccd_pixel_size,
                use_per_image_params=use_per_image
            ).cuda()
        else:
            # Use original learned models
            bs_model = BackscatterNetV2(use_residual=opt_params.use_bs_residual, scale=opt_params.bs_scale, do_sigmoid=opt_params.do_sigmoid_bs).cuda()
            if opt_params.use_at_v2:
                at_model = AttenuateNetV2(scale=opt_params.at_scale, do_sigmoid=opt_params.do_sigmoid_at).cuda()
            elif opt_params.use_at_v3:
                at_model = AttenuateNetV3(scale=opt_params.at_scale, do_sigmoid=opt_params.do_sigmoid_at, init_vals=not opt_params.do_sigmoid_at).cuda()
            else:
                at_model = AttenuateNet(scale=opt_params.at_scale, do_sigmoid=opt_params.do_sigmoid_at).cuda()

        bs_optimizer = torch.optim.Adam(bs_model.parameters(), lr=opt_params.bs_at_lr)
        at_optimizer = torch.optim.Adam(at_model.parameters(), lr=opt_params.bs_at_lr)
        

    # Per-image appearance embedding (optional, for physical model only)
    appearance_embedding = None
    embedding_optimizer = None
    uid_to_idx = None

    if opt_params.do_seathru and getattr(opt_params, 'use_physical_model', False):
        if getattr(opt_params, 'use_appearance_embedding', False):
            from deepseecolor.models_physical import AppearanceEmbedding

            # Get number of training images
            train_cameras = scene.getTrainCameras()
            num_images = len(train_cameras)

            # Create uid -> index mapping
            uid_to_idx = {cam.uid: i for i, cam in enumerate(train_cameras)}

            # Get embedding parameters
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

            # Lower learning rate for embedding (0.1x physical model lr)
            embedding_lr = opt_params.bs_at_lr * 0.1
            embedding_optimizer = torch.optim.Adam(appearance_embedding.parameters(), lr=embedding_lr)

            print(f"Created AppearanceEmbedding: {num_images} images, embed_dim={embed_dim}, lr={embedding_lr}")
            if use_embed_camera_rotation:
                print(f"  -> Using camera_R to compute base angles from world coords")

    # Learned embedding interpolation network (optional)
    interp_net = None
    interp_optimizer = None
    train_camera_positions = None

    if opt_params.do_seathru and appearance_embedding is not None:
        if getattr(opt_params, 'use_learned_interpolation', False):
            from deepseecolor.models_physical import EmbeddingInterpolationNet

            interp_hidden_dim = getattr(opt_params, 'interp_hidden_dim', 64)
            interp_num_heads = getattr(opt_params, 'interp_num_heads', 4)

            interp_net = EmbeddingInterpolationNet(
                embed_dim=embed_dim,
                hidden_dim=interp_hidden_dim,
                num_heads=interp_num_heads,
            ).cuda()

            interp_lr = opt_params.bs_at_lr * 0.1
            interp_optimizer = torch.optim.Adam(interp_net.parameters(), lr=interp_lr)

            # Precompute training camera positions for interpolation
            train_cameras = scene.getTrainCameras()
            train_camera_positions = torch.stack(
                [torch.from_numpy(cam.T).float() for cam in train_cameras]
            ).cuda()  # [N_train, 3]

            print(f"Created EmbeddingInterpolationNet: hidden_dim={interp_hidden_dim}, num_heads={interp_num_heads}")

    # Per-image color correction (optional, for physical model only)
    color_correction = None
    color_correction_optimizer = None

    if opt_params.do_seathru and getattr(opt_params, 'use_physical_model', False):
        if getattr(opt_params, 'use_color_correction', False):
            from deepseecolor.models_physical import PerImageColorCorrection

            # Get number of training images
            if uid_to_idx is None:
                train_cameras = scene.getTrainCameras()
                num_images = len(train_cameras)
                uid_to_idx = {cam.uid: i for i, cam in enumerate(train_cameras)}
            else:
                num_images = len(uid_to_idx)

            color_correction = PerImageColorCorrection(
                num_images=num_images,
            ).cuda()

            cc_lr = getattr(opt_params, 'color_correction_lr', 0.001)
            color_correction_optimizer = torch.optim.Adam(color_correction.parameters(), lr=cc_lr)

            print(f"Created PerImageColorCorrection: {num_images} images, lr={cc_lr}")

    depth_smooth_criterion = SmoothDepthLoss().cuda()
    gw_criterion = GrayWorldPriorLoss().cuda()
    rgb_sv_criterion = RgbSpatialVariationLoss().cuda()
    rgb_01_criterion = RgbSaturationLoss(saturation_val=1.0).cuda()
    rgb_sat_criterion = RgbSaturationLoss(saturation_val=0.7).cuda()
    alpha_bg_criterion = AlphaBackgroundLoss(use_kornia=opt_params.use_lab).cuda()
    wb_criterion = WhiteBalanceLoss(percentile=97.0).cuda()  # White balance loss for physical model
    lp_criterion = LowPercentileConsistencyLoss(percentile=5.0).cuda()  # Low percentile consistency loss
    var_criterion = VarianceConsistencyLoss(patch_size=32).cuda()  # Variance consistency loss
    channel_ratio_criterion = ChannelRatioLoss().cuda()  # Channel ratio loss
    color_prior_criterion = UnderwaterColorPriorLoss().cuda()  # Color prior loss for Bs and beta

    dsc_at_criterion = AttenuateLoss().cuda()
    dcp_criterion = DarkChannelPriorLossV3().cuda()

    gaussians.training_setup(opt_params)
    if checkpoint:
        print(f"Loading checkpoint: {checkpoint}")
        (model_params_ckpt, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params_ckpt, opt_params)

        # Load physical model parameters if do_seathru is enabled
        if opt_params.do_seathru and opt_params.use_physical_model:
            checkpoint_dir = os.path.dirname(checkpoint)
            checkpoint_iter = checkpoint.split('chkpnt')[-1].replace('.pth', '')
            bs_checkpoint = os.path.join(checkpoint_dir, f"backscatter_{checkpoint_iter}.pth")
            at_checkpoint = os.path.join(checkpoint_dir, f"attenuate_{checkpoint_iter}.pth")

            if os.path.exists(bs_checkpoint):
                print(f"Loading BackscatterNet parameters from {bs_checkpoint}")
                bs_model.load_state_dict(torch.load(bs_checkpoint))
                print("\n" + "="*80)
                print("BACKSCATTER MODEL - Loaded Parameters")
                print("="*80)
                print(f"Bs (backscatter coeff):  R={bs_model.Bs[0,0,0].item():.4f}, G={bs_model.Bs[1,0,0].item():.4f}, B={bs_model.Bs[2,0,0].item():.4f}")
                print(f"beta (attenuation 1/m): R={bs_model.beta[0,0,0,0].item():.6f}, G={bs_model.beta[1,0,0,0].item():.6f}, B={bs_model.beta[2,0,0,0].item():.6f}")
                print(f"Zs (scene depth):       {bs_model.Zs.item():.1f}mm = {bs_model.Zs.item()/1000:.2f}m")
                print(f"focal_length:           {bs_model.focal_length.item():.2f}mm")
                print(f"theta_Z (zenith):       {bs_model.theta_Z.item():.2f}°")
                print(f"theta_A (azimuth):      {bs_model.theta_A.item():.2f}°")
                print(f"miu (Junge slope):      {bs_model.miu.item():.4f}")
                print(f"n (refraction):         {bs_model.n.item():.4f}")
                print("="*80 + "\n")
            else:
                print(f"Warning: BackscatterNet checkpoint not found at {bs_checkpoint}, using initialized parameters")

            if os.path.exists(at_checkpoint):
                print(f"Loading AttenuateNet parameters from {at_checkpoint}")
                at_model.load_state_dict(torch.load(at_checkpoint))
                print("\n" + "="*80)
                print("ATTENUATION MODEL - Loaded Parameters")
                print("="*80)
                print(f"beta_D (attenuation 1/m): R={at_model.beta_D[0,0,0,0].item():.6f}, G={at_model.beta_D[1,0,0,0].item():.6f}, B={at_model.beta_D[2,0,0,0].item():.6f}")
                print(f"Zs (scene depth):         {at_model.Zs.item():.1f}mm = {at_model.Zs.item()/1000:.2f}m")
                print(f"Yu (to water surface):    {at_model.Yu.item():.1f}mm = {at_model.Yu.item()/1000:.2f}m")
                print(f"focal_length:             {at_model.focal_length.item():.2f}mm")
                print(f"theta_Z (zenith):         {at_model.theta_Z.item():.2f}°")
                print("="*80 + "\n")
            else:
                print(f"Warning: AttenuateNet checkpoint not found at {at_checkpoint}, using initialized parameters")

            # Load appearance embedding checkpoint if enabled
            if appearance_embedding is not None:
                embed_checkpoint = os.path.join(checkpoint_dir, f"appearance_embedding_{checkpoint_iter}.pth")
                if os.path.exists(embed_checkpoint):
                    print(f"Loading AppearanceEmbedding from {embed_checkpoint}")
                    appearance_embedding.load_state_dict(torch.load(embed_checkpoint))
                else:
                    print(f"Warning: AppearanceEmbedding checkpoint not found at {embed_checkpoint}, using initialized parameters")

    '''
    this bg color gets passed to the renderer
    '''
    bg_color = [1, 1, 1] if model_params.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    if opt_params.random_background:
        bg = torch.rand((3), device="cuda")
    else:
        bg = background

    '''
    this lets us learn background
    '''
    learned_bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    if opt_params.learn_background:
        assert not model_params.white_background
        bg_init = torch.rand((3), device="cuda")
        bg_init[2] = 0.8 # make the b channel high to start
        bg_init[1] = 0.25 # make the g channel high to start
        bg_init[0] = 0.05 # make the r channel low to start
        learned_bg = torch.nn.Parameter(inverse_sigmoid(bg_init.requires_grad_(True)))
        bg_optimizer = torch.optim.Adam([learned_bg], lr=opt_params.bg_lr)

    #10.4========================================================
    from scene.pose_appearance import PoseAppearance
    pose_optimizer = None
    gaussians.pose_appearance = None
    if opt_params.use_pose_appearance:
        xyz_initial = gaussians.get_xyz.detach()
        center = xyz_initial.mean(dim=0)
        scale = (
            xyz_initial - center
        ).norm(dim=-1).median().clamp_min(1e-6)
        gaussians.pose_appearance = PoseAppearance(
            center, scale
        ).to(xyz_initial.device)
        pose_optimizer = torch.optim.Adam(
            gaussians.pose_appearance.parameters(),
            lr=opt_params.pose_appearance_lr,
            weight_decay=1e-2
        )
    #============================================================
    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt_params.iterations), desc="Training progress")
    first_iter += 1

    # allocate tensors outside the training loop
    depth_l1_loss = torch.Tensor([0.0]).squeeze().cuda()
    depth_smooth_loss = torch.Tensor([0.0]).squeeze().cuda()
    dcp_loss = torch.Tensor([0.0]).squeeze().cuda()
    gw_loss = torch.Tensor([0.0]).squeeze().cuda()
    rgb_01_loss = torch.Tensor([0.0]).squeeze().cuda()
    rgb_sv_loss = torch.Tensor([0.0]).squeeze().cuda()
    rgb_sat_loss = torch.Tensor([0.0]).squeeze().cuda()
    alpha_bg_loss = torch.Tensor([0.0]).squeeze().cuda()
    dsc_at_loss = torch.Tensor([0.0]).squeeze().cuda()
    binf_loss = torch.Tensor([0.0]).squeeze().cuda()
    alpha_smooth_loss = torch.Tensor([0.0]).squeeze().cuda()
    opacity_prior_loss = torch.Tensor([0.0]).squeeze().cuda()
    wb_loss = torch.Tensor([0.0]).squeeze().cuda()  # White balance loss
    lp_loss = torch.Tensor([0.0]).squeeze().cuda()  # Low percentile loss
    var_loss = torch.Tensor([0.0]).squeeze().cuda()  # Variance consistency loss
    channel_ratio_loss = torch.Tensor([0.0]).squeeze().cuda()  # Channel ratio loss
    interp_loss = torch.Tensor([0.0]).squeeze().cuda()  # Interpolation loss
    dl1 = torch.Tensor([0.0]).squeeze().cuda()

    '''
    training loop
    '''
    iteration = 1
    bs_update_counter = 0
    at_update_counter = 0
    bs_update_iter = 0
    at_update_iter = 0
    at_inited = False
    bs_inited = False

    update_gs_color_counter = 0
    adjust_gs_colors_for_cc = False

    done_binf_init_with_bg = False
    print_message_once = False
    while iteration < opt_params.iterations + 1:
        # # maybe this will help?
        # torch.cuda.empty_cache()
        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Freeze the gaussian model as necessary
        if iteration == opt_params.freeze_gs_from_iter:
            gaussians.freeze_parameters(xyz=True, colors=False, opacity=True, scaling=True, rotation=True)
        if iteration == opt_params.unfreeze_gs_from_iter:
            print(f"[{iteration}] unfreezing gs parameters")
            gaussians.freeze_parameters(xyz=False, colors=False, opacity=False, scaling=False, rotation=False)
        if iteration == opt_params.seathru_from_iter + 1:
            if not print_message_once:
                print(f"[{iteration}] freezing gs parameters except color at seathru + 1")
                print_message_once = True
            gaussians.freeze_parameters(xyz=True, colors=False, opacity=True, scaling=True, rotation=True)
        if iteration == opt_params.seathru_from_iter + 2:
            print(f"[{iteration}] unfreezing gs parameters at seathru + 2")
            gaussians.freeze_parameters(xyz=False, colors=False, opacity=False, scaling=False, rotation=False)


        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        render_pkg = render(viewpoint_cam, gaussians, pipe_params, bg)
        rendered_image, image_alpha, viewspace_point_tensor, visibility_filter, radii = \
            render_pkg["render"], render_pkg["alpha"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        if opt_params.learn_background:
            if opt_params.bg_from_bs and opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
                # do not use learned background; rely on backscatter to hopefully fill this in
                image = rendered_image
                if not done_binf_init_with_bg:
                    # Only initialize B_inf for conv-based models (not physical models)
                    if hasattr(bs_model, 'B_inf'):
                        print(f"[{iteration}] updated bs_model B_inf with learned_bg parameters {torch.sigmoid(learned_bg)}")
                        bs_model.B_inf = torch.nn.Parameter(torch.clone(learned_bg.data).reshape(3, 1, 1)).cuda()
                        bs_optimizer = torch.optim.Adam(bs_model.parameters(), lr=opt_params.bs_at_lr)
                    else:
                        print(f"[{iteration}] Backscatter and attenuation init'd (physical model, no B_inf)")
                        bs_optimizer = torch.optim.Adam(bs_model.parameters(), lr=opt_params.bs_at_lr)
                    done_binf_init_with_bg = True
            else:
                bg_image = torch.sigmoid(learned_bg).reshape(3, 1, 1) * (1 - image_alpha)
                bgdetached_image = torch.sigmoid(learned_bg.detach()).reshape(3, 1, 1) * (1 - image_alpha)
                image = rendered_image + bg_image
        else:
            image = rendered_image

        render_depth_pkg = render_depth(viewpoint_cam, gaussians, pipe_params, bg)
        depth_image = render_depth_pkg["render"][0].unsqueeze(0)
        if opt_params.filter_depth:
            depth_image = depth_image / image_alpha
            if torch.any(torch.logical_or(torch.isnan(depth_image), torch.isinf(depth_image))):
                valid_depth_vals = depth_image[torch.logical_not(torch.logical_or(torch.isnan(depth_image), torch.isinf(depth_image)))]
                if len(valid_depth_vals) == 0:
                    print(f"[training] everything is nan")
                    not_nan_max = 100.0
                else:
                    not_nan_max = torch.max(valid_depth_vals).item()
                depth_image = torch.nan_to_num(depth_image, not_nan_max, not_nan_max)
            depth_image = depth_image / opt_params.normalize_depth
            if opt_params.norm_depth_max:
                if depth_image.min() != depth_image.max():
                    depth_image = (depth_image - depth_image.min()) / (depth_image.max() - depth_image.min())
                else:
                    depth_image = depth_image = depth_image / depth_image.max()

        if opt_params.use_gt_depth:
            assert viewpoint_cam.original_depth_image is not None
            depth_image = viewpoint_cam.original_depth_image.cuda()

        '''
        deep see color
        '''
        if opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
            image_batch = torch.unsqueeze(image, dim=0)
            depth_image_batch = torch.unsqueeze(depth_image, dim=0)

            # === Per-image color correction (if enabled) ===
            # Applied BEFORE physical model: J_corrected = J * color_mul
            if color_correction is not None and uid_to_idx is not None:
                cc_img_idx = uid_to_idx[viewpoint_cam.uid]
                image_batch = color_correction(image_batch, cc_img_idx)

                # Log color correction every 500 iterations
                if iteration % 500 == 0:
                    with torch.no_grad():
                        mul = color_correction.get_mul(cc_img_idx)
                        print(f"[Iter {iteration}] ColorCorrection (img {viewpoint_cam.uid}): mul=[{mul[0]:.3f}, {mul[1]:.3f}, {mul[2]:.3f}]")

            # === Per-image parameters from embedding (if enabled) ===
            delta_theta_Z = None
            delta_theta_A = None
            camera_R = None

            # Get camera_R if using per-image mode or embedding with camera rotation
            use_per_image = getattr(opt_params, 'use_per_image_params', False)
            use_embed_camera_rotation = getattr(opt_params, 'use_embed_camera_rotation', False)

            if use_per_image or (appearance_embedding is not None and use_embed_camera_rotation):
                camera_R = torch.from_numpy(viewpoint_cam.R).float().cuda()

            # Get per-image angle adjustments from embedding
            if appearance_embedding is not None and uid_to_idx is not None:
                img_idx = uid_to_idx[viewpoint_cam.uid]

                if use_embed_camera_rotation and camera_R is not None:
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

                # Log embedding output every 500 iterations
                if iteration % 500 == 0:
                    with torch.no_grad():
                        base_Z = embed_output.get('base_theta_Z_cam', None)
                        base_A = embed_output.get('base_theta_A_cam', None)
                        print(f"[Iter {iteration}] Embedding (img {viewpoint_cam.uid}, idx={img_idx}):")
                        if base_Z is not None:
                            print(f"  base_theta: Z={base_Z.item():.2f}°, A={base_A.item():.2f}°")
                        print(f"  delta_theta: Z={delta_theta_Z.item():.2f}°, A={delta_theta_A.item():.2f}°")

            # estimate attenuation
            if opt_params.disable_attenuation:
                direct = image_batch
            else:
                attenuation_map = at_model(depth_image_batch, camera_R=camera_R, delta_theta_Z=delta_theta_Z)
                attenuation_map_depth_detached = at_model(depth_image_batch.detach(), camera_R=camera_R, delta_theta_Z=delta_theta_Z)
                direct = image_batch * attenuation_map

            # z score
            if opt_params.do_z_score:
                direct_mean = direct.mean(dim=[2, 3], keepdim=True)
                direct_std = direct.std(dim=[2, 3], keepdim=True)
                direct_z = (direct - direct_mean) / direct_std
                clamped_z = torch.clamp(direct_z, -3, 3)
                direct_filtered = torch.clamp(
                    (clamped_z * direct_std) + torch.maximum(direct_mean, torch.Tensor([1. / 255]).cuda()), 0, 1)
                direct = direct_filtered

            # estimate backscatter
            backscatter = bs_model(depth_image_batch, camera_R=camera_R, delta_theta_Z=delta_theta_Z, delta_theta_A=delta_theta_A)
            if iteration % 100 == 0:
                with torch.no_grad():
                    bs_min = backscatter.min().item()
                    bs_max = backscatter.max().item()
                    bs_mean = backscatter.mean().item()
                    bs_r_mean = backscatter[:,0,:,:].mean().item()
                    bs_g_mean = backscatter[:,1,:,:].mean().item()
                    bs_b_mean = backscatter[:,2,:,:].mean().item()

                    at_min = attenuation_map.min().item()
                    at_max = attenuation_map.max().item()
                    at_mean = attenuation_map.mean().item()
                    at_r_mean = attenuation_map[:,0,:,:].mean().item()
                    at_g_mean = attenuation_map[:,1,:,:].mean().item()
                    at_b_mean = attenuation_map[:,2,:,:].mean().item()

                    depth_min = depth_image_batch.min().item()
                    depth_max = depth_image_batch.max().item()
                    depth_mean = depth_image_batch.mean().item()

                    print(f"[Iter {iteration}] Backscatter: "
                          f"min={bs_min:.4f}, max={bs_max:.4f}, mean={bs_mean:.4f}, "
                          f"R={bs_r_mean:.4f}, G={bs_g_mean:.4f}, B={bs_b_mean:.4f}")
                    print(f"[Iter {iteration}] Attenuation: "
                          f"min={at_min:.4f}, max={at_max:.4f}, mean={at_mean:.4f}, "
                          f"R={at_r_mean:.4f}, G={at_g_mean:.4f}, B={at_b_mean:.4f}")
                    print(f"[Iter {iteration}] Depth: "
                          f"min={depth_min:.4f}, max={depth_max:.4f}, mean={depth_mean:.4f}")
                    # Only print physical model params if using physical models
                    if hasattr(bs_model, 'Bs') and hasattr(bs_model, 'beta') and hasattr(at_model, 'beta_D'):
                        print(f"[Iter {iteration}] Scattering params: "
                              f"Bs=[{bs_model.Bs[0].item():.4f},{bs_model.Bs[1].item():.4f},{bs_model.Bs[2].item():.4f}], "
                              f"beta=[{bs_model.beta[0].item():.6f},{bs_model.beta[1].item():.6f},{bs_model.beta[2].item():.6f}], "
                              f"beta_D=[{at_model.beta_D[0].item():.6f},{at_model.beta_D[1].item():.6f},{at_model.beta_D[2].item():.6f}]")
                        print(f"[Iter {iteration}] Physical params: "
                              f"Zs={bs_model.Zs.item():.1f}mm, "
                              f"theta_Z={bs_model.theta_Z.item():.2f}°, theta_A={bs_model.theta_A.item():.2f}°, "
                              f"focal={bs_model.focal_length.item():.2f}mm, "
                              f"miu={bs_model.miu.item():.3f}, n={bs_model.n.item():.4f}")
                        print(f"[Iter {iteration}] Attenuation params: "
                              f"Yu={at_model.Yu.item():.1f}mm, "
                              f"theta_Z={at_model.theta_Z.item():.2f}°, "
                              f"focal={at_model.focal_length.item():.2f}mm, "
                              f"Zs={at_model.Zs.item():.1f}mm")

            backscatter_depth_detached = bs_model(depth_image_batch.detach(), camera_R=camera_R, delta_theta_Z=delta_theta_Z, delta_theta_A=delta_theta_A)

            # combined image
            underwater_image = torch.clamp(direct + backscatter, 0.0, 1.0)

        # gaussian splating loss
        gt_image = viewpoint_cam.original_image.cuda()

        # Determine which image to use for loss
        if iteration > opt_params.seathru_from_iter and opt_params.do_seathru:
            pred_image = underwater_image
        else:
            pred_image = image

        # Choose between regularized loss (Water-Splatting) or standard loss
        if opt_params.use_regularized_loss:
            # Water-Splatting style regularized loss
            epsilon = opt_params.reg_loss_epsilon

                        # RGB reconstruction uses the complete image.
            if opt_params.use_reg_l2:
                Ll1 = (
                    (pred_image - gt_image)
                    / (pred_image.detach() + epsilon)
                ).square().mean()
            else:
                with torch.no_grad():
                    W = 1.0 / (pred_image.detach() + epsilon)

                Ll1 = (
                    W * torch.abs(pred_image - gt_image)
                ).mean()
            # #===========================================================
            # if hasattr(viewpoint_cam, 'wat3r_mask') and viewpoint_cam.wat3r_mask is not None:
            #     w_mask = viewpoint_cam.wat3r_mask

            #     if w_mask.max() > 1.01:
            #         w_mask = w_mask / 255.0

            #     gt_image = gt_image * w_mask
            #     pred_image = pred_image * w_mask

            #     if 'image' in locals() and image is not None and image.shape == gt_image.shape:
            #         image = image * w_mask

            #     # bg_loss = torch.abs(render_pkg["render"] * (1.0 - w_mask)).mean()
            #     # loss = loss + 0.1 * bg_loss
            # #===============================================================
            # # # Pixel-level regularized loss
            # # if opt_params.use_reg_l2:
            # #     # LReg-L2 = ((pred - gt) / (pred.detach() + ε))^2
            # #     Ll1 = (((pred_image - gt_image) / (pred_image.detach() + epsilon)) ** 2).mean()
            # # else:
            # #     # LReg-L1 = |W ⊙ (pred - gt)| where W = 1/(pred.detach() + ε)
            # #     with torch.no_grad():
            # #         W = 1.0 / (pred_image.detach() + epsilon)
            # #     Ll1 = (W * torch.abs(pred_image - gt_image)).mean()
            # if not hasattr(viewpoint_cam, 'mask_tensor'):
            #     mask_dir = os.path.join(model_params.source_path, "masks")
            #     mask_name = viewpoint_cam.image_name + ".png"
            #     mask_path = os.path.join(mask_dir, mask_name)

            #     if os.path.exists(mask_path):
            #         m_img = Image.open(mask_path).convert('L')
            #         W_img, H_img = gt_image.shape[-1], gt_image.shape[-2]
            #         m_img = m_img.resize((W_img, H_img), Image.BILINEAR)
            #         viewpoint_cam.mask_tensor = TF.to_tensor(m_img).to(gt_image.device)
            #     else:
            #         viewpoint_cam.mask_tensor = torch.ones_like(gt_image[0:1, ...])

            # M = viewpoint_cam.mask_tensor
            # pred_physics = pred_image
            # pred_neural = render_pkg.get("clean_image", render_pkg.get("base_color", pred_image))

            # if opt_params.use_reg_l2:
            #     loss_physics = ((((pred_physics - gt_image) / (pred_physics.detach() + epsilon)) ** 2) * M).mean()
            #     loss_neural = (((pred_neural - gt_image) ** 2) * (1.0 - M)).mean()
            #     Ll1 = loss_physics + loss_neural
            # else:
            #     with torch.no_grad():
            #         W = 1.0 / (pred_physics.detach() + epsilon)
            #     loss_physics = (W * torch.abs(pred_physics - gt_image) * M).mean()
            #     loss_neural = (torch.abs(pred_neural - gt_image) * (1.0 - M)).mean()
            #     Ll1 = loss_physics + loss_neural
                

            # #==========================================================================
            # if not hasattr(viewpoint_cam, 'mask_tensor'):
            #     mask_dir = os.path.join(model_params.source_path, "masks")
            #     mask_name = viewpoint_cam.image_name + ".png"
            #     mask_path = os.path.join(mask_dir, mask_name)

            #     if os.path.exists(mask_path):
            #         m_img = Image.open(mask_path).convert('L')
            #         W, H = gt_image.shape[-1], gt_image.shape[-2]
            #         m_img = m_img.resize((W, H), Image.BILINEAR)
            #         viewpoint_cam.mask_tensor = TF.to_tensor(m_img).to(gt_image.device)
            #     else:
            #         viewpoint_cam.mask_tensor = 1.0

            # gt_image = gt_image * viewpoint_cam.mask_tensor
            # pred_image = pred_image * viewpoint_cam.mask_tensor

            # if 'image' in locals():
            #     image = image *viewpoint_cam.mask_tensor
            # if 'underwater_image' in locals():
            #     underwater_image = underwater_image * viewpoint_cam.mask_tensor
            # #==============================================================================
                
            # Frame-level regularized D-SSIM
            if opt_params.use_reg_dssim:
                # Apply weight W to both gt and pred, then compute SSIM
                with torch.no_grad():
                    W = 1.0 / (pred_image.detach() + epsilon)
                gt_weighted = W * gt_image
                pred_weighted = W * pred_image
                l_ssim = ssim(pred_weighted, gt_weighted)
            else:
                # Standard SSIM
                l_ssim = ssim(pred_image, gt_image)

            loss = (
                (1.0 - opt_params.lambda_dssim) * Ll1
                + opt_params.lambda_dssim * (1.0 - l_ssim)
            )
        else:
            # Original loss computation
            if opt_params.use_depth_weighted_l1:
                Ll1 = depth_weighted_l1_loss(pred_image, gt_image, depth_image.detach())
            elif opt_params.use_depth_weighted_l2:
                Ll1 = depth_weighted_l2_loss(pred_image, gt_image, depth_image.detach())
            else:
                Ll1 = l1_loss(pred_image, gt_image)
            l_ssim = ssim(pred_image, gt_image)

            loss = (1.0 - opt_params.lambda_dssim) * Ll1 + opt_params.lambda_dssim * (1.0 - l_ssim)
                #====9.4====================================================================================
            # sat_loss_fn = RgbSaturationLoss(saturation_val=0.4).cuda()
            # loss = loss + 0.02 * sat_loss_fn(pred_image)

            # if 'depth_image' in locals() and depth_image is not None:
            #     far_mask = (depth_image.detach() > 8.0).float()
            #     diff_y = torch.abs(pred_image[..., 1:, :] - pred_image[..., :-1, :])
            #     diff_x = torch.abs(pred_image[..., :, 1:] - pred_image[..., :, :-1])
            #     tv_loss = torch.mean(far_mask[..., 1:, :] * diff_y) + torch.mean(far_mask[..., :, 1:] * diff_x)
            #     loss = loss + 0.1 * tv_loss
            #9.5====================================================================================
            if 'depth_image' in locals() and depth_image is not None:
                d_map = depth_image.detach()
                near_weight = torch.exp(-0.2 * d_map)
                far_weight = 1.0 - near_weight
                sat_loss_fn = RgbSaturationLoss(saturation_val=0.3).cuda()
                dynamic_sat_weight = 0.02 * torch.mean(near_weight)
                loss = loss + dynamic_sat_weight * sat_loss_fn(pred_image)
                diff_y = torch.abs(pred_image[..., 1:, :] - pred_image[..., :-1, :])
                diff_x = torch.abs(pred_image[..., :, 1:] - pred_image[..., :, :-1])
                tv_loss = torch.mean(far_weight[..., 1:, :] * diff_y) + torch.mean(far_weight[..., :, 1:] * diff_x)
                loss = loss + 0.1 * tv_loss

            scales = gaussians.get_scaling
            if callable(scales):
                scales = scales()
            scale_ratio = torch.max(scales, dim=1)[0] / (torch.min(scales, dim=1)[0] + 1e-4)
            anisotropy_loss = torch.mean(torch.relu(scale_ratio - 15.0))
            loss = loss + 0.002 * anisotropy_loss

                #=========================================================================================
                # Diagnostic: stop before depth supervision.
        # if iteration == 1:
        #     prior = getattr(viewpoint_cam, "original_depth_image", None)
        #     mask = getattr(viewpoint_cam, "wat3r_mask", None)

        #     mask_file = os.path.join(
        #         model_params.source_path,
        #         "masks_aligned",
        #         viewpoint_cam.image_name + ".png",
        #     )

        #     print("Camera:", viewpoint_cam.image_name)
        #     print("Prior directory:", "depths_aligned")
        #     print("Mask directory:", "mask_aligned")
        #     print("Depth supervision switch:", opt_params.add_recon_depth_l1)
        #     print("Prior loaded:", prior is not None)
        #     print("Mask loaded:", mask is not None)
        #     print("Mask file:", mask_file)
        #     print("Mask file exists:", os.path.isfile(mask_file))

        #     if prior is not None:
        #         print("Prior shape:", tuple(prior.shape))
        #         print("Rendered depth shape:", tuple(depth_image.shape))
        #         print("Prior min/max:", prior.min().item(), prior.max().item())

        #     if mask is not None:
        #         print("Mask min/max:", mask.min().item(), mask.max().item())
        #         print("Mask mean:", mask.float().mean().item())

        #     # raise RuntimeError(
        #     #     "Diagnostic stop: prior loading checked."
        #     # )        
        #     if (
        #         not opt_params.add_recon_depth_l1
        #         or prior is None
        #         or mask is None
        #     ):
        #         raise RuntimeError(
        #             "Depth supervision inputs or switch are missing."
                #)            
        # depth weighted l1
        if opt_params.add_recon_depth_l1:
            if iteration > opt_params.seathru_from_iter and opt_params.do_seathru:
                dl1 = depth_weighted_l1_loss(underwater_image, gt_image, depth_image.detach())
            else:
                dl1 = depth_weighted_l1_loss(image, gt_image, depth_image.detach())
            loss += opt_params.dwr_lambda * dl1
            #=============================================================
            #9.3
            # if getattr(viewpoint_cam, 'wat3r_mask', None) is not None and getattr(viewpoint_cam, 'original_depth_image', None) is not None:
            #     mask_gt = viewpoint_cam.wat3r_mask.cuda()
            #     depth_v2_gt = viewpoint_cam.original_depth_image.cuda()

            #     if len(mask_gt.shape) == 2: mask_gt = mask_gt.unsqueeze(0)
                    
            #     if len(depth_v2_gt.shape) == 2: depth_v2_gt = depth_v2_gt.unsqueeze(0)

            #     if mask_gt.max() > 1.1: mask_gt = mask_gt / 255.0
            #if getattr(viewpoint_cam, "original_depth_image", None) is not None:
        # Depth-prior gradient supervision is independent of the RGB depth-weighted L1 switch.
        if (
            opt_params.mono_grad_lambda > 0
            and getattr(viewpoint_cam, "original_depth_image", None) is not None
        ):
            depth_v2_gt = viewpoint_cam.original_depth_image.cuda()

            if depth_v2_gt.ndim == 2:
                depth_v2_gt = depth_v2_gt.unsqueeze(0)

            # # Only check depth validity; do not use multi-view support.
            # mask_gt = (
            #     torch.isfinite(depth_v2_gt) & (depth_v2_gt > 0)
            # ).to(dtype=depth_image.dtype)
            #10.14==============================================
            # Use multi-view support and valid prior depths.
            support_mask = getattr(viewpoint_cam, "wat3r_mask", None)
            if support_mask is None:
                raise RuntimeError("Missing multi-view support mask")

            mask_gt = support_mask.to(
                device=depth_image.device,
                dtype=depth_image.dtype,
            )

            if mask_gt.ndim == 2:
                mask_gt = mask_gt.unsqueeze(0)

            if mask_gt.shape != depth_v2_gt.shape:
                raise ValueError(
                    f"Mask/prior shape mismatch: "
                    f"{tuple(mask_gt.shape)} vs {tuple(depth_v2_gt.shape)}"
                )

            if mask_gt.max().item() > 1.1:
                mask_gt = mask_gt / 255.0

            valid_depth = (
                torch.isfinite(depth_v2_gt) & (depth_v2_gt > 0)
            )
            mask_gt = (mask_gt > 0.5).to(depth_image.dtype)
            mask_gt = mask_gt * valid_depth.to(depth_image.dtype)
            #10.17===========================================
            if not opt_params.use_multiview_mask:
                mask_gt = valid_depth.to(depth_image.dtype)
            #===================================================

            # bg_mask = 1.0 - mask_gt
            # floater_loss = (image_alpha * bg_mask).mean()

            norm_render_depth = depth_image / (depth_image.mean() + 1e-5)
            norm_v2_depth = depth_v2_gt / (depth_v2_gt.mean() + 1e-5)
            mono_grad_loss = depth_gradient_loss(norm_render_depth, norm_v2_depth, mask=mask_gt)

            # transmission_weight = torch.exp(-depth_image.detach() / 5.0)
            # final_mask = mask_gt * transmission_weight
            # #1
            # mono_depth_loss = mask_weighted_l1_loss(depth_image, depth_v2_gt, final_mask)
            # #2.
            # mono_grad_loss = depth_gradient_loss(depth_image, depth_v2_gt, mask=final_mask)

            #loss = loss + 0.01 * floater_loss + 0.05 * mono_grad_loss
            loss = loss + opt_params.mono_grad_lambda * mono_grad_loss
            #=============================================================
                # Final diagnostic: stop before backward and optimizer updates.
        # if iteration == 1:
        #     if "mono_grad_loss" not in locals():
        #         raise RuntimeError(
        #             "Depth structure loss branch was not reached."
        #         )

        #     print("Depth structure loss:", mono_grad_loss.item())
        #     print("Total loss:", loss.item())
        #     print(
        #         "Depth loss requires_grad:",
        #         mono_grad_loss.requires_grad,
        #     )

        #     if not torch.isfinite(mono_grad_loss).all().item():
        #         raise RuntimeError("Non-finite depth structure loss.")

        #     if not torch.isfinite(loss).all().item():
        #         raise RuntimeError("Non-finite total loss.")

        #     if not mono_grad_loss.requires_grad:
        #         raise RuntimeError(
        #             "Depth structure loss has no gradient graph."
        #         )

        #     xyz_grad = torch.autograd.grad(
        #         mono_grad_loss,
        #         gaussians._xyz,
        #         retain_graph=True,
        #         allow_unused=True,
        #     )[0]

        #     print(
        #         "Depth loss reaches Gaussian XYZ:",
        #         xyz_grad is not None,
        #     )

        #     if xyz_grad is None:
        #         raise RuntimeError(
        #             "Depth loss is disconnected from Gaussian XYZ."
        #         )

        #     grad_finite = torch.isfinite(xyz_grad).all().item()
        #     grad_mean = xyz_grad.abs().mean().item()
        #     grad_max = xyz_grad.abs().max().item()

        #     print("XYZ gradient finite:", grad_finite)
        #     print("XYZ gradient abs mean:", grad_mean)
        #     print("XYZ gradient abs max:", grad_max)

        #     if not grad_finite:
        #         raise RuntimeError("Non-finite geometry gradient.")

        #     if grad_max == 0:
        #         raise RuntimeError(
        #             "Geometry gradient is zero for this sampled view."
        #         )

            # raise RuntimeError(
            #     "Diagnostic stop: depth loss and geometry gradient checked."
            # )
        # binary accumulation loss
        # if opt_params.use_opacity_prior:
        #     opacity_prior_loss = mixture_of_laplacians_loss(scene.gaussians.get_opacity)
        #     loss += opt_params.opacity_prior_lambda * opacity_prior_loss
        #10.15=====================================
        # binary accumulation loss (Modified: Depth-Aware Opacity Penalty)
        if opt_params.use_opacity_prior:
            # 1. 获取所有高斯点的不透明度和 3D 坐标
            opacities = scene.gaussians.get_opacity
            xyz = scene.gaussians.get_xyz
            
            # 2. 获取当前相机的中心位置
            # (确保当前循环中的相机变量名叫 viewpoint_cam，如果是其他如 camera，请对应修改)
            cam_center = viewpoint_cam.camera_center 
            
            # 3. 计算每个高斯点到相机的真实空间距离
            dist = torch.norm(xyz - cam_center, dim=-1, keepdim=True)
            
            # 4. 构建距离权重 (定向绞杀核心)
            # 假设：近处的珊瑚不需要惩罚（权重设为0），远处的深水区漂浮物需要强力惩罚（权重设为1）
            # 这里的 2.0 和 8.0 是距离阈值（取决于你场景的尺度，你可以根据之前终端输出的 Depth min/max 微调）
            # 公式含义：距离小于 2.0 权重为0；距离大于 10.0 (2+8) 权重为1；中间平滑过渡
            dist_weight = torch.clamp((dist - 2.0) / 8.0, 0.0, 1.0)
            
            # 5. 加权不透明度惩罚：只针对远处的点施加 L1 惩罚，迫使它们变透明消失
            opacity_prior_loss = torch.mean(torch.abs(opacities) * dist_weight)
            
            loss += opt_params.opacity_prior_lambda * opacity_prior_loss
        #==========================================
        # alpha loss
        if opt_params.learn_background:
            alpha_bg_loss = alpha_bg_criterion(rendered_image.detach(), torch.sigmoid(learned_bg.detach()), image_alpha)
            if opt_params.alpha_bg_opacities:
                rgb_colors = SH2RGB(gaussians.get_features).squeeze()
                # alpha_bg_loss = alpha_bg_criterion(rgb_colors.detach(), torch.sigmoid(learned_bg.detach()), gaussians.get_opacity.squeeze())
            if opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
                if opt_params.alpha_binf_uw or opt_params.alpha_binf_render or opt_params.alpha_bg_opacities:
                    if not opt_params.add_bg_binf:
                        alpha_bg_loss = torch.Tensor([0.0]).squeeze().cuda()
                    # Skip alpha_bg losses for physical models (no B_inf)
                    if hasattr(bs_model, 'B_inf'):
                        if opt_params.alpha_binf_uw:
                            alpha_bg_loss += alpha_bg_criterion(underwater_image.squeeze().detach(), torch.sigmoid(bs_model.B_inf.detach()), image_alpha)
                        if opt_params.alpha_bg_uw:
                            alpha_bg_loss += alpha_bg_criterion(underwater_image.squeeze().detach(), torch.sigmoid(bs_model.B_inf.detach()), image_alpha)
                        if opt_params.alpha_binf_render:
                            alpha_bg_loss += alpha_bg_criterion(rendered_image.detach(), torch.sigmoid(bs_model.B_inf.detach()), image_alpha)
                        if opt_params.alpha_bg_opacities:
                            alpha_bg_loss += alpha_bg_criterion(rgb_colors.detach(), torch.sigmoid(bs_model.B_inf.detach()).squeeze(), gaussians.get_opacity.squeeze())
                elif opt_params.bg_from_bs:
                    if opt_params.turn_off_bg_loss:
                        alpha_bg_loss = torch.Tensor([0.0]).squeeze().cuda()
                    else:
                        # For physical model, use backscatter as spatially-varying background
                        # For learned model, use learned_bg (original behavior)
                        if opt_params.use_physical_model:
                            alpha_bg_loss = alpha_bg_criterion(underwater_image.squeeze().detach(),
                                                              backscatter.squeeze().detach(),
                                                              image_alpha)
                        else:
                            alpha_bg_loss = alpha_bg_criterion(underwater_image.squeeze().detach(),
                                                              torch.sigmoid(learned_bg.detach()),
                                                              image_alpha)
            loss += opt_params.bg_lambda * alpha_bg_loss

        # depth l1 loss
        if opt_params.use_depth_l1_loss:
            gt_depth_image = viewpoint_cam.original_depth_image.cuda()
            depth_l1_loss = l1_loss(depth_image, gt_depth_image)
            loss += 0.1 * depth_l1_loss

        # depth smooth loss
        if opt_params.use_depth_smooth_loss:
            gt_rgb_batch = torch.unsqueeze(gt_image, dim=0)
            depth_image_batch = torch.unsqueeze(depth_image, dim=0)
            depth_smooth_loss = depth_smooth_criterion(gt_rgb_batch, depth_image_batch)
            loss += opt_params.depth_smooth_lambda * depth_smooth_loss # used to be 0.01

        # alpha smooth loss
        if opt_params.use_alpha_smooth_loss:
            gt_rgb_batch = torch.unsqueeze(gt_image, dim=0)
            alpha_image_batch = torch.unsqueeze(image_alpha, dim=0)
            alpha_smooth_loss = depth_smooth_criterion(gt_rgb_batch, alpha_image_batch)
            loss += opt_params.alpha_smooth_lambda * alpha_smooth_loss

        # gray world loss
        if opt_params.use_gw_loss:
            if opt_params.use_render_for_gw:
                image_batch = torch.unsqueeze(rendered_image, dim=0)
            elif opt_params.gw_detach_alpha_bg:
                image_batch = torch.unsqueeze(rendered_image + bgdetached_image, dim=0)
            elif opt_params.gw_reverse_J:
                J = direct.detach() / attenuation_map
                image_batch = J
            else:
                image_batch = torch.unsqueeze(image, dim=0)

            if opt_params.gw_filter_by_alpha != 0.0:
                mask = image_alpha.detach() > opt_params.gw_filter_by_alpha
                image_batch = image_batch[:, :, mask.squeeze()]

            gw_loss = gw_criterion(image_batch)
            if iteration > opt_params.gw_from_iter:
                loss += opt_params.gw_loss_lambda * gw_loss

        # rgb spatial variation loss
        if iteration > opt_params.seathru_from_iter and opt_params.do_seathru:
            if opt_params.use_rgb_sv_loss:
                image_batch = torch.unsqueeze(image, dim=0)
                rgb_sv_loss = rgb_sv_criterion(image_batch.detach(), direct)
                loss += 0.01 * rgb_sv_loss

        # rgb satuation loss
        if iteration > opt_params.seathru_from_iter and opt_params.do_seathru:
            if opt_params.use_rgb_sat_loss:
                image_batch = torch.unsqueeze(image, dim=0)
                rgb_sat_loss = rgb_sat_criterion(image_batch)
                loss += opt_params.sat_loss_lambda * rgb_sat_loss

        # B_inf loss
        if iteration > opt_params.seathru_from_iter and opt_params.do_seathru:
            if opt_params.use_binf_loss and hasattr(bs_model, 'B_inf'):
                image_batch_detached = torch.unsqueeze(image, dim=0).detach()
                binf_loss = bs_model.forward_rgb(image_batch_detached)
                loss += opt_params.binf_loss_lambda * binf_loss

        # deep see color backscatter loss for bs network
        # dark channel prior loss
        if opt_params.use_dcp_loss:
            gt_rgb_batch = torch.unsqueeze(gt_image, dim=0)
            if opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
                # Note: gt_rgb_batch doesn't need .detach() (it has no gradients anyway)
                # backscatter_depth_detached allows gradients to flow to bs_model
                direct_reversefromgt_through_bsmodel = gt_rgb_batch - backscatter_depth_detached
                depth_image_batch = torch.unsqueeze(depth_image, dim=0)
                dcp_loss, _ = dcp_criterion(direct_reversefromgt_through_bsmodel, depth_image_batch.detach())
                loss += opt_params.dcp_loss_lambda * dcp_loss
            else:
                depth_image_batch = torch.unsqueeze(depth_image, dim=0)
                dcp_loss, _ = dcp_criterion(gt_rgb_batch, depth_image_batch.detach())

        # deep see color attenuation loss for at network
        # Note: gradients flow to both bs_model and at_model for joint optimization
        if opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
            if opt_params.use_dsc_at_loss:
                gt_rgb_batch = torch.unsqueeze(gt_image, dim=0)
                # Don't detach - allow gradients to flow to backscatter model
                direct_reversefromgt = gt_rgb_batch - backscatter
                if opt_params.disable_attenuation:
                    J_through_atmodel = torch.zeros_like(direct_reversefromgt)
                else:
                    # Use attenuation_map (not detached) for joint optimization
                    J_through_atmodel = direct_reversefromgt / attenuation_map
                dsc_at_loss = dsc_at_criterion(direct_reversefromgt, J_through_atmodel)
                loss += opt_params.dsc_at_lambda * dsc_at_loss

        # color correction regularization loss
        if opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
            if color_correction is not None:
                cc_reg_lambda = getattr(opt_params, 'color_correction_reg', 0.01)
                cc_reg_loss = color_correction.get_regularization_loss()
                loss += cc_reg_lambda * cc_reg_loss

        # Learned interpolation loss (leave-one-out training)
        if opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
            if interp_net is not None and appearance_embedding is not None:
                import random as _random

                # Randomly select a training camera as "query" (leave-one-out)
                train_cameras_list = scene.getTrainCameras()
                num_train = len(train_cameras_list)
                query_idx = _random.randint(0, num_train - 1)

                query_T = train_camera_positions[query_idx]  # [3]
                true_embed = appearance_embedding.embeddings.weight[query_idx]  # [embed_dim]

                # Find k nearest neighbors (excluding self)
                interp_k = getattr(opt_params, 'interp_k', 5)
                dists = torch.norm(train_camera_positions - query_T.unsqueeze(0), dim=1)
                dists[query_idx] = float('inf')  # Exclude self

                k = min(interp_k, num_train - 1)
                _, neighbor_indices = torch.topk(dists, k, largest=False)

                neighbor_Ts = train_camera_positions[neighbor_indices]  # [k, 3]
                neighbor_embeds = appearance_embedding.embeddings.weight[neighbor_indices].detach()  # [k, embed_dim]

                # Predict embedding using interpolation network
                pred_embed = interp_net(query_T, neighbor_Ts, neighbor_embeds)  # [1, embed_dim]

                # MSE loss between predicted and true embedding
                interp_loss = F.mse_loss(pred_embed.squeeze(), true_embed.detach())

                interp_loss_lambda = getattr(opt_params, 'interp_loss_lambda', 0.1)
                loss += interp_loss_lambda * interp_loss

                # Log every 500 iterations
                if iteration % 500 == 0:
                    print(f"[Iter {iteration}] Interp loss: {interp_loss.item():.6f}")

        # white balance and related losses for physical model
        if opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
            if hasattr(opt_params, 'use_physical_model') and opt_params.use_physical_model:
                # Compute restored clear image J for all losses
                gt_rgb_batch = torch.unsqueeze(gt_image, dim=0)
                direct_reversefromgt = gt_rgb_batch - backscatter
                depth_image_batch_for_loss = torch.unsqueeze(depth_image, dim=0)

                if not opt_params.disable_attenuation:
                    J_restored = direct_reversefromgt / attenuation_map

                    # White balance loss
                    if hasattr(opt_params, 'use_wb_loss') and opt_params.use_wb_loss:
                        wb_loss = wb_criterion(J_restored)
                        wb_lambda = getattr(opt_params, 'wb_loss_lambda', 0.1)
                        loss += wb_lambda * wb_loss
                        #====================================================
                        mean_gb = (J_restored[:, 1, :, :] + J_restored[:, 2,:, :]) / 2.0
                        red_boost_loss = torch.mean(torch.relu(mean_gb * 0.8 - J_restored[:, 0, :, :]))
                        loss += 0.05 * red_boost_loss
                        #=====================================================

                    # Low percentile consistency loss (for dark regions)
                    if hasattr(opt_params, 'use_lp_loss') and opt_params.use_lp_loss:
                        lp_loss = lp_criterion(J_restored)
                        lp_lambda = getattr(opt_params, 'lp_loss_lambda', 0.1)
                        loss += lp_lambda * lp_loss

                    # Variance consistency loss
                    if hasattr(opt_params, 'use_var_loss') and opt_params.use_var_loss:
                        var_loss = var_criterion(J_restored, depth_image_batch_for_loss, attenuation_map)
                        var_lambda = getattr(opt_params, 'var_loss_lambda', 0.01)
                        loss += var_lambda * var_loss

                    # Channel ratio lossfanyi
                    if hasattr(opt_params, 'use_channel_ratio_loss') and opt_params.use_channel_ratio_loss:
                        channel_ratio_loss = channel_ratio_criterion(J_restored, depth_image_batch_for_loss)
                        channel_ratio_lambda = getattr(opt_params, 'channel_ratio_lambda', 0.5)
                        loss += channel_ratio_lambda * channel_ratio_loss

                # Color prior loss: enforce physical color constraints
                # Bs: B > G > R (blue scatters most in water)
                # beta: R > G > B (red attenuates fastest in water)
                # beta_D: R > G > B (same as beta)
                color_prior_loss = color_prior_criterion(bs_model.Bs, bs_model.beta)
                # # Also apply to attenuation model's beta_D
                Bs_dummy = at_model.beta_D.reshape(3, 1, 1)  # Dummy Bs for interface
                color_prior_loss += color_prior_criterion(Bs_dummy, at_model.beta_D)
                color_prior_lambda = getattr(opt_params,'color_prior_lambda', 0.05)
                loss += color_prior_lambda * color_prior_loss
# =================================================================================
        if "depth" in render_pkg:
            rendered_depth = render_pkg["depth"]
            depth_file_name = viewpoint_cam.image_name + ".pt"
            depth_path = os.path.join("/2TB/water-splatting.3/undistorted_seathrunerf_dataset/Panama/depth", depth_file_name)
            if os.path.exists(depth_path):
                prior_depth = torch.load(depth_path).to(rendered_depth.device)
                loss_depth = compute_depth_loss(rendered_depth, prior_depth)
                loss += 0.05 * loss_depth
# =================================================================================
        if getattr(opt_params, 'use_fourier_consistency', False) and 'backscatter' in locals() and 'attenuation_map' in locals():
            gt_rgb_batch_f = torch.unsqueeze(gt_image, dim=0) if len(gt_image.shape) == 3 else gt_image
            current_J = (gt_rgb_batch_f - backscatter) / (attenuation_map + 1e-6)
            fourier_consistency_lambda = getattr(opt_params, 'fourier_consistency_lambda', 0.05)
            fourier_consistency = fourier_consistency_loss(
                current_J,
                gt_rgb_batch_f,
                backscatter=backscatter
            )
            loss = loss + fourier_consistency_lambda * fourier_consistency
#========================================================================================================================
        #10.4==================================
        pose_reg = render_pkg.get("pose_app_reg")
        if pose_reg is not None:
            loss = loss + opt_params.pose_appearance_reg * pose_reg

        if pose_optimizer is not None:
            pose_optimizer.zero_grad(set_to_none=True)
        #======================================
        gaussians.optimizer.zero_grad(set_to_none = True)
        if opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
            bs_optimizer.zero_grad()
            at_optimizer.zero_grad()
            if embedding_optimizer is not None:
                embedding_optimizer.zero_grad()
            if color_correction_optimizer is not None:
                color_correction_optimizer.zero_grad()
            if interp_optimizer is not None:
                interp_optimizer.zero_grad()
        if opt_params.learn_background:
            bg_optimizer.zero_grad()

        loss.backward()

        '''
        Update backscatter and attenuation models
        '''
        if opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
            # Check if we should skip warmup loops (for debugging)
            skip_warmup = getattr(opt_params, 'skip_seathru_warmup', False)

            if skip_warmup:
                # Fast path: skip warmup loops
                if not bs_inited and not at_inited:
                    print(f"[{iteration}] Initializing backscatter and attenuation models (warmup skipped)")
                    bs_inited = True
                    at_inited = True

                # Update models every iteration
                bs_optimizer.step()
                at_optimizer.step()
                if embedding_optimizer is not None:
                    embedding_optimizer.step()
                if color_correction_optimizer is not None:
                    color_correction_optimizer.step()
                if interp_optimizer is not None:
                    interp_optimizer.step()
            else:
                # Original path: use warmup loops
                do_at_bs_update = (not bs_inited and not at_inited) or (iteration % opt_params.update_bs_at_interval == 0)
                if do_at_bs_update:
                    update_count = opt_params.update_bs_at_count if bs_inited else 1000
                    if bs_update_counter == update_count:
                        bs_update_counter = 0
                        at_update_counter = 0
                        if not bs_inited and not at_inited:
                            print(f"[{iteration}] Backscatter and attenuation init'd")
                            bs_inited = True
                            at_inited = True
                            adjust_gs_colors_for_cc = True
                    else:
                        bs_optimizer.step()
                        at_optimizer.step()
                        if embedding_optimizer is not None:
                            embedding_optimizer.step()
                        if color_correction_optimizer is not None:
                            color_correction_optimizer.step()
                        if interp_optimizer is not None:
                            interp_optimizer.step()

                        bs_update_counter += 1
                        at_update_counter += 1
                        bs_update_iter += 1
                        at_update_iter += 1
                        continue

                # Adjust gaussian splat colors the first time the color correction models are used
                if adjust_gs_colors_for_cc:
                    if update_gs_color_counter == 2000:
                        print(f"[{iteration}] Adjusted gs colors for color correction")
                        adjust_gs_colors_for_cc = False
                    else:
                        gaussians.optimizer.step()
                        update_gs_color_counter += 1
                        continue

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt_params.iterations:
                progress_bar.close()

            # Log and save
            if opt_params.do_seathru and iteration > opt_params.seathru_from_iter:
                training_report(
                    tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe_params, background),
                    learned_bg, opt_params.learn_background,
                    rgb_01_loss, rgb_01_criterion,
                    opt_params.normalize_depth, opt_params.norm_depth_max, depth_l1_loss, opt_params.use_gt_depth,
                    opt_params.do_seathru, opt_params.seathru_from_iter, opt_params.bg_from_bs,
                    None, dsc_at_loss, bs_model, at_model, None, dsc_at_criterion,
                    opt_params.do_z_score, opt_params.filter_depth, opt_params.disable_attenuation,
                    dcp_loss=dcp_loss, dcp_criterion=dcp_criterion,
                    depth_smooth_loss=depth_smooth_loss, depth_smooth_criterion=depth_smooth_criterion, alpha_smooth_loss=alpha_smooth_loss,
                    gw_loss=gw_loss, gw_criterion=gw_criterion,
                    rgb_sv_loss=rgb_sv_loss, rgb_sv_criterion=rgb_sv_criterion,
                    rgb_sat_loss=rgb_sat_loss, rgb_sat_criterion=rgb_sat_criterion,
                    alpha_bg_loss=alpha_bg_loss, alpha_bg_criterion=alpha_bg_criterion,
                    depth_alpha_threshold=opt_params.depth_alpha_threshold,
                    use_render_for_gw=opt_params.use_render_for_gw,
                    binf_loss=binf_loss,
                    opacity_prior_loss=opacity_prior_loss,
                    recon_depth_loss=dl1,
                    wb_loss=wb_loss,
                    lp_loss=lp_loss,
                    var_loss=var_loss,
                    channel_ratio_loss=channel_ratio_loss,
                    interp_loss=interp_loss,
                    appearance_embedding=appearance_embedding,
                    uid_to_idx=uid_to_idx,
                    use_per_image_params=getattr(opt_params, 'use_per_image_params', False),
                    use_embed_camera_rotation=getattr(opt_params, 'use_embed_camera_rotation', False),
                )
            else:
                training_report(
                    tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe_params, background),
                    learned_bg, opt_params.learn_background,
                    rgb_01_loss, rgb_01_criterion,
                    opt_params.normalize_depth, opt_params.norm_depth_max, depth_l1_loss, opt_params.use_gt_depth,
                    filter_depth=opt_params.filter_depth,
                    dcp_loss=dcp_loss, dcp_criterion=dcp_criterion,
                    depth_smooth_loss=depth_smooth_loss, depth_smooth_criterion=depth_smooth_criterion, alpha_smooth_loss=alpha_smooth_loss,
                    gw_loss=gw_loss, gw_criterion=gw_criterion,
                    rgb_sat_loss=rgb_sat_loss, rgb_sat_criterion=rgb_sat_criterion,
                    alpha_bg_loss=alpha_bg_loss, alpha_bg_criterion=alpha_bg_criterion,
                    depth_alpha_threshold=opt_params.depth_alpha_threshold,
                    use_render_for_gw=opt_params.use_render_for_gw,
                    opacity_prior_loss=opacity_prior_loss,
                    recon_depth_loss=dl1,
                    wb_loss=wb_loss,
                    lp_loss=lp_loss,
                    var_loss=var_loss,
                    channel_ratio_loss=channel_ratio_loss,
                    interp_loss=interp_loss,
                    appearance_embedding=appearance_embedding,
                    uid_to_idx=uid_to_idx,
                    use_per_image_params=getattr(opt_params, 'use_per_image_params', False),
                    use_embed_camera_rotation=getattr(opt_params, 'use_embed_camera_rotation', False),
                )

            # Densification
            if iteration < opt_params.densify_until_iter:
                density_weights = None
                if (density_diagnostics is not None
                        and (iteration < opt_params.freeze_gs_from_iter
                             or iteration >= opt_params.unfreeze_gs_from_iter)
                        and iteration >= opt_params.physics_density_start_iter
                        and at_inited and bs_inited
                        and opt_params.do_seathru and not opt_params.disable_attenuation
                        and iteration > opt_params.seathru_from_iter):
                    density_weights, density_stats = compute_density_weights(
                        gaussians.get_xyz, visibility_filter, viewpoint_cam,
                        render_depth_pkg["render"][0], render_depth_pkg["alpha"], bg,
                        attenuation_map, depth_image, opt_params,
                        strength=ramp_strength(iteration, opt_params.physics_density_start_iter,
                                               opt_params.physics_density_warmup),
                    )
                    density_diagnostics.add(density_stats)
                if iteration < opt_params.freeze_gs_from_iter:
                    # Keep track of max radii in image-space for pruning
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter, density_weights=density_weights)

                    if iteration % opt_params.densification_interval == 0:
                        size_threshold = 20 if iteration > opt_params.opacity_reset_interval else None
                        if iteration > opt_params.densify_from_iter:
                            points_before_density = gaussians.get_xyz.shape[0] if density_diagnostics is not None else 0
                            gaussians.densify_and_prune(opt_params.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                            if density_diagnostics is not None:
                                density_diagnostics.report(iteration, points_before_density, gaussians.get_xyz.shape[0], tb_writer)

                    if iteration % opt_params.opacity_reset_interval == 0 or (model_params.white_background and iteration == opt_params.densify_from_iter):
                        print(f"[{iteration}] opacity reset")
                        gaussians.reset_opacity()
                elif iteration >= opt_params.unfreeze_gs_from_iter:
                    # Keep track of max radii in image-space for pruning
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter, density_weights=density_weights)

                    if iteration % opt_params.densification_interval == 0:
                        size_threshold = 20 if iteration > opt_params.opacity_reset_interval else None
                        if iteration > opt_params.densify_from_iter:
                            points_before_density = gaussians.get_xyz.shape[0] if density_diagnostics is not None else 0
                            gaussians.densify_and_prune(opt_params.scale_grad_threshold * opt_params.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                            if density_diagnostics is not None:
                                density_diagnostics.report(iteration, points_before_density, gaussians.get_xyz.shape[0], tb_writer)

                    if iteration % opt_params.opacity_reset_interval == 0 or (model_params.white_background and iteration == opt_params.densify_from_iter):
                        print(f"[{iteration}] opacity reset")
                        gaussians.reset_opacity()
                else:
                    # do nothing when gaussian splat is completely frozen
                    pass


            # Optimizer step
            if iteration < opt_params.iterations:
                gaussians.optimizer.step()
                #10.4===========================
                # if pose_optimizer is not None:
                #     pose_optimizer.step()
                if pose_optimizer is not None:
                    progress = min(iteration / opt_params.iterations, 1.0)
                    pose_lr = opt_params.pose_appearance_lr * (0.1 ** progress)

                    for group in pose_optimizer.param_groups:
                        group["lr"] = pose_lr

                    pose_optimizer.step()
                #===============================
                if opt_params.learn_background:
                    bg_optimizer.step()
                
            #10.4=====================================
            if pose_optimizer is not None:
                if (
                    iteration in saving_iterations
                    or iteration in checkpoint_iterations
                ):
                    torch.save(
                        {
                            "model": gaussians.pose_appearance.state_dict(),
                            "optimizer": pose_optimizer.state_dict()
                        },
                        f"{scene.model_path}/pose_appearance_{iteration}.pth"
                    )
            #=========================================
              
            if (iteration in saving_iterations):
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
            if (iteration in checkpoint_iterations):
                print(f"\n[ITER {iteration}] Saving Checkpoint in {scene.model_path}")
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
                if opt_params.do_seathru:
                    torch.save(bs_model.state_dict(), f"{scene.model_path}/backscatter_{iteration}.pth")
                    torch.save(at_model.state_dict(), f"{scene.model_path}/attenuate_{iteration}.pth")
                    if appearance_embedding is not None:
                        torch.save(appearance_embedding.state_dict(), f"{scene.model_path}/appearance_embedding_{iteration}.pth")
                    if color_correction is not None:
                        torch.save(color_correction.state_dict(), f"{scene.model_path}/color_correction_{iteration}.pth")
                    if interp_net is not None:
                        torch.save(interp_net.state_dict(), f"{scene.model_path}/interp_net_{iteration}.pth")
                    # Save image_name -> index mapping for consistent rendering
                    # (needed because training may shuffle camera order)
                    if uid_to_idx is not None:
                        import json as _json
                        train_cams = scene.getTrainCameras()
                        name_to_idx = {cam.image_name: cam.uid for cam in train_cams}
                        with open(f"{scene.model_path}/name_to_idx_{iteration}.json", 'w') as _f:
                            _json.dump(name_to_idx, _f)
                        print(f"Saved name_to_idx mapping ({len(name_to_idx)} images)")
                if opt_params.learn_background:
                    torch.save(learned_bg, f"{scene.model_path}/bg_{iteration}.pth")

        iteration += 1

    '''
    post training save images
    '''
    print(f"Rendering images for eval")
    if opt_params.do_seathru:
        at_model.eval()
        bs_model.eval()
    else:
        bs_model = None
        at_model = None

    skip_eval_train = False
    if 'metashape' in str(model_params.model_path):
        skip_eval_train = True

    train_image_dir = Path(model_params.model_path) / "train" / f"{'with_water' if opt_params.do_seathru else 'render'}"
    gt_dir = Path(model_params.source_path) / model_params.images
    # Always use PNG for lossless quality (JPG compression hurts SSIM)
    use_jpeg = False

    if opt_params.bg_from_bs:
        learned_bg = None

    # Pre-compute training camera positions for embedding interpolation
    train_camera_positions = None
    if appearance_embedding is not None:
        train_cams = scene.getTrainCameras()
        train_camera_positions = torch.stack(
            [torch.from_numpy(cam.T).float() for cam in train_cams]
        ).cuda()

    if not skip_eval_train:
        metrics_dirs = [train_image_dir]
        with torch.no_grad():
            render_set(
                Path(model_params.model_path), "train", iteration, scene.getTrainCameras(), gaussians, pipe_params, background,
                opt_params.do_seathru,
                False,
                False,
                learned_bg,
                bs_model,
                at_model,
                save_as_jpeg=use_jpeg,
                appearance_embedding=appearance_embedding,
                uid_to_idx=uid_to_idx,
                use_embed_camera_rotation=getattr(opt_params, 'use_embed_camera_rotation', False),
                color_correction=color_correction,
                train_camera_positions=train_camera_positions,
                interp_net=interp_net,
            )
    else:
        metrics_dirs = []

    if model_params.eval:
        test_image_dir = Path(model_params.model_path) / "test" / f"{'with_water' if opt_params.do_seathru else 'render'}"
        with torch.no_grad():
            render_set(
                Path(model_params.model_path), "test", iteration, scene.getTestCameras(), gaussians, pipe_params, background,
                opt_params.do_seathru,
                False,
                False,
                learned_bg,
                bs_model,
                at_model,
                save_as_jpeg=use_jpeg,
                appearance_embedding=appearance_embedding,
                uid_to_idx=uid_to_idx,
                use_embed_camera_rotation=getattr(opt_params, 'use_embed_camera_rotation', False),
                color_correction=color_correction,
                train_camera_positions=train_camera_positions,
                interp_net=interp_net,
            )
        metrics_dirs.append(test_image_dir)

    '''
    eval images
    '''
    print("Running metrics")
    results = {}
    chunk_size = 128
    for eval_idx, image_dir in enumerate(metrics_dirs):
        ssims = []
        psnrs = []
        lpipss = []

        fname_list = os.listdir(image_dir)
        for i in tqdm(range(0, len(fname_list), chunk_size)):
            upper =  min(i + chunk_size, len(fname_list))
            fnames = fname_list[i : upper]

            renders, gts, image_name = readImages(image_dir, gt_dir, fnames)

            for idx in range(len(renders)):
                                # Align GT to the rendered image resolution.
                render_hw = renders[idx].shape[-2:]
                gt_hw = gts[idx].shape[-2:]

                if gt_hw != render_hw:
                    if any(
                        abs(a - b) > 1
                        for a, b in zip(gt_hw, render_hw)
                    ):
                        raise ValueError(
                            f"Unexpected size mismatch: "
                            f"{fnames[idx]}: "
                            f"GT={gt_hw}, render={render_hw}"
                        )

                    gts[idx] = torch.nn.functional.interpolate(
                        gts[idx].unsqueeze(0),
                        size=render_hw,
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                #=======================================================================
                

                mask_dir = os.path.join(model_params.source_path, "masks")
                mask_name = os.path.splitext(fnames[idx])[0] + ".png"
                mask_path = os.path.join(mask_dir, mask_name)

                if os.path.exists(mask_path):
                    m_img = Image.open(mask_path).convert('L')

                    W = renders[idx].shape[-1]
                    H = renders[idx].shape[-2]
                    m_img = m_img.resize((W, H), Image.BILINEAR)
                    m_tensor = TF.to_tensor(m_img).to(renders[idx].device)

                    renders[idx] = renders[idx] * m_tensor
                    gts[idx] = gts[idx] * m_tensor
                #=========================================================================
                ssims.append(ssim(renders[idx], gts[idx]))
                psnrs.append(psnr(renders[idx], gts[idx]))
                lpipss.append(lpips(renders[idx], gts[idx], net_type='vgg'))

        print(f"-----------{'Train' if eval_idx == 0 else 'Test'}")
        print("  SSIM ^: {:>12.7f}".format(torch.tensor(ssims).mean(), ".5"))
        print("  PSNR ^: {:>12.7f}".format(torch.tensor(psnrs).mean(), ".5"))
        print("  LPIPS v: {:>12.7f}".format(torch.tensor(lpipss).mean(), ".5"))
        print("")

        key = 'Train' if eval_idx == 0 else 'Test'
        results[key] = {
            "SSIM": torch.tensor(ssims).mean().item(),
            "PSNR": torch.tensor(psnrs).mean().item(),
            "LPIPS": torch.tensor(lpipss).mean().item(),
        }

    results_file = Path(model_params.model_path) / "eval_metrics.json"
    with open(str(results_file), 'w') as f:
        json.dump(results, f)


def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs,
                    learned_bg, do_learn_bg,
                    rgb_01_loss, rgb_01_criterion,
                    depth_norm_value=1.0, norm_depth_max=False, depth_l1_loss=None, use_gt_depth=False,
                    do_seathru=False, seathru_from_iter=9999999999, bg_from_bs=False,
                    bs_loss=None, at_loss=None, bs_model=None, at_model=None, bs_criterion=None, at_criterion=None,
                    do_z_score=False, filter_depth=False, disable_attenuation=False,
                    dcp_loss=None, dcp_criterion=None,
                    depth_smooth_loss=None, depth_smooth_criterion=None, alpha_smooth_loss=None,
                    gw_loss=None, gw_criterion=None,
                    rgb_sv_loss=None, rgb_sv_criterion=None,
                    rgb_sat_loss=None, rgb_sat_criterion=None,
                    alpha_bg_loss=None, alpha_bg_criterion=None,
                    depth_alpha_threshold=0.0,
                    use_render_for_gw=False,
                    binf_loss=None,
                    opacity_prior_loss=None,
                    recon_depth_loss=None,
                    wb_loss=None,
                    lp_loss=None,
                    var_loss=None,
                    channel_ratio_loss=None,
                    interp_loss=None,
                    appearance_embedding=None,
                    uid_to_idx=None,
                    use_per_image_params=False,
                    use_embed_camera_rotation=False

):
    if tb_writer:
        # if bs_loss is not None:
        #     tb_writer.add_scalar('train_losses/bs_loss', bs_loss.item(),1 iteration)
        if at_loss is not None:
            tb_writer.add_scalar('train_losses/at_loss', at_loss.item(), iteration)
        tb_writer.add_scalar('train_losses/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_losses/rgb_01_loss', rgb_01_loss.item(), iteration)
        tb_writer.add_scalar('train_losses/depth_l1_loss', depth_l1_loss.item(), iteration)
        tb_writer.add_scalar('train_losses/depth_smooth_loss', depth_smooth_loss.item(), iteration)
        tb_writer.add_scalar('train_losses/alpha_smooth_loss', alpha_smooth_loss.item(), iteration)
        tb_writer.add_scalar('train_losses/dcp_loss', dcp_loss.item(), iteration)
        tb_writer.add_scalar('train_losses/gw_loss', gw_loss.item(), iteration)
        tb_writer.add_scalar('train_losses/alpha_bg_loss', alpha_bg_loss.item(), iteration)
        tb_writer.add_scalar('train_losses/recon_depth_loss', recon_depth_loss.item(), iteration)
        if binf_loss is not None:
            tb_writer.add_scalar('train_losses/binf_loss', binf_loss.item(), iteration)
        if rgb_sv_loss is not None:
            tb_writer.add_scalar('train_losses/rgb_sv_loss', rgb_sv_loss.item(), iteration)
        if rgb_sat_loss is not None:
            tb_writer.add_scalar('train_losses/rgb_sat_loss', rgb_sat_loss.item(), iteration)
        if opacity_prior_loss is not None:
            tb_writer.add_scalar('train_losses/opacity_prior_loss', opacity_prior_loss.item(), iteration)
        if wb_loss is not None:
            tb_writer.add_scalar('train_losses/wb_loss', wb_loss.item(), iteration)
        if lp_loss is not None:
            tb_writer.add_scalar('train_losses/lp_loss', lp_loss.item(), iteration)
        if var_loss is not None:
            tb_writer.add_scalar('train_losses/var_loss', var_loss.item(), iteration)
        if channel_ratio_loss is not None:
            tb_writer.add_scalar('train_losses/channel_ratio_loss', channel_ratio_loss.item(), iteration)
        if interp_loss is not None:
            tb_writer.add_scalar('train_losses/interp_loss', interp_loss.item(), iteration)
        tb_writer.add_scalar('train_losses/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        if do_learn_bg:
            tb_writer.add_scalar(f"background/r", torch.sigmoid(learned_bg)[0].item(), global_step=iteration)
            tb_writer.add_scalar(f"background/g", torch.sigmoid(learned_bg)[1].item(), global_step=iteration)
            tb_writer.add_scalar(f"background/b", torch.sigmoid(learned_bg)[2].item(), global_step=iteration)
            if iteration % 100 == 0:
                tb_writer.add_images(f"background/image", torch.sigmoid(learned_bg).reshape(1, 3, 1, 1), global_step=iteration)
        if bs_model is not None:
            # Log B_inf if it exists (for conv-based models)
            if hasattr(bs_model, 'B_inf'):
                for idx, val in enumerate(bs_model.B_inf):
                    tb_writer.add_scalar(f'bs_model/B_inf_{idx}', torch.sigmoid(val).item(), iteration)
                if iteration % 100 == 0:
                    tb_writer.add_images(f"bs_model/B_inf", torch.sigmoid(bs_model.B_inf).reshape(1, 3, 1, 1), global_step=iteration)

            # Log conv parameters if they exist (for conv-based models)
            if hasattr(bs_model, 'backscatter_conv_params'):
                for idx, val in enumerate(bs_model.backscatter_conv_params):
                    if bs_model.do_sigmoid:
                        tb_writer.add_scalar(f'bs_model/backscatter_conv_{idx}', torch.sigmoid(val).item(), iteration)
                    else:
                        tb_writer.add_scalar(f'bs_model/backscatter_conv_{idx}', val.item(), iteration)

            # Log residual parameters if they exist (for conv-based models with residual)
            if hasattr(bs_model, 'use_residual') and bs_model.use_residual:
                if hasattr(bs_model, 'J_prime'):
                    for idx, val in enumerate(bs_model.J_prime):
                        tb_writer.add_scalar(f'bs_model/J_prime_{idx}', torch.sigmoid(val).item(), iteration)
                if hasattr(bs_model, 'residual_conv_params'):
                    for idx, val in enumerate(bs_model.residual_conv_params):
                        tb_writer.add_scalar(f'bs_model/residual_conv_{idx}', torch.sigmoid(val).item(), iteration)
                    if iteration % 100 == 0:
                        tb_writer.add_images(f"bs_model/J_prime", torch.sigmoid(bs_model.J_prime).reshape(1, 3, 1, 1), global_step=iteration)

            # Log physical parameters if they exist (for physical models)
            if hasattr(bs_model, 'Bs'):
                # Bs shape: [3, 1, 1]
                tb_writer.add_scalar(f'bs_model/Bs_R', bs_model.Bs[0, 0, 0].item(), iteration)
                tb_writer.add_scalar(f'bs_model/Bs_G', bs_model.Bs[1, 0, 0].item(), iteration)
                tb_writer.add_scalar(f'bs_model/Bs_B', bs_model.Bs[2, 0, 0].item(), iteration)
            if hasattr(bs_model, 'beta'):
                # beta shape: [3, 1, 1, 1], unit: 1/m
                tb_writer.add_scalar(f'bs_model/beta_R_per_m', bs_model.beta[0, 0, 0, 0].item(), iteration)
                tb_writer.add_scalar(f'bs_model/beta_G_per_m', bs_model.beta[1, 0, 0, 0].item(), iteration)
                tb_writer.add_scalar(f'bs_model/beta_B_per_m', bs_model.beta[2, 0, 0, 0].item(), iteration)
            if hasattr(bs_model, 'Zs'):
                # Zs: scene max depth (mm)
                tb_writer.add_scalar(f'bs_model/Zs_mm', bs_model.Zs.item(), iteration)
                tb_writer.add_scalar(f'bs_model/Zs_m', bs_model.Zs.item() / 1000.0, iteration)
            if hasattr(bs_model, 'theta_Z'):
                tb_writer.add_scalar(f'bs_model/theta_Z_deg', bs_model.theta_Z.item(), iteration)
            if hasattr(bs_model, 'theta_A'):
                tb_writer.add_scalar(f'bs_model/theta_A_deg', bs_model.theta_A.item(), iteration)
            if hasattr(bs_model, 'focal_length'):
                tb_writer.add_scalar(f'bs_model/focal_length_mm', bs_model.focal_length.item(), iteration)
            if hasattr(bs_model, 'miu'):
                tb_writer.add_scalar(f'bs_model/miu', bs_model.miu.item(), iteration)
            if hasattr(bs_model, 'n'):
                tb_writer.add_scalar(f'bs_model/n_refraction', bs_model.n.item(), iteration)
        if at_model is not None:
            # Log attenuation coefficient if it exists and is not None (for non-V3/physical models)
            if hasattr(at_model, 'attenuation_coef') and at_model.attenuation_coef is not None:
                for idx, val in enumerate(at_model.attenuation_coef):
                    if hasattr(at_model, 'do_sigmoid') and at_model.do_sigmoid:
                        tb_writer.add_scalar(f'at_model/attenuation_coeff_{idx}', torch.sigmoid(val).item(), iteration)
                    else:
                        tb_writer.add_scalar(f'at_model/attenuation_coeff_{idx}', val.item(), iteration)

            # Log conv parameters if they exist (for conv-based models)
            if hasattr(at_model, 'attenuation_conv_params'):
                for idx, val in enumerate(at_model.attenuation_conv_params):
                    if hasattr(at_model, 'do_sigmoid') and at_model.do_sigmoid:
                        tb_writer.add_scalar(f'at_model/attenuation_conv_{idx}', torch.sigmoid(val).item(), iteration)
                    else:
                        tb_writer.add_scalar(f'at_model/attenuation_conv_{idx}', val.item(), iteration)

            # Log physical parameters if they exist (for physical models)
            if hasattr(at_model, 'beta_D'):
                # beta_D shape: [3, 1, 1, 1], unit: 1/m
                tb_writer.add_scalar(f'at_model/beta_D_R_per_m', at_model.beta_D[0, 0, 0, 0].item(), iteration)
                tb_writer.add_scalar(f'at_model/beta_D_G_per_m', at_model.beta_D[1, 0, 0, 0].item(), iteration)
                tb_writer.add_scalar(f'at_model/beta_D_B_per_m', at_model.beta_D[2, 0, 0, 0].item(), iteration)
            if hasattr(at_model, 'Zs'):
                # Zs: scene max depth (mm)
                tb_writer.add_scalar(f'at_model/Zs_mm', at_model.Zs.item(), iteration)
                tb_writer.add_scalar(f'at_model/Zs_m', at_model.Zs.item() / 1000.0, iteration)
            if hasattr(at_model, 'Yu'):
                tb_writer.add_scalar(f'at_model/Yu_mm', at_model.Yu.item(), iteration)
                tb_writer.add_scalar(f'at_model/Yu_m', at_model.Yu.item() / 1000.0, iteration)
            if hasattr(at_model, 'theta_Z'):
                tb_writer.add_scalar(f'at_model/theta_Z_deg', at_model.theta_Z.item(), iteration)
            if hasattr(at_model, 'focal_length'):
                tb_writer.add_scalar(f'at_model/focal_length_mm', at_model.focal_length.item(), iteration)


    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        assert not torch.is_grad_enabled()
        validation_configs = ({'name': 'eval_test', 'cameras' : scene.getTestCameras()},
                              {'name': 'eval_train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 51, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                dsc_at_test = 0.0
                rgb_01_test = 0.0
                depth_l1_test = 0.0
                depth_smooth_test = 0.0
                alpha_smooth_test = 0.0
                dcp_test = 0.0
                gw_test = 0.0
                rgb_sv_test = 0.0
                rgb_sat_test = 0.0
                alpha_bg_test = 0.0
                binf_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs)
                    render_depth_pkg = render_depth(viewpoint, scene.gaussians, *renderArgs)

                    rendered_image = render_pkg["render"]
                    image_alpha = render_pkg["alpha"]
                    depth_image = render_depth_pkg["render"][0].unsqueeze(0)

                    if filter_depth:
                        #depth_image = depth_image / image_alpha
                        #10.14====================================
                        depth_image = depth_image / image_alpha.clamp_min(1e-6)
                        #=========================================
                        if torch.any(torch.logical_or(torch.isnan(depth_image), torch.isinf(depth_image))):
                            valid_depth_vals = depth_image[torch.logical_not(torch.logical_or(torch.isnan(depth_image), torch.isinf(depth_image)))]
                            if len(valid_depth_vals) == 0:
                                print(f"[eval] everything is nan")
                                not_nan_max = 100.0
                            else:
                                not_nan_max = torch.max(valid_depth_vals).item()
                            depth_image = torch.nan_to_num(depth_image, not_nan_max, not_nan_max)
                        depth_image = depth_image / depth_norm_value
                        if norm_depth_max:
                            if depth_image.min() != depth_image.max():
                                depth_image = (depth_image - depth_image.min()) / (depth_image.max() - depth_image.min())
                            else:
                                depth_image = depth_image / depth_image.max()

                        depth_mask = image_alpha.detach() > depth_alpha_threshold
                        masked_depth_image = depth_image * depth_mask
                        normalized_masked_depth_image = torch.clamp(masked_depth_image / torch.max(masked_depth_image), 0.0, 1.0)

                    if do_learn_bg:
                        if bg_from_bs and do_seathru and iteration > seathru_from_iter:
                            bg_image = torch.zeros_like(rendered_image) * 1.0
                            image = rendered_image
                        else:
                            bg_image = torch.sigmoid(learned_bg).reshape(3, 1, 1) * (1 - image_alpha)
                            image = rendered_image + bg_image
                        clamped_bg_image = torch.clamp(bg_image, 0.0, 1.0)
                    else:
                        image = rendered_image

                    normalized_depth_image = torch.clamp(depth_image / torch.max(depth_image), 0.0, 1.0)
                    clamped_raw_render_image = torch.clamp(rendered_image, 0.0, 1.0)
                    clamped_rgb_image = torch.clamp(image, 0.0, 1.0)

                    # implement the forward process here
                    if bs_model is not None and at_model is not None:
                        if use_gt_depth:
                            assert viewpoint.original_depth_image is not None
                            depth_image = viewpoint.original_depth_image.cuda()
                        depth_batch = torch.unsqueeze(depth_image, dim=0)
                        rgb_batch = torch.unsqueeze(image, dim=0)

                        # Get per-image parameters for evaluation
                        eval_delta_theta_Z = None
                        eval_delta_theta_A = None
                        eval_camera_R = None

                        # use_per_image and use_embed_camera_rotation are passed as function parameters
                        if use_per_image_params or (appearance_embedding is not None and use_embed_camera_rotation):
                            eval_camera_R = torch.from_numpy(viewpoint.R).float().cuda()

                        if appearance_embedding is not None and uid_to_idx is not None:
                            eval_img_idx = uid_to_idx[viewpoint.uid]
                            with torch.no_grad():
                                if use_embed_camera_rotation and eval_camera_R is not None:
                                    embed_out = appearance_embedding(
                                        eval_img_idx, depth_batch,
                                        camera_R=eval_camera_R,
                                        theta_Z_world=bs_model.theta_Z_world,
                                        theta_A_world=bs_model.theta_A_world
                                    )
                                else:
                                    embed_out = appearance_embedding(eval_img_idx, depth_batch)
                                eval_delta_theta_Z = embed_out['delta_theta_Z']
                                eval_delta_theta_A = embed_out['delta_theta_A']

                        if disable_attenuation:
                            attenuation_map = torch.ones_like(rgb_batch)
                        else:
                            attenuation_map = at_model(depth_batch, camera_R=eval_camera_R, delta_theta_Z=eval_delta_theta_Z)
                        direct = rgb_batch * attenuation_map
                        attenuation_map_normalized = attenuation_map / torch.max(attenuation_map)

                        if do_z_score:
                            direct_mean = direct.mean(dim=[2, 3], keepdim=True)
                            direct_std = direct.std(dim=[2, 3], keepdim=True)
                            direct_z = (direct - direct_mean) / (direct_std + 1e-8)
                            clamped_z = torch.clamp(direct_z, -5, 5)
                            direct_filtered = torch.clamp(
                                (clamped_z * direct_std) + torch.maximum(direct_mean, torch.Tensor([1. / 255]).cuda()), 0, 1)
                            direct = direct_filtered

                        backscatter = bs_model(depth_batch, camera_R=eval_camera_R, delta_theta_Z=eval_delta_theta_Z, delta_theta_A=eval_delta_theta_A)
                        normalized_bs = backscatter / torch.max(backscatter)
                        underwater_image = torch.clamp(direct + backscatter, 0.0, 1.0)

                    # get the groundtruth rgb image
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if viewpoint.original_depth_image is not None:
                        gt_depth_image = viewpoint.original_depth_image.to("cuda")
                        gt_normalized_depth_image = torch.clamp(gt_depth_image / torch.max(gt_depth_image), 0.0, 1.0)

                    # deepseecolor at loss
                    if at_criterion is not None:
                        reverse_direct = underwater_image - backscatter
                        if not disable_attenuation:
                            J = reverse_direct / attenuation_map
                        else:
                            J = torch.zeros_like(reverse_direct)
                        dsc_at_loss = at_criterion(reverse_direct, J)

                    # rgb [0, 1] loss
                    rgb_01_loss = rgb_01_criterion(image)

                    # alpha bg loss
                    alpha_bg_loss = 0.0
                    # if do_learn_bg:
                    #     alpha_bg_loss = alpha_bg_criterion(rendered_image.detach(), torch.sigmoid(learned_bg.detach()), image_alpha)
                    #     if do_seathru and iteration > seathru_from_iter:
                    #         alpha_bg_loss += alpha_bg_criterion(rendered_image.detach(), torch.sigmoid(bs_model.B_inf.detach().clone()), image_alpha)

                    '''
                    losses
                    '''
                    depth_batch = torch.unsqueeze(depth_image, dim=0)
                    rgb_batch = torch.unsqueeze(image, dim=0)
                    gt_rgb_batch = torch.unsqueeze(gt_image, dim=0)
                    alpha_batch = torch.unsqueeze(image_alpha, dim=0)

                    # dcp
                    if do_seathru and iteration > seathru_from_iter:
                        reverse_direct = underwater_image - backscatter
                        dcp_loss, dcp_image = dcp_criterion(reverse_direct, depth_batch)
                    else:
                        dcp_loss, dcp_image = dcp_criterion(rgb_batch, depth_batch)

                    # smooth depth criterion
                    depth_smooth_loss = depth_smooth_criterion(gt_rgb_batch, depth_batch)

                    # smooth alpha
                    alpha_smooth_loss = depth_smooth_criterion(gt_rgb_batch, alpha_batch)

                    # gw criterion
                    if use_render_for_gw:
                        gw_loss = gw_criterion(rendered_image.unsqueeze(0))
                    else:
                        gw_loss = gw_criterion(rgb_batch)

                    # rgb sv and sat criterion
                    if bs_model is not None and at_model is not None:
                        rgb_sv_loss = rgb_sv_criterion(rgb_batch, direct)
                        rgb_sat_loss = rgb_sat_criterion(direct + backscatter)

                    # B_inf loss
                    binf_loss = 0.0

                    if tb_writer and (idx < 5):
                        tag_header = config['name'] + "_view_{}".format(viewpoint.image_name)
                        tb_writer.add_images(f"{tag_header}/render", clamped_raw_render_image[None], global_step=iteration)
                        tb_writer.add_images(f"{tag_header}/depth_render", normalized_depth_image[None], global_step=iteration)
                        # tb_writer.add_images(f"{tag_header}/dcp_image", dcp_image, global_step=iteration)
                        tb_writer.add_images(f"{tag_header}/alpha_image", image_alpha[None], global_step=iteration)
                        # if filter_depth:
                        #     tb_writer.add_images(f"{tag_header}/depth_mask", depth_mask[None], global_step=iteration)
                        if do_learn_bg:
                            tb_writer.add_images(f"{tag_header}/bg_image", clamped_bg_image[None], global_step=iteration)
                            tb_writer.add_images(f"{tag_header}/render (with bg)", clamped_rgb_image[None], global_step=iteration)
                            tb_writer.add_histogram(f"{tag_header}/depth_histogram", depth_image, global_step=iteration)
                            tb_writer.add_histogram(f"{tag_header}/alpha_histogram", image_alpha, global_step=iteration)
                        if bs_model is not None and at_model is not None:
                            tb_writer.add_images(f"{tag_header}/backscatter_image", torch.clamp(backscatter, 0.0, 1.0), global_step=iteration)
                            tb_writer.add_images(f"{tag_header}/backscatter_image_normalized", torch.clamp(normalized_bs, 0.0, 1.0), global_step=iteration)
                            tb_writer.add_images(f"{tag_header}/attenuation_map", torch.clamp(attenuation_map, 0.0, 1.0), global_step=iteration)
                            tb_writer.add_images(f"{tag_header}/attenuation_map_normalized", torch.clamp(attenuation_map_normalized, 0.0, 1.0), global_step=iteration)
                            tb_writer.add_images(f"{tag_header}/attenuated_image", direct, global_step=iteration)
                            tb_writer.add_images(f"{tag_header}/underwater_image", underwater_image, global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(f"{tag_header}/ground_truth", gt_image[None], global_step=iteration)
                            if viewpoint.original_depth_image is not None:
                                tb_writer.add_images(f"{tag_header}/gt_depth_image", gt_normalized_depth_image[None], global_step=iteration)
                                # tb_writer.add_histogram(f"{tag_header}/gt_depth_histogram", gt_depth_image, global_step=iteration)

                    if bs_model is not None and at_model is not None:
                        l1_test += l1_loss(underwater_image.squeeze(), gt_image).mean().double()
                        psnr_test += psnr(underwater_image.squeeze(), gt_image).mean().double()
                        rgb_sv_test += rgb_sv_loss
                        rgb_sat_test += rgb_sat_loss
                    else:
                        l1_test += l1_loss(image, gt_image).mean().double()
                        psnr_test += psnr(image, gt_image).mean().double()
                    if viewpoint.original_depth_image is not None:
                        depth_l1_test += l1_loss(depth_image, gt_depth_image)
                    rgb_01_test += rgb_01_loss
                    dcp_test += dcp_loss
                    depth_smooth_test += depth_smooth_loss
                    alpha_smooth_test += alpha_smooth_loss
                    gw_test += gw_loss
                    binf_test += binf_loss
                    if do_learn_bg:
                        alpha_bg_test += alpha_bg_loss
                    if at_criterion is not None:
                        dsc_at_test += dsc_at_loss

                l1_test /= len(config['cameras'])
                psnr_test /= len(config['cameras'])
                rgb_01_test /= len(config['cameras'])
                dcp_test /= len(config['cameras'])
                depth_smooth_test /= len(config['cameras'])
                alpha_smooth_test /= len(config['cameras'])
                gw_test /= len(config['cameras'])
                binf_test /= len(config['cameras'])
                if viewpoint.original_depth_image is not None:
                    depth_l1_test /= len(config['cameras'])
                if bs_model is not None and at_model is not None:
                    rgb_sv_test /= len(config['cameras'])
                    rgb_sat_test /= len(config['cameras'])
                if do_learn_bg:
                    alpha_bg_test /= len(config['cameras'])
                if at_criterion is not None:
                    dsc_at_test /= len(config['cameras'])

                # write loss stats to tensorboard
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - rgb_01_loss', rgb_01_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - dcp_loss', dcp_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - depth_smooth_loss', depth_smooth_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - alpha_smooth_test', alpha_smooth_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - gw_loss', gw_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - binf_loss', binf_test, iteration)
                    if viewpoint.original_depth_image is not None:
                        tb_writer.add_scalar(config['name'] + '/loss_viewpoint - depth_l1_loss', depth_l1_test, iteration)
                    if bs_model is not None and at_model is not None:
                        tb_writer.add_scalar(config['name'] + '/loss_viewpoint - rgb_sv_loss', rgb_sv_test, iteration)
                        tb_writer.add_scalar(config['name'] + '/loss_viewpoint - rgb_sat_loss', rgb_sat_test, iteration)
                    if do_learn_bg:
                        tb_writer.add_scalar(config['name'] + '/loss_viewpoint - alpha_bg_loss', alpha_bg_test, iteration)
                    if at_criterion is not None:
                        tb_writer.add_scalar(config['name'] + '/loss_viewpoint - dsc_at_loss', dsc_at_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[i for i in range(0, 60_000, 1000)])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[1_000, 7_000, 15_000, 30_000, 40_000, 50_000, 60_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[1_000, 7_000, 15_000, 30_000, 40_000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--exp", type=str, default = "test")
    parser.add_argument("--seed", type=int, default = -1)
    args = parser.parse_args(sys.argv[1:])
    # args.test_iterations.insert(0, 1)  # Commented out: iteration=1 test is too slow with physical model
    args.save_iterations.append(args.iterations)
    args.test_iterations.append(args.iterations)
    args.checkpoint_iterations.append(args.iterations)

    # Only use auto-generated path if model_path not explicitly provided
    if not args.model_path:
        now = datetime.now()
        today = now.strftime("%m%d%Y")
        args.model_path = str(Path(args.source_path) / "experiments" / today / args.exp)

    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet, args.seed)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # Print out all the parameters in the run
    for k,v in vars(args).items():
        print(f"{k}: {v}")

    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from
    )

    # All done
    print("\nTraining complete.")
