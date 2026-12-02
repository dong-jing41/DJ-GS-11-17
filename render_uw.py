# Script that renders underwater image given RGB+D and backscatter / attenuation parameters
import math
import os
from os import makedirs
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scene import Scene
from tqdm import tqdm
from gaussian_renderer import render, render_depth
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from torchvision.io import read_image
import torch.nn.functional as F

from deepseecolor.models import (
    AttenuateNetV3,
    BackscatterNetV2,
)
from deepseecolor.models_physical import (
    BackscatterNetPhysical,
    AttenuateNetPhysical,
    AppearanceEmbedding,
    PerImageColorCorrection,
)

# WATER_BETA_D = [1.3, 1.2, 0.9]
WATER_BETA_D = [2.6, 2.4, 1.8]
WATER_BETA_B = [1.9, 1.7, 1.4]
WATER_B_INF = [0.07, 0.2, 0.39]
# FOG_BETA_B= 1.2
FOG_BETA_B= 2.4

def render_uw(rgb, d):
    J = rgb

    tmp = torch.from_numpy(np.array(WATER_BETA_D)).view((3, 1, 1, 1)).float().cuda()
    at_exp_coeff = -1.0 * torch.nn.functional.conv2d(d, tmp)
    attenuation = torch.exp(at_exp_coeff)

    tmp2 = torch.from_numpy(np.array(WATER_BETA_B)).view((3, 1, 1, 1)).float().cuda()
    bs_exp_coeff = -1.0 * torch.nn.functional.conv2d(d, tmp2)
    backscatter = 1 - torch.exp(bs_exp_coeff)

    tmp3 = torch.from_numpy(np.array(WATER_B_INF)).view(3, 1, 1).float().cuda()
    I = J * attenuation + tmp3 * backscatter
    return I

def render_fog(rgb, d):
    J = rgb
    transmittance = torch.exp(-1.0 * FOG_BETA_B * d)

    atmospheric = estimate_atmospheric_light(rgb).view(3, 1, 1)

    I = J * transmittance + atmospheric * (1 - transmittance).expand((3, *list(transmittance.shape[1:])))
    return I

def dark_channel_estimate(rgb):
    patch_size = 41
    padding =  patch_size // 2
    rgb_max = torch.nn.MaxPool3d(
        kernel_size=(3, patch_size, patch_size),
        stride=1,
        padding=(0, padding, padding)
    )
    if len(rgb.size()) == 3:
        dcp = torch.abs(rgb_max(-rgb.unsqueeze(0)))
    else:
        dcp = torch.abs(rgb_max(-rgb))
    return dcp.squeeze()

def estimate_atmospheric_light(rgb):
    dcp = dark_channel_estimate(rgb)

    flat_dcp = torch.flatten(dcp)
    flat_r = torch.flatten(rgb[0])
    flat_g = torch.flatten(rgb[1])
    flat_b = torch.flatten(rgb[2])

    k = math.ceil(0.001 * len(flat_dcp))
    vals, idxs = torch.topk(flat_dcp, k)

    median_val = torch.median(vals)
    median_idxs = torch.where(vals == median_val)
    color_idxs = idxs[median_idxs]

    atmospheric_light = torch.stack([torch.mean(flat_r[color_idxs]), torch.mean(flat_g[color_idxs]), torch.mean(flat_b[color_idxs])])

    return atmospheric_light

def render_set(model_path, name, iteration, views, gaussians, pipeline, render_background,
               do_seathru: bool = False,
               add_water: bool = False,
               add_fog: bool = False,
               learned_bg = None,
               bs_model = None,
               at_model = None,
               save_as_jpeg: bool = False,
               appearance_embedding = None,
               uid_to_idx = None,
               use_embed_camera_rotation: bool = False,
               train_camera_positions = None,
               color_correction = None,
               interp_net = None,
               interp_k: int = 5):
    if do_seathru:
        assert bs_model is not None
        assert at_model is not None
        no_water_dir = model_path / name / "no_water"
        backscatter_dir = model_path / name / "backscatter"
        attenuation_dir = model_path / name / "attenuation"
        with_water_dir = model_path / name / "with_water"
        makedirs(no_water_dir, exist_ok=True)
        makedirs(backscatter_dir, exist_ok=True)
        makedirs(attenuation_dir, exist_ok=True)
        makedirs(with_water_dir, exist_ok=True)

    if learned_bg is not None:
        bg_dir = model_path / name / "bg"
        makedirs(bg_dir, exist_ok=True)

    if add_water:
        water_dir = model_path / name / "add_water"
        makedirs(water_dir, exist_ok=True)

    if add_fog:
        fog_dir = model_path / name / "add_fog"
        makedirs(fog_dir, exist_ok=True)

    render_dir = model_path / name / "render"
    depth_dir = model_path / name / "depth"
    makedirs(render_dir, exist_ok=True)
    makedirs(depth_dir, exist_ok=True)

    timings_3dgs = []
    timings_seathru = []

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        start_time = time.time()
        render_pkg = render(view, gaussians, pipeline, render_background)
        rendered_image, image_alpha = render_pkg["render"], render_pkg["alpha"]
        render_depth_pkg = render_depth(view, gaussians, pipeline, render_background)
        depth_image = render_depth_pkg["render"][0].unsqueeze(0)
        #depth_image = depth_image / image_alpha
        #10.14========================
        depth_image = depth_image / image_alpha.clamp_min(1e-6)
        #=============================
        end_3dgs = time.time()
        if torch.any(torch.logical_or(torch.isnan(depth_image), torch.isinf(depth_image))):
            # print(f"nans/infs in depth image")
            valid_depth_vals = depth_image[torch.logical_not(torch.logical_or(torch.isnan(depth_image), torch.isinf(depth_image)))]
            if len(valid_depth_vals) == 0:
                print(f"[training] everything is nan {view.image_name}")
                not_nan_max = 100.0
            else:
                not_nan_max = torch.max(valid_depth_vals).item()
            depth_image = torch.nan_to_num(depth_image, not_nan_max, not_nan_max)
        if depth_image.min() != depth_image.max():
            depth_image = (depth_image - depth_image.min()) / (depth_image.max() - depth_image.min())
        else:
            depth_image = depth_image = depth_image / depth_image.max()

        # normalized_depth_image = depth_image / depth_image.max()

        if learned_bg is not None:
            bg_image = torch.sigmoid(learned_bg).reshape(3, 1, 1) * (1 - image_alpha)
            image = rendered_image + bg_image
            torchvision.utils.save_image(bg_image, bg_dir / f"{view.image_name}.png")
        else:
            image = rendered_image

        if add_water:
            added_uw_image = render_uw(view.original_image, depth_image)
            torchvision.utils.save_image(added_uw_image, water_dir / f"{view.image_name}.JPG")

        if add_fog:
            added_fog_image = render_fog(view.original_image, depth_image)
            torchvision.utils.save_image(added_fog_image, fog_dir / f"{view.image_name}.JPG")

        if do_seathru:
            image_batch = torch.unsqueeze(image, dim=0)
            depth_image_batch = torch.unsqueeze(depth_image, dim=0)

            # Apply per-image color correction (if enabled, only for train images)
            if color_correction is not None and uid_to_idx is not None:
                if view.uid in uid_to_idx:
                    cc_img_idx = uid_to_idx[view.uid]
                    image_batch = color_correction(image_batch, cc_img_idx)

            # Get per-image appearance adjustments
            delta_theta_Z = None
            delta_theta_A = None
            camera_R = None

            # Get camera_R if using embedding with camera rotation
            if appearance_embedding is not None and use_embed_camera_rotation:
                camera_R = torch.from_numpy(view.R).float().cuda()

            # Get per-image angle adjustments from embedding
            if appearance_embedding is not None and uid_to_idx is not None:
                is_train_image = view.uid in uid_to_idx
                interp_embed = None

                if is_train_image:
                    img_idx = uid_to_idx[view.uid]
                else:
                    # Test image: interpolate embedding from nearest training cameras
                    img_idx = 0  # unused when embedding_override is set
                    query_T = torch.from_numpy(view.T).float().cuda()

                    if train_camera_positions is not None:
                        # Find k nearest neighbors
                        dists = torch.norm(train_camera_positions - query_T.unsqueeze(0), dim=1)
                        k = min(interp_k, len(dists))
                        _, neighbor_indices = torch.topk(dists, k, largest=False)
                        neighbor_Ts = train_camera_positions[neighbor_indices]

                        if interp_net is not None:
                            # Use learned interpolation network
                            neighbor_embeds = appearance_embedding.embeddings.weight[neighbor_indices]
                            interp_embed = interp_net(query_T, neighbor_Ts, neighbor_embeds)
                        else:
                            # Use simple inverse-distance weighting
                            interp_embed = appearance_embedding.interpolate_embedding(
                                query_T, train_camera_positions, k=k
                            )
                    else:
                        interp_embed = appearance_embedding.get_mean_embedding().cuda()

                if use_embed_camera_rotation and camera_R is not None:
                    embed_output = appearance_embedding(
                        img_idx, depth_image_batch,
                        camera_R=camera_R,
                        theta_Z_world=bs_model.theta_Z_world,
                        theta_A_world=bs_model.theta_A_world,
                        embedding_override=interp_embed
                    )
                else:
                    embed_output = appearance_embedding(img_idx, depth_image_batch, embedding_override=interp_embed)

                delta_theta_Z = embed_output['delta_theta_Z']
                delta_theta_A = embed_output['delta_theta_A']

            attenuation_map_batch = at_model(depth_image_batch, camera_R=camera_R, delta_theta_Z=delta_theta_Z)
            backscatter_batch = bs_model(depth_image_batch, camera_R=camera_R, delta_theta_Z=delta_theta_Z, delta_theta_A=delta_theta_A)
            direct_batch = image_batch * attenuation_map_batch
            underwater_image_batch = torch.clamp(direct_batch + backscatter_batch, 0.0, 1.0)
            #===================================================================================================
            # mask_folder = "/2TB/water-splatting.3/undistorted_seathrunerf_dataset/JapaneseGradens-RedSea/masks"
            # mask_path = os.path.join(mask_folder, f"{view.image_name}.png")

            # mask_batch = torch.ones_like(image_batch[:, 0:1, :, :])
            # if os.path.exists(mask_path):
            #     mask = read_image(mask_path).float().to(rendered_image.device) / 255.0
            #     if mask.shape[0] > 1:
            #         mask = mask[0:1, :, :]
            #     target_h, target_w = image_batch.shape[2], image_batch.shape[3]
            #     mask_batch = F.interpolate(mask.unsqueeze(0), size=(target_h, target_w), mode='nearest')
            # # else:
            # #     mask_batch = torch.ones_like(image_batch[:, 0:1, :, :])

            # # direct_batch = (image_batch * mask_batch) * attenuation_map_batch
            # underwater_image_batch = underwater_image_batch * mask_batch + image_batch * (1.0 - mask_batch)
            #===================================================================================================
            end_seathru = time.time()
            timings_seathru.append(end_seathru - start_time)

            torchvision.utils.save_image(backscatter_batch.squeeze(), backscatter_dir / f"{view.image_name}.png")
            torchvision.utils.save_image(attenuation_map_batch.squeeze(), attenuation_dir / f"{view.image_name}.png")
            if save_as_jpeg:
                torchvision.utils.save_image(underwater_image_batch.squeeze(), with_water_dir / f"{view.image_name}.JPG")
            else:
                torchvision.utils.save_image(underwater_image_batch.squeeze(), with_water_dir / f"{view.image_name}.png")

        # if save_as_jpeg:
        #     torchvision.utils.save_image(rendered_image, render_dir / f"{view.image_name}.JPG")
        # else:
        #     torchvision.utils.save_image(rendered_image, render_dir / f"{view.image_name}.png")
        #===================================================================================================
        mask_batch = torch.ones((1, 1, int(rendered_image.shape[1]), int(rendered_image.shape[2]))).to(rendered_image.device)
        mask_folder = "/2TB/water-splatting.3/undistorted_seathrunerf_dataset/Panama/masks"
        mask_path = os.path.join(mask_folder, f"{view.image_name}.png")
        if os.path.exists(mask_path):
            mask = read_image(mask_path).float().to(rendered_image.device) / 255.0
            if mask.shape[0] > 1:
                mask = mask[0:1, :, :]
            target_h, target_w = int(rendered_image.shape[1]), int(rendered_image.shape[2])
            mask_batch = F.interpolate(mask.unsqueeze(0), size=(target_h, target_w), mode='nearest')

        #2
        kernel_size = 15
        padding = kernel_size // 2
        smooth_mask = F.avg_pool2d(mask_batch, kernel_size=kernel_size, stride=1, padding=padding).squeeze(0)
        #3
        clean_bg = torch.tensor([0.02, 0.05, 0.15]).view(3, 1, 1).to(rendered_image.device)
        # clean_bg = torch.tensor([[0.05, 0.15, 0.10]]).view(3, 1, 1).to(rendered_image.device)
        # clean_bg = torch.tensor([[0.10, 0.25, 0.35]]).view(3, 1, 1).to(rendered_image.device)
        #4
        clean_render_img = rendered_image * smooth_mask + clean_bg * (1.0 - smooth_mask)
        
        #5
        if save_as_jpeg:
            torchvision.utils.save_image(clean_render_img, render_dir / f"{view.image_name}.JPG")
        else:
            torchvision.utils.save_image(clean_render_img, render_dir / f"{view.image_name}.png")
            

            
        #===================================================================================================
        plt.imsave(depth_dir / f"{view.image_name}.png", depth_image.detach().cpu().numpy().squeeze())
        # torchvision.utils.save_image(normalized_depth_image, depth_dir / f"{view.image_name}.png")

        timings_3dgs.append(end_3dgs - start_time)

    if do_seathru:
        print(f"[Seathru] Average time for {len(views)} images: {np.mean(timings_seathru)}")
    print(f"[3DGS] Average time for {len(views)} images: {np.mean(timings_3dgs)}")

def render_sets(
        model_params : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool,
        do_seathru: bool,
        add_water: bool,
        add_fog: bool,
        use_physical_model: bool = False,
):
    with torch.no_grad():
        gaussians = GaussianModel(model_params.sh_degree)
        scene = Scene(model_params, gaussians, load_iteration=iteration, shuffle=False)
        #10.4=====================================================
        from scene.pose_appearance import PoseAppearance
        gaussians.pose_appearance = None
        pose_path = os.path.join(
            model_params.model_path,
            f"pose_appearance_{scene.loaded_iter}.pth"
        )
        if os.path.exists(pose_path):
            pose_state = torch.load(
                pose_path, map_location="cuda"
            )
            module_state = pose_state["model"]

            gaussians.pose_appearance = PoseAppearance(
                module_state["center"],
                module_state["scale"]
            ).cuda()
            gaussians.pose_appearance.load_state_dict(
                module_state
            )
            gaussians.pose_appearance.eval()
            print(f"Loaded pose appearance: {pose_path}")
        #=========================================================
        bg_color = [1,1,1] if model_params.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        # learned background
        learned_bg = None
        learned_bg_path =  f"{model_params.model_path}/bg_{scene.loaded_iter}.pth"
        # if os.path.exists(learned_bg_path):
        #     print(f"Loading background {learned_bg_path}")
        #     learned_bg = torch.load(learned_bg_path)

        # backscatter attenuation models
        attenuation_model_path =  f"{model_params.model_path}/attenuate_{scene.loaded_iter}.pth"
        backscatter_model_path =  f"{model_params.model_path}/backscatter_{scene.loaded_iter}.pth"
        bs_model = None
        at_model = None
        if do_seathru:
            print(f"Loading backscatter model {backscatter_model_path}")
            print(f"Loading attenuation model {attenuation_model_path}")
            assert os.path.exists(attenuation_model_path)
            assert os.path.exists(backscatter_model_path)

            if use_physical_model:
                print("Using physical underwater image formation models")
                # Check if appearance embedding exists to determine use_per_image_params
                appearance_embedding_path = f"{model_params.model_path}/appearance_embedding_{scene.loaded_iter}.pth"
                use_per_image = os.path.exists(appearance_embedding_path)
                print(f"  use_per_image_params={use_per_image}")

                # Load physical models with same parameters as training
                at_model = AttenuateNetPhysical(
                    init_focal_length=100.0,
                    init_theta_Z=40.0,
                    init_Yu=4000.0,
                    ccd_pixel_size=0.0045,
                    use_per_image_params=use_per_image
                )
                bs_model = BackscatterNetPhysical(
                    init_focal_length=100.0,
                    init_theta_Z=40.0,
                    init_theta_A=180.0,
                    init_miu=3.7,
                    init_n=1.34,
                    ccd_pixel_size=0.0045,
                    use_residual=False,
                    use_per_image_params=use_per_image
                )
            else:
                print("Using learned conv-based models")
                at_model = AttenuateNetV3(scale=5.0)
                bs_model = BackscatterNetV2(use_residual=False, scale=5.0)

            at_model.load_state_dict(torch.load(attenuation_model_path))
            bs_model.load_state_dict(torch.load(backscatter_model_path))
            at_model.cuda()
            bs_model.cuda()
            at_model.eval()
            bs_model.eval()

        # Load appearance embedding if available
        appearance_embedding = None
        uid_to_idx = None
        use_embed_camera_rotation = False

        appearance_embedding_path = f"{model_params.model_path}/appearance_embedding_{scene.loaded_iter}.pth"
        if os.path.exists(appearance_embedding_path):
            print(f"Loading appearance embedding {appearance_embedding_path}")

            # Build uid_to_idx mapping using saved name_to_idx (handles shuffle mismatch)
            import json as _json
            train_cameras = scene.getTrainCameras()
            name_to_idx_path = f"{model_params.model_path}/name_to_idx_{scene.loaded_iter}.json"
            if os.path.exists(name_to_idx_path):
                print(f"Loading camera name->index mapping from {name_to_idx_path}")
                with open(name_to_idx_path, 'r') as _f:
                    name_to_idx = _json.load(_f)
                # Map render-time uid -> training-time embedding index via image_name
                uid_to_idx = {}
                for cam in train_cameras:
                    if cam.image_name in name_to_idx:
                        uid_to_idx[cam.uid] = name_to_idx[cam.image_name]
                    else:
                        print(f"WARNING: camera {cam.image_name} not found in training mapping!")
                        uid_to_idx[cam.uid] = cam.uid  # fallback
                num_images = len(name_to_idx)
            else:
                print(f"WARNING: name_to_idx mapping not found at {name_to_idx_path}")
                print(f"  Per-image embedding/color correction indices may be WRONG if training used shuffle!")
                print(f"  Re-train with updated code to fix this.")
                uid_to_idx = {cam.uid: i for i, cam in enumerate(train_cameras)}
                num_images = len(uid_to_idx)

            # Load checkpoint to infer parameters
            checkpoint = torch.load(appearance_embedding_path)

            # Get embed_dim from embeddings.weight shape
            embed_dim = checkpoint['embeddings.weight'].shape[1]

            # Infer use_camera_rotation from physical_mlp.0.weight input dimension
            # physical_input_dim = embed_dim + 1 (depth_mean) + [optional 2 (base_angles)]
            mlp_input_dim = checkpoint['physical_mlp.0.weight'].shape[1]
            use_embed_camera_rotation = (mlp_input_dim == embed_dim + 1 + 2)

            # Try to get other parameters from model_params, or use defaults
            zenith_scale = getattr(model_params, 'zenith_scale', 20.0)
            azimuth_scale = getattr(model_params, 'azimuth_scale', 90.0)

            print(f"Inferred from checkpoint: embed_dim={embed_dim}, use_camera_rotation={use_embed_camera_rotation}")

            appearance_embedding = AppearanceEmbedding(
                num_images=num_images,
                embed_dim=embed_dim,
                zenith_scale=zenith_scale,
                azimuth_scale=azimuth_scale,
                use_camera_rotation=use_embed_camera_rotation
            )
            appearance_embedding.load_state_dict(checkpoint)
            appearance_embedding.cuda()
            appearance_embedding.eval()
            print(f"Loaded appearance embedding for {num_images} images")

        # Load color correction if available
        color_correction = None
        color_correction_path = f"{model_params.model_path}/color_correction_{scene.loaded_iter}.pth"
        if os.path.exists(color_correction_path):
            print(f"Loading color correction {color_correction_path}")

            # Build uid_to_idx if not already built (using name_to_idx for consistency)
            if uid_to_idx is None:
                import json as _json
                train_cameras = scene.getTrainCameras()
                name_to_idx_path = f"{model_params.model_path}/name_to_idx_{scene.loaded_iter}.json"
                if os.path.exists(name_to_idx_path):
                    print(f"Loading camera name->index mapping from {name_to_idx_path}")
                    with open(name_to_idx_path, 'r') as _f:
                        name_to_idx = _json.load(_f)
                    uid_to_idx = {}
                    for cam in train_cameras:
                        if cam.image_name in name_to_idx:
                            uid_to_idx[cam.uid] = name_to_idx[cam.image_name]
                        else:
                            uid_to_idx[cam.uid] = cam.uid
                    num_images = len(name_to_idx)
                else:
                    print(f"WARNING: name_to_idx mapping not found, indices may be wrong if training used shuffle!")
                    uid_to_idx = {cam.uid: i for i, cam in enumerate(train_cameras)}
                    num_images = len(uid_to_idx)

            color_correction = PerImageColorCorrection(num_images=num_images)
            color_correction.load_state_dict(torch.load(color_correction_path))
            color_correction.cuda()
            color_correction.eval()
            print(f"Loaded color correction for {num_images} images")

        # Load learned interpolation network if available
        interp_net = None
        interp_net_path = f"{model_params.model_path}/interp_net_{scene.loaded_iter}.pth"
        if os.path.exists(interp_net_path) and appearance_embedding is not None:
            print(f"Loading interpolation network {interp_net_path}")
            from deepseecolor.models_physical import EmbeddingInterpolationNet

            interp_checkpoint = torch.load(interp_net_path)
            # Infer hidden_dim from checkpoint
            hidden_dim = interp_checkpoint['neighbor_encoder.0.weight'].shape[0]

            interp_net = EmbeddingInterpolationNet(
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
            )
            interp_net.load_state_dict(interp_checkpoint)
            interp_net.cuda()
            interp_net.eval()
            print(f"Loaded interpolation network (hidden_dim={hidden_dim})")

        # Pre-compute training camera positions for embedding interpolation
        train_camera_positions = None
        if appearance_embedding is not None:
            train_cams = scene.getTrainCameras()
            train_camera_positions = torch.stack(
                [torch.from_numpy(cam.T).float() for cam in train_cams]
            ).cuda()  # [N_train, 3]

        if not skip_train:
             render_set(Path(model_params.model_path), "train", scene.loaded_iter, scene.getTrainCameras(),
                       gaussians, pipeline, background, do_seathru, add_water, add_fog, learned_bg, bs_model, at_model,
                       save_as_jpeg=False, appearance_embedding=appearance_embedding, uid_to_idx=uid_to_idx,
                       use_embed_camera_rotation=use_embed_camera_rotation, color_correction=color_correction,
                       train_camera_positions=train_camera_positions, interp_net=interp_net)

        if not skip_test:
             render_set(Path(model_params.model_path), "test", scene.loaded_iter, scene.getTestCameras(),
                       gaussians, pipeline, background, do_seathru, add_water, add_fog, learned_bg, bs_model, at_model,
                       save_as_jpeg=False, appearance_embedding=appearance_embedding, uid_to_idx=uid_to_idx,
                       use_embed_camera_rotation=use_embed_camera_rotation, color_correction=color_correction,
                       train_camera_positions=train_camera_positions, interp_net=interp_net)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser) # need to specify -s or -m and maybe --eval
    pipeline = PipelineParams(parser) # safe to ignore
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--seathru", action="store_true")
    parser.add_argument("--add_water", action="store_true")
    parser.add_argument("--add_fog", action="store_true")
    parser.add_argument("--use_physical_model", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet, seed=0)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, args.seathru, args.add_water, args.add_fog, args.use_physical_model)
