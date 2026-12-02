import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os

def compute_cross_view_mask(
        depth_i, pose_w2c_i, K_i,
        neighbor_views,
        depth_threshold_ratio=0.1,
        min_consistent_views=2

):
    device = depth_i.device
    H, W = depth_i.shape

    #1
    v, u = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    u = u.flatten()
    v = v.flatten()
    z = depth_i.flatten()

    valid_mask_i = z > 0.01

    #2
    cx, cy = K_i[0, 2], K_i[1, 2]
    fx, fy = K_i[0, 0], K_i[1, 1]

    x_c = (u - cx) * z / fx
    y_c = (v - cy) * z / fy
    pts_cam_i = torch.stack([x_c, y_c, z, torch.ones_like(z)], dim=0)

    #3
    pose_c2w_i = torch.inverse(pose_w2c_i)
    pts_world = pose_c2w_i @ pts_cam_i

    consistency_count = torch.zeros_like(z, dtype=torch.int32)

    #4
    for view_j in neighbor_views:
        depth_j = view_j['depth'].flatten()
        pose_w2c_j = view_j['pose_w2c']
        K_j = view_j['K']

        pts_cam_j = pose_w2c_j @ pts_world
        z_j_proj = pts_cam_j[2, :]

        x_j_proj = pts_cam_j[0, :] * K_j[0, 0] / z_j_proj + K_j[0, 2]
        y_j_proj = pts_cam_j[1, :] * K_j[1, 1] / z_j_proj + K_j[1, 2]

        u_j_proj = torch.round(x_j_proj).long()
        v_j_proj = torch.round(y_j_proj).long()

        valid_proj_mask = (u_j_proj >= 0) & (u_j_proj < W) & (v_j_proj >= 0) & (v_j_proj < H) & (z_j_proj > 0)

        depth_j_actual = torch.zeros_like(z_j_proj)
        valid_indices = valid_proj_mask.nonzero(as_tuple=True)[0]
        depth_j_actual[valid_indices] = depth_j[v_j_proj[valid_indices] * W + u_j_proj[valid_indices]]

        #5
        depth_diff = torch.abs(z_j_proj - depth_j_actual)
        is_consistent = (depth_diff < (depth_threshold_ratio * depth_j_actual)) & (depth_j_actual > 0)

        consistency_count += (valid_proj_mask & is_consistent).int()
    # 6
    final_mask = (consistency_count >= min_consistent_views) & valid_mask_i
    final_mask = final_mask.view(H, W).float()

    return final_mask

if __name__ == "__main__":
    from scene.dataset_readers import readColmapSceneInfo

    path = "/2TB/dongjing/seasplat/dataset5-28/D3"
    depth_dir =  os.path.join(path, "depths_prior")
    mask_dir = os.path.join(path, "masks")
    os.makedirs(mask_dir, exist_ok=True)

    cams = readColmapSceneInfo(path, "images_wb", eval=False).train_cameras
    views = []

    for c in cams:
        #d_name = c.image_name.replace(".png", ".png")
        base_name = os.path.splitext(c.image_name)[0]
        d_name = base_name + ".png"
        d_img = cv2.imread(os.path.join(depth_dir, d_name), -1)
        if d_img is None: continue
        if len(d_img.shape) == 3:
            d_img = d_img[:, :, 0]

        depth_t = torch.from_numpy(d_img.astype(np.float32)).cuda()
        pose = torch.eye(4).cuda()
        pose[:3, :3] = torch.tensor(c.R).float().transpose(0, 1).cuda()
        pose[:3, 3] = torch.tensor(c.T).float().cuda()

        W, H = c.width, c.height
        fx = 0.5 * W / np.tan(0.5 * c.FovX)
        fy = 0.5 * H / np.tan(0.5 * c.FovY)
        K = torch.tensor([[fx, 0, W/2], [0, fy, H/2], [0, 0, 1]]).float().cuda()

        views.append({'name': d_name, 'depth': depth_t, 'pose_w2c': pose, 'K': K})

    for i, v in enumerate(views):
        neighbors = [views[j] for j in range(max(0, i-2), min(len(views), i+3)) if j != i]
        if len(neighbors) > 0:
            mask = compute_cross_view_mask(v['depth'], v['pose_w2c'], v['K'], neighbors)
            cv2.imwrite(os.path.join(mask_dir, v['name']), (mask.cpu().numpy()*255).astype(np.uint8))

    print("All masks saved!")