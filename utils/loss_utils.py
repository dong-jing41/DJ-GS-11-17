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

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
import torch.fft

def depth_weighted_l1_loss(network_output, gt, depth_detached):
    delta = network_output - gt
    depth_weighted_delta = torch.mul(depth_detached, delta)
    return torch.abs((depth_weighted_delta)).mean()
#===========================================================
# def turbidity_weighted_l1_loss(network_output, gt, depth, lambda_turbid=0.5):
#     depth_norm = depth / (depth.max() + 1e-8)
#     turbidity_weight = 1.0 / (1.0 + lambda_turbid * depth_norm)
#     delta = torch.abs(network_output - gt)
#     weighted_loss = (turbidity_weight * delta).mean()
#     return weighted_loss
#============================================================

def depth_weighted_l2_loss(network_output, gt, depth_detached):
    delta = network_output - gt
    depth_weighted_delta = torch.mul(depth_detached, delta)
    return (depth_weighted_delta ** 2).mean()

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

#=====================================================================
#9.3
def mask_weighted_l1_loss(network_output, gt, mask):
    delta = torch.abs(network_output - gt)
    weighted_delta = delta * mask

    return weighted_delta.sum() / (mask.sum() + 1e-8)

# def depth_gradient_loss(network_output, gt, mask=None):
#     diff_out_x = network_output[..., 1:] - network_output[..., :-1]
#     diff_gt_x = gt[..., 1:] - gt[..., :-1]
#     grad_loss_x = torch.abs(diff_out_x - diff_gt_x)

#     diff_out_y = network_output[..., 1:, :] - network_output[..., :-1, :]
#     diff_gt_y = gt[..., 1:, :] - gt[..., :-1, :]
#     grad_loss_y = torch.abs(diff_out_y - diff_gt_y)

#     if mask is not None:
#         mask_x = mask[..., 1:]
#         mask_y = mask[..., 1:, :]

#         loss_x = (grad_loss_x * mask_x).sum() / (mask_x.sum() + 1e-8)
#         loss_y = (grad_loss_y * mask_y).sum() / (mask_y.sum() + 1e-8)
#         return loss_x + loss_y
#     else:
#         return grad_los_x.mean() + grad_loss_y.mean()
def depth_gradient_loss(network_output, gt, mask=None):
    diff_out_x = network_output[..., 1:] - network_output[..., :-1]
    diff_gt_x = gt[..., 1:] - gt[..., :-1]
    grad_loss_x = torch.abs(diff_out_x - diff_gt_x)

    diff_out_y = network_output[..., 1:, :] - network_output[..., :-1, :]
    diff_gt_y = gt[..., 1:, :] - gt[..., :-1, :]
    grad_loss_y = torch.abs(diff_out_y - diff_gt_y)

    if mask is None:
        return grad_loss_x.mean() + grad_loss_y.mean()

    # Both endpoints must have valid supervision.
    mask_x = mask[..., 1:] * mask[..., :-1]
    mask_y = mask[..., 1:, :] * mask[..., :-1, :]

    loss_x = (
        (grad_loss_x * mask_x).sum()
        / (mask_x.sum() + 1e-8)
    )
    loss_y = (
        (grad_loss_y * mask_y).sum()
        / (mask_y.sum() + 1e-8)
    )

    return loss_x + loss_y
#=====================================================================
def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)
#==================================================================================
def fourier_consistency_loss(J_restored, gt_image, backscatter=None, cutoff_freq=0.15):
    _, _, H, W = gt_image.shape
    fft_gt = torch.fft.fftshift(torch.fft.fft2(gt_image))
    fft_J = torch.fft.fftshift(torch.fft.fft2(J_restored))

    amp_gt = torch.abs(fft_gt)
    amp_J = torch.abs(fft_J)

    Y, X = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    center_y, center_x = H // 2, W // 2
    dist_from_center = torch.sqrt((Y - center_y)**2 + (X - center_x)**2)
    max_dist = min(H, W) // 2

    mask_low = (dist_from_center <= cutof_freq * max_dist).float().to(gt_image.device)
    mask_high = 1.0 - mask_low
    loss_high = torch.mean(torch.abs((amp_J * mask_high) - (amp_gt * mask_high)))
    loss_total = loss_high

    if backscatter is not None:
        fft_bs = torch.fft.fftshift(torch.fft.fft2(backscatter))
        amp_bs = torch.abs(fft_bs)
        loss_bs_high = torch.mean(amp_bs * mask_high)
        loss_total = loss_total + 0.1 * loss_bs_high

    return loss_total
# ==============================================================================================
# def total_variation_loss(img):
#     tv_x = torch.abs(img[:, :, 1:] - img[:, :, :-1]).mean()
#     tv_y = torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]).mean()
#     return tv_x + tv_y

# def contrast(img):
#     return img.std(dim=[2, 3]).mean()

# def turbidity_perceptual_loss(J_restored, depth, lambda_weight=0.3):
#     depth_norm = depth / (depth.max() + 1e-8)
#     clarity_weight = 1.0 - depth_norm

#     tv_loss = total_variation_loss(J_restored) * clarity_weight.mean()
#     contrast_loss = -contrast(J_restored) * (1 - clarity_weight.mean() * 0.5)
#     return tv_loss + 0.1 * contrast_loss

# def multi_scale_ssim_loss(img1, img2, window_size=11):
#     ssim_base = ssim(img1, img2, window_size)

#     if img1.size(-1) >= 32 and img1.size(-2) >= 32:
#         img1_down2 = F.avg_pool2d(img1, kernel_size=2, stride=2)
#         img2_down2 = F.avg_pool2d(img2, kernel_size=2, stride=2)
#         ssim_down2 = ssim(img1_down2, img2_down2, window_size)
#     else:
#         ssim_down2 = 0.0
#     if img1.size(-1) >= 64 and img1.size(-2) >= 64:
#         img1_down4 = F.avg_pool2d(img1, kernel_size=4, stride=4)
#         img2_down4 = F.avg_pool2d(img2, kernel_size=4, stride=4)
#         ssim_down4 = ssim(img1_down4, img2_down4, window_size)
#     else:
#         ssim_down4 = 0.0

#     return 0.5 * ssim_base + 0.3 * ssim_down2 + 0.2 * ssim_down4
