import torch
from torch import nn

class PoseAppearance(nn.Module):
    def __init__(self, center, scale):
        super().__init__()

        self.register_buffer(
            "center", center.detach().float().reshape(3)
        )
        self.register_buffer(
            "scale",
            scale.detach().float().reshape(()).clamp_min(1e-6)

        )
        self.pose_net = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )
        self.color_net = nn.Sequential(
            nn.Linear(38, 64),
            nn.ReLU(),
            nn.Linear(64, 6)
        )
        nn.init.zeros_(self.color_net[-1].weight)
        nn.init.zeros_(self.color_net[-1].bias)

    def forward(self, camera, xyz, base_rgb):
        position = (xyz.detach() - self.center) / self.scale

        camera_position = (
            camera.camera_center.detach() - self.center
        ) / self.scale
        rotation = (
            camera.world_view_transform.T[:3, :3]
            .detach().reshape(-1)
        )
        pose = torch.cat(
            [camera_position, rotation]
        ).unsqueeze(0)

        embedding = self.pose_net(pose)
        embedding = embedding.expand(xyz.shape[0],-1)

        inputs = torch.cat(
            [embedding, position, base_rgb.detach()], dim=-1
        )
        output = self.color_net(inputs)
        gain = 1.0 + 0.05 * torch.tanh(output[:, :3])
        shift = 0.01 * torch.tanh(output[:, 3:])
        # gain = 1.0 + 0.05 * output[:, :3]
        # shift = 0.01 * output[:, 3:]

        corrected_rgb = gain * base_rgb + shift
        regularization = (
            (gain - 1.0).square().mean()
            + shift.square().mean()
        )
        return corrected_rgb, regularization
