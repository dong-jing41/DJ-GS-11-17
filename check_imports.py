import sys
print("Starting import checks...")
try:
    import torch
    print("Successfully imported torch.")
except Exception as e:
    print(f"Failed to import torch: {e}")
    sys.exit(1)

try:
    import torchvision
    print("Successfully imported torchvision.")
except Exception as e:
    print(f"Failed to import torchvision: {e}")
    sys.exit(1)

try:
    from gaussian_renderer import render, render_depth, network_gui
    print("Successfully imported gaussian_renderer.")
except Exception as e:
    print(f"Failed to import gaussian_renderer: {e}")
    sys.exit(1)

try:
    from scene import Scene, GaussianModel
    print("Successfully imported scene.")
except Exception as e:
    print(f"Failed to import scene: {e}")
    sys.exit(1)

try:
    from utils.general_utils import safe_state
    print("Successfully imported utils.general_utils.")
except Exception as e:
    print(f"Failed to import utils.general_utils: {e}")
    sys.exit(1)

try:
    from deepseecolor.models import (
        AttenuateNet,
        AttenuateNetV2,
        AttenuateNetV3,
        BackscatterNet,
        BackscatterNetV2,
    )
    print("Successfully imported deepseecolor.models.")
except Exception as e:
    print(f"Failed to import deepseecolor.models: {e}")
    sys.exit(1)

try:
    from deepseecolor.models_physical import (
        BackscatterNetPhysical,
        AttenuateNetPhysical,
    )
    print("Successfully imported deepseecolor.models_physical.")
except Exception as e:
    print(f"Failed to import deepseecolor.models_physical: {e}")
    sys.exit(1)

try:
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
        mixture_of_laplacians_loss
    )
    print("Successfully imported deepseecolor.losses.")
except Exception as e:
    print(f"Failed to import deepseecolor.losses: {e}")
    sys.exit(1)

try:
    from deepseecolor.depth_losses import SmoothDepthLoss
    print("Successfully imported deepseecolor.depth_losses.")
except Exception as e:
    print(f"Failed to import deepseecolor.depth_losses: {e}")
    sys.exit(1)

try:
    from lpipsPyTorch import lpips
    print("Successfully imported lpipsPyTorch.")
except Exception as e:
    print(f"Failed to import lpipsPyTorch: {e}")
    sys.exit(1)

try:
    from metrics import readImages, read_image
    print("Successfully imported metrics.")
except Exception as e:
    print(f"Failed to import metrics: {e}")
    sys.exit(1)

try:
    from render_uw import estimate_atmospheric_light, render_set
    print("Successfully imported render_uw.")
except Exception as e:
    print(f"Failed to import render_uw: {e}")
    sys.exit(1)

try:
    from utils.sh_utils import SH2RGB
    print("Successfully imported utils.sh_utils.")
except Exception as e:
    print(f"Failed to import utils.sh_utils: {e}")
    sys.exit(1)

print("All initial checks passed.")