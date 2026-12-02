# Physical Underwater Image Formation Model (TPAMI 2025)

## Overview

This implementation integrates the physics-based underwater image formation model from the TPAMI 2025 paper "A Novel Image Formation Model for Descattering" into the SeaSplat framework.

## Key Features

1. **Physical Backscatter Model** (`BackscatterNetPhysical`):
   - Implements Fournier-Forand phase function for accurate scattering modeling
   - Pixel-wise scattering angle computation based on light source position
   - Learnable parameters: Bs (backscatter strength), beta (attenuation), θZ (zenith angle), θA (azimuth angle), f (focal length), μ (Junge slope), n (refraction index)

2. **Physical Attenuation Model** (`AttenuateNetPhysical`):
   - Optical path length computation considering perspective effects
   - Learnable parameters: β_D (attenuation coefficient), Yu (distance to water surface), θZ, f

3. **White Balance Loss** (`WhiteBalanceLoss`):
   - Encourages balanced channel ratios in high-intensity regions
   - Based on photonEQ calculation from MATLAB implementation
   - Automatically applied when using physical model

## Usage

### Training with Physical Model

To train with the physical model, add the `--use_physical_model` flag:

```bash
python train.py \
    --source_path <path_to_dataset> \
    --model_path <output_path> \
    --do_seathru \
    --use_physical_model \
    --seathru_from_iter 1000
```

### Additional Parameters

You can customize the white balance loss:

```bash
python train.py \
    --source_path <path_to_dataset> \
    --model_path <output_path> \
    --do_seathru \
    --use_physical_model \
    --use_wb_loss \
    --wb_loss_lambda 0.1 \
    --seathru_from_iter 1000
```

Default parameters:
- `use_physical_model`: False (use learned conv models)
- `use_wb_loss`: True (when physical model is enabled)
- `wb_loss_lambda`: 0.1

### Camera Parameters

The physical model uses the following default camera parameters (can be modified in `train.py` lines 86-92):

```python
focal_length = 100.0     # mm, learnable during training
theta_Z = 40.0          # degrees, light zenith angle, learnable
theta_A = 180.0         # degrees, light azimuth angle, learnable
Yu = 4000.0             # mm, distance to water surface, learnable
miu = 3.7               # Junge slope parameter (3-5), learnable
n = 1.34                # Refraction index (1.33-1.47 for water), learnable
ccd_pixel_size = 0.0045 # mm per pixel, fixed
```

All physical parameters are **learnable** and will be optimized during training via gradient descent.

## File Structure

- `deepseecolor/models_physical.py`: Physical backscatter and attenuation models
- `deepseecolor/losses.py`: White balance loss (added)
- `train.py`: Modified training script with physical model integration
- `arguments/__init__.py`: Command-line arguments for physical model

## Differences from Original SeaSplat

| Component | Original SeaSplat | Physical Model |
|-----------|------------------|----------------|
| Backscatter | Learned convolution (BackscatterNetV2) | Physics-based with FF phase function |
| Attenuation | Learned convolution (AttenuateNetV3) | Optical path computation |
| Scattering | Uniform (depth-dependent only) | Non-uniform (pixel-wise angles) |
| Parameters | Conv weights | Physical parameters (θZ, θA, f, μ, n, Bs, β) |
| White Balance | Gray world prior | Peak-based photonEQ calculation |

## Implementation Details

### Backscatter Formula

```
I_b(x,y) = Bs · f · P(ψ) · η · (1 - exp(-β·z·feta/f)) / feta
```

Where:
- `P(ψ)`: Fournier-Forand phase function
- `η = sqrt(xn² + yn² + f²) / f`: Perspective factor
- `feta = f·η - yn·sec(θZ)`: Path correction
- `ψ`: Scattering angle (pixel-dependent)

### Attenuation Formula

```
attenuation_map = exp(-β_D · othz)
othz = (Yu - yn/f·z) · sec(θZ) + z·η
```

### White Balance

The white balance loss finds high-intensity pixels (top 3rd percentile) and encourages their channel ratios to be balanced ([1, 1, 1] relative to green channel).

## Notes

1. **Training Time**: Physical model may be slightly slower than learned convolutions due to per-pixel computations
2. **Memory**: Physical model has fewer parameters but requires more intermediate tensors
3. **Convergence**: Physical model typically converges faster due to physically meaningful parameters
4. **Interpretability**: All learned parameters have physical meaning and can be analyzed

## Troubleshooting

### Issue: NaN losses during training
**Solution**: Reduce learning rate for BS/AT models (`--bs_at_lr 1e-3`)

### Issue: White balance loss too large
**Solution**: Reduce wb_loss_lambda (`--wb_loss_lambda 0.01`)

### Issue: Physical parameters not updating
**Solution**: Ensure `seathru_from_iter` is set appropriately (`--seathru_from_iter 1000`)

## References

1. TPAMI 2025: "A Novel Image Formation Model for Descattering"
2. Original SeaSplat: https://github.com/seasplat/seasplat
3. Fournier-Forand phase function: Fournier & Forand, "Analytic phase function for ocean water", 1994
