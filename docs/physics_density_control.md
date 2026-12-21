# Optional physical attenuation and depth reliability guided density control

This experiment builds on the existing Depth Pro 2 integration. The original
training script, precomputation/alignment scripts, physical rendering, losses
(default training configuration), and clone/split/prune operations are retained.
The density flag is off by default.

## Mechanism

After the existing physical model has finished its initialization, and inside the
original densification window, project each visible Gaussian centre using the
renderer matrices. Sample the existing direct-light RGB transmission map at its
pixel; the attenuation severity is `A = 1 - mean(T_rgb)`. This is a local
surface proxy, not a per-Gaussian physical transmission or a new PGM renderer.

Use raw camera z and aligned depth in the same COLMAP scale:
`C = M * exp(-abs(z-D)/(D+eps)/sigma)`. Reject low confidence and invalid
samples. The camera-space depth rendered prior to normalization is used for
a separate alpha and surface-depth agreement check; the background term is
removed before dividing by alpha. The check reduces (but does not eliminate)
occlusion ambiguity.

The density score is the existing average of per-view screen-space gradient
magnitudes, with each valid observation multiplied by
`clamp(1 + lambda * ramp * A * C, 1, max_weight)`. The denominator still counts
visible observations. Invalid samples get weight 1. No backward gradient
or model parameters are changed. The existing fixed pruning rules and opacity
prior remain in place. The accumulator layout, clone/split resets and checkpoint
format are unchanged. Use fresh runs for comparisons.

The new `--aligned_mask_dir` lets a depth directory be paired with its
corresponding support mask. Default mask and depth names are unchanged.
The existing depth-gradient loss is independent of the depth-weighted
photometric L1 option; the default training loss is unchanged.

## Run

From the repository root, in the existing CUDA training environment:

```bash
python -m unittest discover -s tests -p 'test_physics_density_control.py'
export DATASET=/path/to/scene
# Replace these with the actual matching folder names relative to DATASET.
export ALIGNED_DEPTH_DIR=depths_aligned
export ALIGNED_MASK_DIR=masks_aligned
GPU=0 MODE=baseline bash train_physics_density.sh --port 6010
GPU=0 MODE=joint bash train_physics_density.sh --port 6011
```

Use the same aligned prior/mask pair, scene, seed, iterations and evaluation
split for both runs. The launcher does not regenerate data and does not
overwrite an existing run. Ensure the selected mask was generated using the
selected aligned depth; the presence of reports alone cannot prove provenance.
The original training command also accepts the new arguments directly.
The optional modes are `baseline` (off), `joint`, `attenuation`,
`reliability`, and `depth` (three normalized depth ranges, UCD-inspired,
not OceanXL's SPSA optimization).

The initial settings are 11000 to 14999 (default physical activation 10000
and densification stop 15000), lambda 0.5, ramp 1000, max weight 1.5, depth
sigma 0.2, confidence minimum 0.3, surface relative tolerance 0.2 and alpha
minimum 0.5. These are experimental settings, not tuned results. The
start and stop must leave an interval after physical initialization.

Check `[physics-density ...]` in the log: surface/reliable/boosted fractions
are relative to visible observations in the current densification interval.
Mean weight includes neutral observations. Compare point counts before/after
each event, final point count, PSNR/SSIM/LPIPS, runtime and CUDA memory to
the baseline. If boosted_fraction remains zero, check depth/mask directory
pairing, camera scale, alpha, and confidence. These diagnostics count
observations rather than distinct points, and the logged point counts include
both growth and pruning. The three-range depth ablation is relative to each
view's normalized rendered depth, not absolute metric range.

Python syntax and CLI option checks can run without CUDA; the tensor unit tests
require PyTorch. End-to-end training and quality comparisons require the
original CUDA extension and dataset.
