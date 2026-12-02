# SeaSplat: Representing Underwater Scenes with 3D Gaussian Splatting and a Physically Grounded Image Formation Model
Daniel Yang, John J. Leonard, Yogesh Girdhar

## Abstract
We introduce SeaSplat, a method to enable real-time rendering of underwater scenes leveraging recent advances in 3D radiance fields. Underwater scenes are challenging visual environments, as rendering through a medium such as water introduces both range and color dependent effects on image capture. We constrain 3D Gaussian Splatting (3DGS), a recent advance in radiance fields enabling rapid training and real-time rendering of full 3D scenes, with a physically grounded underwater image formation model. Applying SeaSplat to the real-world scenes from SeaThru-NeRF dataset, a scene collected by an underwater vehicle in the US Virgin Islands, and simulation-degraded real-world scenes, not only do we see increased quantitative performance on rendering novel viewpoints from the scene with the medium present, but are also able to recover the underlying true color of the scene and restore renders to be without the presence of the intervening medium. We show that the underwater image formation helps learn scene structure, with better depth maps, as well as show that our improvements maintain the significant computational improvements afforded by leveraging a 3D Gaussian representation.

## Setup
The below presumes Ubuntu 22.04 with CUDA 12.2 installed but other versions of CUDA should be ok (the Docker container used is CUDA 11.8)

```
# clone the repo
git clone git@github.com:dxyang/seasplat.git --recursive

# create a virtual environment
conda create --name seasplat_py310 -y python=3.10
conda activate seasplat_py310

# install pytorch (system dependent)
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121

# standard pip dependencies
pip install -r requirements.txt

# install submodule dependencies
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
```

Alternatively, the `Dockerfile` specifies a Docker container

```
docker build --tag seasplat --build-arg USER_ID=$(id -u) -f Dockerfile .

docker run \
-u $(id -u) \
--gpus '"device=0"' \
-v ~/.cache/:/home/user/.cache/ \
-v ~/localdata:/home/user/localdata \
-v ~/localdata/code:/home/user/code \
--rm -it --shm-size=64gb \
seasplat:latest
```

## Data

* [SaltPond dataset](https://drive.google.com/file/d/1gItZkfEFmXZzIRh5b6wXeWD6GappX-QN/view?usp=sharing)
* [SeaThru-NeRF dataset](https://drive.google.com/uc?export=download&id=1RzojBFvBWjUUhuJb95xJPSNP3nJwZWaT) from [https://sea-thru-nerf.github.io/](https://sea-thru-nerf.github.io/)

## Train a model
The codebase is built upon the original INRIA Gaussian Splatting [implementation](https://github.com/graphdeco-inria/gaussian-splatting). `DATASET_PATH` is expected to contain a directory of `images` (undistorted images) and `sparse/0` (typical COLMAP outputs). Additinoal arguments can be modified as defined in `arguments/__init__.py`.

```
python train.py \
-s DATASET_PATH \
--exp EXPERIMENT_NAME \
--do_seathru --seathru_from_iter 10000
```

## Bibtex
```
@article{yang2024seasplat,
  author    = {Yang, Daniel and Leonard, John J. and Girdhar, Yogesh},
  title     = {SeaSplat: Representing Underwater Scenes with 3D Gaussian Splatting and a Physically Grounded Image Formation Model},
  journal   = {arxiv},
  year      = {2024},
}
```

## Depth Pro 2 depth priors

Use a separate Python 3.11+ environment for Apple's Depth Pro 2
(PyTorch 2.7+). Keep the existing training environment for COLMAP alignment
and training. Install the reviewed upstream version in the inference environment:

```bash
python -m pip install 'git+https://github.com/apple-aiml-research/ml-depth-pro-2.git@aa389cbb0b74341664ed663a0966c859905cd6c0'
```

From the repository root, set `DATASET` to the undistorted scene root with
`images/` and `sparse/0/`. The first run downloads the Apple model weights.

```bash
export DATASET='/2TB/water-splatting.3/underwater dataset/coral_undistorted'
python precompute_depth_pro2.py --scene "$DATASET"
```

The script writes float32 inverse-depth tensors to `depths_pro2/`. It processes
the COLMAP images independently. Switch back to the training environment:

```bash
conda activate seasplat_py310
python align_depth_priors.py --scene "$DATASET" --prior-dir depths_pro2 --output-dir depths_aligned_pro2 --eval
ALIGNED_DEPTH_DIR=depths_aligned_pro2 bash train_physical_50k.sh
```

The alignment retains the project's held-out COLMAP checks. Inspect
`depths_aligned_pro2/alignment_report.json` for the enabled views before training.
For other training launchers, pass `--aligned_depth_dir depths_aligned_pro2` to
`train.py`. Match the alignment's eval setting and `--rescale-units` to the
training split and scale. The existing `masks_aligned/` inputs are still needed
when the training launcher enables multiview masks.
