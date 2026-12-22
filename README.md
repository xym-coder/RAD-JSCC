# RAD-JSCC

Code release for **RAD-JSCC: Robust and Accelerated Diffusion Joint Source-Channel Coding for Wireless Image Transmission over Pilot-Free Blind Channels**.

## Environment
- PyTorch 2.1.0, CUDA 11.8
- Install packages via `pip install -r requirements.txt` (plus CLIP: `pip install git+https://github.com/openai/CLIP.git`)

## Checkpoints
Pretrained backbone checkpoints (`JSCC_model.pth`, `diffusion_backbone.pth`, `diffusion_controlnet.pth`) follow SGD-JSCC and should be placed in `./checkpoint/`. Place `muge-epoch-19-checkpoint.pth` (for offline trajectory generation) and the trained LRC checkpoint (`zero_latent_refiner_div2k_clean.pth`) in `./checkpoint/` as well.

## Usage
- Offline trajectory collection (DIV2K): `python cache_diffusion_trajectories_div2k.py`
- LRC training: `python train_zero_refiner.py`
- Evaluation (COCO5000 / Kodak): `python eval_aligned_full.py`
