import os
import gc
import time
import random
import argparse
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets
from transformers import AutoProcessor, Blip2ForConditionalGeneration
import clip

from utils.utils import CropLongSide, image_caption, generate_canny
from models.test_advanced_network.mask_diffusion import MDTv2
from models.test_advanced_network.mask_diffusion_controlnet import MDTv2_ControlNet
from models.test_advanced_network.diffusion_element_wise import DiffusionGenerator
from models.test_advanced_network.muge_model import Mymodel as muge_model
from inference_one import JSCC_model


class CleanImageListDataset(Dataset):
    def __init__(self, img_paths):
        self.img_paths = img_paths
        self.transform = transforms.Compose([
            CropLongSide(),
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        return self.transform(img)


class PrecomputedConditionDataset(Dataset):
    def __init__(self, img_paths, captions, edges, uncerts):
        self.img_paths = img_paths
        self.captions = captions
        self.edges = edges
        self.uncerts = uncerts
        self.transform = transforms.Compose([
            CropLongSide(),
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        return self.transform(img), self.captions[idx], self.edges[idx], self.uncerts[idx]


def build_disjoint_splits(train_num=3200, val_num=300, seed=2026):
    rng = random.Random(seed)
    tr_dir = './div2k_crops_clean/train'
    va_dir = './div2k_crops_clean/val'
    train_pool = [os.path.join(tr_dir, f) for f in sorted(os.listdir(tr_dir)) if f.endswith('.png')]
    val_pool   = [os.path.join(va_dir, f) for f in sorted(os.listdir(va_dir)) if f.endswith('.png')]
    rng.shuffle(train_pool)
    train_paths = train_pool[:train_num]
    val_paths   = val_pool[:val_num]
    assert all(('coco' not in p.lower()) and ('val2017' not in p.lower()) and ('kodak' not in p.lower()) for p in train_paths + val_paths), "检测到非 DIV2K 数据!"
    return train_paths, val_paths


@torch.no_grad()
def precompute_captions_and_edges(img_paths, device, batch_size=16):
    processor = AutoProcessor.from_pretrained("Salesforce/blip2-opt-2.7b-coco")
    caption_model = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b-coco", torch_dtype=torch.float16
    )
    caption_model.processor = processor
    caption_model.to(device).eval()

    canny_net = muge_model()
    canny_net.load_state_dict(
        torch.load('./checkpoint/muge-epoch-19-checkpoint.pth', map_location=device)['state_dict']
    )
    canny_net.to(device).eval()

    loader = DataLoader(CleanImageListDataset(img_paths), batch_size=batch_size, shuffle=False, num_workers=2)
    captions, edges, uncerts = [], [], []
    t0 = time.time()
    for b_idx, imgs in enumerate(loader):
        imgs = imgs.to(device)
        label_data = image_caption(caption_model, imgs, device)
        batch_caps = list(label_data[0]) if isinstance(label_data, (list, tuple)) and len(label_data) > 0 and isinstance(label_data[0], (list, tuple)) else list(label_data)

        canny_data, canny_uncertainty = generate_canny(imgs, canny_net, device)
        soft_edge = torch.mean(canny_data.to(device), dim=1, keepdim=True).half().cpu()
        soft_uncert = torch.mean(canny_uncertainty.to(device), dim=1, keepdim=True).half().cpu()

        captions.extend(batch_caps)
        for i in range(imgs.size(0)):
            edges.append(soft_edge[i])
            uncerts.append(soft_uncert[i])

        if (b_idx + 1) % 40 == 0 or (b_idx + 1) == len(loader):
            print(f"[Stage 1: BLIP2+Canny] Batch {b_idx+1}/{len(loader)} ({len(captions)}/{len(img_paths)}) | {time.time()-t0:.1f}s")

    del caption_model, processor, canny_net
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage 1 Done] Freed BLIP-2 VRAM. Current allocated: {torch.cuda.memory_allocated(device)/(1024**2):.1f} MB")
    return captions, edges, uncerts


@torch.no_grad()
def collect_trajectories(loader, jscc_model, sem_pipeline, device, desc='train'):
    hyper_parameter = {
        -15: [0.05, 0.35],
        -10: [0.10, 0.25],
        -5:  [0.15, 0.25],
        0:   [0.20, 0.25],
        5:   [0.20, 0.25],
        10:  [0.20, 0.25],
        15:  [0.20, 0.25],
    }
    snr_choices = [-15, -10, -5, 0, 5, 10, 15]
    scaling_factor = 15.45

    records = []
    t0 = time.time()
    for b_idx, (imgs, batch_caps, soft_edge_image, soft_edge_uncertainty) in enumerate(loader):
        imgs = imgs.to(device)
        soft_edge_image = soft_edge_image.to(device, dtype=torch.float32)
        soft_edge_uncertainty = soft_edge_uncertainty.to(device, dtype=torch.float32)
        bsz = imgs.size(0)

        snr_val = random.choice(snr_choices)
        ch_type = 'Rayleigh' if random.random() < 0.5 else 'AWGN'
        use_gt_csi = (random.random() < 0.25)

        jscc_model.snr = snr_val
        jscc_model.channel_type = ch_type
        jscc_model.snr_bias = 0.0
        ctrl_scale, edge_th = hyper_parameter[snr_val]

        latent_dist = jscc_model.vae.encode(imgs * 2 - 1).latent_dist
        z0 = jscc_model.normalize(latent_dist.mean / scaling_factor)
        snr_scale = 10 ** (snr_val / 10.0)
        signal_scale = (snr_scale / (snr_scale + 1.0)) * torch.ones_like(z0[:, 0:1, 0, 0])
        y_norm = jscc_model.normalize(jscc_model.channel(z0))

        if use_gt_csi:
            cur_step = 1.0 - signal_scale.reshape([-1, 1])
            cur_snr = snr_val
        else:
            pred_sig_scale = (jscc_model.snr_prediction_net(y_norm).reshape([-1, 1]) ** 2)
            cur_step = 1.0 - pred_sig_scale
            cur_snr = 10.0 * torch.log10(torch.clamp(1.0 / torch.clamp(cur_step, min=1e-6) - 1.0, min=1e-6))

        alpha_bar_0 = torch.clamp(1.0 - cur_step, min=0.015, max=0.995).reshape(bsz, 1, 1, 1)

        cr = torch.ones(bsz, 1, device=device) * round(0.2 * 64)
        snr_t = torch.ones(bsz, 1, device=device) * cur_snr
        gt_snr_t = torch.ones(bsz, 1, device=device) * snr_val
        thresholded = jscc_model.canny_transmission_net(
            torch.cat([soft_edge_image, soft_edge_uncertainty], dim=1),
            gt_snr=gt_snr_t, snr=snr_t, cr=cr
        ).to(torch.float32)
        snr_threshold = (snr_t <= -5).reshape(-1, 1, 1, 1).expand_as(thresholded).float()
        thresholded = (thresholded * (thresholded > edge_th) * snr_threshold + thresholded * (1.0 - snr_threshold)).float()
        canny_latent = jscc_model.vae.encode((thresholded * 2 - 1).repeat(1, 3, 1, 1))[0].mean / scaling_factor

        semantic_text = list(batch_caps)
        ctrl_weights = [ctrl_scale for _ in range(bsz)] + [0 for _ in range(bsz)]
        neg_prompt = ['distorted, discontinuous, ugly, blurry, low resolution, deformed, bad quality, deformed' for _ in range(bsz)]

        _, denoised_latent = sem_pipeline.generate(
            prompt=semantic_text,
            num_imgs=1,
            class_guidance=4.5,
            cfg_weighting_method='pcs_1.0',
            n_iter=40,
            not_control=ctrl_weights,
            scale_factor=1,
            latent=y_norm,
            negative_prompt=neg_prompt,
            return_latent=True,
            img_channel=16,
            img_size=16,
            alphas_cumprod=sem_pipeline.alphas_cumprod,
            curr_step=cur_step,
            c=canny_latent,
            controlnet=True,
            mask_step=1,
            mask_token=None,
            diffusion_step=50,
            step_style='continuous',
            dc_scale=0.40,
        )
        z_diff = jscc_model.normalize(denoised_latent)

        for i in range(bsz):
            records.append({
                'z0': z0[i].half().cpu(),
                'y_norm': y_norm[i].half().cpu(),
                'z_diff': z_diff[i].half().cpu(),
                'alpha_bar_0': alpha_bar_0[i].half().cpu(),
                'snr_true': float(snr_val),
                'is_rayleigh': 1 if ch_type == 'Rayleigh' else 0,
            })

        if (b_idx + 1) % 30 == 0 or (b_idx + 1) == len(loader):
            print(f"[Stage 2: {desc}] Batch {b_idx+1}/{len(loader)} ({len(records)} samples) | {time.time()-t0:.1f}s")

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_num', type=int, default=2400)
    parser.add_argument('--val_num', type=int, default=240)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--out_dir', type=str, default='./cached_dc_trajectories_div2k')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda:0')
    model_root = './checkpoint'

    train_paths, val_paths = build_disjoint_splits(args.train_num, args.val_num)
    print(f"Prepared disjoint splits -> train: {len(train_paths)}, val: {len(val_paths)}")

    all_paths = val_paths + train_paths
    all_caps, all_edges, all_uncerts = precompute_captions_and_edges(all_paths, device, batch_size=16)

    n_val = len(val_paths)
    val_ds = PrecomputedConditionDataset(val_paths, all_caps[:n_val], all_edges[:n_val], all_uncerts[:n_val])
    train_ds = PrecomputedConditionDataset(train_paths, all_caps[n_val:], all_edges[n_val:], all_uncerts[n_val:])

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    jscc_model = JSCC_model().to(device)
    jscc_model.load_state_dict(torch.load(os.path.join(model_root, 'JSCC_model.pth'), map_location=device))
    jscc_model.eval()

    denoiser = MDTv2(depth=12, hidden_size=512, patch_size=1, num_heads=8)
    denoiser.load_state_dict(torch.load(os.path.join(model_root, 'diffusion_backbone.pth'), map_location=device)['model_ema'])
    denoiser = MDTv2_ControlNet(base_model=denoiser, copy_blocks_num=6, hidden_size=512)
    denoiser.load_state_dict(torch.load(os.path.join(model_root, 'diffusion_controlnet.pth'), map_location=device)['model_ema'])
    denoiser.to(device).eval()

    clip_model, _ = clip.load("ViT-L/14")
    clip_model = clip_model.to(device).eval()

    sem_pipeline = DiffusionGenerator(denoiser, jscc_model.vae, clip_model, device, torch.float32)
    print(f"[Stage 2 Ready] Diffusion VRAM allocated: {torch.cuda.memory_allocated(device)/(1024**2):.1f} MB")

    val_records = collect_trajectories(val_loader, jscc_model, sem_pipeline, device, desc='val')
    torch.save(val_records, os.path.join(args.out_dir, 'val_trajectories.pt'))

    train_records = collect_trajectories(train_loader, jscc_model, sem_pipeline, device, desc='train')
    torch.save(train_records, os.path.join(args.out_dir, 'train_trajectories.pt'))
    print("All diffusion trajectories cached successfully!")


if __name__ == '__main__':
    main()
