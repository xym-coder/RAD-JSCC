import os, json, time, random, shutil, argparse
from collections import defaultdict
import numpy as np
from PIL import Image

import torch
from torchvision import transforms, utils as vutils
import clip
from cleanfid import fid as clean_fid

from utils.utils import CropLongSide, merge_image_v2
from utils.loss_function import PSNR, SSIM, LPIPS, CLIP_score
from models.test_advanced_network.autoencoderkl import AutoencoderKL
from models.test_advanced_network.mask_diffusion import MDTv2
from models.test_advanced_network.mask_diffusion_controlnet import MDTv2_ControlNet
from models.test_advanced_network.diffusion_element_wise import DiffusionGenerator
from inference_one import JSCC_model, ZeroInitLatentRefiner

HYPER_PARAM = {
    -15: (0.05, 0.35),
    -10: (0.10, 0.25),
    -5:  (0.15, 0.25),
    0:   (0.20, 0.25),
    5:   (0.20, 0.25),
    10:  (0.20, 0.25),
    15:  (0.20, 0.25),
}
SNR_LIST = [-15, -10, -5, 0, 5, 10, 15]
SCALING_FACTOR = 15.45
NEG_PROMPT_STR = 'distorted, discontinuous, ugly, blurry, low resolution, deformed, bad quality, deformed'

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_clean_fid(rec_dir, ref_dir, device):
    try:
        return float(clean_fid.compute_fid(rec_dir, ref_dir, device=device, num_workers=4, batch_size=64, verbose=False))
    except TypeError:
        return float(clean_fid.compute_fid(rec_dir, ref_dir))

@torch.no_grad()
def run_batched_chunk(
    imgs_cpu, edges_cpu, uncerts_cpu,
    model, sem_pipeline, zero_refiner,
    snr_val, dc_scale, use_zero_refiner, use_adaptive_steps,
    batch_size, device
):
    N = imgs_cpu.size(0)
    ctrl_scale, edge_th = HYPER_PARAM[snr_val]
    model.snr = snr_val

    y_norm_list, cur_step_list, canny_lat_list, steps_list = [], [], [], []
    for s in range(0, N, 32):
        x = imgs_cpu[s:s+32].to(device, dtype=torch.float32)
        se = edges_cpu[s:s+32].to(device, dtype=torch.float32)
        su = uncerts_cpu[s:s+32].to(device, dtype=torch.float32)
        bsz = x.size(0)

        z0 = model.normalize(model.vae.encode(x * 2.0 - 1.0).latent_dist.mean / SCALING_FACTOR)
        z_rx = model.normalize(model.channel(z0))
        power_scalar = torch.sqrt(
            torch.linalg.norm(z_rx.reshape(bsz, -1), ord=2, dim=1) ** 2 / z_rx[0].numel()
        ).reshape(-1, 1, 1, 1)
        y_norm = z_rx / power_scalar

        pred_sig_scale = (model.snr_prediction_net(y_norm).reshape(-1, 1) ** 2)
        cur_step = 1.0 - pred_sig_scale
        cur_snr = 10.0 * torch.log10(torch.clamp(1.0 / torch.clamp(cur_step, min=1e-6) - 1.0, min=1e-6))

        cr = torch.ones(bsz, 1, device=device) * round(0.2 * 64)
        gt_snr = torch.ones(bsz, 1, device=device) * snr_val
        th_out = model.canny_transmission_net(
            torch.cat([se, su], dim=1), gt_snr=gt_snr, snr=cur_snr, cr=cr
        ).float()
        snr_mask = (cur_snr <= -5).reshape(-1, 1, 1, 1).expand_as(th_out).float()
        th_out = (th_out * (th_out > edge_th) * snr_mask + th_out * (1.0 - snr_mask)).float()
        canny_lat = model.vae.encode((th_out * 2.0 - 1.0).repeat(1, 3, 1, 1))[0].mean / SCALING_FACTOR

        if use_adaptive_steps:
            ab0 = torch.clamp(1.0 - cur_step, min=1e-4, max=0.999)
            raw_steps = 5.0 + 20.0 * torch.pow(1.0 - ab0, 0.85)
            m_steps = torch.clamp(torch.round(raw_steps), min=2).long().squeeze(1)
        else:
            m_steps = torch.full((bsz,), int(os.environ.get('FIXED_STEPS', '50')), dtype=torch.long, device=device)

        y_norm_list.append(y_norm.cpu())
        cur_step_list.append(cur_step.cpu())
        canny_lat_list.append(canny_lat.cpu())
        steps_list.append(m_steps.cpu())

    all_y = torch.cat(y_norm_list, dim=0)
    all_cs = torch.cat(cur_step_list, dim=0)
    all_cl = torch.cat(canny_lat_list, dim=0)
    all_steps = torch.cat(steps_list, dim=0)

    buckets = defaultdict(list)
    for idx in range(N):
        buckets[int(all_steps[idx].item())].append(idx)

    rec_out = torch.empty((N, 3, 128, 128), dtype=torch.float32)
    total_nfe = 0.0
    total_diff_ms = 0.0

    for step_val in sorted(buckets.keys()):
        idxs = buckets[step_val]
        for s in range(0, len(idxs), batch_size):
            sub_idx = idxs[s:s+batch_size]
            b = len(sub_idx)
            yb = all_y[sub_idx].to(device)
            csb = all_cs[sub_idx].to(device)
            clb = all_cl[sub_idx].to(device)

            torch.cuda.synchronize()
            t_start = time.perf_counter()
            _, denoised_latent = sem_pipeline.generate(
                prompt=[''] * b,
                num_imgs=1,
                class_guidance=4.5,
                cfg_weighting_method='pcs_1.0',
                n_iter=40,
                not_control=[ctrl_scale] * b + [0] * b,
                scale_factor=1,
                latent=yb,
                negative_prompt=[NEG_PROMPT_STR] * b,
                return_latent=True,
                img_channel=16,
                img_size=16,
                alphas_cumprod=sem_pipeline.alphas_cumprod,
                curr_step=csb,
                c=clb,
                controlnet=True,
                mask_step=1,
                mask_token=None,
                diffusion_step=step_val,
                step_style='continuous',
                dc_scale=dc_scale,
                use_dynamic_cfg=False,
                use_dynamic_ctrl=False,
            )
            z_diff = model.normalize(denoised_latent)
            if use_zero_refiner and zero_refiner is not None:
                ab0_b = torch.clamp(1.0 - csb, min=0.015, max=0.995)
                delta = zero_refiner(z_diff, yb, ab0_b)
                if os.environ.get('LRC_BLIND_GATE', '0') == '1':
                    lam_lrc = torch.clamp(0.35 + 0.65 * (ab0_b / 0.35), min=0.35, max=1.0).view(-1, 1, 1, 1)
                    delta = lam_lrc * delta
                z_final = model.normalize(z_diff + delta)
            else:
                z_final = z_diff
            dec = (model.vae.decode(z_final)[0] + 1.0) / 2.0
            torch.cuda.synchronize()
            total_diff_ms += (time.perf_counter() - t_start) * 1000.0
            total_nfe += float(step_val) * b

            dec_cpu = dec.cpu()
            for loc_i, orig_i in enumerate(sub_idx):
                rec_out[orig_i] = dec_cpu[loc_i]

    return rec_out, total_nfe, total_diff_ms

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['kodak', 'coco5000'], required=True)
    parser.add_argument('--channel', choices=['AWGN', 'Rayleigh'], required=True)
    parser.add_argument('--dc_scale', type=float, default=0.0)
    parser.add_argument('--use_zero_refiner', action='store_true')
    parser.add_argument('--use_adaptive_steps', action='store_true')
    parser.add_argument('--refiner_ckpt', type=str, default='./checkpoint/zero_latent_refiner_div2k_clean.pth')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--out_json', type=str, required=True)
    parser.add_argument('--fid_tmp_dir', type=str, required=True)
    args = parser.parse_args()

    device = torch.device('cuda:0')
    model_root = './checkpoint'
    cond_dir = './cached_eval_conds'

    results = {'config': vars(args), 'snrs': {}}
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json) as f:
                old = json.load(f)
            if isinstance(old, dict) and 'snrs' in old:
                results['snrs'] = old['snrs']
        except Exception:
            pass

    if all(str(s) in results['snrs'] for s in SNR_LIST):
        print(f"[SKIP] 全部 7 档 SNR 已存在于 {args.out_json}", flush=True)
        return

    print(f"[INIT] dataset={args.dataset} | ch={args.channel} | dc={args.dc_scale} | ref={args.use_zero_refiner} | ada={args.use_adaptive_steps} | bs={args.batch_size}", flush=True)

    model = JSCC_model().to(device)
    model.load_state_dict(torch.load(os.path.join(model_root, 'JSCC_model.pth'), map_location=device))
    model.channel_type = args.channel
    model.snr_bias = 0.0
    model.eval()

    zero_refiner = None
    if args.use_zero_refiner:
        ref_ckpt = torch.load(args.refiner_ckpt, map_location=device)
        zero_refiner = ZeroInitLatentRefiner(
            latent_ch=16,
            hidden_dim=ref_ckpt.get('hidden_dim', 128),
            depth=ref_ckpt.get('depth', 3),
        ).to(device)
        zero_refiner.load_state_dict(ref_ckpt['refiner'], strict=True)
        zero_refiner.eval()
        print(f"[INIT] Loaded clean ZeroRefiner: {args.refiner_ckpt} (epoch={ref_ckpt.get('epoch')})", flush=True)

    denoiser = MDTv2(depth=12, hidden_size=512, patch_size=1, num_heads=8)
    denoiser.load_state_dict(torch.load(os.path.join(model_root, 'diffusion_backbone.pth'), map_location=device)['model_ema'])
    denoiser = MDTv2_ControlNet(base_model=denoiser, copy_blocks_num=6, hidden_size=512)
    denoiser.load_state_dict(torch.load(os.path.join(model_root, 'diffusion_controlnet.pth'), map_location=device)['model_ema'])
    denoiser.to(device).eval()

    clip_model, _ = clip.load("ViT-L/14", device="cpu")
    clip_model.eval()

    ddconfig = {'double_z': True, 'z_channels': 16, 'resolution': 128, 'in_channels': 3, 'out_ch': 3,
                'ch': 128, 'ch_mult': [1, 2, 4, 4], 'num_res_blocks': 2, 'attn_resolutions': [], 'dropout': 0.0}
    vae = AutoencoderKL(ddconfig, 16)
    vae.load_state_dict(model.vae.state_dict(), False)
    vae.to(device).eval()
    sem_pipeline = DiffusionGenerator(denoiser, vae, clip_model, device, torch.float32)

    crit_lpips = LPIPS()
    crit_psnr = PSNR()
    crit_ssim = SSIM()
    crit_clip = CLIP_score()

    if args.dataset == 'kodak':
        kodak_items = torch.load(os.path.join(cond_dir, 'kodak_full_conds.pt'), map_location='cpu')
        ref_fid_dir = os.path.join(cond_dir, 'fid_ref_kodak_patches')
        all_patches = torch.cat([it['patches'] for it in kodak_items], dim=0)
        all_edges   = torch.cat([it['edges'] for it in kodak_items], dim=0)
        all_uncerts = torch.cat([it['uncerts'] for it in kodak_items], dim=0)
    else:
        coco_pack = torch.load(os.path.join(cond_dir, 'coco5000_conds.pt'), map_location='cpu')
        ref_fid_dir = os.path.join(cond_dir, 'fid_ref_coco5000')
        tf_coco = transforms.Compose([CropLongSide(), transforms.Resize((128, 128)), transforms.ToTensor()])
        coco_img_dir = coco_pack['img_dir']
        coco_names = coco_pack['names']
        coco_caps = coco_pack['captions']
        coco_edges = coco_pack['edges']
        coco_uncerts = coco_pack['uncerts']
        N_coco = len(coco_names)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    os.makedirs(args.fid_tmp_dir, exist_ok=True)

    for snr_idx, snr_val in enumerate(SNR_LIST):
        if str(snr_val) in results['snrs']:
            print(f"[RESUME] 跳过已完成 SNR={snr_val} dB", flush=True)
            continue

        t_snr = time.time()
        set_seed(202600 + snr_idx)
        rec_dir = os.path.join(args.fid_tmp_dir, f'rec_snr_{snr_val}')
        if os.path.exists(rec_dir):
            shutil.rmtree(rec_dir)
        os.makedirs(rec_dir, exist_ok=True)

        if args.dataset == 'kodak':
            rec_patches, tot_nfe, tot_ms = run_batched_chunk(
                all_patches, all_edges, all_uncerts,
                model, sem_pipeline, zero_refiner,
                snr_val, args.dc_scale, args.use_zero_refiner, args.use_adaptive_steps,
                args.batch_size, device
            )
            for k in range(rec_patches.size(0)):
                vutils.save_image(rec_patches[k].clamp(0.0, 1.0), os.path.join(rec_dir, f'{k:05d}.png'))

            full_lpips, full_psnr, full_ssim, full_clip = [], [], [], []
            patch_lpips, patch_psnr, patch_ssim, patch_clip = [], [], [], []
            offset = 0
            with torch.no_grad():
                for it in kodak_items:
                    K = it['patches'].size(0)
                    p_ori = it['patches'].to(device)
                    p_rec = rec_patches[offset:offset+K].to(device)
                    offset += K

                    o_full = it['orig'].unsqueeze(0).to(device)
                    r_full = merge_image_v2(p_rec, it['meta'])
                    full_lpips.append(crit_lpips(o_full, r_full).item())
                    full_psnr.append(crit_psnr(o_full, r_full).item())
                    full_ssim.append(crit_ssim(o_full, r_full).item())
                    full_clip.append(crit_clip(r_full, [[it['full_cap']]]).item())

                    for j in range(K):
                        patch_lpips.append(crit_lpips(p_ori[j:j+1], p_rec[j:j+1]).item())
                        patch_psnr.append(crit_psnr(p_ori[j:j+1], p_rec[j:j+1]).item())
                        patch_ssim.append(crit_ssim(p_ori[j:j+1], p_rec[j:j+1]).item())
                        patch_clip.append(crit_clip(p_rec[j:j+1], [[it['patch_caps'][j]]]).item())

            fid_val = compute_clean_fid(rec_dir, ref_fid_dir, device)
            shutil.rmtree(rec_dir, ignore_errors=True)
            rec_entry = {
                'LPIPS': float(np.mean(full_lpips)),
                'PSNR':  float(np.mean(full_psnr)),
                'SSIM':  float(np.mean(full_ssim)),
                'CLIP':  float(np.mean(full_clip)),
                'FID':   fid_val,
                'patch_LPIPS': float(np.mean(patch_lpips)),
                'patch_PSNR':  float(np.mean(patch_psnr)),
                'patch_SSIM':  float(np.mean(patch_ssim)),
                'patch_CLIP':  float(np.mean(patch_clip)),
                'Avg_NFE': float(tot_nfe / all_patches.size(0)),
                'Latency_ms_per_patch': float(tot_ms / all_patches.size(0)),
            }
        else:
            chunk_sz = 500
            lpips_list, psnr_list, ssim_list, clip_list = [], [], [], []
            tot_nfe, tot_ms = 0.0, 0.0
            for c_start in range(0, N_coco, chunk_sz):
                c_end = min(c_start + chunk_sz, N_coco)
                imgs_c = torch.stack([
                    tf_coco(Image.open(os.path.join(coco_img_dir, coco_names[idx])).convert('RGB'))
                    for idx in range(c_start, c_end)
                ], dim=0)
                rec_c, nfe_c, ms_c = run_batched_chunk(
                    imgs_c, coco_edges[c_start:c_end], coco_uncerts[c_start:c_end],
                    model, sem_pipeline, zero_refiner,
                    snr_val, args.dc_scale, args.use_zero_refiner, args.use_adaptive_steps,
                    args.batch_size, device
                )
                tot_nfe += nfe_c
                tot_ms += ms_c

                with torch.no_grad():
                    imgs_dev = imgs_c.to(device)
                    rec_dev = rec_c.to(device)
                    for k in range(c_end - c_start):
                        g_idx = c_start + k
                        vutils.save_image(rec_c[k].clamp(0.0, 1.0), os.path.join(rec_dir, f'{g_idx:05d}.png'))
                        o1 = imgs_dev[k:k+1]
                        r1 = rec_dev[k:k+1]
                        lpips_list.append(crit_lpips(o1, r1).item())
                        psnr_list.append(crit_psnr(o1, r1).item())
                        ssim_list.append(crit_ssim(o1, r1).item())
                        clip_list.append(crit_clip(r1, [[coco_caps[g_idx]]]).item())

            fid_val = compute_clean_fid(rec_dir, ref_fid_dir, device)
            shutil.rmtree(rec_dir, ignore_errors=True)
            rec_entry = {
                'LPIPS': float(np.mean(lpips_list)),
                'PSNR':  float(np.mean(psnr_list)),
                'SSIM':  float(np.mean(ssim_list)),
                'CLIP':  float(np.mean(clip_list)),
                'FID':   fid_val,
                'Avg_NFE': float(tot_nfe / N_coco),
                'Latency_ms_per_img': float(tot_ms / N_coco),
            }

        results['snrs'][str(snr_val)] = rec_entry
        tmp_j = args.out_json + '.tmp'
        with open(tmp_j, 'w') as f:
            json.dump(results, f, indent=2)
        os.replace(tmp_j, args.out_json)
        print(
            f"[SNR={snr_val:>3d}dB] PSNR={rec_entry['PSNR']:.2f} | SSIM={rec_entry['SSIM']:.3f} | "
            f"LPIPS={rec_entry['LPIPS']:.3f} | CLIP={rec_entry['CLIP']:.2f} | FID={rec_entry['FID']:.2f} | "
            f"NFE={rec_entry['Avg_NFE']:.2f} | {time.time()-t_snr:.1f}s",
            flush=True
        )

    shutil.rmtree(args.fid_tmp_dir, ignore_errors=True)
    print(f"[DONE] 全部 7 档完成 -> {args.out_json}", flush=True)

if __name__ == '__main__':
    main()
