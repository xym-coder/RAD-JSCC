import os
import time
import math
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import lpips

from models.test_advanced_network.autoencoderkl import AutoencoderKL
from models.zero_latent_refiner import ZeroInitLatentRefiner


def latent_normalize(x):
    bsz, c, h, w = x.shape
    x_flat = x.reshape(bsz, -1)
    x_norm = F.normalize(x_flat, p=2, dim=1) * math.sqrt(x_flat.shape[1])
    return x_norm.reshape(bsz, c, h, w)


class CachedTrajectoryDataset(Dataset):
    def __init__(self, pt_path):
        self.records = torch.load(pt_path, map_location='cpu')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        return (
            rec['z0'].float(),
            rec['y_norm'].float(),
            rec['z_diff'].float(),
            rec['alpha_bar_0'].float(),
            float(rec['snr_true']),
            int(rec['is_rayleigh']),
        )


@torch.no_grad()
def evaluate(refiner, vae, lpips_fn, val_loader, device):
    refiner.eval()
    tot_z_mse, tot_psnr, tot_lpips = 0.0, 0.0, 0.0
    low_psnr, high_psnr = [], []
    n_samples = 0

    for z0, y_norm, z_diff, ab, snr_true, _ in val_loader:
        z0 = z0.to(device)
        y_norm = y_norm.to(device)
        z_diff = z_diff.to(device)
        ab = ab.to(device)

        delta_z = refiner(z_diff, y_norm, ab)
        z_ref = latent_normalize(z_diff + delta_z)

        x_gt = torch.clamp((vae.decode(z0)[0] + 1.0) * 0.5, 0.0, 1.0)
        x_pred = torch.clamp((vae.decode(z_ref)[0] + 1.0) * 0.5, 0.0, 1.0)

        z_mse = F.mse_loss(z_ref, z0, reduction='none').mean(dim=[1, 2, 3])
        pix_mse = torch.mean((x_pred - x_gt) ** 2, dim=[1, 2, 3]).clamp(min=1e-10)
        psnr = 10.0 * torch.log10(1.0 / pix_mse)
        lp = lpips_fn(x_pred * 2.0 - 1.0, x_gt * 2.0 - 1.0).reshape(-1)

        bsz = z0.size(0)
        tot_z_mse += z_mse.sum().item()
        tot_psnr += psnr.sum().item()
        tot_lpips += lp.sum().item()
        n_samples += bsz

        for i in range(bsz):
            if snr_true[i].item() <= 0.0:
                low_psnr.append(psnr[i].item())
            else:
                high_psnr.append(psnr[i].item())

    avg_z_mse = tot_z_mse / n_samples
    avg_psnr = tot_psnr / n_samples
    avg_lpips = tot_lpips / n_samples
    avg_low = sum(low_psnr) / max(1, len(low_psnr))
    avg_high = sum(high_psnr) / max(1, len(high_psnr))
    score = avg_psnr - 15.0 * avg_lpips
    return avg_z_mse, avg_psnr, avg_lpips, avg_low, avg_high, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='./cached_dc_trajectories_div2k')
    parser.add_argument('--save_dir', type=str, default='./checkpoint')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--depth', type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda:0')

    train_ds = CachedTrajectoryDataset(os.path.join(args.data_dir, 'train_trajectories.pt'))
    val_ds = CachedTrajectoryDataset(os.path.join(args.data_dir, 'val_trajectories.pt'))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    print(f"Loaded trajectories -> train: {len(train_ds)}, val: {len(val_ds)}")

    # 加载冻结的 VAE Decoder
    ddconfig = {'double_z': True, 'z_channels': 16, 'resolution': 128, 'in_channels': 3, 'out_ch': 3, 'ch': 128,
                'ch_mult': [1, 2, 4, 4], 'num_res_blocks': 2, 'attn_resolutions': [], 'dropout': 0.0}
    vae = AutoencoderKL(ddconfig, 16).to(device)
    ckpt = torch.load(os.path.join(args.save_dir, 'JSCC_model.pth'), map_location=device)
    vae_sd = {k.replace('vae.', '', 1): v for k, v in ckpt.items() if k.startswith('vae.')}
    vae.load_state_dict(vae_sd, strict=True)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    # 加载冻结的 LPIPS 感知网络
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad = False

    # 初始化零初始化残差精修器
    refiner = ZeroInitLatentRefiner(latent_ch=16, hidden_dim=args.hidden_dim, depth=args.depth).to(device)
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # Epoch 0 基线校验（验证初始状态严格等于 Baseline + DC）
    z_mse0, psnr0, lpips0, low0, high0, best_score = evaluate(refiner, vae, lpips_fn, val_loader, device)
    print(f"[Epoch  0 | Baseline+DC Anchor] z_MSE={z_mse0:.4f} | PSNR={psnr0:.3f} dB (<=0dB:{low0:.2f}, >0dB:{high0:.2f}) | LPIPS={lpips0:.4f} | Score={best_score:.4f}")

    best_path = os.path.join(args.save_dir, 'zero_latent_refiner_best.pth')
    latest_path = os.path.join(args.save_dir, 'zero_latent_refiner_latest.pth')

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        refiner.train()
        ep_loss, ep_pix, ep_lp = 0.0, 0.0, 0.0
        for z0, y_norm, z_diff, ab, _, _ in train_loader:
            z0 = z0.to(device)
            y_norm = y_norm.to(device)
            z_diff = z_diff.to(device)
            ab = ab.to(device)

            delta_z = refiner(z_diff, y_norm, ab)
            z_ref = latent_normalize(z_diff + delta_z)

            with torch.no_grad():
                x_gt = torch.clamp((vae.decode(z0)[0] + 1.0) * 0.5, 0.0, 1.0)
            x_pred = torch.clamp((vae.decode(z_ref)[0] + 1.0) * 0.5, 0.0, 1.0)

            loss_z = F.mse_loss(z_ref, z0)
            loss_pix = F.l1_loss(x_pred, x_gt) + 0.5 * F.mse_loss(x_pred, x_gt)
            loss_lp = lpips_fn(x_pred * 2.0 - 1.0, x_gt * 2.0 - 1.0).mean()
            loss_reg = 1e-3 * torch.mean(delta_z ** 2)

            loss = loss_pix + 0.25 * loss_lp + 0.5 * loss_z + loss_reg

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
            optimizer.step()

            ep_loss += loss.item()
            ep_pix += loss_pix.item()
            ep_lp += loss_lp.item()

        scheduler.step()
        n_b = len(train_loader)
        if epoch % 5 == 0 or epoch == args.epochs:
            z_mse, psnr, lp_val, low_p, high_p, score = evaluate(refiner, vae, lpips_fn, val_loader, device)
            mark = ""
            if score > best_score:
                best_score = score
                torch.save({
                    'epoch': epoch,
                    'refiner': refiner.state_dict(),
                    'hidden_dim': args.hidden_dim,
                    'depth': args.depth,
                    'val_psnr': psnr,
                    'val_lpips': lp_val,
                }, best_path)
                mark = "  <-- [Saved Best]"
            print(f"[Epoch {epoch:2d}/{args.epochs}] loss={ep_loss/n_b:.4f} (pix={ep_pix/n_b:.4f}, lp={ep_lp/n_b:.4f}) | "
                  f"Val z_MSE={z_mse:.4f} | PSNR={psnr:.3f} dB ({psnr-psnr0:+.3f}, <=0dB:{low_p:.2f}, >0dB:{high_p:.2f}) | "
                  f"LPIPS={lp_val:.4f} ({lp_val-lpips0:+.4f}) | {time.time()-t0:.1f}s{mark}")
        else:
            print(f"[Epoch {epoch:2d}/{args.epochs}] loss={ep_loss/n_b:.4f} (pix={ep_pix/n_b:.4f}, lp={ep_lp/n_b:.4f}) | lr={scheduler.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s")

    torch.save({
        'epoch': args.epochs,
        'refiner': refiner.state_dict(),
        'hidden_dim': args.hidden_dim,
        'depth': args.depth,
    }, latest_path)
    print(f"Training finished! Best Score: {best_score:.4f} (Baseline+DC Anchor: {psnr0 - 15.0*lpips0:.4f})")


if __name__ == '__main__':
    main()
