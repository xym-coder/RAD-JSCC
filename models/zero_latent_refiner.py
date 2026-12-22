import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionedSpatialAttnBlock(nn.Module):
    """SNR 与残差失配条件化的多尺度卷积 + 通道注意力 + 2D 全局自注意力残差块"""
    def __init__(self, dim=128, cond_dim=3, num_heads=4):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, dim)
        self.film = nn.Sequential(
            nn.Linear(cond_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim * 2),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)

        # Squeeze-and-Excitation 通道注意力
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(dim // 4, dim, kernel_size=1),
            nn.Sigmoid(),
        )

        # 16x16 (L=256) 全局结构自注意力
        self.norm2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.gamma_attn = nn.Parameter(torch.zeros(1))

    def forward(self, x, cond):
        bsz, c, h, w = x.shape
        h_norm = self.norm1(x)
        gamma, beta = self.film(cond).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h_mod = h_norm * (1.0 + gamma) + beta

        feat = self.conv2(F.silu(self.conv1(h_mod)))
        feat = feat * self.se(feat)
        x = x + feat

        seq = x.flatten(2).transpose(1, 2)  # [B, 256, C]
        seq_norm = self.norm2(seq)
        attn_out, _ = self.attn(seq_norm, seq_norm, seq_norm, need_weights=False)
        x = x + self.gamma_attn * attn_out.transpose(1, 2).reshape(bsz, c, h, w)
        return x


class ZeroInitLatentRefiner(nn.Module):
    """
    扩散采样后的零初始化潜空间残差精修器 (Zero-Init Post-Diffusion Latent Residual Refiner)
    训练初始时刻输出严格为 0，100% 保持 Baseline + DC 基线性能下界。
    """
    def __init__(self, latent_ch=16, hidden_dim=128, depth=3):
        super().__init__()
        # 输入拼接: [z_diff (16), y_norm (16), r_obs (16)] -> 48 通道
        self.in_stem = nn.Sequential(
            nn.Conv2d(latent_ch * 3, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            ConditionedSpatialAttnBlock(dim=hidden_dim, cond_dim=3, num_heads=4)
            for _ in range(depth)
        ])

        # 空间可靠性门控（抑制低 SNR 局部噪声区域的过度修正）
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(hidden_dim + 2, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # 严格零初始化输出投影头
        self.out_head = nn.Conv2d(hidden_dim, latent_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(self, z_diff, y_norm, alpha_bar_0):
        """
        z_diff:      [B, 16, 16, 16] 扩散 + DC 采样输出的归一化潜变量
        y_norm:      [B, 16, 16, 16] 物理信道接收并归一化后的符号
        alpha_bar_0: [B, 1, 1, 1] 或 [B, 1] 估计的信号能量比 1 - cur_step
        """
        bsz = z_diff.size(0)
        ab = alpha_bar_0.reshape(bsz, 1, 1, 1).to(z_diff.device, z_diff.dtype)
        ab = torch.clamp(ab, min=0.015, max=0.995)

        # 物理观测残差 r_obs = y_norm - sqrt(alpha_bar_0) * z_diff
        r_obs = y_norm - torch.sqrt(ab) * z_diff
        pred_noise_var = torch.clamp(1.0 - ab, min=1e-4)
        local_err_ratio = torch.mean(r_obs ** 2, dim=1, keepdim=True) / pred_noise_var  # [B, 1, 16, 16]
        global_err_ratio = torch.mean(local_err_ratio, dim=[2, 3]).squeeze(1)  # [B]

        # 接收特征空间相关性（辅助判断真实物理 SNR）
        rho_h = torch.mean(y_norm[:, :, :, :-1] * y_norm[:, :, :, 1:], dim=[1, 2, 3])
        rho_w = torch.mean(y_norm[:, :, :-1, :] * y_norm[:, :, 1:, :], dim=[1, 2, 3])
        spatial_corr = 0.5 * (rho_h + rho_w)

        cond = torch.stack([
            2.0 * ab.reshape(bsz) - 1.0,
            torch.log1p(torch.clamp(global_err_ratio, min=0.0, max=20.0)) - math.log(2.0),
            spatial_corr,
        ], dim=-1)  # [B, 3]

        h = self.in_stem(torch.cat([z_diff, y_norm, r_obs], dim=1))
        for blk in self.blocks:
            h = blk(h, cond)

        ab_map = ab.expand(-1, -1, z_diff.size(2), z_diff.size(3))
        gate = self.spatial_gate(torch.cat([h, ab_map, torch.clamp(local_err_ratio, 0.0, 10.0) / 10.0], dim=1))
        delta_z = gate * self.out_head(h)
        return delta_z
