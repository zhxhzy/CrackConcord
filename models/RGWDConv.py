'''
Author: Zhang Hanxu
[zhxhzy/CrackConcord](https://github.com/zhxhzy/CrackConcord)
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

class HaarDWT2D(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = torch.tensor([
            [[1, 1], [1, 1]],
            [[1, -1], [1, -1]],
            [[1, 1], [-1, -1]],
            [[1, -1], [-1, 1]],
        ], dtype=torch.float32) * 0.5
        self.register_buffer("filter", kernel.unsqueeze(1), persistent=False)

    def forward(self, x, return_size=False):
        B, C, H, W = x.shape
        pad_h = H & 1
        pad_w = W & 1
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        x_grouped = x.reshape(B * C, 1, x.shape[-2], x.shape[-1])
        subbands = F.conv2d(x_grouped, self.filter.to(dtype=x.dtype), stride=2)
        subbands = subbands.reshape(B, C, 4, subbands.shape[-2], subbands.shape[-1]).permute(2, 0, 1, 3, 4)
        if return_size:
            return subbands[0], subbands[1], subbands[2], subbands[3], (H, W)
        return subbands[0], subbands[1], subbands[2], subbands[3]


class HaarIWT2D(nn.Module):
    def forward(self, LL, LH, HL, HH, out_size=None):
        y00 = (LL + LH + HL + HH) * 0.5
        y01 = (LL - LH + HL - HH) * 0.5
        y10 = (LL + LH - HL - HH) * 0.5
        y11 = (LL - LH - HL + HH) * 0.5
        y = torch.stack([y00, y01, y10, y11], dim=2)
        B, C, _, h, w = y.shape
        y = y.reshape(B, C * 4, h, w)
        y = F.pixel_shuffle(y, upscale_factor=2)
        if out_size is not None:
            y = y[..., :out_size[0], :out_size[1]]
        return y


class ConvGNAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size=1, stride=1, padding=0, groups=1, act=True):
        gn_groups = min(8, out_ch)
        while out_ch % gn_groups != 0 and gn_groups > 1:
            gn_groups -= 1
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
            nn.GroupNorm(gn_groups, out_ch),
        ]
        if act:
            layers.append(nn.GELU())
        super().__init__(*layers)


class ReliabilityAwareFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 8)
        self.diff_proj = nn.Sequential(
            ConvGNAct(channels * 3, hidden, 1),
            nn.Conv2d(hidden, 2, 1)
        )
        self.aux_refine = nn.Sequential(
            ConvGNAct(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.channel_mixer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, aux):
        diff = torch.abs(x - aux)
        logits = self.diff_proj(torch.cat([x, aux, diff], dim=1))
        reliability = torch.sigmoid(logits[:, 0:1])
        uncertainty = torch.sigmoid(logits[:, 1:2])
        verify = reliability * (1.0 - uncertainty)
        ch_gate = self.channel_mixer(torch.cat([x, aux], dim=1))
        aux_verified = self.aux_refine(aux) * verify * ch_gate
        return x + self.alpha.tanh() * aux_verified, verify


class SpectralChannelGate(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels * 4, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, aux, hf_energy):
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        aux_avg = F.adaptive_avg_pool2d(aux, 1)
        hf = F.adaptive_avg_pool2d(hf_energy, 1)
        gate = self.mlp(torch.cat([avg, mx, aux_avg, hf], dim=1))
        return 0.5 + gate * self.temperature.sigmoid()


class RGWDConv(nn.Module):
    def __init__(self, in_channels, out_channels, max_mid_channels, stride=1, groups=1):
        super().__init__()
        if max_mid_channels % groups != 0:
            raise ValueError(f"max_mid_channels={max_mid_channels} must be divisible by groups={groups}.")
        self.stride = stride
        self.groups = groups
        self.max_mid = max_mid_channels
        self.num_branches = 4

        self.dwt = HaarDWT2D()
        self.iwt = HaarIWT2D()

        self.proj_x = ConvGNAct(in_channels, max_mid_channels, 1)
        self.proj_aux = ConvGNAct(in_channels, max_mid_channels, 1)
        self.fusion = ReliabilityAwareFusion(max_mid_channels)
        self.channel_gate = SpectralChannelGate(max_mid_channels)

        self.band_dw = nn.Parameter(torch.empty(self.num_branches, max_mid_channels, 1, 3, 3))
        self.band_bias = nn.Parameter(torch.zeros(self.num_branches, max_mid_channels))

        hidden = max(max_mid_channels // 2, 8)
        self.band_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(max_mid_channels * 3 + 1, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, self.num_branches, 1),
        )
        self.kernel_film = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(max_mid_channels * 2 + 1, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, self.num_branches * 2, 1),
            nn.Tanh(),
        )

        self.recon_refine = nn.Sequential(
            ConvGNAct(max_mid_channels, max_mid_channels, 3, padding=1, groups=max_mid_channels),
            nn.Conv2d(max_mid_channels, max_mid_channels, 1, bias=False),
        )
        self.recon_scale = nn.Parameter(torch.tensor(0.1))

        self.out_proj = nn.Sequential(
            nn.Conv2d(max_mid_channels, out_channels, 1, groups=groups, bias=False),
            nn.GroupNorm(1 if out_channels < 8 else min(8, out_channels), out_channels),
        )

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.GroupNorm(1 if out_channels < 8 else min(8, out_channels), out_channels),
            )

        self.act = nn.GELU()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.band_dw, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.band_bias)
        last = self.recon_refine[-1]
        if isinstance(last, nn.Conv2d):
            nn.init.zeros_(last.weight)

    def _depthwise_band_conv(self, feat, band_idx, scale, shift):
        B, C, H, W = feat.shape
        base_weight = self.band_dw[band_idx].to(dtype=feat.dtype).unsqueeze(0)
        base_bias = self.band_bias[band_idx].to(dtype=feat.dtype).unsqueeze(0)
        weight = base_weight * (1.0 + 0.25 * scale.view(B, 1, 1, 1, 1))
        weight = weight + 0.05 * shift.view(B, 1, 1, 1, 1)
        weight = weight.reshape(B * C, 1, 3, 3)
        bias = base_bias.expand(B, C).reshape(B * C)
        feat = feat.reshape(1, B * C, H, W)
        out = F.conv2d(feat, weight, bias=bias, padding=1, groups=B * C)
        return out.reshape(B, C, H, W)

    def dynamic_wavelet_conv(self, x, aux, verify):
        B, C, H, W = x.shape
        x_ll, x_lh, x_hl, x_hh, orig_size = self.dwt(x, return_size=True)
        a_ll, a_lh, a_hl, a_hh = self.dwt(aux)

        hf_energy = torch.abs(x_lh) + torch.abs(x_hl) + torch.abs(x_hh)
        hf_energy_up = F.interpolate(hf_energy, size=(H, W), mode="bilinear", align_corners=False)
        ch_gate = self.channel_gate(x, aux, hf_energy_up)

        verify_sub = F.adaptive_avg_pool2d(verify, x_ll.shape[-2:])
        gate_ctx = torch.cat([
            x,
            aux,
            hf_energy_up,
            verify,
        ], dim=1)
        band_gate = torch.softmax(self.band_gate(gate_ctx).flatten(1), dim=1)

        film_ctx = torch.cat([x, aux, verify], dim=1)
        film = self.kernel_film(film_ctx).view(B, self.num_branches, 2)

        x_subbands = [x_ll, x_lh, x_hl, x_hh]
        a_subbands = [a_ll, a_lh, a_hl, a_hh]
        out_subbands = []
        for i, (xs, aas) in enumerate(zip(x_subbands, a_subbands)):
            spectral_residual = (aas - xs) * verify_sub
            band_input = xs + spectral_residual
            band_input = band_input * F.adaptive_avg_pool2d(ch_gate, xs.shape[-2:])
            scale = film[:, i, 0]
            shift = film[:, i, 1]
            band_out = self._depthwise_band_conv(band_input, i, scale, shift)
            band_out = band_out * band_gate[:, i].view(B, 1, 1, 1)
            out_subbands.append(band_out)

        recon = self.iwt(out_subbands[0], out_subbands[1], out_subbands[2], out_subbands[3], out_size=orig_size)
        recon = recon + self.recon_scale.tanh() * self.recon_refine(recon)
        if self.stride != 1:
            recon = F.avg_pool2d(recon, kernel_size=self.stride, stride=self.stride, ceil_mode=False)
        return self.out_proj(recon)

    def forward(self, x, aux):
        residual = self.shortcut(x)
        x_feat = self.proj_x(x)
        aux_feat = self.proj_aux(aux)
        fused, verify = self.fusion(x_feat, aux_feat)
        dynamic_out = self.dynamic_wavelet_conv(fused, aux_feat, verify)
        return self.act(dynamic_out + residual)


CrossModalWaveletLDMK = RGWDConv


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for H, W, stride in [(64, 64, 1), (65, 63, 1), (64, 64, 2)]:
        x = torch.randn(2, 32, H, W, device=device)
        aux = torch.randn(2, 32, H, W, device=device)
        net = RGWDConv(32, 64, 16, stride=stride).to(device)
        y = net(x, aux)
        print(f"input={(H, W)}, stride={stride}, output={tuple(y.shape)}")
        y.mean().backward()
    print(">>> RGWDConv compatibility check passed.")
