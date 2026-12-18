'''
Author: Zhang Hanxu
[zhxhzy/CrackConcord](https://github.com/zhxhzy/CrackConcord)
'''

# Copyright (c) OpenMMLab. All rights reserved.
from typing import Sequence
import warnings
import math
from typing import Optional

import logging
import torch
import torch.nn as nn
from torch.nn import functional as F
import torch.fft
import torch.utils.checkpoint as cp
import collections.abc
from itertools import repeat
from timm.models.layers import DropPath
from torch.utils.cpp_extension import load

import os

this_dir = os.path.dirname(os.path.abspath(__file__))
wkv_cuda = load(name="bi_wkv", sources=[
    os.path.join(this_dir, "cuda_new", "bi_wkv.cpp"),
    os.path.join(this_dir, "cuda_new", "bi_wkv_kernel.cu"),
], verbose=True, extra_cuda_cflags=['-res-usage', '--maxrregcount 60', '--use_fast_math', '-O3', '-Xptxas -O3',
                                    '-gencode arch=compute_86,code=sm_86'])


def resize_pos_embed(pos_embed, src_shape, dst_shape, mode='bicubic', num_extra_tokens=1):
    if src_shape[0] == dst_shape[0] and src_shape[1] == dst_shape[1]:
        return pos_embed
    assert pos_embed.ndim == 3, 'shape of pos_embed must be [1, L, C]'
    _, L, C = pos_embed.shape
    src_h, src_w = src_shape
    assert L == src_h * src_w + num_extra_tokens, f"The length of `pos_embed` ({L}) doesn't match."
    extra_tokens = pos_embed[:, :num_extra_tokens]
    src_weight = pos_embed[:, num_extra_tokens:]
    src_weight = src_weight.reshape(1, src_h, src_w, C).permute(0, 3, 1, 2)
    dst_weight = F.interpolate(src_weight, size=dst_shape, align_corners=False, mode=mode)
    dst_weight = torch.flatten(dst_weight, 2).transpose(1, 2)
    return torch.cat((extra_tokens, dst_weight), dim=1)


def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable): return x
        return tuple(repeat(x, n))

    return parse


to_2tuple = _ntuple(2)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dims=768, norm_layer: Optional[str] = None):
        super().__init__()
        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)
        self.in_channels = in_channels
        self.embed_dims = embed_dims

        self.proj = nn.Conv2d(in_channels=self.in_channels, out_channels=self.embed_dims, kernel_size=self.patch_size,
                              stride=self.patch_size)
        self.grid_size = (self.img_size[0] // self.patch_size[0], self.img_size[1] // self.patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        if norm_layer == "LN":
            self.norm = nn.LayerNorm(embed_dims)
        elif norm_layer == "BN":
            self.norm = nn.BatchNorm1d(embed_dims)
        else:
            self.norm = None

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        new_grid_size = (H // self.patch_size[0], W // self.patch_size[1])
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            if isinstance(self.norm, nn.LayerNorm):
                x = self.norm(x)
            elif isinstance(self.norm, nn.BatchNorm1d):
                x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return x, new_grid_size


class WKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, u, k, v):
        half_mode = (w.dtype == torch.half)
        bf_mode = (w.dtype == torch.bfloat16)
        ctx.save_for_backward(w, u, k, v)
        y = wkv_cuda.bi_wkv_forward(w.float().contiguous(), u.float().contiguous(), k.float().contiguous(),
                                    v.float().contiguous())
        if half_mode:
            return y.half()
        elif bf_mode:
            return y.bfloat16()
        return y

    @staticmethod
    def backward(ctx, gy):
        w, u, k, v = ctx.saved_tensors
        half_mode = (w.dtype == torch.half)
        bf_mode = (w.dtype == torch.bfloat16)
        gw, gu, gk, gv = wkv_cuda.bi_wkv_backward(w.float().contiguous(), u.float().contiguous(),
                                                  k.float().contiguous(), v.float().contiguous(),
                                                  gy.float().contiguous())
        if half_mode:
            return (gw.half(), gu.half(), gk.half(), gv.half())
        elif bf_mode:
            return (gw.bfloat16(), gu.bfloat16(), gk.bfloat16(), gv.bfloat16())
        return (gw, gu, gk, gv)


def RUN_CUDA(w, u, k, v):
    return WKV.apply(w.cuda(), u.cuda(), k.cuda(), v.cuda())


class FCTR(nn.Module):

    def __init__(self, in_channels, mask_ratio=0.5, patch_size=8, dual_consistency=True):
        super().__init__()
        self.in_channels = in_channels
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.dual_consistency = dual_consistency
        self._aux_recon_info = None

        self.flow_estimator = nn.Sequential(
            nn.Conv2d(in_channels, max(in_channels // 8, 4), kernel_size=3, padding=1, groups=max(in_channels // 8, 4),
                      bias=False),
            nn.GELU(),
            nn.Conv2d(max(in_channels // 8, 4), 2, kernel_size=1, bias=False),
            nn.Tanh()
        )

        self.blur_h = nn.AvgPool2d(kernel_size=(1, 5), stride=1, padding=(0, 2))
        self.blur_v = nn.AvgPool2d(kernel_size=(5, 1), stride=1, padding=(2, 0))

        self.condense_net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        )

        if self.dual_consistency:
            self.branch_gate = nn.Sequential(
                nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Sigmoid()
            )

    def _apply_conservation_flow(self, x_2d, flow_weights):
        w_h = flow_weights[:, 0:1].abs()
        w_v = flow_weights[:, 1:2].abs()

        denom = w_h + w_v + 1e-6
        alpha_h = w_h / denom
        alpha_v = w_v / denom

        alpha_h = F.avg_pool2d(alpha_h, kernel_size=3, stride=1, padding=1)
        alpha_v = F.avg_pool2d(alpha_v, kernel_size=3, stride=1, padding=1)

        norm = alpha_h + alpha_v + 1e-6
        alpha_h = alpha_h / norm
        alpha_v = alpha_v / norm

        x_diffused_h = self.blur_h(x_2d)
        x_diffused_v = self.blur_v(x_2d)
        x_diffused = alpha_h * x_diffused_h + alpha_v * x_diffused_v

        perturbed_x = (1.0 - self.mask_ratio) * x_2d + self.mask_ratio * x_diffused
        return perturbed_x

    def forward(self, x, patch_resolution=None):
        B, N, C = x.shape
        if patch_resolution is None:
            H = W = int(N ** 0.5)
        else:
            H, W = patch_resolution

        x_img = x.transpose(1, 2).reshape(B, C, H, W)
        apply_flow = self.training and (torch.rand(1).item() < self.mask_ratio)

        if apply_flow and self.dual_consistency:
            flow_vectors = self.flow_estimator(x_img.detach())

            perturbed_a = self._apply_conservation_flow(x_img, flow_vectors)
            out_a = self.condense_net(perturbed_a) + x_img

            orthogonal_flow = torch.stack([-flow_vectors[:, 1], flow_vectors[:, 0]], dim=1)
            perturbed_b = self._apply_conservation_flow(x_img, orthogonal_flow)
            out_b = self.condense_net(perturbed_b) + x_img

            gate = self.branch_gate(torch.cat([out_a, out_b], dim=1))
            output = gate * out_a + (1.0 - gate) * out_b

            self._aux_recon_info = {
                'pred_features': output,
                'orig_features': x_img,
                'branch_a': out_a,
                'branch_b': out_b,
            }

        elif apply_flow:
            flow_vectors = self.flow_estimator(x_img.detach())
            perturbed = self._apply_conservation_flow(x_img, flow_vectors)
            output = self.condense_net(perturbed) + x_img
            self._aux_recon_info = {
                'pred_features': output,
                'orig_features': x_img,
            }
        else:
            output = x_img
            self._aux_recon_info = None

        return output.flatten(2).transpose(1, 2)


class AdaptiveContextGate(nn.Module):

    def __init__(self, dim, mode='2d', reduction=4):
        super().__init__()
        assert mode in ('1d', '2d'), f"mode must be '1d' or '2d', got '{mode}'"
        self.mode = mode
        self.dim = dim

        if mode == '2d':
            self.local_branch_small = nn.Conv2d(
                dim, dim, kernel_size=3, padding=1, groups=dim, bias=False
            )
            self.local_branch_large = nn.Conv2d(
                dim, dim, kernel_size=5, padding=2, groups=dim, bias=False
            )
            self.fuse = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
            self.norm = nn.InstanceNorm2d(dim)

            self.se_pool = nn.AdaptiveAvgPool2d(1)

        elif mode == '1d':
            self.local_branch_small = nn.Conv1d(
                dim, dim, kernel_size=3, padding=1, groups=dim, bias=False
            )
            self.local_branch_large = nn.Conv1d(
                dim, dim, kernel_size=5, padding=2, groups=dim, bias=False
            )
            self.fuse = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
            self.norm = nn.BatchNorm1d(dim)

            self.se_pool = nn.AdaptiveAvgPool1d(1)

        mid_dim = max(dim // reduction, 8)
        self.se_fc1 = nn.Linear(dim, mid_dim, bias=False)
        self.se_act = nn.GELU()
        self.se_fc2 = nn.Linear(mid_dim, dim, bias=False)

    def forward(self, x):
        feat_small = self.local_branch_small(x)
        feat_large = self.local_branch_large(x)
        local_feat = self.fuse(feat_small + feat_large)
        local_feat = self.norm(local_feat)

        squeezed = self.se_pool(x)
        squeezed = squeezed.flatten(1)
        channel_attn = self.se_fc2(self.se_act(self.se_fc1(squeezed)))

        if self.mode == '2d':
            channel_attn = channel_attn.unsqueeze(-1).unsqueeze(-1)
        else:
            channel_attn = channel_attn.unsqueeze(-1)

        channel_attn = torch.sigmoid(channel_attn)

        out = local_feat * channel_attn

        return out


class CGTNSpatialMix(nn.Module):
    def __init__(self, n_embd, n_layer, layer_id,
                 shift_mode1='FCTR',
                 channel_gamma=1 / 4, shift_pixel=1, init_mode='fancy',
                 key_norm=False, mask_ratio=0.5):
        super().__init__()
        self.use_dynamic_scan = True

        self.dynamic_w_conv = AdaptiveContextGate(n_embd, mode='2d')

        self.order_q = nn.Parameter(torch.randn(1, 1, n_embd))
        self.order_k = nn.Linear(n_embd, n_embd, bias=False)
        self.order_temp = n_embd ** 0.5
        self.scan_conv = nn.Conv1d(in_channels=n_embd, out_channels=n_embd, kernel_size=3, padding=1, groups=n_embd,
                                   bias=False)
        self._scan_cache = None

        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.device = None
        attn_sz = n_embd
        self._init_weights(init_mode)
        self.shift_pixel = shift_pixel

        if shift_pixel > 0:
            self.shift_func1 = FCTR(
                in_channels=n_embd,
                mask_ratio=mask_ratio
            )
        else:
            self.spatial_mix_k = None
            self.spatial_mix_v = None
            self.spatial_mix_r = None

        self.key = nn.Linear(n_embd, attn_sz, bias=False)
        self.value = nn.Linear(n_embd, attn_sz, bias=False)
        self.receptance = nn.Linear(n_embd, attn_sz, bias=False)
        if key_norm:
            self.key_norm = nn.LayerNorm(attn_sz)
        else:
            self.key_norm = None
        self.output = nn.Linear(attn_sz, n_embd, bias=False)
        self.key.scale_init = 0
        self.receptance.scale_init = 0
        self.output.scale_init = 0

    def _init_weights(self, init_mode):
        if init_mode == 'fancy':
            with torch.no_grad():
                ratio_0_to_1 = (self.layer_id / (self.n_layer - 1))
                ratio_1_to_almost0 = (1.0 - (self.layer_id / self.n_layer))
                decay_speed = torch.ones(self.n_embd)
                for h in range(self.n_embd):
                    decay_speed[h] = -5 + 8 * (h / (self.n_embd - 1)) ** (0.7 + 1.3 * ratio_0_to_1)
                self.spatial_decay = nn.Parameter(decay_speed)
                zigzag = (torch.tensor([(i + 1) % 3 - 1 for i in range(self.n_embd)]) * 0.5)
                self.spatial_first = nn.Parameter(torch.ones(self.n_embd) * math.log(0.3) + zigzag)
                x = torch.ones(1, 1, self.n_embd)
                for i in range(self.n_embd): x[0, 0, i] = i / self.n_embd

                self.spatial_mix_k = nn.Parameter(torch.pow(x, ratio_1_to_almost0))
                self.spatial_mix_v = nn.Parameter(torch.pow(x, ratio_1_to_almost0) + 0.3 * ratio_0_to_1)
                self.spatial_mix_r = nn.Parameter(torch.pow(x, 0.5 * ratio_1_to_almost0))
        elif init_mode == 'local':
            self.spatial_decay = nn.Parameter(torch.ones(self.n_embd))
            self.spatial_first = nn.Parameter(torch.ones(self.n_embd))
            self.spatial_mix_k = nn.Parameter(torch.ones([1, 1, self.n_embd]))
            self.spatial_mix_v = nn.Parameter(torch.ones([1, 1, self.n_embd]))
            self.spatial_mix_r = nn.Parameter(torch.ones([1, 1, self.n_embd]))
        elif init_mode == 'global':
            self.spatial_decay = nn.Parameter(torch.zeros(self.n_embd))
            self.spatial_first = nn.Parameter(torch.zeros(self.n_embd))
            self.spatial_mix_k = nn.Parameter(torch.ones([1, 1, self.n_embd]) * 0.5)
            self.spatial_mix_v = nn.Parameter(torch.ones([1, 1, self.n_embd]) * 0.5)
            self.spatial_mix_r = nn.Parameter(torch.ones([1, 1, self.n_embd]) * 0.5)
        else:
            raise NotImplementedError

    def jit_func(self, x, patch_resolution):
        B, T, C = x.size()
        if self.shift_pixel > 0:
            xx1 = self.shift_func1(x, patch_resolution=patch_resolution)
            xk1 = x * self.spatial_mix_k + xx1 * (1 - self.spatial_mix_k)
            xv1 = x * self.spatial_mix_v + xx1 * (1 - self.spatial_mix_v)
            xr1 = x * self.spatial_mix_r + xx1 * (1 - self.spatial_mix_r)
        else:
            xk1, xv1, xr1 = x, x, x

        k1 = self.key(xk1)
        v1 = self.value(xv1)
        r1 = self.receptance(xr1)
        sr1 = torch.sigmoid(r1)

        return sr1, k1, v1

    def forward(self, x, patch_resolution):
        B, T, C = x.size()
        H, W = patch_resolution
        x_2d = x.transpose(1, 2).reshape(B, C, H, W)

        dynamic_w = torch.sigmoid(self.dynamic_w_conv(x_2d))
        dynamic_w = dynamic_w.reshape(B, C, H * W).transpose(1, 2)
        self.device = x.device

        sr1, k1, v1 = self.jit_func(x, patch_resolution)
        effective_decay = (self.spatial_decay / T).unsqueeze(0).unsqueeze(1)
        effective_decay = effective_decay * (1 - dynamic_w)

        rwkv_1 = RUN_CUDA(effective_decay, self.spatial_first / T, k1, v1)
        rwkv_1 = sr1 * (rwkv_1 + x)
        rwkv_1 = self.output(rwkv_1)

        return rwkv_1


class CGTNChannelMix(nn.Module):
    def __init__(self, n_embd, n_layer, layer_id, shift_mode1='FCTR',
                 channel_gamma=1 / 4, shift_pixel=1, hidden_rate=4, init_mode='fancy',
                 key_norm=False, mask_ratio=0.5):
        super().__init__()
        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        self._init_weights(init_mode)
        self.shift_pixel = shift_pixel

        if shift_pixel > 0:
            self.shift_func1 = FCTR(
                in_channels=n_embd,
                mask_ratio=mask_ratio
            )
        else:
            self.spatial_mix_k = None
            self.spatial_mix_r = None

        self.dynamic_w = AdaptiveContextGate(n_embd, mode='1d')

        hidden_sz = hidden_rate * n_embd
        self.key = nn.Linear(n_embd, hidden_sz, bias=False)

        if key_norm:
            self.key_norm = nn.LayerNorm(hidden_sz)
        else:
            self.key_norm = None

        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(hidden_sz, n_embd, bias=False)
        self.value.scale_init = 0
        self.receptance.scale_init = 0

    def _init_weights(self, init_mode):
        if init_mode == 'fancy':
            with torch.no_grad():
                ratio = (1.0 - (self.layer_id / self.n_layer))
                x = torch.ones(1, 1, self.n_embd)
                for i in range(self.n_embd): x[0, 0, i] = i / self.n_embd
                self.spatial_mix_k = nn.Parameter(torch.pow(x, ratio))
                self.spatial_mix_r = nn.Parameter(torch.pow(x, ratio))
        elif init_mode == 'local':
            self.spatial_mix_k = nn.Parameter(torch.ones([1, 1, self.n_embd]))
            self.spatial_mix_r = nn.Parameter(torch.ones([1, 1, self.n_embd]))
        elif init_mode == 'global':
            self.spatial_mix_k = nn.Parameter(torch.ones([1, 1, self.n_embd]) * 0.5)
            self.spatial_mix_r = nn.Parameter(torch.ones([1, 1, self.n_embd]) * 0.5)
        else:
            raise NotImplementedError

    def forward(self, x, patch_resolution):
        dyn = torch.sigmoid(self.dynamic_w(x.transpose(1, 2)).transpose(1, 2))

        if self.shift_pixel > 0:
            xx1 = self.shift_func1(x, patch_resolution=patch_resolution)
            xk1 = x * (self.spatial_mix_k * dyn) + xx1 * (1 - self.spatial_mix_k * dyn)
            xr1 = x * (self.spatial_mix_r * dyn) + xx1 * (1 - self.spatial_mix_r * dyn)

        k1 = self.key(xk1)
        k1 = torch.square(torch.relu(k1))
        if self.key_norm is not None: k1 = self.key_norm(k1)

        kv1 = self.value(k1)
        rkv1 = torch.sigmoid(self.receptance(xr1)) * (kv1 + x)
        return rkv1


class CGTNBlock(nn.Module):

    def __init__(self, n_embd, n_layer, layer_id, shift_mode1='FCTR',
                 channel_gamma=1 / 4, shift_pixel=1, drop_path=0., hidden_rate=4,
                 init_mode='fancy', init_values=None, post_norm=False,
                 key_norm=False, with_cp=False, mask_ratio=0.5):
        super().__init__()
        self.layer_id = layer_id
        self.ln1 = nn.LayerNorm(96 - 32)
        self.ln2 = nn.LayerNorm(96 - 32)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        if self.layer_id == 0: self.ln0 = nn.LayerNorm(n_embd)

        self.att = CGTNSpatialMix(96 - 32, n_layer, layer_id, shift_mode1,
                                    channel_gamma, shift_pixel, init_mode,
                                    key_norm=key_norm, mask_ratio=mask_ratio)

        self.ffn = CGTNChannelMix(96 - 32, n_layer, layer_id, shift_mode1,
                                    channel_gamma, shift_pixel, hidden_rate,
                                    init_mode, key_norm=key_norm, mask_ratio=mask_ratio)

        self.layer_scale = (init_values is not None)
        self.post_norm = post_norm
        if self.layer_scale:
            self.gamma1 = nn.Parameter(init_values * torch.ones((96 - 32)), requires_grad=True)
            self.gamma2 = nn.Parameter(init_values * torch.ones((96 - 32)), requires_grad=True)
        self.with_cp = with_cp

        self.conv256to64 = nn.Sequential(nn.Conv2d(256, 96 - 32, 3, 1, 1, groups=32),
                                         nn.GroupNorm(num_groups=4, num_channels=96 - 32), nn.GELU())
        self.conv64to256 = nn.Sequential(nn.Conv2d(96 - 32, 256, 1), nn.GroupNorm(num_groups=8, num_channels=256),
                                         nn.GELU())
        self.conv64to64 = nn.Sequential(nn.Conv2d(96 - 32, 96 - 32, 3, 1, 1, groups=32))
        self.GN_256 = nn.GroupNorm(num_channels=256, num_groups=8)
        self.conlast256 = nn.Conv2d(256, 256, 1)

    def forward(self, x, patch_resolution):
        def _inner_forward(x):
            mixed_x = x
            if self.layer_id == 0: x = self.ln0(x)

            if self.post_norm:
                if self.layer_scale:
                    x = x + self.drop_path(self.gamma1 * self.ln1(self.att(x, patch_resolution)))
                    x = x + self.drop_path(self.gamma2 * self.ln2(self.ffn(x, patch_resolution)))
                else:
                    x = x + self.drop_path(self.ln1(self.att(x, patch_resolution)))
                    x = x + self.drop_path(self.ln2(self.ffn(x, patch_resolution)))
            else:
                if self.layer_scale:
                    x = x + self.drop_path(self.gamma1 * self.att(self.ln1(x), patch_resolution))
                    x = x + self.drop_path(self.gamma2 * self.ffn(self.ln2(x), patch_resolution))
                else:
                    B, L, C = x.shape
                    H, W = patch_resolution
                    x = x.permute(0, 2, 1).reshape(B, C, H, W)

                    x = F.max_pool2d(x, kernel_size=2, stride=2)
                    H, W = H // 2, W // 2

                    x = self.conv256to64(x)
                    x = x.reshape(B, 96 - 32, H * W).permute(0, 2, 1)
                    x = x.permute(0, 2, 1).reshape(B, 96 - 32, H, W)

                    x = x.reshape(B, 96 - 32, H * W).permute(0, 2, 1)
                    new_res = (H, W)

                    x = x + self.drop_path(self.ffn(self.ln2(x), new_res))

                    x = x.permute(0, 2, 1).reshape(B, 96 - 32, H, W)
                    x = self.conv64to64(x)
                    x = x.reshape(B, 96 - 32, H * W).permute(0, 2, 1)

                    x = x + self.drop_path(self.att(self.ln1(x), new_res))

                    x = x.permute(0, 2, 1).reshape(B, 96 - 32, H, W)

                    x = self.conv64to256(x)
                    x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)

                    H, W = H * 2, W * 2
                    x = x.reshape(B, 256, H * W).permute(0, 2, 1)

                    b, l, c = mixed_x.shape
                    h = w = int(math.sqrt(l))
                    mixed_x = mixed_x.permute(0, 2, 1).reshape(b, c, h, w)
                    x = x.permute(0, 2, 1).reshape(B, C, H, W)
                    x = x + mixed_x
                    x = self.GN_256(x).reshape(B, C, H * W).permute(0, 2, 1)

            return x

        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)
        return x


TopologicalConservationFlowMasking = FCTR
VRWKV_SpatialMix = CGTNSpatialMix
VRWKV_ChannelMix = CGTNChannelMix
Block = CGTNBlock
