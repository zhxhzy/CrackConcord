'''
Author: Zhang Hanxu
[zhxhzy/CrackConcord](https://github.com/zhxhzy/CrackConcord)
'''

# Original author: Hui Liu
# Github: https://github.com/Karl1109
# Email: liuhui1109@stud.tjut.edu.cn, liuhui@ieee.org

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.RGWDConv import RGWDConv


class AGPC(nn.Module):
    def __init__(self, dim, reduction=4, mode='residual'):
        super().__init__()
        mid = max(dim // reduction, 8)
        self.mode = mode

        self.h_proj = nn.Sequential(
            nn.Conv2d(dim, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True)
        )
        self.v_proj = nn.Sequential(
            nn.Conv2d(dim, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True)
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 2, dim, 1, bias=False),
            nn.Sigmoid()
        )

        if mode == 'residual':
            self.gate_coef = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        B, C, H, W = x.shape
        h_stat = x.mean(dim=3, keepdim=True)
        v_stat = x.mean(dim=2, keepdim=True)
        h_stat = self.h_proj(h_stat)
        v_stat = self.v_proj(v_stat)
        h_expand = h_stat.expand(-1, -1, H, W)
        v_expand = v_stat.expand(-1, -1, H, W)
        dir_aware = torch.cat([h_expand, v_expand], dim=1)
        attn = self.fuse(dir_aware)

        if self.mode == 'gate':
            return attn   
        else:
            return x + self.gate_coef * x * attn


class LRBIB(nn.Module):
    def __init__(self, dim, latent_dim=16):
        super().__init__()
        self.main_proj = nn.Sequential(
            nn.Conv2d(dim, latent_dim, 1, bias=False),
            nn.BatchNorm2d(latent_dim)
        )
        self.aux_proj = nn.Sequential(
            nn.Conv2d(dim, latent_dim, 1, bias=False),
            nn.BatchNorm2d(latent_dim)
        )
        self.interact_act = nn.ReLU(inplace=True)
        self.out_proj = nn.Sequential(
            nn.Conv2d(latent_dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid()
        )

    def forward(self, main, aux):
        z_main = self.main_proj(main)          
        z_aux = self.aux_proj(aux)             
        interaction = self.interact_act(z_main * z_aux)  
        refined = self.out_proj(interaction)   
        g = self.gate(torch.cat([main, aux], dim=1))
        return main * g + refined * (1 - g)


class RFRG(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

        mid = max(dim // 8, 4)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(dim, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, 1, 3, padding=1, bias=False),
            nn.Sigmoid()
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, dim, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        x_affine = x * self.gamma + self.beta
        s_attn = self.spatial_gate(x_affine)
        c_attn = self.channel_gate(x_affine)
        return x_affine * s_attn * c_attn + x


class CrossModalEvidenceVerification(nn.Module):
    def __init__(self, dim, hidden=16):
        super().__init__()
        self.main_evidence = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 3, 1)
        )
        self.aux_evidence = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 3, 1)
        )
        self.verify = nn.Sequential(
            nn.Conv2d(dim * 2 + 6, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
            nn.Sigmoid()
        )
        self.refine = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=False)
        )

    def forward(self, main, aux):
        em = self.main_evidence(main)
        ea = self.aux_evidence(aux)
        main_edge = torch.sigmoid(em[:, 0:1])
        aux_edge = torch.sigmoid(ea[:, 0:1])
        main_unc = torch.sigmoid(em[:, 1:2])
        aux_unc = torch.sigmoid(ea[:, 1:2])
        main_rel = torch.sigmoid(em[:, 2:3]) * (1.0 - main_unc)
        aux_rel = torch.sigmoid(ea[:, 2:3]) * (1.0 - aux_unc)
        evidence = torch.cat([main_edge, aux_edge, main_unc, aux_unc, main_rel, aux_rel], dim=1)
        gate = self.verify(torch.cat([main, aux, evidence], dim=1))
        verified_aux = self.refine(aux) * gate * aux_rel
        fused = main + verified_aux
        aux_info = {
            'main_edge': main_edge,
            'aux_edge': aux_edge,
            'main_unc': main_unc,
            'aux_unc': aux_unc,
            'aux_reliability': aux_rel,
            'verify_gate': gate.mean(dim=1, keepdim=True),
        }
        return fused, aux_info


class GraphFlowHead(nn.Module):
    def __init__(self, dim, hidden=32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
        )
        self.edge = nn.Conv2d(hidden, 1, 1)
        self.skeleton = nn.Conv2d(hidden, 1, 1)
        self.endpoint = nn.Conv2d(hidden, 1, 1)
        self.junction = nn.Conv2d(hidden, 1, 1)
        self.flow = nn.Conv2d(hidden, 2, 1)
        self.topology_gate = nn.Sequential(
            nn.Conv2d(hidden + 4, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid()
        )

    def forward(self, feat):
        h = self.stem(feat)
        edge = self.edge(h)
        skel = self.skeleton(h)
        endp = self.endpoint(h)
        junc = self.junction(h)
        flow_raw = self.flow(h)
        flow = F.normalize(flow_raw, dim=1, eps=1e-6)
        topo_prob = torch.cat([torch.sigmoid(edge), torch.sigmoid(skel),
                               torch.sigmoid(endp), torch.sigmoid(junc)], dim=1)
        gate = self.topology_gate(torch.cat([h, topo_prob], dim=1))
        guided_feat = feat * (1.0 + gate)
        topo = {
            'edge': edge,
            'skeleton': skel,
            'endpoint': endp,
            'junction': junc,
            'flow': flow,
            'topology_gate': gate,
        }
        return guided_feat, topo

def normal_init(module, mean=0, std=1, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.normal_(module.weight, mean, std)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)

def constant_init(module, val, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)

class DySample(nn.Module):
    def __init__(self, in_channels, scale=2, style='lp', groups=4, dyscope=False):
        super().__init__()
        self.scale = scale
        self.style = style
        self.groups = groups
        assert style in ['lp', 'pl']
        if style == 'pl':
            assert in_channels >= scale ** 2 and in_channels % scale ** 2 == 0
        assert in_channels >= groups and in_channels % groups == 0

        if style == 'pl':
            in_channels = in_channels // scale ** 2
            out_channels = 2 * groups
        else:
            out_channels = 2 * groups * scale ** 2

        self.offset = nn.Conv2d(in_channels, out_channels, 1)
        normal_init(self.offset, std=0.001)
        if dyscope:
            self.scope = nn.Conv2d(in_channels, out_channels, 1, bias=False)
            constant_init(self.scope, val=0.)

        self.register_buffer('init_pos', self._init_pos())

    def _init_pos(self):
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        return torch.stack(torch.meshgrid([h, h])).transpose(1, 2).repeat(1, self.groups, 1).reshape(1, -1, 1, 1)

    def sample(self, x, offset):
        B, _, H, W = offset.shape
        offset = offset.view(B, 2, -1, H, W)
        coords_h = torch.arange(H) + 0.5
        coords_w = torch.arange(W) + 0.5
        coords = torch.stack(torch.meshgrid([coords_w, coords_h])
                             ).transpose(1, 2).unsqueeze(1).unsqueeze(0).type(x.dtype).to(x.device)
        normalizer = torch.tensor([W, H], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = coords.contiguous()
        coords = F.pixel_shuffle(coords.view(B, -1, H, W), self.scale).view(
            B, 2, -1, self.scale * H, self.scale * W).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        return F.grid_sample(x.reshape(B * self.groups, -1, H, W), coords, mode='bilinear',
                             align_corners=False, padding_mode="border").view(B, -1, self.scale * H, self.scale * W)

    def forward_lp(self, x):
        if hasattr(self, 'scope'):
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward_pl(self, x):
        x_ = F.pixel_shuffle(x, self.scale)
        if hasattr(self, 'scope'):
            offset = F.pixel_unshuffle(self.offset(x_) * self.scope(x_).sigmoid(), self.scale) * 0.5 + self.init_pos
        else:
            offset = F.pixel_unshuffle(self.offset(x_), self.scale) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward(self, x):
        if self.style == 'pl':
            return self.forward_pl(x)
        return self.forward_lp(x)

class MLP(nn.Module):
    def __init__(self, input_dim=256, embed_dim=256):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = self.proj(x)
        return x


class RGCP(nn.Module):

    def __init__(self, num_modalities, embedding_dim):
        super().__init__()
        self.num_modes = num_modalities

        self.main_calibrator = AGPC(64, mode='residual')

        self.cross_gate = nn.ModuleDict({
            f'gate_{i}': AGPC(64, mode='gate') for i in range(3)
        })

        self.CrossModalLDMK_1 = RGWDConv(64, 64, 16)
        self.CrossModalLDMK_2 = RGWDConv(64, 64, 16)
        self.CrossModalLDMK_3 = RGWDConv(64, 64, 16)
        self.CrossModalLDMK_4 = RGWDConv(64, 64, 16)

        self.rfrg_1 = RFRG(64)
        self.rfrg_2 = RFRG(64)
        self.rfrg_3 = RFRG(64)
        self.rfrg_4 = RFRG(64)

        self.embedding_dim = embedding_dim

        self.linear_64 = MLP(input_dim=64, embed_dim=embedding_dim)
        self.conv_pred_8888 = nn.Conv2d(8, 8, 3, 1, 1, groups=2)
        self.conv_pred_8 = nn.Conv2d(8, 1, kernel_size=1)
        self.conv_pred_1 = nn.Conv2d(1, 1, kernel_size=1)
        self.dropout = nn.Dropout(p=0.1)
        self.DySample_C_8 = DySample(embedding_dim, scale=4)

        self.lr_bib_modules = nn.ModuleList([
            LRBIB(dim=64) for _ in range(num_modalities - 1)
        ])

        self.evidence_verifiers = nn.ModuleList([
            CrossModalEvidenceVerification(dim=64) for _ in range(num_modalities - 1)
        ])

        self.graph_flow_head = GraphFlowHead(dim=64, hidden=32)
        self._last_evidence_info = []

        self.rgb_aux_head = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1)
        )
        self.dep_aux_head = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1)
        )

    def _dual_pool_fusion(self, main, aux_feats):

        enhanced_main = main
        fused = enhanced_main
        self._last_evidence_info = []

        for i, feat in enumerate(aux_feats):
            verified_seed, evidence_info = self.evidence_verifiers[i](enhanced_main, feat)
            self._last_evidence_info.append(evidence_info)

            am_feat = self.lr_bib_modules[i](main=enhanced_main, aux=verified_seed)
            am_feat_residual = am_feat

            am_feat_1 = self.CrossModalLDMK_1(x=enhanced_main, aux=am_feat)
            am_feat_1 = self.rfrg_1(am_feat_1)
            am_feat_1 = self.CrossModalLDMK_4(x=am_feat_1, aux=enhanced_main)
            am_feat_1 = self.rfrg_4(am_feat_1)

            am_feat_2 = self.CrossModalLDMK_2(x=enhanced_main, aux=am_feat)
            am_feat_2 = self.rfrg_2(am_feat_2)

            am_feat = am_feat_1 * am_feat_2
            am_feat_3 = self.CrossModalLDMK_3(x=am_feat, aux=enhanced_main)
            am_feat = self.rfrg_3(am_feat_3) + am_feat_residual

            fused = fused + am_feat

        return fused + main

    def forward(self, inputs, *args, **kwargs):
        return_asymmetric_heads = kwargs.get('return_asymmetric_heads', False)
        if len(args) > 0 and isinstance(args[0], bool):
            return_asymmetric_heads = args[0]

        main_feats = inputs[0]
        aux_feats_list = inputs[1:]

        rgb_aux_logits = self.rgb_aux_head(main_feats[0])
        if len(aux_feats_list) > 0 and len(aux_feats_list[0]) > 0:
            dep_aux_logits = self.dep_aux_head(aux_feats_list[0][0])
        else:
            dep_aux_logits = self.dep_aux_head(main_feats[0])

        fused_features = []
        prev_feat = None

        for level in range(2):
            main = main_feats[level]
            if len(aux_feats_list) > 0:
                aux_feats = [aux[level] for aux in aux_feats_list]
                fused = self._dual_pool_fusion(main, aux_feats)
            else:
                fused = main

            if prev_feat is not None and level < 3:
                gate = self.cross_gate[f'gate_{level}'](prev_feat)
                fused = fused * gate + prev_feat * (1 - gate)

            fused_features.append(fused)
            prev_feat = fused

        target_size = fused_features[0].shape[2:]
        aligned_features = []
        for feat in fused_features:
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            aligned_features.append(feat)

        final_feat = sum(aligned_features)

        final_feat, topo_dict = self.graph_flow_head(final_feat)

        b, c, h, w = final_feat.shape
        out = self.linear_64(final_feat.reshape(b, c, h*w).permute(0, 2, 1)).permute(0, 2, 1).reshape(b, self.embedding_dim, h, w)
        out = self.DySample_C_8(out)
        out_c = self.conv_pred_8888(out)
        out_c = self.dropout(out_c)
        x = self.conv_pred_1(self.conv_pred_8(out_c))

        if return_asymmetric_heads:
            rgb_aux_logits = F.interpolate(rgb_aux_logits, size=x.shape[2:], mode='bilinear', align_corners=False)
            dep_aux_logits = F.interpolate(dep_aux_logits, size=x.shape[2:], mode='bilinear', align_corners=False)
            topo_dict = {k: (F.interpolate(v, size=x.shape[2:], mode='bilinear', align_corners=False)
                             if isinstance(v, torch.Tensor) and v.dim() == 4 and v.shape[2:] != x.shape[2:] else v)
                         for k, v in topo_dict.items()}
            if self._last_evidence_info:
                topo_dict['evidence'] = self._last_evidence_info
            return x, (rgb_aux_logits, dep_aux_logits), topo_dict
            
        return x


LD3CF = RGCP
CrossModalWaveletLDMK = RGWDConv
