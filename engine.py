'''
Author: Zhang Hanxu
[zhxhzy/CrackConcord](https://github.com/zhxhzy/CrackConcord)
'''

# Original author: Hui Liu

from typing import Iterable
import torch
from tqdm import tqdm
import math
import sys
import torch.nn.functional as F
import cv2
import numpy as np
import os
import csv
import random
from util.topo_loss import soft_cldice, topo_rampup


def _tensor_to_heatmap(tensor, target_size=None):
    if tensor.dim() == 4:
        tensor = tensor[0]
    hm = torch.mean(tensor.float(), dim=0).detach().cpu().numpy()
    hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
    hm = np.uint8(255 * hm)
    if target_size is not None:
        hm = cv2.resize(hm, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)
    hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    return hm_color


def _tensor_to_rgb_image(tensor):
    if tensor.dim() == 4:
        tensor = tensor[0]
    img = tensor.detach().cpu().float()
    if img.min() < -0.9:
        img = img * 0.5 + 0.5
    elif img.min() < -0.1:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = img * std + mean
    img = img.clamp(0, 1).numpy()
    img = np.uint8(img.transpose(1, 2, 0) * 255)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def _get_short_name(image_path):
    if isinstance(image_path, (list, tuple)):
        image_path = image_path[0]
    return os.path.splitext(os.path.basename(image_path))[0]


def save_training_heatmaps(rgb_tensor, modal_feature_dict, modal_names,
                           save_folder, filename, stage_label=""):
    os.makedirs(save_folder, exist_ok=True)
    rgb_img = _tensor_to_rgb_image(rgb_tensor)
    target_h, target_w = rgb_img.shape[:2]
    panels = [rgb_img.copy()]
    cv2.putText(panels[0], "RGB", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(panels[0], "RGB", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 1, cv2.LINE_AA)
    for idx in sorted(modal_feature_dict.keys()):
        feat = modal_feature_dict[idx]
        hm = _tensor_to_heatmap(feat, target_size=(target_h, target_w))
        label = modal_names[idx] if idx < len(modal_names) else f"M{idx}"
        if stage_label:
            label = f"{label}({stage_label})"
        cv2.putText(hm, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(hm, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(hm)
    combined = cv2.hconcat(panels)
    cv2.imwrite(os.path.join(save_folder, filename), combined)


def save_fusion_heatmap(rgb_tensor, fusion_feature, save_folder, filename,
                        stage_label="LD3CF_Fusion"):
    os.makedirs(save_folder, exist_ok=True)
    rgb_img = _tensor_to_rgb_image(rgb_tensor)
    target_h, target_w = rgb_img.shape[:2]
    cv2.putText(rgb_img, "RGB", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(rgb_img, "RGB", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 1, cv2.LINE_AA)
    hm = _tensor_to_heatmap(fusion_feature, target_size=(target_h, target_w))
    cv2.putText(hm, stage_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(hm, stage_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 1, cv2.LINE_AA)
    combined = cv2.hconcat([rgb_img, hm])
    cv2.imwrite(os.path.join(save_folder, filename), combined)


def save_heatmap(tensor, folder, filename):
    os.makedirs(folder, exist_ok=True)
    if tensor.dim() == 4:
        tensor = tensor[0]
    heatmap = torch.mean(tensor.float(), dim=0).detach().cpu().numpy()
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(folder, filename), heatmap)


def save_combined_heatmaps(tensor_list, labels, folder, filename):
    os.makedirs(folder, exist_ok=True)
    heatmaps = []
    for i, tensor in enumerate(tensor_list):
        if tensor.dim() == 4:
            tensor = tensor[0]
        hm = torch.mean(tensor.float(), dim=0).detach().cpu().numpy()
        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
        hm = np.uint8(255 * hm)
        hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
        cv2.putText(hm_color, labels[i], (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(hm_color, labels[i], (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (255, 255, 255), 2, cv2.LINE_AA)
        heatmaps.append(hm_color)
    combined_img = cv2.hconcat(heatmaps)
    cv2.imwrite(os.path.join(folder, filename), combined_img)

FIXED_VIS_IMAGE_NAMES = {
    "bitumen_0ddfef",
    "concrete_0fa60f",
    "concrete_1c9824",
    "bitumen_49d6a5",
    "runway_516ca3",
    "runway_aa4e3e",
    "bitumen_0edb1a",
    "bitumen_1be486",
    "bitumen_3c5199",
}


def _normalize_img_name(path_or_name):
    if isinstance(path_or_name, (list, tuple)):
        path_or_name = path_or_name[0]
    path_or_name = str(path_or_name)
    return os.path.splitext(os.path.basename(path_or_name))[0]


def _get_batch_image_names(image_path, batch_size):
    if isinstance(image_path, (list, tuple)):
        names = [_normalize_img_name(p) for p in image_path]
    else:
        names = [_normalize_img_name(image_path)]

    if len(names) < batch_size:
        names = names + [f"unknown_{i}" for i in range(len(names), batch_size)]

    return names[:batch_size]


def _select_batch_tensor(tensor, sample_idx):
    if tensor is None:
        return None
    if isinstance(tensor, torch.Tensor) and tensor.dim() == 4:
        return tensor[sample_idx:sample_idx + 1]
    return tensor


def _put_label(img, label):
    img = img.copy()
    cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _prob_to_heatmap(prob, target_size=None):
    if prob.dim() == 4:
        prob = prob[0]
    if prob.dim() == 3:
        prob = torch.mean(prob.float(), dim=0)

    arr = prob.detach().cpu().float().numpy()
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    arr = np.uint8(255 * arr)

    if target_size is not None:
        arr = cv2.resize(arr, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)

    return cv2.applyColorMap(arr, cv2.COLORMAP_JET)


def _band_map_to_color(mask_conf, mask_ambig, mask_uncert, target_size=None):
    if mask_conf.dim() == 4:
        mask_conf = mask_conf[0, 0]
    if mask_ambig.dim() == 4:
        mask_ambig = mask_ambig[0, 0]
    if mask_uncert.dim() == 4:
        mask_uncert = mask_uncert[0, 0]

    m_conf = mask_conf.detach().cpu().numpy().astype(np.uint8)
    m_ambig = mask_ambig.detach().cpu().numpy().astype(np.uint8)
    m_uncert = mask_uncert.detach().cpu().numpy().astype(np.uint8)

    band_map = np.zeros((*m_conf.shape, 3), dtype=np.uint8)
    band_map[m_conf == 1] = [0, 200, 0]
    band_map[m_ambig == 1] = [0, 200, 255]
    band_map[m_uncert == 1] = [200, 0, 0]

    if target_size is not None:
        band_map = cv2.resize(band_map, (target_size[1], target_size[0]), interpolation=cv2.INTER_NEAREST)

    return band_map


def save_fixed_teacher_student_visualization(
        rgb_tensor,
        teacher_prob,
        student_prob,
        t_rgb_prob,
        t_dep_prob,
        t_fused_prob,
        confidence,
        mask_conf,
        mask_ambig,
        mask_uncert,
        gate_dep_to_rgb,
        gate_rgb_to_dep,
        save_folder,
        img_name,
        epoch):
    os.makedirs(save_folder, exist_ok=True)

    rgb_img = _tensor_to_rgb_image(rgb_tensor)
    target_h, target_w = rgb_img.shape[:2]
    target_size = (target_h, target_w)

    teacher_hm = _prob_to_heatmap(teacher_prob, target_size)
    student_hm = _prob_to_heatmap(student_prob, target_size)
    diff_hm = _prob_to_heatmap(torch.abs(teacher_prob - student_prob), target_size)

    pred_panels = [
        _put_label(rgb_img, "RGB"),
        _put_label(teacher_hm, "Teacher"),
        _put_label(student_hm, "Student"),
        _put_label(diff_hm, "AbsDiff"),
    ]
    cv2.imwrite(
        os.path.join(save_folder, f"{img_name}_epoch{epoch}_prediction.png"),
        cv2.hconcat(pred_panels)
    )

    t_rgb_hm = _prob_to_heatmap(t_rgb_prob, target_size)
    t_dep_hm = _prob_to_heatmap(t_dep_prob, target_size)
    t_fused_hm = _prob_to_heatmap(t_fused_prob, target_size)
    s_fused_hm = _prob_to_heatmap(student_prob, target_size)

    modal_panels = [
        _put_label(rgb_img, "RGB"),
        _put_label(t_rgb_hm, "T_RGB"),
        _put_label(t_dep_hm, "T_Depth"),
        _put_label(t_fused_hm, "T_Fused"),
        _put_label(s_fused_hm, "S_Fused"),
    ]
    cv2.imwrite(
        os.path.join(save_folder, f"{img_name}_epoch{epoch}_modality.png"),
        cv2.hconcat(modal_panels)
    )

    conf_hm = _prob_to_heatmap(confidence, target_size)
    band_color = _band_map_to_color(mask_conf, mask_ambig, mask_uncert, target_size)
    dep2rgb_hm = _prob_to_heatmap(gate_dep_to_rgb, target_size)
    rgb2dep_hm = _prob_to_heatmap(gate_rgb_to_dep, target_size)

    enpc_panels = [
        _put_label(rgb_img, "RGB"),
        _put_label(conf_hm, "Confidence"),
        _put_label(band_color, "BandMap"),
        _put_label(dep2rgb_hm, "Dep_to_RGB"),
        _put_label(rgb2dep_hm, "RGB_to_Dep"),
    ]
    cv2.imwrite(
        os.path.join(save_folder, f"{img_name}_epoch{epoch}_cgmd.png"),
        cv2.hconcat(enpc_panels)
    )


def consistency_dice_loss(inputs, targets, smooth=1e-5):
    inputs = inputs.view(-1)
    targets = targets.view(-1)
    intersection = (inputs * targets).sum()
    dice = (2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)
    return 1 - dice


def get_current_consistency_weight(epoch, max_consistency, rampup_length=20):
    if rampup_length == 0:
        return max_consistency
    if epoch < rampup_length:
        p = max(0.0, float(epoch)) / float(rampup_length)
        p = 1.0 - p
        return max_consistency * math.exp(-5.0 * p * p)
    else:
        return max_consistency


def update_ema_variables(model, ema_model, alpha, global_step, forced_alpha=None):
    step_alpha = min(1 - 1 / (global_step + 1), alpha)
    actual_alpha = forced_alpha if forced_alpha is not None else step_alpha
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(actual_alpha).add_(param.data, alpha=1 - actual_alpha)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.data.copy_(buffer.data)


def _collect_aux_recon_loss(net):
    l_recon = 0.0
    l_consist = 0.0
    valid_mods = 0
    consist_mods = 0
    for module in net.modules():
        if hasattr(module, '_aux_recon_info') and module._aux_recon_info is not None:
            info = module._aux_recon_info
            pred_features = info['pred_features']
            orig_features = info['orig_features']
            l_recon += F.mse_loss(pred_features, orig_features.detach())
            valid_mods += 1

            if 'branch_a' in info and 'branch_b' in info:
                l_consist += F.mse_loss(info['branch_a'], info['branch_b'].detach())
                consist_mods += 1

            module._aux_recon_info = None

    if valid_mods > 0:
        l_recon = l_recon / valid_mods
    else:
        l_recon = torch.tensor(0.0, device=next(net.parameters()).device)

    if consist_mods > 0:
        l_consist = l_consist / consist_mods
    else:
        l_consist = torch.tensor(0.0, device=next(net.parameters()).device)

    return l_recon, l_consist


def _do_clean_vis_forward(model, imgs_list, capture_config, visualized_features):
    was_training = model.training
    model.eval()
    visualized_features.clear()
    capture_config["enabled"] = True
    with torch.no_grad():
        _ = model(imgs_list)
    capture_config["enabled"] = False
    for module in model.modules():
        if hasattr(module, '_aux_recon_info'):
            module._aux_recon_info = None
    if was_training:
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()


def _init_heatmap_csv(epoch):
    csv_path = f"vis/epoch_{epoch}/heatmap_index.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'original_image', 'epoch', 'batch_idx', 'tag', 'stage'])
    return csv_path


def _append_heatmap_csv(csv_path, filename, original_image, epoch, batch_idx, tag, stage):
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([filename, original_image, epoch, batch_idx, tag, stage])


def compute_confidence_map(prob):
    return 2.0 * torch.abs(prob - 0.5)


def adaptive_confidence_thresholds(confidence, epoch=0, total_epochs=65, low_pct=30, high_pct=70):
    progress = min(1.0, epoch / max(1, total_epochs * 0.5))
    anneal = 0.5 * (1.0 - math.cos(math.pi * progress))

    tau_low_init, tau_high_init = 0.10, 0.90
    tau_low_final, tau_high_final = 0.30, 0.70

    tau_low = tau_low_init + (tau_low_final - tau_low_init) * anneal
    tau_high = tau_high_init + (tau_high_final - tau_high_init) * anneal

    return torch.tensor(tau_low, device=confidence.device), torch.tensor(tau_high, device=confidence.device)


def confidence_separation(confidence, tau_low, tau_high):
    mask_conf = confidence > tau_high
    mask_uncert = confidence < tau_low
    mask_ambig = (~mask_conf) & (~mask_uncert)

    return mask_conf, mask_ambig, mask_uncert


def pseudo_label_loss(student_prob, teacher_prob, mask):
    n = mask.float().sum()
    if n < 2:
        return torch.tensor(0.0, device=student_prob.device, requires_grad=True)
    teacher_hard = (teacher_prob.detach() > 0.5).float()
    bce = F.binary_cross_entropy(
        student_prob.clamp(1e-7, 1 - 1e-7), teacher_hard, reduction='none')
    return (bce * mask.float()).sum() / n


def soft_distillation_loss(student_prob, teacher_prob, mask):
    n = mask.float().sum()
    if n < 2:
        return torch.tensor(0.0, device=student_prob.device, requires_grad=True)
    mse = F.mse_loss(student_prob, teacher_prob.detach(), reduction='none')
    return (mse * mask.float()).sum() / n


def entropy_penalty_loss(student_prob, mask):
    n = mask.float().sum()
    if n < 2:
        return torch.tensor(0.0, device=student_prob.device, requires_grad=True)
    p = student_prob.clamp(1e-7, 1 - 1e-7)
    ent = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
    return (ent * mask.float()).sum() / n


def _unpack_graph_outputs(outputs):
    topo = None
    if isinstance(outputs, tuple):
        if len(outputs) >= 3 and isinstance(outputs[2], dict):
            fused, heads, topo = outputs[0], outputs[1], outputs[2]
        elif len(outputs) >= 2:
            fused, heads = outputs[0], outputs[1]
        else:
            fused, heads = outputs[0], None
    else:
        fused, heads = outputs, None
    if isinstance(fused, tuple):
        fused = fused[0]
    if isinstance(heads, (list, tuple)) and len(heads) >= 2:
        rgb, dep = heads[0], heads[1]
    else:
        rgb, dep = fused, fused
    return fused, rgb, dep, topo


def _resize_like(x, ref):
    if x is None:
        return None
    return F.interpolate(x, size=ref.shape[2:], mode='bilinear', align_corners=False) if x.shape[2:] != ref.shape[2:] else x


def _soft_erode(x):
    return torch.min(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def _soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def _soft_skeleton(x, iters=8):
    x = x.clamp(0, 1)
    skel = F.relu(x - _soft_dilate(_soft_erode(x)))
    for _ in range(max(1, int(iters))):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_dilate(_soft_erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel.clamp(0, 1)


def _degree_map(x):
    kernel = torch.ones(1, 1, 3, 3, device=x.device, dtype=x.dtype)
    kernel[:, :, 1, 1] = 0
    return F.conv2d(x, kernel, padding=1)


def _target_graph_from_mask(mask, iters=8):
    y = mask.float().clamp(0, 1)
    skel = _soft_skeleton(y, iters=iters)
    hard = (skel > 0.35).float()
    deg = _degree_map(hard)
    endpoint = ((deg <= 1.5).float() * hard).detach()
    junction = ((deg >= 3.0).float() * hard).detach()
    sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], device=y.device, dtype=y.dtype).view(1,1,3,3) / 8.0
    sobel_y = sobel_x.transpose(2, 3)
    gx, gy = F.conv2d(y, sobel_x, padding=1), F.conv2d(y, sobel_y, padding=1)
    tangent = F.normalize(torch.cat([-gy, gx], dim=1), dim=1, eps=1e-6).detach()
    return {'edge': y.detach(), 'skeleton': skel.detach(), 'endpoint': endpoint, 'junction': junction, 'flow': tangent}


def graph_first_supervised_loss(topo_dict, target_mask, args):
    if topo_dict is None or getattr(args, 'graph_weight', 0.0) <= 0:
        return torch.tensor(0.0, device=target_mask.device), {}
    graph_t = _target_graph_from_mask(target_mask, iters=getattr(args, 'topo_iters', 8))
    losses, stats = [], {}
    for key, weight in [('edge',0.5), ('skeleton',1.0), ('endpoint',1.5), ('junction',1.5)]:
        if key in topo_dict:
            pred = _resize_like(topo_dict[key], target_mask)
            losses.append(weight * F.binary_cross_entropy_with_logits(pred, graph_t[key]))
            stats[f'g_{key}'] = float(torch.sigmoid(pred).mean().detach().cpu())
    if 'flow' in topo_dict:
        flow = _resize_like(topo_dict['flow'], target_mask)
        cosine = (flow * graph_t['flow']).sum(dim=1, keepdim=True).abs()
        support = graph_t['skeleton']
        losses.append(getattr(args, 'flow_weight', 0.1) * ((1.0 - cosine) * support).sum() / (support.sum() + 1e-6))
    if not losses:
        return torch.tensor(0.0, device=target_mask.device), stats
    return getattr(args, 'graph_weight', 0.2) * sum(losses), stats


def topology_uncertainty_exploration_loss(student_outputs, teacher_outputs, epoch, args):
    w = getattr(args, 'tue_weight', 0.0)
    if w <= 0 or epoch < getattr(args, 'tue_start', 3):
        return torch.tensor(0.0, device=args.device), {'tue_support': 0.0, 'tue_unc': 0.0}
    s_fused, _, _, s_topo = _unpack_graph_outputs(student_outputs)
    t_fused, _, _, t_topo = _unpack_graph_outputs(teacher_outputs)
    if s_topo is None or t_topo is None:
        return torch.tensor(0.0, device=s_fused.device), {'tue_support': 0.0, 'tue_unc': 0.0}
    p_t = torch.sigmoid(t_fused).detach()
    uncertainty = 1.0 - compute_confidence_map(p_t)
    t_skel = torch.sigmoid(_resize_like(t_topo['skeleton'], s_fused)).detach() if 'skeleton' in t_topo else _soft_skeleton(p_t, getattr(args, 'topo_iters', 8))
    critical = (uncertainty * (0.5 * t_skel + 0.5 * _soft_dilate(t_skel))).detach()
    critical = (critical / (critical.mean(dim=(2,3), keepdim=True) + 1e-6)).clamp(0.0, getattr(args, 'tue_max_weight', 3.0))
    loss, n = torch.tensor(0.0, device=s_fused.device), 0
    for key in ['edge', 'skeleton', 'endpoint', 'junction']:
        if key in s_topo and key in t_topo:
            bce = F.binary_cross_entropy_with_logits(_resize_like(s_topo[key], s_fused), torch.sigmoid(_resize_like(t_topo[key], s_fused)).detach(), reduction='none')
            loss = loss + (bce * critical).mean(); n += 1
    if 'flow' in s_topo and 'flow' in t_topo:
        cos = (_resize_like(s_topo['flow'], s_fused) * _resize_like(t_topo['flow'], s_fused).detach()).sum(dim=1, keepdim=True).abs()
        loss = loss + getattr(args, 'tue_flow_weight', 0.1) * ((1.0 - cos) * critical).mean(); n += 1
    if n == 0:
        return torch.tensor(0.0, device=s_fused.device), {'tue_support': 0.0, 'tue_unc': uncertainty.mean().item()}
    return w * loss / n, {'tue_support': float((critical > 1.0).float().mean().detach().cpu()), 'tue_unc': uncertainty.mean().item()}

def compute_enpc_loss(student_outputs, teacher_outputs, epoch, args):
    s_fused_logits, s_rgb_logits, s_dep_logits, _ = _unpack_graph_outputs(student_outputs)
    t_fused_logits, t_rgb_logits, t_dep_logits, _ = _unpack_graph_outputs(teacher_outputs)

    p_s_fused = torch.sigmoid(s_fused_logits)
    p_s_rgb = torch.sigmoid(s_rgb_logits)
    p_s_dep = torch.sigmoid(s_dep_logits)

    p_t_fused = torch.sigmoid(t_fused_logits).detach()
    p_t_rgb = torch.sigmoid(t_rgb_logits).detach()
    p_t_dep = torch.sigmoid(t_dep_logits).detach()

    c_fused = 2.0 * torch.abs(p_t_fused - 0.5)
    c_rgb = 2.0 * torch.abs(p_t_rgb - 0.5)
    c_dep = 2.0 * torch.abs(p_t_dep - 0.5)


    gate_dep_to_rgb = (1.0 - c_fused) * c_dep * (p_t_dep > 0.5).float()
    gate_rgb_to_dep = (1.0 - c_fused) * c_rgb * (p_t_rgb > 0.5).float()


    mse_fused = F.mse_loss(p_s_fused, p_t_fused, reduction='none')
    loss_distill_fused = (c_fused * mse_fused).mean()

    loss_cross_rgb = (gate_dep_to_rgb * F.binary_cross_entropy(p_s_rgb.clamp(1e-6, 1-1e-6), (p_t_dep > 0.5).float(), reduction='none')).mean()
    loss_cross_fused_by_dep = (gate_dep_to_rgb * F.binary_cross_entropy(p_s_fused.clamp(1e-6, 1-1e-6), (p_t_dep > 0.5).float(), reduction='none')).mean()

    loss_cross_dep = (gate_rgb_to_dep * F.binary_cross_entropy(p_s_dep.clamp(1e-6, 1-1e-6), (p_t_rgb > 0.5).float(), reduction='none')).mean()
    loss_cross_fused_by_rgb = (gate_rgb_to_dep * F.binary_cross_entropy(p_s_fused.clamp(1e-6, 1-1e-6), (p_t_rgb > 0.5).float(), reduction='none')).mean()

    c_unions = torch.max(c_rgb, c_dep)
    chaos_mask = (1.0 - c_fused) * (1.0 - c_unions)

    p_clamp = p_s_fused.clamp(1e-7, 1 - 1e-7)
    entropy = -(p_clamp * torch.log(p_clamp) + (1 - p_clamp) * torch.log(1 - p_clamp))
    loss_entropy = (chaos_mask * entropy).mean()

    enpc_weight = getattr(args, 'cgmd_weight', 1.0)

    loss_enpc = enpc_weight * (
        loss_distill_fused +
        0.5 * (loss_cross_rgb + loss_cross_fused_by_dep) +
        0.5 * (loss_cross_dep + loss_cross_fused_by_rgb) +
        0.1 * loss_entropy
    )

    tau_low, tau_high = adaptive_confidence_thresholds(
        c_fused, epoch=epoch, total_epochs=getattr(args, 'epochs', 65)
    )
    mask_conf, mask_ambig, mask_uncert = confidence_separation(c_fused, tau_low, tau_high)
    loss_dict = {
        'distill': loss_distill_fused.item(),
        'cross_dep_to_rgb': loss_cross_rgb.item(),
        'cross_rgb_to_dep': loss_cross_dep.item(),
        'entropy': loss_entropy.item(),
        'mean_c_fused': c_fused.mean().item(),
        'mean_c_rgb': c_rgb.mean().item(),
        'mean_c_dep': c_dep.mean().item(),
        'conf_ratio': mask_conf.float().mean().item(),
        'ambig_ratio': mask_ambig.float().mean().item(),
        'uncert_ratio': mask_uncert.float().mean().item(),
        'tau_low': tau_low.item(),
        'tau_high': tau_high.item(),
    }

    return loss_enpc, loss_dict


def compute_confidence_guided_topology_loss(student_outputs, teacher_outputs, epoch, args):
    pseudo_topo_weight = getattr(args, 'pseudo_topo_weight', 0.0)
    if pseudo_topo_weight <= 0 or epoch < getattr(args, 'pseudo_topo_start', 0):
        zero = torch.tensor(0.0, device=args.device)
        return zero, {'support_ratio': 0.0, 'mean_weight': 0.0}

    s_fused_logits, _, _, _ = _unpack_graph_outputs(student_outputs)
    t_fused_logits, t_rgb_logits, t_dep_logits, _ = _unpack_graph_outputs(teacher_outputs)

    student_prob = torch.sigmoid(s_fused_logits)
    teacher_fused_prob = torch.sigmoid(t_fused_logits).detach()
    teacher_rgb_prob = torch.sigmoid(t_rgb_logits).detach()
    teacher_dep_prob = torch.sigmoid(t_dep_logits).detach()

    c_fused = compute_confidence_map(teacher_fused_prob)
    c_rgb = compute_confidence_map(teacher_rgb_prob)
    c_dep = compute_confidence_map(teacher_dep_prob)

    conf_thr = getattr(args, 'pseudo_topo_conf', 0.7)
    support_mask = (
        ((c_fused > conf_thr) & (teacher_fused_prob > 0.5)) |
        ((c_rgb > conf_thr) & (teacher_rgb_prob > 0.5)) |
        ((c_dep > conf_thr) & (teacher_dep_prob > 0.5))
    ).float()

    if support_mask.sum() < 8:
        zero = torch.tensor(0.0, device=args.device)
        return zero, {
            'support_ratio': support_mask.mean().item(),
            'mean_weight': 0.0,
        }

    teacher_consensus = (
        0.5 * teacher_fused_prob +
        0.25 * teacher_rgb_prob +
        0.25 * teacher_dep_prob
    )
    weight_map = torch.maximum(c_fused, torch.maximum(c_rgb, c_dep)) * support_mask

    topo_student = (student_prob * weight_map).clamp(0.0, 1.0)
    topo_teacher = (teacher_consensus * weight_map).clamp(0.0, 1.0)
    loss_topo_pseudo = soft_cldice(
        topo_student,
        topo_teacher,
        iters=getattr(args, 'topo_iters', 10)
    )

    return pseudo_topo_weight * loss_topo_pseudo, {
        'support_ratio': support_mask.mean().item(),
        'mean_weight': weight_map.mean().item(),
    }

def save_enpc_heatmaps(confidence, mask_conf, mask_ambig, mask_uncert, epoch, batch_idx):
    folder = f"vis/epoch_{epoch}/CGMD"
    os.makedirs(folder, exist_ok=True)

    if confidence.dim() == 4:
        conf_vis = confidence[0, 0]
    else:
        conf_vis = confidence
    conf_np = conf_vis.detach().cpu().numpy()
    conf_np = np.uint8(255 * conf_np)
    conf_color = cv2.applyColorMap(conf_np, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(folder, f"confidence_batch{batch_idx}.png"), conf_color)

    def to_np(t, idx=0):
        if t.dim() == 4:
            return t[idx, 0].detach().cpu().numpy().astype(np.uint8)
        return t.detach().cpu().numpy().astype(np.uint8)

    m_conf = to_np(mask_conf)
    m_ambig = to_np(mask_ambig)
    m_uncert = to_np(mask_uncert)

    band_map = np.zeros((*m_conf.shape, 3), dtype=np.uint8)
    band_map[m_conf == 1] = [0, 200, 0]
    band_map[m_ambig == 1] = [0, 200, 255]
    band_map[m_uncert == 1] = [200, 0, 0]

    cv2.putText(band_map, "Green=Confident", (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (255, 255, 255), 1)
    cv2.putText(band_map, "Orange=Ambiguous", (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (255, 255, 255), 1)
    cv2.putText(band_map, "Blue=Uncertain", (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(folder, f"band_map_batch{batch_idx}.png"), band_map)


def _save_captured_heatmaps(visualized_features, rgb_tensor, modal_names,
                            epoch, batch_idx, tag, img_name="", csv_path=None):
    base_folder = f"vis/epoch_{epoch}/{tag}"

    max_level = 4
    for level in range(max_level):
        modal_feats = {}
        for m_idx in range(len(modal_names)):
            key = f"SSRU_m{m_idx}_lvl{level}"
            if key in visualized_features and len(visualized_features[key]) > 0:
                modal_feats[m_idx] = visualized_features[key][0]
        if len(modal_feats) > 0:
            fname = f"{img_name}_batch{batch_idx}_level{level}.png"
            save_training_heatmaps(
                rgb_tensor=rgb_tensor,
                modal_feature_dict=modal_feats,
                modal_names=modal_names,
                save_folder=os.path.join(base_folder, "1_SSRU"),
                filename=fname, stage_label="SSRU",
            )
            if csv_path:
                _append_heatmap_csv(csv_path, fname, img_name, epoch, batch_idx, tag, "SSRU")

    if "LD3CF_Fusion" in visualized_features and len(visualized_features["LD3CF_Fusion"]) > 0:
        for f_idx, feat in enumerate(visualized_features["LD3CF_Fusion"]):
            fname = f"{img_name}_batch{batch_idx}_fuse{f_idx}.png"
            save_fusion_heatmap(
                rgb_tensor=rgb_tensor,
                fusion_feature=feat,
                save_folder=os.path.join(base_folder, "2_LD3CF_Fusion"),
                filename=fname, stage_label="LD3CF",
            )
            if csv_path:
                _append_heatmap_csv(csv_path, fname, img_name, epoch, batch_idx, tag, "LD3CF")


def train_one_epoch(
        model: torch.nn.Module,
        teacher_model: torch.nn.Module,
        criterion: torch.nn.Module,
        labeled_loader: Iterable,
        unlabeled_loader: Iterable,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        args=None,
        logger=None,
        capture_config: dict = None,
        visualized_features: dict = None,
):
    model.train()
    teacher_model.eval()

    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
    for m in teacher_model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()

    criterion.train()
    model.to(args.device)
    teacher_model.to(args.device)
    criterion.to(args.device)

    modal_num = len(args.modals)
    try:
        total_len = len(unlabeled_loader)
    except:
        total_len = len(unlabeled_loader.dataloader) if hasattr(unlabeled_loader, 'dataloader') else 0

    pbar = tqdm(total=total_len, desc=f"ENPC Epoch {epoch}")


    heatmap_enabled = (capture_config is not None and visualized_features is not None and epoch > 30)
    csv_path = None
    if heatmap_enabled:
        all_indices = list(range(total_len))
        half_count = max(1, total_len // 2)
        heatmap_save_indices = set(random.sample(all_indices, half_count))
        csv_path = _init_heatmap_csv(epoch)
    else:
        heatmap_save_indices = set()

    def _extract_fused_logits(output):
        return _unpack_graph_outputs(output)[0]

    epoch_loss_seg = 0.0
    epoch_loss_enpc = 0.0
    epoch_loss_recon = 0.0
    epoch_loss_consist = 0.0
    epoch_loss_topo = 0.0
    epoch_loss_pseudo_topo = 0.0
    epoch_loss_tue = 0.0
    epoch_loss_graph = 0.0
    epoch_n_conf = 0.0
    epoch_n_ambig = 0.0
    epoch_n_uncert = 0.0

    for i, (labeled_data, unlabeled_data) in enumerate(zip(labeled_loader, unlabeled_loader)):

        should_save_heatmap = heatmap_enabled and (i in heatmap_save_indices)

        labeled_imgs = []
        for m_idx in range(modal_num):
            labeled_imgs.append(labeled_data[args.modals[m_idx]].to(args.device))
        targets = labeled_data['label'].to(args.device)

        outputs = model(labeled_imgs)
        output_fused = _extract_fused_logits(outputs)
        loss_seg = criterion(output_fused, targets.float())

        topo_w = topo_rampup(epoch,
                             getattr(args, 'topo_weight', 0.0),
                             getattr(args, 'topo_warmup', 10))
        loss_topo = torch.tensor(0.0, device=args.device)
        if topo_w > 0:
            pred_prob = torch.sigmoid(
                F.interpolate(output_fused, size=targets.shape[2:],
                              mode='bilinear', align_corners=False)
            )
            loss_topo = soft_cldice(pred_prob, targets.float(),
                                    iters=getattr(args, 'topo_iters', 10))
            loss_seg = loss_seg + topo_w * loss_topo

        loss_graph, graph_stats = graph_first_supervised_loss(
            _unpack_graph_outputs(outputs)[3], targets.float(), args
        )
        loss_seg = loss_seg + loss_graph

        loss_recon_labeled, loss_consist_labeled = _collect_aux_recon_loss(model)

        if should_save_heatmap:
            img_name = _get_short_name(labeled_data.get('image_path', f'batch{i}'))
            _do_clean_vis_forward(model, labeled_imgs, capture_config, visualized_features)
            _save_captured_heatmaps(
                visualized_features=visualized_features,
                rgb_tensor=labeled_imgs[0],
                modal_names=args.modals,
                epoch=epoch, batch_idx=i, tag="labeled",
                img_name=img_name, csv_path=csv_path,
            )
            visualized_features.clear()


        weak_imgs = []
        strong_imgs = []
        for m_idx in range(modal_num):
            modal_name = args.modals[m_idx]
            weak_imgs.append(unlabeled_data[modal_name].to(args.device))
            strong_key = modal_name + '_strong'
            if strong_key in unlabeled_data:
                strong_imgs.append(unlabeled_data[strong_key].to(args.device))
            else:
                strong_imgs.append(unlabeled_data[modal_name].to(args.device))

        with torch.no_grad():
            t_outputs_all = teacher_model(weak_imgs, return_asymmetric_heads=True)

        s_outputs_all = model(strong_imgs, return_asymmetric_heads=True)

        def match_size(target_logits, reference):
            if target_logits.shape[2:] != reference.shape[2:]:
                return F.interpolate(target_logits, size=reference.shape[2:], mode='bilinear', align_corners=False)
            return target_logits

        t_fused_raw, t_rgb_raw, t_dep_raw, t_topo_raw = _unpack_graph_outputs(t_outputs_all)
        s_fused_raw, s_rgb_raw, s_dep_raw, s_topo_raw = _unpack_graph_outputs(s_outputs_all)

        ref_shape = s_fused_raw
        if t_topo_raw is not None:
            t_topo_raw = {k: (match_size(v, ref_shape) if isinstance(v, torch.Tensor) and v.dim() == 4 else v)
                          for k, v in t_topo_raw.items()}
        t_outputs_aligned = (match_size(t_fused_raw, ref_shape), (match_size(t_rgb_raw, ref_shape), match_size(t_dep_raw, ref_shape)), t_topo_raw)
        s_outputs_aligned = (s_fused_raw, (s_rgb_raw, s_dep_raw), s_topo_raw)

        try:
            cons_w = get_current_consistency_weight(epoch, args.consistency)
        except:
            cons_w = args.consistency

        loss_enpc_raw, loss_dict = compute_enpc_loss(
            student_outputs=s_outputs_aligned,
            teacher_outputs=t_outputs_aligned,
            epoch=epoch,
            args=args
        )
        loss_enpc = loss_enpc_raw * cons_w

        loss_recon_unlabeled, loss_consist_unlabeled = _collect_aux_recon_loss(model)

        teacher_prob = torch.sigmoid(t_outputs_aligned[0])
        student_prob = torch.sigmoid(s_outputs_aligned[0])
        loss_topo_pseudo, pseudo_topo_stats = compute_confidence_guided_topology_loss(
            student_outputs=s_outputs_aligned,
            teacher_outputs=t_outputs_aligned,
            epoch=epoch,
            args=args,
        )
        loss_topo_pseudo = loss_topo_pseudo * cons_w

        loss_tue, tue_stats = topology_uncertainty_exploration_loss(
            student_outputs=s_outputs_aligned, teacher_outputs=t_outputs_aligned, epoch=epoch, args=args
        )
        loss_tue = loss_tue * cons_w

        if should_save_heatmap:
            img_name = _get_short_name(unlabeled_data.get('image_path', f'batch{i}'))
            _do_clean_vis_forward(model, strong_imgs, capture_config, visualized_features)
            _save_captured_heatmaps(
                visualized_features=visualized_features,
                rgb_tensor=strong_imgs[0],
                modal_names=args.modals,
                epoch=epoch, batch_idx=i, tag="unlabeled",
                img_name=img_name, csv_path=csv_path,
            )
            visualized_features.clear()

        if i == 0:
            try:
                save_combined_heatmaps([teacher_prob, student_prob],
                                      ['Teacher', 'Student'],
                                      f'vis/epoch_{epoch}/MeanTeacher',
                                      f'teacher_student_batch{i}.png')
            except:
                pass

        try:
            with torch.no_grad():
                batch_size = teacher_prob.shape[0]
                image_paths = unlabeled_data.get('image_path', [f'batch{i}_{j}' for j in range(batch_size)])
                batch_img_names = _get_batch_image_names(image_paths, batch_size)

                t_fused_prob = torch.sigmoid(t_outputs_aligned[0]).detach()
                t_rgb_prob = torch.sigmoid(t_outputs_aligned[1][0]).detach()
                t_dep_prob = torch.sigmoid(t_outputs_aligned[1][1]).detach()
                s_fused_prob = torch.sigmoid(s_outputs_aligned[0]).detach()

                c_fused = compute_confidence_map(t_fused_prob)
                c_rgb = compute_confidence_map(t_rgb_prob)
                c_dep = compute_confidence_map(t_dep_prob)

                tau_low, tau_high = adaptive_confidence_thresholds(
                    c_fused, epoch=epoch, total_epochs=getattr(args, 'epochs', 65)
                )
                mask_conf, mask_ambig, mask_uncert = confidence_separation(c_fused, tau_low, tau_high)

                gate_dep_to_rgb = (1.0 - c_fused) * c_dep * (t_dep_prob > 0.5).float()
                gate_rgb_to_dep = (1.0 - c_fused) * c_rgb * (t_rgb_prob > 0.5).float()

                for sample_idx, img_name in enumerate(batch_img_names):
                    if img_name not in FIXED_VIS_IMAGE_NAMES:
                        continue

                    save_fixed_teacher_student_visualization(
                        rgb_tensor=_select_batch_tensor(weak_imgs[0], sample_idx),
                        teacher_prob=_select_batch_tensor(t_fused_prob, sample_idx),
                        student_prob=_select_batch_tensor(s_fused_prob, sample_idx),
                        t_rgb_prob=_select_batch_tensor(t_rgb_prob, sample_idx),
                        t_dep_prob=_select_batch_tensor(t_dep_prob, sample_idx),
                        t_fused_prob=_select_batch_tensor(t_fused_prob, sample_idx),
                        confidence=_select_batch_tensor(c_fused, sample_idx),
                        mask_conf=_select_batch_tensor(mask_conf, sample_idx),
                        mask_ambig=_select_batch_tensor(mask_ambig, sample_idx),
                        mask_uncert=_select_batch_tensor(mask_uncert, sample_idx),
                        gate_dep_to_rgb=_select_batch_tensor(gate_dep_to_rgb, sample_idx),
                        gate_rgb_to_dep=_select_batch_tensor(gate_rgb_to_dep, sample_idx),
                        save_folder=f"vis/fixed_samples/{img_name}",
                        img_name=img_name,
                        epoch=epoch
                    )
        except Exception as e:
            print(f"[Fixed Visualization Warning] {e}")

        loss_recon_student = (loss_recon_labeled + loss_recon_unlabeled) / 2.0
        recon_weight = getattr(args, 'recon_weight', 0.5)

        loss_consist_student = (loss_consist_labeled + loss_consist_unlabeled) / 2.0
        consist_weight = getattr(args, 'dual_consistency_weight', 0.1)

        loss_final = (
            loss_seg
            + loss_enpc
            + loss_topo_pseudo
            + loss_tue
            + recon_weight * loss_recon_student
            + consist_weight * loss_consist_student
        )

        loss_value = loss_final.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)

        optimizer.zero_grad()
        loss_final.backward()
        optimizer.step()

        global_step = epoch * total_len + i
        update_ema_variables(model, teacher_model, args.ema_decay, global_step)

        epoch_loss_seg += loss_seg.item()
        epoch_loss_enpc += loss_enpc.item()
        epoch_loss_recon += loss_recon_student.item()
        epoch_loss_consist += loss_consist_student.item()
        epoch_loss_topo += loss_topo.item()
        epoch_loss_pseudo_topo += loss_topo_pseudo.item()
        epoch_loss_tue += loss_tue.item()
        epoch_loss_graph += loss_graph.item()
        epoch_n_conf += loss_dict.get('conf_ratio', 0.0)
        epoch_n_ambig += loss_dict.get('ambig_ratio', 0.0)
        epoch_n_uncert += loss_dict.get('uncert_ratio', 0.0)

        if i % 200 == 0:
            print(f"【MeanTeacher】Consist={loss_dict['distill']:.4f} | Ent={loss_dict['entropy']:.4f} "
                  f"| ConsW={cons_w:.4f} | PTopo={loss_topo_pseudo.item():.4f} "
                  f"| Bands=({loss_dict.get('conf_ratio', 0.0):.2%},"
                  f"{loss_dict.get('ambig_ratio', 0.0):.2%},"
                  f"{loss_dict.get('uncert_ratio', 0.0):.2%})")
            print(f"  FCTR Consistency Loss: {loss_consist_student.item():.6f}")

        if i % 200 == 0 and logger:
            logger.info(f"Ep:{epoch} | Seg:{loss_seg:.3f} | ENPC:{loss_enpc:.3f} | "
                        f"Topo(clDice):{loss_topo.item():.3f}(w={topo_w:.2f}) | "
                        f"PseudoTopo:{loss_topo_pseudo.item():.3f}(sup={pseudo_topo_stats['support_ratio']:.2%}) | "
                        f"Recon:{loss_recon_student.item():.3f} | Consist:{loss_consist_student.item():.5f}")

        pbar.set_description(
            f"Seg:{loss_seg.item():.4f}|ENPC:{loss_enpc.item():.4f}|clD:{loss_topo.item():.3f}|"
            f"PclD:{loss_topo_pseudo.item():.3f}|TUE:{loss_tue.item():.3f}|Graph:{loss_graph.item():.3f}|Recon:{loss_recon_student.item():.4f}|"
            f"Consist:{loss_consist_student.item():.5f}"
        )
        pbar.update(1)

    pbar.close()

    n_batches = max(1, total_len)
    avg_conf = epoch_n_conf / n_batches
    avg_ambig = epoch_n_ambig / n_batches
    avg_uncert = epoch_n_uncert / n_batches

    print(f"\n>>> Epoch {epoch} ENPC 总结:")
    print(f"    平均置信度带比: Confident={avg_conf:.2%} | Ambiguous={avg_ambig:.2%} | Uncertain={avg_uncert:.2%}")
    print(f"    平均损失: Seg={epoch_loss_seg / n_batches:.4f} | "
          f"ENPC={epoch_loss_enpc / n_batches:.4f} | Topo(clDice)={epoch_loss_topo / n_batches:.4f} | "
          f"PseudoTopo={epoch_loss_pseudo_topo / n_batches:.4f} | Recon={epoch_loss_recon / n_batches:.4f} | "
          f"FCTR-Consist={epoch_loss_consist / n_batches:.6f}\n")

    if logger:
        logger.info(f"Epoch {epoch} Band Ratio: Conf={avg_conf:.4f} Ambig={avg_ambig:.4f} Uncert={avg_uncert:.4f}")
        logger.info(f"Epoch {epoch} Loss: Seg={epoch_loss_seg / n_batches:.4f} "
                    f"ENPC={epoch_loss_enpc / n_batches:.4f} Topo={epoch_loss_topo / n_batches:.4f} "
                    f"PseudoTopo={epoch_loss_pseudo_topo / n_batches:.4f} Recon={epoch_loss_recon / n_batches:.4f} "
                    f"Consist={epoch_loss_consist / n_batches:.6f}")

    torch.cuda.empty_cache()
    return loss_value


compute_asymmetric_cgmd_loss = compute_enpc_loss
save_cgmd_heatmaps = save_enpc_heatmaps
