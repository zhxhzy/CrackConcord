'''
Author: Zhang Hanxu
[zhxhzy/CrackConcord](https://github.com/zhxhzy/CrackConcord)
'''

# Original author: Hui Liu

import torch
import torch.nn.functional as F


def soft_erode(img):
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=(1, 1), padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skel(img, iters):
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(pred, target, iters=10, smooth=1.0):
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)

    skel_pred = soft_skel(pred, iters)
    skel_true = soft_skel(target, iters).detach()

    tprec = (torch.sum(skel_pred * target) + smooth) / (torch.sum(skel_pred) + smooth)
    tsens = (torch.sum(skel_true * pred) + smooth) / (torch.sum(skel_true) + smooth)

    cl_dice = 1.0 - 2.0 * (tprec * tsens) / (tprec + tsens)
    return cl_dice


def topo_rampup(epoch, max_weight, warmup):
    if max_weight <= 0:
        return 0.0
    if warmup <= 0 or epoch >= warmup:
        return max_weight
    return max_weight * float(epoch) / float(warmup)
