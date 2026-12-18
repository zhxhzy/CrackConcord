'''
Author: Zhang Hanxu
[zhxhzy/CrackConcord](https://github.com/zhxhzy/CrackConcord)
'''

from mmcv.cnn import MODELS as MMCV_MODELS
from mmcv.cnn.bricks.registry import ATTENTION as MMCV_ATTENTION
from mmcv.utils import Registry

MODELS = Registry('models', parent=MMCV_MODELS)
BACKBONES = MODELS
NECKS = MODELS
HEADS = MODELS
LOSSES = MODELS
CLASSIFIERS = MODELS

ATTENTION = Registry('attention', parent=MMCV_ATTENTION)

def build_backbone(cfg):
    return BACKBONES.build(cfg)

def build_neck(cfg):
    return NECKS.build(cfg)

def build_head(cfg):
    return HEADS.build(cfg)

def build_loss(cfg):
    return LOSSES.build(cfg)

def build_classifier(cfg):
    return CLASSIFIERS.build(cfg)
