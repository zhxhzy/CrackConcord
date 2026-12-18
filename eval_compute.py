'''
Author: Zhang Hanxu
[zhxhzy/CrackConcord](https://github.com/zhxhzy/CrackConcord)
'''

# Original author: Hui Liu
# Github: https://github.com/Karl1109
# Email: liuhui1109@stud.tjut.edu.cn, liuhui@ieee.org


from thop import profile
import torch
import torch.nn as nn
from main import get_args_parser
import argparse
from models.CrackConcord import build
import os

parser = argparse.ArgumentParser('CrackConcord', parents=[get_args_parser()])
args = parser.parse_args()

if __name__ == '__main__':
    args.scan_list_json_path = 'pretrain'

    modal_configs = {
        'RGB + 4 Angles': ['rgb', '0', '45', '90', '135'],
        'RGB + 4 Angles + AOP': ['rgb', '0', '45', '90', '135', 'aop'],
        'RGB + 4 Angles + DOP': ['rgb', '0', '45', '90', '135', 'dop'],
        'RGB + 4 Angles + AOP + DOP': ['rgb', '0', '45', '90', '135', 'aop', 'dop'],
        'RGB + DOP': ['rgb', 'dop'],
        'RGB + DOP + AOP': ['rgb', 'dop', 'aop'],
        'RGB ': ['rgb']
    }

    for config_name, modals in modal_configs.items():
        print(f"\n{'=' * 50}")
        print(f"  正在测试: {config_name} ")
        print(f"{'=' * 50}")

        args.modals = modals
        model, _ = build(args)
        model.to(args.device)
        model.eval()

        dummy_inputs = []
        for m in modals:
            C = 3
            dummy_inputs.append(torch.randn(1, C, 512, 512).to(args.device))

        flops, params = profile(model, (dummy_inputs,), verbose=False)

        print(f"\n  ★ 结果 ({config_name})")
        print(f"  Params:      {params / 1e6:.2f} M")
        print(f"  FLOPs:       {flops / 1e9:.2f} G\n")

        del model
        del dummy_inputs
        torch.cuda.empty_cache()