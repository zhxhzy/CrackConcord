'''
Author: Zhang Hanxu
[zhxhzy/CrackConcord](https://github.com/zhxhzy/CrackConcord)
'''

import os.path
import cv2
import numpy as np
import random
import torch
from PIL import Image, ImageFilter
from .base_dataset import BaseDataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from .image_folder import make_dataset
from .utils import MaskToTensor


class CrackDataset(BaseDataset):

    def __init__(self, args):
        BaseDataset.__init__(self, args)
        self.modals = args.modals
        self.modal_num = len(args.modals)

        self.modal_img_paths = []

        for i in range(self.modal_num):
            self.data_temp = make_dataset(
                os.path.join(args.dataset_path, '{}_img_{}'.format(args.phase, (self.modals)[i])))
            self.modal_img_paths.append(self.data_temp)

        if self.modal_num > 1:
            ref_names = [os.path.splitext(os.path.basename(path))[0] for path in self.modal_img_paths[0]]
            for i in range(1, self.modal_num):
                cur_names = [os.path.splitext(os.path.basename(path))[0] for path in self.modal_img_paths[i]]
                if ref_names != cur_names:
                    raise ValueError(
                        'Modal sample order mismatch between {} and {}'.format(
                            self.modals[0], self.modals[i]
                        )
                    )

        self.lab_dir = os.path.join(args.dataset_path, '{}_lab'.format(args.phase))

        self.img_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        self.strong_aug_rgb = transforms.Compose([
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.5),
        ])

        self.random_erasing = transforms.RandomErasing(
            p=0.5, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0, inplace=False
        )

        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        self.depth_noise_std = getattr(args, 'depth_noise_std', 0.03)
        self.depth_dropout_p = getattr(args, 'depth_dropout_p', 0.25)

        self.lab_transform = MaskToTensor()
        self.phase = args.phase

    def split_into_sublists(self, modal_img_path, n):
        if len(modal_img_path) % n != 0:
            raise ValueError("The list length must be an integer multiple of n.")
        sublist_length = len(modal_img_path) // n

        sublists = [
            modal_img_path[i * sublist_length: (i + 1) * sublist_length]
            for i in range(n)
        ]
        return sublists

    def _apply_depth_band_dropout(self, img_tensor):
        if self.phase != 'train' or random.random() >= self.depth_dropout_p:
            return img_tensor

        img_tensor = img_tensor.clone()
        _, h, w = img_tensor.shape
        if random.random() < 0.5:
            band_h = max(1, int(h * random.uniform(0.05, 0.18)))
            top = random.randint(0, max(0, h - band_h))
            img_tensor[:, top:top + band_h, :] = 0
        else:
            band_w = max(1, int(w * random.uniform(0.05, 0.18)))
            left = random.randint(0, max(0, w - band_w))
            img_tensor[:, :, left:left + band_w] = 0
        return img_tensor

    def _apply_depth_strong_aug(self, img_pil):
        if self.phase != 'train':
            return self.normalize(img_pil)

        aug_pil = img_pil
        if random.random() < 0.3:
            aug_pil = TF.gaussian_blur(aug_pil, kernel_size=3)

        img_tensor = self.normalize(aug_pil)
        if self.depth_noise_std > 0:
            noise = torch.randn_like(img_tensor) * self.depth_noise_std
            img_tensor = (img_tensor + noise).clamp(-1.0, 1.0)

        img_tensor = self._apply_depth_band_dropout(img_tensor)
        return img_tensor

    def __getitem__(self, index):
        modal_img_path = []

        for i in range(self.modal_num):
            modal_img_path.append((self.modal_img_paths[i])[index])

        sub_modal_img_path = self.split_into_sublists(modal_img_path, self.modal_num)

        lab_path = os.path.join(self.lab_dir, os.path.basename(modal_img_path[0]).split('.')[0] + '.png')

        w, h = self.args.load_width, self.args.load_height
        imgs = []
        for i in range(self.modal_num):
            img_cv = cv2.resize(
                cv2.cvtColor(cv2.imread(sub_modal_img_path[i][0], cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB), (w, h),
                interpolation=cv2.INTER_CUBIC)
            imgs.append(img_cv)

        lab = cv2.imread(lab_path, cv2.IMREAD_UNCHANGED)
        if len(lab.shape) == 3:
            lab = cv2.cvtColor(lab, cv2.COLOR_BGR2GRAY)
        lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
        _, lab = cv2.threshold(lab, 127, 255, cv2.THRESH_BINARY)


        pil_imgs = [Image.fromarray(img) for img in imgs]
        pil_lab = Image.fromarray(lab)

        if self.phase == 'train':
            if random.random() > 0.5:
                pil_imgs = [TF.hflip(img) for img in pil_imgs]
                pil_lab = TF.hflip(pil_lab)

            if random.random() > 0.5:
                pil_imgs = [TF.vflip(img) for img in pil_imgs]
                pil_lab = TF.vflip(pil_lab)

            angle = random.randint(-45, 45)
            pil_imgs = [TF.rotate(img, angle, fill=128) for img in pil_imgs]

            pil_lab = TF.rotate(pil_lab, angle, fill=0, interpolation=transforms.InterpolationMode.NEAREST)

        lab_np = np.array(pil_lab)
        _, lab_np = cv2.threshold(lab_np, 127, 1, cv2.THRESH_BINARY)
        lab_tensor = self.lab_transform(lab_np.copy()).unsqueeze(0)

        imgs_weak_list = []
        imgs_strong_list = []

        for i in range(self.modal_num):
            img_pil = pil_imgs[i]
            modal_name = self.modals[i]

            img_weak = self.normalize(img_pil)
            imgs_weak_list.append(img_weak)

            if 'RGB' in modal_name or 'rgb' in modal_name:
                if self.phase == 'train':
                    img_strong_pil = self.strong_aug_rgb(img_pil)
                    img_strong_tensor = self.normalize(img_strong_pil)
                else:
                    img_strong_tensor = self.normalize(img_pil)

                if self.phase == 'train':
                    img_strong_tensor = self.random_erasing(img_strong_tensor)

                imgs_strong_list.append(img_strong_tensor)
            else:
                img_strong_tensor = self._apply_depth_strong_aug(img_pil)
                imgs_strong_list.append(img_strong_tensor)

        returned_data = dict()

        for i in range(self.modal_num):
            returned_data[self.modals[i]] = imgs_weak_list[i]
            returned_data[self.modals[i] + '_strong'] = imgs_strong_list[i]

        returned_data['label'] = lab_tensor
        returned_data['image_path'] = modal_img_path[0]
        returned_data['label_path'] = lab_path
        if self.phase == 'train' and index == 0:
            debug_img = imgs_strong_list[0]
            debug_lab = lab_tensor

            import torchvision.utils as vutils
            vutils.save_image(debug_img * 0.5 + 0.5, "debug_aug_img.png")
            vutils.save_image(debug_lab.float(), "debug_aug_lab.png")
            print("【调试】增强后的图片和标签已保存为 debug_aug_img.png / lab.png，快去看看裂缝还在不在！")
        return returned_data

    def __len__(self):
        return len((self.modal_img_paths)[0])