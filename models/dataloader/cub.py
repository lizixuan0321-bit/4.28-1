"""
CUB-200-2011 dataset for few-shot learning.

Expected directory layout
-------------------------
<data_dir>/
  CUB_200_2011/
    images/
      001.Black_footed_Albatross/
        Black_Footed_Albatross_0001_796111.jpg
        ...
      002.Laysan_Albatross/
        ...
      ...  (200 class folders in total)

The 200 classes are split alphabetically into:
  train : first 100 classes
  val   : next  50 classes
  test  : last  50 classes

This follows the standard split used by FEAT, RENet, DeepEMD, etc.

Input resolution: 84 × 84  (ResNet-12 → 10×10 / 5×5 feature maps)
"""

import os
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


# ImageNet normalisation statistics
_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]

# Number of classes per split
_SPLIT_SIZES = {'train': 100, 'val': 50, 'test': 50}


def _build_transform(setname: str) -> T.Compose:
    if setname == 'train':
        return T.Compose([
            T.RandomResizedCrop(84),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=_MEAN, std=_STD),
        ])
    else:
        return T.Compose([
            T.Resize(92),
            T.CenterCrop(84),
            T.ToTensor(),
            T.Normalize(mean=_MEAN, std=_STD),
        ])


class CUBDataset(Dataset):
    """CUB-200-2011 few-shot dataset."""

    def __init__(self, setname: str, args):
        assert setname in ('train', 'val', 'test'), \
            f"setname must be 'train', 'val' or 'test', got '{setname}'"

        img_root = os.path.join(args.data_dir, 'CUB_200_2011', 'images')
        if not os.path.isdir(img_root):
            raise FileNotFoundError(
                f'CUB images not found at {img_root}.\n'
                f'Please set --data_dir to the parent of CUB_200_2011/.')

        # Sort class folders alphabetically (deterministic split)
        all_classes = sorted(os.listdir(img_root))
        assert len(all_classes) == 200, \
            f'Expected 200 class folders, found {len(all_classes)}'

        # Assign split slices
        if setname == 'train':
            selected_classes = all_classes[:100]
        elif setname == 'val':
            selected_classes = all_classes[100:150]
        else:
            selected_classes = all_classes[150:]

        self.data:  list[str] = []
        self.label: list[int] = []

        for cls_idx, cls_name in enumerate(selected_classes):
            cls_dir = os.path.join(img_root, cls_name)
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.data.append(os.path.join(cls_dir, fname))
                    self.label.append(cls_idx)

        self.transform = _build_transform(setname)
        self.num_class = len(selected_classes)

        print(f'[CUB] {setname:5s} | {self.num_class} classes | '
              f'{len(self.data)} images')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = Image.open(self.data[idx]).convert('RGB')
        return self.transform(img), self.label[idx]
