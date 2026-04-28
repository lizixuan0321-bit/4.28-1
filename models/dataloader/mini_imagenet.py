"""
miniImageNet dataset for few-shot learning.

Supports two common layouts:

Layout A – CSV split files (Ravi & Larochelle 2017, used by MAML etc.)
--------------------------------------------------------------------
<data_dir>/
  miniImageNet/
    images/          ← all JPEG files named n0xxxxxxxx_yy.jpg
    train.csv        ← columns: filename, label
    val.csv
    test.csv

Layout B – pre-processed pickle (deprecated, kept for compatibility)
--------------------------------------------------------------------
<data_dir>/
  miniImageNet/
    mini-imagenet-cache-train.pkl
    ...

Input resolution: 84 × 84
"""

import os
import csv
import pickle
from PIL import Image

import numpy as np
from torch.utils.data import Dataset
import torchvision.transforms as T


_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]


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


class MiniImageNet(Dataset):
    """miniImageNet few-shot dataset (CSV layout)."""

    def __init__(self, setname: str, args):
        assert setname in ('train', 'val', 'test')

        root = os.path.join(args.data_dir, 'miniImageNet')
        csv_path = os.path.join(root, f'{setname}.csv')
        img_dir  = os.path.join(root, 'images')

        if not os.path.isfile(csv_path):
            raise FileNotFoundError(
                f'miniImageNet CSV not found: {csv_path}\n'
                f'Please download the dataset and place split CSVs under {root}/')

        self.data:  list[str] = []
        self.label: list[int] = []
        label2idx: dict[str, int] = {}

        with open(csv_path) as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                fname, cls_name = row[0], row[1]
                if cls_name not in label2idx:
                    label2idx[cls_name] = len(label2idx)
                self.data.append(os.path.join(img_dir, fname))
                self.label.append(label2idx[cls_name])

        self.transform = _build_transform(setname)
        self.num_class = len(label2idx)
        print(f'[miniImageNet] {setname:5s} | {self.num_class} classes | '
              f'{len(self.data)} images')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = Image.open(self.data[idx]).convert('RGB')
        return self.transform(img), self.label[idx]
