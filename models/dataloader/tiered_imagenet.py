"""
tieredImageNet dataset for few-shot learning.

Expected layout
---------------
<data_dir>/
  tieredImageNet/
    train_images_png.pkl   (or train_images.pkl)
    train_labels.pkl
    val_images_png.pkl
    val_labels.pkl
    test_images_png.pkl
    test_labels.pkl

Files are available from:
  https://github.com/renmengye/few-shot-ssl-public

Input resolution: 84 × 84
"""

import os
import pickle
from io import BytesIO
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


def _load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f, encoding='bytes')


class TieredImageNet(Dataset):
    """tieredImageNet few-shot dataset."""

    def __init__(self, setname: str, args):
        assert setname in ('train', 'val', 'test')

        root = os.path.join(args.data_dir, 'tieredImageNet')

        # Try PNG-compressed format first, fall back to raw numpy
        img_file = os.path.join(root, f'{setname}_images_png.pkl')
        if not os.path.isfile(img_file):
            img_file = os.path.join(root, f'{setname}_images.pkl')
        lbl_file = os.path.join(root, f'{setname}_labels.pkl')

        if not os.path.isfile(img_file) or not os.path.isfile(lbl_file):
            raise FileNotFoundError(
                f'tieredImageNet files not found under {root}/\n'
                f'Expected: {setname}_images_png.pkl and {setname}_labels.pkl')

        images_data = _load_pkl(img_file)
        label_data  = _load_pkl(lbl_file)

        # PNG-encoded bytes → decode lazily in __getitem__
        self._is_png = isinstance(images_data[0], (bytes, bytearray)) \
            if hasattr(images_data, '__getitem__') else False
        self._images = images_data

        raw_labels = np.array(label_data[b'label_specific']
                              if b'label_specific' in label_data
                              else label_data['label_specific'])

        # Re-index labels to 0..N-1
        unique = sorted(set(raw_labels.tolist()))
        remap = {old: new for new, old in enumerate(unique)}
        self.label = [remap[int(l)] for l in raw_labels]
        self.num_class = len(unique)

        self.transform = _build_transform(setname)
        print(f'[tieredImageNet] {setname:5s} | {self.num_class} classes | '
              f'{len(self.label)} images')

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        if self._is_png:
            img = Image.open(BytesIO(self._images[idx])).convert('RGB')
        else:
            img = Image.fromarray(self._images[idx])
        return self.transform(img), self.label[idx]
