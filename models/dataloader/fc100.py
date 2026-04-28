"""
FC-100 dataset for few-shot learning.

FC-100 is a subset of CIFAR-100 re-split at the super-class level to minimise
information overlap between splits (Oreshkin et al., NIPS 2018 TADAM).

Split: 60 train / 20 val / 20 test classes.

Expected layout
---------------
Option A – raw CIFAR-100 pickle (auto-download via torchvision):
    No extra files needed; pass --data_dir to a writable directory.

Option B – pre-split pickle files (from TADAM / Meta-SGD releases):
    <data_dir>/
      FC100/
        FC100_train.pickle
        FC100_val.pickle
        FC100_test.pickle

Input resolution: 32×32 → resized to 84×84
"""

import os
import pickle
from PIL import Image

import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


_MEAN = [0.5071, 0.4867, 0.4408]   # CIFAR-100 statistics
_STD  = [0.2675, 0.2565, 0.2761]

# FC-100 super-class to split mapping (from TADAM paper)
# 20 super-classes total: 12 train, 4 val, 4 test
_TRAIN_SUPERCLASSES = [
    'aquatic_mammals', 'fish', 'flowers', 'food_containers',
    'fruit_and_vegetables', 'household_electrical_devices',
    'household_furniture', 'insects', 'large_carnivores',
    'large_man-made_outdoor_things', 'large_natural_outdoor_scenes',
    'large_omnivores_and_herbivores',
]
_VAL_SUPERCLASSES  = ['medium_mammals', 'non-insect_invertebrates',
                      'people', 'reptiles']
_TEST_SUPERCLASSES = ['small_mammals', 'trees', 'vehicles_1', 'vehicles_2']

# CIFAR-100 fine-label → super-class mapping (fixed, alphabetical fine labels)
_CIFAR100_SUPERCLASS = [
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15, 0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19, 18, 1, 2, 15, 6, 0, 17, 8, 14, 13,
]  # super-class index (0-19) for each of the 100 fine labels

_SUPERCLASS_NAMES = [
    'aquatic_mammals', 'fish', 'flowers', 'food_containers',
    'fruit_and_vegetables', 'household_electrical_devices',
    'household_furniture', 'insects', 'large_carnivores',
    'large_man-made_outdoor_things', 'large_natural_outdoor_scenes',
    'large_omnivores_and_herbivores', 'medium_mammals',
    'non-insect_invertebrates', 'people', 'reptiles',
    'small_mammals', 'trees', 'vehicles_1', 'vehicles_2',
]


def _build_transform(setname: str) -> T.Compose:
    if setname == 'train':
        return T.Compose([
            T.Resize(92),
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


def _get_split_fine_labels(setname: str):
    """Return the set of fine-label indices belonging to the requested split."""
    if setname == 'train':
        target_super = _TRAIN_SUPERCLASSES
    elif setname == 'val':
        target_super = _VAL_SUPERCLASSES
    else:
        target_super = _TEST_SUPERCLASSES

    target_super_idx = {_SUPERCLASS_NAMES.index(s) for s in target_super}
    return [i for i, sc in enumerate(_CIFAR100_SUPERCLASS)
            if sc in target_super_idx]


class FC100(Dataset):
    """FC-100 few-shot dataset built from CIFAR-100."""

    def __init__(self, setname: str, args):
        assert setname in ('train', 'val', 'test')

        # ---- Try pre-split pickle first ----
        pkl_dir = os.path.join(args.data_dir, 'FC100')
        pkl_path = os.path.join(pkl_dir, f'FC100_{setname}.pickle')

        if os.path.isfile(pkl_path):
            self._load_from_pickle(pkl_path)
        else:
            self._load_from_cifar100(args.data_dir, setname)

        self.transform = _build_transform(setname)
        self.num_class = len(set(self.label))
        print(f'[FC100] {setname:5s} | {self.num_class} classes | '
              f'{len(self.data)} images')

    # ------------------------------------------------------------------

    def _load_from_pickle(self, pkl_path: str):
        with open(pkl_path, 'rb') as f:
            d = pickle.load(f, encoding='latin1')
        self._images = d['data']          # (N, H, W, 3) uint8 numpy array
        raw_labels   = np.array(d['labels'])
        unique = sorted(set(raw_labels.tolist()))
        remap  = {old: new for new, old in enumerate(unique)}
        self.label = [remap[int(l)] for l in raw_labels]
        self.data  = list(range(len(self.label)))  # use integer indices
        self._use_pkl = True

    def _load_from_cifar100(self, data_dir: str, setname: str):
        """Fall back: download / read raw CIFAR-100 and filter by split."""
        import torchvision.datasets as dsets
        cifar = dsets.CIFAR100(root=data_dir, train=(setname == 'train'),
                               download=True)
        fine_labels_in_split = set(_get_split_fine_labels(setname))

        self._images_cifar = []
        raw_labels = []
        for img, lbl in zip(cifar.data, cifar.targets):
            if lbl in fine_labels_in_split:
                self._images_cifar.append(img)   # H×W×C uint8
                raw_labels.append(lbl)

        unique = sorted(fine_labels_in_split)
        remap  = {old: new for new, old in enumerate(unique)}
        self.label = [remap[l] for l in raw_labels]
        self.data  = list(range(len(self.label)))
        self._use_pkl = False

    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self._use_pkl:
            img = Image.fromarray(self._images[idx])
        else:
            img = Image.fromarray(self._images_cifar[idx])
        return self.transform(img), self.label[idx]
