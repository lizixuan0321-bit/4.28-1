import torch
import numpy as np


class CategoriesSampler:
    """
    Samples episodic mini-batches for few-shot learning.

    Returns indices ordered so that items are interleaved by class
    (transpose layout):
        [cls0_item0, cls1_item0, ..., clsN_item0,
         cls0_item1, cls1_item1, ..., clsN_item1, ...]

    This ensures data[:way*shot] contains exactly `shot` items per class,
    compatible with the mean-pooling in train.py / test.py.

    When a class has fewer images than n_per, sampling is done with
    replacement so that every episode always has exactly n_per items per
    class and torch.stack never receives ragged tensors.
    """

    def __init__(self, label, n_batch, n_cls, n_per):
        """
        Args:
            label   : flat list / array of class indices for every sample
            n_batch : number of episodes per epoch
            n_cls   : number of ways
            n_per   : shots + queries per class
        """
        self.n_batch = n_batch
        self.n_cls   = n_cls
        self.n_per   = n_per

        label = np.array(label)
        self.m_ind = []
        for i in range(int(label.max()) + 1):
            ind = np.where(label == i)[0]
            if len(ind) == 0:
                continue
            if len(ind) < n_per:
                print(f'[warn] CategoriesSampler: class {i} has only {len(ind)} '
                      f'samples (need {n_per}); will sample with replacement.')
            self.m_ind.append(torch.from_numpy(ind))

    def __len__(self):
        return self.n_batch

    def _sample_class(self, l: torch.Tensor) -> torch.Tensor:
        """Sample exactly n_per indices from l (with replacement if needed)."""
        if len(l) >= self.n_per:
            pos = torch.randperm(len(l))[:self.n_per]
            return l[pos]
        else:
            # Sampling with replacement via random integers
            pos = torch.randint(0, len(l), (self.n_per,))
            return l[pos]

    def __iter__(self):
        for _ in range(self.n_batch):
            batch = []
            classes = torch.randperm(len(self.m_ind))[:self.n_cls]
            for c in classes:
                batch.append(self._sample_class(self.m_ind[c]))
            # stack → [n_cls, n_per], transpose → [n_per, n_cls], flatten
            batch = torch.stack(batch).t().reshape(-1)
            yield batch
