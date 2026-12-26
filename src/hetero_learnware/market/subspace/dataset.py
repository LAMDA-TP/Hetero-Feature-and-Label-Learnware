""" Modified from https://github.com/clabrugere/pytorch-scarf/blob/master/scarf/dataset.py
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class AEDataset(Dataset):
    def __init__(
        self,
        data,
        target,
        weights=None,
        task_type=None,
        target_prob=None,
        reliability=None,
    ):
        self.data = np.array(data)
        self.target = np.array(target)
        if weights is not None:
            self.weights = np.array(weights)
        else:
            self.weights = np.ones(self.data.shape[0])
        self.task_type = task_type
        self.target_prob = None if target_prob is None else np.array(target_prob)
        self.reliability = None if reliability is None else np.array(reliability)

    def __getitem__(self, index):
        x = torch.tensor(self.data[index], dtype=torch.float32)
        if self.task_type == "classification":
            y = torch.tensor(self.target[index], dtype=torch.long)
        else:
            y = torch.tensor(self.target[index], dtype=torch.float32)
        weights = torch.tensor(self.weights[index], dtype=torch.float32)
        if self.target_prob is not None:
            target_prob = torch.tensor(self.target_prob[index], dtype=torch.float32)
            reliability = torch.tensor(self.reliability[index], dtype=torch.float32)
            return x, y, weights, target_prob, reliability
        return x, y, weights

    def __len__(self):
        return len(self.data)
