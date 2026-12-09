# -*- coding: utf-8 -*-
import numpy as np
import torch

class CleanDataset:
    def __init__(self, config):
        self.feature_file = config.data.feature_file
        self.val_start_idx = config.data.val_start_idx
        self.adj = np.load(config.data.spatial)
        self.label, self.feature = self.read_data()

    def read_data(self):
        data = np.load(self.feature_file)
        normalized = self.normalization(data).astype("float32")
        return normalized, normalized

    def normalization(self, feature):
        feature = np.log1p(feature)
        train = feature[:self.val_start_idx]
        self.mean = np.mean(train)
        self.std = np.std(train)
        return (feature - self.mean) / self.std

    def reverse_normalization(self, x):
        if isinstance(x, torch.Tensor):
            return torch.expm1(self.mean + self.std * x)
        return np.expm1(self.mean + self.std * x)
