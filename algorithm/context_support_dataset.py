# -*- coding: utf-8 -*-
import numpy as np
import torch
from torch.utils.data import Dataset


def _safe_std(x, axis=0):
    return np.std(x, axis=axis).astype(np.float32)


def summarize_node_context(feature, label_start_idx, config):
    """Build node-level context C={recent, trend, periodic}.

    feature: normalized traffic array [T,V,F]
    return: [V,D_node]
    """
    T_h = config.model.T_h
    T_w = config.model.T_w
    points_per_day = config.data.points_per_hour * 24

    history = feature[label_start_idx - T_h:label_start_idx]
    trend = feature[label_start_idx - T_w:label_start_idx]

    recent_mean = history.mean(axis=0)
    recent_last = history[-1]
    trend_mean = trend.mean(axis=0)
    trend_std = _safe_std(trend, axis=0)
    trend_slope = trend[-1] - trend[0]

    periodic_values = []
    for offset in (points_per_day, 2 * points_per_day, 7 * points_per_day):
        periodic_idx = label_start_idx - offset
        if periodic_idx >= 0:
            periodic_values.append(feature[periodic_idx])
    if periodic_values:
        periodic_mean = np.mean(periodic_values, axis=0).astype(np.float32)
    else:
        periodic_mean = np.zeros_like(recent_mean, dtype=np.float32)

    return np.concatenate(
        [recent_mean, recent_last, trend_mean, trend_std, trend_slope, periodic_mean],
        axis=-1
    ).astype(np.float32)


class ContextSupportedTrafficDataset(Dataset):
    """One-stage dataset for context-supported diffusion training.

    Each item contains the ordinary diffusion tensors and the context summary
    used to retrieve context-supported grains from the training memory bank.
    """

    def __init__(self, clean_data, data_range, config):
        self.config = config
        self.T_h = config.model.T_h
        self.T_p = config.model.T_p
        self.T_w = config.model.T_w

        self.label = np.asarray(clean_data.label, dtype=np.float32)
        self.feature = np.asarray(clean_data.feature, dtype=np.float32)
        self.time_data = np.loadtxt(config.data.time_file).astype(np.float32)

        start, end = data_range
        if end == -1:
            end = self.feature.shape[0] - self.T_p + 1
        start = max(start, self.T_h, self.T_w)
        end = min(end, self.feature.shape[0] - self.T_p + 1)
        self.label_indices = list(range(start, end))
        print("context-supported sample num:", len(self.label_indices))

    def __len__(self):
        return len(self.label_indices)

    def __getitem__(self, index):
        label_start_idx = self.label_indices[index]
        history = self.feature[label_start_idx - self.T_h:label_start_idx]
        label = self.label[label_start_idx:label_start_idx + self.T_p]
        time_ctx = self.time_data[label_start_idx]
        node_ctx = summarize_node_context(self.feature, label_start_idx, self.config)
        return (
            label.astype(np.float32),
            history.astype(np.float32),
            time_ctx.astype(np.float32),
            node_ctx.astype(np.float32),
            np.array(label_start_idx, dtype=np.int64)
        )


def build_context_memory(clean_data, dataset, config):
    """Precompute the train memory bank used by context-supported grains."""
    feature = np.asarray(clean_data.feature, dtype=np.float32)
    time_data = np.loadtxt(config.data.time_file).astype(np.float32)
    grain_horizon = max(1, int(getattr(config, "context_grain_horizon", config.model.T_p)))
    train_end = min(int(config.data.val_start_idx), feature.shape[0])

    time_contexts = []
    node_contexts = []
    future_targets = []
    indices = []

    for label_start_idx in dataset.label_indices:
        if label_start_idx + grain_horizon > train_end:
            continue
        time_contexts.append(time_data[label_start_idx])
        node_contexts.append(summarize_node_context(feature, label_start_idx, config))
        future_targets.append(feature[label_start_idx:label_start_idx + grain_horizon])
        indices.append(label_start_idx)

    return {
        "time": torch.from_numpy(np.stack(time_contexts).astype(np.float32)),
        "node": torch.from_numpy(np.stack(node_contexts).astype(np.float32)),
        "future": torch.from_numpy(np.stack(future_targets).astype(np.float32)),
        "indices": torch.from_numpy(np.asarray(indices, dtype=np.int64)),
    }

