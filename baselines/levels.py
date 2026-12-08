"""Per-level anomaly maps of the baselines and their aggregation into one map.

The exports keep, next to the final map, the map of each feature level at its native
resolution (``levels.npz``), already cropped and averaged over the TTA views, and the
aggregation modes valid for the method with the statistics they need (``levels.json``).
The modes mirror the ``score_mode`` factor of the SEDifferNet recipe:

``raw``            sum of the selected levels
``per_level_std``  each level standardized by its scalar mean/std on the training images
``cflow_original`` CFLOW-AD (levels are per-channel NLLs, or NLLs divided by the
                   ``channels`` of ``levels.json``): exp(log-likelihood - cohort maximum) per
                   level, summed, and the map is the cohort maximum minus the sum
``quantile``       EfficientAD: each level scaled by the quantiles anomalib fitted on it
"""

import itertools
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

LEVELS_FILE = 'levels.npz'
INFO_FILE = 'levels.json'
MAP_SIZE = (448, 448)


def save_levels(out_dir, levels, info):
    """``levels``: per image, the list of its ``(h, w)`` level maps."""
    arrays = {f'level{l}': np.stack([np.asarray(image[l], dtype=np.float32) for image in levels])
              for l in range(len(levels[0]))}
    np.savez(os.path.join(out_dir, LEVELS_FILE), **arrays)
    with open(os.path.join(out_dir, INFO_FILE), 'w', encoding='utf-8') as fh:
        json.dump(info, fh, indent=2)


def load_levels(out_dir):
    """``(levels, info)`` with one ``(N, h, w)`` array per level, or ``None`` if not exported."""
    path = os.path.join(out_dir, LEVELS_FILE)
    if not os.path.isfile(path):
        return None
    with np.load(path) as data:
        levels = [data[f'level{l}'] for l in range(len(data.files))]
    with open(os.path.join(out_dir, INFO_FILE), encoding='utf-8') as fh:
        return levels, json.load(fh)


def level_subsets(n_levels):
    return [subset for size in range(1, n_levels + 1)
            for subset in itertools.combinations(range(n_levels), size)]


def upsample(level, align_corners):
    return F.interpolate(level[:, None], size=MAP_SIZE, mode='bilinear',
                         align_corners=align_corners)[:, 0]


def aggregate(levels, subset, mode, align_corners, info):
    """``(N, H, W)`` map from the ``(N, h, w)`` tensors of ``levels``."""
    if mode == 'cflow_original':
        channels = info.get('channels') or [1] * len(levels)
        total = sum(upsample(torch.exp((levels[l].min() - levels[l]) / channels[l]), align_corners)
                    for l in subset)
        return total.max() - total
    total = 0
    for l in subset:
        level = levels[l]
        if mode == 'per_level_std':
            level = (level - info['mean'][l]) / (info['std'][l] + 1e-8)
        elif mode == 'quantile':
            low, high = info['quantiles'][l]
            level = 0.1 * (level - low) / (high - low)
        elif mode != 'raw':
            raise ValueError(f"unknown score mode {mode!r}")
        total = total + upsample(level, align_corners)
    return total


def gaussian_blur(maps, sigma):
    """``scipy.ndimage.gaussian_filter`` (mode ``reflect``, truncate 4) of each ``(H, W)`` map."""
    if not sigma:
        return maps
    radius = int(4.0 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=maps.dtype, device=maps.device)
    kernel = torch.exp(-x ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    out = maps[:, None]
    for dim in (-1, -2):
        out = torch.cat([out.narrow(dim, 0, radius).flip(dim), out,
                         out.narrow(dim, out.shape[dim] - radius, radius).flip(dim)], dim=dim)
        shape = (1, 1, 1, -1) if dim == -1 else (1, 1, -1, 1)
        out = F.conv2d(out, kernel.reshape(shape))
    return out[:, 0]
