"""Conventions shared by every method of the baseline comparison.

Each method writes, for every class and subset (``val``/``holdout``), a folder with
``scores.csv`` (image, label, image_score) and ``maps.npy`` (N x H x W, float16, or float32
when a value exceeds the float16 range) in the same image order. Image paths are relative to the class folder.
"""

import csv
import json
import math
import os
import shutil

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MVTEC_TRAIN_IMAGES = 242  # mean training images per MVTec AD class (3629 / 15)
SUBSETS = ('val', 'holdout')
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
SCORES_FILE = 'scores.csv'
MAPS_FILE = 'maps.npy'
TIMING_FILE = 'timing.json'
PAD_MODES = ('reflect', 'replicate')
TTA_NAMES = ('hflip', 'flips')
VARIANTS = ('plain',) + TTA_NAMES + PAD_MODES + tuple(
    f'{mode}+{tta}' for mode in PAD_MODES for tta in TTA_NAMES)


def split_variant(variant):
    """``(pad_mode or None, tta)`` of an inference variant such as ``reflect+hflip``."""
    parts = variant.split('+')
    pad_mode = parts[0] if parts[0] in PAD_MODES else None
    return pad_mode, parts[-1] if parts[-1] in TTA_NAMES else 'none'


def mvtec_epochs(default_epochs, n_images):
    """Epochs that show a class of ``n_images`` as many training images as ``default_epochs``
    show an average MVTec AD class, capped at ``default_epochs``."""
    scaled = math.floor(default_epochs * MVTEC_TRAIN_IMAGES / n_images + 0.5)
    return min(default_epochs, max(1, scaled))


def count_images(folder):
    return sum(name.lower().endswith(IMAGE_EXTENSIONS) for name in os.listdir(folder))


def split_path(splits_dir, class_name):
    return os.path.join(splits_dir, f'{class_name}.json')


def load_split(splits_dir, class_name):
    with open(split_path(splits_dir, class_name), encoding='utf-8') as fh:
        return json.load(fh)


def subset_dataset(splits_root, subset, dataset_name):
    """Root of the materialized dataset whose ``test`` folder holds only ``subset``."""
    return os.path.join(splits_root, subset, dataset_name)


def output_dir(results_dir, method, class_name, subset):
    return os.path.join(results_dir, method, class_name, subset)


def compact_maps(maps):
    stacked = np.stack(maps).astype(np.float32)
    if np.abs(stacked).max() < np.finfo(np.float16).max:
        return stacked.astype(np.float16)
    return stacked


def save_outputs(out_dir, images, labels, image_scores, maps, seconds_per_image=None):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, SCORES_FILE), 'w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['image', 'label', 'image_score'])
        for image, label, score in zip(images, labels, image_scores):
            writer.writerow([image, int(label), float(score)])
    np.save(os.path.join(out_dir, MAPS_FILE), compact_maps(maps))
    if seconds_per_image is not None:
        with open(os.path.join(out_dir, TIMING_FILE), 'w', encoding='utf-8') as fh:
            json.dump(dict(seconds_per_image=seconds_per_image), fh, indent=2)


def load_outputs(out_dir):
    """Returns ``(images, labels, image_scores, maps, timing)``; ``maps`` is memory-mapped."""
    with open(os.path.join(out_dir, SCORES_FILE), encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    images = [row['image'] for row in rows]
    labels = np.array([int(row['label']) for row in rows], dtype=np.uint8)
    scores = np.array([float(row['image_score']) for row in rows])
    maps = np.load(os.path.join(out_dir, MAPS_FILE), mmap_mode='r')
    timing_path = os.path.join(out_dir, TIMING_FILE)
    timing = None
    if os.path.isfile(timing_path):
        with open(timing_path, encoding='utf-8') as fh:
            timing = json.load(fh)
    return images, labels, scores, maps, timing


def relative_image(path, class_dir):
    return os.path.relpath(path, class_dir).replace(os.sep, '/')


def link_file(src, dst):
    """Symlink, falling back to a hard link and then to a copy (Windows without privileges)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    src = os.path.abspath(src)
    for make_link in (os.symlink, os.link):
        try:
            make_link(src, dst)
            return
        except OSError:
            continue
    shutil.copy2(src, dst)
