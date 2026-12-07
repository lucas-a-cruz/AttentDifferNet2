"""Apply the map-level inference factors of SEDifferNet to the exported maps of any method.

    python -m baselines.postprocess_maps --dataset_name insplad-seg --methods patchcore cflow

For each method and class, a Gaussian sigma is chosen by validation Pixel AUROC and the
image score (anomalib score, map maximum or top-1% mean) by validation Image AUROC. The
holdout is only transformed with the chosen values. Results go to ``<method>+post`` and
the full validation grid to ``<results>/<method>+post/<class>/selection.json``.
Padding and flip TTA need the model and are exported by ``run_anomalib.py --variants``;
``select_variant.py`` then picks the variant per class.
"""

import argparse
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter

from baselines.common import SUBSETS, load_outputs, output_dir, save_outputs, subset_dataset
from baselines.evaluate_maps import load_masks, pixel_metrics, subfolders
from core.metrics import image_metrics
from core.pixel_head import image_score_from_map

SIGMAS = (0, 2, 4, 8, 12)
IMAGE_SCORES = ('model', 'max', 'topk')
SUFFIX = '+post'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--results', default='results')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--methods', nargs='+', default=None,
                        help='default: every exported method and variant not yet post-processed '
                             'or selected')
    parser.add_argument('--classes', nargs='+', default=None)
    return parser.parse_args()


def smooth(maps, sigma):
    return [gaussian_filter(np.asarray(m, dtype=np.float32), sigma) if sigma else
            np.asarray(m, dtype=np.float32) for m in maps]


def image_scores(maps, model_scores, mode):
    if mode == 'model':
        return np.asarray(model_scores)
    return np.array([image_score_from_map(m, mode) for m in maps])


def select(val_maps, val_masks, val_labels, val_scores):
    grid = {}
    for sigma in SIGMAS:
        maps = smooth(val_maps, sigma)
        grid[sigma] = dict(pixel_auroc=pixel_metrics(maps, val_masks, aupro=False)['pixel_auroc'])
        for mode in IMAGE_SCORES:
            grid[sigma][f'image_auroc_{mode}'] = image_metrics(
                val_labels, image_scores(maps, val_scores, mode), prefix='')['auroc']
    sigma = max(SIGMAS, key=lambda s: grid[s]['pixel_auroc'])
    mode = max(IMAGE_SCORES, key=lambda m: grid[sigma][f'image_auroc_{m}'])
    return sigma, mode, grid


def postprocess(args, method, class_name):
    val_root = subset_dataset(args.splits_root, 'val', args.dataset_name)
    images, labels, scores, maps, _ = load_outputs(output_dir(args.results, method, class_name, 'val'))
    sigma, mode, grid = select(maps, load_masks(val_root, class_name, images), labels, scores)
    for subset in SUBSETS:
        images, labels, scores, maps, timing = load_outputs(
            output_dir(args.results, method, class_name, subset))
        maps = smooth(maps, sigma)
        save_outputs(output_dir(args.results, method + SUFFIX, class_name, subset), images, labels,
                     image_scores(maps, scores, mode), maps,
                     (timing or {}).get('seconds_per_image'))
    with open(os.path.join(args.results, method + SUFFIX, class_name, 'selection.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(dict(sigma=sigma, image_score=mode, validation_grid=grid), fh, indent=2)
    print(f"{method:>22} {class_name:<34} sigma {sigma:>2}  image score {mode}")


def main():
    args = parse_args()
    methods = args.methods or [m for m in subfolders(args.results)
                               if SUFFIX not in m and '+best' not in m]
    for method in methods:
        for class_name in args.classes or subfolders(os.path.join(args.results, method)):
            if all(os.path.isdir(output_dir(args.results, method, class_name, s)) for s in SUBSETS):
                postprocess(args, method, class_name)


if __name__ == '__main__':
    main()
