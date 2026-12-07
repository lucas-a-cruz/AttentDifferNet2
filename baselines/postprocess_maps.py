"""Apply the map-level inference factors of SEDifferNet to the exported maps of any method.

    python -m baselines.postprocess_maps --dataset_name insplad-seg --methods patchcore cflow

For each method and class the map is chosen by validation Pixel AUROC over every
combination of: the exported map itself or, when the export kept the native level maps
(``baselines/levels.py``), each non-empty subset of levels x aggregation mode x
``align_corners`` of the upsampling; and the Gaussian sigma. The image score (model score,
map maximum or top-1% mean) is then chosen by validation Image AUROC. The holdout is only
transformed with the chosen values. Results go to ``<method>+post`` and the validation grid
to ``<results>/<method>+post/<class>/selection.json``. Padding and TTA need the model and
are exported by ``run_anomalib.py --variants``; ``select_variant.py`` then picks the
variant per class.
"""

import argparse
import json
import os

import numpy as np
import torch

from baselines.common import SUBSETS, load_outputs, output_dir, save_outputs, subset_dataset
from baselines.evaluate_maps import load_masks, subfolders
from baselines.levels import aggregate, gaussian_blur, level_subsets, load_levels
from core.metrics import PixelMetrics, image_metrics

SIGMAS = (0, 2, 4, 8, 12)
IMAGE_SCORES = ('model', 'max', 'topk')
ALIGN_CORNERS = (False, True)
TOP_PERCENT = 1.0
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
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def load_subset(results, method, class_name, subset, device):
    out_dir = output_dir(results, method, class_name, subset)
    images, labels, scores, maps, timing = load_outputs(out_dir)
    data = dict(images=images, labels=labels, scores=scores, timing=timing,
                maps=torch.from_numpy(np.asarray(maps, dtype=np.float32)).to(device),
                levels=None, info=None)
    exported = load_levels(out_dir)
    if exported:
        data['levels'] = [torch.from_numpy(level).to(device) for level in exported[0]]
        data['info'] = exported[1]
    return data


def candidates(data):
    configs = [dict(score_mode='model')]
    if data['levels'] is not None:
        configs += [dict(levels=list(subset), score_mode=mode, align_corners=align)
                    for mode in data['info']['modes']
                    for subset in level_subsets(len(data['levels']))
                    for align in ALIGN_CORNERS]
    return configs


def build_map(data, config):
    if config['score_mode'] == 'model':
        return data['maps']
    return aggregate(data['levels'], config['levels'], config['score_mode'],
                     config['align_corners'], data['info'])


def pixel_auroc(maps, masks):
    """Pixel AUROC of ``core.metrics.PixelMetrics``, with the histogram built on ``maps.device``."""
    lo, hi = float(maps.min()), float(maps.max())
    metrics = PixelMetrics(lo, hi, aupro=False)
    if hi > lo:
        bins = ((maps - lo) / (hi - lo) * metrics.n_bins).long().clamp_(0, metrics.n_bins - 1)
    else:
        bins = torch.zeros_like(maps, dtype=torch.long)
    metrics.pos = torch.bincount(bins[masks], minlength=metrics.n_bins).cpu().numpy()
    metrics.neg = torch.bincount(bins[~masks], minlength=metrics.n_bins).cpu().numpy()
    return metrics.result()['pixel_auroc']


def image_scores(maps, model_scores, mode):
    if mode == 'model':
        return np.asarray(model_scores)
    flat = maps.flatten(1)
    if mode == 'max':
        return flat.amax(1).cpu().numpy()
    k = max(1, int(flat.shape[1] * TOP_PERCENT / 100.0))
    return flat.topk(k, dim=1).values.mean(1).cpu().numpy()


def select(val, masks):
    grid = []
    for config in candidates(val):
        base = build_map(val, config)
        for sigma in SIGMAS:
            grid.append(dict(config, sigma=sigma,
                             pixel_auroc=pixel_auroc(gaussian_blur(base, sigma), masks)))
    best = max(grid, key=lambda entry: entry['pixel_auroc'])
    maps = gaussian_blur(build_map(val, best), best['sigma'])
    image_auroc = {mode: image_metrics(val['labels'], image_scores(maps, val['scores'], mode),
                                       prefix='')['auroc'] for mode in IMAGE_SCORES}
    return best, max(IMAGE_SCORES, key=image_auroc.get), image_auroc, grid


def describe(choice):
    if choice['score_mode'] == 'model':
        return 'model map'
    levels = ''.join(str(level) for level in choice['levels'])
    return f"levels {levels} {choice['score_mode']} align_corners {choice['align_corners']}"


def postprocess(args, method, class_name):
    val_root = subset_dataset(args.splits_root, 'val', args.dataset_name)
    val = load_subset(args.results, method, class_name, 'val', args.device)
    masks = torch.from_numpy(np.stack(load_masks(val_root, class_name, val['images']))).to(args.device)
    best, mode, image_auroc, grid = select(val, masks)
    del val, masks
    config = {k: best[k] for k in ('score_mode', 'levels', 'align_corners', 'sigma') if k in best}
    for subset in SUBSETS:
        data = load_subset(args.results, method, class_name, subset, args.device)
        maps = gaussian_blur(build_map(data, config), config['sigma'])
        save_outputs(output_dir(args.results, method + SUFFIX, class_name, subset), data['images'],
                     data['labels'], image_scores(maps, data['scores'], mode),
                     list(maps.cpu().numpy()), (data['timing'] or {}).get('seconds_per_image'))
    with open(os.path.join(args.results, method + SUFFIX, class_name, 'selection.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(dict(config, image_score=mode, validation_pixel_auroc=best['pixel_auroc'],
                       validation_image_auroc=image_auroc, validation_grid=grid), fh, indent=2)
    print(f"{method:>28} {class_name:<26} {describe(best)}, sigma {config['sigma']}, "
          f"image score {mode}")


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
