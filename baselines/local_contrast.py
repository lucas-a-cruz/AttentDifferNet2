"""Local contrast of the final maps: subtract a heavily smoothed copy of each map from it.

    python -m baselines.local_contrast --dataset_name insplad-seg

A defect on a part that already scores high stands out only locally. ``map - blur(map, s)`` keeps
what is above its surroundings at scale ``s``. Every method gets the same treatment on its chosen
export (``<method>+global`` by default): the scale is chosen per method, shared by every class,
by the mean of Pixel AUROC and AUPRO on the validation images (``s = 0`` keeps the map as it
is), and the hold-out metrics are reported for every scale. The image scores do not change.
Writes ``<output>/local_contrast.csv`` and ``<output>/local_contrast_summary.csv``.
"""

import argparse
import csv
import os

import numpy as np
import torch

from baselines.common import subset_dataset
from baselines.evaluate_maps import load_masks
from baselines.levels import gaussian_blur
from baselines.postprocess_maps import AuproRegions, aupro, load_subset, pixel_auroc

SCALES = (0, 8, 16, 32)
METHODS = ('adn2-train+global', 'rdpp+global', 'dinomaly+global', 'patchcore+global',
           'cflow+global', 'efficient_ad+global')
CLASSES = ('glass-insulator', 'lightning-rod-suspension', 'polymer-insulator-upper-shackle',
           'vari-grip', 'yoke-suspension')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--results', default='results')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--methods', nargs='+', default=list(METHODS))
    parser.add_argument('--classes', nargs='+', default=list(CLASSES))
    parser.add_argument('--output', default='results/local_contrast')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def local_contrast(maps, scale):
    return maps - gaussian_blur(maps, scale) if scale else maps


def evaluate(args, method, class_name, subset):
    data = load_subset(args.results, method, class_name, subset, args.device)
    root = subset_dataset(args.splits_root, subset, args.dataset_name)
    regions = AuproRegions(load_masks(root, class_name, data['images']), args.device)
    rows = []
    for scale in SCALES:
        maps = local_contrast(data['maps'], scale)
        rows.append(dict(method=method, class_name=class_name, subset=subset, scale=scale,
                         pixel_auroc=pixel_auroc(maps, regions.masks), aupro=aupro(maps, regions)))
        del maps
    return rows


def summarise(rows, methods, classes):
    def mean(method, subset, scale, metric):
        return float(np.mean([r[metric] for r in rows if r['method'] == method and r['subset'] == subset
                              and r['scale'] == scale and r['class_name'] in classes]))

    summary = []
    for method in methods:
        chosen = max(SCALES, key=lambda s: (mean(method, 'val', s, 'pixel_auroc')
                                            + mean(method, 'val', s, 'aupro')) / 2)
        summary.append(dict(method=method, chosen_scale=chosen,
                            **{f'holdout_{m}_{tag}': mean(method, 'holdout', s, m)
                               for tag, s in (('original', 0), ('contrast', chosen))
                               for m in ('pixel_auroc', 'aupro')}))
    return summary


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    methods = [m for m in args.methods if os.path.isdir(os.path.join(args.results, m))]
    for missing in sorted(set(args.methods) - set(methods)):
        print(f"skipping {missing}: no exports")
    rows = []
    for method in methods:
        for class_name in args.classes:
            for subset in ('val', 'holdout'):
                rows += evaluate(args, method, class_name, subset)
                print(f"{method} {class_name} {subset}: " + ', '.join(
                    f"s={r['scale']} P {r['pixel_auroc']:.4f} PRO {r['aupro']:.4f}" for r in rows[-len(SCALES):]),
                    flush=True)
            write_csv(os.path.join(args.output, 'local_contrast.csv'), rows)
    summary = summarise(rows, methods, args.classes)
    write_csv(os.path.join(args.output, 'local_contrast_summary.csv'), summary)
    for row in summary:
        print(row)


if __name__ == '__main__':
    main()
