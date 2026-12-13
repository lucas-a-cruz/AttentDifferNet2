"""Choose one inference configuration per method, shared by every class, on the validation images.

    python -m baselines.select_config --methods patchcore cflow --variants plain
    python -m baselines.select_config --methods adn2-baseline adn2-train_fn012 adn2-train_c19 \
        --name adn2-train --variants plain --loco

``postprocess_maps.py`` and ``select_variant.py`` choose per class. Here the configuration
(export, inference variant, levels, aggregation, upsampling, sigma and image score) is the one
with the best mean over the classes of the validation criterion: ``mean`` of Image AUROC,
Pixel AUROC and AUPRO (default, the epoch criterion of the official RD++ code),
``image_pixel`` (mean of both AUROCs), ``pixel`` or ``image``. Only configurations available for every class
compete. Each method is chosen on its own exports (``<method>``, ``<method>+hflip``, ...,
filtered by ``--variants``); ``--name`` pools the exports of all ``--methods`` into one choice,
e.g. the training options of the pixel head; ``--levels`` keeps only maps built on those feature
levels. The outputs of the chosen configuration go to
``<name>+global``; ``--loco`` also writes ``<name>+loco``, where each class gets the
configuration chosen on the other classes. The validation grid of every export and class is
cached in ``<results>/<export>/<class>/val_grid.json``.
"""

import argparse
import json
import os
import re
import shutil

import numpy as np
import torch

from baselines.common import SUBSETS, output_dir, save_outputs, subset_dataset
from baselines.evaluate_maps import load_masks, subfolders
from baselines.levels import gaussian_blur
from baselines.postprocess_maps import (IMAGE_SCORES, SIGMAS, AuproRegions, aupro, build_map,
                                        candidates, image_scores, load_subset, pixel_auroc)
from baselines.select_variant import VARIANT
from core.metrics import image_metrics

GLOBAL, LOCO = '+global', '+loco'
GRID_FILE = 'val_grid.json'
CONFIG_KEYS = ('source', 'variant', 'score_mode', 'levels', 'align_corners', 'sigma', 'image_score')
METRICS = ('image', 'pixel', 'aupro')
CRITERIA = {'mean': lambda m: (m['image'] + m['pixel'] + m['aupro']) / 3,
            'image_pixel': lambda m: (m['image'] + m['pixel']) / 2,
            'pixel': lambda m: m['pixel'],
            'image': lambda m: m['image']}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--results', default='results')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--methods', nargs='+', required=True)
    parser.add_argument('--name', default=None, help='pool the exports of all --methods under this name')
    parser.add_argument('--variants', nargs='+', default=None,
                        help='inference variants that compete (default: all exported)')
    parser.add_argument('--classes', nargs='+', default=None)
    parser.add_argument('--criterion', default='mean', choices=sorted(CRITERIA))
    parser.add_argument('--loco', action='store_true', help='also choose leaving each class out')
    parser.add_argument('--levels', default=None,
                        help='only map configurations on these feature levels, e.g. 012 (0-based)')
    parser.add_argument('--recompute', action='store_true', help='ignore the cached validation grids')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def exports(results, method, variants):
    """``{export: (method, variant)}`` of the exported inference variants of ``method``."""
    pattern = re.compile(re.escape(method) + VARIANT + '$')
    found = {}
    for name in subfolders(results):
        if pattern.match(name):
            variant = name[len(method) + 1:] or 'plain'
            if not variants or variant in variants:
                found[name] = (method, variant)
    return found


def has_subsets(results, export, class_name):
    return all(os.path.isdir(output_dir(results, export, class_name, s)) for s in SUBSETS)


def source_mtime(results, export, class_name):
    val_dir = output_dir(results, export, class_name, 'val')
    return max(os.path.getmtime(os.path.join(val_dir, f)) for f in os.listdir(val_dir))


def validation_grid(args, export, class_name, regions):
    """Pixel AUROC and AUPRO of every map configuration and Image AUROC of every image score,
    on the validation images."""
    path = os.path.join(args.results, export, class_name, GRID_FILE)
    mtime = source_mtime(args.results, export, class_name)
    if not args.recompute and os.path.isfile(path):
        with open(path, encoding='utf-8') as fh:
            cached = json.load(fh)
        if cached['source_mtime'] == mtime and all('aupro' in entry for entry in cached['grid']):
            return cached['grid']
    val = load_subset(args.results, export, class_name, 'val', args.device)
    key = (class_name, tuple(val['images']))
    if key not in regions:
        val_root = subset_dataset(args.splits_root, 'val', args.dataset_name)
        regions[key] = AuproRegions(load_masks(val_root, class_name, val['images']), args.device)
    class_regions = regions[key]
    grid = []
    for config in candidates(val):
        base = build_map(val, config)
        for sigma in SIGMAS:
            maps = gaussian_blur(base, sigma)
            image_auroc = {mode: image_metrics(val['labels'], image_scores(maps, val['scores'], mode),
                                               prefix='')['auroc'] for mode in IMAGE_SCORES}
            grid.append(dict(config, sigma=sigma, pixel_auroc=pixel_auroc(maps, class_regions.masks),
                             aupro=aupro(maps, class_regions), image_auroc=image_auroc))
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(dict(source_mtime=mtime, grid=grid), fh, indent=2)
    return grid


def class_table(args, family, class_name, regions):
    """``{config key: (config, {'image', 'pixel', 'aupro'})}`` of one class; NaN counts as 0."""
    table = {}
    for export, (method, variant) in family.items():
        if not has_subsets(args.results, export, class_name):
            continue
        for entry in validation_grid(args, export, class_name, regions):
            if args.levels and ''.join(map(str, entry.get('levels') or [])) != args.levels:
                continue
            for mode, image in entry['image_auroc'].items():
                config = dict(source=method, variant=variant, score_mode=entry['score_mode'],
                              levels=entry.get('levels'), align_corners=entry.get('align_corners'),
                              sigma=entry['sigma'], image_score=mode)
                metrics = dict(image=image, pixel=entry['pixel_auroc'], aupro=entry['aupro'])
                table[json.dumps([config[k] for k in CONFIG_KEYS])] = (
                    config, {m: float(np.nan_to_num(v)) for m, v in metrics.items()})
    return table


def choose(tables, classes, keys, criterion):
    """Key with the best mean criterion over ``classes``; ties go to the higher sum of the metrics."""
    def score(key):
        means = {m: float(np.mean([tables[k][key][1][m] for k in classes])) for m in METRICS}
        return CRITERIA[criterion](means), sum(means.values()), means
    best = max(sorted(keys), key=lambda key: score(key)[:2])
    return best, score(best)


def apply(args, family, target, class_name, config, selection):
    export = next(e for e, source in family.items()
                  if source == (config['source'], config['variant']))
    class_dir = os.path.join(args.results, target, class_name)
    if os.path.isdir(class_dir):
        shutil.rmtree(class_dir)
    for subset in SUBSETS:
        data = load_subset(args.results, export, class_name, subset, args.device)
        maps = gaussian_blur(build_map(data, config), config['sigma'])
        save_outputs(output_dir(args.results, target, class_name, subset), data['images'],
                     data['labels'], image_scores(maps, data['scores'], config['image_score']),
                     list(maps.cpu().numpy()), (data['timing'] or {}).get('seconds_per_image'))
        del data, maps
    with open(os.path.join(class_dir, 'selection.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(config, export=export, **selection), fh, indent=2)


def describe(config):
    if config['score_mode'] == 'model':
        maps = 'model map'
    else:
        levels = ''.join(str(level) for level in config['levels'])
        maps = f"levels {levels} {config['score_mode']} align_corners {config['align_corners']}"
    return (f"{config['source']} {config['variant']}, {maps}, sigma {config['sigma']}, "
            f"image score {config['image_score']}")


def select_family(args, name, family):
    names = list(family)
    classes = args.classes or sorted({k for e in names for k in subfolders(os.path.join(args.results, e))
                                      if has_subsets(args.results, e, k)})
    regions = {}
    tables = {k: class_table(args, family, k, regions) for k in classes}
    keys = set.intersection(*(set(tables[k]) for k in classes))
    if not keys:
        raise ValueError(f"{name}: no configuration is available for every class of {classes}")
    best, score = choose(tables, classes, keys, args.criterion)
    config = tables[classes[0]][best][0]
    print(f"{name + GLOBAL}: {describe(config)}; validation {args.criterion} {score[0]:.4f}")
    for class_name in classes:
        apply(args, family, name + GLOBAL, class_name, config, dict(
            criterion=args.criterion, classes=classes, validation_criterion=score[0],
            validation_mean=score[2], validation=tables[class_name][best][1]))
    if not args.loco or len(classes) < 2:
        return
    for class_name in classes:
        others = [k for k in classes if k != class_name]
        loco, loco_score = choose(tables, others, keys, args.criterion)
        loco_config = tables[class_name][loco][0]
        print(f"{name + LOCO} {class_name}: {describe(loco_config)}")
        apply(args, family, name + LOCO, class_name, loco_config, dict(
            criterion=args.criterion, classes=others, validation_criterion=loco_score[0],
            validation_mean=loco_score[2], validation=tables[class_name][loco][1],
            same_as_global=loco == best))


def main():
    args = parse_args()
    if args.name:
        families = {args.name: {e: s for m in args.methods
                                for e, s in exports(args.results, m, args.variants).items()}}
    else:
        families = {m: exports(args.results, m, args.variants) for m in args.methods}
    for name, family in families.items():
        if not family:
            raise ValueError(f"{name}: no exports of {args.methods} with variants {args.variants}")
        select_family(args, name, family)


if __name__ == '__main__':
    main()
