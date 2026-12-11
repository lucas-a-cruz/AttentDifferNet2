"""SEDifferNet + pixel head under the comparison protocol.

    python -m baselines.run_sedifferent --classes vari-grip
    python -m baselines.run_sedifferent --classes vari-grip --model_dir <run>   # skip training
    python -m baselines.run_sedifferent --classes vari-grip --recipe baseline \
        --image_head_from results/sedifferent/runs                           # pixel head only
    python -m baselines.run_sedifferent --classes vari-grip --recipe train_c19 \
        --name adn2-train_c19 --image_head_from results/sedifferent/runs \
        --image_scores_from sedifferent --variants plain flips reflect+flips

Training runs ``train.py`` on the ``val`` copy of the dataset, so the epochs of both
heads are selected on the validation images only. Then the maps of the ``val`` and
``holdout`` images are exported in the common format, as ``sedifferent`` for the
default recipe and ``sedifferent-<recipe>`` for the others (``--name`` overrides it). The
recipes only change the pixel head, so ``--image_head_from`` reuses the newest
``<class>/image_head.pt`` found under the first of its folders of earlier runs that has one and
trains only the pixel head; a class without an image head there trains both heads.

``--reuse`` and ``--pixel_heads_from`` skip the classes whose pixel head of the same recipe
was already trained (under ``<results>/<name>/runs`` or another folder of runs).

``--variants`` exports, instead of the recipe's map, the inference variants of the
baselines (padding and TTA) with the NLL of each level (``baselines/levels.py``), so that
``postprocess_maps.py`` and ``select_config.py`` choose levels, aggregation, upsampling,
sigma and image score with the same code for every method. The image score is always the
image head's; ``--image_scores_from`` reads it from the first of the given exports of the same
image head that exists instead of running the 64 rotations again, and times the image head on a
few images only.
"""

import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import Subset
from tqdm import tqdm

import config as c
from baselines.common import (ROOT, SCORES_FILE, SUBSETS, VARIANTS, load_outputs, output_dir,
                              relative_image, save_outputs, split_variant, subset_dataset)
from baselines.levels import save_levels
from core import data
from core.data import TestDataset
from core.evaluation import image_views
from core.inference import AnomalyDetector
from core.model import image_anomaly_score
from core.pixel_head import SCORE_MODES, compute_level_stats, level_channels, levels_to_str
from core.recipes import resolve_recipe
from core.utils import (IMAGE_HEAD_FILE, PIXEL_HEAD_FILE, latest_run, resolve_device,
                        resolve_models, set_seed)

METHOD = 'sedifferent'
PAD = 112
TIMING_IMAGES = 16


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--results', default='results')
    parser.add_argument('--model_dir', default=None, help='existing training run; skips training')
    parser.add_argument('--image_head_from', nargs='+', default=None,
                        help='folders of earlier runs whose image heads are reused, in order')
    parser.add_argument('--recipe', default=c.pixel_recipe, choices=sorted(c.PIXEL_RECIPES))
    parser.add_argument('--name', default=None,
                        help='method folder of the runs and exports (default: sedifferent[-<recipe>])')
    parser.add_argument('--reuse', action='store_true',
                        help='reuse the newest pixel head of each class under <results>/<name>/runs')
    parser.add_argument('--pixel_heads_from', default=None,
                        help='folder of earlier runs of the same recipe whose pixel heads are reused')
    parser.add_argument('--variants', nargs='+', default=None, choices=VARIANTS,
                        help='export these inference variants with the per-level NLL')
    parser.add_argument('--image_scores_from', nargs='+', default=None,
                        help='methods whose exported image-head scores are reused, in order')
    parser.add_argument('--image_epochs', nargs=2, type=int, default=None)
    parser.add_argument('--pixel_epochs', type=int, default=None)
    parser.add_argument('--device', default=c.device)
    args = parser.parse_args()
    args.name = args.name or method_name(args.recipe)
    return args


def method_name(recipe):
    return METHOD if recipe == c.pixel_recipe else f'{METHOD}-{recipe}'


def runs_root(args):
    return os.path.abspath(os.path.join(args.results, args.name, 'runs'))


def train(args, val_dataset, classes, image_head=None):
    runs_dir = os.path.join(runs_root(args), '+'.join(classes))
    command = [sys.executable, 'train.py', '--dataset', os.path.abspath(val_dataset),
               '--classes', *classes, '--recipe', args.recipe, '--output_dir', runs_dir,
               '--device', args.device]
    if image_head:
        command += ['--image_head', os.path.abspath(image_head)]
    if args.image_epochs:
        command += ['--image_epochs', *map(str, args.image_epochs)]
    if args.pixel_epochs:
        command += ['--pixel_epochs', str(args.pixel_epochs)]
    subprocess.run(command, cwd=ROOT, check=True)
    return latest_run(runs_dir)


def newest_checkpoint(root, class_name, file_name):
    found = glob.glob(os.path.join(root, '**', class_name, file_name), recursive=True)
    return max(found, key=os.path.getmtime) if found else None


def newest_image_head(roots, class_name):
    """Newest image head of ``class_name`` under the first of ``roots`` that has one, or ``None``."""
    return next(filter(None, (newest_checkpoint(r, class_name, IMAGE_HEAD_FILE) for r in roots or [])),
                None)


def reused_models(args, val_dataset, class_name):
    """``(image_head, pixel_head)`` of an earlier pixel head of the same recipe, or ``None``."""
    roots = [args.pixel_heads_from] if args.pixel_heads_from else []
    roots += [runs_root(args)] if args.reuse else []
    pixel_head = next(filter(None, (newest_checkpoint(r, class_name, PIXEL_HEAD_FILE) for r in roots)), None)
    if not pixel_head:
        return None
    ckpt = torch.load(pixel_head, map_location='cpu', weights_only=False)
    trained, wanted = ckpt.get('training_recipe') or {}, resolve_recipe(val_dataset, class_name, args.recipe)
    if any(key in trained and trained[key] != wanted[key] for key in ('training', 'epochs', 'eval_interval')):
        raise ValueError(f"{pixel_head} was not trained with the {args.recipe} recipe")
    image_head = ckpt.get('image_head')
    if not (image_head and os.path.isfile(image_head)):
        image_head = (newest_image_head(args.image_head_from, class_name)
                      or os.path.join(os.path.dirname(pixel_head), IMAGE_HEAD_FILE))
    print(f"{class_name}: reusing {pixel_head}")
    return image_head, pixel_head


def class_models(args, val_dataset):
    """``{class: (image_head, pixel_head)}``, training whatever is missing."""
    if args.model_dir:
        return {k: resolve_models(k, args.model_dir) for k in args.classes}
    models = {k: reused_models(args, val_dataset, k) for k in args.classes}
    image_heads = {k: newest_image_head(args.image_head_from, k)
                   for k, found in models.items() if found is None}
    for class_name, image_head in image_heads.items():
        if image_head:
            run = train(args, val_dataset, [class_name], image_head)
            models[class_name] = (image_head, os.path.join(run, class_name, PIXEL_HEAD_FILE))
    untrained = [k for k, image_head in image_heads.items() if not image_head]
    if untrained:
        run = train(args, val_dataset, untrained)
        models.update({k: resolve_models(k, run) for k in untrained})
    return models


def synchronize(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def run_model(detector, views, image=True, pixel=True):
    score = (image_anomaly_score(detector.image_model, image_views(views, detector.device))
             if image else None)
    nll = detector.pixel_head.nll(data.first_view(views, detector.device))[0].numpy() if pixel else None
    return score, nll


def timed_pass(detector, dataset, image=True, pixel=True, limit=None):
    """Image-head scores and per-level NLL of the images of ``dataset``, and the seconds per image
    spent in the model, timed as the baselines: the images are loaded and resized outside the
    clock, the first one warms the device up, and the clock waits for the device."""
    indices = range(len(dataset) if limit is None else min(limit, len(dataset)))
    scores, nll, seconds = [], [], 0.0
    with torch.no_grad():
        for i, (views, _) in enumerate(tqdm(data.loader(Subset(dataset, indices)), leave=False)):
            views = views.to(detector.device)
            if i == 0:
                run_model(detector, views, image, pixel)
            synchronize(detector.device)
            start = time.perf_counter()
            score, levels = run_model(detector, views, image, pixel)
            synchronize(detector.device)
            seconds += time.perf_counter() - start
            scores.append(score)
            nll.append(levels)
    return scores, nll, seconds / len(indices)


def subset_dataset_images(roots, class_name, subset):
    dataset = TestDataset(roots[subset], class_name)
    class_dir = os.path.join(roots[subset], class_name)
    return dataset, [relative_image(path, class_dir) for path, _, _ in dataset.samples]


def image_head_scores(args, detector, roots, class_name, subset):
    """``(scores, seconds per image)`` of the image head. With ``--image_scores_from`` the scores
    are read from that export and only ``TIMING_IMAGES`` images are scored, for the time."""
    dataset, images = subset_dataset_images(roots, class_name, subset)
    sources = [output_dir(args.results, m, class_name, subset) for m in args.image_scores_from or []]
    source = next((d for d in sources if os.path.isfile(os.path.join(d, SCORES_FILE))), None)
    if not source:
        scores, _, seconds = timed_pass(detector, dataset, pixel=False)
        return scores, seconds
    stored, _, values, _, _ = load_outputs(source)
    lookup = dict(zip(stored, values))
    _, _, seconds = timed_pass(detector, dataset, pixel=False, limit=TIMING_IMAGES)
    return [lookup[image] for image in images], seconds


def export(args, name, detector, roots, class_name, subset, scores, image_seconds, info=None):
    """Pixel head of ``detector`` on one subset, saved with the image-head ``scores``."""
    dataset, images = subset_dataset_images(roots, class_name, subset)
    _, nll, seconds = timed_pass(detector, dataset, image=False)
    nll = np.stack(nll)
    start = time.perf_counter()
    maps = list(detector.maps(nll))
    seconds += image_seconds + (time.perf_counter() - start) / len(images)
    out_dir = output_dir(args.results, name, class_name, subset)
    save_outputs(out_dir, images, dataset.labels, scores, maps, seconds)
    if info is not None:
        save_levels(out_dir, [list(levels) for levels in nll], info)


def variant_detector(models, variant, device):
    """Detector whose map is the plain sum of the levels, without smoothing, for ``variant``."""
    pad_mode, tta = split_variant(variant)
    recipe = dict(c.PIXEL_INFERENCE_DEFAULTS, pad=PAD if pad_mode else 0,
                  pad_mode=pad_mode or 'reflect', tta=tta, score_mode='raw', sigma=0.0)
    detector = AnomalyDetector(*models, device, recipe_override=recipe)
    detector.recipe['levels'] = levels_to_str(detector.pixel_head.trained_levels)
    return detector


def export_variants(args, models, class_name, roots, device):
    base = AnomalyDetector(*models, device)
    scores = {subset: image_head_scores(args, base, roots, class_name, subset) for subset in SUBSETS}
    stats_set = data.TrainDataset(roots['val'], class_name, n_views=1, transform=data.eval_transform())
    level_stats = {}
    for variant in args.variants:
        detector = variant_detector(models, variant, device)
        head = detector.pixel_head
        padding = detector.recipe['pad_mode'] if detector.recipe['pad'] else 'none'
        if padding not in level_stats:
            level_stats[padding] = compute_level_stats(head, data.loader(stats_set))
        info = dict(modes=list(SCORE_MODES), mean=[m for m, _ in level_stats[padding]],
                    std=[s for _, s in level_stats[padding]],
                    channels=[level_channels(head.recipe)[level] for level in head.trained_levels])
        name = args.name if variant == 'plain' else f'{args.name}+{variant}'
        for subset in SUBSETS:
            export(args, name, detector, roots, class_name, subset, *scores[subset], info=info)
        print(f"{class_name}: exported {name}")


def main():
    args = parse_args()
    set_seed(c.seed)
    device = resolve_device(args.device)
    roots = {subset: subset_dataset(args.splits_root, subset, args.dataset_name)
             for subset in SUBSETS}
    for class_name, models in class_models(args, roots['val']).items():
        if args.variants:
            export_variants(args, models, class_name, roots, device)
            continue
        detector = AnomalyDetector(*models, device)
        print(f"{class_name}: {detector.describe()}")
        for subset in SUBSETS:
            export(args, args.name, detector, roots, class_name, subset,
                   *image_head_scores(args, detector, roots, class_name, subset))


if __name__ == '__main__':
    main()
