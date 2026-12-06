"""SEDifferNet + pixel head under the comparison protocol.

    python -m baselines.run_sedifferent --classes vari-grip
    python -m baselines.run_sedifferent --classes vari-grip --model_dir <run>   # skip training
    python -m baselines.run_sedifferent --classes vari-grip --recipe baseline         --image_head_from results/sedifferent/runs                           # pixel head only

Training runs ``train.py`` on the ``val`` copy of the dataset, so the epochs of both
heads are selected on the validation images only. Then the maps of the ``val`` and
``holdout`` images are exported in the common format, as ``sedifferent`` for the
default recipe and ``sedifferent-<recipe>`` for the others. The recipes only change the
pixel head, so ``--image_head_from`` reuses the newest ``<class>/image_head.pt`` found under
a folder of earlier runs and trains only the pixel head.
"""

import argparse
import glob
import os
import subprocess
import sys
import time

import config as c
from baselines.common import (ROOT, SUBSETS, output_dir, relative_image, save_outputs,
                              subset_dataset)
from core.data import TestDataset
from core.inference import AnomalyDetector
from core.utils import (IMAGE_HEAD_FILE, PIXEL_HEAD_FILE, latest_run, resolve_device,
                        resolve_models, set_seed)

METHOD = 'sedifferent'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--results', default='results')
    parser.add_argument('--model_dir', default=None, help='existing training run; skips training')
    parser.add_argument('--image_head_from', default=None,
                        help='folder of earlier runs whose image heads are reused')
    parser.add_argument('--recipe', default=c.pixel_recipe, choices=sorted(c.PIXEL_RECIPES))
    parser.add_argument('--image_epochs', nargs=2, type=int, default=None)
    parser.add_argument('--pixel_epochs', type=int, default=None)
    parser.add_argument('--device', default=c.device)
    return parser.parse_args()


def method_name(recipe):
    return METHOD if recipe == c.pixel_recipe else f'{METHOD}-{recipe}'


def train(args, val_dataset, classes, image_head=None):
    runs_dir = os.path.abspath(os.path.join(args.results, method_name(args.recipe), 'runs',
                                            '+'.join(classes)))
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


def newest_image_head(runs_root, class_name):
    found = glob.glob(os.path.join(runs_root, '**', class_name, IMAGE_HEAD_FILE), recursive=True)
    if not found:
        raise FileNotFoundError(f"no {IMAGE_HEAD_FILE} of {class_name} under {runs_root}")
    return max(found, key=os.path.getmtime)


def class_models(args, val_dataset):
    """``{class: (image_head, pixel_head)}``, training whatever is missing."""
    if args.model_dir:
        return {k: resolve_models(k, args.model_dir) for k in args.classes}
    if args.image_head_from:
        models = {}
        for class_name in args.classes:
            image_head = newest_image_head(args.image_head_from, class_name)
            run = train(args, val_dataset, [class_name], image_head)
            models[class_name] = (image_head, os.path.join(run, class_name, PIXEL_HEAD_FILE))
        return models
    run = train(args, val_dataset, args.classes)
    return {k: resolve_models(k, run) for k in args.classes}


def export_subset(detector, dataset_root, class_name, out_dir):
    pixel_set = TestDataset(dataset_root, class_name, n_views=1)
    rotation_set = TestDataset(dataset_root, class_name, n_views=c.n_transforms_test)
    start = time.perf_counter()
    image_scores = detector.image_scores(rotation_set)
    maps = list(detector.maps(detector.nll(pixel_set)))
    seconds = (time.perf_counter() - start) / len(pixel_set)
    class_dir = os.path.join(dataset_root, class_name)
    images = [relative_image(path, class_dir) for path, _, _ in pixel_set.samples]
    save_outputs(out_dir, images, pixel_set.labels, image_scores, maps, seconds)


def main():
    args = parse_args()
    set_seed(c.seed)
    device = resolve_device(args.device)
    roots = {subset: subset_dataset(args.splits_root, subset, args.dataset_name)
             for subset in SUBSETS}
    for class_name, models in class_models(args, roots['val']).items():
        detector = AnomalyDetector(*models, device)
        print(f"{class_name}: {detector.describe()}")
        for subset in SUBSETS:
            export_subset(detector, roots[subset], class_name,
                          output_dir(args.results, method_name(args.recipe), class_name, subset))


if __name__ == '__main__':
    main()
