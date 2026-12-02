"""Split each class test set into validation and holdout, stratified by defect folder.

    python -m baselines.make_split --dataset <insplad-seg> --classes vari-grip glass-insulator

Writes ``<splits>/<class>.json`` with the image paths of each subset, relative to
the class folder. The manifests are meant to be committed so every machine uses
the same split.
"""

import argparse
import json
import os

import numpy as np

from baselines.common import IMAGE_EXTENSIONS, split_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--val_fraction', type=float, default=0.4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--splits', default='splits')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def test_images_by_defect(class_dir):
    test_dir = os.path.join(class_dir, 'test')
    groups = {}
    for defect in sorted(os.listdir(test_dir)):
        defect_dir = os.path.join(test_dir, defect)
        if os.path.isdir(defect_dir):
            groups[defect] = sorted(f'test/{defect}/{name}' for name in os.listdir(defect_dir)
                                    if name.lower().endswith(IMAGE_EXTENSIONS))
    return groups


def stratified_split(groups, val_fraction, seed):
    rng = np.random.default_rng(seed)
    val, holdout = [], []
    for defect in sorted(groups):
        images = list(groups[defect])
        rng.shuffle(images)
        n_val = int(round(len(images) * val_fraction))
        val += sorted(images[:n_val])
        holdout += sorted(images[n_val:])
    return val, holdout


def make_manifest(dataset, class_name, val_fraction, seed):
    groups = test_images_by_defect(os.path.join(dataset, class_name))
    val, holdout = stratified_split(groups, val_fraction, seed)
    counts = {subset: {defect: sum(image.split('/')[1] == defect for image in images)
                       for defect in groups}
              for subset, images in (('val', val), ('holdout', holdout))}
    return dict(class_name=class_name, dataset=os.path.basename(os.path.normpath(dataset)),
                seed=seed, val_fraction=val_fraction, counts=counts, val=val, holdout=holdout)


def main():
    args = parse_args()
    os.makedirs(args.splits, exist_ok=True)
    for class_name in args.classes:
        path = split_path(args.splits, class_name)
        if os.path.exists(path) and not args.overwrite:
            print(f"{class_name}: {path} already exists (use --overwrite to replace it)")
            continue
        manifest = make_manifest(args.dataset, class_name, args.val_fraction, args.seed)
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(manifest, fh, indent=2)
        print(f"{class_name}: {manifest['counts']}")


if __name__ == '__main__':
    main()
