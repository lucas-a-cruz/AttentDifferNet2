"""Build one MVTec-layout dataset per subset, with links to the original files.

    python -m baselines.materialize --dataset <insplad-seg> --classes vari-grip

Result: ``<splits_root>/{val,holdout}/<dataset name>/<class>/`` with the full
``train`` folder, only the subset images in ``test`` and the full ``ground_truth``.
Keeping the dataset name preserves the planned recipes of ``config.py``, and
training on the ``val`` copy makes every epoch selection use the validation images.
"""

import argparse
import os
import shutil

from baselines.common import SUBSETS, link_file, load_split, subset_dataset


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--splits', default='splits')
    parser.add_argument('--splits_root', default='data_splits')
    return parser.parse_args()


def link_tree(src_dir, dst_dir):
    for dirpath, _, files in os.walk(src_dir, followlinks=True):
        for name in files:
            src = os.path.join(dirpath, name)
            link_file(src, os.path.join(dst_dir, os.path.relpath(src, src_dir)))


def materialize_class(dataset, class_name, manifest, splits_root):
    source = os.path.join(dataset, class_name)
    dataset_name = os.path.basename(os.path.normpath(dataset))
    for subset in SUBSETS:
        target = os.path.join(subset_dataset(splits_root, subset, dataset_name), class_name)
        if os.path.isdir(target):
            shutil.rmtree(target)
        link_tree(os.path.join(source, 'train'), os.path.join(target, 'train'))
        link_tree(os.path.join(source, 'ground_truth'), os.path.join(target, 'ground_truth'))
        os.makedirs(os.path.join(target, 'test', 'good'), exist_ok=True)
        for image in manifest[subset]:
            link_file(os.path.join(source, image), os.path.join(target, image))
        print(f"{class_name}/{subset}: {len(manifest[subset])} test images -> {target}")


def main():
    args = parse_args()
    for class_name in args.classes:
        materialize_class(args.dataset, class_name, load_split(args.splits, class_name),
                          args.splits_root)


if __name__ == '__main__':
    main()
