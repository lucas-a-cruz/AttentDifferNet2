"""Pick, per class, the inference variant of each method with the best validation Pixel AUROC.

    python -m baselines.select_variant --methods patchcore cflow

The candidates are the post-processed exports of a method (``<method>+post``,
``<method>+hflip+post``, ``<method>+reflect+flips+post``, ...), so padding, TTA, levels,
aggregation, upsampling, sigma and image score are all chosen on the validation, as in the
SEDifferNet recipe. Ties are broken by validation Image AUROC. The chosen outputs are
linked into ``<method>+best`` and the choice is recorded in
``<results>/<method>+best/<class>/selection.json``.
"""

import argparse
import json
import os
import re
import shutil

from baselines.common import SUBSETS, link_file, output_dir
from baselines.evaluate_maps import subfolders
from baselines.postprocess_maps import SUFFIX as POST

BEST = '+best'
VARIANT = r'(\+((reflect|replicate)(\+(hflip|flips))?|hflip|flips))?'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', default='results')
    parser.add_argument('--methods', nargs='+', default=None,
                        help='default: every method without a "+" that has two or more variants')
    parser.add_argument('--classes', nargs='+', default=None)
    return parser.parse_args()


def candidates(results, method):
    pattern = re.compile(re.escape(method) + VARIANT + re.escape(POST) + '$')
    return sorted(name for name in subfolders(results) if pattern.match(name))


def validation_score(results, candidate, class_name):
    with open(os.path.join(results, candidate, class_name, 'selection.json'), encoding='utf-8') as fh:
        selection = json.load(fh)
    return (selection['validation_pixel_auroc'],
            selection['validation_image_auroc'][selection['image_score']])


def select(results, method, class_name, names):
    available = [n for n in names
                 if os.path.isfile(os.path.join(results, n, class_name, 'selection.json'))]
    scores = {n: validation_score(results, n, class_name) for n in available}
    chosen = max(available, key=lambda n: scores[n])
    target = os.path.join(results, method + BEST, class_name)
    if os.path.isdir(target):
        shutil.rmtree(target)
    for subset in SUBSETS:
        source = output_dir(results, chosen, class_name, subset)
        for name in os.listdir(source):
            link_file(os.path.join(source, name), os.path.join(target, subset, name))
    with open(os.path.join(target, 'selection.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(chosen=chosen, validation={n: dict(pixel_auroc=p, image_auroc=i)
                                                  for n, (p, i) in scores.items()}), fh, indent=2)
    print(f"{method:>22} {class_name:<34} {chosen}  (val pixel AUROC {scores[chosen][0]:.4f})")


def main():
    args = parse_args()
    methods = args.methods or [m for m in subfolders(args.results)
                               if '+' not in m and len(candidates(args.results, m)) > 1]
    for method in methods:
        names = candidates(args.results, method)
        if not names:
            print(f"{method}: no post-processed variants")
            continue
        for class_name in args.classes or subfolders(os.path.join(args.results, names[0])):
            select(args.results, method, class_name, names)


if __name__ == '__main__':
    main()
