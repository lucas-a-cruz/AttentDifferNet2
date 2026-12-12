"""Qualitative comparison: anomaly maps of every method on the same hold-out images.

    python -m baselines.qualitative --dataset_name insplad-seg

The images are picked by fixed rules, not by looking at the maps: per class, the anomalous
hold-out image with the median defect area and the normal hold-out image with the highest mean
score percentile over the methods (the hardest normal image). Each map is shown on a fixed
scale per method and class, taken from its validation maps (50th to 99.9th percentile of the
pixel scores), so maps are comparable across images. The frame of a map is green when the
image score is on the right side of the method's validation threshold (best F1) and red when
it is not. Writes ``anomalous.pdf/png``, ``normal.pdf/png`` and ``selection.csv``.
"""

import argparse
import csv
import os

import numpy as np
from PIL import Image

from baselines.common import load_outputs, output_dir, subset_dataset
from baselines.evaluate_maps import load_masks

METHODS = (('adn2-train+global', 'AttentDifferNet2'), ('rdpp', 'RD++'), ('dinomaly', 'Dinomaly'),
           ('patchcore', 'PatchCore'), ('cflow', 'CFLOW-AD'))
SHORT = {'glass-insulator': 'glass', 'lightning-rod-suspension': 'lightning-rod',
         'polymer-insulator-upper-shackle': 'polymer', 'vari-grip': 'vari-grip',
         'yoke-suspension': 'yoke'}
SIZE = 448
PERCENTILES = (50, 99.9)
RIGHT, WRONG = '#00b894', '#e03131'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--results', default='results')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--classes', nargs='+', default=list(SHORT))
    parser.add_argument('--methods', nargs='+', default=[m for m, _ in METHODS],
                        help='exports to show; names of known methods are shortened')
    parser.add_argument('--output', default='results/qualitative')
    return parser.parse_args()


def best_f1_threshold(labels, scores):
    order = np.argsort(-scores)
    sorted_scores, hits = scores[order], labels[order].astype(float)
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(hits) + 1)
    recall = tp / max(hits.sum(), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(sorted_scores[int(np.argmax(f1))])


def display_range(maps, rng, n_pixels=2_000_000):
    flat = np.asarray(maps, dtype=np.float32).reshape(-1)
    if flat.size > n_pixels:
        flat = flat[rng.choice(flat.size, n_pixels, replace=False)]
    lo, hi = np.percentile(flat, PERCENTILES)
    return float(lo), float(max(hi, lo + 1e-6))


def load_method(results, method, class_name, rng):
    images, labels, scores, maps, _ = load_outputs(output_dir(results, method, class_name, 'holdout'))
    _, val_labels, val_scores, val_maps, _ = load_outputs(output_dir(results, method, class_name, 'val'))
    return dict(index={image: i for i, image in enumerate(images)}, labels=labels,
                scores=np.asarray(scores, dtype=np.float64), maps=maps,
                range=display_range(val_maps, rng),
                threshold=best_f1_threshold(val_labels, np.asarray(val_scores, dtype=np.float64)))


def percentile_rank(values):
    return np.argsort(np.argsort(values)) / max(len(values) - 1, 1)


def select_images(images, labels, masks, methods):
    anomalous = [i for i, label in enumerate(labels) if label]
    areas = np.array([masks[i].sum() for i in anomalous])
    median = anomalous[int(np.argsort(areas)[len(areas) // 2])]
    normal = np.array([i for i, label in enumerate(labels) if not label])
    ranks = np.mean([percentile_rank(np.array([m['scores'][m['index'][images[i]]] for i in normal]))
                     for m in methods.values()], axis=0)
    return dict(anomalous=median, normal=int(normal[int(np.argmax(ranks))]))


def load_image(dataset_root, class_name, image):
    path = os.path.join(dataset_root, class_name, image)
    return np.asarray(Image.open(path).convert('RGB').resize((SIZE, SIZE), Image.BILINEAR))


def map_cell(method, j, label):
    lo, hi = method['range']
    amap = np.clip((np.asarray(method['maps'][j], dtype=np.float32) - lo) / (hi - lo), 0, 1)
    return dict(map=amap, score=float(method['scores'][j]),
                correct=bool((method['scores'][j] >= method['threshold']) == label))


def make_row(root, class_name, image, mask, label, methods):
    return dict(image=image, picture=load_image(root, class_name, image), mask=mask,
                area=float(mask.mean()),
                maps={name: map_cell(m, m['index'][image], label) for name, m in methods.items()})


def load_class(args, class_name, rng):
    root = subset_dataset(args.splits_root, 'holdout', args.dataset_name)
    methods = {m: load_method(args.results, m, class_name, rng) for m in args.methods}
    first = methods[args.methods[0]]
    images = sorted(first['index'], key=first['index'].get)
    return root, methods, images, first['labels'], load_masks(root, class_name, images)


def class_panels(args, class_name, rng):
    root, methods, images, labels, masks = load_class(args, class_name, rng)
    return {kind: make_row(root, class_name, images[i], masks[i], labels[i], methods)
            for kind, i in select_images(images, labels, masks, methods).items()}


def label_of(method):
    return dict(METHODS).get(method, method)


def plot(args, panels, kind):
    rows = [(SHORT.get(class_name, class_name), kinds[kind]) for class_name, kinds in panels.items()]
    plot_rows(args.methods, rows, os.path.join(args.output, kind))


def plot_rows(methods, rows, path):
    """Grid of ``(label, row)`` rows; writes ``path``.pdf and ``path``.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    columns = ['Image', 'Ground truth'] + [label_of(m) for m in methods]
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(1.45 * len(columns), 1.5 * len(rows)),
                             squeeze=False, gridspec_kw=dict(wspace=0.04, hspace=0.06))
    for r, (label, row) in enumerate(rows):
        cells = [(row['picture'], None, None), (row['mask'], 'gray', None)]
        cells += [(row['maps'][m]['map'], 'jet', RIGHT if row['maps'][m]['correct'] else WRONG)
                  for m in methods]
        for c, (content, cmap, frame) in enumerate(cells):
            ax = axes[r, c]
            if cmap == 'jet':
                ax.imshow(row['picture'])
                ax.imshow(content, cmap=cmap, vmin=0, vmax=1, alpha=0.5)
            else:
                ax.imshow(content, cmap=cmap)
            if c == 0 and row['mask'].any():
                ax.contour(row['mask'], levels=[0.5], colors='white', linewidths=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(frame or 'white')
                spine.set_linewidth(2.2 if frame else 0)
            if r == 0:
                ax.set_title(columns[c], fontsize=8)
            if c == 0:
                ax.set_ylabel(label, fontsize=8)
    for extension in ('pdf', 'png'):
        fig.savefig(f'{path}.{extension}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def write_selection(args, panels):
    with open(os.path.join(args.output, 'selection.csv'), 'w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['class_name', 'kind', 'image', 'defect_area'] +
                        [f'{m}_{k}' for m in args.methods for k in ('score', 'correct')])
        for class_name, kinds in panels.items():
            for kind, row in kinds.items():
                writer.writerow([class_name, kind, row['image'], f"{row['area']:.5f}"] +
                                [v for m in args.methods
                                 for v in (f"{row['maps'][m]['score']:.6g}", int(row['maps'][m]['correct']))])


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    rng = np.random.default_rng(0)
    panels = {class_name: class_panels(args, class_name, rng) for class_name in args.classes}
    for kind in ('anomalous', 'normal'):
        plot(args, panels, kind)
    write_selection(args, panels)
    print(f"-> {args.output}/anomalous.pdf, normal.pdf, selection.csv")


if __name__ == '__main__':
    main()
