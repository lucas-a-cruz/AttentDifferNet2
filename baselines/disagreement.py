"""Where AttentDifferNet2 and the baselines disagree, and what those cases have in common.

    python -m baselines.disagreement --dataset_name insplad-seg

The first method is the reference. Image level: every method decides on each hold-out image with
its validation threshold (best F1); images that only the reference gets right, or that only the
baselines get right, are counted and described by defect type and area. Pixel level: every
ground-truth defect region (connected component) gets the fraction of its pixels above the
method's threshold at 5% false-positive rate on validation normal pixels, and the regions are
grouped by area, to see whether the reference loses mostly on small defects.

Writes ``images.csv``, ``image_summary.csv``, ``regions.csv``, ``region_summary.csv`` and the
example figures ``reference_only``, ``baselines_only`` and ``small_defects`` (pdf and png).
"""

import argparse
import csv
import os

import numpy as np
from scipy import ndimage

from baselines import qualitative as q

AREA_EDGES = (0.001, 0.005, 0.02)
AREA_BINS = ('<0.1%', '0.1-0.5%', '0.5-2%', '>2%')
PIXEL_FPR = 0.05


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--results', default='results')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--classes', nargs='+', default=list(q.SHORT))
    parser.add_argument('--methods', nargs='+', default=[m for m, _ in q.METHODS],
                        help='the first one is the reference')
    parser.add_argument('--output', default='results/disagreement')
    return parser.parse_args()


def normal_pixel_threshold(results, method, class_name, rng, n_images=200):
    _, labels, _, maps, _ = q.load_outputs(q.output_dir(results, method, class_name, 'val'))
    normal = np.flatnonzero(labels == 0)
    normal = np.sort(rng.choice(normal, min(n_images, len(normal)), replace=False))
    pixels = np.concatenate([np.asarray(maps[i], dtype=np.float32).ravel() for i in normal])
    return float(np.quantile(pixels, 1 - PIXEL_FPR))


def margins(method, images, labels):
    """Signed distance to the threshold in hold-out score ranks: >= 0 means a correct decision."""
    scores = np.array([method['scores'][method['index'][image]] for image in images])
    ranks = q.percentile_rank(scores)
    threshold_rank = np.mean(scores < method['threshold'])
    sign = np.where(labels == 1, 1.0, -1.0)
    correct = (scores >= method['threshold']) == (labels == 1)
    return sign * (ranks - threshold_rank), correct


def defect_type(image):
    parts = image.split('/')
    return parts[-2] if len(parts) > 1 else ''


def area_bin(fraction):
    return AREA_BINS[int(np.searchsorted(AREA_EDGES, fraction, side='right'))]


def regions_of(mask):
    labelled, n = ndimage.label(mask)
    return [labelled == k for k in range(1, n + 1)]


def analyse_class(args, class_name, rng):
    root, methods, images, labels, masks = q.load_class(args, class_name, rng)
    labels = np.asarray(labels)
    names = args.methods
    ref, others = names[0], names[1:]
    margin, correct = {}, {}
    for name in names:
        margin[name], correct[name] = margins(methods[name], images, labels)
    others_right = np.sum([correct[o] for o in others], axis=0)
    majority = len(others) / 2

    image_rows = []
    for i, image in enumerate(images):
        image_rows.append(dict(class_name=class_name, image=image, label=int(labels[i]),
                               defect_type=defect_type(image), defect_area=float(masks[i].mean()),
                               **{f'{n}_correct': int(correct[n][i]) for n in names},
                               **{f'{n}_margin': float(margin[n][i]) for n in names}))

    thresholds = {n: normal_pixel_threshold(args.results, n, class_name, rng) for n in names}
    region_rows = []
    for i in np.flatnonzero(labels == 1):
        maps = {n: np.asarray(methods[n]['maps'][methods[n]['index'][images[i]]], dtype=np.float32)
                for n in names}
        for k, region in enumerate(regions_of(masks[i])):
            fraction = float(region.mean())
            region_rows.append(dict(class_name=class_name, image=images[i], region=k,
                                    defect_type=defect_type(images[i]), area=fraction,
                                    area_bin=area_bin(fraction),
                                    **{f'{n}_coverage': float(np.mean(maps[n][region] > thresholds[n]))
                                       for n in names}))

    examples = {}
    gap = margin[ref] - np.mean([margin[o] for o in others], axis=0)
    picks = dict(reference_only=correct[ref] & (others_right < majority),
                 baselines_only=~correct[ref] & (others_right > majority))
    for kind, allowed in picks.items():
        if allowed.any():
            sign = 1 if kind == 'reference_only' else -1
            i = int(np.flatnonzero(allowed)[np.argmax(sign * gap[allowed])])
            examples[kind] = q.make_row(root, class_name, images[i], masks[i], labels[i], methods)
    if region_rows:
        small = [r for r in region_rows if r['area'] < AREA_EDGES[1]] or region_rows
        best = max(small, key=lambda r: max(r[f'{o}_coverage'] for o in others) - r[f'{ref}_coverage'])
        i = images.index(best['image'])
        examples['small_defects'] = q.make_row(root, class_name, images[i], masks[i], labels[i], methods)
    return image_rows, region_rows, examples


def image_summary(image_rows, names):
    ref, others = names[0], names[1:]
    rows = []
    for class_name in sorted({r['class_name'] for r in image_rows}) + ['all']:
        subset = [r for r in image_rows if class_name in ('all', r['class_name'])]
        for other in others:
            for label, kind in ((1, 'anomalous'), (0, 'normal')):
                part = [r for r in subset if r['label'] == label]
                ref_only = [r for r in part if r[f'{ref}_correct'] and not r[f'{other}_correct']]
                other_only = [r for r in part if r[f'{other}_correct'] and not r[f'{ref}_correct']]
                row = dict(class_name=class_name, baseline=other, kind=kind, n=len(part),
                           both_right=sum(r[f'{ref}_correct'] and r[f'{other}_correct'] for r in part),
                           reference_only=len(ref_only), baseline_only=len(other_only),
                           both_wrong=sum(not r[f'{ref}_correct'] and not r[f'{other}_correct']
                                          for r in part))
                if label:
                    row['median_area_reference_only'] = median_area(ref_only)
                    row['median_area_baseline_only'] = median_area(other_only)
                rows.append(row)
    return rows


def median_area(rows):
    return float(np.median([r['defect_area'] for r in rows])) if rows else float('nan')


def region_summary(region_rows, names):
    rows = []
    for class_name in sorted({r['class_name'] for r in region_rows}) + ['all']:
        for bin_name in AREA_BINS:
            part = [r for r in region_rows
                    if class_name in ('all', r['class_name']) and r['area_bin'] == bin_name]
            row = dict(class_name=class_name, area_bin=bin_name, n_regions=len(part))
            for n in names:
                row[f'{n}_coverage'] = float(np.mean([r[f'{n}_coverage'] for r in part])) if part else float('nan')
            rows.append(row)
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, restval='')
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    rng = np.random.default_rng(0)
    image_rows, region_rows, examples = [], [], {}
    for class_name in args.classes:
        images, regions, picked = analyse_class(args, class_name, rng)
        image_rows += images
        region_rows += regions
        for kind, row in picked.items():
            examples.setdefault(kind, []).append((q.SHORT.get(class_name, class_name), row))
    write_csv(os.path.join(args.output, 'images.csv'), image_rows)
    write_csv(os.path.join(args.output, 'image_summary.csv'), image_summary(image_rows, args.methods))
    write_csv(os.path.join(args.output, 'regions.csv'), region_rows)
    write_csv(os.path.join(args.output, 'region_summary.csv'), region_summary(region_rows, args.methods))
    for kind, rows in examples.items():
        q.plot_rows(args.methods, rows, os.path.join(args.output, kind))
    print(f"-> {args.output}: images.csv, image_summary.csv, regions.csv, region_summary.csv, "
          f"{', '.join(examples)}")


if __name__ == '__main__':
    main()
