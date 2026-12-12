"""Where AttentDifferNet2 and the baselines disagree, and what those cases have in common.

    python -m baselines.disagreement --dataset_name insplad-seg

The first method is the reference. Image level: every method decides on each hold-out image with
its validation threshold (best F1); images that only the reference gets right, or that only the
baselines get right, are counted and described by defect type and area. Pixel level: every
ground-truth defect region (connected component) gets the fraction of its pixels above the
method's threshold at 5% false-positive rate on validation normal pixels, and the regions are
grouped by area, to see whether the reference loses mostly on small defects.

Explanatory measures: the clutter of each scene (mean gradient magnitude of the image, split in
terciles within each class), the area of each map above the pixel threshold, and, on anomalous
images, whether the map peak falls on the defect (pointing game) and how many standard
deviations the defect stands out from a ring around it and from the rest of the image.

Writes ``images.csv``, ``image_summary.csv``, ``regions.csv``, ``region_summary.csv``,
``clutter_summary.csv``, ``map_quality_summary.csv`` and the example figures
``reference_only``, ``baselines_only`` (also split in ``_anomalous`` and ``_normal``) and
``small_defects`` (pdf and png).
"""

import argparse
import csv
import os

import numpy as np
from scipy import ndimage

from baselines import qualitative as q

AREA_EDGES = (0.001, 0.005, 0.02)
CLUTTER_BINS = ('low', 'medium', 'high')
POINTING_MARGIN, RING_INNER, RING_OUTER = 8, 4, 24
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


def scene_clutter(picture):
    """Mean gradient magnitude of the grey image in [0, 1]: how busy the scene is."""
    grey = picture.astype(np.float32).mean(axis=2) / 255.0
    return float(np.hypot(ndimage.sobel(grey, 0), ndimage.sobel(grey, 1)).mean())


def map_quality(amap, mask):
    """Whether the map peak falls on the defect, and how much the defect stands out from its
    surroundings (ring around it) and from the rest of the image, in standard deviations."""
    near = ndimage.binary_dilation(mask, iterations=POINTING_MARGIN)
    inner = ndimage.binary_dilation(mask, iterations=RING_INNER)
    ring = ndimage.binary_dilation(mask, iterations=RING_OUTER) & ~inner
    rest = ~inner
    inside = amap[mask].mean()

    def contrast(region):
        values = amap[region]
        return float((inside - values.mean()) / (values.std() + 1e-8)) if values.size else float('nan')

    return dict(pointing=int(near.flat[int(np.argmax(amap))]), ring_contrast=contrast(ring),
                global_contrast=contrast(rest))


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

    thresholds = {n: normal_pixel_threshold(args.results, n, class_name, rng) for n in names}
    clutter = np.array([scene_clutter(q.load_image(root, class_name, image)) for image in images])
    clutter_bin = np.minimum((q.percentile_rank(clutter) * len(CLUTTER_BINS)).astype(int),
                             len(CLUTTER_BINS) - 1)
    image_rows, region_rows = [], []
    for i, image in enumerate(images):
        maps = {n: np.asarray(methods[n]['maps'][methods[n]['index'][image]], dtype=np.float32)
                for n in names}
        row = dict(class_name=class_name, image=image, label=int(labels[i]),
                   defect_type=defect_type(image), defect_area=float(masks[i].mean()),
                   clutter=float(clutter[i]), clutter_bin=CLUTTER_BINS[clutter_bin[i]],
                   **{f'{n}_correct': int(correct[n][i]) for n in names},
                   **{f'{n}_margin': float(margin[n][i]) for n in names},
                   **{f'{n}_marked_area': float(np.mean(maps[n] > thresholds[n])) for n in names})
        if labels[i]:
            for n in names:
                row.update({f'{n}_{k}': v for k, v in map_quality(maps[n], masks[i]).items()})
            for k, region in enumerate(regions_of(masks[i])):
                fraction = float(region.mean())
                region_rows.append(dict(class_name=class_name, image=image, region=k,
                                        defect_type=defect_type(image), area=fraction,
                                        area_bin=area_bin(fraction),
                                        **{f'{n}_coverage': float(np.mean(maps[n][region] > thresholds[n]))
                                           for n in names}))
        image_rows.append(row)

    examples = {}
    gap = margin[ref] - np.mean([margin[o] for o in others], axis=0)
    ref_only = correct[ref] & (others_right < majority)
    others_only = ~correct[ref] & (others_right > majority)
    picks = {'reference_only': (ref_only, 1), 'baselines_only': (others_only, -1)}
    for kind, (allowed, sign) in list(picks.items()):
        for label, suffix in ((1, '_anomalous'), (0, '_normal')):
            picks[kind + suffix] = (allowed & (labels == label), sign)
    for kind, (allowed, sign) in picks.items():
        if allowed.any():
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


def clutter_summary(image_rows, names):
    """Per scene-clutter tercile (within each class): image error rates and the area of the
    normal images marked above the pixel threshold."""
    rows = []
    for bin_name in CLUTTER_BINS:
        part = [r for r in image_rows if r['clutter_bin'] == bin_name]
        normal = [r for r in part if not r['label']]
        anomalous = [r for r in part if r['label']]
        for n in names:
            rows.append(dict(clutter_bin=bin_name, method=n, n_normal=len(normal),
                             n_anomalous=len(anomalous),
                             false_alarm_rate=mean_of(normal, lambda r: 1 - r[f'{n}_correct']),
                             miss_rate=mean_of(anomalous, lambda r: 1 - r[f'{n}_correct']),
                             normal_marked_area=mean_of(normal, lambda r: r[f'{n}_marked_area'])))
    return rows


def map_quality_summary(image_rows, names):
    """Per class and method, over the anomalous images: pointing rate and median contrasts."""
    rows = []
    for class_name in sorted({r['class_name'] for r in image_rows}) + ['all']:
        part = [r for r in image_rows if r['label'] and class_name in ('all', r['class_name'])]
        for n in names:
            rows.append(dict(class_name=class_name, method=n, n=len(part),
                             pointing=mean_of(part, lambda r: r[f'{n}_pointing']),
                             ring_contrast=median_of(part, f'{n}_ring_contrast'),
                             global_contrast=median_of(part, f'{n}_global_contrast'),
                             anomalous_marked_area=mean_of(part, lambda r: r[f'{n}_marked_area'])))
    return rows


def mean_of(rows, value):
    return float(np.mean([value(r) for r in rows])) if rows else float('nan')


def median_of(rows, key):
    values = [r[key] for r in rows if not np.isnan(r[key])]
    return float(np.median(values)) if values else float('nan')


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
    write_csv(os.path.join(args.output, 'clutter_summary.csv'), clutter_summary(image_rows, args.methods))
    write_csv(os.path.join(args.output, 'map_quality_summary.csv'),
              map_quality_summary(image_rows, args.methods))
    write_csv(os.path.join(args.output, 'region_summary.csv'), region_summary(region_rows, args.methods))
    for kind, rows in examples.items():
        q.plot_rows(args.methods, rows, os.path.join(args.output, kind))
    print(f"-> {args.output}: images.csv, image_summary.csv, regions.csv, region_summary.csv, "
          f"{', '.join(examples)}")


if __name__ == '__main__':
    main()
