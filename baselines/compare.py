"""Paired bootstrap of the holdout differences between a reference method and the others.

    python -m baselines.compare --dataset_name insplad-seg --reference sedifferent

Holdout images are resampled with replacement within each class, separately for
normal and anomalous images, and every method is scored on the same resample. The
class mean uses the same draw index in every class. Pixel AUROC and AP come from
per-image histograms, so values can differ from ``summary.csv`` in the fourth
decimal. Rows of method ``<reference>:map`` compare, on the same resamples, the Image
AUROC of the reference's own image score with that of its map alone (mean of the top 1%).
Writes ``<results>/comparison.csv`` (``--output`` changes the file name).
"""

import argparse
import csv
import os

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from baselines.common import load_outputs, output_dir, subset_dataset
from baselines.evaluate_maps import load_masks, map_scores, subfolders

N_BINS = 4096
METRICS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap')
COLUMNS = ['class_name', 'method', 'metric', 'reference', 'value', 'delta', 'ci_low', 'ci_high',
           'p_value', 'n_boot']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--results', default='results')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--reference', default='sedifferent')
    parser.add_argument('--methods', nargs='+', default=None)
    parser.add_argument('--classes', nargs='+', default=None)
    parser.add_argument('--n_boot', type=int, default=1000)
    parser.add_argument('--output', default='comparison.csv')
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def pixel_histograms(maps, masks):
    """Per-image counts of anomalous and normal pixels in ``N_BINS`` score bins."""
    lo = min(float(np.min(m)) for m in maps)
    hi = max(float(np.max(m)) for m in maps)
    edges = np.linspace(lo, hi, N_BINS + 1)[1:-1]
    pos = np.zeros((len(maps), N_BINS), dtype=np.int32)
    neg = np.zeros((len(maps), N_BINS), dtype=np.int32)
    for i, (amap, mask) in enumerate(zip(maps, masks)):
        bins = np.searchsorted(edges, np.asarray(amap, dtype=np.float32).ravel(), side='right')
        labels = mask.ravel()
        pos[i] = np.bincount(bins[labels], minlength=N_BINS)
        neg[i] = np.bincount(bins[~labels], minlength=N_BINS)
    return pos, neg


def histogram_auroc_ap(pos, neg):
    """Rows of ``pos``/``neg`` are histograms; returns AUROC and AP per row."""
    n_pos, n_neg = pos.sum(1), neg.sum(1)
    neg_below = np.cumsum(neg, 1) - neg
    auroc = ((pos * neg_below).sum(1) + 0.5 * (pos * neg).sum(1)) / (n_pos * n_neg)
    tp, fp = np.cumsum(pos[:, ::-1], 1), np.cumsum(neg[:, ::-1], 1)
    precision = tp / np.maximum(tp + fp, 1)
    recall_step = np.diff(np.concatenate([np.zeros((len(pos), 1)), tp / n_pos[:, None]], 1), axis=1)
    return auroc, (recall_step * precision).sum(1)


def draws(labels, n_boot, rng):
    """Index arrays of ``n_boot`` resamples stratified by label, plus the identity."""
    groups = [np.flatnonzero(labels == value) for value in (0, 1)]
    samples = [np.arange(len(labels))]
    for _ in range(n_boot):
        samples.append(np.concatenate([rng.choice(g, len(g)) for g in groups]))
    return np.stack(samples)


def method_metrics(labels, scores, from_map, pos, neg, samples):
    """Every metric for the full holdout (row 0) and each resample (rows 1..)."""
    weights = np.stack([np.bincount(s, minlength=len(labels)) for s in samples]).astype(np.float64)
    pixel_auroc, pixel_ap = histogram_auroc_ap(weights @ pos, weights @ neg)
    return dict(image_auroc=np.array([roc_auc_score(labels[s], scores[s]) for s in samples]),
                image_ap=np.array([average_precision_score(labels[s], scores[s]) for s in samples]),
                image_auroc_map=np.array([roc_auc_score(labels[s], from_map[s]) for s in samples]),
                pixel_auroc=pixel_auroc, pixel_ap=pixel_ap)


def load_method(args, method, class_name, masks_cache):
    images, labels, scores, maps, _ = load_outputs(
        output_dir(args.results, method, class_name, 'holdout'))
    if class_name not in masks_cache:
        root = subset_dataset(args.splits_root, 'holdout', args.dataset_name)
        masks_cache[class_name] = (images, load_masks(root, class_name, images))
    ref_images, masks = masks_cache[class_name]
    if images != ref_images:
        raise ValueError(f"{method}/{class_name}: holdout images differ from the other methods")
    return labels, scores, np.asarray(map_scores(maps)), *pixel_histograms(maps, masks)


def summarize(class_name, method, metric, ref, other):
    delta = other - ref
    boot = delta[1:]
    p_value = min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)))
    return dict(class_name=class_name, method=method, metric=metric, reference=ref[0],
                value=other[0], delta=delta[0], ci_low=np.percentile(boot, 2.5),
                ci_high=np.percentile(boot, 97.5), p_value=p_value, n_boot=len(boot))


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    has_holdout = lambda m, k: os.path.isdir(output_dir(args.results, m, k, 'holdout'))
    classes = args.classes or [k for k in subfolders(os.path.join(args.results, args.reference))
                               if has_holdout(args.reference, k)]
    methods = args.methods or [m for m in subfolders(args.results) if m != args.reference
                               and all(has_holdout(m, k) for k in classes)]
    masks_cache, per_class, rows = {}, {}, []
    for class_name in classes:
        labels, *outputs = load_method(args, args.reference, class_name, masks_cache)
        samples = draws(labels, args.n_boot, rng)
        ref = method_metrics(labels, *outputs, samples)
        map_only = dict(ref, image_auroc=ref['image_auroc_map'])
        per_class.setdefault(f'{args.reference}:map', []).append((ref, map_only))
        rows.append(summarize(class_name, f'{args.reference}:map', 'image_auroc', ref['image_auroc'],
                              map_only['image_auroc']))
        for method in methods:
            other = method_metrics(*load_method(args, method, class_name, masks_cache), samples)
            per_class.setdefault(method, []).append((ref, other))
            rows += [summarize(class_name, method, m, ref[m], other[m]) for m in METRICS]
        print(f"{class_name}: {len(methods)} methods compared with {args.reference}")
    for method, pairs in per_class.items():
        for metric in METRICS if ':' not in method else ('image_auroc',):
            ref = np.mean([r[metric] for r, _ in pairs], axis=0)
            other = np.mean([o[metric] for _, o in pairs], axis=0)
            rows.append(summarize('mean', method, metric, ref, other))

    path = os.path.join(args.results, args.output)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {path}")


if __name__ == '__main__':
    main()
