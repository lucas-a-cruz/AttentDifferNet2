"""Evaluate the exported maps of every method with the same metrics code.

    python -m baselines.evaluate_maps --dataset_name insplad-seg

Holdout metrics: Image AUROC/AP, Pixel AUROC/AP, AUPRO (``core.metrics``), image accuracy/F1
at the threshold that maximizes image F1 on the validation scores, the image F1-max of the
literature (threshold chosen on the holdout labels, an optimistic bound), pixel F1/IoU at the
threshold that maximizes pixel F1 on the validation maps, and the Image AUROC of the map
alone (mean of its top 1%), which tells whether a separate image score is needed.
Writes ``<results>/<method>/<class>/metrics.json`` and ``<results>/summary.csv``.
"""

import argparse
import csv
import json
import os

import numpy as np

import config as c
from baselines.common import load_outputs, output_dir, subset_dataset
from core.data import TestDataset
from core.metrics import PixelMetrics, ScoreRange, image_metrics
from core.pixel_head import image_score_from_map

N_THRESHOLDS = 1000
COLUMNS = ['method', 'class_name', 'n_images', 'n_anomalous', 'image_auroc', 'image_ap',
           'image_accuracy', 'image_f1', 'image_f1_max', 'image_threshold', 'pixel_auroc', 'pixel_ap', 'aupro',
           'pixel_f1', 'pixel_iou', 'threshold', 'image_auroc_map', 'seconds_per_image']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--results', default='results')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--methods', nargs='+', default=None)
    parser.add_argument('--classes', nargs='+', default=None)
    parser.add_argument('--no_aupro', action='store_true')
    return parser.parse_args()


def subfolders(path):
    return sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))


def load_masks(dataset_root, class_name, images):
    testset = TestDataset(dataset_root, class_name)
    class_dir = os.path.join(dataset_root, class_name)
    index = {os.path.relpath(path, class_dir).replace(os.sep, '/'): i
             for i, (path, _, _) in enumerate(testset.samples)}
    missing = [image for image in images if image not in index]
    if missing:
        raise KeyError(f"{class_name}: images without ground truth in {dataset_root}: {missing[:3]}")
    return [testset.load_mask(index[image]) for image in images]


def pixel_counts(maps, masks, edges):
    """Anomalous and normal pixel counts per threshold interval defined by ``edges``."""
    pos = np.zeros(len(edges) + 1, dtype=np.int64)
    neg = np.zeros(len(edges) + 1, dtype=np.int64)
    for amap, mask in zip(maps, masks):
        bins = np.searchsorted(edges, np.asarray(amap, dtype=np.float32).ravel(), side='right')
        labels = mask.ravel()
        pos += np.bincount(bins[labels], minlength=len(edges) + 1)
        neg += np.bincount(bins[~labels], minlength=len(edges) + 1)
    return pos, neg


def best_f1_threshold(maps, masks):
    lo = min(float(np.min(m)) for m in maps)
    hi = max(float(np.max(m)) for m in maps)
    edges = np.linspace(lo, hi, N_THRESHOLDS)
    pos, neg = pixel_counts(maps, masks, edges)
    tp = np.cumsum(pos[::-1])[::-1][1:]
    fp = np.cumsum(neg[::-1])[::-1][1:]
    fn = pos.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return float(edges[int(np.argmax(f1))])


def best_image_threshold(labels, scores):
    labels, scores = np.asarray(labels, dtype=bool), np.asarray(scores, dtype=np.float64)
    candidates = np.unique(scores)
    predicted = scores[None, :] >= candidates[:, None]
    tp = (predicted & labels).sum(axis=1)
    fp = (predicted & ~labels).sum(axis=1)
    f1 = 2 * tp / np.maximum(tp + fp + labels.sum(), 1)
    return float(candidates[int(np.argmax(f1))])


def classification_scores(labels, scores, threshold):
    labels = np.asarray(labels, dtype=bool)
    predicted = np.asarray(scores, dtype=np.float64) >= threshold
    tp = int(np.sum(predicted & labels))
    return dict(image_accuracy=float(np.mean(predicted == labels)),
                image_f1=2 * tp / max(int(predicted.sum()) + int(labels.sum()), 1))


def segmentation_scores(maps, masks, threshold):
    tp = fp = fn = 0
    for amap, mask in zip(maps, masks):
        predicted = np.asarray(amap, dtype=np.float32) >= threshold
        tp += int(np.sum(predicted & mask))
        fp += int(np.sum(predicted & ~mask))
        fn += int(np.sum(~predicted & mask))
    return dict(pixel_f1=2 * tp / max(2 * tp + fp + fn, 1), pixel_iou=tp / max(tp + fp + fn, 1))


def pixel_metrics(maps, masks, aupro):
    score_range = ScoreRange()
    for amap in maps:
        score_range.add(np.asarray(amap, dtype=np.float32))
    metrics = PixelMetrics(score_range.lo, score_range.hi, aupro=aupro)
    for amap, mask in zip(maps, masks):
        metrics.add(np.asarray(amap, dtype=np.float32), mask)
    return metrics.result()


def map_scores(maps):
    return [image_score_from_map(np.asarray(amap, dtype=np.float32), 'topk') for amap in maps]


def evaluate(args, method, class_name):
    roots = {subset: subset_dataset(args.splits_root, subset, args.dataset_name)
             for subset in ('val', 'holdout')}
    val_images, val_labels, val_scores, val_maps, _ = load_outputs(
        output_dir(args.results, method, class_name, 'val'))
    images, labels, scores, maps, timing = load_outputs(
        output_dir(args.results, method, class_name, 'holdout'))
    val_masks = load_masks(roots['val'], class_name, val_images)
    masks = load_masks(roots['holdout'], class_name, images)
    if maps.shape[1:] != tuple(c.img_size):
        raise ValueError(f"{method}/{class_name}: maps are {maps.shape[1:]}, expected {c.img_size}")

    threshold = best_f1_threshold(val_maps, val_masks)
    image_threshold = best_image_threshold(val_labels, val_scores)
    metrics = dict(method=method, class_name=class_name, n_images=len(labels),
                   n_anomalous=int(labels.sum()), threshold=threshold,
                   image_threshold=image_threshold,
                   seconds_per_image=(timing or {}).get('seconds_per_image'))
    metrics.update(image_metrics(labels, scores, prefix='image_'))
    metrics.update(classification_scores(labels, scores, image_threshold))
    metrics['image_f1_max'] = classification_scores(
        labels, scores, best_image_threshold(labels, scores))['image_f1']
    metrics['image_auroc_map'] = image_metrics(labels, map_scores(maps), prefix='')['auroc']
    metrics.update(pixel_metrics(maps, masks, aupro=not args.no_aupro))
    metrics.update(segmentation_scores(maps, masks, threshold))
    return metrics


def main():
    args = parse_args()
    rows = []
    for method in args.methods or subfolders(args.results):
        for class_name in args.classes or subfolders(os.path.join(args.results, method)):
            if not os.path.isdir(output_dir(args.results, method, class_name, 'holdout')):
                continue
            metrics = evaluate(args, method, class_name)
            with open(os.path.join(args.results, method, class_name, 'metrics.json'), 'w',
                      encoding='utf-8') as fh:
                json.dump(metrics, fh, indent=2)
            rows.append(metrics)
            print(f"{method:>16} {class_name:<34} image AUROC {metrics.get('image_auroc', float('nan')):.4f}"
                  f"  pixel AUROC {metrics['pixel_auroc']:.4f}  AUPRO {metrics['aupro']:.4f}"
                  f"  F1 {metrics['pixel_f1']:.4f}")

    with open(os.path.join(args.results, 'summary.csv'), 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
