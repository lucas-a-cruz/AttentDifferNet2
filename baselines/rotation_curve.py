"""Image AUROC of the ADN2 image head as a function of the number of test rotations.

    python -m baselines.rotation_curve --dataset_name insplad-seg
    python -m baselines.rotation_curve --plot_only

The image score is the mean of ``z**2`` over the evenly spaced rotations, so the score of every
image under each of the 64 rotations is computed once and the score with ``k`` rotations
(``k`` dividing 64) is the mean over the columns ``offset, offset + 64/k, ...``; each of the
``64/k`` offsets gives an equally valid set of angles. The image heads are found as in the
vanilla export, whose stored scores the 64-rotation scores must rank the same way
(``reference_check.csv``). Writes ``<output>/<class>_<subset>.npz``, ``rotations.csv``,
``timing.csv`` and ``rotations.pdf/png``.
"""

import argparse
import csv
import os
import time

import numpy as np

N_ROTATIONS = 64
COUNTS = (1, 2, 4, 8, 16, 32, 64)
COLORS = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac')
SHORT = {'glass-insulator': 'glass', 'lightning-rod-suspension': 'lightning-rod',
         'polymer-insulator-upper-shackle': 'polymer', 'vari-grip': 'vari-grip',
         'yoke-suspension': 'yoke'}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--results', default='results')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--classes', nargs='+', default=list(SHORT))
    parser.add_argument('--image_head_from', nargs='+',
                        default=['results/sedifferent/runs', 'results/sedifferent-baseline/runs'])
    parser.add_argument('--reference', default='sedifferent-baseline')
    parser.add_argument('--output', default='results/rotations')
    parser.add_argument('--timing_images', type=int, default=30)
    parser.add_argument('--plot_only', action='store_true')
    return parser.parse_args()


def view_scores(model, dataset, device):
    """``(N, 64)`` mean of ``z**2`` of every image under every rotation."""
    import torch
    from tqdm import tqdm
    from core import data
    rows = []
    with torch.no_grad():
        for views, _ in tqdm(data.loader(dataset), leave=False):
            views = data.rotated_views(data.first_view(views, device), N_ROTATIONS)
            rows.append((model(views) ** 2).flatten(1).mean(dim=1).cpu().numpy())
    return np.stack(rows).astype(np.float64)


def seconds_per_image(model, dataset, device, k, n_images):
    import torch
    from core import data
    from baselines.run_sedifferent import synchronize
    times = []
    with torch.no_grad():
        for i, (views, _) in zip(range(n_images + 1), data.loader(dataset)):
            image = data.first_view(views, device)
            synchronize(device)
            start = time.perf_counter()
            model(data.rotated_views(image, k))
            synchronize(device)
            times.append(time.perf_counter() - start)
    return float(np.mean(times[1:] or times))


def check_reference(args, class_name, subset, images, labels, scores):
    """Agreement of the 64-rotation scores with the vanilla export, whose scores may come from an
    earlier export that rotated the images with PIL instead of on the device."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    from baselines.common import load_outputs, output_dir
    stored_images, _, stored, _, _ = load_outputs(output_dir(args.results, args.reference, class_name, subset))
    lookup = dict(zip(stored_images, stored))
    expected = np.array([lookup[image] for image in images])
    ours = scores.mean(axis=1)
    row = dict(class_name=class_name, subset=subset,
               max_relative_gap=float(np.max(np.abs(ours - expected) / np.maximum(np.abs(expected), 1e-12))),
               spearman=float(spearmanr(ours, expected)[0]),
               auroc_reference=float(roc_auc_score(labels, expected)),
               auroc_recomputed=float(roc_auc_score(labels, ours)))
    print(f"{class_name}/{subset}: gap {row['max_relative_gap']:.2e}, spearman {row['spearman']:.5f}, "
          f"AUROC {args.reference} {row['auroc_reference']:.4f} vs recomputed {row['auroc_recomputed']:.4f}",
          flush=True)
    if row['spearman'] < 0.99:
        raise ValueError(f"{class_name}/{subset}: the 64-rotation scores rank the images differently "
                         f"from {args.reference}; another image head was used")
    return row


def compute(args):
    import torch
    from baselines.common import subset_dataset
    from baselines.run_sedifferent import newest_image_head, subset_dataset_images
    from core.model import load_image_head

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output, exist_ok=True)
    timing, checks = [], []
    for class_name in args.classes:
        path = newest_image_head(args.image_head_from, class_name)
        if not path:
            raise FileNotFoundError(f"{class_name}: no image head under {args.image_head_from}")
        print(f"{class_name}: {path}")
        model = load_image_head(path, device).eval()
        for subset in ('val', 'holdout'):
            roots = {subset: subset_dataset(args.splits_root, subset, args.dataset_name)}
            dataset, images = subset_dataset_images(roots, class_name, subset)
            scores = view_scores(model, dataset, device)
            checks.append(check_reference(args, class_name, subset, images, dataset.labels, scores))
            np.savez(os.path.join(args.output, f'{class_name}_{subset}.npz'), images=np.array(images),
                     labels=np.array(dataset.labels), scores=scores)
            if subset == 'holdout':
                timing += [dict(class_name=class_name, n_rotations=k,
                                seconds_per_image=seconds_per_image(model, dataset, device, k,
                                                                    args.timing_images))
                           for k in COUNTS]
    write_csv(os.path.join(args.output, 'timing.csv'), timing)
    write_csv(os.path.join(args.output, 'reference_check.csv'), checks)


def curve(scores, labels):
    """``{k: [AUROC of each offset]}`` for every rotation count."""
    from sklearn.metrics import roc_auc_score
    result = {}
    for k in COUNTS:
        step = N_ROTATIONS // k
        result[k] = [roc_auc_score(labels, scores[:, offset::step].mean(axis=1)) for offset in range(step)]
    return result


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(args):
    rows, curves = [], {}
    for class_name in args.classes:
        for subset in ('val', 'holdout'):
            saved = np.load(os.path.join(args.output, f'{class_name}_{subset}.npz'))
            aurocs = curve(saved['scores'], saved['labels'])
            curves[class_name, subset] = aurocs
            rows += [dict(class_name=class_name, subset=subset, n_rotations=k, n_offsets=len(v),
                          auroc_mean=float(np.mean(v)), auroc_min=float(np.min(v)),
                          auroc_max=float(np.max(v))) for k, v in aurocs.items()]
    write_csv(os.path.join(args.output, 'rotations.csv'), rows)
    for k in COUNTS:
        mean = np.mean([np.mean(curves[name, 'holdout'][k]) for name in args.classes])
        print(f"{k:>2} rotations: mean holdout Image AUROC {100 * mean:.2f}")
    return curves


def plot(args, curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    x = np.array(COUNTS)
    for class_name, color in zip(args.classes, COLORS):
        aurocs = curves[class_name, 'holdout']
        mean = np.array([100 * np.mean(aurocs[k]) for k in COUNTS])
        ax.fill_between(x, [100 * np.min(aurocs[k]) for k in COUNTS],
                        [100 * np.max(aurocs[k]) for k in COUNTS], color=color, alpha=0.15, lw=0)
        ax.plot(x, mean, color=color, lw=1.5, marker='o', ms=3, label=SHORT[class_name])
    average = np.mean([[100 * np.mean(curves[k_, 'holdout'][k]) for k in COUNTS] for k_ in args.classes], axis=0)
    ax.plot(x, average, color='#222222', lw=2, marker='s', ms=3.5, label='mean')
    ax.set_xscale('log', base=2)
    ax.set_xticks(x, [str(k) for k in COUNTS])
    ax.set_xlim(x[0] * 0.85, x[-1] * 1.15)
    ax.set_xlabel('Test rotations')
    ax.set_ylabel('Hold-out Image AUROC (%)')
    ax.grid(axis='y', color='#e5e5e5', lw=0.6)
    ax.legend(frameon=False, fontsize=6.5, loc='lower right', ncol=2)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(args.output, f'rotations.{ext}'), dpi=300)
    print(f"-> {os.path.join(args.output, 'rotations.pdf')}")


def main():
    args = parse_args()
    if not args.plot_only:
        compute(args)
    plot(args, table(args))


if __name__ == '__main__':
    main()
