"""RD++ (Tien et al., CVPR 2023) under the comparison protocol.

    python -m baselines.run_rdpp --classes vari-grip
    python -m baselines.run_rdpp --classes vari-grip --from_checkpoint --variants plain flips

Model and training follow the official code (``baselines/rdpp``, MIT license): frozen
WideResNet-50 encoder, OCBE bottleneck, reverse decoder and the multi-projection layer,
trained on the normal images and their copies with a simplex-noise patch with the
distillation loss plus 0.2 x (optimal transport + reconstruction + contrast); Adam
(projection lr 0.001, distillation lr 0.005, betas 0.5/0.999), batch 16 with gradient
accumulation of 2. The anomaly map is the sum over the three levels of 1 - cosine between
encoder and decoder features, smoothed by a Gaussian (sigma 4 at 256 px), and the image
score is its maximum.

Differences from the official code: the input is 448 px, so the bounds of the noise patch
and the sigma scale with it; the official code keeps the epoch with the best
(image AUROC + pixel AUROC + AUPRO) / 3 on the test set, here on the validation subset,
evaluated every ``--eval_interval`` epochs. The exports have the same inference variants
and per-level maps as ``run_anomalib.py``.

The 200 official epochs assume MVTec AD, whose classes average 242 training images.
``--mvtec_budget`` keeps the number of training images seen instead: each class trains
``200 x 242 / n_images`` epochs (at most 200), evaluated at the same relative cadence.
"""

import argparse
import json
import math
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from baselines.common import (IMAGE_EXTENSIONS, SUBSETS, mvtec_epochs, output_dir, relative_image,
                              save_outputs, subset_dataset)
from baselines.evaluate_maps import load_masks, pixel_metrics
from baselines.levels import MAP_SIZE, gaussian_blur, save_levels, upsample
from baselines.rdpp.de_resnet import de_wide_resnet50_2
from baselines.rdpp.noise import Simplex_CLASS
from baselines.rdpp.resnet import wide_resnet50_2
from baselines.rdpp.utils_train import MultiProjectionLayer, Revisit_RDLoss, loss_fucntion
from baselines.run_anomalib import (VARIANTS, aligned_pad, crop_border, parse_variant, synchronize,
                                    test_images, unflip)
from core.metrics import image_metrics

METHOD = 'rdpp'
DEFAULT_SIZE = 448
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
ACCUMULATION_STEPS = 2
MODES = ('raw', 'per_level_std')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--results', default='results')
    parser.add_argument('--work_dir', default=os.path.join('results', 'rdpp_work'))
    parser.add_argument('--image_size', type=int, default=DEFAULT_SIZE)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--eval_interval', type=int, default=5)
    parser.add_argument('--mvtec_budget', action='store_true',
                        help='scale --epochs and --eval_interval so each class sees as many '
                             'training images as --epochs on an average MVTec AD class')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--proj_lr', type=float, default=0.001)
    parser.add_argument('--distill_lr', type=float, default=0.005)
    parser.add_argument('--weight_proj', type=float, default=0.2)
    parser.add_argument('--variants', nargs='+', default=['plain'], choices=VARIANTS)
    parser.add_argument('--pad', type=int, default=112)
    parser.add_argument('--from_checkpoint', action='store_true',
                        help='skip training and load the best checkpoint of --work_dir')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def load_image(path, size):
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return cv2.resize(image / 255., (size, size))


def to_tensor(image):
    return torch.from_numpy(((image - MEAN) / STD).transpose(2, 0, 1)).float()


def image_paths(folder):
    return sorted(os.path.join(folder, name) for name in os.listdir(folder)
                  if name.lower().endswith(IMAGE_EXTENSIONS))


class NoisyImages(Dataset):
    """Normal images and copies with a simplex-noise patch, bounds scaled from 256 px."""

    def __init__(self, paths, size):
        self.paths, self.size = paths, size
        self.low, self.high = round(10 * size / 256), size // 8
        self.simplex = Simplex_CLASS()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = load_image(self.paths[index], self.size)
        h, w = np.random.randint(self.low, self.high), np.random.randint(self.low, self.high)
        top, left = np.random.randint(1, self.size - h), np.random.randint(1, self.size - w)
        noise = np.zeros_like(image)
        noise[top:top + h, left:left + w] = 0.2 * self.simplex.rand_3d_octaves(
            (3, h, w), 6, 0.6).transpose(1, 2, 0)
        return to_tensor(image), to_tensor(image + noise)


class RDpp(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.bn = wide_resnet50_2(pretrained=True)
        self.decoder = de_wide_resnet50_2(pretrained=False)
        self.proj = MultiProjectionLayer(base=64)

    def trainable(self):
        return dict(bn=self.bn, decoder=self.decoder, proj=self.proj)

    def levels(self, batch):
        """``1 - cosine`` between encoder and decoder features, one ``(B, h, w)`` map per level."""
        inputs = self.encoder(batch)
        outputs = self.decoder(self.bn(self.proj(inputs)))
        return [1 - F.cosine_similarity(i, o) for i, o in zip(inputs, outputs)]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_):
    np.random.seed(torch.initial_seed() % 2 ** 32)


def model_map(levels, size):
    """Official map: levels summed after upsampling, Gaussian with sigma 4 at 256 px, at 448 px."""
    amap = sum(upsample_to(level[None], size) for level in levels)
    amap = gaussian_blur(amap, 4.0 * size / 256)
    if size != MAP_SIZE[0]:
        amap = F.interpolate(amap[:, None], size=MAP_SIZE, mode='bilinear', align_corners=False)[:, 0]
    return amap[0]


def upsample_to(level, size):
    if size == MAP_SIZE[0]:
        return upsample(level, align_corners=True)
    return F.interpolate(level[:, None], size=(size, size), mode='bilinear', align_corners=True)[:, 0]


@torch.no_grad()
def predict_views(model, image, views, size, pad=0, pad_mode='reflect'):
    """Model map, image score and native level maps averaged over the mirrored ``views``."""
    levels = []
    for dims in views:
        batch = unflip(image, dims)
        if pad:
            batch = F.pad(batch, (pad,) * 4, mode=pad_mode)
        side = batch.shape[-1]
        levels.append([unflip(crop_border(level[0], pad, side), dims) for level in model.levels(batch)])
    levels = [torch.stack(level).mean(0) for level in zip(*levels)]
    amap = model_map(levels, size)
    return amap, float(amap.max()), levels


def evaluate(model, class_dir, class_name, val_root, size, device):
    model.eval()
    paths = test_images(class_dir)
    images = [relative_image(path, class_dir) for path in paths]
    labels = [int(image.split('/')[1] != 'good') for image in images]
    maps, scores = [], []
    for path in paths:
        amap, score, _ = predict_views(model, to_tensor(load_image(path, size))[None].to(device),
                                       ((),), size)
        maps.append(amap.cpu().numpy())
        scores.append(score)
    metrics = pixel_metrics(maps, load_masks(val_root, class_name, images), aupro=True)
    metrics['image_auroc'] = image_metrics(labels, scores, prefix='')['auroc']
    metrics['score'] = (metrics['image_auroc'] + metrics['pixel_auroc'] + metrics['aupro']) / 3
    return metrics


def schedule(args, n_images):
    """``(epochs, eval_interval)`` of a class with ``n_images`` training images."""
    if not args.mvtec_budget:
        return args.epochs, args.eval_interval
    epochs = mvtec_epochs(args.epochs, n_images)
    return epochs, max(1, math.floor(args.eval_interval * epochs / args.epochs + 0.5))


def train(args, model, class_name, val_root, checkpoint, device):
    class_dir = os.path.join(val_root, class_name)
    paths = image_paths(os.path.join(class_dir, 'train', 'good'))
    loader = DataLoader(NoisyImages(paths, args.image_size),
                        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        worker_init_fn=seed_worker)
    epochs, eval_interval = schedule(args, len(paths))
    print(f"{class_name}: {epochs} epochs, evaluation every {eval_interval}", flush=True)
    projection_loss = Revisit_RDLoss()
    optimizers = [torch.optim.Adam(model.proj.parameters(), lr=args.proj_lr, betas=(0.5, 0.999)),
                  torch.optim.Adam(list(model.decoder.parameters()) + list(model.bn.parameters()),
                                   lr=args.distill_lr, betas=(0.5, 0.999))]
    history, best = [], None
    for epoch in range(1, epochs + 1):
        model.train()
        model.encoder.eval()
        for step, (images, noisy) in enumerate(loader, start=1):
            images, noisy = images.to(device), noisy.to(device)
            with torch.no_grad():
                inputs, inputs_noise = model.encoder(images), model.encoder(noisy)
            projected_noise, projected = model.proj(inputs, features_noise=inputs_noise)
            loss = (loss_fucntion(inputs, model.decoder(model.bn(projected)))
                    + args.weight_proj * projection_loss(inputs_noise, projected_noise, projected))
            loss.backward()
            if step % ACCUMULATION_STEPS == 0:
                for optimizer in optimizers:
                    optimizer.step()
                    optimizer.zero_grad()
        if epoch % eval_interval and epoch != epochs:
            continue
        metrics = dict(evaluate(model, class_dir, class_name, val_root, args.image_size, device),
                       epoch=epoch)
        history.append(metrics)
        if best is None or metrics['score'] > best['score']:
            best = metrics
            torch.save({k: m.state_dict() for k, m in model.trainable().items()}, checkpoint)
        print(f"{class_name} epoch {epoch}: image AUROC {metrics['image_auroc']:.4f}  pixel AUROC "
              f"{metrics['pixel_auroc']:.4f}  AUPRO {metrics['aupro']:.4f}  (best epoch {best['epoch']})")
    with open(os.path.join(os.path.dirname(checkpoint), 'history.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(best=best, history=history), fh, indent=2)


@torch.no_grad()
def training_level_stats(model, class_dir, size, padding, device):
    """Scalar mean/std of each level over the training images, without TTA (``per_level_std``)."""
    sums = squares = None
    count = 0
    for path in image_paths(os.path.join(class_dir, 'train', 'good')):
        levels = predict_views(model, to_tensor(load_image(path, size))[None].to(device), ((),),
                               size, **padding)[2]
        level_sums = [float(level.double().sum()) for level in levels]
        level_squares = [float((level.double() ** 2).sum()) for level in levels]
        sums = level_sums if sums is None else [a + b for a, b in zip(sums, level_sums)]
        squares = level_squares if squares is None else [a + b for a, b in zip(squares, level_squares)]
        count += 1
    sizes = [level.numel() * count for level in levels]
    mean = [s / n for s, n in zip(sums, sizes)]
    std = [max(q / n - m ** 2, 0.0) ** 0.5 for q, n, m in zip(squares, sizes, mean)]
    return dict(mean=mean, std=std)


def export(args, model, class_name, roots, name, device):
    model.eval()
    pad = aligned_pad(METHOD, args.pad)
    stats = {}
    for variant in args.variants:
        padding, views = parse_variant(variant, pad)
        key = padding.get('pad_mode', 'none')
        if key not in stats:
            stats[key] = training_level_stats(model, os.path.join(roots['val'], class_name),
                                              args.image_size, padding, device)
        info = dict(modes=list(MODES), **stats[key])
        for subset in SUBSETS:
            class_dir = os.path.join(roots[subset], class_name)
            paths = test_images(class_dir)
            images = [relative_image(path, class_dir) for path in paths]
            labels = [int(image.split('/')[1] != 'good') for image in images]
            tensors = [to_tensor(load_image(path, args.image_size))[None] for path in paths]
            predict_views(model, tensors[0].to(device), views, args.image_size, **padding)
            synchronize(device)
            maps, scores, levels = [], [], []
            start = time.perf_counter()
            for tensor in tensors:
                amap, score, image_levels = predict_views(model, tensor.to(device), views,
                                                          args.image_size, **padding)
                maps.append(amap.cpu().numpy())
                scores.append(score)
                levels.append([level.cpu() for level in image_levels])
            synchronize(device)
            seconds = (time.perf_counter() - start) / len(paths)
            out_dir = output_dir(args.results, name if variant == 'plain' else f'{name}+{variant}',
                                 class_name, subset)
            save_outputs(out_dir, images, labels, scores, maps, seconds)
            save_levels(out_dir, levels, info)


def run(args, class_name):
    seed_all(args.seed)
    device = args.device
    roots = {subset: subset_dataset(args.splits_root, subset, args.dataset_name)
             for subset in SUBSETS}
    name = METHOD if args.image_size == DEFAULT_SIZE else f'{METHOD}-{args.image_size}'
    checkpoint = os.path.join(args.work_dir, name, class_name, 'best.pt')
    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    model = RDpp().to(device)
    if not args.from_checkpoint:
        train(args, model, class_name, roots['val'], checkpoint, device)
    state = torch.load(checkpoint, map_location=device)
    for key, module in model.trainable().items():
        module.load_state_dict(state[key])
    export(args, model, class_name, roots, name, device)


def main():
    args = parse_args()
    for class_name in args.classes:
        print(f"\n{class_name} / {METHOD}")
        run(args, class_name)


if __name__ == '__main__':
    main()
