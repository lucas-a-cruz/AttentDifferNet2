"""Unsupervised baselines from anomalib under the comparison protocol.

    python -m baselines.run_anomalib --classes vari-grip --methods patchcore padim cflow efficient_ad
    python -m baselines.run_anomalib --classes vari-grip --methods reverse_distillation dinomaly --tta

Each model keeps its anomalib defaults except the input size (448 x 448, the size of
the SEDifferNet maps; Dinomaly keeps the full image instead of its 392 center crop). Training uses the ``train`` images of the ``val`` copy, and the
validation images are the only evaluation data the trainer sees. Post-processing is
disabled so the exported maps are the raw scores: anomalib's normalization clips to
[0, 1], which would create ties and distort AUROC. With ``--tta`` the same model also
exports ``<method>+flips``: the mean of the maps of the four mirrored views.
"""

import argparse
import os
import time

import torch
import torch.nn.functional as F
from anomalib.data import Folder
from anomalib.data.utils import read_image
from anomalib.engine import Engine
from anomalib.models import Cflow, Dinomaly, EfficientAd, Padim, Patchcore, ReverseDistillation
from lightning.pytorch import seed_everything

from baselines.common import (IMAGE_EXTENSIONS, SUBSETS, output_dir, relative_image, save_outputs,
                              subset_dataset)

IMG_SIZE = (448, 448)
MODELS = {
    'patchcore': (Patchcore, dict(max_epochs=1)),
    'padim': (Padim, dict(max_epochs=1)),
    'cflow': (Cflow, dict(max_epochs=50)),
    'efficient_ad': (EfficientAd, dict(max_epochs=70)),
    'reverse_distillation': (ReverseDistillation, dict(max_epochs=200)),
    'dinomaly': (Dinomaly, dict(max_epochs=-1, max_steps=5000)),
}
DEFAULT_METHODS = ['patchcore', 'padim', 'cflow', 'efficient_ad']
FLIPS = ((), (-1,), (-2,), (-2, -1))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--methods', nargs='+', default=DEFAULT_METHODS, choices=list(MODELS))
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--results', default='results')
    parser.add_argument('--work_dir', default=os.path.join('results', 'anomalib_work'))
    parser.add_argument('--max_epochs', type=int, default=None, help='overrides the per-model default')
    parser.add_argument('--tta', action='store_true', help='also export the 4-flip maps')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto', help="'auto', 'gpu' or 'cpu'")
    return parser.parse_args()


def build_model(method):
    model_class, _ = MODELS[method]
    sizes = dict(crop_size=IMG_SIZE[0]) if method == 'dinomaly' else {}
    return model_class(pre_processor=model_class.configure_pre_processor(image_size=IMG_SIZE, **sizes),
                       post_processor=False, evaluator=False, visualizer=False)


def build_datamodule(class_dir, method, args):
    test_dir = os.path.join(class_dir, 'test')
    defects = sorted(d for d in os.listdir(test_dir) if d != 'good')
    return Folder(name=os.path.basename(class_dir), root=class_dir, normal_dir='train/good',
                  abnormal_dir=[f'test/{d}' for d in defects], normal_test_dir='test/good',
                  val_split_mode='same_as_test',
                  train_batch_size=1 if method == 'efficient_ad' else args.batch_size,
                  eval_batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed)


def test_images(class_dir):
    test_dir = os.path.join(class_dir, 'test')
    return sorted(os.path.join(test_dir, defect, name) for defect in os.listdir(test_dir)
                  for name in os.listdir(os.path.join(test_dir, defect))
                  if name.lower().endswith(IMAGE_EXTENSIONS))


def predict(model, image):
    prediction = model(image)
    amap = F.interpolate(prediction.anomaly_map.reshape(1, 1, *prediction.anomaly_map.shape[-2:]),
                         size=IMG_SIZE, mode='bilinear', align_corners=False)
    return amap[0, 0], float(prediction.pred_score.reshape(-1)[0])


def predict_flips(model, image):
    maps, scores = [], []
    for dims in FLIPS:
        amap, score = predict(model, image.flip(dims) if dims else image)
        maps.append(amap.flip(dims) if dims else amap)
        scores.append(score)
    return torch.stack(maps).mean(0), sum(scores) / len(scores)


def synchronize(device):
    if device == 'cuda':
        torch.cuda.synchronize()


@torch.no_grad()
def export_subset(model, class_dir, out_dirs, device):
    """Writes the plain maps to ``out_dirs['plain']`` and, if present, the flip maps to ``out_dirs['flips']``."""
    model.eval().to(device)
    paths = test_images(class_dir)
    images = [relative_image(path, class_dir) for path in paths]
    labels = [int(image.split('/')[1] != 'good') for image in images]
    tensors = [read_image(path, as_tensor=True).unsqueeze(0) for path in paths]
    for variant, out_dir in out_dirs.items():
        run = predict_flips if variant == 'flips' else predict
        run(model, tensors[0].to(device))
        synchronize(device)
        maps, scores = [], []
        start = time.perf_counter()
        for tensor in tensors:
            amap, score = run(model, tensor.to(device))
            maps.append(amap.cpu().numpy())
            scores.append(score)
        synchronize(device)
        seconds = (time.perf_counter() - start) / len(paths)
        save_outputs(out_dir, images, labels, scores, maps, seconds)


def run(args, method, class_name):
    seed_everything(args.seed, workers=True)
    roots = {subset: subset_dataset(args.splits_root, subset, args.dataset_name)
             for subset in SUBSETS}
    model = build_model(method)
    schedule = dict(max_epochs=args.max_epochs) if args.max_epochs else MODELS[method][1]
    engine = Engine(**schedule, accelerator=args.device,
                    devices=1, default_root_dir=os.path.join(args.work_dir, method, class_name),
                    logger=False)
    engine.fit(model=model, datamodule=build_datamodule(
        os.path.join(roots['val'], class_name), method, args))
    device = 'cuda' if args.device != 'cpu' and torch.cuda.is_available() else 'cpu'
    variants = {'plain': method, 'flips': f'{method}+flips'} if args.tta else {'plain': method}
    for subset in SUBSETS:
        export_subset(model, os.path.join(roots[subset], class_name),
                      {variant: output_dir(args.results, name, class_name, subset)
                       for variant, name in variants.items()}, device)


def main():
    args = parse_args()
    for class_name in args.classes:
        for method in args.methods:
            print(f"\n{class_name} / {method}")
            run(args, method, class_name)


if __name__ == '__main__':
    main()
