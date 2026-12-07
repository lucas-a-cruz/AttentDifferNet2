"""Unsupervised baselines from anomalib under the comparison protocol.

    python -m baselines.run_anomalib --classes vari-grip --methods patchcore padim cflow efficient_ad
    python -m baselines.run_anomalib --classes vari-grip --methods reverse_distillation dinomaly --tta
    python -m baselines.run_anomalib --classes vari-grip --methods patchcore --from_checkpoint \\
        --variants reflect replicate reflect+flips replicate+flips

Each model keeps its anomalib defaults except the input size (448 x 448, the size of
the SEDifferNet maps; Dinomaly keeps the full image instead of its 392 center crop).
Training uses the ``train`` images of the ``val`` copy, and the validation images are
the only evaluation data the trainer sees. Post-processing is disabled so the exported
maps are the raw scores: anomalib's normalization clips to [0, 1], which would create
ties and distort AUROC. With ``--tta`` the same model also exports ``<method>+flips``:
the mean of the maps of the four mirrored views.

``--variants`` chooses the inference variants to export, as in the SEDifferNet recipe:
``plain``, ``flips`` and the padded ``reflect``/``replicate`` (``--pad`` pixels on each
side of the model input, cropped from the map), alone or with ``+flips``. Each variant
other than ``plain`` is written to ``<method>+<variant>``. PaDiM fits one Gaussian per
feature position, so its input size is fixed and it has no padded variants.

anomalib's CFLOW normalizes the likelihoods by the maximum of each batch; with one image
per batch every map would have its own scale. The CFLOW maps are therefore normalized
over the whole exported subset, as in the original CFLOW-AD evaluation, and each image
is decoded in a single fiber batch (the 64-row chunks only bound training memory).
``--from_checkpoint`` skips training and exports from the last checkpoint in ``--work_dir``.
``--input_size`` changes the model input (default 448); the maps are still exported at
448 x 448 and the method is named ``<method>-<size>``.
"""

import argparse
import contextlib
import glob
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
DEFAULT_INPUT = 448
MODELS = {
    'patchcore': (Patchcore, dict(max_epochs=1)),
    'padim': (Padim, dict(max_epochs=1)),
    'cflow': (Cflow, dict(max_epochs=50)),
    'efficient_ad': (EfficientAd, dict(max_epochs=-1, max_steps=70000)),
    'reverse_distillation': (ReverseDistillation, dict(max_epochs=200)),
    'dinomaly': (Dinomaly, dict(max_epochs=-1, max_steps=5000)),
}
DEFAULT_METHODS = ['patchcore', 'padim', 'cflow', 'efficient_ad']
FLIPS = ((), (-1,), (-2,), (-2, -1))
PAD_MODES = ('reflect', 'replicate')
VARIANTS = ('plain', 'flips') + PAD_MODES + tuple(f'{mode}+flips' for mode in PAD_MODES)
FIXED_SIZE = ('padim',)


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
    parser.add_argument('--variants', nargs='+', default=None, choices=VARIANTS,
                        help="default: plain, plus flips with --tta")
    parser.add_argument('--pad', type=int, default=112, help='padding of the padded variants, in '
                        'model input pixels (a multiple of the feature stride)')
    parser.add_argument('--input_size', type=int, default=DEFAULT_INPUT)
    parser.add_argument('--from_checkpoint', action='store_true',
                        help='skip training and load the last checkpoint of --work_dir')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto', help="'auto', 'gpu' or 'cpu'")
    return parser.parse_args()


def method_name(method, input_size):
    return method if input_size == DEFAULT_INPUT else f'{method}-{input_size}'


def model_kwargs(method, input_size):
    model_class, _ = MODELS[method]
    sizes = dict(crop_size=input_size) if method == 'dinomaly' else {}
    return dict(pre_processor=model_class.configure_pre_processor(
                    image_size=(input_size, input_size), **sizes),
                post_processor=False, evaluator=False, visualizer=False)


def build_model(method, input_size):
    return MODELS[method][0](**model_kwargs(method, input_size))


def load_model(method, input_size, work_dir):
    checkpoints = glob.glob(os.path.join(work_dir, '**', '*.ckpt'), recursive=True)
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint under {work_dir}")
    path = max(checkpoints, key=os.path.getmtime)
    print(f"loading {path}")
    return MODELS[method][0].load_from_checkpoint(path, **model_kwargs(method, input_size))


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


def crop_border(amap, pad, input_side):
    border = round(pad * amap.shape[-1] / input_side)
    return amap[..., border:amap.shape[-2] - border, border:amap.shape[-1] - border] if border else amap


@contextlib.contextmanager
def map_size(model, method, size):
    """Reverse Distillation upsamples its map to a size fixed at construction."""
    if method != 'reverse_distillation':
        yield
        return
    generator = model.model.anomaly_map_generator
    original, generator.image_size = generator.image_size, tuple(size)
    try:
        yield
    finally:
        generator.image_size = original


def predict(model, method, image, pad=0, pad_mode='reflect'):
    batch = model.pre_processor(image)
    if pad:
        batch = F.pad(batch, (pad,) * 4, mode=pad_mode)
    with map_size(model, method, batch.shape[-2:]):
        prediction = model.model(batch)
    amap = prediction.anomaly_map.reshape(1, 1, *prediction.anomaly_map.shape[-2:])
    amap = F.interpolate(crop_border(amap, pad, batch.shape[-1]), size=IMG_SIZE, mode='bilinear',
                         align_corners=False)
    return amap[0, 0], float(prediction.pred_score.reshape(-1)[0])


def predict_flips(model, method, image, **padding):
    maps, scores = [], []
    for dims in FLIPS:
        amap, score = predict(model, method, image.flip(dims) if dims else image, **padding)
        maps.append(amap.flip(dims) if dims else amap)
        scores.append(score)
    return torch.stack(maps).mean(0), sum(scores) / len(scores)


class CflowCohort:
    """Captures the CFLOW log-likelihoods and normalizes them over every captured image."""

    def __init__(self, model):
        self.generator = model.model.anomaly_map_generator
        self.records = []

    def __enter__(self):
        def capture(distribution, height, width, image_size):
            self.records.append(([d.float().cpu() for d in distribution], height, width,
                                 tuple(image_size)))
            return torch.zeros(1, *image_size, device=distribution[0].device)

        self.generator.forward = capture
        return self

    def __exit__(self, *exc):
        del self.generator.forward

    def maps(self):
        n_layers = len(self.records[0][0])
        layer_max = [max(float(r[0][l].max()) for r in self.records) for l in range(n_layers)]
        maps = []
        for distribution, height, width, size in self.records:
            total = torch.zeros(size)
            for l, d in enumerate(distribution):
                layer = torch.exp(d - layer_max[l]).reshape(1, 1, height[l], width[l])
                total += F.interpolate(layer, size=size, mode='bilinear', align_corners=True)[0, 0]
            maps.append(total)
        top = max(float(m.max()) for m in maps)
        return [top - m for m in maps]


def merge_views(view_maps, n_views, pad, input_side):
    """Average the maps of the ``n_views`` consecutive views of each image, undoing the flips."""
    merged = []
    for i in range(0, len(view_maps), n_views):
        views = [crop_border(m, pad, input_side) for m in view_maps[i:i + n_views]]
        views = [m.flip(dims) if dims else m for m, dims in zip(views, FLIPS)]
        amap = F.interpolate(torch.stack(views).mean(0)[None, None], size=IMG_SIZE,
                             mode='bilinear', align_corners=False)[0, 0]
        merged.append(amap)
    return merged


def synchronize(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def variant_padding(variant, pad):
    mode = variant.split('+')[0]
    return dict(pad=pad, pad_mode=mode) if mode in PAD_MODES else dict(pad=0)


@torch.no_grad()
def export_subset(model, method, class_dir, out_dirs, device, pad, input_size):
    """Writes the maps of each variant in ``out_dirs`` (variant -> folder)."""
    model.eval().to(device)
    if method == 'cflow':
        model.model.fiber_batch_size = 1 << 20
    paths = test_images(class_dir)
    images = [relative_image(path, class_dir) for path in paths]
    labels = [int(image.split('/')[1] != 'good') for image in images]
    tensors = [read_image(path, as_tensor=True).unsqueeze(0) for path in paths]
    for variant, out_dir in out_dirs.items():
        flips = variant.endswith('flips')
        padding = variant_padding(variant, pad)
        run = predict_flips if flips else predict
        cohort = CflowCohort(model) if method == 'cflow' else contextlib.nullcontext()
        with cohort:
            run(model, method, tensors[0].to(device), **padding)
            synchronize(device)
            if method == 'cflow':
                cohort.records.clear()
            maps, scores = [], []
            start = time.perf_counter()
            for tensor in tensors:
                amap, score = run(model, method, tensor.to(device), **padding)
                maps.append(amap.cpu())
                scores.append(score)
            synchronize(device)
            seconds = (time.perf_counter() - start) / len(paths)
        if method == 'cflow':
            maps = merge_views(cohort.maps(), len(FLIPS) if flips else 1, padding['pad'],
                               input_size + 2 * padding['pad'])
            scores = [float(m.max()) for m in maps]
        save_outputs(out_dir, images, labels, scores, [m.numpy() for m in maps], seconds)


def export_variants(args, method):
    variants = args.variants or (['plain', 'flips'] if args.tta else ['plain'])
    if method in FIXED_SIZE:
        skipped = [v for v in variants if v.split('+')[0] in PAD_MODES]
        if skipped:
            print(f"{method}: fixed input size, skipping {' '.join(skipped)}")
        variants = [v for v in variants if v not in skipped]
    return variants


def run(args, method, class_name):
    seed_everything(args.seed, workers=True)
    roots = {subset: subset_dataset(args.splits_root, subset, args.dataset_name)
             for subset in SUBSETS}
    name = method_name(method, args.input_size)
    work_dir = os.path.join(args.work_dir, name, class_name)
    if args.from_checkpoint:
        model = load_model(method, args.input_size, work_dir)
    else:
        model = build_model(method, args.input_size)
        schedule = dict(max_epochs=args.max_epochs) if args.max_epochs else MODELS[method][1]
        engine = Engine(**schedule, accelerator=args.device, devices=1, default_root_dir=work_dir,
                        logger=False)
        engine.fit(model=model, datamodule=build_datamodule(
            os.path.join(roots['val'], class_name), method, args))
    device = 'cuda' if args.device != 'cpu' and torch.cuda.is_available() else 'cpu'
    names = {v: name if v == 'plain' else f'{name}+{v}' for v in export_variants(args, method)}
    for subset in SUBSETS:
        export_subset(model, method, os.path.join(roots[subset], class_name),
                      {variant: output_dir(args.results, variant_name, class_name, subset)
                       for variant, variant_name in names.items()},
                      device, args.pad, args.input_size)


def main():
    args = parse_args()
    for class_name in args.classes:
        for method in args.methods:
            print(f"\n{class_name} / {method}")
            run(args, method, class_name)


if __name__ == '__main__':
    main()
