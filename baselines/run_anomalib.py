"""Unsupervised baselines from anomalib under the comparison protocol.

    python -m baselines.run_anomalib --classes vari-grip --methods patchcore padim cflow efficient_ad
    python -m baselines.run_anomalib --classes vari-grip --methods reverse_distillation dinomaly --tta
    python -m baselines.run_anomalib --classes vari-grip --methods patchcore --from_checkpoint \\
        --variants hflip reflect replicate reflect+hflip reflect+flips replicate+hflip replicate+flips

Each model keeps its anomalib defaults except the input size (448 x 448, the size of
the SEDifferNet maps; Dinomaly keeps the full image instead of its 392 center crop).
Training uses the ``train`` images of the ``val`` copy, and the validation images are
the only evaluation data the trainer sees. Post-processing is disabled so the exported
maps are the raw scores: anomalib's normalization clips to [0, 1], which would create
ties and distort AUROC. With ``--tta`` the same model also exports ``<method>+flips``:
the mean of the maps of the four mirrored views.

``--variants`` chooses the inference variants to export, as in the SEDifferNet recipe:
``plain``, the TTA ``hflip`` (original and horizontal mirror) and ``flips`` (four mirrored
views), and the padded ``reflect``/``replicate`` (``--pad`` pixels on each side of the model
input, rounded up to a multiple of the coarsest feature stride and cropped from the map),
alone or with ``+hflip``/``+flips``. Each variant other than
``plain`` is written to ``<method>+<variant>``. PaDiM fits one Gaussian per feature
position, so its input size is fixed and it has no padded variants. Every export also
keeps the native map of each feature level (``baselines/levels.py``), from which
``postprocess_maps.py`` chooses the levels, their aggregation and the upsampling.

anomalib's CFLOW normalizes the likelihoods by the maximum of each batch; with one image
per batch every map would have its own scale. The CFLOW maps are therefore normalized
over the whole exported subset, as in the original CFLOW-AD evaluation, and each image
is decoded in a single fiber batch (the 64-row chunks only bound training memory).
``--from_checkpoint`` skips training and exports from the last checkpoint in ``--work_dir``.
``--mvtec_budget`` keeps, for the models whose default schedule is in epochs (CFLOW-AD,
Reverse Distillation), the number of training images seen on an average MVTec AD class
(242 images): ``default_epochs x 242 / n_images`` epochs, at most the default.
``--max_train_images`` trains on a random subset of the normal images (drawn with ``--seed``,
linked under ``--work_dir``), for PatchCore memory banks that do not fit in GPU memory.
``--input_size`` changes the model input (default 448); the maps are still exported at
448 x 448 and the method is named ``<method>-<size>``.
"""

import argparse
import contextlib
import glob
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
from anomalib.data import Folder
from anomalib.data.utils import read_image
from anomalib.engine import Engine
from anomalib.models import Cflow, Dinomaly, EfficientAd, Padim, Patchcore, ReverseDistillation
from lightning.pytorch import seed_everything

from baselines.common import (IMAGE_EXTENSIONS, PAD_MODES, SUBSETS, VARIANTS, count_images,
                              link_file, mvtec_epochs, output_dir, relative_image, save_outputs,
                              subset_dataset)
from baselines.levels import save_levels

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
TTA_VIEWS = {'none': ((),), 'hflip': ((), (-1,)), 'flips': ((), (-1,), (-2,), (-2, -1))}
FIXED_SIZE = ('padim',)
FEATURE_STRIDE = {'cflow': 32, 'dinomaly': 14}
DEFAULT_STRIDE = 16
LEVEL_MODES = {
    'patchcore': ('raw',),
    'padim': ('raw',),
    'cflow': ('raw', 'per_level_std', 'cflow_original'),
    'efficient_ad': ('raw', 'per_level_std', 'quantile'),
    'reverse_distillation': ('raw', 'per_level_std'),
    'dinomaly': ('raw', 'per_level_std'),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--methods', nargs='+', default=DEFAULT_METHODS, choices=list(MODELS))
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--results', default='results')
    parser.add_argument('--work_dir', default=os.path.join('results', 'anomalib_work'))
    parser.add_argument('--max_epochs', type=int, default=None, help='overrides the per-model default')
    parser.add_argument('--max_train_images', type=int, default=None,
                        help='train on a random subset of at most this many normal images '
                             '(drawn with --seed); for memory banks that do not fit in memory')
    parser.add_argument('--mvtec_budget', action='store_true',
                        help='scale the epochs of epoch-based models so each class sees as many '
                             'training images as the default epochs on an average MVTec AD class')
    parser.add_argument('--tta', action='store_true', help='also export the 4-flip maps')
    parser.add_argument('--variants', nargs='+', default=None, choices=VARIANTS,
                        help="default: plain, plus flips with --tta")
    parser.add_argument('--pad', type=int, default=112, help='padding of the padded variants, in '
                        'model input pixels; rounded up to a multiple of the coarsest feature stride')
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


def training_subset(class_dir, work_dir, max_images, seed):
    """``train/good`` of the class, or a folder of links to ``max_images`` of its images drawn
    with ``seed`` when it has more."""
    train_dir = os.path.join(class_dir, 'train', 'good')
    names = sorted(n for n in os.listdir(train_dir) if n.lower().endswith(IMAGE_EXTENSIONS))
    if not max_images or len(names) <= max_images:
        return 'train/good'
    chosen = np.random.default_rng(seed).choice(len(names), max_images, replace=False)
    subset_dir = os.path.abspath(os.path.join(work_dir, f'train_subset_{max_images}'))
    shutil.rmtree(subset_dir, ignore_errors=True)
    for i in sorted(chosen):
        link_file(os.path.join(train_dir, names[i]), os.path.join(subset_dir, names[i]))
    return subset_dir


def build_datamodule(class_dir, method, args, normal_dir='train/good'):
    test_dir = os.path.join(class_dir, 'test')
    defects = sorted(d for d in os.listdir(test_dir) if d != 'good')
    return Folder(name=os.path.basename(class_dir), root=class_dir, normal_dir=normal_dir,
                  abnormal_dir=[f'test/{d}' for d in defects], normal_test_dir='test/good',
                  val_split_mode='same_as_test',
                  train_batch_size=1 if method == 'efficient_ad' else args.batch_size,
                  eval_batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed)


def test_images(class_dir):
    test_dir = os.path.join(class_dir, 'test')
    return sorted(os.path.join(test_dir, defect, name) for defect in os.listdir(test_dir)
                  for name in os.listdir(os.path.join(test_dir, defect))
                  if name.lower().endswith(IMAGE_EXTENSIONS))


def aligned_pad(method, pad):
    """Padding rounded up so that the border covers whole cells of every feature level."""
    stride = FEATURE_STRIDE.get(method, DEFAULT_STRIDE)
    return -(-pad // stride) * stride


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


def unflip(tensor, dims):
    return tensor.flip(dims) if dims else tensor


def predict(model, method, image, capture, pad=0, pad_mode='reflect'):
    """Final map, model score and native level maps of one view, without the padded border."""
    batch = model.pre_processor(image)
    if pad:
        batch = F.pad(batch, (pad,) * 4, mode=pad_mode)
    with map_size(model, method, batch.shape[-2:]):
        prediction = model.model(batch)
    side = batch.shape[-1]
    amap = prediction.anomaly_map.reshape(1, 1, *prediction.anomaly_map.shape[-2:])
    amap = F.interpolate(crop_border(amap, pad, side), size=IMG_SIZE, mode='bilinear',
                         align_corners=False)
    levels = [crop_border(level, pad, side).float().cpu() for level in capture.pop()]
    return amap[0, 0], float(prediction.pred_score.reshape(-1)[0]), levels


def predict_views(model, method, image, views, capture, **padding):
    """Mean over the mirrored ``views`` of the final map, the score and each level map."""
    maps, scores, levels = [], [], []
    for dims in views:
        amap, score, view_levels = predict(model, method, unflip(image, dims), capture, **padding)
        maps.append(unflip(amap, dims))
        scores.append(score)
        levels.append([unflip(level, dims) for level in view_levels])
    return (torch.stack(maps).mean(0), sum(scores) / len(scores),
            [torch.stack(level).mean(0) for level in zip(*levels)])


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

    def levels(self):
        """Per-channel NLL of each layer of the last capture."""
        distribution, height, width, _ = self.records[-1]
        return [-d.reshape(h, w) for d, h, w in zip(distribution, height, width)]


def cosine_distances(source, target):
    return [1 - F.cosine_similarity(s, t)[0] for s, t in zip(source, target)]


class LevelCapture:
    """Native-resolution map of each feature level of the last forward pass.

    One level for PatchCore (nearest-neighbour distances) and PaDiM (Mahalanobis
    distances), one per layer for CFLOW (per-channel NLL) and Reverse Distillation,
    one per layer group for Dinomaly (1 - cosine) and the student-teacher and
    student-autoencoder maps for EfficientAD, before any upsampling or blur.
    """

    def __init__(self, model, method, cohort=None):
        self.net, self.method, self.cohort = model.model, method, cohort
        self.levels, self.patched = None, []

    def patch(self, owner, name, make):
        setattr(owner, name, make(getattr(owner, name)))
        self.patched.append((owner, name))

    def __enter__(self):
        net, capture = self.net, self

        def patchcore(forward):
            def wrapped(patch_scores, *args):
                capture.levels = [patch_scores[0, 0]]
                return forward(patch_scores, *args)
            return wrapped

        def padim(compute_distance):
            def wrapped(*args, **kwargs):
                distances = compute_distance(*args, **kwargs)
                capture.levels = [distances[0, 0]]
                return distances
            return wrapped

        def feature_pairs(compute):
            def wrapped(source, target, *args, **kwargs):
                capture.levels = cosine_distances(source, target)
                return compute(source, target, *args, **kwargs)
            return wrapped

        def efficient_ad(compute_maps):
            def wrapped(batch, student, distance, *args, **kwargs):
                result = compute_maps(batch, student, distance, *args, **kwargs)
                autoencoder = (outputs['ae'] - student[:, net.teacher_out_channels:]) ** 2
                maps = [distance.mean(1), autoencoder.mean(1)]
                capture.levels = [F.pad(m, (4,) * 4)[0] if net.pad_maps else m[0] for m in maps]
                return result
            return wrapped

        if self.method == 'patchcore':
            self.patch(net.anomaly_map_generator, 'forward', patchcore)
        elif self.method == 'padim':
            self.patch(net.anomaly_map_generator, 'compute_distance', padim)
        elif self.method == 'reverse_distillation':
            self.patch(net.anomaly_map_generator, 'forward', feature_pairs)
        elif self.method == 'dinomaly':
            self.patch(net, 'calculate_anomaly_maps', feature_pairs)
        elif self.method == 'efficient_ad':
            outputs = {}
            hook = net.ae.register_forward_hook(lambda module, inputs, out: outputs.update(ae=out))
            self.patched.append((hook, None))
            self.patch(net, 'compute_maps', efficient_ad)
        return self

    def __exit__(self, *exc):
        for owner, name in reversed(self.patched):
            if name is None:
                owner.remove()
            else:
                delattr(owner, name)
        self.patched = []

    def pop(self):
        if self.method == 'cflow':
            return self.cohort.levels()
        levels, self.levels = self.levels, None
        return levels


def level_info(model, method):
    """Aggregation modes of the method and the constants they need, besides the training stats."""
    info = dict(modes=list(LEVEL_MODES[method]))
    if method == 'efficient_ad':
        q = model.model.quantiles
        info['quantiles'] = [[q['qa_st'].item(), q['qb_st'].item()],
                             [q['qa_ae'].item(), q['qb_ae'].item()]]
    return info


def exporting(model, method):
    """Context of an export pass: the CFLOW cohort (or ``None``) and the level capture."""
    stack = contextlib.ExitStack()
    cohort = stack.enter_context(CflowCohort(model)) if method == 'cflow' else None
    return stack, cohort, stack.enter_context(LevelCapture(model, method, cohort))


@torch.no_grad()
def training_level_stats(model, method, class_dir, padding, device):
    """Scalar mean/std of each level over the training images, without TTA (``per_level_std``)."""
    model.eval().to(device)
    train_dir = os.path.join(class_dir, 'train', 'good')
    paths = sorted(os.path.join(train_dir, name) for name in os.listdir(train_dir)
                   if name.lower().endswith(IMAGE_EXTENSIONS))
    sums = squares = None
    count = 0
    stack, _, capture = exporting(model, method)
    with stack:
        for path in paths:
            image = read_image(path, as_tensor=True).unsqueeze(0).to(device)
            levels = [level.double() for level in predict(model, method, image, capture, **padding)[2]]
            level_sums = [float(level.sum()) for level in levels]
            level_squares = [float((level ** 2).sum()) for level in levels]
            sums = level_sums if sums is None else [a + b for a, b in zip(sums, level_sums)]
            squares = level_squares if squares is None else [a + b for a, b in zip(squares, level_squares)]
            count += 1
    sizes = [level.numel() for level in levels]
    mean = [s / (count * n) for s, n in zip(sums, sizes)]
    std = [max(q / (count * n) - m ** 2, 0.0) ** 0.5 for q, n, m in zip(squares, sizes, mean)]
    return dict(mean=mean, std=std)


def merge_views(view_maps, views, pad, input_side):
    """Average the maps of the consecutive ``views`` of each image, undoing the flips."""
    merged = []
    for i in range(0, len(view_maps), len(views)):
        crops = [crop_border(m, pad, input_side) for m in view_maps[i:i + len(views)]]
        amap = F.interpolate(torch.stack([unflip(m, dims) for m, dims in zip(crops, views)])
                             .mean(0)[None, None], size=IMG_SIZE, mode='bilinear',
                             align_corners=False)[0, 0]
        merged.append(amap)
    return merged


def synchronize(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def parse_variant(variant, pad):
    """``(padding kwargs, views)`` of a variant such as ``reflect+hflip``."""
    parts = variant.split('+')
    padding = dict(pad=pad, pad_mode=parts[0]) if parts[0] in PAD_MODES else dict(pad=0)
    return padding, TTA_VIEWS.get(parts[-1], TTA_VIEWS['none'])


@torch.no_grad()
def export_subset(model, method, class_dir, out_dirs, device, pad, input_size, infos):
    """Writes the maps of each variant in ``out_dirs`` (variant -> folder)."""
    model.eval().to(device)
    paths = test_images(class_dir)
    images = [relative_image(path, class_dir) for path in paths]
    labels = [int(image.split('/')[1] != 'good') for image in images]
    tensors = [read_image(path, as_tensor=True).unsqueeze(0) for path in paths]
    for variant, out_dir in out_dirs.items():
        padding, views = parse_variant(variant, pad)
        stack, cohort, capture = exporting(model, method)
        with stack:
            predict_views(model, method, tensors[0].to(device), views, capture, **padding)
            synchronize(device)
            if cohort:
                cohort.records.clear()
            maps, scores, levels = [], [], []
            start = time.perf_counter()
            for tensor in tensors:
                amap, score, image_levels = predict_views(model, method, tensor.to(device), views,
                                                          capture, **padding)
                maps.append(amap.cpu())
                scores.append(score)
                levels.append(image_levels)
            synchronize(device)
            seconds = (time.perf_counter() - start) / len(paths)
        if cohort:
            maps = merge_views(cohort.maps(), views, padding['pad'], input_size + 2 * padding['pad'])
            scores = [float(m.max()) for m in maps]
        save_outputs(out_dir, images, labels, scores, [m.numpy() for m in maps], seconds)
        save_levels(out_dir, levels, infos[variant])


def export_variants(args, method):
    variants = args.variants or (['plain', 'flips'] if args.tta else ['plain'])
    if method in FIXED_SIZE:
        skipped = [v for v in variants if v.split('+')[0] in PAD_MODES]
        if skipped:
            print(f"{method}: fixed input size, skipping {' '.join(skipped)}")
        variants = [v for v in variants if v not in skipped]
    return variants


def variant_infos(model, method, variants, class_dir, pad, device):
    """``levels.json`` content of each variant; the training stats depend only on the padding."""
    base = level_info(model, method)
    if 'per_level_std' not in base['modes']:
        return {variant: base for variant in variants}
    stats = {}
    infos = {}
    for variant in variants:
        padding, _ = parse_variant(variant, pad)
        key = padding.get('pad_mode', 'none')
        if key not in stats:
            stats[key] = training_level_stats(model, method, class_dir, padding, device)
        infos[variant] = dict(base, **stats[key])
    return infos


def training_schedule(args, method, class_dir):
    """Trainer schedule; ``--mvtec_budget`` rescales the models whose default is in epochs."""
    if args.max_epochs:
        return dict(max_epochs=args.max_epochs)
    schedule = dict(MODELS[method][1])
    if args.mvtec_budget and schedule['max_epochs'] > 1:
        n_images = count_images(os.path.join(class_dir, 'train', 'good'))
        schedule['max_epochs'] = mvtec_epochs(schedule['max_epochs'], n_images)
    return schedule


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
        schedule = training_schedule(args, method, os.path.join(roots['val'], class_name))
        print(f"{class_name} / {method}: {schedule}", flush=True)
        engine = Engine(**schedule, accelerator=args.device, devices=1, default_root_dir=work_dir,
                        logger=False)
        class_dir = os.path.join(roots['val'], class_name)
        normal_dir = training_subset(class_dir, work_dir, args.max_train_images, args.seed)
        engine.fit(model=model, datamodule=build_datamodule(class_dir, method, args, normal_dir))
    device = 'cuda' if args.device != 'cpu' and torch.cuda.is_available() else 'cpu'
    if method == 'cflow':
        model.model.fiber_batch_size = 1 << 20
    names = {v: name if v == 'plain' else f'{name}+{v}' for v in export_variants(args, method)}
    pad = aligned_pad(method, args.pad)
    infos = variant_infos(model, method, names, os.path.join(roots['val'], class_name), pad, device)
    for subset in SUBSETS:
        export_subset(model, method, os.path.join(roots[subset], class_name),
                      {variant: output_dir(args.results, variant_name, class_name, subset)
                       for variant, variant_name in names.items()},
                      device, pad, args.input_size, infos)


def main():
    args = parse_args()
    for class_name in args.classes:
        for method in args.methods:
            print(f"\n{class_name} / {method}")
            run(args, method, class_name)


if __name__ == '__main__':
    main()
