"""Unsupervised baselines from anomalib under the comparison protocol.

    python -m baselines.run_anomalib --classes vari-grip --methods patchcore padim cflow efficient_ad

Each model keeps its anomalib defaults except the input size (448 x 448, the size of
the SEDifferNet maps). Training uses the ``train`` images of the ``val`` copy, and the
validation images are the only evaluation data the trainer sees. Post-processing is
disabled so the exported maps are the raw scores: anomalib's normalization clips to
[0, 1], which would create ties and distort AUROC.
"""

import argparse
import os
import time

import torch
import torch.nn.functional as F
from anomalib.data import Folder
from anomalib.data.utils import read_image
from anomalib.engine import Engine
from anomalib.models import Cflow, EfficientAd, Padim, Patchcore
from lightning.pytorch import seed_everything

from baselines.common import (IMAGE_EXTENSIONS, SUBSETS, output_dir, relative_image, save_outputs,
                              subset_dataset)

IMG_SIZE = (448, 448)
MODELS = {
    'patchcore': (Patchcore, 1),
    'padim': (Padim, 1),
    'cflow': (Cflow, 50),
    'efficient_ad': (EfficientAd, 70),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--methods', nargs='+', default=list(MODELS), choices=list(MODELS))
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--results', default='results')
    parser.add_argument('--work_dir', default=os.path.join('results', 'anomalib_work'))
    parser.add_argument('--max_epochs', type=int, default=None, help='overrides the per-model default')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto', help="'auto', 'gpu' or 'cpu'")
    return parser.parse_args()


def build_model(method):
    model_class, _ = MODELS[method]
    return model_class(pre_processor=model_class.configure_pre_processor(image_size=IMG_SIZE),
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


@torch.no_grad()
def export_subset(model, class_dir, out_dir, device):
    model.eval().to(device)
    paths = test_images(class_dir)
    maps, scores = [], []
    start = time.perf_counter()
    for path in paths:
        image = read_image(path, as_tensor=True).unsqueeze(0).to(device)
        prediction = model(image)
        amap = F.interpolate(prediction.anomaly_map.reshape(1, 1, *prediction.anomaly_map.shape[-2:]),
                             size=IMG_SIZE, mode='bilinear', align_corners=False)
        maps.append(amap[0, 0].cpu().numpy())
        scores.append(float(prediction.pred_score.reshape(-1)[0]))
    seconds = (time.perf_counter() - start) / len(paths)
    images = [relative_image(path, class_dir) for path in paths]
    labels = [int(image.split('/')[1] != 'good') for image in images]
    save_outputs(out_dir, images, labels, scores, maps, seconds)


def run(args, method, class_name):
    seed_everything(args.seed, workers=True)
    roots = {subset: subset_dataset(args.splits_root, subset, args.dataset_name)
             for subset in SUBSETS}
    model = build_model(method)
    engine = Engine(max_epochs=args.max_epochs or MODELS[method][1], accelerator=args.device,
                    devices=1, default_root_dir=os.path.join(args.work_dir, method, class_name),
                    logger=False)
    engine.fit(model=model, datamodule=build_datamodule(
        os.path.join(roots['val'], class_name), method, args))
    device = 'cuda' if args.device != 'cpu' and torch.cuda.is_available() else 'cpu'
    for subset in SUBSETS:
        export_subset(model, os.path.join(roots[subset], class_name),
                      output_dir(args.results, method, class_name, subset), device)


def main():
    args = parse_args()
    for class_name in args.classes:
        for method in args.methods:
            print(f"\n{class_name} / {method}")
            run(args, method, class_name)


if __name__ == '__main__':
    main()
