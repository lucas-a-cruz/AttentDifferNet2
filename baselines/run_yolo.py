"""Supervised reference: YOLO segmentation trained with N annotated defects.

    python -m baselines.run_yolo --classes vari-grip --shots 5 10 all --draws 3

For each class, shot count and draw, the training set holds every normal ``train``
image (empty labels) plus N anomalous images drawn from the validation subset,
with polygons extracted from their masks. The model of the last epoch exports
maps for ``val`` and ``holdout``: each pixel gets the highest confidence among
the predicted masks that cover it, and the image score is the highest confidence.
"""

import argparse
import os
import shutil
import time

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from baselines.common import (IMAGE_EXTENSIONS, SUBSETS, link_file, load_split, output_dir,
                              save_outputs, subset_dataset)

IMG_SIZE = 448


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--dataset', required=True, help='original dataset root')
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--splits', default='splits')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--results', default='results')
    parser.add_argument('--work_dir', default=os.path.join('results', 'yolo_work'))
    parser.add_argument('--shots', nargs='+', default=['5', '10', 'all'])
    parser.add_argument('--draws', type=int, default=3, help='draws per shot count below all')
    parser.add_argument('--model', default='yolov8s-seg.pt')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default=None)
    return parser.parse_args()


def find_mask(class_dir, image):
    _, defect, name = image.split('/')
    gt_dir = os.path.join(class_dir, 'ground_truth', defect)
    stem = os.path.splitext(name)[0]
    for candidate in sorted(os.listdir(gt_dir)):
        if os.path.splitext(candidate)[0] in (stem, f'{stem}_mask', f'{stem}_gt'):
            return os.path.join(gt_dir, candidate)
    raise FileNotFoundError(f"mask of {image} not found in {gt_dir}")


def mask_polygons(mask_path, image_shape):
    height, width = image_shape[:2]
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 127
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if len(contour) < 3:
            continue
        points = contour.reshape(-1, 2) / np.array([width, height])
        polygons.append('0 ' + ' '.join(f'{v:.6f}' for v in points.ravel()))
    return polygons


def add_sample(image_path, labels, root, split, name):
    link_file(image_path, os.path.join(root, 'images', split, name))
    label_path = os.path.join(root, 'labels', split, os.path.splitext(name)[0] + '.txt')
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    with open(label_path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(labels))


def flat_name(image):
    return image.replace('/', '_')


def build_dataset(class_dir, manifest, shot_images, root):
    if os.path.isdir(root):
        shutil.rmtree(root)
    train_dir = os.path.join(class_dir, 'train', 'good')
    for name in sorted(n for n in os.listdir(train_dir) if n.lower().endswith(IMAGE_EXTENSIONS)):
        add_sample(os.path.join(class_dir, 'train', 'good', name), [], root, 'train',
                   f'train_good_{name}')
    for image in manifest['val']:
        path = os.path.join(class_dir, image)
        is_anomalous = image.split('/')[1] != 'good'
        labels = mask_polygons(find_mask(class_dir, image), cv2.imread(path).shape) \
            if is_anomalous else []
        split = 'train' if image in shot_images else 'val'
        add_sample(path, labels, root, split, flat_name(image))
    data_yaml = os.path.join(root, 'data.yaml')
    with open(data_yaml, 'w', encoding='utf-8') as fh:
        yaml.safe_dump(dict(path=os.path.abspath(root), train='images/train', val='images/val',
                            names={0: 'defect'}), fh)
    return data_yaml


def draw_shots(manifest, shots, n_draws, seed):
    anomalous = [image for image in manifest['val'] if image.split('/')[1] != 'good']
    for shot in shots:
        if shot == 'all' or int(shot) >= len(anomalous):
            yield 'all', anomalous
            continue
        for draw in range(n_draws):
            rng = np.random.default_rng(seed + draw)
            yield f'n{shot}-d{draw}', sorted(rng.choice(anomalous, int(shot), replace=False))


def confidence_map(result, shape):
    amap = np.zeros(shape, dtype=np.float32)
    if result.masks is None:
        return amap, 0.0
    confidences = result.boxes.conf.cpu().numpy()
    for mask, confidence in zip(result.masks.data.cpu().numpy(), confidences):
        resized = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        amap = np.maximum(amap, resized * confidence)
    return amap, float(confidences.max())


def export_subset(model, dataset_root, class_name, out_dir, device):
    class_dir = os.path.join(dataset_root, class_name)
    test_dir = os.path.join(class_dir, 'test')
    images = sorted(f'test/{defect}/{name}' for defect in os.listdir(test_dir)
                    for name in os.listdir(os.path.join(test_dir, defect))
                    if name.lower().endswith(IMAGE_EXTENSIONS))
    maps, scores = [], []
    start = time.perf_counter()
    for image in images:
        result = model.predict(os.path.join(class_dir, image), imgsz=IMG_SIZE, conf=0.001,
                               retina_masks=True, device=device, verbose=False)[0]
        amap, score = confidence_map(result, (IMG_SIZE, IMG_SIZE))
        maps.append(amap)
        scores.append(score)
    seconds = (time.perf_counter() - start) / len(images)
    labels = [int(image.split('/')[1] != 'good') for image in images]
    save_outputs(out_dir, images, labels, scores, maps, seconds)


def run_class(args, class_name):
    manifest = load_split(args.splits, class_name)
    class_dir = os.path.join(args.dataset, class_name)
    for tag, shot_images in draw_shots(manifest, args.shots, args.draws, args.seed):
        method = f'yolo-{tag}'
        work = os.path.abspath(os.path.join(args.work_dir, class_name, tag))
        data_yaml = build_dataset(class_dir, manifest, set(shot_images), os.path.join(work, 'data'))
        YOLO(args.model).train(data=data_yaml, imgsz=IMG_SIZE, epochs=args.epochs,
                               batch=args.batch, workers=args.workers, seed=args.seed,
                               deterministic=True, device=args.device, project=work,
                               name='train', exist_ok=True, verbose=False)
        model = YOLO(os.path.join(work, 'train', 'weights', 'last.pt'))
        for subset in SUBSETS:
            export_subset(model, subset_dataset(args.splits_root, subset, args.dataset_name),
                          class_name, output_dir(args.results, method, class_name, subset),
                          args.device)
        print(f"{class_name} {method}: {len(shot_images)} annotated defects")


def main():
    args = parse_args()
    for class_name in args.classes:
        run_class(args, class_name)


if __name__ == '__main__':
    main()
