"""Baseline comparison pipeline on dummy_dataset: split, materialization, evaluation, SEDifferNet export."""

import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from baselines.common import SUBSETS, load_outputs, output_dir, save_outputs, subset_dataset
from baselines.evaluate_maps import load_masks
from baselines.make_split import make_manifest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(ROOT, 'dummy_dataset')
DATASET_NAME = 'dummy_dataset'
CLASS = 'dummy_class'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def _run(*args, cwd=ROOT):
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    result = subprocess.run([sys.executable, '-m', *args], cwd=cwd, env=env, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout


@pytest.fixture()
def prepared(tmp_path):
    splits, splits_root = tmp_path / 'splits', tmp_path / 'data_splits'
    _run('baselines.make_split', '--dataset', DATASET, '--classes', CLASS, '--splits', str(splits))
    _run('baselines.materialize', '--dataset', DATASET, '--classes', CLASS, '--splits', str(splits),
         '--splits_root', str(splits_root))
    manifest = json.loads((splits / f'{CLASS}.json').read_text(encoding='utf-8'))
    return manifest, splits, splits_root


def test_split_is_stratified_and_complete():
    manifest = make_manifest(DATASET, CLASS, val_fraction=0.4, seed=42)
    val, holdout = set(manifest['val']), set(manifest['holdout'])
    assert not val & holdout
    assert len(val | holdout) == 16
    assert manifest['counts']['val'] == {'anomaly': 3, 'good': 3}
    assert manifest == make_manifest(DATASET, CLASS, val_fraction=0.4, seed=42)


def test_materialized_subsets_hold_only_their_images(prepared):
    manifest, _, splits_root = prepared
    for subset in SUBSETS:
        class_dir = os.path.join(subset_dataset(splits_root, subset, DATASET_NAME), CLASS)
        found = sorted(f'test/{d}/{n}' for d in os.listdir(os.path.join(class_dir, 'test'))
                       for n in os.listdir(os.path.join(class_dir, 'test', d)))
        assert found == sorted(manifest[subset])
        assert len(os.listdir(os.path.join(class_dir, 'train', 'good'))) == 4


def test_perfect_maps_score_one(prepared, tmp_path):
    manifest, _, splits_root = prepared
    results = tmp_path / 'results'
    for subset in SUBSETS:
        root = subset_dataset(splits_root, subset, DATASET_NAME)
        images = manifest[subset]
        masks = load_masks(root, CLASS, images)
        labels = [int(mask.any()) for mask in masks]
        save_outputs(output_dir(results, 'oracle', CLASS, subset), images, labels, labels,
                     [mask.astype(np.float32) for mask in masks])

    _run('baselines.evaluate_maps', '--dataset_name', DATASET_NAME, '--results', str(results),
         '--splits_root', str(splits_root))
    with open(results / 'summary.csv', encoding='utf-8') as fh:
        row = next(csv.DictReader(fh))
    for key in ('image_auroc', 'pixel_auroc', 'pixel_f1', 'pixel_iou'):
        assert float(row[key]) == pytest.approx(1.0), key


def test_sedifferent_exports_both_subsets(prepared, tmp_path):
    manifest, _, splits_root = prepared
    results = tmp_path / 'results'
    _run('baselines.run_sedifferent', '--classes', CLASS, '--dataset_name', DATASET_NAME,
         '--splits_root', str(splits_root), '--results', str(results), '--image_epochs', '1', '1',
         '--pixel_epochs', '1', '--device', DEVICE)
    for subset in SUBSETS:
        images, labels, scores, maps, timing = load_outputs(
            output_dir(results, 'sedifferent', CLASS, subset))
        assert sorted(images) == sorted(manifest[subset])
        assert maps.shape == (len(images), 448, 448)
        assert timing['seconds_per_image'] > 0
