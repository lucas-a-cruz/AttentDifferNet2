"""Baseline comparison pipeline on dummy_dataset: split, materialization, evaluation, SEDifferNet export."""

import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from baselines.common import SUBSETS, load_outputs, output_dir, save_outputs, subset_dataset
from baselines.evaluate_maps import load_masks
from baselines.levels import load_levels, save_levels
from baselines.make_split import make_manifest
from baselines.postprocess_maps import AuproRegions, aupro
from core.metrics import PixelMetrics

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
    for key in ('image_auroc', 'image_accuracy', 'image_f1', 'pixel_auroc', 'pixel_f1', 'pixel_iou'):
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


def _save_noisy_maps(results, method, manifest, splits_root, noise, seed, signal=1.0):
    rng = np.random.default_rng(seed)
    for subset in SUBSETS:
        root = subset_dataset(splits_root, subset, DATASET_NAME)
        masks = load_masks(root, CLASS, manifest[subset])
        labels = [int(mask.any()) for mask in masks]
        maps = [signal * mask.astype(np.float32) + noise * rng.standard_normal(mask.shape).astype(np.float32)
                for mask in masks]
        save_outputs(output_dir(results, method, CLASS, subset), manifest[subset], labels,
                     [float(m.max()) for m in maps], maps)


def test_postprocess_selects_on_validation(prepared, tmp_path):
    manifest, _, splits_root = prepared
    results = tmp_path / 'results'
    _save_noisy_maps(results, 'noisy', manifest, splits_root, noise=2.0, seed=0)
    _run('baselines.postprocess_maps', '--dataset_name', DATASET_NAME, '--results', str(results),
         '--splits_root', str(splits_root))
    selection = json.loads((results / 'noisy+post' / CLASS / 'selection.json').read_text())
    assert selection['sigma'] > 0
    for subset in SUBSETS:
        images, _, _, maps, _ = load_outputs(output_dir(results, 'noisy+post', CLASS, subset))
        assert images == manifest[subset] and maps.shape[0] == len(images)


def test_postprocess_chooses_the_informative_level(prepared, tmp_path):
    manifest, _, splits_root = prepared
    results = tmp_path / 'results'
    _save_noisy_maps(results, 'levels', manifest, splits_root, noise=1.0, seed=0, signal=0.0)
    rng = np.random.default_rng(1)
    for subset in SUBSETS:
        masks = load_masks(subset_dataset(splits_root, subset, DATASET_NAME), CLASS, manifest[subset])
        signal = [mask.reshape(112, 4, 112, 4).mean(axis=(1, 3)) for mask in masks]
        levels = [[s + 0.1 * rng.standard_normal(s.shape), rng.standard_normal((56, 56))]
                  for s in signal]
        save_levels(output_dir(results, 'levels', CLASS, subset), levels,
                    dict(modes=['raw', 'per_level_std'], mean=[0.0, 0.0], std=[1.0, 1.0]))
    _run('baselines.postprocess_maps', '--dataset_name', DATASET_NAME, '--results', str(results),
         '--splits_root', str(splits_root), '--device', 'cpu')
    selection = json.loads((results / 'levels+post' / CLASS / 'selection.json').read_text())
    assert selection['levels'] == [0]
    assert len(selection['validation_grid']) == (1 + 2 * 3 * 2) * 5


def test_select_variant_keeps_the_best_validation_variant(prepared, tmp_path):
    manifest, _, splits_root = prepared
    results = tmp_path / 'results'
    _save_noisy_maps(results, 'model', manifest, splits_root, noise=1.0, seed=0, signal=0.0)
    _save_noisy_maps(results, 'model+reflect+flips', manifest, splits_root, noise=0.3, seed=1)
    _save_noisy_maps(results, 'other', manifest, splits_root, noise=0.1, seed=2)
    _run('baselines.postprocess_maps', '--dataset_name', DATASET_NAME, '--results', str(results),
         '--splits_root', str(splits_root))
    _run('baselines.select_variant', '--results', str(results))
    selection = json.loads((results / 'model+best' / CLASS / 'selection.json').read_text())
    assert selection['chosen'] == 'model+reflect+flips+post'
    assert set(selection['validation']) == {'model+post', 'model+reflect+flips+post'}
    assert not (results / 'other+best').exists()
    for subset in SUBSETS:
        images, _, _, maps, _ = load_outputs(output_dir(results, 'model+best', CLASS, subset))
        assert images == manifest[subset] and maps.shape[0] == len(images)


def test_compare_detects_the_better_method(prepared, tmp_path):
    manifest, _, splits_root = prepared
    results = tmp_path / 'results'
    _save_noisy_maps(results, 'good', manifest, splits_root, noise=0.3, seed=0)
    _save_noisy_maps(results, 'bad', manifest, splits_root, noise=3.0, seed=1)
    _run('baselines.compare', '--dataset_name', DATASET_NAME, '--results', str(results),
         '--splits_root', str(splits_root), '--reference', 'good', '--n_boot', '200')
    with open(results / 'comparison.csv', encoding='utf-8') as fh:
        rows = {(r['class_name'], r['method'], r['metric']): r for r in csv.DictReader(fh)}
    row = rows[(CLASS, 'bad', 'pixel_auroc')]
    assert float(row['delta']) < 0 and float(row['ci_high']) < 0
    assert ('mean', 'bad', 'pixel_auroc') in rows
    assert ('mean', 'good:map', 'image_auroc') in rows


def test_other_recipe_reuses_the_image_head(prepared, tmp_path):
    manifest, _, splits_root = prepared
    results = tmp_path / 'results'
    common = ['--classes', CLASS, '--dataset_name', DATASET_NAME, '--splits_root', str(splits_root),
              '--results', str(results), '--pixel_epochs', '1', '--device', DEVICE]
    _run('baselines.run_sedifferent', *common, '--image_epochs', '1', '1')
    out = _run('baselines.run_sedifferent', *common, '--recipe', 'baseline',
               '--image_head_from', str(results / 'sedifferent' / 'runs'))
    assert 'image head: using' in out
    images, _, _, maps, _ = load_outputs(output_dir(results, 'sedifferent-baseline', CLASS, 'holdout'))
    assert sorted(images) == sorted(manifest['holdout']) and maps.shape[0] == len(images)


def _two_class_copy(manifest, splits_root, results):
    """Second class with the images of ``dummy_class`` and a noisier informative variant."""
    other = CLASS + '_copy'
    for subset in SUBSETS:
        root = subset_dataset(splits_root, subset, DATASET_NAME)
        shutil.copytree(os.path.join(root, CLASS), os.path.join(root, other))
    rng = np.random.default_rng(0)
    for class_name, informative_noise in ((CLASS, 0.3), (other, 0.6)):
        for method, noise, signal in (('model', 1.0, 0.0), ('model+hflip', informative_noise, 1.0)):
            for subset in SUBSETS:
                masks = load_masks(subset_dataset(splits_root, subset, DATASET_NAME), class_name,
                                   manifest[subset])
                maps = [signal * m.astype(np.float32) + noise * rng.standard_normal(m.shape).astype(np.float32)
                        for m in masks]
                save_outputs(output_dir(results, method, class_name, subset), manifest[subset],
                             [int(m.any()) for m in masks], [float(m.max()) for m in maps], maps)
    return other


def test_select_config_shares_one_configuration(prepared, tmp_path):
    manifest, _, splits_root = prepared
    results = tmp_path / 'results'
    other = _two_class_copy(manifest, splits_root, results)
    common = ['--dataset_name', DATASET_NAME, '--results', str(results),
              '--splits_root', str(splits_root), '--device', 'cpu', '--methods', 'model']
    _run('baselines.select_config', *common, '--loco')
    chosen = [json.loads((results / 'model+global' / k / 'selection.json').read_text())
              for k in (CLASS, other)]
    assert {s['variant'] for s in chosen} == {'hflip'}
    assert chosen[0]['sigma'] == chosen[1]['sigma'] and chosen[0]['classes'] == [CLASS, other]
    loco = json.loads((results / 'model+loco' / other / 'selection.json').read_text())
    assert loco['classes'] == [CLASS] and loco['variant'] == 'hflip'
    assert (results / 'model+hflip' / CLASS / 'val_grid.json').is_file()
    for subset in SUBSETS:
        images, _, _, maps, _ = load_outputs(output_dir(results, 'model+global', other, subset))
        assert images == manifest[subset] and maps.shape[0] == len(images)
        del maps

    _run('baselines.select_config', *common, '--variants', 'plain')
    plain = json.loads((results / 'model+global' / CLASS / 'selection.json').read_text())
    assert plain['variant'] == 'plain' and plain['export'] == 'model'


def test_adn2_variants_export_levels_and_reuse_the_heads(prepared, tmp_path):
    manifest, _, splits_root = prepared
    results = tmp_path / 'results'
    common = ['--classes', CLASS, '--dataset_name', DATASET_NAME, '--splits_root', str(splits_root),
              '--results', str(results), '--pixel_epochs', '1', '--device', DEVICE]
    _run('baselines.run_sedifferent', *common, '--image_epochs', '1', '1')
    adn2 = [*common, '--recipe', 'train_c19', '--name', 'adn2-train_c19',
            '--image_head_from', str(results / 'sedifferent' / 'runs'),
            '--image_scores_from', 'sedifferent', '--variants', 'plain', 'reflect+hflip']
    _run('baselines.run_sedifferent', *adn2)
    out = _run('baselines.run_sedifferent', *adn2, '--reuse')
    assert 'image head: using' not in out
    runs = [d for d, _, files in os.walk(results / 'adn2-train_c19' / 'runs') if 'pixel_head.pt' in files]
    assert len(runs) == 1
    for name in ('adn2-train_c19', 'adn2-train_c19+reflect+hflip'):
        for subset in SUBSETS:
            out_dir = output_dir(results, name, CLASS, subset)
            images, _, scores, maps, _ = load_outputs(out_dir)
            reference = load_outputs(output_dir(results, 'sedifferent', CLASS, subset))
            assert images == reference[0] and np.allclose(scores, reference[2])
            levels, info = load_levels(out_dir)
            assert [level.shape for level in levels] == [(len(images), 96, 96)] * 3
            assert info['channels'] == [64, 192, 256] and len(info['mean']) == 3
            assert np.allclose(maps[0], sum(
                torch.nn.functional.interpolate(torch.from_numpy(level[:1, None]), size=(448, 448),
                                                mode='bilinear', align_corners=False)[0, 0].numpy()
                for level in levels), rtol=1e-2, atol=1e-2)

    _run('baselines.run_sedifferent', *common, '--recipe', 'train_c19', '--name', 'vanilla',
         '--pixel_heads_from', str(results / 'adn2-train_c19' / 'runs'),
         '--image_scores_from', 'sedifferent')
    assert not (results / 'vanilla' / 'runs').exists()
    for subset in SUBSETS:
        images, _, scores, maps, timing = load_outputs(output_dir(results, 'vanilla', CLASS, subset))
        reference = load_outputs(output_dir(results, 'sedifferent', CLASS, subset))
        assert images == reference[0] and np.allclose(scores, reference[2])
        assert maps.shape == (len(images), 448, 448) and timing['seconds_per_image'] > 0


def test_grid_aupro_matches_core_metrics():
    rng = np.random.default_rng(0)
    masks = np.zeros((7, 64, 64), bool)
    masks[0, 5:20, 5:20] = True
    masks[0, 10:14, 10:14] = False
    masks[0, 40:44, 40:60] = True
    masks[2, 30:50, 2:8] = True
    masks[3, 0:3, 0:3] = True
    masks[3, 60:64, 60:64] = True
    maps = rng.standard_normal(masks.shape).astype(np.float32) + 1.5 * masks
    reference = PixelMetrics(float(maps.min()), float(maps.max()))
    for amap, mask in zip(maps, masks):
        reference.add(amap, mask)
    got = aupro(torch.from_numpy(maps), AuproRegions(masks, 'cpu'), chunk=3)
    assert got == pytest.approx(reference.result()['aupro'], abs=1e-9)


def test_image_heads_and_scores_fall_back_in_order(prepared, tmp_path):
    manifest, _, splits_root = prepared
    results = tmp_path / 'results'
    missing = str(tmp_path / 'no_runs')
    common = ['--classes', CLASS, '--dataset_name', DATASET_NAME, '--splits_root', str(splits_root),
              '--results', str(results), '--pixel_epochs', '1', '--device', DEVICE]
    out = _run('baselines.run_sedifferent', *common, '--recipe', 'baseline', '--image_epochs', '1', '1',
               '--image_head_from', missing, '--image_scores_from', 'nothing')
    assert 'image head: using' not in out
    vanilla_runs = results / 'sedifferent-baseline' / 'runs'
    assert list(vanilla_runs.glob(f'**/{CLASS}/image_head.pt'))
    out = _run('baselines.run_sedifferent', *common, '--recipe', 'train_c19', '--name', 'adn2-train_c19',
               '--image_head_from', missing, str(vanilla_runs),
               '--image_scores_from', 'nothing', 'sedifferent-baseline', '--variants', 'plain')
    used = [line for line in out.splitlines() if 'image head: using' in line]
    assert used and 'sedifferent-baseline' in used[0]
    for subset in SUBSETS:
        scores = load_outputs(output_dir(results, 'adn2-train_c19', CLASS, subset))[2]
        reference = load_outputs(output_dir(results, 'sedifferent-baseline', CLASS, subset))[2]
        assert np.allclose(scores, reference)


def test_maps_beyond_float16_range_stay_finite(tmp_path):
    small = [np.full((4, 4), 1.5, dtype=np.float32)]
    large = [np.full((4, 4), 1e6, dtype=np.float32)]
    save_outputs(str(tmp_path / 'small'), ['a.png'], [0], [0.0], small)
    save_outputs(str(tmp_path / 'large'), ['a.png'], [0], [0.0], large)
    assert load_outputs(str(tmp_path / 'small'))[3].dtype == np.float16
    maps = load_outputs(str(tmp_path / 'large'))[3]
    assert np.isfinite(maps).all() and maps.max() == 1e6
