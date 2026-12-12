import csv
import os
from types import SimpleNamespace

import numpy as np
import pytest

from baselines import disagreement as d
from baselines import qualitative as q
from baselines.common import output_dir, save_outputs, subset_dataset
from tests.test_qualitative import CLASS, make_class


def test_counts_disagreements_and_coverage_by_region_size(tmp_path):
    pytest.importorskip('matplotlib')
    splits, results = str(tmp_path / 'splits'), str(tmp_path / 'results')
    sides = [3, 40]
    for subset in ('val', 'holdout'):
        images = make_class(subset_dataset(splits, subset, 'toy'), 4, sides)
        labels = np.array([int('rust' in image) for image in images])
        masks = q.load_masks(subset_dataset(splits, subset, 'toy'), CLASS, images)
        for method in ('ref', 'b1', 'b2'):
            scores = labels.astype(float)
            maps = np.zeros((len(images), q.SIZE, q.SIZE), dtype=np.float32)
            for i, mask in enumerate(masks):
                if method != 'ref' or mask.sum() > 0.01 * mask.size:
                    maps[i][mask] = 1.0
            if subset == 'holdout' and method != 'ref':
                scores[4] = 0.0
            save_outputs(output_dir(results, method, CLASS, subset), images, labels, scores, maps)
    args = SimpleNamespace(dataset_name='toy', results=results, splits_root=splits, classes=[CLASS],
                           methods=['ref', 'b1', 'b2'], output=str(tmp_path / 'out'))
    os.makedirs(args.output)
    image_rows, region_rows, examples = d.analyse_class(args, CLASS, np.random.default_rng(0))

    summary = [r for r in d.image_summary(image_rows, args.methods)
               if r['class_name'] == 'all' and r['baseline'] == 'b1' and r['kind'] == 'anomalous']
    assert summary[0]['reference_only'] == 1 and summary[0]['baseline_only'] == 0
    assert examples['reference_only']['image'] == 'test/rust/0.png'
    assert 'baselines_only' not in examples

    small, large = sorted(region_rows, key=lambda r: r['area'])
    assert small['ref_coverage'] == 0 and small['b1_coverage'] == 1
    assert large['ref_coverage'] == 1
    assert examples['small_defects']['image'] == small['image']

    for kind, row in examples.items():
        q.plot_rows(args.methods, [('vari-grip', row)], os.path.join(args.output, kind))
        assert os.path.isfile(os.path.join(args.output, f'{kind}.png'))
    d.write_csv(os.path.join(args.output, 'r.csv'), d.region_summary(region_rows, args.methods))
    rows = list(csv.DictReader(open(os.path.join(args.output, 'r.csv'))))
    assert {r['area_bin'] for r in rows} == set(d.AREA_BINS)

    quality = d.map_quality_summary(image_rows, args.methods)
    by_method = {r['method']: r for r in quality if r['class_name'] == 'all'}
    assert by_method['b1']['pointing'] == 1
    assert by_method['ref']['global_contrast'] < by_method['b1']['global_contrast']
    clutter = d.clutter_summary(image_rows, args.methods)
    assert {r['clutter_bin'] for r in clutter} <= set(d.CLUTTER_BINS)
    assert 'reference_only_anomalous' in examples


def test_map_quality_measures_the_defect_against_its_surroundings():
    mask = np.zeros((128, 128), dtype=bool)
    mask[62:66, 62:66] = True
    plateau = np.zeros((128, 128), dtype=np.float32)
    plateau[20:108, 20:108] = 1.0
    plateau[mask] = 1.2
    plateau += np.random.default_rng(0).normal(scale=0.01, size=plateau.shape).astype(np.float32)
    quality = d.map_quality(plateau, mask)
    assert quality['pointing'] == 1
    assert quality['global_contrast'] > 0 and quality['ring_contrast'] > quality['global_contrast']
