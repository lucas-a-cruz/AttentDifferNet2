import csv
import os
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from baselines import qualitative as q
from baselines.common import output_dir, save_outputs, subset_dataset

CLASS = 'vari-grip'


def make_class(root, n_normal, areas):
    class_dir = os.path.join(root, CLASS)
    images = []
    for i in range(n_normal):
        os.makedirs(os.path.join(class_dir, 'test', 'good'), exist_ok=True)
        Image.new('RGB', (64, 48), (i * 10, 0, 0)).save(os.path.join(class_dir, 'test', 'good', f'{i}.png'))
        images.append(f'test/good/{i}.png')
    for i, side in enumerate(areas):
        for folder in ('test', 'ground_truth'):
            os.makedirs(os.path.join(class_dir, folder, 'rust'), exist_ok=True)
        Image.new('RGB', (64, 48)).save(os.path.join(class_dir, 'test', 'rust', f'{i}.png'))
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[:side, :side] = 255
        Image.fromarray(mask).save(os.path.join(class_dir, 'ground_truth', 'rust', f'{i}.png'))
        images.append(f'test/rust/{i}.png')
    return images


def test_figures_use_the_median_defect_and_the_hardest_normal(tmp_path):
    pytest.importorskip('matplotlib')
    splits, results = str(tmp_path / 'splits'), str(tmp_path / 'results')
    rng = np.random.default_rng(0)
    for subset in ('val', 'holdout'):
        images = make_class(subset_dataset(splits, subset, 'toy'), 4, [4, 20, 40])
        labels = [int('rust' in image) for image in images]
        for method in ('a', 'b'):
            scores = np.array(labels, dtype=float) + rng.normal(scale=0.1, size=len(labels))
            scores[2] = 5.0
            maps = rng.random((len(images), q.SIZE, q.SIZE)).astype(np.float32)
            save_outputs(output_dir(results, method, CLASS, subset), images, labels, scores, maps)
    args = SimpleNamespace(dataset_name='toy', results=results, splits_root=splits, classes=[CLASS],
                           methods=['a', 'b'], output=str(tmp_path / 'out'))
    os.makedirs(args.output)
    panels = {CLASS: q.class_panels(args, CLASS, rng)}
    assert panels[CLASS]['anomalous']['image'] == 'test/rust/1.png'
    assert panels[CLASS]['normal']['image'] == 'test/good/2.png'
    assert not panels[CLASS]['normal']['maps']['a']['correct']
    for kind in ('anomalous', 'normal'):
        q.plot(args, panels, kind)
        assert os.path.isfile(os.path.join(args.output, f'{kind}.pdf'))
    q.write_selection(args, panels)
    rows = list(csv.DictReader(open(os.path.join(args.output, 'selection.csv'))))
    assert [r['kind'] for r in rows] == ['anomalous', 'normal']
