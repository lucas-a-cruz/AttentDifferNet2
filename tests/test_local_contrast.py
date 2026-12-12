import os
from types import SimpleNamespace

import numpy as np

from baselines import local_contrast as lc
from baselines import qualitative as q
from baselines.common import output_dir, save_outputs, subset_dataset
from tests.test_qualitative import CLASS, make_class


def test_local_contrast_lifts_a_defect_off_a_bright_part(tmp_path):
    splits, results = str(tmp_path / 'splits'), str(tmp_path / 'results')
    rng = np.random.default_rng(0)
    for subset in ('val', 'holdout'):
        images = make_class(subset_dataset(splits, subset, 'toy'), 4, [2, 3, 2, 3])
        labels = np.array([int('rust' in image) for image in images])
        masks = q.load_masks(subset_dataset(splits, subset, 'toy'), CLASS, images)
        yy, xx = np.mgrid[:q.SIZE, :q.SIZE]
        bump = np.exp(-((yy - 40) ** 2 + (xx - 40) ** 2) / (2 * 80.0 ** 2)).astype(np.float32)
        maps = rng.normal(scale=0.02, size=(len(images), q.SIZE, q.SIZE)).astype(np.float32)
        for i, mask in enumerate(masks):
            maps[i] += rng.uniform(0.5, 1.5) * bump
            maps[i][mask] += 0.6
        save_outputs(output_dir(results, 'm', CLASS, subset), images, labels, labels.astype(float), maps)
    args = SimpleNamespace(dataset_name='toy', results=results, splits_root=splits, device='cpu')
    rows = lc.evaluate(args, 'm', CLASS, 'val') + lc.evaluate(args, 'm', CLASS, 'holdout')
    summary = lc.summarise(rows, ['m'], [CLASS])[0]
    assert summary['chosen_scale'] > 0
    assert summary['holdout_pixel_auroc_contrast'] > summary['holdout_pixel_auroc_original']
    lc.write_csv(os.path.join(tmp_path, 's.csv'), [summary])
