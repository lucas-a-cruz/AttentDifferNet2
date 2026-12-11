import os
from types import SimpleNamespace

import numpy as np
import pytest

from baselines import rotation_curve as rc


def test_curve_uses_every_offset_and_matches_the_full_mean():
    rng = np.random.default_rng(0)
    labels = np.array([0] * 20 + [1] * 10)
    scores = rng.normal(size=(30, 64)) + labels[:, None]
    aurocs = rc.curve(scores, labels)
    assert [len(aurocs[k]) for k in rc.COUNTS] == [64, 32, 16, 8, 4, 2, 1]
    from sklearn.metrics import roc_auc_score
    assert aurocs[64][0] == pytest.approx(roc_auc_score(labels, scores.mean(axis=1)))


def test_table_and_plot_from_saved_scores(tmp_path):
    pytest.importorskip('matplotlib')
    rng = np.random.default_rng(1)
    classes = list(rc.SHORT)
    for name in classes:
        labels = np.array([0] * 15 + [1] * 5)
        for subset in ('val', 'holdout'):
            np.savez(tmp_path / f'{name}_{subset}.npz', images=np.array([f'{i}.png' for i in range(20)]),
                     labels=labels, scores=rng.normal(size=(20, 64)) + labels[:, None])
    args = SimpleNamespace(output=str(tmp_path), classes=classes)
    rc.plot(args, rc.table(args))
    assert os.path.isfile(tmp_path / 'rotations.pdf')
    assert sum(1 for _ in open(tmp_path / 'rotations.csv')) == 1 + len(classes) * 2 * len(rc.COUNTS)
