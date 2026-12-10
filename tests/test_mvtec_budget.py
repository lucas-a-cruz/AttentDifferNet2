from types import SimpleNamespace

import pytest

from baselines.common import count_images, mvtec_epochs

TRAIN_IMAGES = {'glass-insulator': 1104, 'lightning-rod-suspension': 462,
                'polymer-insulator-upper-shackle': 935, 'vari-grip': 477, 'yoke-suspension': 4834}


def test_epochs_keep_the_images_seen_on_mvtec():
    rdpp = {k: mvtec_epochs(200, n) for k, n in TRAIN_IMAGES.items()}
    cflow = {k: mvtec_epochs(50, n) for k, n in TRAIN_IMAGES.items()}

    assert list(rdpp.values()) == [44, 105, 52, 101, 10]
    assert list(cflow.values()) == [11, 26, 13, 25, 3]
    assert mvtec_epochs(200, 100) == 200
    assert mvtec_epochs(1, 5000) == 1


def test_count_images_ignores_other_files(tmp_path):
    for name in ('a.png', 'b.JPG', 'notes.txt'):
        (tmp_path / name).write_bytes(b'')
    assert count_images(tmp_path) == 2


def test_rdpp_schedule_scales_epochs_and_evaluation():
    rdpp = pytest.importorskip('baselines.run_rdpp')
    args = SimpleNamespace(epochs=200, eval_interval=5, mvtec_budget=True)

    assert rdpp.schedule(args, 4834) == (10, 1)
    assert rdpp.schedule(args, 462) == (105, 3)
    assert rdpp.schedule(SimpleNamespace(**dict(vars(args), mvtec_budget=False)), 4834) == (200, 5)


def test_training_subset_links_a_reproducible_sample(tmp_path):
    anomalib = pytest.importorskip('baselines.run_anomalib')
    train = tmp_path / 'class' / 'train' / 'good'
    train.mkdir(parents=True)
    for i in range(20):
        (train / f'{i:02d}.png').write_bytes(bytes([i]))
    class_dir, work = str(tmp_path / 'class'), str(tmp_path / 'work')

    assert anomalib.training_subset(class_dir, work, None, 42) == 'train/good'
    assert anomalib.training_subset(class_dir, work, 20, 42) == 'train/good'
    subset = anomalib.training_subset(class_dir, work, 5, 42)
    first = sorted(p.name for p in (tmp_path / 'work' / 'train_subset_5').iterdir())
    again = anomalib.training_subset(class_dir, work, 5, 42)
    second = sorted(p.name for p in (tmp_path / 'work' / 'train_subset_5').iterdir())

    assert subset == again and len(first) == 5 and first == second
    assert all((tmp_path / 'work' / 'train_subset_5' / n).read_bytes() == bytes([int(n[:2])])
               for n in first)


def test_anomalib_schedule_only_rescales_epoch_based_models(tmp_path):
    anomalib = pytest.importorskip('baselines.run_anomalib')
    train = tmp_path / 'train' / 'good'
    train.mkdir(parents=True)
    for i in range(968):
        (train / f'{i}.png').write_bytes(b'')
    args = SimpleNamespace(max_epochs=None, mvtec_budget=True)

    assert anomalib.training_schedule(args, 'cflow', str(tmp_path))['max_epochs'] == 13
    assert anomalib.training_schedule(args, 'patchcore', str(tmp_path)) == {'max_epochs': 1}
    assert anomalib.training_schedule(args, 'efficient_ad', str(tmp_path)) == anomalib.MODELS['efficient_ad'][1]
    assert anomalib.training_schedule(SimpleNamespace(max_epochs=7, mvtec_budget=True), 'cflow',
                                      str(tmp_path)) == {'max_epochs': 7}
