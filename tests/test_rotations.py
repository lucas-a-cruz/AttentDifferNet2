"""Fixed test rotations of the image head: resized once, and made on the device."""

import glob
import os

import numpy as np
import pytest
import torch
from PIL import Image

from core import data
from core.data import TestDataset
from core.evaluation import image_head_scores
from core.model import SEDifferNet, nll_loss
from core.train_image import _train_epoch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(ROOT, 'dummy_dataset')
IMAGE = sorted(glob.glob(os.path.join(DATASET, 'dummy_class', 'test', '*', '*.png')))[-1]


@pytest.fixture(scope='module')
def image():
    return Image.open(IMAGE).convert('RGB')


def test_resizing_once_keeps_the_rotated_views(image):
    views = data._stack_views(image, 8, True, None)
    for i in range(8):
        assert torch.equal(views[i], data.rotation_transform(i * 45.0)(image))


def test_training_views_are_unchanged_by_resizing_once(image):
    dataset = data.TrainDataset(DATASET, 'dummy_class', n_views=4)
    torch.manual_seed(0)
    views, _ = dataset[0]
    original = Image.open(dataset.paths[0]).convert('RGB')
    torch.manual_seed(0)
    reference = torch.stack([dataset.transform(original) for _ in range(4)])
    assert torch.equal(views, reference)


def test_device_rotations_match_the_dataset_rotations(image):
    reference = data._stack_views(image, 64, True, None)
    rotated = data.rotated_views(data.eval_transform()(image)[None], 64)
    assert rotated.shape == reference.shape
    differing = ((rotated - reference).abs().amax(dim=1) > 1e-5).float().mean()
    assert differing < 1e-4


def test_image_scores_barely_change():
    torch.manual_seed(0)
    model = SEDifferNet().eval()
    reference = image_head_scores(model, TestDataset(DATASET, 'dummy_class', n_views=64), 'cpu')
    scores = image_head_scores(model, TestDataset(DATASET, 'dummy_class'), 'cpu')
    assert np.allclose(scores, reference, rtol=1e-3)


def test_training_step_without_backbone_gradients_is_unchanged():
    views = torch.randn(1, 4, 3, 448, 448)
    params = []
    for frozen in (False, True):
        torch.manual_seed(0)
        model = SEDifferNet().train()
        optimizer = torch.optim.Adam(model.nf.parameters(), lr=1e-3)
        if frozen:
            _train_epoch(model, optimizer, [(views, 0)], 'cpu', 'test')
        else:
            optimizer.zero_grad()
            z = model(views.view(-1, 3, 448, 448))
            nll_loss(z, model.nf.jacobian(run_forward=False)).backward()
            optimizer.step()
        params.append(torch.cat([p.detach().flatten() for p in model.nf.parameters()]))
    assert torch.allclose(params[0], params[1], atol=1e-6)
