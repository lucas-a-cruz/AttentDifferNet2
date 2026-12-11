import numpy as np
import pytest
import torch
import torchvision

import config as c
from core import pixel_head as ph


@pytest.fixture
def untrained_wide_resnet(monkeypatch):
    original = torchvision.models.wide_resnet50_2
    monkeypatch.setattr(torchvision.models, 'wide_resnet50_2', lambda weights=None: original(weights=None))


def test_wide_resnet_levels_on_the_pixel_grid(untrained_wide_resnet):
    extractor = ph.build_extractor('wide_resnet50', None, out_size=24).eval()
    feats = extractor(torch.randn(1, 3, 96, 96))
    assert [tuple(f.shape) for f in feats] == [(1, ch, 24, 24) for ch in ph.BACKBONE_CHANNELS['wide_resnet50']]
    padded = ph.build_extractor('wide_resnet50', None, out_size=24, pad=16).eval()
    assert [tuple(f.shape) for f in padded(torch.randn(1, 3, 96, 96))] == [tuple(f.shape) for f in feats]


def test_flow_and_checkpoint_keep_the_backbone(tmp_path, untrained_wide_resnet):
    flow = ph.PixelFlow('02', 8, 2, 16, 0.5, backbone='wide_resnet50')
    assert [block.blocks[0].c_split * 2 for block in flow.flows] == [256, 1024]
    path = str(tmp_path / 'pixel_head.pt')
    ph.save_pixel_head(path, flow, dict(levels=[0, 2], cond_dim=8, n_blocks=2, hidden=16,
                                        backbone='wide_resnet50'))
    head, _ = ph.load_pixel_head(path, None, 'cpu')
    assert head.flow.backbone == 'wide_resnet50' and head.recipe['backbone'] == 'wide_resnet50'
    assert isinstance(head.extractor, ph.WideResNetExtractor)


def test_alexnet_checkpoints_without_backbone_still_load():
    flow = ph.build_flow(dict(levels=[0, 1, 2], cond_dim=8, n_blocks=2, hidden=16))
    assert flow.backbone == 'alexnet'
    assert [f.blocks[0].c_split * 2 for f in flow.flows] == list(ph.LEVEL_CHANNELS)


def test_cflow_original_divides_by_the_backbone_channels():
    nll = np.full((1, 2, 4, 4), 512.0, dtype=np.float32)
    recipe = dict(c.PIXEL_INFERENCE_DEFAULTS, score_mode='cflow_original', levels='02')
    wide = ph.Cohort.from_cache([nll[0]], dict(recipe, backbone='wide_resnet50'), [0, 2])
    alex = ph.Cohort.from_cache([nll[0]], recipe, [0, 2])
    assert wide.level_max == pytest.approx([-2.0, -0.5])
    assert alex.level_max == pytest.approx([-8.0, -2.0])


def test_backbone_recipes_resolve():
    from core.recipes import resolve_recipe
    recipe = resolve_recipe(c.dataset_path, 'vari-grip', 'train_wrn50_fn012')
    assert recipe['training']['backbone'] == 'wide_resnet50'
    assert 'backbone' not in resolve_recipe(c.dataset_path, 'vari-grip', 'train_fn012')['training']


def test_pixel_head_trains_and_reloads_on_wide_resnet(tmp_path, untrained_wide_resnet):
    import os
    from core.evaluation import cache_nll
    from core.recipes import resolve_recipe
    from core.tracking import Tracker
    from core.train_pixel import train_pixel_head
    from core import data

    dataset = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dummy_dataset')
    recipe = resolve_recipe(dataset, 'dummy_class')
    recipe['training'].update(backbone='wide_resnet50', feat_norm_levels='012')
    recipe['inference'].update(score_mode='cflow_original', levels='02')
    recipe['level_ablation'] = False
    path, metrics, _ = train_pixel_head(None, 'unused.pt', recipe, dataset, str(tmp_path), 'cpu',
                                        Tracker(False, 'test'), epochs=1)
    assert 0.0 <= metrics['pixel_auroc'] <= 1.0
    head, ckpt = ph.load_pixel_head(path, None, 'cpu')
    assert ckpt['cflow_hparams']['backbone'] == 'wide_resnet50'
    assert head.recipe['backbone'] == 'wide_resnet50' and len(head.feat_stats) == 3
    nll = cache_nll(head, data.TestDataset(dataset, 'dummy_class'))
    assert nll.shape[1:] == (3, c.pixel_out_size, c.pixel_out_size) and np.isfinite(nll).all()
