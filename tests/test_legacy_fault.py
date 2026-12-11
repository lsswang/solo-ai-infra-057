"""实证旧微批直拼的接缝断层，并证明新方案把同一类故障根除。"""

import numpy as np
import pytest
import torch

from corevein.legacy import LegacyDirectStitcher, UnnormalizedWeightStitcher
from corevein.metrics import max_abs_diff, seam_jump_residual
from corevein.model import VeinSegNet
from corevein.normalize import fit_normalizer
from corevein.synthetic import generate_thin_section
from corevein.windowing import SlidingWindowInferencer, whole_image_predict


@pytest.fixture(scope="module")
def setup():
    sec = generate_thin_section(seed=42, height=96, width=160, n_veins=3,
                                target_ratio=0.35)
    norm = fit_normalizer([sec.image])
    torch.manual_seed(7)
    model = VeinSegNet(channels=8, blocks=3).double().eval()
    ref = whole_image_predict(model, sec.image, normalizer=norm)
    return sec, norm, model, ref


def test_new_engine_has_zero_seam_jump_residual(setup):
    sec, norm, model, ref = setup
    inf = SlidingWindowInferencer(model, tile_size=48, overlap=16,
                                  micro_batch=4, normalizer=norm)
    res = inf.infer(sec.image, micro_batch=4)
    jr = seam_jump_residual(res.prediction, ref,
                            res.plan.internal_boundaries_h,
                            res.plan.internal_boundaries_w)
    assert jr["jump_residual_max"] < 1e-8
    assert max_abs_diff(res.prediction, ref) < 1e-8


def test_legacy_train_bn_lastwrite_exhibits_seam_faults(setup):
    sec, norm, model, ref = setup
    maps = {}
    jrs = {}
    for b in (1, 4):
        old = LegacyDirectStitcher(model, tile_size=48, overlap=16,
                                   micro_batch=b, normalizer=norm, clone_model=True)
        res = old.infer(sec.image, micro_batch=b)
        maps[b] = res.prediction
        jrs[b] = seam_jump_residual(res.prediction, ref,
                                     res.boundaries_h, res.boundaries_w)
        # 旧法在块边制造显著人为台阶，且整图级与直推严重背离
        assert jrs[b]["jump_residual_max"] > 0.05
        assert max_abs_diff(res.prediction, ref) > 0.1
        assert res.bn_train_mode is True

    # 微批 1 -> 4 改变动态批统计，旧拼图随之改变（任务描述的核心现象）
    assert max_abs_diff(maps[1], maps[4]) > 0.05
    # 旧法断层强度比新方案高两个数量级以上
    new = SlidingWindowInferencer(model, tile_size=48, overlap=16,
                                  micro_batch=4, normalizer=norm).infer(sec.image)
    jr_new = seam_jump_residual(new.prediction, ref,
                                new.plan.internal_boundaries_h,
                                new.plan.internal_boundaries_w)
    assert jrs[4]["jump_residual_max"] > 100 * jr_new["jump_residual_max"] + 1e-6


def test_legacy_does_not_mutate_reference_model_stats(setup):
    _sec, norm, model, _ref = setup
    bn = next(m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
    before = bn.running_mean.clone()
    old = LegacyDirectStitcher(model, tile_size=48, overlap=16, micro_batch=1,
                               normalizer=norm, clone_model=True)
    old.infer(_sec.image)
    # 克隆体在 train 态更新自己的 running stats，参照模型保持 eval 冻结
    assert torch.allclose(bn.running_mean, before)
    assert model.training is False


def test_unnormalized_weight_creates_bright_bands(setup):
    sec, norm, model, ref = setup
    bad = UnnormalizedWeightStitcher(model, tile_size=48, overlap=12,
                                     micro_batch=4, normalizer=norm,
                                     clone_model=True, radius=3, feather=8)
    res = bad.infer(sec.image, micro_batch=4)
    new = SlidingWindowInferencer(model, tile_size=48, overlap=12,
                                  micro_batch=4, normalizer=norm).infer(sec.image)
    # 未除以权重和的回拼与正确归一化融合显著背离（边带亮度错层）
    assert max_abs_diff(res.prediction, new.prediction) > 0.05
    # 且与整图直推在接缝线上的跳变残差明显大于新方案
    jr_bad = seam_jump_residual(res.prediction, ref,
                                res.boundaries_h, res.boundaries_w)
    jr_new = seam_jump_residual(new.prediction, ref,
                                new.plan.internal_boundaries_h,
                                new.plan.internal_boundaries_w)
    assert jr_bad["jump_residual_max"] > 10 * jr_new["jump_residual_max"] + 1e-6
