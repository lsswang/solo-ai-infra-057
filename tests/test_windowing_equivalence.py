"""准入一核心：滑窗几何、权重覆盖、与整图直推的逐像素等价、微批分组无关。"""

import numpy as np
import pytest
import torch

from corevein.model import VeinSegNet
from corevein.normalize import GlobalNormalizer, fit_normalizer
from corevein.synthetic import generate_thin_section
from corevein.windowing import (
    SlidingWindowInferencer,
    compute_starts,
    whole_image_predict,
)
from corevein.metrics import max_abs_diff, vein_ratio


@pytest.fixture(scope="module")
def tiny_section():
    return generate_thin_section(seed=42, height=96, width=160, n_veins=3,
                                 target_ratio=0.35)


@pytest.fixture(scope="module")
def normalizer(tiny_section):
    return fit_normalizer([tiny_section.image])


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(7)
    model = VeinSegNet(channels=8, blocks=3).double().eval()
    return model


def test_compute_starts_cover_and_align():
    starts = compute_starts(512, 128, 48)
    step = 128 - 48
    assert starts[0] == 0
    assert starts[-1] == 512 - 128  # 末块锚定边缘
    # 锚点单调、步长不超过 S
    assert all(0 <= s <= 512 - 128 for s in starts)
    assert all(b - a <= step for a, b in zip(starts, starts[1:]))
    # 全覆盖：相邻块区间相交/相接，首块起 0、末块止 L
    intervals = [(s, s + 128) for s in starts]
    assert intervals[0][0] == 0 and intervals[-1][1] == 512
    for (a0, b0), (a1, b1) in zip(intervals, intervals[1:]):
        assert a1 < b0  # 有重叠


def test_single_tile_when_image_smaller_than_tile(tiny_model, normalizer):
    img = np.random.default_rng(0).random((40, 60)).astype(np.float64) * 5
    inf = SlidingWindowInferencer(tiny_model, tile_size=48, overlap=12,
                                   micro_batch=1, normalizer=normalizer)
    res = inf.infer(img)
    assert res.plan.n_tiles == 2  # 高度单块(40)，宽度 60 -> 两个 48 块
    assert res.prediction.shape == (40, 60)
    assert np.isfinite(res.prediction).all()
    assert res.weight_sum.min() > 0


@pytest.mark.parametrize("tile,overlap,mb", [
    (48, 16, 1),
    (48, 16, 4),
    (64, 24, 2),
    (96, 32, 1),
    (96, 32, 4),
])
def test_tiled_matches_whole_direct(tiny_model, tiny_section, normalizer,
                                    tile, overlap, mb):
    inf = SlidingWindowInferencer(tiny_model, tile_size=tile, overlap=overlap,
                                  micro_batch=mb, normalizer=normalizer)
    res = inf.infer(tiny_section.image, micro_batch=mb)
    ref = whole_image_predict(tiny_model, tiny_section.image,
                              normalizer=normalizer)
    d = max_abs_diff(res.prediction, ref)
    # 感受野硬边距 + 归一化融合下，差异应只剩浮点舍入（实测 ~1e-15）。
    assert d < 1e-8, f"tile={tile} O={overlap} B={mb} maxdiff={d}"
    assert abs(vein_ratio(res.prediction) - vein_ratio(ref)) <= 1e-6
    assert res.weight_sum.min() > 0
    assert np.isfinite(res.prediction).all()


def test_microbatch_grouping_does_not_change_result(tiny_model, tiny_section,
                                                    normalizer):
    inf = SlidingWindowInferencer(tiny_model, tile_size=48, overlap=16,
                                  micro_batch=1, normalizer=normalizer)
    r1 = inf.infer(tiny_section.image, micro_batch=1)
    r4 = inf.infer(tiny_section.image, micro_batch=4)
    d = max_abs_diff(r1.prediction, r4.prediction)
    assert d < 1e-10, f"B1 vs B4 diff={d}"


def test_overlap_below_2r_rejected(tiny_model, tiny_section, normalizer):
    # tiny_model.blocks=3 -> R=3；overlap=2 < 6 时多块轴无法保证全覆盖。
    inf = SlidingWindowInferencer(tiny_model, tile_size=48, overlap=2,
                                  normalizer=normalizer)
    with pytest.raises(ValueError, match="2\\*R"):
        inf.build_plan(96, 160)


def test_global_normalizer_is_fixed_across_calls(tiny_section):
    n1 = fit_normalizer([tiny_section.image])
    n2 = fit_normalizer([tiny_section.image])
    assert n1.center == n2.center and n1.scale == n2.scale
    z = n1.transform_np(tiny_section.image)
    assert z.dtype == np.float64
    assert np.isfinite(z).all()


def test_infer_accepts_torch_tensor_and_returns_numpy(tiny_model, tiny_section):
    inf = SlidingWindowInferencer(tiny_model, tile_size=48, overlap=16)
    # 不传 normalizer：直接喂已归一化的 torch 张量
    z = GlobalNormalizer().transform_torch(
        torch.from_numpy(tiny_section.image))
    res = inf.infer(z)
    assert isinstance(res.prediction, np.ndarray)
    assert res.prediction.dtype == np.float64
