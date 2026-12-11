"""合成薄片与指标工具的基础测试。"""

import numpy as np
import pytest

from corevein.metrics import (
    max_abs_diff,
    seam_metrics,
    vein_ratio,
    MemorySampler,
)
from corevein.synthetic import generate_thin_section, generate_dataset


def test_synthetic_section_is_float64_hdr_with_veins():
    s = generate_thin_section(seed=1, height=128, width=256, n_veins=5,
                              target_ratio=0.35)
    assert s.image.shape == (128, 256)
    assert s.image.dtype == np.float64
    assert s.vein_mask.dtype == bool and s.vein_mask.shape == s.image.shape
    assert s.image.min() > 0
    assert s.image.max() > 5.0          # 高动态亮端
    assert 0.25 < s.vein_ratio < 0.48   # 目标占比搜索命中
    assert np.isfinite(s.image).all()


def test_synthetic_reproducible():
    a = generate_thin_section(seed=123, height=128, width=256, target_ratio=None)
    b = generate_thin_section(seed=123, height=128, width=256, target_ratio=None)
    assert np.array_equal(a.image, b.image)
    assert np.array_equal(a.vein_mask, b.vein_mask)


def test_dataset_varied_ratios():
    ds = generate_dataset(n=4, height=160, width=160)
    assert len(ds) == 4
    assert all(s.image.dtype == np.float64 for s in ds)
    ratios = [s.vein_ratio for s in ds]
    assert max(ratios) - min(ratios) > 0.05  # 不同种子给出不同脉占比


def test_vein_ratio_and_diff():
    p = np.full((4, 4), 0.2)
    p[0, :] = 0.9
    assert vein_ratio(p, 0.5) == 0.25
    assert max_abs_diff(p, p + 0.1) == pytest.approx(0.1)


def test_seam_metrics_detect_artificial_step():
    rng = np.random.default_rng(0)
    base = rng.normal(0.5, 0.02, size=(64, 64))
    smooth = np.clip(base, 0, 1)
    faulty = smooth.copy()
    faulty[32:, :] += 0.35  # 在水平块边 row=32 制造亮台阶
    m_smooth = seam_metrics(smooth, [32], [])
    m_fault = seam_metrics(faulty, [32], [])
    assert m_smooth["seam_ratio_p99"] < 3.0
    assert m_fault["seam_ratio_p99"] > m_smooth["seam_ratio_p99"] * 3
    assert m_fault["seam_max_grad"] > 0.3


def test_memory_sampler_records_peak():
    with MemorySampler(interval_s=0.001) as samp:
        buf = np.zeros(8_000_000, dtype=np.float64)  # 64 MB
        buf[0] = 1.0
        del buf
    assert samp.peak_mb > 50.0
