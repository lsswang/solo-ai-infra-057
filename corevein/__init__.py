"""corevein —— 岩心薄片滑窗分块拼接 / 矿脉占比推算 / 取样封存台。

模块一览
--------
- ``synthetic``  : 高动态双精度合成岩心薄片网格（含矿脉真值）。
- ``normalize``  : 全片固定的稳健归一化（杜绝按块/按微批漂移）。
- ``model``      : 带 BatchNorm 的全卷积矿脉分割网 ``VeinSegNet`` 与权重存取。
- ``windowing``  : 无拼缝滑窗推算器（R 感受野硬边距 + 边感知羽化权重 + 归一化回拼，
                   支持单块/多块微批与逐条带流式回拼），以及整图直推参考。
- ``legacy``     : 旧代码复刻（train 态动态批统计 BN + 重叠区后写盖前写），用于实证断层。
- ``metrics``    : 最大像元差、接缝平滑度、矿脉占比、内存/计时仪表。
- ``station``    : 岩心实验室取样封存台（占比过线、封条锁、炉位、路由、只读凭证）。
- ``benchmark``  : 512x1024 float64 流式压测（520 MB / 4.5 s）与整图展开笨法对照。
- ``acceptance`` : 三处准入的一键验收，产出 ``artifacts/acceptance_report.json``。
"""

from .config import (
    MODEL_CODE,
    PROB_THRESHOLD,
    VEIN_THRESHOLD,
    MEM_BUDGET_MB,
    TIME_BUDGET_S,
    STRESS_HEIGHT,
    STRESS_WIDTH,
    DEFAULT_TILE,
    DEFAULT_OVERLAP,
    DEFAULT_MICRO_BATCH,
)
from .windowing import SlidingWindowInferencer, whole_image_predict, TilePlan
from .legacy import LegacyDirectStitcher
from .station import (
    SamplingStation,
    Borehole,
    Certificate,
    CoreView,
    Decision,
    CertificateImmutableError,
    StationError,
)

__version__ = "1.0.0"
__all__ = [
    "MODEL_CODE",
    "PROB_THRESHOLD",
    "VEIN_THRESHOLD",
    "MEM_BUDGET_MB",
    "TIME_BUDGET_S",
    "STRESS_HEIGHT",
    "STRESS_WIDTH",
    "DEFAULT_TILE",
    "DEFAULT_OVERLAP",
    "DEFAULT_MICRO_BATCH",
    "SlidingWindowInferencer",
    "whole_image_predict",
    "TilePlan",
    "LegacyDirectStitcher",
    "SamplingStation",
    "Borehole",
    "Certificate",
    "CoreView",
    "Decision",
    "CertificateImmutableError",
    "StationError",
    "__version__",
]
