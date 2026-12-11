"""pytest 全局夹具/环境：保证单线程、可复现，并让仓库根目录在 sys.path 上。"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("COREVEIN_TORCH_THREADS", "1")

import torch  # noqa: E402

torch.set_num_threads(1)
