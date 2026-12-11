#!/usr/bin/env python3
"""训练脚本入口：等价于 ``python -m corevein.train``。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from corevein.train import main

if __name__ == "__main__":
    raise SystemExit(main())
