#!/usr/bin/env python3
"""仓库根入口：运行完整准入验收（等价 ``python run_acceptance.py``）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from corevein.acceptance import main

if __name__ == "__main__":
    raise SystemExit(main())
