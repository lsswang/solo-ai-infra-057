#!/usr/bin/env python3
"""一键验收入口：``python run_acceptance.py``。

等价于 ``python -m corevein.acceptance``，会生成
``artifacts/acceptance_report.json`` 与全部证据文件。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from corevein.acceptance import main

if __name__ == "__main__":
    raise SystemExit(main())
