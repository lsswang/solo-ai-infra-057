"""``python -m corevein`` 入口：默认运行三处准入验收。

子命令：
    python -m corevein acceptance   # 等价 python run_acceptance.py
    python -m corevein benchmark …  # 透传给 corevein.benchmark
    python -m corevein train …      # 透传给 corevein.train
"""

from __future__ import annotations

import sys


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("acceptance", "run"):
        from corevein.acceptance import main as acceptance_main
        return acceptance_main(args[1:])
    if args[0] == "benchmark":
        from corevein.benchmark import main as bench_main
        return bench_main(args[1:])
    if args[0] == "train":
        from corevein.train import main as train_main
        return train_main(args[1:])
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
