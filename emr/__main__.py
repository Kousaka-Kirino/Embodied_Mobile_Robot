"""``python -m emr`` 的入口：把参数交给 ``emr.cli.main``。"""
from __future__ import annotations

from emr.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
