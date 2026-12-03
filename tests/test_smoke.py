"""tests/test_smoke.py — 把 smoke_test.py 的用例接入 pytest（H10）。

`smoke_test.py` 里的 `check(name, fn)` 只做**登记**，真正执行在 `run_checks()`。
这里把登记表展开成参数化用例：`pytest -k gaussian_merge`、`--lf` 等都能用。
"""
from __future__ import annotations

import pytest

import smoke_test

CASES = list(smoke_test.PENDING)
CASE_MAP = dict(CASES)


def test_cases_registered() -> None:
    assert len(CASES) >= 20, f"只登记了 {len(CASES)} 个用例，检查 smoke_test.py"


@pytest.mark.parametrize("name", [n for n, _ in CASES], ids=[n for n, _ in CASES])
def test_smoke_case(name: str) -> None:
    CASE_MAP[name]()
