"""Strategies may not reach the broker: no MetaTrader5, no broker/executor/gatekeeper imports."""
import ast
from pathlib import Path

STRATEGIES = Path(__file__).resolve().parents[1] / "python" / "msle" / "strategies"
BANNED = {"MetaTrader5", "importlib", "msle.broker", "msle.mock_mt5", "msle.executor", "msle.risk_gatekeeper"}


def violations(src: str, package: str = "msle.strategies") -> list[str]:
    bad = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:                                    # resolve relative imports
                parent = package.rsplit(".", node.level - 1)[0] if node.level > 1 else package
                base = f"{parent}.{base}" if base else parent
            names = [base] + [f"{base}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "__import__":
            names = ["__import__"]
        else:
            continue
        bad += [n for n in names if n == "__import__" or any(n == b or n.startswith(b + ".") for b in BANNED)]
    return bad


def test_no_strategy_imports_the_broker():
    files = list(STRATEGIES.rglob("*.py"))
    assert files
    found = {str(f.relative_to(STRATEGIES)): v for f in files if (v := violations(f.read_text()))}
    assert not found, f"strategies must not touch the broker: {found}"


def test_scanner_catches_each_form():
    assert violations("import MetaTrader5 as mt5")
    assert violations("from msle import executor")
    assert violations("from ..broker import TRADE_ACTION_DEAL")
    assert violations("from .. import mock_mt5")
    assert violations("__import__('MetaTrader5')")
    assert not violations("from msle.models import OrderIntent\nimport numpy as np")
