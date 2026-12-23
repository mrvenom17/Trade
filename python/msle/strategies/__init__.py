"""Strategies: pure structural triggers that turn closed bars into OrderIntents.

Nothing in this package may import MetaTrader5 or msle.broker / executor / mock_mt5 /
risk_gatekeeper. tests/test_strategy_isolation.py fails the build if one does.
"""
