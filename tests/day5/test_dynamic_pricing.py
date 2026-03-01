"""
Day 5 — Dynamic Spread-Aware Pricing Tests
Validates the spread-aware order pricing logic that replaces the fixed ±0.10 offset.
"""
import pytest


class TestDynamicPricing:
    """Test the C++ dynamic pricing logic (tested as pure math)."""

    def compute_order_price(self, bid, ask, direction):
        """Python mirror of the C++ dynamic pricing logic."""
        spread = ask - bid
        if spread < 0.01:
            spread = 0.10  # Fallback
        if direction == 1:  # BUY
            return ask - spread * 0.25
        else:  # SELL
            return bid + spread * 0.25

    def test_buy_normal_spread(self):
        """BUY: penetrate 25% into spread from ask."""
        bid, ask = 50000.0, 50001.0  # $1 spread
        price = self.compute_order_price(bid, ask, 1)
        assert price == pytest.approx(50000.75, abs=0.01)

    def test_sell_normal_spread(self):
        """SELL: penetrate 25% into spread from bid."""
        bid, ask = 50000.0, 50001.0
        price = self.compute_order_price(bid, ask, 2)
        assert price == pytest.approx(50000.25, abs=0.01)

    def test_tight_spread(self):
        """Tight spread ($0.10) → order price still within bid/ask."""
        bid, ask = 50000.0, 50000.10
        buy_price = self.compute_order_price(bid, ask, 1)
        sell_price = self.compute_order_price(bid, ask, 2)
        assert buy_price < ask
        assert buy_price > bid
        assert sell_price > bid
        assert sell_price < ask

    def test_wide_spread(self):
        """Wide spread ($5.0) → 25% penetration = $1.25 from edge."""
        bid, ask = 50000.0, 50005.0
        buy_price = self.compute_order_price(bid, ask, 1)
        sell_price = self.compute_order_price(bid, ask, 2)
        assert buy_price == pytest.approx(50003.75, abs=0.01)
        assert sell_price == pytest.approx(50001.25, abs=0.01)

    def test_zero_spread_fallback(self):
        """Zero spread → fallback to $0.10 spread."""
        bid, ask = 50000.0, 50000.0
        buy_price = self.compute_order_price(bid, ask, 1)
        sell_price = self.compute_order_price(bid, ask, 2)
        # Fallback spread = 0.10, so BUY = 50000 - 0.025 = 49999.975
        assert buy_price == pytest.approx(49999.975, abs=0.01)
        assert sell_price == pytest.approx(50000.025, abs=0.01)

    def test_negative_spread_fallback(self):
        """Inverted book → fallback to $0.10."""
        bid, ask = 50001.0, 50000.0  # Crossed book
        buy_price = self.compute_order_price(bid, ask, 1)
        assert buy_price == pytest.approx(49999.975, abs=0.01)

    def test_buy_price_always_below_ask(self):
        """BUY price must always be below or at ask."""
        for spread in [0.01, 0.1, 1.0, 5.0, 10.0]:
            bid = 50000.0
            ask = bid + spread
            price = self.compute_order_price(bid, ask, 1)
            assert price <= ask

    def test_sell_price_always_above_bid(self):
        """SELL price must always be above or at bid."""
        for spread in [0.01, 0.1, 1.0, 5.0, 10.0]:
            bid = 50000.0
            ask = bid + spread
            price = self.compute_order_price(bid, ask, 2)
            assert price >= bid

    def test_symmetric_penetration(self):
        """BUY and SELL should penetrate equally into the spread."""
        bid, ask = 50000.0, 50002.0  # $2 spread
        buy_price = self.compute_order_price(bid, ask, 1)
        sell_price = self.compute_order_price(bid, ask, 2)
        # Both should be 0.5 from their respective edge (25% of $2)
        buy_distance = ask - buy_price
        sell_distance = sell_price - bid
        assert buy_distance == pytest.approx(sell_distance, abs=0.01)

    def test_micro_spread(self):
        """$0.005 spread (below min) → fallback to $0.10."""
        bid, ask = 50000.0, 50000.005
        buy_price = self.compute_order_price(bid, ask, 1)
        # Spread < 0.01 → fallback spread = 0.10
        # BUY = 50000.005 - 0.10 * 0.25 = 50000.005 - 0.025 = 49999.98
        assert buy_price == pytest.approx(49999.98, abs=0.01)
