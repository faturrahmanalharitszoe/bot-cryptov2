"""Tests for Telegram signal formatting (no network, no token)."""

from datetime import datetime

from models.predictor import Prediction
from signals.formatting import format_signal_message
from signals.generator import MarketType, SignalAction, TradeSignal


def _signal(**overrides) -> TradeSignal:
    base = dict(
        symbol="BTC/USDT",
        timestamp=datetime(2026, 12, 1, 12, 0),
        action=SignalAction.LONG,
        market=MarketType.FUTURES,
        direction="Long",
        confidence=0.72,
        magnitude=0.004,
        strength=0.7,
        leverage=2.0,
        entry_price=60000.0,
        stop_loss_price=59820.0,
        take_profit_prices=[60180.0, 60300.0, 60480.0],
    )
    base.update(overrides)
    return TradeSignal(**base)


def _prediction() -> Prediction:
    return Prediction(
        direction="Long",
        direction_idx=0,
        direction_probs={"Long": 0.72, "Short": 0.10, "Neutral": 0.18},
        magnitude=0.004,
        confidence=0.5,
        timestamp=datetime(2026, 12, 1, 12, 0),
        symbol="BTC/USDT",
    )


def test_message_contains_core_fields():
    msg = format_signal_message(_signal(), _prediction())
    assert "BTC/USDT" in msg
    assert "ENTRY LONG" in msg
    assert "72.0%" in msg
    assert "60000.0" in msg
    assert "59820.0" in msg
    assert "P(Long/Short/Neutral)" in msg
    print(msg)


def test_short_and_close_actions():
    short = format_signal_message(
        _signal(action=SignalAction.SHORT, direction="Short"),
        Prediction(direction="Short", direction_idx=1,
                   direction_probs={"Long": 0.1, "Short": 0.8, "Neutral": 0.1},
                   magnitude=0.003, confidence=0.8),
    )
    assert "ENTRY SHORT" in short

    close = format_signal_message(
        _signal(action=SignalAction.CLOSE), _prediction())
    assert "CLOSE" in close
