"""
Telegram message formatting for trading signals.

`format_signal_message` is side-effect free so it can be unit tested without
a Telegram token or a running orchestrator.
"""

from __future__ import annotations


def format_signal_message(signal, prediction) -> str:
    """Format a TradeSignal + Prediction as an HTML Telegram message."""
    action = signal.action.value.upper()
    if action in ("BUY", "LONG"):
        header = "🟢 ENTRY LONG"
    elif action in ("SELL", "SHORT"):
        header = "🔴 ENTRY SHORT"
    else:
        header = f"⚪ {action}"

    probs = prediction.direction_probs or {}
    orig_conf = probs.get(prediction.direction, prediction.confidence)

    lines = [
        f"<b>{header}</b> — <b>{signal.symbol}</b>",
        f"Market: {signal.market.value}",
        f"Confidence: {signal.confidence:.1%} ({prediction.direction})",
        f"Expected move: {abs(prediction.magnitude):.3%}",
        f"Entry: {signal.entry_price if signal.entry_price is not None else '-'}",
        f"Stop loss: {signal.stop_loss_price if signal.stop_loss_price is not None else '-'}",
    ]
    if signal.take_profit_prices:
        tps = ", ".join(
            f"{tp:.4f}" if isinstance(tp, (int, float)) else str(tp)
            for tp in signal.take_profit_prices
        )
        lines.append(f"Take profit: {tps}")
    if signal.leverage and signal.leverage > 1:
        lines.append(f"Leverage: {signal.leverage:.0f}x")
    if probs:
        lines.append(
            "P(Long/Short/Neutral): "
            + " / ".join(f"{v:.2f}" for v in [
                probs.get("Long", 0.0), probs.get("Short", 0.0),
                probs.get("Neutral", 0.0),
            ])
        )
    lines.append(f"Time: {signal.timestamp}")
    lines.append("")
    lines.append("<i>Sinyal riset — bukan saran investasi.</i>")
    return "\n".join(lines)
