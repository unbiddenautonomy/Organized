"""This book's own cost formula: statutory charges plus modelled slippage.

The statutory rates are the host live configuration's, shared by the whole
service, so this pipeline charges the same taxes as the others. The structure is
deliberately this package's own, per docs/ADDING_A_PIPELINE.md: a short straddle
here carries 5 lots and one round trip of slippage, which the established
pipeline's single-lot formula does not model.

Brokerage is zero. Premiums are per unit of quantity; quantity is lots x lot
size, counted once for the combined straddle (both legs are summed into one
premium before it reaches here).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

RATE_KEYS = (
    "stt_sell_premium_rate",
    "nse_options_transaction_rate",
    "sebi_turnover_rate",
    "stamp_buy_premium_rate",
    "gst_rate",
)


@dataclass(frozen=True, slots=True)
class Rates:
    """The statutory rates this book charges, read once from the host config."""

    stt_sell_premium: float
    nse_options_transaction: float
    sebi_turnover: float
    stamp_buy_premium: float
    gst: float
    slippage_premium_points: float

    @classmethod
    def from_config(cls, config: dict[str, Any], slippage_premium_points: float = 2.0) -> "Rates":
        missing = [key for key in RATE_KEYS if key not in config]
        if missing:
            raise KeyError(
                "host live configuration is missing cost rates: " + ", ".join(missing)
            )
        return cls(
            stt_sell_premium=float(config["stt_sell_premium_rate"]),
            nse_options_transaction=float(config["nse_options_transaction_rate"]),
            sebi_turnover=float(config["sebi_turnover_rate"]),
            stamp_buy_premium=float(config["stamp_buy_premium_rate"]),
            gst=float(config["gst_rate"]),
            slippage_premium_points=float(slippage_premium_points),
        )


def round_trip_costs(
    entry_premium: float, exit_premium: float, quantity: int, rates: Rates
) -> dict[str, float]:
    """Full round-trip cost of one short straddle, in rupees.

    ``entry_premium`` is the combined call+put premium sold, ``exit_premium`` the
    combined premium bought back. Slippage is charged once, as a fixed number of
    combined premium points on the position's quantity.
    """
    sell_turnover = max(float(entry_premium), 0.0) * quantity
    buy_turnover = max(float(exit_premium), 0.0) * quantity
    total_turnover = sell_turnover + buy_turnover
    brokerage = 0.0
    stt = sell_turnover * rates.stt_sell_premium
    exchange = total_turnover * rates.nse_options_transaction
    sebi = total_turnover * rates.sebi_turnover
    stamp = buy_turnover * rates.stamp_buy_premium
    gst = rates.gst * (exchange + sebi)
    slippage = rates.slippage_premium_points * quantity
    total = brokerage + stt + exchange + sebi + stamp + gst + slippage
    return {
        "brokerage": brokerage,
        "stt": stt,
        "nse_transaction_charges": exchange,
        "sebi_charges": sebi,
        "stamp_duty": stamp,
        "gst": gst,
        "slippage": slippage,
        "estimated_total": total,
        "assumed_exit_premium": float(exit_premium),
        "quantity": int(quantity),
    }


def net_pnl(entry_premium: float, exit_premium: float, quantity: int, rates: Rates) -> float:
    """Short-straddle P&L after the full modelled round trip."""
    gross = (float(entry_premium) - float(exit_premium)) * quantity
    return gross - round_trip_costs(entry_premium, exit_premium, quantity, rates)["estimated_total"]


def gross_pnl(entry_premium: float, exit_premium: float, quantity: int) -> float:
    """Short-straddle P&L before any cost."""
    return (float(entry_premium) - float(exit_premium)) * quantity
