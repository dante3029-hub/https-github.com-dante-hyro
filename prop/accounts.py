"""
prop/accounts.py -- account rule profiles and sizing modes for the risk governor.

Every number a prop firm can bust you on lives here, in one place, so the governor never hard-codes
a rule. Profiles marked VERIFY carry values that have NOT been confirmed from the firm's own rules
page or dashboard; the governor refuses to run a VERIFY profile in live mode until the flag is
cleared (see governor.Governor.__init__).

Sources for Hyro 2-step (from Dante's account notes, Aug 2026): 10% static max loss, 5% daily
loss measured from the day's starting equity ("swing"), +10% target phase 1 / +5% phase 2,
min 5 trading days, 40% single-day consistency rule. Max 3% risk per trade and a stop loss within
240 s come from the old bot's compliance config; Hyro also states limit, market and conditional
orders are allowed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional


@dataclass(frozen=True)
class AccountRules:
    """Rules the firm enforces. Percentages are fractions (0.05 = 5%)."""
    name: str
    initial_balance: float
    profit_target: Optional[float]          # None = no target (funded / own money)
    max_loss: float                         # total loss limit
    max_loss_type: str = "static"           # "static" (from initial) or "trailing" (from peak equity)
    trailing_locks_at_initial: bool = True  # trailing floor stops rising once it reaches initial
    daily_loss: Optional[float] = None      # None = no daily limit
    daily_loss_of: str = "initial"          # daily limit measured as % of "initial" or "day_start"
    daily_basis: str = "day_start"          # floor anchored at "day_start" equity, or "day_high"
                                            # (max of start and intraday high: the strict reading)
    day_reset_utc_hour: int = 0
    max_risk_per_trade: Optional[float] = None   # max loss at stop for one position, of equity
    stop_required_within_s: Optional[int] = None
    min_trading_days: int = 0
    consistency: Optional[float] = None     # best day's profit must be <= this share of total profit
    verify: bool = False                    # True = numbers not confirmed; blocks live trading

    def __post_init__(self):
        if self.initial_balance <= 0:
            raise ValueError("initial_balance must be > 0")
        if not 0 < self.max_loss < 1:
            raise ValueError("max_loss must be a fraction in (0, 1)")
        if self.daily_loss is not None and not 0 < self.daily_loss < 1:
            raise ValueError("daily_loss must be a fraction in (0, 1)")
        if self.max_loss_type not in ("static", "trailing"):
            raise ValueError("max_loss_type must be 'static' or 'trailing'")
        if self.daily_loss_of not in ("initial", "day_start"):
            raise ValueError("daily_loss_of must be 'initial' or 'day_start'")
        if self.daily_basis not in ("day_start", "day_high"):
            raise ValueError("daily_basis must be 'day_start' or 'day_high'")
        if self.consistency is not None and not 0 < self.consistency <= 1:
            raise ValueError("consistency must be a fraction in (0, 1]")


@dataclass(frozen=True)
class SizingMode:
    """How hard the bot pushes inside the rules. Buffers are shares of each limit."""
    name: str
    target_vol: float                  # annualised portfolio volatility the signals are scaled to
    daily_guard: float = 0.80          # flatten + lock the day at 80% of the daily limit used
    dd_guard: float = 0.85             # flatten + halt at 85% of the max-loss room used
    dd_scaling: bool = True            # exposure shrinks in proportion to max-loss room left
    dd_scaling_floor: float = 0.25     # never scale below 25% while trading is allowed
    near_target_from: float = 0.80     # from 80% of the target ...
    near_target_mult: float = 0.50     # ... run at half size
    stop_slippage: float = 1.5         # assume a stop fills 1.5x further away (gaps, wicks, fees)
    max_gross_leverage: float = 5.0    # hard ceiling on notional / equity, whatever vol says
    min_day_trade: bool = True         # after the target, place one tiny trade a day until min days


# ---------------------------------------------------------------------------- profiles
HYRO_2STEP_P1 = AccountRules(
    name="hyro_2step_p1", initial_balance=200_000.0, profit_target=0.10,
    max_loss=0.10, max_loss_type="static",
    daily_loss=0.05, daily_loss_of="initial", daily_basis="day_start",
    max_risk_per_trade=0.03, stop_required_within_s=240,
    min_trading_days=5, consistency=0.40,
)
HYRO_2STEP_P2 = replace(HYRO_2STEP_P1, name="hyro_2step_p2", profit_target=0.05)

# Hyro Instant: funded from day one. The values below copy the 2-step funded rules as a SAFE
# placeholder (no target, static 10%, daily 5%). VERIFY against the Hyro Instant dashboard before
# going live -- instant accounts at most firms have tighter limits and sometimes trailing drawdown.
HYRO_INSTANT = AccountRules(
    name="hyro_instant", initial_balance=10_000.0, profit_target=None,
    max_loss=0.10, max_loss_type="static",
    daily_loss=0.05, daily_loss_of="initial", daily_basis="day_start",
    max_risk_per_trade=0.03, stop_required_within_s=240,
    min_trading_days=0, consistency=0.40, verify=True,
)

# Own money: no firm, so the limits are OURS. A 25% total stop and 6% daily stop are circuit
# breakers that halt the bot for a human to look, not targets.
OWN_HYPERLIQUID = AccountRules(
    name="own_hyperliquid", initial_balance=2_500.0, profit_target=None,
    max_loss=0.25, max_loss_type="trailing", trailing_locks_at_initial=False,
    daily_loss=0.06, daily_loss_of="day_start", daily_basis="day_start",
)
OWN_BYBIT = replace(OWN_HYPERLIQUID, name="own_bybit")

PROFILES = {p.name: p for p in (HYRO_2STEP_P1, HYRO_2STEP_P2, HYRO_INSTANT, OWN_HYPERLIQUID, OWN_BYBIT)}

# ---------------------------------------------------------------------------- modes
# EVAL: 20% vol, chosen from prop/sim_eval.py (planning returns, Hyro 2-step P1, 5,000 paths):
#   safe @ 20%: pass 66%, firm breach 0%, guard stop 9%, median 97 days, fastest 10% in 26 days.
#   Above ~20% the 4-sigma daily cap binds, so more leverage adds bot halts, not speed.
#   extreme (no daily cap) @ 60%: pass 34%, firm breach 30%, median 24 days.
EVAL = SizingMode(name="eval", target_vol=0.20)
FUNDED = SizingMode(name="funded", target_vol=0.08, near_target_from=1.01)   # no target cut
OWN = SizingMode(name="own", target_vol=0.20, near_target_from=1.01, max_gross_leverage=3.0)

MODES = {m.name: m for m in (EVAL, FUNDED, OWN)}
