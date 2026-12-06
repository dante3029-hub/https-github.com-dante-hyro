"""
prop/governor.py -- the risk governor every order must pass through.

WHAT IT GUARANTEES (given correct equity data and stops that fill within `stop_slippage` x their
distance):
  1. The open risk of ALL positions stopping out together, with slippage, can never take equity
     below the daily-loss guard or the max-loss guard. So no single bad day or crash can breach a
     firm limit; the guard levels sit inside the limits (80% / 85% of the room by default).
  2. If equity touches a guard anyway (gap, outage, bad fill) the governor orders a full flatten:
     daily guard -> locked until the next reset; max-loss guard -> halted until a human clears it.
  3. Exposure shrinks as max-loss room is used up (drawdown-scaled sizing), and near the profit
     target the bot halves size and refuses risk that could give back more than half the target.
  4. No position without a stop; no single position risks more than the firm's per-trade cap.
  5. At the target it flattens and stops -- unless minimum trading days or the consistency rule
     are not yet met, in which case it keeps trading at the near-target size (consistency) or
     places one minimum trade per day (trading days).

WHAT IT CANNOT DO: protect against an exchange that doesn't honour stops, or equity numbers that
are wrong. Bad or missing equity => no new risk (can_open False) and the caller should alert.

All money in account currency (USDT). All times are timezone-aware UTC datetimes.
"""
from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from .accounts import AccountRules, SizingMode

log = logging.getLogger("prop.governor")

ACTIVE, DAY_LOCKED, HALTED, PASSED, TARGET_HOLD = "active", "day_locked", "halted", "passed", "target_hold"


@dataclass
class GovernorState:
    initial: float
    peak_equity: float
    day_key: str = ""
    day_start_equity: float = 0.0
    day_high_equity: float = 0.0
    last_equity: float = 0.0
    trading_days: List[str] = field(default_factory=list)
    day_pnl: Dict[str, float] = field(default_factory=dict)
    status: str = ACTIVE
    halt_reason: str = ""
    min_trade_day: str = ""          # last day a day-count trade was allowed
    updated: str = ""


@dataclass(frozen=True)
class Decision:
    flatten: bool          # close everything now
    can_open: bool         # new risk allowed
    multiplier: float      # scale on the strategy's target exposure (0..1)
    status: str
    reason: str
    risk_budget: float     # $ of new stop-risk (slippage-adjusted) allowed right now, before open risk
    day_count_only: bool = False   # only a minimum-size trade to log a trading day


class Governor:
    def __init__(self, rules: AccountRules, mode: SizingMode, state_path: Optional[str] = None,
                 live: bool = False):
        if live and rules.verify:
            raise RuntimeError(f"profile {rules.name} has unverified rules (verify=True); "
                               "confirm them on the firm's dashboard and clear the flag before live trading")
        self.rules, self.mode, self.state_path = rules, mode, state_path
        self.state = self._load() if state_path and os.path.exists(state_path) else \
            GovernorState(initial=rules.initial_balance, peak_equity=rules.initial_balance)
        if abs(self.state.initial - rules.initial_balance) > 1e-6:
            raise RuntimeError(f"state file initial {self.state.initial} != profile {rules.initial_balance}")

    # ------------------------------------------------------------------ persistence
    def _load(self) -> GovernorState:
        try:
            with open(self.state_path) as f:
                raw = json.load(f)
            st = GovernorState(**raw)
        except (OSError, ValueError, TypeError) as e:
            # A corrupt state file must NOT silently reset the drawdown history: refuse to start.
            raise RuntimeError(f"cannot read governor state {self.state_path}: {e}") from e
        log.info("governor state loaded: status=%s peak=%.2f day=%s", st.status, st.peak_equity, st.day_key)
        return st

    def save(self) -> None:
        if not self.state_path:
            return
        d = os.path.dirname(os.path.abspath(self.state_path))
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".gov_", suffix=".json")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(asdict(self.state), f, indent=1, sort_keys=True)
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp, self.state_path)          # atomic: never a half-written state file
        except Exception:
            try: os.unlink(tmp)
            except OSError: pass
            raise

    # ------------------------------------------------------------------ levels
    def day_key(self, ts: datetime) -> str:
        if ts.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware UTC")
        return (ts.astimezone(timezone.utc) - timedelta(hours=self.rules.day_reset_utc_hour)).strftime("%Y-%m-%d")

    def max_loss_floor(self) -> float:
        r, s = self.rules, self.state
        if r.max_loss_type == "static":
            return s.initial * (1 - r.max_loss)
        floor = s.peak_equity * (1 - r.max_loss)
        if r.trailing_locks_at_initial:
            floor = min(floor, s.initial)
        return floor

    def max_loss_room_total(self) -> float:
        """Full distance from the reference equity to the floor (what dd_guard is a share of)."""
        r, s = self.rules, self.state
        ref = s.initial if r.max_loss_type == "static" else max(s.peak_equity, s.initial)
        return max(ref - self.max_loss_floor(), 1e-9)

    def max_loss_guard(self) -> float:
        return self.max_loss_floor() + (1 - self.mode.dd_guard) * self.max_loss_room_total()

    def daily_levels(self):
        """(floor, guard) for today, or (None, None) without a daily limit."""
        r, s = self.rules, self.state
        if r.daily_loss is None:
            return None, None
        limit = r.daily_loss * (s.initial if r.daily_loss_of == "initial" else s.day_start_equity)
        basis = s.day_start_equity if r.daily_basis == "day_start" else max(s.day_start_equity, s.day_high_equity)
        return basis - limit, basis - self.mode.daily_guard * limit

    def target_equity(self) -> Optional[float]:
        t = self.rules.profit_target
        return None if t is None else self.state.initial * (1 + t)

    def consistency_ok(self, equity: float) -> bool:
        c = self.rules.consistency
        if c is None:
            return True
        total = equity - self.state.initial
        if total <= 0:
            return False
        best = max([v for v in self.state.day_pnl.values() if v > 0], default=0.0)
        return best <= c * total + 1e-9

    # ------------------------------------------------------------------ main update
    def update(self, equity: float, ts: datetime) -> Decision:
        """Call on every equity reading (at least every bar, ideally every few seconds)."""
        s, r, m = self.state, self.rules, self.mode
        if not (isinstance(equity, (int, float)) and math.isfinite(equity) and equity > 0):
            log.error("invalid equity reading %r: no new risk", equity)
            return Decision(False, False, 0.0, s.status, "invalid equity data", 0.0)

        key = self.day_key(ts)
        if key != s.day_key:                                    # daily reset
            if s.day_key:
                log.info("day roll %s -> %s, start equity %.2f", s.day_key, key, equity)
            s.day_key, s.day_start_equity, s.day_high_equity = key, equity, equity
            if s.status == DAY_LOCKED:
                s.status, s.halt_reason = ACTIVE, ""
        s.day_high_equity = max(s.day_high_equity, equity)
        s.peak_equity = max(s.peak_equity, equity)
        s.last_equity = equity
        s.day_pnl[key] = equity - s.day_start_equity
        s.updated = ts.astimezone(timezone.utc).isoformat()

        def done(flatten, can_open, mult, reason, budget=0.0, day_count_only=False):
            self.save()
            return Decision(flatten, can_open, mult, s.status, reason, max(0.0, budget), day_count_only)

        if s.status in (HALTED, PASSED):
            return done(False, False, 0.0, s.halt_reason or s.status)

        # --- hard guards: flatten
        if equity <= self.max_loss_guard():
            s.status, s.halt_reason = HALTED, f"max-loss guard hit at {equity:.2f} (guard {self.max_loss_guard():.2f}, floor {self.max_loss_floor():.2f})"
            log.critical(s.halt_reason)
            return done(True, False, 0.0, s.halt_reason)
        d_floor, d_guard = self.daily_levels()
        if d_guard is not None and equity <= d_guard:
            if s.status != DAY_LOCKED:
                log.warning("daily guard hit at %.2f (guard %.2f, floor %.2f): flatten, locked until reset", equity, d_guard, d_floor)
            s.status, s.halt_reason = DAY_LOCKED, f"daily guard hit at {equity:.2f}"
            return done(True, False, 0.0, s.halt_reason)
        if s.status == DAY_LOCKED:
            return done(False, False, 0.0, s.halt_reason)

        # --- profit target
        tgt = self.target_equity()
        if tgt is not None and equity >= tgt:
            days_ok = len(s.trading_days) >= r.min_trading_days
            cons_ok = self.consistency_ok(equity)
            if days_ok and cons_ok:
                s.status, s.halt_reason = PASSED, f"target reached at {equity:.2f} with {len(s.trading_days)} trading days"
                log.warning("PASSED: %s", s.halt_reason)
                return done(True, False, 0.0, s.halt_reason)
            if not cons_ok:
                # keep earning on other days at reduced size so the best day falls under the cap
                s.status = TARGET_HOLD
                reason = "target reached, consistency rule not met: continuing at reduced size"
                mult = m.near_target_mult
                return done(False, True, mult, reason, self._budget(equity, protect_target=True))
            # target and consistency fine, only trading days missing: flat, one tiny trade per day
            s.status = TARGET_HOLD
            allow = m.min_day_trade and key not in s.trading_days
            return done(True, allow, 0.0, f"target reached, {len(s.trading_days)}/{r.min_trading_days} trading days",
                        self._budget(equity, protect_target=True) if allow else 0.0, day_count_only=allow)
        if s.status == TARGET_HOLD:
            s.status = ACTIVE                                   # fell back below target

        # --- exposure multiplier
        mult = 1.0
        if m.dd_scaling:
            span = m.dd_guard * self.max_loss_room_total()
            mult = min(1.0, max(m.dd_scaling_floor, (equity - self.max_loss_guard()) / span))
        protect = False
        if tgt is not None:
            progress = (equity - s.initial) / (tgt - s.initial)
            if progress >= m.near_target_from:
                mult *= m.near_target_mult
                protect = True
        return done(False, True, mult, "ok", self._budget(equity, protect_target=protect))

    def _budget(self, equity: float, protect_target: bool = False) -> float:
        """$ of slippage-adjusted stop risk the whole book may carry right now."""
        rooms = [equity - self.max_loss_guard()]
        _, d_guard = self.daily_levels()
        if d_guard is not None:
            rooms.append(equity - d_guard)
        tgt = self.target_equity()
        if protect_target and tgt is not None:
            keep = self.state.initial + 0.5 * (tgt - self.state.initial)     # never give back > half the target
            rooms.append(equity - keep)
        return max(0.0, min(rooms))

    # ------------------------------------------------------------------ order sizing
    def size_order(self, decision: Decision, equity: float, entry: float, stop: float, qty: float,
                   open_risk: float, gross_notional: float) -> float:
        """Largest quantity <= qty that the rules allow for a NEW or INCREASED position.

        entry/stop: prices; qty: what the strategy wants (contracts/coins, > 0);
        open_risk: slippage-adjusted $ risk of positions already open (sum of qty*|entry-stop|*slip);
        gross_notional: $ notional already open. Returns 0.0 when nothing is allowed.
        """
        m, r = self.mode, self.rules
        vals = (equity, entry, stop, qty, open_risk, gross_notional)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
            log.error("size_order: non-finite input %r", vals); return 0.0
        if not decision.can_open or qty <= 0 or entry <= 0 or stop <= 0 or equity <= 0:
            return 0.0
        dist = abs(entry - stop)
        if dist <= 0:
            log.error("size_order refused: stop equals entry"); return 0.0
        risk_per_unit = dist * m.stop_slippage
        caps = [qty, max(0.0, decision.risk_budget - open_risk) / risk_per_unit]
        if r.max_risk_per_trade is not None:
            caps.append(r.max_risk_per_trade * equity / dist)          # firm's rule, at the stop itself
        caps.append(max(0.0, m.max_gross_leverage * equity - gross_notional) / entry)
        if decision.day_count_only:
            caps.append(0.001 * equity / entry)                        # a 0.1%-notional day-count trade
        q = max(0.0, min(caps))
        if q < qty:
            log.info("size_order: wanted %.6f, allowed %.6f (caps %s)", qty, q, [round(c, 6) for c in caps])
        return q

    def record_fill(self, ts: datetime) -> None:
        key = self.day_key(ts)
        if key not in self.state.trading_days:
            self.state.trading_days.append(key)
            self.state.trading_days.sort()
            self.save()

    def clear_halt(self, who: str) -> None:
        """Human-only: resume after a max-loss guard halt (never called by the bot itself)."""
        log.warning("halt cleared by %s (was: %s)", who, self.state.halt_reason)
        self.state.status, self.state.halt_reason = ACTIVE, ""
        self.save()
