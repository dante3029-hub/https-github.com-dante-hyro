"""Unit tests for prop.governor -- run: python3 -m pytest -q prop/test_governor.py"""
import json
import os
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from prop.accounts import EVAL, FUNDED, HYRO_2STEP_P1, HYRO_INSTANT, OWN, OWN_HYPERLIQUID, AccountRules
from prop.governor import ACTIVE, DAY_LOCKED, HALTED, PASSED, TARGET_HOLD, Governor

T0 = datetime(2026, 12, 7, 1, 0, tzinfo=timezone.utc)
day = lambda n, h=1: datetime(2026, 12, 7 + n, h, 0, tzinfo=timezone.utc)


def gov(rules=HYRO_2STEP_P1, mode=EVAL, path=None):
    return Governor(rules, mode, state_path=path)


def test_levels_hyro_static():
    g = gov(); g.update(200_000, T0)
    assert g.max_loss_floor() == pytest.approx(180_000)
    assert g.max_loss_guard() == pytest.approx(183_000)        # 85% of the 20k room
    floor, guard = g.daily_levels()
    assert floor == pytest.approx(190_000) and guard == pytest.approx(192_000)


def test_budget_is_min_of_daily_and_total_room():
    g = gov(); d = g.update(200_000, T0)
    assert d.can_open and d.risk_budget == pytest.approx(8_000)  # daily guard room is the binding one


def test_daily_guard_flattens_and_locks_until_reset():
    g = gov(); g.update(200_000, T0)
    d = g.update(191_900, T0 + timedelta(hours=3))
    assert d.flatten and not d.can_open and g.state.status == DAY_LOCKED
    d = g.update(195_000, T0 + timedelta(hours=5))               # recovery same day: still locked
    assert not d.can_open and not d.flatten
    d = g.update(195_000, day(1))                                # next day: unlocked, new day start
    assert d.can_open and g.state.status == ACTIVE and g.state.day_start_equity == 195_000


def test_max_loss_guard_halts_permanently():
    g = gov(); g.update(200_000, T0)
    for k in range(1, 5):
        g.update(200_000 - 4_000 * k, day(k))                     # 196k, 192k, 188k, 184k: daily guard not hit
    d = g.update(182_900, day(5))
    assert d.flatten and g.state.status == HALTED
    assert not g.update(200_000, day(9)).can_open                # stays halted even if equity recovers
    g.clear_halt("dante")
    assert g.update(200_000, day(10)).can_open


def test_dd_scaling_shrinks_exposure():
    g = gov(); g.update(200_000, T0)
    m_full = g.update(200_000, T0 + timedelta(minutes=1)).multiplier
    g.update(195_000, day(1)); m_mid = g.update(194_000, day(2)).multiplier
    assert m_full == 1.0 and 0.25 <= m_mid < 1.0


def test_near_target_halves_and_protects_half_target():
    g = gov(); g.update(200_000, T0)
    g.update(204_000, day(1)); g.update(208_000, day(2))
    d = g.update(217_000, day(3))                                # 85% of the 20k target
    assert d.multiplier == pytest.approx(0.5)
    assert d.risk_budget == pytest.approx(217_000 - 210_000)     # can't give back below +5%


def test_pass_requires_days_and_consistency():
    g = gov(); g.update(200_000, T0); g.record_fill(T0)
    g.update(221_000, T0 + timedelta(hours=6))                   # +10.5% in one day
    assert g.state.status == TARGET_HOLD                         # 1 trading day and best day = 100% of profit
    # spread profits over more days
    for k, eq in enumerate([221_500, 222_000, 222_500, 223_000], start=1):
        g.update(eq - 1, day(k)); g.record_fill(day(k)); g.update(eq, day(k, 12))
    # best day 21k of 23k total > 40%: consistency still fails -> keeps trading at reduced size
    d = g.update(223_000, day(4, 13))
    assert g.state.status == TARGET_HOLD and d.can_open and d.multiplier == pytest.approx(0.5)


def test_pass_when_rules_met():
    g = gov(); g.update(200_000, T0)
    eq = 200_000
    for k in range(6):                                           # +3.5k a day over 6 days
        g.update(eq, day(k)); g.record_fill(day(k)); eq += 3_500; d = g.update(eq, day(k, 20))
    assert g.state.status == PASSED and d.flatten and not d.can_open


def test_target_days_only_allows_one_tiny_trade_per_day():
    rules = replace(HYRO_2STEP_P1, consistency=None)
    g = gov(rules); g.update(200_000, T0); g.record_fill(T0)
    d = g.update(221_000, T0 + timedelta(hours=2))
    assert d.flatten and not d.can_open                         # today already has a fill: nothing to do
    d2 = g.update(221_000, day(1))
    assert d2.day_count_only and d2.can_open
    q = g.size_order(d2, 221_000, 100.0, 95.0, 1_000.0, 0.0, 0.0)
    assert q == pytest.approx(0.001 * 221_000 / 100.0)


def test_size_order_caps():
    g = gov(); d = g.update(200_000, T0)
    # per-trade cap: 3% of 200k = 6k at the stop; stop 10 away -> 600 units. budget 8k/1.5/10 = 533 units
    q = g.size_order(d, 200_000, 100.0, 90.0, 10_000.0, 0.0, 0.0)
    assert q == pytest.approx(8_000 / 1.5 / 10)
    # open risk eats the budget
    assert g.size_order(d, 200_000, 100.0, 90.0, 10_000.0, 8_000.0, 0.0) == 0.0
    # leverage cap: 5x of 200k = 1M notional
    q = g.size_order(d, 200_000, 100.0, 99.99, 1e9, 0.0, 999_000.0)
    assert q == pytest.approx((1_000_000 - 999_000) / 100.0)
    # invalid inputs
    assert g.size_order(d, 200_000, 100.0, 100.0, 10.0, 0.0, 0.0) == 0.0
    assert g.size_order(d, float("nan"), 100.0, 90.0, 10.0, 0.0, 0.0) == 0.0


def test_invalid_equity_blocks_new_risk():
    g = gov(); g.update(200_000, T0)
    for bad in (float("nan"), -5, 0, None):
        d = g.update(bad, T0 + timedelta(minutes=5))
        assert not d.can_open and not d.flatten


def test_state_persists_and_corrupt_file_refuses(tmp_path):
    p = str(tmp_path / "gov.json")
    g = gov(path=p); g.update(200_000, T0); g.update(191_000, T0 + timedelta(hours=1))
    g2 = gov(path=p)
    assert g2.state.status == DAY_LOCKED and g2.state.day_start_equity == 200_000
    with open(p, "w") as f:
        f.write("{not json")
    with pytest.raises(RuntimeError):
        gov(path=p)


def test_unverified_profile_blocked_live():
    with pytest.raises(RuntimeError):
        Governor(HYRO_INSTANT, FUNDED, live=True)
    Governor(HYRO_INSTANT, FUNDED, live=False)                  # paper is fine


def test_trailing_own_money():
    g = Governor(OWN_HYPERLIQUID, OWN); g.update(2_500, T0)
    g.update(3_000, day(1))
    assert g.max_loss_floor() == pytest.approx(3_000 * 0.75)    # trails the peak, no lock at initial
    d = g.update(3_000 * 0.75 + 0.15 * 750 - 1, day(2))
    assert g.state.status == HALTED and d.flatten


def test_naive_timestamp_rejected():
    g = gov()
    with pytest.raises(ValueError):
        g.update(200_000, datetime(2026, 12, 7, 1, 0))
