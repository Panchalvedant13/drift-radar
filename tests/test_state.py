from driftradar.state import AlertState, AlertStateMachine


def test_single_breach_only_warns():
    m = AlertStateMachine(alarm_consecutive=2, clear_consecutive=3)
    tr = m.update(breached=True)
    assert tr.current == AlertState.WARN
    assert tr.changed


def test_consecutive_breaches_alarm():
    m = AlertStateMachine(alarm_consecutive=2, clear_consecutive=3)
    m.update(True)
    tr = m.update(True)
    assert tr.current == AlertState.ALARM


def test_flapping_does_not_alarm():
    m = AlertStateMachine(alarm_consecutive=2, clear_consecutive=3)
    for _ in range(5):
        m.update(True)
        m.update(False)
    assert m.state in (AlertState.OK, AlertState.WARN)
    assert m.state != AlertState.ALARM


def test_recovery_needs_consecutive_clean():
    m = AlertStateMachine(alarm_consecutive=2, clear_consecutive=3)
    m.update(True)
    m.update(True)
    assert m.state == AlertState.ALARM
    m.update(False)
    m.update(False)
    assert m.state == AlertState.ALARM  # still latched
    m.update(False)
    assert m.state == AlertState.OK


def test_severe_fast_tracks_alarm():
    m = AlertStateMachine(alarm_consecutive=5, clear_consecutive=3)
    tr = m.update(breached=True, severe=True)
    assert tr.current == AlertState.ALARM


def test_roundtrip_serialization():
    m = AlertStateMachine(2, 3)
    m.update(True)
    m2 = AlertStateMachine.from_dict(m.to_dict(), 2, 3)
    assert m2.state == AlertState.WARN
    m2.update(True)
    assert m2.state == AlertState.ALARM


def test_invalid_hysteresis_rejected():
    import pytest

    with pytest.raises(ValueError):
        AlertStateMachine(0, 3)


def test_confirmation_blocks_correlated_streak():
    """Two rejections on overlapping data must not alarm before the window refreshes."""
    m = AlertStateMachine(alarm_consecutive=2, clear_consecutive=3, confirm_rows=1000)
    m.update(True, rows_seen=2000)
    tr = m.update(True, rows_seen=2250)  # only 250 fresh rows since WARN
    assert tr.current == AlertState.WARN
    tr = m.update(True, rows_seen=3100)  # 1100 fresh rows, evidence refreshed
    assert tr.current == AlertState.ALARM


def test_confirmation_resets_after_recovery():
    m = AlertStateMachine(alarm_consecutive=2, clear_consecutive=2, confirm_rows=1000)
    m.update(True, rows_seen=1000)
    m.update(False, rows_seen=1250)
    m.update(False, rows_seen=1500)
    assert m.state == AlertState.OK
    m.update(True, rows_seen=1750)
    tr = m.update(True, rows_seen=2000)  # fresh WARN entry, 250 fresh rows only
    assert tr.current == AlertState.WARN


def test_severe_bypasses_confirmation():
    m = AlertStateMachine(alarm_consecutive=2, clear_consecutive=3, confirm_rows=10_000)
    m.update(True, rows_seen=100)
    tr = m.update(True, severe=True, rows_seen=200)
    assert tr.current == AlertState.ALARM


def test_confirmation_disabled_without_rows():
    m = AlertStateMachine(alarm_consecutive=2, clear_consecutive=3, confirm_rows=1000)
    m.update(True)
    tr = m.update(True)
    assert tr.current == AlertState.ALARM


def test_confirmation_roundtrip_serialization():
    m = AlertStateMachine(2, 3, confirm_rows=1000)
    m.update(True, rows_seen=500)
    m2 = AlertStateMachine.from_dict(m.to_dict(), 2, 3, confirm_rows=1000)
    tr = m2.update(True, rows_seen=600)
    assert tr.current == AlertState.WARN
    tr = m2.update(True, rows_seen=1600)
    assert tr.current == AlertState.ALARM
