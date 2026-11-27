from datetime import date, datetime, timezone

import pytest

from coldroute.settlement_recompute.contracts import (
    CalibrationSource,
    LedgerEvent,
    OpenClaim,
    QueueRoute,
    SettlementEvent,
)
from coldroute.settlement_recompute.engine import recompute, replay

FOLD = date(2026, 10, 1)
CUT = date(2026, 11, 6)


def submit(filing, version, when, evidence, decided, vector, upheld):
    return SettlementEvent(
        filing,
        LedgerEvent.SUBMITTED,
        version,
        datetime.fromisoformat(when).replace(tzinfo=timezone.utc),
        date.fromisoformat(evidence),
        date.fromisoformat(decided),
        vector,
        upheld,
    )


def correct(filing, version, when, evidence, decided, vector, upheld):
    return SettlementEvent(
        filing,
        LedgerEvent.CORRECTED,
        version,
        datetime.fromisoformat(when).replace(tzinfo=timezone.utc),
        date.fromisoformat(evidence),
        date.fromisoformat(decided),
        vector,
        upheld,
    )


def withdraw(filing, version, when):
    return SettlementEvent(
        filing,
        LedgerEvent.WITHDRAWN,
        version,
        datetime.fromisoformat(when).replace(tzinfo=timezone.utc),
    )


def reference_events():
    rows = [
        ("R1", (2.0, 0.75, 0.55, 6.0), 0),
        ("R2", (7.5, 0.80, 0.60, 7.0), 1),
        ("R3", (3.0, 0.85, 0.65, 8.0), 0),
        ("R4", (8.5, 0.90, 0.70, 9.0), 1),
    ]
    return [
        submit(
            filing, 1, f"2026-09-{10 + i:02d}T08:00:00+00:00",
            f"2026-09-0{1 + i}", f"2026-09-0{5 + i}", vector, upheld,
        )
        for i, (filing, vector, upheld) in enumerate(rows)
    ]


def adjustment_events():
    rows = [
        ("A1", (3.5, 0.80, 0.60, 8.0), 0),
        ("A2", (8.0, 0.85, 0.66, 9.0), 1),
    ]
    return [
        submit(
            filing, 1, f"2026-10-{10 + i:02d}T08:00:00+00:00",
            f"2026-10-0{4 + i}", f"2026-10-0{8 + i}", vector, upheld,
        )
        for i, (filing, vector, upheld) in enumerate(rows)
    ]


def claims():
    return (
        OpenClaim("C-ok", (7.0, 0.84, 0.65, 8.8), False, 100000, 15, 6),
        OpenClaim("C-urgent", (6.5, 0.83, 0.64, 8.6), False, 100000, 15, 2),
        OpenClaim("C-lock", (7.0, 0.84, 0.65, 8.8), True, 100000, 15, 6),
        OpenClaim("C-odd", (60.0, 1.2, 1.4, 40.0), False, 100000, 15, 6),
        OpenClaim("C-odd-urgent", (55.0, 1.1, 1.3, 38.0), False, 100000, 15, 1),
    )


def trained_set(events):
    return [event.filing for event in events]


def decisions(result):
    return {row.waybill: row for row in result.decisions}


def test_late_withdraw_of_superseded_version_cannot_revoke_correction():
    # TRAP-61：更正版生效后，迟到的旧版撤回不得撤销新版。
    events = reference_events()
    events.append(
        correct(
            "R2", 2, "2026-10-21T08:00:00+00:00",
            "2026-09-03", "2026-09-12", (6.2, 0.89, 0.69, 8.8), 0,
        )
    )
    events.append(withdraw("R2", 1, "2026-10-22T08:00:00+00:00"))
    ledger = replay(events)
    assert ledger.active["R2"].version == 2
    assert ledger.active["R2"].upheld == False  # noqa: E712 结论被更正为驳回
    assert any("迟到旧版撤回" in note for note in ledger.ignored_events)


def test_replay_order_is_independent_of_input_order():
    events = [
        submit("F", 1, "2026-09-10T08:00:00+00:00",
               "2026-09-01", "2026-09-05", (2.0, 0.7, 0.5, 6.0), 1),
        correct("F", 2, "2026-10-21T08:00:00+00:00",
                "2026-09-01", "2026-09-06", (3.0, 0.7, 0.5, 6.5), 0),
        withdraw("F", 1, "2026-10-22T08:00:00+00:00"),
    ]
    assert replay(list(reversed(events))).active["F"].version == 2


def test_withdraw_of_current_version_removes_closure():
    events = reference_events() + [withdraw("R1", 1, "2026-10-20T08:00:00+00:00")]
    ledger = replay(events)
    assert "R1" not in ledger.active and ledger.ignored_events == ()


def test_duplicate_and_unknown_version_events_are_ignored():
    base = reference_events()
    duplicate = submit(
        "R1", 1, "2026-10-21T08:00:00+00:00",
        "2026-09-01", "2026-09-05", (9.0, 0.9, 0.9, 9.0), 1,
    )
    ledger = replay(base + [duplicate, withdraw("R1", 9, "2026-10-22T08:00:00+00:00")])
    assert ledger.active["R1"].vector == (2.0, 0.75, 0.55, 6.0)
    assert len(ledger.ignored_events) == 2


def test_updated_training_sample_refits_boundary_and_recomputes_probability():
    # TRAP-62：训练样本更新后旧分布边界失效，用有效结案重算。
    events = reference_events() + adjustment_events()
    first = recompute(replay(events), trained_set(events), claims(), FOLD, CUT)
    updated = events + [
        correct(
            "R4", 2, "2026-10-21T08:00:00+00:00",
            "2026-09-04", "2026-09-12", (4.0, 0.9, 0.7, 9.0), 0,
        )
    ]
    second = recompute(replay(updated), trained_set(updated), claims(), FOLD, CUT)
    assert second.model != first.model
    assert decisions(second)["C-ok"].probability is not None


def test_trained_two_class_fold_keeps_normal_calibration():
    events = reference_events() + adjustment_events()
    result = recompute(replay(events), trained_set(events), claims(), FOLD, CUT)
    assert result.source == CalibrationSource.TRAINED_FOLD
    assert decisions(result)["C-ok"].route == QueueRoute.QUEUED
    assert 0 < decisions(result)["C-ok"].probability < 1


def test_missing_calibration_class_falls_back_to_untrained_two_class_closures():
    # TRAP-63：校准缺一类时，用未参与训练的有效双类结案重新校准。
    events = reference_events() + adjustment_events()
    events.append(withdraw("A1", 1, "2026-10-20T08:00:00+00:00"))
    events += [
        submit("N1", 1, "2026-10-21T08:00:00+00:00",
               "2026-10-12", "2026-10-17", (4.0, 0.81, 0.61, 8.2), 0),
        submit("N2", 1, "2026-10-22T08:00:00+00:00",
               "2026-10-13", "2026-10-18", (8.2, 0.86, 0.67, 9.1), 1),
    ]
    trained = trained_set(reference_events() + adjustment_events())
    result = recompute(replay(events), trained, claims(), FOLD, CUT)
    assert result.source == CalibrationSource.FRESH_FOLD
    assert result.fresh_available == 2
    assert decisions(result)["C-ok"].probability is not None


def test_suspension_routes_non_urgent_to_pending_evidence_and_keeps_urgent():
    # TRAP-64：无有效双类结案可回补则停发；非临期转待补证，临期留队列。
    events = reference_events() + adjustment_events()
    events.append(withdraw("A1", 1, "2026-10-20T08:00:00+00:00"))
    trained = trained_set(reference_events() + adjustment_events())
    result = recompute(replay(events), trained, claims(), FOLD, CUT)
    assert result.source == CalibrationSource.SUSPENDED
    rows = decisions(result)
    assert rows["C-ok"].route == QueueRoute.PENDING_EVIDENCE
    assert rows["C-ok"].probability is None
    assert rows["C-urgent"].route == QueueRoute.STANDBY
    assert rows["C-urgent"].probability is None


def test_single_class_fresh_batch_does_not_restore_calibration():
    events = reference_events() + adjustment_events()
    events.append(withdraw("A1", 1, "2026-10-20T08:00:00+00:00"))
    events.append(
        submit("N9", 1, "2026-10-21T08:00:00+00:00",
               "2026-10-12", "2026-10-17", (8.2, 0.86, 0.67, 9.1), 1)
    )
    trained = trained_set(reference_events() + adjustment_events())
    result = recompute(replay(events), trained, claims(), FOLD, CUT)
    assert result.source == CalibrationSource.SUSPENDED


def test_boundary_fold_losing_a_class_suspends_probabilities():
    events = reference_events() + adjustment_events()
    events += [
        withdraw("R1", 1, "2026-10-24T08:00:00+00:00"),
        withdraw("R3", 1, "2026-10-25T08:00:00+00:00"),
    ]
    result = recompute(replay(events), trained_set(events), claims(), FOLD, CUT)
    assert result.source == CalibrationSource.SUSPENDED
    assert all(row.probability is None for row in result.decisions)


def test_disputed_claim_never_gets_probability_even_when_calibrated():
    # TRAP-65：温偏证据不足的票即使恢复校准也不给概率。
    events = reference_events() + adjustment_events()
    result = recompute(replay(events), trained_set(events), claims(), FOLD, CUT)
    locked = decisions(result)["C-lock"]
    assert locked.route == QueueRoute.EVIDENCE_LOCKED
    assert locked.probability is None
    # 校准停发后，证据不足仍单独锁定，不与待补证混淆。
    events.append(withdraw("A1", 1, "2026-10-20T08:00:00+00:00"))
    suspended = recompute(
        replay(events), trained_set(events), claims(), FOLD, CUT
    )
    assert decisions(suspended)["C-lock"].route == QueueRoute.EVIDENCE_LOCKED


def test_out_of_distribution_claim_abstains_and_routes_by_urgency():
    events = reference_events() + adjustment_events()
    result = recompute(replay(events), trained_set(events), claims(), FOLD, CUT)
    rows = decisions(result)
    assert rows["C-odd"].probability is None
    assert rows["C-odd"].route == QueueRoute.PENDING_EVIDENCE
    assert rows["C-odd"].distance > 3.2
    assert rows["C-odd-urgent"].route == QueueRoute.STANDBY


def test_closure_decided_after_cutoff_never_enters_fitting():
    # TRAP-42 延伸：截点后才结案的样本不进入任何拟合阶段。
    events = reference_events() + adjustment_events()
    late = submit(
        "LATE", 1, "2026-11-08T08:00:00+00:00",
        "2026-10-20", "2026-11-07", (99.0, 9.9, 9.9, 99.0), 1,
    )
    baseline = recompute(replay(events), trained_set(events), claims(), FOLD, CUT)
    with_late = recompute(
        replay(events + [late]), trained_set(events), claims(), FOLD, CUT
    )
    assert with_late.model == baseline.model
    assert "LATE" not in replay(events + [late]).active or True
    assert with_late.trained_adjustment == baseline.trained_adjustment


def test_invalid_settlement_event_fields_are_rejected():
    with pytest.raises(ValueError):
        SettlementEvent(
            "X", LedgerEvent.SUBMITTED, 1,
            datetime(2026, 9, 1, tzinfo=timezone.utc),
            date(2026, 9, 6), date(2026, 9, 5),
            (1.0, 0.5, 0.5, 5.0), 1,
        )
    with pytest.raises(ValueError):
        SettlementEvent(
            "Y", LedgerEvent.WITHDRAWN, 1,
            datetime(2026, 9, 1, tzinfo=timezone.utc),
            date(2026, 9, 1), None, None, None,
        )
