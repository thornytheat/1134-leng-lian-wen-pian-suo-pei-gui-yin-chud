from coldroute.settlement_recompute.contracts import CalibrationSource, QueueRoute
from coldroute.settlement_recompute.engine import replay
from coldroute.settlement_recompute.service import (
    DATA,
    evidence,
    read_ledger,
    read_open_claims,
    read_trained_filings,
    run_sample,
)


def test_sample_ledger_replays_with_version_fencing():
    ledger = replay(read_ledger(DATA / "settlement_ledger_events.csv"))
    # T-200 已撤回，R-103 生效版本为 2，迟到的 v1 撤回被忽略。
    assert "T-200" not in ledger.active
    assert ledger.active["R-103"].version == 2
    assert any("迟到旧版撤回" in note for note in ledger.ignored_events)


def test_sample_run_uses_untrained_two_class_fold_fallback():
    ledger, result = run_sample()
    assert result.source == CalibrationSource.FRESH_FOLD
    # 已训练校准折撤回唯一负类后只剩正类。
    assert result.trained_adjustment == 2
    assert result.fresh_available == 2
    routes = {row.waybill: row.route for row in result.decisions}
    assert routes["CL-9001"] == QueueRoute.QUEUED
    assert routes["CL-9003"] == QueueRoute.EVIDENCE_LOCKED
    assert routes["CL-9004"] == QueueRoute.PENDING_EVIDENCE
    assert routes["CL-9005"] == QueueRoute.STANDBY


def test_trained_filings_and_claims_readers():
    trained = read_trained_filings(DATA / "trained_filings.txt")
    assert "R-103" in trained and "F-300" not in trained
    claims = read_open_claims(DATA / "open_claims_recompute.csv")
    assert len(claims) == 6
    disputed = next(row for row in claims if row.waybill == "CL-9003")
    assert disputed.disputed is True


def test_evidence_projection_is_json_ready_and_conserved():
    ledger, result = run_sample()
    stage = evidence(ledger, result)
    assert len(stage["records"]) == len(result.decisions)
    assert stage["校准"]["来源"] == "fresh_fold"
    assert all(
        set(row) == {"运单", "赔付概率", "原始概率", "分布距离", "去向", "临期", "依据"}
        for row in stage["records"]
    )
