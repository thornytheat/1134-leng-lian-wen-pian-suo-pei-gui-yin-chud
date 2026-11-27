"""结案重算的样例读取、证据投影与命令行入口。"""

from __future__ import annotations

import argparse
import json
from csv import DictReader
from datetime import date, datetime, timezone
from pathlib import Path

from .contracts import (
    CalibrationSource,
    LedgerEvent,
    OpenClaim,
    QueueRoute,
    SettlementEvent,
)
from .engine import recompute, replay

DATA = Path(__file__).resolve().parents[3] / "sample_data"
LEDGER_CSV = "settlement_ledger_events.csv"
OPEN_CLAIMS_CSV = "open_claims_recompute.csv"


def _parse_optional_date(value):
    return None if value == "" else date.fromisoformat(value)


def _parse_vector(row):
    if row["degree_hours"] == "":
        return None
    return tuple(
        float(row[key])
        for key in ("degree_hours", "coverage", "dominance", "peak")
    )


def read_ledger(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        events = []
        for row in DictReader(source):
            events.append(
                SettlementEvent(
                    row["filing"],
                    LedgerEvent(row["event"]),
                    int(row["version"]),
                    datetime.fromisoformat(row["recorded_at"]).replace(
                        tzinfo=timezone.utc
                    ),
                    _parse_optional_date(row["evidence_on"]),
                    _parse_optional_date(row["decided_on"]),
                    _parse_vector(row),
                    None if row["upheld"] == "" else row["upheld"] == "1",
                )
            )
    return tuple(events)


def read_open_claims(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return tuple(
            OpenClaim(
                row["waybill"],
                tuple(
                    float(row[key])
                    for key in ("degree_hours", "coverage", "dominance", "peak")
                ),
                row["disputed"] == "1",
                int(row["cost_cents"]),
                int(row["check_minutes"]),
                int(row["expires_days"]),
            )
            for row in DictReader(source)
        )


def read_trained_filings(path):
    """已参与训练的结案清单（每行一个 filing 标识）。"""

    with path.open(newline="", encoding="utf-8-sig") as source:
        return tuple(
            line.strip()
            for line in source
            if line.strip() and not line.startswith("filing")
        )


def run_sample(ledger_path=None, claims_path=None, trained_path=None,
               fold=None, cutoff=None):
    ledger_path = ledger_path or DATA / LEDGER_CSV
    claims_path = claims_path or DATA / OPEN_CLAIMS_CSV
    trained_path = trained_path or DATA / "trained_filings.txt"
    fold = fold or date(2026, 10, 1)
    cutoff = cutoff or date(2026, 11, 6)

    events = read_ledger(ledger_path)
    ledger = replay(events)
    trained = read_trained_filings(trained_path)
    claims = read_open_claims(claims_path)
    result = recompute(ledger, trained, claims, fold, cutoff)
    return ledger, result


def evidence(ledger, result):
    return {
        "title": "结案重算",
        "summary": (
            f"有效结案 {len(ledger.active)} 笔，校准来源：{result.source.value}，"
            + ("概率已停发" if result.suspended else "概率已重算")
        ),
        "账本": {
            "已应用事件": ledger.applied_events,
            "已忽略事件": ledger.ignored_events,
            "生效版本": {
                filing: closure.version for filing, closure in ledger.active.items()
            },
        },
        "校准": {
            "来源": result.source.value,
            "训练参考折笔数": result.trained_reference,
            "训练校准折笔数": result.trained_adjustment,
            "未训练可用结案": result.fresh_available,
            "裁决说明": list(result.reasons),
        },
        "records": [
            {
                "运单": row.waybill,
                "赔付概率": None if row.probability is None else round(row.probability, 4),
                "原始概率": None
                if row.raw_probability is None
                else round(row.raw_probability, 4),
                "分布距离": None if row.distance is None else round(row.distance, 4),
                "去向": row.route.value,
                "临期": row.urgent,
                "依据": row.reason,
            }
            for row in result.decisions
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="结案账本重算与赔付概率排队")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--claims", type=Path)
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--fold", type=date.fromisoformat)
    parser.add_argument("--cutoff", type=date.fromisoformat)
    args = parser.parse_args()
    ledger, result = run_sample(
        args.ledger, args.claims, args.trained, args.fold, args.cutoff
    )
    payload = evidence(ledger, result)
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
