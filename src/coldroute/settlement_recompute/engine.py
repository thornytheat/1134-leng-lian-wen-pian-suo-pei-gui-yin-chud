"""结案账本重放与赔付概率重算引擎。

规则对应（见 docs/DEPTH.md）：
- 撤回/更正按事件全序重放，已被更正的旧版本结论不得再参与拟合；
- 训练样本更新后历史分布边界失效，必须用当前有效结案重算；
- 校准折缺一类时，优先用「未参与训练的有效双类结案」回补校准，否则停发；
- 停发时非临期索赔转待补证，临期索赔留在队列防止申诉失效；
- 温偏证据不足的票即使恢复校准也不给概率；
- 更正版生效后，迟到的旧版撤回不得撤销新版（版本围栏）。
"""

from math import fsum, sqrt

from ..liability_model.contracts import ClaimProbability
from ..liability_model.engine import (
    evidence_logit,
    fit_calibration,
    predict as liability_predict,
    scaled,
)
from .contracts import (
    CalibrationSource,
    ClaimDecision,
    EffectiveClosure,
    Ledger,
    LedgerEvent,
    OpenClaim,
    QueueRoute,
    Recalculation,
    SettlementEvent,
)

_EVENT_RANK = {
    LedgerEvent.SUBMITTED: 0,
    LedgerEvent.CORRECTED: 1,
    LedgerEvent.WITHDRAWN: 2,
}
URGENT_WINDOW_DAYS = 2


def replay(events):
    """按 ``recorded_at`` 全序重放账本事件，剔除已撤销/已更正的结论。

    同一运单的版本号单调推进；撤回只允许作用于当前生效版本，迟到的旧版
    撤回（运单已被更正到更新版本）会被忽略并记录，不能撤销新版。
    """

    ordered = sorted(
        events,
        key=lambda row: (
            row.recorded_at,
            row.filing,
            row.version,
            _EVENT_RANK[row.event],
        ),
    )
    active: dict[str, EffectiveClosure] = {}
    current_version: dict[str, int] = {}
    known_versions: dict[str, set[int]] = {}
    ignored: list[str] = []
    applied = 0

    for row in ordered:
        seen = known_versions.setdefault(row.filing, set())
        current = current_version.get(row.filing)

        if row.event in (LedgerEvent.SUBMITTED, LedgerEvent.CORRECTED):
            if row.version in seen:
                ignored.append(f"{row.filing} v{row.version} 重复结论，忽略")
                continue
            if row.event == LedgerEvent.CORRECTED and (
                current is None or row.version <= current
            ):
                ignored.append(f"{row.filing} v{row.version} 迟到更正，不能回退版本")
                continue
            closure = EffectiveClosure(
                row.filing,
                row.version,
                row.evidence_on,
                row.decided_on,
                row.vector,
                row.upheld,
            )
            active[row.filing] = closure
            current_version[row.filing] = row.version
            seen.add(row.version)
            applied += 1
            continue

        # 撤回
        if row.version not in seen:
            ignored.append(f"{row.filing} v{row.version} 撤回指向未知版本，忽略")
            continue
        if current is None or row.version != current:
            # 版本围栏：新版已生效，旧版撤回不得撤销新版。
            ignored.append(
                f"{row.filing} v{row.version} 为迟到旧版撤回，当前 v{current} 有效，忽略"
            )
            continue
        del active[row.filing]
        del current_version[row.filing]
        applied += 1

    return Ledger(active, current_version, applied, tuple(ignored))


def _has_both_classes(closures):
    outcomes = {row.upheld for row in closures}
    return len(outcomes) == 2


def _fit_boundary(reference):
    """用冻结历史折的当前有效结案重算分布边界（朴素贝叶斯核心）。"""

    points = [row.vector for row in reference]
    center = tuple(fsum(col) / len(col) for col in zip(*points, strict=True))
    scale = tuple(
        max(
            sqrt(fsum((x - average) ** 2 for x in col) / len(col)),
            0.000001,
        )
        for col, average in zip(
            tuple(zip(*points, strict=True)), center, strict=True
        )
    )

    def whiten(point):
        return tuple(
            (x - average) / width
            for x, average, width in zip(point, center, scale, strict=True)
        )

    positives = sum(row.upheld for row in reference)
    positive = tuple(
        fsum(col) / len(col)
        for col in zip(
            *[whiten(row.vector) for row in reference if row.upheld], strict=True
        )
    )
    negative = tuple(
        fsum(col) / len(col)
        for col in zip(
            *[whiten(row.vector) for row in reference if not row.upheld], strict=True
        )
    )
    vectors = tuple(zip(*points, strict=True))
    return (
        center,
        scale,
        tuple(map(min, vectors)),
        tuple(map(max, vectors)),
        positive,
        negative,
        positives / (len(reference) - positives),
    )


def _fit_model(reference, adjustment):
    """边界 + 带非负斜率约束的 Platt 校准；任一层缺双类则返回 None。"""

    if not _has_both_classes(reference) or not adjustment:
        return None
    core = _fit_boundary(reference)
    provisional = ClaimProbability(*core, 0, 1, len(reference), len(adjustment))
    estimates = []
    for row in adjustment:
        whitened = scaled(provisional, row.vector)
        raw = max(-16, min(16, evidence_logit(provisional, whitened)))
        estimates.append((raw, row.upheld))
    if not _has_both_classes(adjustment):
        return None
    slope, offset = fit_calibration(estimates)
    return ClaimProbability(*core, offset, slope, len(reference), len(adjustment))


def _route_without_probability(claim, reason):
    urgent = claim.expiration_days <= URGENT_WINDOW_DAYS
    if claim.disputed:
        return ClaimDecision(
            claim.waybill, None, None, None, QueueRoute.EVIDENCE_LOCKED, reason, urgent
        )
    route = QueueRoute.STANDBY if urgent else QueueRoute.PENDING_EVIDENCE
    return ClaimDecision(claim.waybill, None, None, None, route, reason, urgent)


def recompute(ledger, trained_filings, open_claims, fold, cutoff):
    """重算全部未决索赔的赔付概率并给出排队去向。

    ``trained_filings`` 是已经参与过任一拟合阶段的结案标识；账本中不在该
    集合内的有效结案视为「未参与训练」的新结案，可用于回补校准。
    截点（``cutoff``）之后才结案的样本不进入任何拟合阶段。
    """

    trained = set(trained_filings)
    effective = tuple(ledger.active.values())
    reference = [row for row in effective if row.evidence_on < fold]
    adjustment_all = [
        row
        for row in effective
        if row.evidence_on >= fold and row.decided_on <= cutoff
    ]
    trained_adjustment = [row for row in adjustment_all if row.filing in trained]
    fresh_adjustment = [row for row in adjustment_all if row.filing not in trained]

    reasons: list[str] = []
    model = None
    if _has_both_classes(reference):
        if _has_both_classes(trained_adjustment):
            model = _fit_model(reference, trained_adjustment)
            source = CalibrationSource.TRAINED_FOLD
            reasons.append("已训练校准折双类齐全，使用训练折重新校准")
        elif _has_both_classes(fresh_adjustment):
            model = _fit_model(reference, fresh_adjustment)
            source = CalibrationSource.FRESH_FOLD
            reasons.append(
                f"校准折缺一类，启用 {len(fresh_adjustment)} 笔未参与训练的双类结案回补校准"
            )
        else:
            source = CalibrationSource.SUSPENDED
            reasons.append("校准折缺一类且无未参与训练的有效双类结案，停发赔付概率")
    else:
        source = CalibrationSource.SUSPENDED
        reasons.append("冻结历史折撤回/更正后缺一类，历史分布边界无法重算，停发赔付概率")

    decisions = []
    for claim in open_claims:
        if claim.disputed:
            decisions.append(
                _route_without_probability(claim, "温偏证据不足，恢复校准也不公布概率")
            )
            continue
        if source == CalibrationSource.SUSPENDED or model is None:
            reason = (
                "临期索赔保留队列，等待恢复校准"
                if claim.expiration_days <= URGENT_WINDOW_DAYS
                else "概率停发，转待补证"
            )
            decisions.append(_route_without_probability(claim, reason))
            continue

        prediction = liability_predict(model, claim.vector, claim.disputed)
        urgent = claim.expiration_days <= URGENT_WINDOW_DAYS
        if prediction.probability is None:
            reason = (
                "临期且样本在历史分布外，保留队列"
                if urgent
                else "样本在历史分布外，无概率，转待补证"
            )
            route = QueueRoute.STANDBY if urgent else QueueRoute.PENDING_EVIDENCE
            decisions.append(
                ClaimDecision(
                    claim.waybill,
                    None,
                    prediction.raw_probability,
                    prediction.distance,
                    route,
                    reason,
                    urgent,
                )
            )
            continue

        decisions.append(
            ClaimDecision(
                claim.waybill,
                prediction.probability,
                prediction.raw_probability,
                prediction.distance,
                QueueRoute.QUEUED,
                "概率有效，进入正常排队",
                urgent,
            )
        )

    return Recalculation(
        source,
        model,
        len([row for row in reference if row.filing in trained]),
        len(trained_adjustment),
        len(fresh_adjustment),
        tuple(decisions),
        tuple(reasons),
    )
