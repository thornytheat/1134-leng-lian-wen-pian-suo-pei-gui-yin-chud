"""结案账本重算的业务契约。

索赔工作台重算时要接收历史结案的撤回与更正，并在训练样本更新后重算
赔付概率。这里的对象全部不可变，事件按 ``recorded_at`` 提供可复现的全序，
版本号用于「迟到的旧版撤回不得撤销新版」的版本围栏。
"""

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from math import isfinite


class LedgerEvent(StrEnum):
    """结案账本事件类型。"""

    SUBMITTED = "submit"      # 结案提交（产生某一版本的结论）
    WITHDRAWN = "withdraw"    # 结案撤回（撤销指定版本的结论）
    CORRECTED = "correct"     # 结案更正（以新版本替换旧版本）


class CalibrationSource(StrEnum):
    """赔付概率校准的来源。"""

    TRAINED_FOLD = "trained_fold"      # 已参与训练的双类校准折
    FRESH_FOLD = "fresh_fold"          # 未参与训练的有效双类结案回补
    SUSPENDED = "suspended"            # 校准停发，不公布概率


class QueueRoute(StrEnum):
    """重算后索赔在工作台的去向。"""

    QUEUED = "复核已排"            # 拿到概率，进入正常排队
    STANDBY = "等待复核"           # 临期且无概率：保留在队列，先防申诉失效
    PENDING_EVIDENCE = "待补证"    # 非临期且无概率：转待补证
    EVIDENCE_LOCKED = "证据锁定"   # 温偏证据不足：恢复校准也不给概率


@dataclass(frozen=True)
class SettlementEvent:
    """一条结案账本事件。

    ``version`` 是该运单结案结论的版本号，撤回/更正必须指向已存在的版本；
    ``recorded_at`` 是事件进入账本的时间（UTC），迟到事件靠它与版本号识别。
    """

    filing: str
    event: LedgerEvent
    version: int
    recorded_at: datetime
    evidence_on: date | None = None
    decided_on: date | None = None
    vector: tuple[float, ...] | None = None
    upheld: bool | None = None

    def __post_init__(self):
        if not self.filing or self.version < 1:
            raise ValueError("结案标识或版本号无效")
        if not isinstance(self.recorded_at, datetime):
            raise ValueError("事件记录时间必须是带时间的 datetime")
        if self.event == LedgerEvent.SUBMITTED or self.event == LedgerEvent.CORRECTED:
            if (
                self.evidence_on is None
                or self.decided_on is None
                or self.vector is None
                or self.upheld is None
                or self.decided_on <= self.evidence_on
                or len(self.vector) != 4
                or not all(map(isfinite, self.vector))
            ):
                raise ValueError("结案结论缺少有效字段或时间顺序错误")
        elif self.evidence_on is not None or self.vector is not None:
            raise ValueError("撤回事件不得携带结案结论字段")


@dataclass(frozen=True)
class EffectiveClosure:
    """账本重放后某运单当前生效的结案结论（已剔除被撤回/被更正的版本）。"""

    filing: str
    version: int
    evidence_on: date
    decided_on: date
    vector: tuple[float, ...]
    upheld: bool


@dataclass(frozen=True)
class Ledger:
    """按全序重放后的账本状态。"""

    active: dict[str, EffectiveClosure]
    current_version: dict[str, int]
    applied_events: int
    ignored_events: tuple[str, ...]


@dataclass(frozen=True)
class OpenClaim:
    """一笔等待赔付概率、用于排队的未决索赔。"""

    waybill: str
    vector: tuple[float, ...]
    disputed: bool
    cost_cents: int
    minutes: int
    expiration_days: int

    def __post_init__(self):
        if (
            not self.waybill
            or len(self.vector) != 4
            or not all(map(isfinite, self.vector))
            or min(self.cost_cents, self.minutes, self.expiration_days) < 1
        ):
            raise ValueError("未决索赔字段无效")


@dataclass(frozen=True)
class ClaimDecision:
    """单笔索赔的重算结论与排队去向。"""

    waybill: str
    probability: float | None
    raw_probability: float | None
    distance: float | None
    route: QueueRoute
    reason: str
    urgent: bool


@dataclass(frozen=True)
class Recalculation:
    """整批重算结果。"""

    source: CalibrationSource
    model: object | None
    trained_reference: int
    trained_adjustment: int
    fresh_available: int
    decisions: tuple[ClaimDecision, ...]
    reasons: tuple[str, ...]

    @property
    def suspended(self):
        return self.source == CalibrationSource.SUSPENDED
