# 冷链温偏索赔归因的业务深度

AI/ML / 传统ML

## 功能模块

| 模块 | 职责 | 使用的计算或裁决 | 核心文件 | 独立测试 |
|---|---|---|---|---|
| M1 交接扫描 | 交接扫描 | UTC 半开承运时段和同版冲突隔离 | `src/coldroute/handoff_scans/contracts.py` `src/coldroute/handoff_scans/engine.py` `src/coldroute/handoff_scans/service.py` | `tests/test_handoff_scans.py` |
| M2 传感间隙 | 传感间隙 | 温标归一和冲突探头禁插值 | `src/coldroute/logger_gaps/contracts.py` `src/coldroute/logger_gaps/engine.py` `src/coldroute/logger_gaps/service.py` | `tests/test_logger_gaps.py` |
| M3 温偏剂量 | 温偏剂量 | 按承运时段切割线性积分 | `src/coldroute/thermal_exposure/contracts.py` `src/coldroute/thermal_exposure/engine.py` `src/coldroute/thermal_exposure/service.py` | `tests/test_thermal_exposure.py` |
| M4 责任分类 | 责任分类 | 共享方差朴素贝叶斯与 Platt 调整 | `src/coldroute/liability_model/contracts.py` `src/coldroute/liability_model/engine.py` `src/coldroute/liability_model/service.py` | `tests/test_liability_model.py` |
| M5 索赔排队 | 索赔排队 | 临期优先、15 分钟粒度控制 | `src/coldroute/claim_triage/contracts.py` `src/coldroute/claim_triage/engine.py` `src/coldroute/claim_triage/service.py` | `tests/test_claim_triage.py` |
| M6 证据送审 | 证据送审 | 按运单逐笔守恒与凭证指纹 | `src/coldroute/carrier_dossier/contracts.py` `src/coldroute/carrier_dossier/engine.py` `src/coldroute/carrier_dossier/service.py` | `tests/test_carrier_dossier.py` |
| M7 结案重算 | 结案撤回/更正账本与概率重算 | 版本围栏重放、边界重算、校准降级与排队分流 | `src/coldroute/settlement_recompute/contracts.py` `src/coldroute/settlement_recompute/engine.py` `src/coldroute/settlement_recompute/service.py` | `tests/test_settlement_recompute.py` |

## 边界与证据

| 编号 | 触发条件 | 风险 | 处理规则 | 位置 | 验证 |
|---|---|---|---|---|---|
| TRAP-23 | 交接精确到截点 | 产生错误的业务记录或评分 | 半开时段只归属一次 | `src/coldroute/handoff_scans/engine.py` | `tests/test_handoff_scans.py::test_half_open_handoff_assigns_boundary_to_next_carrier` |
| TRAP-14 | 同一运段同版冲突 | 产生错误的业务记录或评分 | 按运单保留歧义 | `src/coldroute/handoff_scans/engine.py` | `tests/test_handoff_scans.py::test_conflicting_equal_versions_wait_for_original_document` |
| TRAP-42 | 追加未成熟判决 | 产生错误的业务记录或评分 | 所有参数保持稳定 | `src/coldroute/liability_model/engine.py` | `tests/test_liability_model.py::test_after_cutoff_claim_cannot_change_any_fit_parameters` |
| TRAP-31 | 极端对数比 | 产生错误的业务记录或评分 | 递减指数避免上溢 | `src/coldroute/liability_model/engine.py` | `tests/test_liability_model.py::test_negative_logits_do_not_overflow` |
| TRAP-32 | 覆盖率与占比为常数 | 产生错误的业务记录或评分 | 中心化并设置最小方差尺度 | `src/coldroute/liability_model/engine.py` | `tests/test_liability_model.py::test_constant_coverage_and_concentration_keep_finite_scales` |
| TRAP-44 | 分布外样本 | 产生错误的业务记录或评分 | 不给出校准概率 | `src/coldroute/liability_model/engine.py` | `tests/test_liability_model.py::test_extreme_outside_range_is_abstained` |
| TRAP-43 | 留出集全负类 | 产生错误的业务记录或评分 | 保留空召回并对比 Brier | `src/coldroute/liability_model/engine.py` | `tests/test_liability_model.py::test_all_negative_recall_is_not_zero_or_falsely_perfect` |
| TRAP-19 | 临期且待补证 | 产生错误的业务记录或评分 | 先防止申诉失效 | `src/coldroute/claim_triage/engine.py` | `tests/test_claim_triage.py::test_expiring_claim_precedes_missing_evidence_independent_of_order` |
| TRAP-54 | 证据版本改变 | 产生错误的业务记录或评分 | 拒绝以旧指纹复用证据 | `src/coldroute/carrier_dossier/engine.py` | `tests/test_carrier_dossier.py::test_renumbering_policy_rekeys_evidence` |
| TRAP-61 | 更正后迟到旧版撤回 | 已撤销结论回流或新版被误撤 | 版本围栏：仅当前生效版本可撤回，旧版撤回忽略并留痕 | `src/coldroute/settlement_recompute/engine.py` | `tests/test_settlement_recompute.py::test_late_withdraw_of_superseded_version_cannot_revoke_correction` |
| TRAP-62 | 训练样本更新后沿用旧评分 | 已撤回结论带入新概率 | 用当前有效结案整体重算分布边界 | `src/coldroute/settlement_recompute/engine.py` | `tests/test_settlement_recompute.py::test_updated_training_sample_refits_boundary_and_recomputes_probability` |
| TRAP-63 | 校准折缺一类 | 单类校准给出系统性偏差 | 用未参与训练的有效双类结案回补校准 | `src/coldroute/settlement_recompute/engine.py` | `tests/test_settlement_recompute.py::test_missing_calibration_class_falls_back_to_untrained_two_class_closures` |
| TRAP-64 | 无双类结案可回补 | 停发全部概率耽误证据齐全索赔 | 停发概率，非临期转待补证、临期保留队列 | `src/coldroute/settlement_recompute/engine.py` | `tests/test_settlement_recompute.py::test_suspension_routes_non_urgent_to_pending_evidence_and_keeps_urgent` |
| TRAP-65 | 温偏证据不足仍给概率 | 证据缺口被概率掩盖 | 即使恢复校准也不公布概率，单独证据锁定 | `src/coldroute/settlement_recompute/engine.py` | `tests/test_settlement_recompute.py::test_disputed_claim_never_gets_probability_even_when_calibrated` |
