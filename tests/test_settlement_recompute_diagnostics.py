from math import inf, nan

from coldroute.settlement_recompute.diagnostics import (
    GROUP,
    MEASURE,
    REFERENCE,
    THRESHOLD,
    report,
    summarize,
)


def observations(values, group="待补证"):
    return [
        {REFERENCE: f"CL-{index}", GROUP: group, MEASURE: value}
        for index, value in enumerate(values)
    ]


def test_recompute_empty_stage_has_explicit_totals():
    result = report({"records": []})
    assert result["有效"] == 0 and result["未知"] == 0
    assert result["明细"] == []


def test_suspended_probabilities_count_as_unknown_not_zero():
    result = report({"records": observations([None, inf, nan, True, "0.8"])})
    assert result["有效"] == 0 and result["未知"] == 5
    assert result["明细"][0]["median"] is None


def test_high_probability_cohort_uses_open_threshold_range():
    cohort = summarize(observations([THRESHOLD - 0.1, THRESHOLD, THRESHOLD + 0.1]))[0]
    assert cohort.median == THRESHOLD and cohort.at_risk == 1
    assert cohort.critical_references == ("CL-2",)


def test_routing_groups_keep_counts_conserved():
    source = observations([0.9, 0.8], "复核已排") + observations([None, None], "待补证")
    result = report({"records": source})
    assert result["有效"] == 2 and result["未知"] == 2
    assert len(result["明细"]) == 2
