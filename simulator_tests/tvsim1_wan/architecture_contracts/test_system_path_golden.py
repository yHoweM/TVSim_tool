"""Acceptance gate for the independent system-path golden schedule."""

from model_validation.runners.tvsim1_wan.run_system_path_golden_validation import run_validation


def test_system_path_matches_independent_max_plus_schedule() -> None:
    evidence = run_validation()
    assert evidence["all_exact"], evidence["cases"]
    assert {case["case"] for case in evidence["cases"]} == {
        "parallel_banks",
        "single_credit_single_bank",
    }
