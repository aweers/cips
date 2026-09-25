"""Unit tests for countdown_v1's pure arithmetic verification."""

from countdown_v1.verify import (
    extract_and_verify,
    extract_boxed_and_verify,
    extract_last_tag,
    verify_expression,
)


def test_verify_expression_correct():
    assert verify_expression("3 * 4 - 2", [3, 4, 2], 10)


def test_verify_expression_wrong_target():
    assert not verify_expression("3 + 4 + 2", [3, 4, 2], 10)


def test_verify_expression_reuses_number():
    # only one 3 is available; the expression uses it twice.
    assert not verify_expression("3 + 3 + 4", [3, 4, 2], 10)


def test_verify_expression_negative_intermediate():
    # 3 - 4 is negative, even though the final result would be positive.
    assert not verify_expression("3 - 4 + 2", [3, 4, 2], 1)


def test_verify_expression_non_integer_intermediate():
    assert not verify_expression("3 / 4", [3, 4], 1)


def test_verify_expression_uses_foreign_number():
    assert not verify_expression("3 + 5", [3, 4], 8)


def test_verify_expression_rejects_non_ascii():
    assert not verify_expression("3 × 4", [3, 4], 12)


def test_verify_expression_allows_unused_numbers():
    # not every number needs to be used.
    assert verify_expression("3 + 4", [3, 4, 2], 7)


def test_extract_last_tag_picks_last_occurrence():
    text = "<answer>1 + 1</answer> junk <answer>3 * 4 - 2</answer>"
    assert extract_last_tag(text, "answer") == "3 * 4 - 2"
    assert extract_and_verify(text, "answer", [3, 4, 2], 10) == "3 * 4 - 2"


def test_extract_last_tag_missing():
    assert extract_last_tag("no tags here", "answer") is None


def test_extract_boxed_and_verify_round_trip():
    text = "<think>3*4-2=10</think>Therefore, \\boxed{3 * 4 - 2}."
    assert extract_boxed_and_verify(text, [3, 4, 2], 10) == "3 * 4 - 2"
    assert extract_boxed_and_verify("Work. \\boxed{3 * 4 - 2}", [3, 4, 2], 10) == "3 * 4 - 2"


def test_extract_boxed_and_verify_rejects_invalid_responses():
    assert extract_boxed_and_verify("\\boxed{3 + 4 + 2}", [3, 4, 2], 10) is None
    assert extract_boxed_and_verify("<think>\\boxed{3 * 4 - 2}", [3, 4, 2], 10) is None
