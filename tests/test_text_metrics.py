import pytest

from speech_restore.training import (
    aggregate_error_rates,
    error_counts,
    normalize_asr_text,
    paired_bootstrap_error_reduction,
)


def test_normalization_and_error_rates() -> None:
    assert normalize_asr_text("Hello, WORLD!") == "hello world"
    record = error_counts("the red fox", "the fox")
    assert record["word_errors"] == 1
    assert aggregate_error_rates([record])["wer"] == pytest.approx(1 / 3)


def test_normalization_verbalizes_numerals_and_strips_outer_quotes() -> None:
    assert normalize_asr_text('"I got in about ten minutes ago.') == "i got in about ten minutes ago"
    assert normalize_asr_text("I got in about 10 minutes ago.") == "i got in about ten minutes ago"
    assert normalize_asr_text("'Now, here's a thing worth your looking at!") == (
        "now here's a thing worth your looking at"
    )
    assert normalize_asr_text("0, 2, 19, 25, 100, 305, 1,234") == (
        "zero two nineteen twenty five one hundred three hundred five one thousand two hundred thirty four"
    )
    # Matching numeral ("10" vs "ten") yields 0 errors, while a hallucinated number ("2" vs "ten") yields 1 error
    exact = error_counts('"I got in about ten minutes ago.', "I got in about 10 minutes ago.")
    assert exact["word_errors"] == 0
    assert exact["character_errors"] == 0

    wrong = error_counts('"I got in about ten minutes ago.', "I got in about 2 minutes ago.")
    assert wrong["word_errors"] == 1
    assert wrong["reference_words"] == 7

    outer_quote = error_counts(
        "'Now, here's a thing worth your looking at!",
        "Now here's a thing worth your looking at.",
    )
    assert outer_quote["word_errors"] == 0
    assert outer_quote["character_errors"] == 0


def test_paired_bootstrap_is_positive_when_correct_has_fewer_errors() -> None:
    correct = []
    comparison = []
    for index in range(12):
        shared = {"id": str(index), "reference_words": 4, "reference_characters": 12}
        correct.append({**shared, "word_errors": 0, "character_errors": 0})
        comparison.append({**shared, "word_errors": 1, "character_errors": 2})
    result = paired_bootstrap_error_reduction(correct, comparison, seed=7, samples=100)
    assert result["wer_absolute_reduction"] == pytest.approx(0.25)
    assert result["wer_absolute_reduction_ci95"][0] > 0
    assert result["cer_absolute_reduction_ci95"][0] > 0


def test_paired_bootstrap_rejects_mismatched_ids() -> None:
    first = [{"id": "a", "word_errors": 0, "character_errors": 0, "reference_words": 1, "reference_characters": 1}]
    second = [{"id": "b", "word_errors": 0, "character_errors": 0, "reference_words": 1, "reference_characters": 1}]
    with pytest.raises(ValueError):
        paired_bootstrap_error_reduction(first, second, seed=1)
