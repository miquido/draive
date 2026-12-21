import pytest

from draive.models import ModelOutputLimit


@pytest.mark.parametrize(
    ("max_output_tokens", "message"),
    (
        (32, "Exceeded output limit of 32 tokens for test-model model provided by test"),
        (None, "Exceeded output limit for test-model model provided by test"),
    ),
)
def test_output_limit_reports_the_budget_only_when_known(
    max_output_tokens: int | None,
    message: str,
) -> None:
    error = ModelOutputLimit(
        provider="test",
        model="test-model",
        max_output_tokens=max_output_tokens,
    )

    assert error.max_output_tokens == max_output_tokens
    assert str(error) == message
