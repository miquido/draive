import pytest

from draive.models import ModelInputInvalid, request_building


def test_unsupported_capability_passes_through() -> None:
    error = NotImplementedError("unsupported")
    with pytest.raises(NotImplementedError) as raised:
        with request_building(provider="test", model="model"):
            raise error

    assert raised.value is error


@pytest.mark.parametrize(
    ("error", "reason"),
    (
        (KeyError(), "KeyError"),
        (ValueError("bad"), "bad"),
    ),
)
def test_other_errors_become_invalid_input(
    error: Exception,
    reason: str,
) -> None:
    def build() -> None:
        with request_building(provider="test", model="model"):
            raise error

    with pytest.raises(ModelInputInvalid) as raised:
        build()

    assert raised.value.reason == reason
    assert raised.value.provider == "test"
    assert raised.value.model == "model"
    assert raised.value.__cause__ is error
