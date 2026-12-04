from math import isfinite


def nonempty(value: str) -> str:
    if not value.strip():
        raise ValueError("Value must not be empty")
    return value


def positive_number(value: float) -> float:
    if not isfinite(value) or value <= 0:
        raise ValueError("Value has to be finite and positive")
    return value


def positive_integer(value: int) -> int:
    if value <= 0:
        raise ValueError("Value has to be positive")
    return value
