import math

__all__ = (
    "not_negative_number",
    "positive_integer",
    "positive_number",
)


def not_negative_number(
    value: float,
) -> float:
    if not math.isfinite(value) or value < 0:
        raise ValueError("Value has to be a finite number which is not negative")

    return value


def positive_number(
    value: float,
) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Value has to be a finite positive number")

    return value


def positive_integer(
    value: int,
) -> int:
    if value < 1:
        raise ValueError("Value has to be at least 1")

    return value
