from collections.abc import Iterable, Iterator, Sequence

__all__ = (
    "masked",
    "occurrences",
    "redacted",
)


def redacted[Text: (str, bytes)](
    text: Text,
    secrets: Sequence[Text],
    /,
    *,
    mask: Text,
) -> Text:
    """Replace every occurrence of the secrets, empty ones ignored, with the mask.

    Secrets can overlap or contain one another, so the spans of all their occurrences are merged
    and each merged span is replaced once - one replaced first could break a match of another.
    """
    return masked(text, occurrences(text, secrets), mask=mask)


def occurrences[Text: (str, bytes)](
    text: Text,
    secrets: Sequence[Text],
    /,
) -> list[tuple[int, int]]:
    # every occurrence, overlapping ones included, as a start and an end
    spans: list[tuple[int, int]] = []
    for secret in secrets:
        if not secret:  # an empty one would be found everywhere
            continue

        start: int = text.find(secret)
        while start >= 0:
            spans.append((start, start + len(secret)))
            start = text.find(secret, start + 1)

    return spans


def masked[Text: (str, bytes)](
    text: Text,
    spans: Iterable[tuple[int, int]],
    /,
    *,
    mask: Text,
) -> Text:
    # each merged span is replaced once
    return mask.join(_unmasked(text, spans))


def _unmasked[Text: (str, bytes)](
    text: Text,
    spans: Iterable[tuple[int, int]],
    /,
) -> Iterator[Text]:
    # the parts around the spans, overlapping and adjacent spans are merged
    position: int = 0  # the beginning of the part before the merged span
    merged: tuple[int, int] | None = None
    for start, end in sorted(spans):
        if merged is not None and start <= merged[1]:
            merged = (merged[0], max(merged[1], end))
            continue

        if merged is not None:
            yield text[position : merged[0]]
            position = merged[1]

        merged = (start, end)

    if merged is None:
        yield text

    else:
        yield text[position : merged[0]]
        yield text[merged[1] :]
