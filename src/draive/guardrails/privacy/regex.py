import re
from collections.abc import Callable, Iterator, Mapping, MutableSequence, MutableSet, Sequence, Set
from typing import Any, NamedTuple

from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsFailure,
    GuardrailsFinding,
    GuardrailsNearMiss,
    GuardrailsRedacting,
    GuardrailsRedaction,
    GuardrailsRestoring,
    GuardrailsViolation,
)
from draive.multimodal import MultimodalContent, TextContent

__all__ = ("guardrails_regex_pii_detector",)

# Patterns cannot backtrack catastrophically: every quantifier is bounded or consumes each
# character in exactly one way, and the lookbehinds stop attempts inside a run of characters.
# Adjacency is checked against ASCII letters and digits, so that text without spaces between
# words (e.g. CJK) does not hide a number.

_EMAIL: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]++@[A-Za-z0-9-]++(?:\.[A-Za-z0-9-]++)*\.[A-Za-z]{2,}"
    # a trailing dot ending a sentence is not a further character of the domain
    r"(?![A-Za-z0-9-]|\.[A-Za-z0-9-])"
)
_IBAN: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}[0-9]{2}(?: ?[A-Z0-9]){1,30}(?![A-Za-z0-9])"
)
_CARD: re.Pattern[str] = re.compile(r"(?<![A-Za-z0-9])[0-9](?:[ -]?[0-9]){11,18}(?![A-Za-z0-9])")
# digits of a phone number: E.164 allows at most 15, a national number has at least 9
_NATIONAL_DIGITS: range = range(9, 16)
_INTERNATIONAL_DIGITS: range = range(8, 16)


def _digit_run(digits: range) -> str:
    return rf"[0-9](?:[ .-]?[0-9]){{{digits.start - 1},{digits.stop - 2}}}"


_PHONE: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9])"
    rf"(?:\+{_digit_run(_INTERNATIONAL_DIGITS)}|{_digit_run(_NATIONAL_DIGITS)})"
    r"(?![A-Za-z0-9])"
)
# a number with one group in parentheses; its digits are counted by _phone_candidates
_PHONE_GROUPED: re.Pattern[str] = re.compile(
    rf"(?<![A-Za-z0-9])\+?(?:{_digit_run(range(1, 16))}[ .-]?)?"
    r"\([0-9]{1,15}\)"
    rf"(?:[ .-]?{_digit_run(range(1, 16))})?"
    r"(?![A-Za-z0-9])"
)


def _pattern_candidates(
    pattern: re.Pattern[str],
) -> Callable[[str], Iterator[tuple[int, int]]]:
    def candidates(text: str) -> Iterator[tuple[int, int]]:
        for match in pattern.finditer(text):
            yield match.span()

    return candidates


def _phone_candidates(text: str) -> Iterator[tuple[int, int]]:
    for match in _PHONE_GROUPED.finditer(text):
        number: str = match.group()
        digits: int = sum(character in "0123456789" for character in number)
        if digits in (_INTERNATIONAL_DIGITS if number.startswith("+") else _NATIONAL_DIGITS):
            yield match.span()

    for match in _PHONE.finditer(text):
        yield match.span()


def _unchecked(candidate: str) -> bool:
    return True  # emails and phone numbers have no check digits


def _luhn_valid(candidate: str) -> bool:
    checksum: int = 0
    for position, character in enumerate(reversed(candidate.replace(" ", "").replace("-", ""))):
        digit: int = int(character)
        # every second digit from the right is doubled and its digits summed
        checksum += sum(divmod(digit * 2, 10)) if position % 2 else digit

    return checksum % 10 == 0


def _iban_valid(candidate: str) -> bool:
    compact: str = candidate.replace(" ", "")
    # letters count as 10 to 35, as int(character, 36) maps them
    rearranged: str = "".join(str(int(character, 36)) for character in compact[4:] + compact[:4])
    return int(rearranged) % 97 == 1


class _Category(NamedTuple):
    rule: str
    label: str
    candidates: Callable[[str], Iterator[tuple[int, int]]]
    verified: Callable[[str], bool]


# detection order: each span goes to the first category reporting it
_CATEGORIES: tuple[_Category, ...] = (
    _Category(
        rule="pii:email",
        label="EMAIL",
        candidates=_pattern_candidates(_EMAIL),
        verified=_unchecked,
    ),
    _Category(
        rule="pii:iban",
        label="IBAN",
        candidates=_pattern_candidates(_IBAN),
        verified=_iban_valid,
    ),
    _Category(
        rule="pii:card",
        label="CARD",
        candidates=_pattern_candidates(_CARD),
        verified=_luhn_valid,
    ),
    _Category(
        rule="pii:phone",
        label="PHONE",
        candidates=_phone_candidates,
        verified=_unchecked,
    ),
)

_PLACEHOLDER: re.Pattern[str] = re.compile(
    rf"\[(?:{'|'.join(category.label for category in _CATEGORIES)})_[1-9][0-9]*\]"
)


def _detected_spans(
    text: str,
    *,
    violated: MutableSet[str],
    missed: MutableSet[str],
) -> Sequence[tuple[int, int, _Category]]:
    claimed: bytearray = bytearray(len(text))
    spans: MutableSequence[tuple[int, int, _Category]] = []
    for category in _CATEGORIES:
        for start, end in category.candidates(text):
            if 1 in claimed[start:end]:
                continue  # an earlier category reported this span

            claimed[start:end] = b"\x01" * (end - start)
            if category.verified(text[start:end]):
                violated.add(category.rule)
                spans.append((start, end, category))

            else:
                missed.add(category.rule)  # failed its check, left unredacted

    return sorted(spans, key=lambda span: span[0])


def _restoring(
    originals: Mapping[str, str],
) -> GuardrailsRestoring:
    def original(match: re.Match[str]) -> str:
        return originals.get(match.group(), match.group())

    async def restore(
        content: MultimodalContent,
        /,
    ) -> MultimodalContent:
        return MultimodalContent(
            parts=tuple(
                TextContent(
                    text=_PLACEHOLDER.sub(original, part.text),
                    meta=part.meta,
                )
                if isinstance(part, TextContent)
                else part
                for part in content.parts
            )
        )

    return restore


def _text_parts(
    content: MultimodalContent,
) -> tuple[TextContent, ...]:
    texts: MutableSequence[TextContent] = []
    for part in content.parts:
        if not isinstance(part, TextContent):
            # passing a part unchecked would report unverified content as free of personal data
            raise GuardrailsFailure(
                f"Regex PII detector supports only text, got {type(part).__name__}",
                cause=TypeError(f"Unsupported content part: {type(part).__name__}"),
            )

        texts.append(part)

    return tuple(texts)


def _redacted(
    content: MultimodalContent,
) -> GuardrailsRedaction:
    texts: tuple[TextContent, ...] = _text_parts(content)
    occupied: Set[str] = {
        placeholder for text in texts for placeholder in _PLACEHOLDER.findall(text.text)
    }
    violated: set[str] = set()
    missed: set[str] = set()
    numbers: dict[str, int] = {}
    placeholders: dict[tuple[str, str], str] = {}
    originals: dict[str, str] = {}
    redacted_parts: MutableSequence[TextContent] = []

    for text in texts:
        segments: MutableSequence[str] = []
        position: int = 0
        for start, end, category in _detected_spans(
            text.text,
            violated=violated,
            missed=missed,
        ):
            value: str = text.text[start:end]
            placeholder: str | None = placeholders.get((category.label, value))
            if placeholder is None:
                number: int = numbers.get(category.label, 1)
                # skip placeholders the content already holds, so restore leaves them as they are
                while f"[{category.label}_{number}]" in occupied:
                    number += 1

                placeholder = f"[{category.label}_{number}]"
                numbers[category.label] = number + 1
                placeholders[(category.label, value)] = placeholder
                originals[placeholder] = value

            segments.append(text.text[position:start])
            segments.append(placeholder)
            position = end

        segments.append(text.text[position:])
        redacted_parts.append(
            TextContent(
                text="".join(segments),
                meta=text.meta,
            )
        )

    findings: dict[str, GuardrailsFinding] = {}
    for category in _CATEGORIES:
        if category.rule in violated:
            findings[category.rule] = GuardrailsViolation(score=None)

        elif category.rule in missed:
            findings[category.rule] = GuardrailsNearMiss(score=None)

    if not originals:
        return GuardrailsRedaction(
            content=content,
            assessment=GuardrailsAssessment(findings=findings),
            restore=None,
        )

    return GuardrailsRedaction(
        content=MultimodalContent(parts=tuple(redacted_parts)),
        assessment=GuardrailsAssessment(findings=findings),
        restore=_restoring(originals),
    )


def guardrails_regex_pii_detector() -> GuardrailsRedacting:
    """Build the regex detector of personal data for ``GuardrailsPrivacy``.

    The detector finds emails (``pii:email``), IBANs (``pii:iban``), payment card numbers
    (``pii:card``) and phone numbers (``pii:phone``) in the text parts of the content, in that
    order: a span reported by one category is not checked by the later ones. A card number
    must pass the Luhn check and an IBAN its mod-97 check; a candidate failing its check is a
    near miss and stays unredacted. Findings have no score.

    Every violation is replaced by a numbered placeholder such as ``[EMAIL_1]``, counted per
    category in order of first occurrence and skipping placeholders the content already
    holds; equal values share a placeholder. The returned restore puts the original values
    back in place of its own placeholders and leaves everything else unchanged; it is
    ``None`` when nothing was redacted. The detector never logs or records content.

    Returns
    -------
    GuardrailsRedacting
        Detector returning ``GuardrailsRedaction`` with the redacted content.

    Raises
    ------
    GuardrailsFailure
        From the returned detector, when the content has a part other than text, in every
        mode.
    """

    async def detector(
        content: MultimodalContent,
        /,
        **extra: Any,
    ) -> GuardrailsRedaction:
        return _redacted(content)

    return detector
