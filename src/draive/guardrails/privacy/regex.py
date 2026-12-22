import re
import string
from collections.abc import Callable, Iterator, Mapping, MutableSequence, MutableSet, Sequence, Set
from itertools import accumulate
from typing import Any, NamedTuple

from draive.guardrails._normalization import NormalizedText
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
_ASCII_ALNUM: frozenset[str] = frozenset(string.ascii_letters + string.digits)

_EMAIL: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]++@[A-Za-z0-9-]++(?:\.[A-Za-z0-9-]++)*\.[A-Za-z]{2,}"
    # a trailing dot ending a sentence is not a further character of the domain
    r"(?![A-Za-z0-9-]|\.[A-Za-z0-9-])"
)
# cards and IBANs are found as maximal runs of groups, each run matched once and never
# backtracked; candidates are the parts of a run from a group boundary to a group boundary
_IBAN_RUN: re.Pattern[str] = re.compile(r"[A-Z0-9]++(?: [A-Z0-9]++)*+")
_IBAN_GROUP: re.Pattern[str] = re.compile(r"[A-Z0-9]+")
_IBAN_HEAD: re.Pattern[str] = re.compile(r"[A-Z]{2}[0-9]{2}")
_CARD_RUN: re.Pattern[str] = re.compile(r"[0-9]++(?:[ -][0-9]++)*+")
_CARD_GROUP: re.Pattern[str] = re.compile(r"[0-9]+")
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


# a doubled digit with its digits summed
_LUHN_DOUBLED: dict[int, int] = str.maketrans("0123456789", "0246813579")
# letters count as 10 to 35
_IBAN_LETTERS: dict[int, str] = str.maketrans(
    {letter: str(value) for value, letter in enumerate(string.ascii_uppercase, start=10)}
)


def _luhn_valid(digits: str) -> bool:
    reversed_digits: str = digits[::-1]
    # every second digit from the right is doubled; the code of an ASCII digit is 48 + digit
    summed: bytes = (reversed_digits[::2] + reversed_digits[1::2].translate(_LUHN_DOUBLED)).encode()
    return (sum(summed) - 48 * len(summed)) % 10 == 0


def _iban_valid(compact: str) -> bool:
    return int((compact[4:] + compact[:4]).translate(_IBAN_LETTERS)) % 97 == 1


class _Matched(NamedTuple):
    # every candidate is a violation: emails and phone numbers have no check digits
    rule: str
    label: str
    candidates: Callable[[str], Iterator[tuple[int, int]]]


class _Checked(NamedTuple):
    rule: str
    label: str
    run: re.Pattern[str]
    group: re.Pattern[str]
    # what a candidate starts with
    head: re.Pattern[str]
    # characters of a candidate without its separators
    lengths: range
    # takes the candidate without its separators
    verified: Callable[[str], bool]


# detection order: each span goes to the first category reporting it as a violation
_CATEGORIES: tuple[_Matched | _Checked, ...] = (
    _Matched(
        rule="pii:email",
        label="EMAIL",
        candidates=_pattern_candidates(_EMAIL),
    ),
    _Checked(
        rule="pii:iban",
        label="IBAN",
        run=_IBAN_RUN,
        group=_IBAN_GROUP,
        head=_IBAN_HEAD,
        lengths=range(5, 35),
        verified=_iban_valid,
    ),
    _Checked(
        rule="pii:card",
        label="CARD",
        run=_CARD_RUN,
        group=_CARD_GROUP,
        head=_CARD_GROUP,
        lengths=range(12, 20),
        verified=_luhn_valid,
    ),
    _Matched(
        rule="pii:phone",
        label="PHONE",
        candidates=_phone_candidates,
    ),
)

_PLACEHOLDER: re.Pattern[str] = re.compile(
    rf"\[(?:{'|'.join(category.label for category in _CATEGORIES)})_[1-9][0-9]*\]"
)


def _run_candidates(
    text: str,
    run: re.Match[str],
    category: _Checked,
) -> Iterator[tuple[int, int, str]]:
    # every part of the run from a group boundary to a group boundary within the lengths, with
    # its head, and not adjacent to a further ASCII letter or digit; at most lengths.stop - 1
    # parts start at each group, so the search stays linear in the run length
    groups: Sequence[tuple[int, int]] = [
        group.span() for group in category.group.finditer(text, run.start(), run.end())
    ]
    compact: str = "".join(text[start:end] for start, end in groups)
    offsets: Sequence[int] = list(accumulate((end - start for start, end in groups), initial=0))
    first: int = 1 if run.start() > 0 and text[run.start() - 1] in _ASCII_ALNUM else 0
    stop: int = len(groups) - (1 if text[run.end() : run.end() + 1] in _ASCII_ALNUM else 0)
    for head in range(first, stop):
        if category.head.match(text, *groups[head]) is None:
            continue

        for tail in range(head + 1, stop + 1):
            length: int = offsets[tail] - offsets[head]
            if length >= category.lengths.stop:
                break

            if length in category.lengths:
                yield groups[head][0], groups[tail - 1][1], compact[offsets[head] : offsets[tail]]


def _checked_spans(
    text: str,
    category: _Checked,
    *,
    claimed: bytearray,
    missed: MutableSet[str],
) -> Iterator[tuple[int, int]]:
    for run in category.run.finditer(text):
        checked: bool = False
        # the union of the passing candidates: overlapping or touching ones merge into one span,
        # so a candidate passing by chance next to a real number cannot leave a part of it open;
        # candidates come in order of their start, so the span merged last is the only open one
        merged: tuple[int, int] | None = None
        for start, end, value in _run_candidates(text, run, category):
            if 1 in claimed[start:end]:
                continue  # an earlier category reported this span

            checked = True
            if not category.verified(value):
                continue

            if merged is None:
                merged = (start, end)

            elif start <= merged[1]:
                merged = (merged[0], max(merged[1], end))

            else:
                yield merged
                merged = (start, end)

        if merged is not None:
            yield merged

        elif checked:
            missed.add(category.rule)  # no candidate of the run passed, left unredacted


def _detected_spans(
    original: str,
    *,
    violated: MutableSet[str],
    missed: MutableSet[str],
) -> Sequence[tuple[int, int, _Matched | _Checked]]:
    normalized: NormalizedText = NormalizedText(original)
    text: str = normalized.text
    # only violations claim their span: text failing a check stays open to later categories
    claimed: bytearray = bytearray(len(text))
    spans: MutableSequence[tuple[int, int, _Matched | _Checked]] = []
    for category in _CATEGORIES:
        violations: Iterator[tuple[int, int]]
        match category:
            case _Matched():
                violations = category.candidates(text)

            case _Checked():
                violations = _checked_spans(text, category, claimed=claimed, missed=missed)

        for start, end in violations:
            if 1 in claimed[start:end]:
                continue  # an earlier category or candidate reported this span

            claimed[start:end] = b"\x01" * (end - start)
            violated.add(category.rule)
            spans.append((start, end, category))

    original_spans: MutableSequence[tuple[int, int, _Matched | _Checked]] = []
    for start, end, category in sorted(spans, key=lambda span: span[0]):
        original_start, original_end = normalized.original_span(start, end)
        if original_spans and original_start < original_spans[-1][1]:
            # both spans end inside one character expanding to several, they share it
            original_spans[-1] = (original_spans[-1][0], original_end, original_spans[-1][2])

        else:
            original_spans.append((original_start, original_end, category))

    return original_spans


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
    order: a span one category reports as a violation is not checked by the later ones. A
    card number must pass the Luhn check and an IBAN its mod-97 check. Cards and IBANs are
    checked as runs of groups and as every part of such a run from a group boundary to a
    group boundary; the union of the passing parts is the violation, overlapping or touching
    parts merged into one span with one placeholder. A run with no passing part is a near
    miss, stays unredacted and is still checked by the later categories. Findings have no
    score.

    Matching runs on a copy of each text with every character NFKC-normalized on its own
    (full-width digits and letters, ligatures and other compatibility forms become their
    plain forms), every Unicode space separator an ASCII space and runs of spaces collapsed
    into one. A violation redacts the whole characters of the original text it came from;
    spans sharing one character become one span. Text outside violations stays as written.

    Every violation is replaced by a numbered placeholder such as ``[EMAIL_1]``, counted per
    category in order of first occurrence and skipping placeholders the content already
    holds; values written the same share a placeholder. The returned restore puts the original
    values back in place of its own placeholders and leaves everything else unchanged; it is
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
