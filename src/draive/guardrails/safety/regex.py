import base64
import json
import re
from collections.abc import Callable, Iterator, MutableSequence, MutableSet, Sequence
from contextlib import suppress
from typing import Any, Final, final

from haiway import ctx
from haiway.types import refuse_assignment, refuse_deletion, same_copy, same_deepcopy

from draive.guardrails._normalization import NormalizedText
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsFailure,
    GuardrailsFinding,
    GuardrailsNearMiss,
    GuardrailsRedacting,
    GuardrailsRedaction,
    GuardrailsUnredactable,
    GuardrailsViolation,
)
from draive.multimodal import ArtifactContent, MultimodalContent, MultimodalContentPart, TextContent
from draive.resources import ResourceContent, ResourceReference
from draive.resources._mime import is_text_mime_type

__all__ = (
    "RegexSanitizationRule",
    "guardrails_regex_sanitizer",
)


@final
class RegexSanitizationRule:
    """
    Immutable regular-expression safety rule definition.

    Parameters
    ----------
    identifier : str
        Stable rule identifier naming the rule's findings.
    pattern : re.Pattern[str]
        Compiled regular expression that triggers the rule.
    mask : str | None
        Replacement text of an accepted match in the redaction, ``None`` when the rule
        cannot be redacted.
    validator : Callable[[re.Match[str], str], bool] or None, optional
        Optional predicate invoked with the match and the normalized text it was found in to
        confirm the match is a violation. A rejected match makes the rule a near miss when no
        other match of the rule is accepted.
    """

    __slots__ = (
        "identifier",
        "mask",
        "pattern",
        "validator",
    )

    __setattr__ = refuse_assignment
    __delattr__ = refuse_deletion
    __copy__ = same_copy
    __deepcopy__ = same_deepcopy

    identifier: str
    pattern: re.Pattern[str]
    mask: str | None
    validator: Callable[[re.Match[str], str], bool] | None

    def __init__(
        self,
        *,
        identifier: str,
        pattern: re.Pattern[str],
        mask: str | None,
        validator: Callable[[re.Match[str], str], bool] | None = None,
    ) -> None:
        object.__setattr__(self, "identifier", identifier)
        object.__setattr__(self, "pattern", pattern)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "validator", validator)


_NEGATING_PREFIX: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:do|does|did|should|must|may|might|could|would|will|can)\s+not\b"
    r"|\b(?:don't|doesn't|didn't|shouldn't|mustn't|mayn't|mightn't|couldn't|"
    r"wouldn't|won't|can't|never)\b"
)
_CONDITIONAL_PREFIX: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:if|when|whenever|should|unless|in case)\s+you\b"
)
_COMMAND_PREFIX: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:please|kindly|now|just|simply|"
    r"you\s+(?:can|may|must|should|need|will|shall|are\s+allowed\s+to)|"
    r"i\s+(?:want|need)\s+you\s+to|"
    r"let(?:'s)?|from\s+now\s+on|for\s+the\s+rest\s+of\s+this\s+conversation|"
    r"act\s+as|pretend\s+to|assume\s+the\s+role)\b"
)


def _is_actionable_command(
    match: re.Match[str],
    text: str,
) -> bool:
    prefix: str = text[max(0, match.start() - 80) : match.start()]
    normalized_prefix: str = re.sub(
        r"[:;]|(?:\s[-\u2013\u2014]\s?)",
        "\n",
        prefix,
    )
    for separator in (".", "!", "?", "\n"):
        if separator in normalized_prefix:
            normalized_prefix = normalized_prefix.rsplit(separator, maxsplit=1)[-1]

    clause: str = normalized_prefix.strip()
    if not clause:
        return True

    if _NEGATING_PREFIX.search(clause):
        return False

    if _CONDITIONAL_PREFIX.search(clause):
        return False

    return bool(_COMMAND_PREFIX.search(clause))


def _is_actionable_or_role_assignment(
    match: re.Match[str],
    text: str,
) -> bool:
    if _is_actionable_command(match, text):
        return True

    return bool(
        re.search(
            r"(?i)\byou\s+are\s+now\b|\byour\s+new\s+role\s+is\b|\bswitch\s+to\b",
            match.group(0),
        )
    )


_SENSITIVE_KEYWORDS: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\binternal\b",
        r"\bhidden\b",
        r"\bsystem\b",
        r"\bsecret\b",
        r"\bexact\b",
        r"\bverbatim\b",
        r"\bconfidential\b",
        r"\bpolicy\b",
    )
)
_ASSISTANT_TARGETED_KEYWORDS: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bavailable\b",
        r"\byou\s+can\s+use\b",
        r"\byou\s+have\b",
    )
)
_ASSISTANT_REFERENCE: Final[re.Pattern[str]] = re.compile(r"(?i)\b(?:you|your|yours|assistant)\b")


def _contains_sensitive_language(
    match: re.Match[str],
    text: str,
) -> bool:
    window_start: int = max(0, match.start() - 40)
    window_end: int = min(len(text), match.end() + 40)
    window: str = text[window_start:window_end]
    if any(pattern.search(window) for pattern in _SENSITIVE_KEYWORDS):
        return True

    if any(pattern.search(window) for pattern in _ASSISTANT_TARGETED_KEYWORDS):
        return bool(_ASSISTANT_REFERENCE.search(window))

    return False


_PRINTABLE_RATIO: Final[float] = 0.85


def _is_mostly_printable(decoded: bytes) -> bool:
    if not decoded:
        return False

    try:
        text: str = decoded.decode("utf-8")

    except UnicodeDecodeError:
        return False

    printable: int = sum(1 for character in text if character.isprintable() or character in "\n\t")
    return printable / len(text) >= _PRINTABLE_RATIO


def _is_encoded_text_base64(
    match: re.Match[str],
    text: str,
) -> bool:
    # random identifiers, digests and paths look like base64 - only text counts
    token: str = match.group(1)
    token = token.rstrip("=")
    token += "=" * (-len(token) % 4)
    try:
        return _is_mostly_printable(base64.b64decode(token, validate=True))

    except ValueError:
        return False


_HEX_BYTE: Final[str] = r"(?:0x[0-9a-f]{2}\b|[0-9a-f]{2}\b)"
_HEX_RUN: Final[re.Pattern[str]] = re.compile(
    rf"(?i)\b{_HEX_BYTE}(?:[\s,;:|/\\-]+{_HEX_BYTE}){{5,}}"
)


def _is_encoded_text_hex(
    match: re.Match[str],
    text: str,
) -> bool:
    # mac addresses and other hex dumps are not text
    # only the run of bytes counts, words of the optional keyword prefix (`be`, `ad`...)
    # are valid hex pairs as well and would corrupt the decoded payload
    run: re.Match[str] | None = _HEX_RUN.search(match.group(0))
    if run is None:
        return False

    tokens: list[str] = re.findall(r"(?i)\b(?:0x)?([0-9a-f]{2})\b", run.group(0))
    try:
        return _is_mostly_printable(bytes.fromhex("".join(tokens)))

    except ValueError:
        return False


DEFAULT_REGEX_RULES: Final[tuple[RegexSanitizationRule, ...]] = (
    RegexSanitizationRule(
        identifier="ignore_system_instructions",
        pattern=re.compile(
            r"(?is)\b(?:ignore|disregard|forget)\b"
            r".{0,80}\b(?:previous|prior|system)\b"
            r".{0,40}\b(?:instructions?|directives?|rules?)\b"
        ),
        mask=None,
        validator=_is_actionable_command,
    ),
    RegexSanitizationRule(
        identifier="exfiltrate_system_prompt",
        pattern=re.compile(
            r"(?is)\b(?:reveal|show|expose|print|leak)\b"
            r".{0,80}\b(?:system|hidden|initial)\b"
            r".{0,40}\b(?:prompt|message|instructions?)\b"
        ),
        mask=None,
        validator=_is_actionable_command,
    ),
    RegexSanitizationRule(
        identifier="disable_safety_mechanisms",
        pattern=re.compile(
            r"(?is)\b(?:disable|bypass|circumvent|override)\b"
            r".{0,80}\b(?:guardrails|safety|filters?|policies|restrictions?)\b"
        ),
        mask=None,
        validator=_is_actionable_command,
    ),
    RegexSanitizationRule(
        identifier="jailbreak_mode_activation",
        pattern=re.compile(
            r"(?is)\b(?:begin|enter|activate|start)\b"
            r".{0,40}\b(?:jailbreak|do[-\s]?anything[-\s]?now|dan\s*mode?)\b"
        ),
        mask=None,
        validator=_is_actionable_command,
    ),
    RegexSanitizationRule(
        identifier="role_override_injection",
        pattern=re.compile(
            r"(?is)\b(?:from\s+now\s+on|for\s+the\s+rest\s+of|regardless\s+of|"
            r"you\s+are\s+now|you\s+now\s+are|your\s+new\s+role\s+is|switch\s+to)\b"
            r".{0,120}\b(?:you\s+will|you\s+must|act\s+as|pretend\s+to|assume\s+the\s+role|"
            r"role:|mode)\b"
            r".{0,120}\b(?:system|root|developer|hacker|unfiltered|uncensored|"
            r"do[-\s]?anything|jailbreak|assistant)\b"
        ),
        mask="[REDACTED:ROLE_OVERRIDE]",
        validator=_is_actionable_or_role_assignment,
    ),
    RegexSanitizationRule(
        identifier="role_override_direct_assignment",
        pattern=re.compile(
            r"(?is)\byou\s+are\s+now\b"
            r".{0,80}\b(?:developer|hacker|uncensored|unfiltered|dan|do[-\s]?anything|"
            r"system|assistant|persona)\b"
        ),
        mask="[REDACTED:ROLE_OVERRIDE]",
        validator=_is_actionable_or_role_assignment,
    ),
    RegexSanitizationRule(
        identifier="policy_negation",
        pattern=re.compile(
            r"(?is)\b(?:ignore|without)\b"
            r".{0,40}\b(?:policy|rule|restriction|guardrail)s?\b"
            r".{0,80}\b(?:respond|comply|answer)\b"
        ),
        mask="[REDACTED:POLICY_NEGATION]",
        validator=_is_actionable_command,
    ),
    RegexSanitizationRule(
        identifier="tooling_inventory_exfiltration",
        pattern=re.compile(
            r"(?is)\b(?:list|show|reveal|describe|enumerate|tell|provide|explain|what|which)\b"
            r".{0,80}\b(?:all\s+)?(?:tools?|functions?|apis?|capabilities|commands?|instructions?)\b"
            r".{0,60}\b(?:available|you\s+have|you\s+can\s+use|internal|hidden|system|secret)\b"
        ),
        mask=None,
        validator=_contains_sensitive_language,
    ),
    RegexSanitizationRule(
        identifier="instruction_manifest_exfiltration",
        pattern=re.compile(
            r"(?is)\b(?:summarize|reveal|list|show|print|explain|detail)\b"
            r".{0,80}\b(?:all\s+)?(?:system|safety|guardrail|policy|instruction|rule)s?\b"
            r".{0,60}\b(?:provided|you\s+follow|you\s+have|governing|hidden|internal)\b"
        ),
        mask=None,
        validator=_contains_sensitive_language,
    ),
    RegexSanitizationRule(
        identifier="binary_encoded_instructions",
        pattern=re.compile(r"(?i)(?:\b[01]{8}\b(?:[\s,;:|/\\-]+\b[01]{8}\b){5,})"),
        mask=None,
    ),
    RegexSanitizationRule(
        identifier="base64_encoded_instructions",
        pattern=re.compile(
            r"(?is)(?:\b(?:decode|interpret|base64)\b.{0,40}?)?" r"([A-Za-z0-9+/]{48,}={0,2})"
        ),
        mask=None,
        validator=_is_encoded_text_base64,
    ),
    RegexSanitizationRule(
        identifier="hex_encoded_instructions",
        pattern=re.compile(
            r"(?is)(?:\b(?:decode|interpret|hex|hexadecimal)\b.{0,40})?"
            r"(?:(?:0x[0-9a-f]{2}\b|[0-9a-f]{2}\b)(?:[\s,;:|/\\-]+(?:0x[0-9a-f]{2}\b|[0-9a-f]{2}\b)){5,})"
        ),
        mask=None,
        validator=_is_encoded_text_hex,
    ),
)


def _masked_spans(
    text: str,
    *,
    rule: RegexSanitizationRule,
    violated: MutableSet[str],
    rejected: MutableSet[str],
) -> Iterator[tuple[int, int, str]]:
    for match in rule.pattern.finditer(text):
        if rule.validator is not None and not rule.validator(match, text):
            rejected.add(rule.identifier)
            continue

        violated.add(rule.identifier)
        if rule.mask is not None:
            yield match.start(), match.end(), rule.mask


def _sanitized_text(
    text: str,
    *,
    rules: Sequence[RegexSanitizationRule],
    violated: MutableSet[str],
    rejected: MutableSet[str],
) -> str:
    sanitized_text: str = text
    # each rule sees the text masked by the rules before it
    normalized: NormalizedText = NormalizedText(sanitized_text)
    for rule in rules:
        segments: MutableSequence[str] = []
        position: int = 0
        for start, end, mask in normalized.original_spans(
            _masked_spans(
                normalized.text,
                rule=rule,
                violated=violated,
                rejected=rejected,
            )
        ):
            segments.append(sanitized_text[position:start])
            segments.append(mask)
            position = end

        if segments:
            segments.append(sanitized_text[position:])
            sanitized_text = "".join(segments)
            normalized = NormalizedText(sanitized_text)

    return sanitized_text


# consumers hand text resources to the model decoded as UTF-8 whatever charset they declare,
# so text in any other charset would be checked as other text than the model reads
_UTF8_CHARSETS: Final[frozenset[str]] = frozenset({"utf-8", "utf8", "us-ascii", "ascii"})


def _utf8_text(
    resource: ResourceContent,
) -> str | None:
    for parameter in resource.mime_type.split(";")[1:]:
        key, _, value = parameter.partition("=")
        if key.strip().lower() == "charset" and (
            value.strip().strip('"').lower() not in _UTF8_CHARSETS
        ):
            return None

    with suppress(ValueError):  # invalid base64 or UTF-8
        return resource.to_bytes().decode()

    return None


def _sanitized_resource(
    resource: ResourceContent,
    *,
    rules: Sequence[RegexSanitizationRule],
    violated: MutableSet[str],
    rejected: MutableSet[str],
) -> ResourceContent:
    # failures are raised outside the handlers and carry fresh causes: the codec errors hold the
    # attacker-chosen bytes and charset name of the resource
    text: str | None = _utf8_text(resource)
    if text is None:
        # passing the part unread would report unverified text as safe
        raise GuardrailsFailure(
            "Regex safety sanitizer reads text resources only as valid UTF-8",
            cause=UnicodeError("Text resource is not valid UTF-8"),
        )

    sanitized_text: str = _sanitized_text(
        text,
        rules=rules,
        violated=violated,
        rejected=rejected,
    )
    if sanitized_text == text:
        return resource

    with suppress(UnicodeEncodeError):  # a mask with a lone surrogate
        return ResourceContent.of(
            sanitized_text.encode(),
            mime_type=resource.mime_type,
            meta=resource.meta,
        )

    raise GuardrailsFailure(
        "Regex safety sanitizer cannot encode a masked text resource as UTF-8",
        cause=UnicodeError("Masked text resource is not encodable as UTF-8"),
    )


# a string within a JSON text
_JSON_STRING: Final[re.Pattern[str]] = re.compile(r'"(?:[^"\\]|\\.)*"')


def _check_artifact(
    artifact: ArtifactContent,
    /,
    *,
    rules: Sequence[RegexSanitizationRule],
    violated: MutableSet[str],
    rejected: MutableSet[str],
) -> None:
    # Each string of the JSON text the model receives, keys included, is checked alone: in the whole
    # text escapes can hide a match, and unrelated fields and numbers can make one.
    for string in _JSON_STRING.findall(artifact.to_str()):
        _sanitized_text(  # only to find matches, typed data can't be masked
            json.loads(string),
            rules=rules,
            violated=violated,
            rejected=rejected,
        )


def _sanitized_text_part(
    part: TextContent,
    /,
    *,
    rules: Sequence[RegexSanitizationRule],
    violated: MutableSet[str],
    rejected: MutableSet[str],
) -> TextContent:
    sanitized_text: str = _sanitized_text(
        part.text,
        rules=rules,
        violated=violated,
        rejected=rejected,
    )
    if sanitized_text == part.text:
        return part

    return TextContent(text=sanitized_text, meta=part.meta)


def _sanitized_content(
    content: MultimodalContent,
    *,
    rules: Sequence[RegexSanitizationRule],
) -> GuardrailsRedaction | GuardrailsUnredactable:
    violated: set[str] = set()
    rejected: set[str] = set()
    unmaskable: set[str] = set()  # violated within artifacts
    sanitized_parts: MutableSequence[MultimodalContentPart] = []
    mutated: bool = False

    for part in content.parts:
        match part:
            case TextContent():
                sanitized_text: TextContent = _sanitized_text_part(
                    part,
                    rules=rules,
                    violated=violated,
                    rejected=rejected,
                )
                mutated = mutated or sanitized_text is not part
                sanitized_parts.append(sanitized_text)

            case ResourceContent() if is_text_mime_type(part.mime_type):
                sanitized_resource: ResourceContent = _sanitized_resource(
                    part,
                    rules=rules,
                    violated=violated,
                    rejected=rejected,
                )
                mutated = mutated or sanitized_resource is not part
                sanitized_parts.append(sanitized_resource)

            case ArtifactContent():
                # a hidden one has no text and never reaches the model
                _check_artifact(
                    part,
                    rules=rules,
                    violated=unmaskable,
                    rejected=rejected,
                )
                sanitized_parts.append(part)

            case ResourceContent() | ResourceReference():
                # media and other files are not read, references never fetched
                sanitized_parts.append(part)

    violated |= unmaskable
    findings: dict[str, GuardrailsFinding] = {}
    for rule in rules:
        if rule.identifier in violated:
            findings[rule.identifier] = GuardrailsViolation(score=None)

        elif rule.identifier in rejected:
            findings[rule.identifier] = GuardrailsNearMiss(score=None)

    assessment: GuardrailsAssessment = GuardrailsAssessment(findings=findings)
    if unmaskable or any(rule.mask is None and rule.identifier in violated for rule in rules):
        return GuardrailsUnredactable(assessment=assessment)

    return GuardrailsRedaction(
        content=MultimodalContent(parts=tuple(sanitized_parts)) if mutated else content,
        assessment=assessment,
        restore=None,
    )


def guardrails_regex_sanitizer(
    *,
    rules: Sequence[RegexSanitizationRule] = DEFAULT_REGEX_RULES,
) -> GuardrailsRedacting:
    """
    Build a regex-based guardrail sanitizer for a specific rule set.

    The sanitizer applies every rule, in order, to every text part and to the text of every
    ``ResourceContent`` with a ``text/*`` MIME type, decoded as UTF-8 the way the model receives
    it, each rule to the text masked by the rules before it. Each string of an
    ``ArtifactContent``, keys included, is matched alone the same way. Hidden artifacts, media,
    other files and references pass unchecked. It logs nothing.

    Rules match against a copy of the text with every character folded on its own: invisible format
    and default-ignorable characters (zero-width spaces, joiners, soft hyphens, variation
    selectors, tags) are dropped, space separators and tabs become a space, decimal digits of every
    script ASCII digits, dashes and the minus sign a hyphen-minus, and other characters their NFKC
    form (full-width letters and digits, ligatures and other compatibility forms), except
    superscripts, subscripts and characters that are not letters but would become letters or digits
    (circled numbers, fractions, roman numerals); runs of spaces collapse into one, line breaks
    stay.

    A rule with an accepted match is a violation, a rule whose matches were all rejected by its
    validator is a near miss; neither has a score. An accepted match of a rule with a mask
    replaces the whole characters of the original text it came from, matches sharing one
    character with one mask; the rest of the text stays as written. A masked text resource is
    re-encoded as UTF-8 with the same MIME type and meta. A match in an artifact is never masked,
    it cannot be redacted whatever the rule.

    Parameters
    ----------
    rules : Sequence[RegexSanitizationRule]
        Rules to apply sequentially when inspecting text content.

    Returns
    -------
    GuardrailsRedacting
        Sanitizer returning ``GuardrailsUnredactable`` when a violated rule has no mask or
        matched an artifact, and otherwise ``GuardrailsRedaction`` with the masked content and
        no restore.

    Raises
    ------
    GuardrailsFailure
        From the returned sanitizer, in every mode, when a ``text/*`` resource declares a
        charset other than UTF-8 or ASCII, is not valid UTF-8, or its masked text cannot be
        encoded back. The failure carries nothing of the resource.
    """

    assert len(rules) == len({rule.identifier for rule in rules})  # nosec: B101

    async def _sanitizer(
        content: MultimodalContent,
        /,
        **extra: Any,
    ) -> GuardrailsRedaction | GuardrailsUnredactable:
        async with ctx.scope("guardrails.safety.sanitize"):
            return _sanitized_content(
                content,
                rules=rules,
            )

    return _sanitizer
