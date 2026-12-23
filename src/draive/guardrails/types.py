from collections.abc import Mapping
from typing import Any, Literal, Protocol, runtime_checkable

from haiway import Meta, MetaValues, State

from draive.multimodal import MultimodalContent

__all__ = (
    "GuardrailsAssessment",
    "GuardrailsException",
    "GuardrailsFailure",
    "GuardrailsFinding",
    "GuardrailsMode",
    "GuardrailsNearMiss",
    "GuardrailsProtectedContent",
    "GuardrailsRedacting",
    "GuardrailsRedactingMode",
    "GuardrailsRedaction",
    "GuardrailsRestoring",
    "GuardrailsScore",
    "GuardrailsUnredactable",
    "GuardrailsViolation",
)


class GuardrailsException(Exception):
    __slots__ = ("meta",)

    def __init__(
        self,
        *args: object,
        meta: Meta | MetaValues | None = None,
    ) -> None:
        super().__init__(*args)
        self.meta: Meta = Meta.of(meta)


class GuardrailsFailure(GuardrailsException):
    """Raised when a guardrails backend fails, leaving the content unchecked.

    When a backend raises any other exception the message names only its type, as the text
    of the error can quote the checked content. The error is not chained either, which
    keeps it out of logged tracebacks.

    Parameters
    ----------
    *args : object
        Exception message parts, which can be logged and must not quote the content.
    cause : Exception
        The original error, for a failed evaluation of ``GuardrailsQualityVerification.of``
        a plain ``Exception`` with its text. It can quote the content, do not log it.
    meta : Meta | MetaValues | None
        Additional metadata, ``error_type`` names the type of an error a backend raised.
    """

    __slots__ = ("cause",)

    def __init__(
        self,
        *args: object,
        cause: Exception,
        meta: Meta | MetaValues | None = None,
    ) -> None:
        super().__init__(*args, meta=meta)
        self.cause: Exception = cause


type GuardrailsMode = Literal["blocking", "recording"]
"""Mode of moderation and quality checks.

``blocking`` raises the kind exception when the assessment has a violation, ``recording``
returns the assessment and lets the content through unchanged.
"""

type GuardrailsRedactingMode = Literal["blocking", "recording", "redacting"]
"""Mode of safety and privacy checks.

Extends ``GuardrailsMode`` with ``redacting``, which hands onward the content as the backend
redacted it.
"""


class GuardrailsScore(State):
    """Score a backend gave to one rule of the checked content.

    Parameters
    ----------
    value : float
        The score.
    threshold : float | None
        The threshold the score was compared with, ``None`` when the provider's own flag
        decided the finding.
    worse : Literal["higher", "lower"]
        Which direction of ``value`` is closer to a violation.
    """

    value: float
    threshold: float | None
    worse: Literal["higher", "lower"]


class GuardrailsViolation(State):
    """Finding of a rule the backend judged as broken.

    Parameters
    ----------
    score : GuardrailsScore | None
        Score of the rule, ``None`` when the backend reports no score.
    """

    score: GuardrailsScore | None


class GuardrailsNearMiss(State):
    """Finding of a rule the backend judged close to a violation without being one.

    Near misses are recorded for investigation and never enforced.

    Parameters
    ----------
    score : GuardrailsScore | None
        Score of the rule, ``None`` when the backend reports no score.
    """

    score: GuardrailsScore | None


type GuardrailsFinding = GuardrailsViolation | GuardrailsNearMiss
"""One rule of an assessment, either a violation or a near miss."""


class GuardrailsAssessment(State):
    """What a guardrails backend found in one content.

    Parameters
    ----------
    findings : Mapping[str, GuardrailsFinding]
        Findings keyed by rule identifier, at most one per rule.
    meta : Meta
        Backend metadata handed to the kind exception; never recorded as telemetry.
    """

    findings: Mapping[str, GuardrailsFinding]
    meta: Meta = Meta.empty

    @property
    def violations(self) -> Mapping[str, GuardrailsViolation]:
        """Violations of the assessment, keyed by rule identifier.

        Returns
        -------
        Mapping[str, GuardrailsViolation]
            The findings which are violations.
        """
        return {
            rule: finding
            for rule, finding in self.findings.items()
            if isinstance(finding, GuardrailsViolation)
        }

    @property
    def near_misses(self) -> Mapping[str, GuardrailsNearMiss]:
        """Near misses of the assessment, keyed by rule identifier.

        Returns
        -------
        Mapping[str, GuardrailsNearMiss]
            The findings which are near misses.
        """
        return {
            rule: finding
            for rule, finding in self.findings.items()
            if isinstance(finding, GuardrailsNearMiss)
        }


@runtime_checkable
class GuardrailsRestoring(Protocol):
    """Puts the original values back into content holding a backend's replacements."""

    async def __call__(
        self,
        content: MultimodalContent,
        /,
    ) -> MultimodalContent: ...


class GuardrailsRedaction(State):
    """Result of a redacting backend which redacted every violation.

    Parameters
    ----------
    content : MultimodalContent
        The content with every violation redacted, the input when there is none.
    assessment : GuardrailsAssessment
        What the backend found in the input.
    restore : GuardrailsRestoring | None
        Restores the original values, ``None`` when the replacements cannot be restored.
    """

    content: MultimodalContent
    assessment: GuardrailsAssessment
    restore: GuardrailsRestoring | None


class GuardrailsUnredactable(State):
    """Result of a redacting backend with at least one violation it cannot redact.

    Parameters
    ----------
    assessment : GuardrailsAssessment
        What the backend found in the input; holds at least one violation.

    Raises
    ------
    ValueError
        When the assessment has no violation.
    """

    assessment: GuardrailsAssessment

    def __init__(
        self,
        assessment: GuardrailsAssessment,
    ) -> None:
        # an unredactable result without a violation would block clean content
        if not assessment.violations:
            raise ValueError("GuardrailsUnredactable requires an assessment with a violation")

        super().__init__(assessment=assessment)


@runtime_checkable
class GuardrailsRedacting(Protocol):
    """Backend of safety and privacy checks, redacting what it finds."""

    async def __call__(
        self,
        content: MultimodalContent,
        /,
        **extra: Any,
    ) -> GuardrailsRedaction | GuardrailsUnredactable: ...


class GuardrailsProtectedContent(State):
    """Result of a safety or privacy check.

    Parameters
    ----------
    content : MultimodalContent
        Content to use onward: the redacted content in redacting mode, the input otherwise.
    assessment : GuardrailsAssessment
        What the backend found in the input.
    restore : GuardrailsRestoring | None
        Restores the original values in redacting mode, ``None`` otherwise or when the
        backend cannot restore.
    """

    content: MultimodalContent
    assessment: GuardrailsAssessment
    restore: GuardrailsRestoring | None
