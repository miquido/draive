from collections.abc import Mapping

from haiway import Meta, MetaValues

from draive.guardrails.types import GuardrailsException, GuardrailsViolation

__all__ = ("GuardrailsPrivacyException",)


class GuardrailsPrivacyException(GuardrailsException):
    """Content holds personal data the privacy check does not let through.

    Raised in blocking mode when the detector's assessment has violations. In redacting mode
    it is raised only for a violation the detector reports as unredactable
    (``GuardrailsUnredactable``), which the regex detector never does.

    It carries no content, which would hold the personal data it was raised for.

    Parameters
    ----------
    *args : object
        Exception arguments; the message names the violated rules only.
    violations : Mapping[str, GuardrailsViolation]
        Violations of the assessment, keyed by rule identifier.
    meta : Meta | MetaValues | None
        Metadata of the assessment.
    """

    __slots__ = ("violations",)

    def __init__(
        self,
        *args: object,
        violations: Mapping[str, GuardrailsViolation],
        meta: Meta | MetaValues | None = None,
    ) -> None:
        super().__init__(*args, meta=meta)
        self.violations: Mapping[str, GuardrailsViolation] = violations
