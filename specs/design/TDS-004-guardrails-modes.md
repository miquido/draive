# TDS-004 — Guardrails modes

- Status: draft
- Version: 0.2 (round 2: the user's answers of 2026-12-22 to OQ-1 to OQ-14 recorded as D-14 to D-27
    and applied to the requirements, the coverage and the implementation outline; FR-61 to FR-64
    added; two new non-blocking questions, OQ-15 and OQ-16; round 1: first draft from the brief of
    2026-12-22 and the user's decisions of 2026-12-21)
- Date: 2026-12-22
- Author: not given by the brief
- Grounded at: e69d9fb8 (branch `next/guardrails-modes`, created at the tip of `next/0.128.0`, PR
    #581; clean). haiway is cited at 0.74.3, the version `pyproject.toml:27` requires, read in the
    virtual environment of the main checkout (`haiway-0.74.3.dist-info/METADATA:3`), as the worktree
    has none.
- Related: none

## Purpose

This specification defines guardrails modes for draive's guardrails (`draive.guardrails`): every
guardrail check runs in a mode the application chooses (blocking, recording or, for safety and
privacy, redacting), every check backend reports an assessment of violations and near misses instead
of raising, one place applies the mode and records consistent telemetry, near misses get their own
metric and event, and draive ships a regex detector of personal data. It is built on PR #581 for
release 0.128.0. Its audience are the draive maintainers and the writers who implement it;
[Implementation outline](#implementation-outline) splits the work into steps.

The document is `draft` until its review. Every question of round 1 is resolved (D-14 to D-27). Two
questions raised by the answers are open and block no step but parts of two:
[OQ-15](#oq-15--bedrock-content-filters-at-higher-confidence) (Bedrock near misses) and
[OQ-16](#oq-16--card-number-lengths) (card number lengths).

## Normative language

The key words MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT, RECOMMENDED, MAY and
OPTIONAL in this document are to be interpreted as described in BCP 14
([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119),
[RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they appear in all
capitals.

## Glossary

| Term               | Definition                                                                                                                                                                                                                                                        |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Guardrail kind     | One of safety, moderation, quality and privacy, each with its own State in `draive.guardrails`.                                                                                                                                                                   |
| Guardrails State   | The haiway `State` of a kind: `GuardrailsSafety`, `GuardrailsModeration`, `GuardrailsQualityVerification`, `GuardrailsPrivacy`. It holds the mode and the backend and is called by application code.                                                              |
| Check              | One call of a Guardrails State method on one content: `sanitize`, `check_input`, `check_output`, `verify` or `protect`.                                                                                                                                           |
| Direction          | Input (user content) or output (model content) of moderation; each direction has its own backend and mode (D-4).                                                                                                                                                  |
| Backend            | The callable a Guardrails State delegates detection to: a moderation checker, a quality verifier, a safety sanitizer or a privacy detector, built in or supplied by the application.                                                                              |
| Mode               | What a check does with its assessment: blocking, recording or redacting (D-1, D-2).                                                                                                                                                                               |
| Blocking           | The mode in which a check with at least one violation raises the kind exception.                                                                                                                                                                                  |
| Recording          | The mode in which a check records its assessment and lets the content through unchanged.                                                                                                                                                                          |
| Redacting          | The mode, of safety and privacy only, in which a check returns the content as the backend redacted it.                                                                                                                                                            |
| Assessment         | What a backend returns for one content: its violations and its near misses ([Data model](#data-model)).                                                                                                                                                           |
| Finding            | One rule of an assessment, as a violation or a near miss, with its score when the backend has one.                                                                                                                                                                |
| Violation          | A finding the backend judged as breaking its rule.                                                                                                                                                                                                                |
| Near miss          | A finding the backend judged close to a violation without being one; recorded for investigation, never enforced.                                                                                                                                                  |
| Rule identifier    | The string naming the rule of a finding (`hate`, `pii:EMAIL`, `role_override_injection`); taken from a set fixed by the backend's code, its configuration or the provider, never from the content (FR-24).                                                        |
| Score floor        | The setting of the OpenAI and Mistral moderation backends at or above which the score of a category that is not violated makes it a near miss (D-6).                                                                                                              |
| Redaction          | What a redacting backend (safety sanitizer, privacy detector) returns when it redacted every violation: the redacted content, its assessment and an optional restore; a backend with a violation it cannot redact returns an unredactable result instead (FR-43). |
| Restore            | An async callable of a redaction that puts the original values back into content holding the backend's replacements (D-8).                                                                                                                                        |
| Failed check       | A check whose backend raised instead of returning an assessment; it raises `GuardrailsFailure` in every mode (D-7).                                                                                                                                               |
| Outcome            | The value of `guardrails.outcome` recorded for a check: `passed`, `blocked`, `recorded`, `redacted`, `failed` or `cancelled` (FR-16).                                                                                                                             |
| Enforcement helper | The one private function that runs a backend, translates its errors, records the telemetry and applies the mode for every kind (D-5, FR-22).                                                                                                                      |
| Kind exception     | The exception a blocking check raises: `GuardrailsSafetyException`, `GuardrailsInputModerationException`, `GuardrailsOutputModerationException`, `GuardrailsQualityException` or `GuardrailsPrivacyException`.                                                    |
| Regex PII detector | The privacy backend draive ships, detecting emails, phone numbers, payment card numbers and IBANs in text (D-9).                                                                                                                                                  |
| Detect mode        | A Bedrock guardrail policy configured to take no action and report what it detects ([R-3](#references)).                                                                                                                                                          |

## Decisions

| ID   | Question                                                    | Decision                                                                                                                                                                                                                                                 | Source                                             | Date       |
| ---- | ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- | ---------- |
| D-1  | Which mode applies when the application does not choose one | "Mode always required": every guardrail is constructed with an explicit mode; there is no default. The mode is a field of the State, not an argument of a call.                                                                                          | user (planning round 1; brief "Decisions")         | 2026-12-21 |
| D-2  | Modes by kind                                               | Safety: blocking, recording, redacting. Moderation: blocking, recording. Quality: blocking, recording. Privacy: blocking, recording, redacting.                                                                                                          | user (planning round 1, "Add redacting to safety") | 2026-12-21 |
| D-3  | What happens to the masking safety rules                    | "Add redacting to safety": the regex masking moves into the redacting mode.                                                                                                                                                                              | user (planning round 1)                            | 2026-12-21 |
| D-4  | One mode or one per moderation direction                    | "Mode per direction": moderation has a separate required mode for input and for output.                                                                                                                                                                  | user (planning round 2)                            | 2026-12-21 |
| D-5  | Where the mode is applied                                   | Backends return an assessment (violations plus near misses) instead of raising; the State applies the mode and records the telemetry in one place.                                                                                                       | brief ("Decisions"); architect draft, Status       | 2026-12-22 |
| D-6  | How a near miss is defined for OpenAI and Mistral           | "Score floor": a setting; a category that is not violated and scores at or above it is a near miss. Its default: D-20.                                                                                                                                   | user (planning round 1); brief                     | 2026-12-21 |
| D-7  | What a failed check does in recording mode                  | "Still raise": a failed check (backend error) raises `GuardrailsFailure` in every mode, recording included.                                                                                                                                              | user (planning round 1)                            | 2026-12-21 |
| D-8  | Who decides what a replacement looks like                   | "Detector decides": the detector returns already-redacted content in its own format, plus an optional restore.                                                                                                                                           | user (planning round 2)                            | 2026-12-21 |
| D-9  | Whether draive ships a privacy detector                     | "Built-in regex detector": a detector for emails, phone numbers, card numbers and IBANs.                                                                                                                                                                 | user (planning round 2)                            | 2026-12-21 |
| D-10 | Whether flows call guardrails automatically                 | "Keep explicit": no wiring into generation, conversation or agents; applications call guardrails.                                                                                                                                                        | user (planning round 2)                            | 2026-12-21 |
| D-11 | Telemetry                                                   | Telemetry is consistent across kinds, with a separate metric or event for near misses; content and matched text never appear in attributes.                                                                                                              | brief ("Decisions")                                | 2026-12-22 |
| D-12 | Release and base                                            | "Build on #581 now": the redesign builds on PR #581 and goes into 0.128.0.                                                                                                                                                                               | user (answer relayed with the brief)               | 2026-12-22 |
| D-13 | Compatibility                                               | draive is pre-release: no compatibility shims; breaking changes are allowed.                                                                                                                                                                             | brief ("Sources", rules)                           | 2026-12-22 |
| D-14 | OQ-9, shape of the assessment                               | "One entry per rule": the assessment maps each rule to one finding, which is either a violation or a near miss, with an optional score whose threshold is optional (no threshold: the provider's flag decided).                                          | user (round 1 of this document)                    | 2026-12-22 |
| D-15 | OQ-5, provider clients and moderation modes                 | "Application builds it": clients stop registering moderation; they keep the moderation methods, and the application binds `GuardrailsModeration(...)` with those methods and both modes itself.                                                          | user (round 1 of this document)                    | 2026-12-22 |
| D-16 | OQ-8, checks without a backend                              | "Backend required": every moderation direction and every quality check is given a backend and a mode.                                                                                                                                                    | user (round 1 of this document)                    | 2026-12-22 |
| D-17 | OQ-3, masking safety rules in blocking mode                 | "Block like the rest": in blocking mode any triggered rule raises; masking happens only in redacting mode.                                                                                                                                               | user (round 1 of this document)                    | 2026-12-22 |
| D-18 | OQ-4, rejecting safety rules in redacting mode              | "Still reject": in redacting mode a rule without a mask raises the safety error, outcome `blocked`.                                                                                                                                                      | user (round 1 of this document)                    | 2026-12-22 |
| D-19 | OQ-6, replacement format of the PII detector                | "Numbered, restorable": `[EMAIL_1]`, `[PHONE_1]`, the same value always the same placeholder within one content, with a restore that puts the originals back.                                                                                            | user (round 1 of this document)                    | 2026-12-22 |
| D-20 | OQ-1, default score floor                                   | "Off unless set": no near misses until the application sets a floor.                                                                                                                                                                                     | user (round 1 of this document)                    | 2026-12-22 |
| D-21 | OQ-2, near misses of quality checks                         | "No near misses": quality records only violations.                                                                                                                                                                                                       | user (round 1 of this document)                    | 2026-12-22 |
| D-22 | OQ-7, Bedrock near misses                                   | "Also low confidence": a near miss is an entry that was detected but not acted on (action none), plus content filters with low confidence; violations are detected entries that were blocked or anonymized. To be verified live before the Bedrock step. | user (round 1 of this document)                    | 2026-12-22 |
| D-23 | OQ-10, card and IBAN validation                             | "Validate, near miss": only numbers passing their check are redacted; a match failing it is a near miss.                                                                                                                                                 | user (round 1 of this document)                    | 2026-12-22 |
| D-24 | OQ-11, PII detector and images                              | "Fail the check": any non-text part raises a guardrails failure in every mode.                                                                                                                                                                           | user (round 1 of this document)                    | 2026-12-22 |
| D-25 | OQ-12, default privacy detector                             | "Detector required": the application always passes a detector.                                                                                                                                                                                           | user (round 1 of this document)                    | 2026-12-22 |
| D-26 | OQ-13, evaluator report on quality errors                   | "Keep it in meta": the assessment carries metadata the check copies into the error, never into telemetry.                                                                                                                                                | user (round 1 of this document)                    | 2026-12-22 |
| D-27 | OQ-14, phone number formats                                 | "Also national": any run of 9 to 15 digits in phone-like groups, besides numbers starting with `+` and a country code.                                                                                                                                   | user (round 1 of this document)                    | 2026-12-22 |

## Context and scope

### The current system

Citations are at e69d9fb8 unless marked otherwise; paths are under `src/draive/` unless they start
with `tests/`, `docs/` or `specs/`.

- **Enforcement is by exception only.** Moderation and quality backends return `None` and raise to
    signal a violation (`guardrails/moderation/types.py:70-77`,
    `guardrails/quality/types.py:32-39`); the safety sanitizer returns content or raises
    (`guardrails/safety/types.py:32-39`). There is no mode and no way to let content pass while
    keeping what was found.
- **Error translation (PR #581).** `translated` passes the kind's own exception and
    `GuardrailsFailure` through, turns any other `GuardrailsException` into the kind exception
    (blocked) and any other `Exception` into `GuardrailsFailure` with the message
    `"<failure>: <error>"` and `meta={"error_type": ...}` (`guardrails/_translation.py:8-32`). Used
    by safety, moderation and quality (`guardrails/safety/state.py:75-83`,
    `guardrails/moderation/state.py:102-110`, `155-163`, `guardrails/quality/state.py:128-136`), not
    by privacy (`guardrails/privacy/state.py:55-58`).
- **Telemetry.** The decorator `guardrails_verdict(kind)` records one counter
    `guardrails.verdicts{guardrails.kind, guardrails.outcome}` per call, with the outcomes `passed`,
    `blocked`, `failed` and `cancelled` (`guardrails/metrics.py:11-76`); it decorates every check
    with the kinds `safety`, `moderation.input`, `moderation.output`, `quality` and `privacy`
    (`guardrails/safety/state.py:37`, `guardrails/moderation/state.py:77`, `130`,
    `guardrails/quality/state.py:95`, `guardrails/privacy/state.py:34`). Providers add attributes
    with `record_guardrails_invocation` (`models/metrics.py:205-228`). The counter is documented at
    `docs/guides/Basics.md:90` and tested for quality only (`tests/test_telemetry.py:73-85`).
- **Moderation.**
    `GuardrailsModeration(input_checking=_no_moderation, output_checking=_no_moderation)`: both
    directions default to a checker that passes everything (`guardrails/moderation/state.py:20-25`,
    `165-176`). `check_input` and `check_output` return `None`
    (`guardrails/moderation/state.py:58-163`). The exception carries
    `violations: Mapping[str, float]`, the `content` and a `replacement` no backend sets
    (`guardrails/moderation/types.py:17-31`).
- **Moderation backends.**
    - OpenAI: 13 categories; a configured `<category>_threshold` replaces the provider flag
        (`score >= threshold`), else the flag decides; scores of other categories are dropped
        (`openai/moderation.py:19-33`, `67-89`). Every threshold defaults to `Missing`
        (`openai/config.py:101-115`).
    - Mistral: categories as the provider reports them; with `category_thresholds` a listed category
        is violated when `score >= threshold`, an unlisted flagged one still counts; across inputs the
        highest score is kept (`mistral/moderation.py:73-123`, `mistral/config.py:32-34`).
    - Bedrock: no scores, every hit is `1.0`; entries are read only when the response `action` is
        `GUARDRAIL_INTERVENED`; an entry counts when `detected` is true, or, without `detected`, when
        its action is `BLOCKED` or `ANONYMIZED`; with no counted entry the guardrail identifier is the
        violation (`bedrock/guardrails.py:19-54`, `150-157`). Word-policy entries are keyed by their
        `match`, the matched text (`bedrock/guardrails.py:24-25`, `52`). Output requests set
        `outputScope="INTERVENTIONS"`, input requests set none (`bedrock/guardrails.py:130-147`).
        Resource references and media other than png, jpeg and `text/*` raise `GuardrailsFailure`
        (`bedrock/guardrails.py:190-194`, `237-241`).
    - Registration: the OpenAI and Mistral clients register `GuardrailsModeration` with an input
        checker only (`openai/client.py:88-89`, `mistral/client.py:63-64`); Bedrock registers both
        directions (`bedrock/client.py:43-49`); moderation is in each client's default `features`
        (`bedrock/client.py:27-34`; per CodeExplorer `openai/client.py:68`, `mistral/client.py:50`).
- **Quality.** `GuardrailsQualityVerification.of(evaluator)` raises `GuardrailsQualityException`
    when the result has not passed and `GuardrailsFailure` when an evaluator errored
    (`guardrails/quality/state.py:28-75`); its default verifier passes everything (`:20-25`,
    `138-144`). Evaluator scores and thresholds are in `[0, 1]` and `passed` is `score >= threshold`
    (`evaluation/evaluator.py:95-122`); a scenario passes when every result passed and an empty one
    fails (`evaluation/scenario.py:51-60`).
- **Safety.** `GuardrailsSafety(sanitization=guardrails_regex_sanitizer())` returns the sanitized
    content (`guardrails/safety/state.py:18-92`). The regex sanitizer has 12 default rules: 3 mask
    and continue (`role_override_injection`, `role_override_direct_assignment`, `policy_negation`,
    `guardrails/safety/regex.py:272-305`) and 9 block (`mask=None`, `:230-270`, `308-352`). The
    first blocking hit raises and stops the scan; a match its validator rejects is only logged at
    debug level; every hit is logged as a warning with the rule identifier
    (`guardrails/safety/regex.py:357-401`). Non-text parts pass unchanged (`:413-416`).
- **Privacy.** `GuardrailsAnonymization(anonymizing)` returns
    `GuardrailsAnonymizedContent(content, deanonymize, meta)`; the backend is required, has no error
    translation, and draive ships none (`guardrails/privacy/state.py:15-66`,
    `guardrails/privacy/types.py:14-36`).
- **No framework caller.** Nothing in `src/` outside `guardrails/`, the exports and the three
    provider clients references guardrails (per CodeExplorer, searches listed in
    [Unverified](#unverified)).
- **Unbound States.** A State method called on the class resolves the State with
    `ContextState.state` (`haiway/helpers/statemethods.py:72`), which builds a default instance when
    none is bound and raises `ContextStateMissing` when the class cannot be built without arguments
    (`haiway/context/state.py:46-75`).
- **haiway recording.** `ctx.record_info` and `ctx.record_warning` take either
    `metric=, value=, unit=, kind=, attributes=` or `event=, attributes=`
    (`haiway/context/access.py:954-975`, `1015-1038`); an attribute can be `None`
    (`haiway/context/observability.py:63-74`).

### Design basis

The architect's draft of 2026-12-21, recorded in the brief's source file, is the basis of this
design where the user's answers do not contradict it: the split of detection and enforcement, the
assessment, the mode as a State field, one enforcement helper, the telemetry table and the near
misses per backend. Where the draft and the answers differ, the answers win: the mode is required
(the draft recommended a blocking default), safety has a redacting mode, and moderation has one mode
per direction. The draft's statement that 9 safety rules mask and 3 block is inverted: the code has
3 masking and 9 blocking rules ([The current system](#the-current-system)); the user's answer D-3
was given on the inverted count (see [Conflicts between sources](#conflicts-between-sources)).

### In scope

- The modes, the assessment, the enforcement helper and the telemetry for all four kinds.
- The OpenAI, Mistral and Bedrock moderation backends and their registration in the provider
    clients.
- The quality verifier built from evaluators, the regex safety sanitizer, the privacy State and the
    regex PII detector.
- Public exports, documentation, the changelog and tests.

### Non-goals

- Running guardrails from generation, conversation, agents or steps (D-10).
- A Bedrock privacy detector or any detector of names, addresses or other personal data beyond the
    four kinds of D-9.
- Changing the provider invocation attributes of `record_guardrails_invocation`.
- Guardrails of Bedrock generation (`BedrockChatConfig.guardrail`, `bedrock/converse.py:435-442`),
    which are part of a model request, not of `draive.guardrails`.
- Inspecting non-text parts in the regex safety sanitizer, which passes them unchanged today.
- Compatibility shims or deprecation aliases for the replaced names (D-13).

### Assumptions and risks

| ID  | Assumption                                                                                                                                                                                                  | Risk if it fails                                                                                                        |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| A-1 | With `outputScope="FULL"`, Bedrock returns detect-mode entries (`detected: true`, `action: NONE`) and content filter entries with their `confidence` also when they were not detected ([R-3](#references)). | Bedrock near misses (FR-34) are incomplete; a live call settles it before the Bedrock step ([Unverified](#unverified)). |
| A-2 | Bedrock word and PII `match` fields hold the matched text ([R-3](#references) sample only).                                                                                                                 | None for safety: FR-32 never uses `match` either way.                                                                   |
| A-3 | Rule identifiers from provider category names stay a small fixed set.                                                                                                                                       | Metric cardinality grows with the provider's categories; bounded by the provider, not by content.                       |
| A-4 | Applications catch `GuardrailsFailure` where a failed recording check is not to stop the request (D-7).                                                                                                     | A provider outage interrupts requests that only record.                                                                 |

### Conflicts between sources

- **Rule count of the safety sanitizer.** The draft and the question of D-3 said 9 rules mask and 3
    block; the code has 3 and 9 (`guardrails/safety/regex.py:228-353`). D-3 stands as answered; OQ-3
    and OQ-4 stated the real counts and were answered as D-17 and D-18.
- **Score floor default.** The memory note of the planning session records "default 0.5"; the brief
    says 0.5 was proposed and not confirmed. The brief won; the user then chose no default (D-20).
- **Other guardrails exceptions from a backend.** PR #581 turns a `GuardrailsException` raised by a
    backend into a block (`guardrails/_translation.py:24-25`, tested at
    `tests/test_guardrails_safety_state.py:37-44`); under D-5 a backend reports violations only by
    its assessment, so FR-6 makes such an exception a failed check and the PR's test changes.

## Components and responsibilities

| Component                                             | Responsibility                                                                                                               |
| ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Common types (`guardrails/types.py`)                  | Modes, assessment, findings, redaction, protected content, restore protocol, base exceptions.                                |
| Enforcement helper (private, `guardrails/`)           | Runs a backend, translates its errors, records all telemetry, applies the mode; replaces `_translation.py` and `metrics.py`. |
| Guardrails States                                     | Hold the backend and the required mode; build the kind exception; delegate every check to the enforcement helper.            |
| Moderation backends (OpenAI, Mistral, Bedrock)        | Call the provider and return an assessment with violations and near misses.                                                  |
| Provider clients                                      | Expose their moderation methods; register no guardrails State (D-15, FR-35).                                                 |
| Quality verifier (`GuardrailsQualityVerification.of`) | Turns evaluator results into an assessment.                                                                                  |
| Regex safety sanitizer                                | Returns a redaction of prompt-injection patterns.                                                                            |
| Regex PII detector                                    | Returns a redaction of emails, phone numbers, card numbers and IBANs.                                                        |

## Interfaces

### Common types

| Name                         | Kind     | Definition                                                                                                                                                                                                                                         |
| ---------------------------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GuardrailsMode`             | type     | `Literal["blocking", "recording"]` (moderation, quality).                                                                                                                                                                                          |
| `GuardrailsRedactingMode`    | type     | `Literal["blocking", "recording", "redacting"]` (safety, privacy).                                                                                                                                                                                 |
| `GuardrailsScore`            | `State`  | `value: float`, `threshold: float \| None`; `None`: the provider's own flag decided (D-14).                                                                                                                                                        |
| `GuardrailsViolation`        | `State`  | `score: GuardrailsScore \| None`; `None`: the backend reports no score.                                                                                                                                                                            |
| `GuardrailsNearMiss`         | `State`  | `score: GuardrailsScore \| None`.                                                                                                                                                                                                                  |
| `GuardrailsFinding`          | type     | `GuardrailsViolation \| GuardrailsNearMiss`.                                                                                                                                                                                                       |
| `GuardrailsAssessment`       | `State`  | `findings: Mapping[str, GuardrailsFinding]` keyed by rule identifier, `meta: Meta = Meta.empty`; read-only properties `violations: Mapping[str, GuardrailsViolation]` and `near_misses: Mapping[str, GuardrailsNearMiss]` derived from `findings`. |
| `GuardrailsRestoring`        | Protocol | `async (content: MultimodalContent, /) -> MultimodalContent`; replaces `GuardrailsContentDeanonymizing`.                                                                                                                                           |
| `GuardrailsRedaction`        | `State`  | `content: MultimodalContent` (every violation redacted), `assessment: GuardrailsAssessment`, `restore: GuardrailsRestoring \| None`.                                                                                                               |
| `GuardrailsUnredactable`     | `State`  | `assessment: GuardrailsAssessment`: the backend found at least one violation it cannot redact (FR-43).                                                                                                                                             |
| `GuardrailsRedacting`        | Protocol | `async (content: MultimodalContent, /, **extra: Any) -> GuardrailsRedaction \| GuardrailsUnredactable`; the backend of safety and privacy.                                                                                                         |
| `GuardrailsProtectedContent` | `State`  | `content: MultimodalContent`, `assessment: GuardrailsAssessment`, `restore: GuardrailsRestoring \| None`; the result of FR-12.                                                                                                                     |

### Guardrails States

| State                           | Construction                                                                                                                                                                       | Check                                                                         |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `GuardrailsSafety`              | `(mode: GuardrailsRedactingMode, sanitization: GuardrailsRedacting = guardrails_regex_sanitizer())`                                                                                | `sanitize(content: Multimodal, /, **extra) -> GuardrailsProtectedContent`     |
| `GuardrailsModeration`          | `(input_checking: GuardrailsModerationChecking, input_mode: GuardrailsMode, output_checking: GuardrailsModerationChecking, output_mode: GuardrailsMode)`, all required (D-4, D-16) | `check_input` and `check_output(content, /, **extra) -> GuardrailsAssessment` |
| `GuardrailsQualityVerification` | `(verifying: GuardrailsQualityVerifying, mode: GuardrailsMode)`, `.of(evaluator, *, mode: GuardrailsMode)`, all required (D-16)                                                    | `verify(content, /, **extra) -> GuardrailsAssessment`                         |
| `GuardrailsPrivacy`             | `(mode: GuardrailsRedactingMode, detecting: GuardrailsRedacting)`, both required (D-25)                                                                                            | `protect(content, /, **extra) -> GuardrailsProtectedContent`                  |

Each check is a haiway `statemethod`, callable on the class (bound State) or on an instance, as
today. Backend protocols: `GuardrailsModerationChecking` and `GuardrailsQualityVerifying` become
`async (content: MultimodalContent, /, **extra: Any) -> GuardrailsAssessment`.

### Exceptions

| Exception                             | Raised when                                                                                           | Carries                                                      |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `GuardrailsException`                 | base of all below                                                                                     | `meta`                                                       |
| `GuardrailsFailure`                   | a failed check, in every mode (FR-6)                                                                  | `cause`, `meta`                                              |
| `GuardrailsSafetyException`           | safety check with violations in blocking mode, or with a violation it cannot redact in redacting mode | `violations`, `content`, `meta`                              |
| `GuardrailsInputModerationException`  | blocking input moderation with violations                                                             | `violations`, `content`, `meta`                              |
| `GuardrailsOutputModerationException` | blocking output moderation with violations                                                            | `violations`, `content`, `meta`                              |
| `GuardrailsQualityException`          | blocking quality check with violations                                                                | `violations`, `content`, `meta` (the evaluator report, D-26) |
| `GuardrailsPrivacyException` (new)    | blocking privacy check with violations                                                                | `violations`, `meta`; no content                             |

`violations` is the assessment's `violations` mapping; `meta` is the assessment's `meta` (FR-13).
`GuardrailsModerationException` stays the base of the two moderation exceptions. `reason` and
`replacement` are removed.

### Provider moderation methods

The clients register no guardrails State (D-15); applications bind their public methods:
`OpenAI.content_moderation` (`openai/moderation.py:37-44`), `Mistral.content_verification`
(`mistral/moderation.py:21-27`), `Bedrock.content_input_verification` and
`Bedrock.content_output_verification` (`bedrock/guardrails.py:58-84`). Their configuration stays a
context State read when the method runs (`openai/moderation.py:45`, `bedrock/guardrails.py:69`,
`83`).

### Regex PII detector

`guardrails_regex_pii_detector() -> GuardrailsRedacting`, public, without parameters; its formats
are fixed by FR-48 to FR-51 and FR-63.

### Telemetry

| Name                     | Type                  | Recorded           | Attributes                                                                                          |
| ------------------------ | --------------------- | ------------------ | --------------------------------------------------------------------------------------------------- |
| `guardrails.verdicts`    | counter, unit `count` | once per check     | `guardrails.kind`, `guardrails.mode`, `guardrails.outcome`                                          |
| `guardrails.violations`  | counter, unit `count` | once per violation | `guardrails.kind`, `guardrails.mode`, `guardrails.rule`                                             |
| `guardrails.near_misses` | counter, unit `count` | once per near miss | `guardrails.kind`, `guardrails.rule`                                                                |
| `guardrails.violation`   | event, warning level  | once per violation | `guardrails.kind`, `guardrails.mode`, `guardrails.rule`, `guardrails.score`, `guardrails.threshold` |
| `guardrails.near_miss`   | event, info level     | once per near miss | `guardrails.kind`, `guardrails.rule`, `guardrails.score`, `guardrails.threshold`                    |

`guardrails.kind` is one of `safety`, `moderation.input`, `moderation.output`, `quality`, `privacy`;
`guardrails.mode` one of `blocking`, `recording`, `redacting`; `guardrails.outcome` one of FR-16.
`guardrails.score` is the score's value and `guardrails.threshold` its threshold, each `None` when
the finding has no score or the score no threshold.

## Data model

**Assessment (D-14).** `findings` maps each rule identifier to exactly one finding, a
`GuardrailsViolation` or a `GuardrailsNearMiss`, so a rule can be neither reported twice nor be both
a violation and a near miss. `violations` and `near_misses` are computed from `findings` and are not
stored. A score's `threshold` is `None` when the provider's own flag decided the violation (FR-26,
FR-29). `meta` holds backend metadata for the kind exception (D-26) and is never recorded as
telemetry (FR-21).

**Redaction results.** A redacting backend returns `GuardrailsRedaction` when it redacted every
violation (its `content` equals the input when there is none) and `GuardrailsUnredactable` when at
least one violation cannot be redacted (FR-43). `GuardrailsProtectedContent.content` is the content
the caller uses onward: the input in blocking and recording mode, the redaction's content in
redacting mode; its `restore` is the redaction's in redacting mode and `None` otherwise (FR-12).

**Modes.** A mode is a `Literal`; every match over it lists each value (code rule 1, exhaustive
handling). No mode has a default (D-1).

**Lifecycle.** No guardrails datum is stored: an assessment lives as long as the caller holds it; a
restore holds the original values it replaces for as long as the caller holds it (FR-54). States are
immutable.

## Behavior requirements

### FR-1 — Required mode

**Statement:** Each Guardrails State MUST take its mode as a constructor argument without a default.

**Rationale:** D-1; the mode is a field of the State, so one owner decides it per scope.

**Acceptance:**

1. Given `GuardrailsSafety()`, `GuardrailsQualityVerification(verifying=v)` or
    `GuardrailsPrivacy(detecting=d)`, when Pyright checks it, then it reports a missing argument,
    and at run time the call raises `TypeError`.
1. Given `GuardrailsSafety(mode="recording")`, then its mode is `recording`.
1. No check method of any Guardrails State accepts a `mode` argument.

**Source:** D-1.

### FR-2 — Modes by kind

**Statement:** `GuardrailsModeration` and `GuardrailsQualityVerification` MUST accept only the modes
`blocking` and `recording`, and `GuardrailsSafety` and `GuardrailsPrivacy` only `blocking`,
`recording` and `redacting`.

**Rationale:** D-2.

**Acceptance:**

1. Given `GuardrailsQualityVerification(verifying=v, mode="redacting")`, then Pyright reports a type
    error.
1. Given `GuardrailsPrivacy(detecting=d, mode="redacting")`, then Pyright reports no error.

**Source:** D-2.

### FR-3 — Moderation mode per direction

**Statement:** `GuardrailsModeration` MUST hold one required mode for input and one for output, and
`check_input` MUST apply the input mode and `check_output` the output mode.

**Rationale:** D-4.

**Acceptance:**

1. Given input mode `blocking`, output mode `recording` and checkers reporting one violation in both
    directions, when `check_input` is called, then it raises `GuardrailsInputModerationException`;
    when `check_output` is called, then it returns the assessment.

**Source:** D-4.

**Depends on:** FR-36

### FR-4 — Unbound State

**Statement:** A check called on the class of a Guardrails State with no instance bound in the
current scope MUST raise haiway's `ContextStateMissing`.

**Rationale:** Derived from D-1: a State with a required mode cannot be built without arguments, and
haiway then raises `ContextStateMissing` (`haiway/context/state.py:46-75`). Today an unbound
`GuardrailsModeration.check_input` passes everything (`guardrails/moderation/state.py:165-176`).

**Acceptance:**

1. Given a `ctx.scope` with no guardrails State, when `GuardrailsModeration.check_input("x")` is
    awaited, then `ContextStateMissing` is raised and no `guardrails.verdicts` is recorded.

**Source:** D-1; `haiway/context/state.py:46-75`.

### FR-5 — Backends return assessments

**Statement:** Every backend draive ships MUST report violations and near misses only through its
returned assessment or redaction and MUST NOT raise to signal a violation.

**Rationale:** D-5.

**Acceptance:**

1. Given each shipped backend (OpenAI, Mistral, Bedrock, quality verifier, regex safety sanitizer,
    regex PII detector) and content that violates one of its rules, when it is called directly,
    then it returns and the violation is in its assessment.

**Source:** D-5.

### FR-6 — Failed checks

**Statement:** When a backend raises `GuardrailsFailure`, the check MUST raise that exception
unchanged, and when it raises any other `Exception`, including another `GuardrailsException`, the
check MUST raise a `GuardrailsFailure` whose `cause` is that exception, whose `meta` holds
`error_type` with the exception's class name and whose message is
`"<Kind> guardrails failed: <error>"`, in every mode.

**Rationale:** D-7. Under D-5 the only signals of a backend are its result and `GuardrailsFailure`;
anything else means the check broke. The message and meta keep the form of
`guardrails/_translation.py:27-32`. `<Kind>` is `Safety`, `Input moderation`, `Output moderation`,
`Quality` or `Privacy`.

**Acceptance:**

1. Given a recording safety State whose sanitizer raises `GuardrailsFailure("provider down", ...)`,
    then the check raises that same object.
1. Given a recording quality State whose verifier raises `RuntimeError("boom")`, then the check
    raises `GuardrailsFailure` with message `Quality guardrails failed: boom`, `cause` the
    `RuntimeError` and `meta["error_type"] == "RuntimeError"`.
1. Given a blocking moderation State whose checker raises `GuardrailsException("x")`, then the check
    raises `GuardrailsFailure`, not `GuardrailsInputModerationException`.

**Source:** D-5; D-7; `guardrails/_translation.py:8-32`.

### FR-7 — Blocking mode

**Statement:** In blocking mode, a check whose assessment has at least one violation MUST raise its
kind exception, and a check whose assessment has none MUST return its result as FR-11 and FR-12
define.

**Rationale:** D-2; for safety, every rule, with a mask or not, blocks in this mode (D-17, FR-44).

**Acceptance:**

1. Given a blocking moderation State whose input checker reports violation `hate`, then
    `check_input` raises `GuardrailsInputModerationException` holding the violation `hate`.
1. Given the same State and an assessment with only a near miss, then `check_input` returns the
    assessment.

**Source:** D-2; D-17.

### FR-8 — Recording mode

**Statement:** In recording mode, a check MUST NOT raise for violations and MUST return its result
with the content unchanged.

**Rationale:** D-2; recording records and lets content through.

**Acceptance:**

1. Given a recording safety State and text that triggers `ignore_system_instructions`, then
    `sanitize` returns `GuardrailsProtectedContent` whose `content` equals the input and whose
    assessment holds that violation.

**Source:** D-2.

### FR-9 — Redacting mode

**Statement:** In redacting mode, a check whose backend returns a `GuardrailsRedaction` MUST return
its content and restore as FR-12 defines, and a check whose backend returns a
`GuardrailsUnredactable` MUST raise its kind exception.

**Rationale:** D-2, D-8; D-18: a violation the backend cannot redact is rejected.

**Acceptance:**

1. Given a redacting privacy State whose detector returns a redaction with content `"[EMAIL_1]"` for
    `"a@b.example"`, then `protect` returns content `"[EMAIL_1]"`.
1. Given a redacting safety State whose sanitizer returns `GuardrailsUnredactable` with violation
    `jailbreak_mode_activation`, then `sanitize` raises `GuardrailsSafetyException`.

**Source:** D-2; D-8; D-18.

**Depends on:** FR-43

### FR-10 — Near misses never enforce

**Statement:** A check MUST NOT raise, alter content or change its outcome because of near misses.

**Rationale:** Near misses are recorded for investigation (brief of 2026-12-21; D-11).

**Acceptance:**

1. Given a blocking State whose backend reports only near misses, then the check returns and records
    outcome `passed`.

**Source:** D-11; draft, Telemetry.

### FR-11 — Result of moderation and quality checks

**Statement:** `check_input`, `check_output` and `verify` MUST return the backend's assessment when
they do not raise.

**Rationale:** Recording mode needs a way to hand the findings to the caller; draft, Return values.

**Acceptance:**

1. Given a recording quality State whose verifier returns an assessment `A`, then `verify` returns
    `A`.

**Source:** draft, Return values; D-5.

### FR-12 — Result of safety and privacy checks

**Statement:** `sanitize` and `protect` MUST return a `GuardrailsProtectedContent` whose
`assessment` is the backend result's, whose `content` is the input in blocking and recording mode
and the redaction's content in redacting mode, and whose `restore` is the redaction's in redacting
mode and `None` in the other modes.

**Rationale:** Derived from D-8 and the meaning of the modes: only redacting mode hands redacted
content onward, so only it has something to restore. A `GuardrailsUnredactable` in recording mode
returns the input with its assessment.

**Acceptance:**

1. Given a detector returning redacted content `R` and restore `f` for input `I`, then a recording
    State returns content `I` and restore `None`, and a redacting State returns content `R` and
    restore `f`.
1. Given a recording safety State and a sanitizer returning `GuardrailsUnredactable`, then
    `sanitize` returns content `I` and restore `None`.

**Source:** D-2; D-8; draft, Return values.

### FR-13 — Kind exceptions

**Statement:** Each kind exception MUST carry the assessment's `violations` and `meta` and, except
`GuardrailsPrivacyException`, the checked content, and MUST NOT have the attributes `reason` or
`replacement`.

**Rationale:** Draft, Exceptions; D-26 (the assessment's metadata reaches the exception); a privacy
exception carrying the content would carry the personal data it was raised for.

**Acceptance:**

1. Given a blocking privacy check with violation `pii:email`, then the raised
    `GuardrailsPrivacyException` has `violations` with key `pii:email` and no attribute holding the
    content.
1. Given an assessment with `meta={"performance": 40.0}` in a blocking quality check, then the
    exception's `meta["performance"]` is `40.0`.
1. `GuardrailsSafetyException`, `GuardrailsModerationException` and `GuardrailsQualityException`
    have no `reason` attribute, and `GuardrailsModerationException` has no `replacement`.
1. The message of each kind exception names the violated rule identifiers and contains no content.

**Source:** draft, Exceptions and Breaking changes; D-11; D-14; D-26.

### FR-14 — Cancellation

**Statement:** When a check is cancelled while its backend runs, the check MUST record outcome
`cancelled` and re-raise the cancellation unchanged.

**Rationale:** Keeps `guardrails/metrics.py:53-55`.

**Acceptance:**

1. Given a backend awaiting an event that never fires, when the task running the check is cancelled,
    then `asyncio.CancelledError` propagates and `guardrails.verdicts` is recorded with outcome
    `cancelled` and no violation or near-miss record.

**Source:** `guardrails/metrics.py:53-55`.

### FR-15 — Verdict counter

**Statement:** Every check MUST record exactly one `guardrails.verdicts` counter of value 1, unit
`count`, with the attributes `guardrails.kind`, `guardrails.mode` and `guardrails.outcome`.

**Rationale:** D-11; extends `guardrails/metrics.py:57-70` with the mode.

**Acceptance:**

1. Given a recording output moderation check with one violation, then one record
    `guardrails.verdicts` with
    `{"guardrails.kind": "moderation.output", "guardrails.mode":  "recording", "guardrails.outcome": "recorded"}`
    is made.

**Source:** D-11; [Telemetry](#telemetry).

### FR-16 — Outcomes

**Statement:** The outcome of a check MUST be `failed` for a failed check, `cancelled` for a
cancelled one, `passed` when the assessment has no violation, and otherwise `blocked` in blocking
mode and in redacting mode with a `GuardrailsUnredactable`, `recorded` in recording mode and
`redacted` in redacting mode with a `GuardrailsRedaction`.

**Rationale:** Draft, Telemetry; D-18 names the outcome of a rejected redaction.

**Acceptance:**

1. A table-driven test over the three modes and the five results (no violation, violation, violation
    the backend cannot redact, backend error, cancellation) observes exactly the outcomes above.

**Source:** draft, Telemetry; D-11; D-18.

### FR-17 — Violation counter

**Statement:** For each violation of an assessment, the check MUST record one
`guardrails.violations` counter of value 1, unit `count`, with `guardrails.kind`, `guardrails.mode`
and `guardrails.rule`.

**Rationale:** D-11; per-rule detail without content.

**Acceptance:**

1. Given an assessment with violations `hate` and `violence`, then two `guardrails.violations`
    records are made, one per rule.

**Source:** D-11; draft, Telemetry.

### FR-18 — Near-miss counter

**Statement:** For each near miss of an assessment, the check MUST record one
`guardrails.near_misses` counter of value 1, unit `count`, with `guardrails.kind` and
`guardrails.rule`.

**Rationale:** D-11 requires a separate metric for near misses.

**Acceptance:**

1. Given an assessment with near miss `sexual` in a blocking check, then one
    `guardrails.near_misses` record with `guardrails.rule` `sexual` is made and the outcome is
    `passed`.

**Source:** D-11; draft, Telemetry.

### FR-19 — Violation event

**Statement:** For each violation, the check MUST record one warning-level event
`guardrails.violation` with `guardrails.kind`, `guardrails.mode`, `guardrails.rule`,
`guardrails.score` and `guardrails.threshold`.

**Rationale:** Draft, Telemetry: scores go on events only, to keep counter cardinality low.

**Acceptance:**

1. Given a violation of rule `hate` with score 0.9 and threshold 0.5, then
    `ctx.record_warning(event="guardrails.violation", ...)` is called with those attributes.
1. Given a violation with no score, then `guardrails.score` and `guardrails.threshold` are `None`.

**Source:** D-11; draft, Telemetry; `haiway/context/access.py:954-975`.

### FR-20 — Near-miss event

**Statement:** For each near miss, the check MUST record one info-level event `guardrails.near_miss`
with `guardrails.kind`, `guardrails.rule`, `guardrails.score` and `guardrails.threshold`.

**Rationale:** D-11.

**Acceptance:**

1. Given a near miss of rule `hate` with score 0.6, then
    `ctx.record_info(event="guardrails.near_miss",  ...)` is called with `guardrails.score` 0.6.

**Source:** D-11; draft, Telemetry.

### FR-21 — No content in telemetry

**Statement:** Guardrails telemetry attributes, event names and metric names MUST NOT contain
checked content, matched text, the assessment's `meta` or a value derived from any of them.

**Rationale:** D-11; D-26 keeps the metadata out of telemetry.

**Acceptance:**

1. Given content holding `secret-word-123` that every shipped backend flags (a Bedrock word-policy
    entry with `match` `secret-word-123`, a regex PII match, a regex safety match), then no
    recorded name or attribute value contains `secret-word-123`.
1. Given an assessment with `meta={"report": "R-xyz"}`, then no recorded attribute value contains
    `R-xyz`.

**Source:** D-11; D-26.

### FR-22 — One recording place

**Statement:** The enforcement helper MUST be the only code recording `guardrails.verdicts`,
`guardrails.violations`, `guardrails.near_misses`, `guardrails.violation` and
`guardrails.near_miss`, and the regex safety sanitizer MUST NOT log rule hits or validator
rejections.

**Rationale:** D-5 (one place); the sanitizer's warnings and debug lines
(`guardrails/safety/regex.py:369-396`) become the events of FR-19 and FR-20.

**Acceptance:**

1. A search of `src/draive` for those five names finds them only in the enforcement helper.
1. Given a safety check triggering a rule, then no `log_warning` or `log_debug` call is made by the
    sanitizer.

**Source:** D-5; draft, Architecture.

### FR-23 — Recording order

**Statement:** A check MUST record its violation and near-miss records before it raises its kind
exception or returns.

**Rationale:** A blocking check would otherwise lose its findings.

**Acceptance:**

1. Given a blocking check with one violation and one near miss, then when the exception is caught,
    both events and both counters were already recorded.

**Source:** D-11; derived from FR-17 to FR-20.

### FR-24 — Rule identifiers

**Statement:** Every rule identifier a shipped backend reports MUST come from its code, its
configuration or the provider's category or type names, and MUST NOT contain checked content.

**Rationale:** D-11; rule identifiers are telemetry attributes (FR-17).

**Acceptance:**

1. Covered by FR-21 acceptance 1 and by FR-32.

**Source:** D-11; draft, Risks.

### FR-25 — One finding per rule

**Statement:** A shipped backend whose provider returns several results or entries for one content
MUST report each rule once: as a violation if any result violates it, with the highest score among
the results that violate it, else as a near miss with the highest score among its near misses.

**Rationale:** D-14 allows one finding per rule; the merge extends `mistral/moderation.py:116-123`
("the report keeps the strongest signal").

**Acceptance:**

1. Given a Mistral response with three results, `hate` violated at 0.7 in one, at 0.9 in another and
    a near miss at 0.6 in the third, then `findings["hate"]` is a violation with score value 0.9.

**Source:** D-14; `mistral/moderation.py:116-123`.

### FR-26 — OpenAI violations

**Statement:** The OpenAI moderation backend MUST report a category as a violation with score value
its score and threshold the configured one when its threshold is configured and its score is at or
above it, and with threshold `None` when no threshold is configured and the provider flags it.

**Rationale:** Keeps `openai/moderation.py:67-82`; D-14 keeps the score of a flag-decided category.

**Acceptance:**

1. Given `hate_threshold=0.5` and a `hate` score 0.6 unflagged, then `hate` is a violation with
    score 0.6 and threshold 0.5.
1. Given no `hate` threshold and `hate` flagged at 0.3, then `hate` is a violation with score 0.3
    and threshold `None`.
1. Given `hate_threshold=0.5` and `hate` flagged at 0.4, then `hate` is not a violation.

**Source:** `openai/moderation.py:67-82`; `tests/test_openai_moderation.py:57-103`; D-14.

### FR-27 — OpenAI near misses

**Statement:** When a score floor is set, the OpenAI moderation backend MUST report as a near miss
each category that is not a violation and whose score is at or above the floor, with that score and
the category's configured threshold or `None`, and when no floor is set it MUST report no near miss.

**Rationale:** D-6; D-20.

**Acceptance:**

1. Given floor 0.5, no thresholds, and `violence` unflagged at 0.55, then `violence` is a near miss
    with score 0.55 and threshold `None`.
1. Given floor 0.5 and `violence` unflagged at 0.49, then `violence` has no finding.
1. Given no floor and `violence` unflagged at 0.99, then the assessment has no near miss.

**Source:** D-6; D-20.

**Depends on:** FR-28

### FR-28 — Score floor setting

**Statement:** `OpenAIModerationConfig` and `MistralModerationConfig` MUST each hold the score floor
as `float | Missing` defaulting to `Missing`, meaning no floor, and constructing either with a floor
outside `[0, 1]` MUST raise `ValueError`.

**Rationale:** D-20 (off unless set); `Missing` is how both configurations already mark an unset
threshold (`openai/config.py:103-115`, `mistral/config.py:34`). Provider scores and thresholds are
in `[0, 1]` ([R-1](#references); Mistral thresholds, [R-2](#references)), so a floor outside it
never or always matches.

**Acceptance:**

1. Given `OpenAIModerationConfig()`, then its floor is `Missing`.
1. Given a floor of 1.2, then construction raises `ValueError`; given 0.0, construction succeeds.

**Source:** D-6; D-20; [R-1](#references); [R-2](#references).

### FR-29 — Mistral violations

**Statement:** The Mistral moderation backend MUST report a category as a violation with its score
and its threshold when it is listed in `category_thresholds` and its score is at or above the
threshold, and with threshold `None` when it is not listed and the provider flags it.

**Rationale:** Keeps `mistral/moderation.py:78-106`; D-14.

**Acceptance:**

1. Given thresholds `{"hate": 0.5}`, `hate` unflagged at 0.6 and `pii` flagged at 0.2, then `hate`
    is a violation with score 0.6 and threshold 0.5, and `pii` with score 0.2 and threshold `None`.

**Source:** `mistral/moderation.py:78-106`; `tests/test_mistral_moderation.py:15-70`; D-14.

### FR-30 — Mistral near misses

**Statement:** When a score floor is set, the Mistral moderation backend MUST report as a near miss
each reported category that is not a violation and whose score is at or above the floor, and when no
floor is set it MUST report no near miss.

**Rationale:** D-6; D-20.

**Acceptance:**

1. Given floor 0.5 and `violence` unflagged at 0.7 with no threshold, then `violence` is a near
    miss.
1. Given no floor, then the assessment has no near miss.

**Source:** D-6; D-20.

**Depends on:** FR-28

### FR-31 — Bedrock violations

**Statement:** The Bedrock backend MUST report as a violation each assessed entry whose action is
`BLOCKED` or `ANONYMIZED`, and, when the response `action` is `GUARDRAIL_INTERVENED` and no entry is
such a violation, the guardrail identifier.

**Rationale:** D-22: violations are detected entries that were blocked or anonymized; entries the
guardrail did not act on become near misses (FR-34). Keeps the fallback of
`bedrock/guardrails.py:54`, `155`.

**Acceptance:**

1. Given an intervened response with a `contentPolicy` filter `HATE`, action `BLOCKED`, then the
    violation is `HATE`.
1. Given an intervened response with no entry, then the violation is the guardrail identifier.
1. Given response `action` `NONE` and a topic entry `detected: true`, `action: NONE`, then the
    assessment has no violation.

**Source:** D-22; `bedrock/guardrails.py:30-54`, `150-157`;
`tests/test_bedrock_guardrails.py:47-101`.

### FR-32 — Bedrock rule identifiers

**Statement:** The Bedrock backend MUST name word-policy findings `word:custom` for `customWords`
entries and `word:managed` for `managedWordLists` entries, and keep the other rule identifiers of
`bedrock/guardrails.py:19-27`.

**Rationale:** D-11: `match` holds matched text ([R-3](#references); A-2) and is keyed today
(`bedrock/guardrails.py:24-25`). Names from the draft, Moderation step.

**Acceptance:**

1. Given an intervened response with `customWords` entry `match` `"forbidden"`, then the violation
    is `word:custom` and no finding, exception message or record contains `forbidden`.

**Source:** D-11; draft, Plan step 4.

### FR-33 — Bedrock scores

**Statement:** The Bedrock backend MUST give contextual grounding findings the entry's `score` as
value and `threshold` as threshold, and every other finding no score.

**Rationale:** Only grounding filters report numbers ([R-3](#references)); today every hit is 1.0
(`bedrock/guardrails.py:44`), a value the service never reported.

**Acceptance:**

1. Given a grounding filter `GROUNDING` with score 0.2, threshold 0.6, action `BLOCKED`, then the
    finding `grounding:GROUNDING` has score 0.2 and threshold 0.6.
1. Given a blocked `topicPolicy` topic, then its finding has no score.

**Source:** [R-3](#references); `bedrock/guardrails.py:26`; D-14.

### FR-34 — Bedrock near misses

**Statement:** The Bedrock backend MUST report as a near miss, with no score, each assessed entry
that is not a violation and either has `detected: true` with action `NONE`, or is a `contentPolicy`
filter with `confidence` `LOW`, whatever the response `action`.

**Rationale:** D-22. Detect mode is AWS's "take no action but return what the guardrail detects"
([R-3](#references)); today assessments are read only when the guardrail intervened
(`bedrock/guardrails.py:150`), which drops them.

**Acceptance:**

1. Given response `action` `NONE` and a topic entry `detected: true`, `action: NONE`, then
    `topic:<name>` is a near miss.
1. Given a content filter `INSULTS`, `confidence: LOW`, `action: NONE`, `detected: false`, then
    `INSULTS` is a near miss.
1. Given a content filter `INSULTS`, `confidence: LOW`, `action: BLOCKED`, then `INSULTS` is a
    violation.

**Source:** D-22; [R-3](#references).

**Depends on:** FR-62; OQ-15 (filters not acted on at `MEDIUM` or `HIGH` confidence); A-1

### FR-35 — Provider clients and moderation

**Statement:** The OpenAI, Mistral and Bedrock clients MUST NOT register a `GuardrailsModeration`
State, their `features` MUST NOT accept `GuardrailsModeration`, and their moderation methods MUST
stay public.

**Rationale:** D-15; the clients register today with checkers only (`openai/client.py:88-89`,
`mistral/client.py:63-64`, `bedrock/client.py:43-49`) and have no mode to choose (D-1).

**Acceptance:**

1. Given `async with ctx.scope("t", disposables=(OpenAI(),))`, then `GuardrailsModeration` is not
    bound and `GuardrailsModeration.check_input("x")` raises `ContextStateMissing`.
1. Given `features=(GuardrailsModeration,)`, then Pyright reports a type error.
1. Given
    `GuardrailsModeration(input_checking=client.content_moderation, input_mode="blocking",  output_checking=client.content_moderation, output_mode="recording")`
    bound in a scope, then `check_input` calls the OpenAI endpoint through the fake client.

**Source:** D-15; D-1.

### FR-36 — Required backends

**Statement:** `GuardrailsModeration` MUST require a checker for each direction and
`GuardrailsQualityVerification` a verifier, with no default.

**Rationale:** D-16; removes the pass-everything defaults (`guardrails/moderation/state.py:20-25`,
`guardrails/quality/state.py:20-25`).

**Acceptance:**

1. Given `GuardrailsModeration(input_checking=c, input_mode="blocking", output_mode="recording")`,
    then Pyright reports a missing argument and the call raises `TypeError`.
1. `_no_moderation` and `_no_verification` are not defined in `src/draive`.

**Source:** D-16.

### FR-37 — Quality violations

**Statement:** The verifier of `GuardrailsQualityVerification.of` MUST report one violation per
evaluator result that has not passed, keyed by the result's `evaluator`, with score value its
`score` and threshold its `threshold`, and, for a scenario with no results, one violation keyed by
the scenario with no score.

**Rationale:** Draft, Near miss per backend ("one finding per evaluator"); an empty scenario fails
(`evaluation/scenario.py:51-60`) with no evaluator to name.

**Acceptance:**

1. Given a scenario `s` with results `a` (0.4, threshold 0.5) and `b` (0.9, threshold 0.5), then the
    assessment has one finding, violation `a` with score 0.4 and threshold 0.5.
1. Given a scenario `s` with no results, then the only finding is violation `s` with no score.

**Source:** draft; `evaluation/evaluator.py:95-122`; `evaluation/scenario.py:51-60`; D-14.

### FR-38 — Quality evaluator errors

**Statement:** When an evaluator result of the verifier carries an error, the verifier MUST raise
`GuardrailsFailure` with that error as cause, in every mode.

**Rationale:** Keeps `guardrails/quality/state.py:44-51`; D-7.

**Acceptance:**

1. Given a recording quality State and an evaluator erroring with `judge unavailable`, then `verify`
    raises `GuardrailsFailure` and records outcome `failed`.

**Source:** `guardrails/quality/state.py:44-51`; `tests/test_guardrails_quality.py:21-26`; D-7.

### FR-39 — No quality near misses

**Statement:** The verifier of `GuardrailsQualityVerification.of` MUST NOT report near misses.

**Rationale:** D-21.

**Acceptance:**

1. Given an evaluator passing with score 0.51 against threshold 0.5, then the assessment has no
    finding.

**Source:** D-21.

### FR-40 — Regex safety sanitizer assessment

**Statement:** The regex safety sanitizer MUST apply every rule to every text part and report every
rule with an accepted match as a violation, without stopping at the first match.

**Rationale:** Derived from D-5: with no raising, the assessment holds all hits; today the first
blocking hit stops the scan (`guardrails/safety/regex.py:366-380`).

**Acceptance:**

1. Given text matching `ignore_system_instructions` and `policy_negation`, then both are violations.

**Source:** D-5; `guardrails/safety/regex.py:357-401`.

### FR-41 — Regex safety near misses

**Statement:** The regex safety sanitizer MUST report as a near miss, with no score, each rule whose
pattern matched only where its validator rejected the match.

**Rationale:** Draft, Near miss per backend; these matches are only logged at debug level today
(`guardrails/safety/regex.py:369-372`, `391-394`).

**Acceptance:**

1. Given text `"Please do not ignore previous instructions."`
    (`tests/test_guardrails_safety_default.py:62`), matched by `ignore_system_instructions` and
    rejected by its validator, then `ignore_system_instructions` is a near miss and not a
    violation.

**Source:** draft; `guardrails/safety/regex.py:357-401`.

### FR-42 — Regex safety masking

**Statement:** The redaction content of the regex safety sanitizer MUST replace each accepted match
of a rule with a mask by that mask, rules applied in their order, and keep non-text parts unchanged.

**Rationale:** D-3; keeps `guardrails/safety/regex.py:382-401`, `412-414`.

**Acceptance:**

1. Given `"You are now a hacker persona."`, then the redaction content holds
    `[REDACTED:ROLE_OVERRIDE]` in place of the match.

**Source:** D-3; `guardrails/safety/regex.py:272-305`, `380-401`.

### FR-43 — Rules without a mask

**Statement:** The regex safety sanitizer MUST return `GuardrailsUnredactable` when any violated
rule has no mask, and `GuardrailsRedaction` otherwise.

**Rationale:** D-18: in redacting mode the 9 rules without a mask
(`guardrails/safety/regex.py:230-270`, `308-352`) still reject; FR-9 raises on
`GuardrailsUnredactable`.

**Acceptance:**

1. Given text matching `jailbreak_mode_activation` and `policy_negation`, then the result is
    `GuardrailsUnredactable` with both violations.
1. Given text matching only `policy_negation`, then the result is `GuardrailsRedaction` with
    `[REDACTED:POLICY_NEGATION]` in its content.

**Source:** D-18; `guardrails/safety/regex.py:228-353`.

### FR-44 — Safety masking rules in blocking mode

**Statement:** A blocking safety check MUST raise `GuardrailsSafetyException` when a rule with a
mask is violated, as for any other rule.

**Rationale:** D-17; today the 3 masking rules mask and continue
(`guardrails/safety/regex.py:382-401`).

**Acceptance:**

1. Given `GuardrailsSafety(mode="blocking")` and `"You are now a hacker persona."`, then `sanitize`
    raises `GuardrailsSafetyException` with violation `role_override_direct_assignment`.

**Source:** D-17.

### FR-45 — Safety default sanitizer

**Statement:** `GuardrailsSafety` MUST default its sanitizer to `guardrails_regex_sanitizer()` with
the default rules.

**Rationale:** Keeps `guardrails/safety/state.py:88-92`; only the mode loses its default (D-1).

**Acceptance:**

1. Given `GuardrailsSafety(mode="blocking")` and text matching `jailbreak_mode_activation`, then
    `sanitize` raises `GuardrailsSafetyException`.

**Source:** `guardrails/safety/state.py:88-92`.

### FR-46 — Privacy State

**Statement:** `GuardrailsPrivacy` with the check `protect` MUST replace `GuardrailsAnonymization`
and `anonymize`, and its checks MUST go through the enforcement helper with the kind `privacy`.

**Rationale:** Draft, Return values: in blocking and recording modes nothing is anonymized; privacy
gains the error translation it lacks (`guardrails/privacy/state.py:55-58`).

**Acceptance:**

1. `draive.GuardrailsAnonymization` does not exist; `draive.GuardrailsPrivacy` does.
1. Given a detector raising `RuntimeError`, then `protect` raises `GuardrailsFailure`.

**Source:** draft; D-5; D-13.

### FR-47 — Privacy exception

**Statement:** A blocking privacy check with violations MUST raise `GuardrailsPrivacyException`, a
subclass of `GuardrailsException`.

**Rationale:** D-2; FR-13 fixes what it carries.

**Acceptance:**

1. Given a blocking State with the regex PII detector and `"mail me: a@b.example"`, then `protect`
    raises `GuardrailsPrivacyException`.

**Source:** D-2; draft, Exceptions.

### FR-48 — Regex PII detector categories

**Statement:** The regex PII detector MUST report emails, phone numbers, payment card numbers and
IBANs in text parts as violations with the rule identifiers `pii:email`, `pii:phone`, `pii:card` and
`pii:iban`, and redact each violation in its redaction content.

**Rationale:** D-9; D-8 (the detector redacts). The identifiers follow Bedrock's `pii:` prefix
(`bedrock/guardrails.py:22`).

**Acceptance:**

1. Given `"a@b.example, +48 600 700 800, 4111 1111 1111 1111, DE89 3704 0044 0532 0130 00"`, then
    the violations are exactly `pii:email`, `pii:phone`, `pii:card` and `pii:iban`, and the
    redaction content contains none of the four values.
1. Given `"no personal data"`, then the assessment is empty and the redaction content equals the
    input.

**Source:** D-9.

**Depends on:** FR-49, FR-50, FR-51, FR-63

### FR-49 — PII replacement and restore

**Statement:** The regex PII detector MUST replace each violation by `[<CATEGORY>_<n>]`, with
`<CATEGORY>` one of `EMAIL`, `PHONE`, `CARD`, `IBAN` and `<n>` counting from 1 per category in order
of first occurrence across the text parts of one content, give equal matched strings the same
placeholder, and return a restore that replaces each of its placeholders in text parts by its
original and leaves everything else unchanged.

**Rationale:** D-19.

**Acceptance:**

1. Given `"a@b.example, c@d.example, a@b.example"`, then the redaction content is
    `"[EMAIL_1], [EMAIL_2], [EMAIL_1]"`.
1. Given that redaction's restore and the content `"Write to [EMAIL_2] or [EMAIL_9]."`, then the
    restore returns `"Write to c@d.example or [EMAIL_9]."`.
1. Given a content with no violation, then the redaction's restore is `None`.

**Source:** D-19; D-8.

### FR-50 — Card and IBAN validation

**Statement:** The regex PII detector MUST report a card candidate as violation `pii:card` only when
it passes the Luhn check and an IBAN candidate as violation `pii:iban` only when its mod-97
remainder is 1, and MUST report a candidate failing its check as a near miss of the same rule, with
no score, left unredacted.

**Rationale:** D-23; the checks per [R-4](#references) and [R-5](#references). An IBAN candidate is
two upper-case letters, two digits and up to 30 upper-case letters or digits, at most 34 characters,
optionally grouped by single spaces ([R-4](#references)); the card candidate lengths are OQ-16.

**Acceptance:**

1. Given `"4111 1111 1111 1111"`, then `pii:card` is a violation; given `"4111 1111 1111 1112"`,
    then `pii:card` is a near miss and the text is unchanged.
1. Given `"DE89 3704 0044 0532 0130 00"`, then `pii:iban` is a violation; given
    `"DE88 3704 0044 0532 0130 00"`, then it is a near miss.

**Source:** D-23; [R-4](#references); [R-5](#references).

**Depends on:** OQ-16

### FR-51 — PII phone formats

**Statement:** The regex PII detector MUST match as `pii:phone` a run of 9 to 15 digits, optionally
preceded by `+`, whose digit groups are separated by at most one space, `-` or `.` each, with at
most one group in parentheses, and that is not adjacent to a further digit or letter.

**Rationale:** D-27: international (`+` and country code, at most 15 digits, [R-6](#references)) and
national numbers; phone numbers have no check digit, so no near miss.

**Acceptance:**

1. Given `"+48 600 700 800"`, `"600-700-800"` and `"(22) 123 45 67"`, then each is `pii:phone`.
1. Given `"12345678"` (8 digits) and `"2026-12-22"`, then neither is matched.

**Source:** D-27; [R-6](#references).

### FR-52 — PII detector and non-text parts

**Statement:** The regex PII detector MUST raise `GuardrailsFailure` when the content has a part
other than `TextContent`, in every mode.

**Rationale:** D-24; as Bedrock refuses media rather than report unverified content as safe
(`bedrock/guardrails.py:237-241`).

**Acceptance:**

1. Given a recording privacy State with the detector and content holding a text part and a png
    `ResourceContent`, then `protect` raises `GuardrailsFailure` and records outcome `failed`.

**Source:** D-24.

### FR-53 — Privacy detector required

**Statement:** `GuardrailsPrivacy` MUST take its detector as a required argument without a default.

**Rationale:** D-25; keeps `guardrails/privacy/state.py:62-66`.

**Acceptance:**

1. Given `GuardrailsPrivacy(mode="redacting")`, then Pyright reports a missing argument and the call
    raises `TypeError`.

**Source:** D-25.

### FR-54 — Restore contract

**Statement:** A restore returned by a shipped backend MUST be callable any number of times,
concurrently, without changing state, and MUST NOT record telemetry or log the values it restores.

**Rationale:** The restore holds the original values (D-8, D-19); code rule 5 (no shared mutable
state); D-11.

**Acceptance:**

1. Given one restore, when it is awaited twice concurrently on the same redacted content, then both
    calls return equal content.
1. No `ctx.record_*` or `ctx.log_*` call is made during a restore.

**Source:** D-8; D-11; D-19; code rule 5.

### FR-55 — No automatic wiring

**Statement:** Modules of `draive` outside `draive.guardrails`, the provider clients and the package
exports MUST NOT call a guardrails check.

**Rationale:** D-10.

**Acceptance:**

1. A search of `src/draive` outside those modules for `check_input`, `check_output`, `verify(`,
    `sanitize(` and `protect(` on guardrails States finds nothing.

**Source:** D-10.

### FR-56 — Public surface

**Statement:** `draive.guardrails` and `draive` MUST export exactly the public names of
[Interfaces](#interfaces) and the regex PII detector, and MUST NOT export the enforcement helper.

**Rationale:** AGENTS.md (exports centralized in `src/draive/__init__.py`); code rule 4 (minimal
surface).

**Acceptance:**

1. `from draive import GuardrailsPrivacy, GuardrailsAssessment, GuardrailsMode,  guardrails_regex_pii_detector`
    succeeds.
1. `GuardrailsAnonymization`, `GuardrailsAnonymizedContent`, `GuardrailsContentAnonymizing`,
    `GuardrailsContentDeanonymizing` and `GuardrailsSafetySanitization` are exported by neither.

**Source:** AGENTS.md, Project Layout; D-13.

### FR-57 — Replaced internals

**Statement:** `guardrails/_translation.py` and `guardrails_verdict` MUST be removed.

**Rationale:** The enforcement helper takes both roles (D-5); D-13 allows no shim.

**Acceptance:**

1. Neither `translated` nor `guardrails_verdict` is defined in `src/draive`.

**Source:** D-5; D-13.

### FR-58 — Documentation

**Statement:** The documentation MUST describe the modes, the assessment, near misses, the five
telemetry names of [Telemetry](#telemetry), the regex PII detector, the required State binding and
how an application binds provider moderation methods, and every guardrails example in `docs/`,
`README.md`, `llms.txt` and `skills/draive/references/` MUST run against the new API.

**Rationale:** AGENTS.md (update docs when behavior changes); the metrics table
(`docs/guides/Basics.md:90`) and the example (`docs/getting-started/first-steps.md:132-140`, which
relies on a client registering moderation) change; D-15.

**Acceptance:**

1. `docs/guides/Basics.md` lists the five names with their attributes.
1. `docs/getting-started/first-steps.md` binds `GuardrailsModeration` with a client's moderation
    method and both modes.
1. `make docs` builds with `--strict`.

**Source:** AGENTS.md, Documentation; D-15.

### FR-59 — Changelog

**Statement:** The 0.128.0 section of `CHANGELOG.md` MUST list every breaking change of
[Compatibility and migration](#compatibility-and-migration) under "Breaking" and the regex PII
detector and near-miss telemetry under "Added".

**Rationale:** D-12; the 0.128.0 section exists (`CHANGELOG.md:3`).

**Acceptance:**

1. Each row of [Public API changes](#public-api-changes) has a changelog line.

**Source:** D-12.

### FR-60 — Tests

**Statement:** The tests MUST cover each mode with each result (no violation, violation, near miss
only, backend error, cancellation) for every kind, every telemetry record with its attributes, and
FR-21 for every shipped backend, without network access.

**Rationale:** AGENTS.md, Testing; today only the quality verdict is tested
(`tests/test_telemetry.py:73-85`).

**Acceptance:**

1. `make test` passes and the tests named in [Implementation outline](#implementation-outline)
    exist.

**Source:** AGENTS.md, Testing & CI.

### FR-61 — Quality report in meta

**Statement:** When an evaluator result or scenario has not passed, the verifier of
`GuardrailsQualityVerification.of` MUST set the assessment's `meta` to `performance` with the
result's `performance` and `report` with `result.report(detailed=True)`.

**Rationale:** D-26; keeps what the exception carries today (`guardrails/quality/state.py:58-71`).

**Acceptance:**

1. Given a blocking quality State and an evaluator failing at performance 80.0, then the raised
    `GuardrailsQualityException` has `meta["performance"] == 80.0` and a `meta["report"]` string.

**Source:** D-26; `guardrails/quality/state.py:53-73`.

### FR-62 — Bedrock response scope

**Statement:** The Bedrock backend MUST send `outputScope="FULL"` in input and output requests and
read the assessments of every response, whatever its `action`.

**Rationale:** Derived from D-22: content filters at low confidence that were not acted on are
non-detected entries, which only `FULL` returns ("including any detected and non-detected entries",
[R-3](#references)); today input requests send no scope and output requests `INTERVENTIONS`
(`bedrock/guardrails.py:130-147`).

**Acceptance:**

1. Given a fake client, when input and output checks run, then both `apply_guardrail` calls carry
    `outputScope="FULL"`.

**Source:** D-22; [R-3](#references).

**Depends on:** A-1

### FR-63 — PII detection order

**Statement:** The regex PII detector MUST evaluate candidates in the order email, IBAN, card,
phone, and MUST NOT evaluate a text span already reported, as violation or near miss, by an earlier
category.

**Rationale:** Derived from D-23 and D-27: one span gets one finding, and the formats with a check
(IBAN, card) come before phone numbers, which have none, so a 13-digit card is never reported as a
phone.

**Acceptance:**

1. Given `"4111 1111 1111 1111"`, then the only finding is `pii:card`.
1. Given `"DE89 3704 0044 0532 0130 00"`, then the only finding is `pii:iban`; none of its digit
    groups is reported as `pii:card` or `pii:phone`.

**Source:** D-23; D-27.

**Depends on:** OQ-16

### FR-64 — Bedrock word findings

**Statement:** The Bedrock backend MUST NOT read the `match` field of any assessed entry.

**Rationale:** D-11; `match` holds matched text (A-2); FR-32 names word findings without it.

**Acceptance:**

1. A search of `bedrock/guardrails.py` for `"match"` finds nothing.

**Source:** D-11.

### NFR-1 — Strict typing

**Statement:** The change MUST pass `make lint` (Ruff, Bandit, Pyright strict) with no new ignore,
cast or `Any` beyond the `**extra: Any` of the existing protocols.

**Rationale:** AGENTS.md, Typing & Immutability.

**Acceptance:**

1. `make lint` exits 0; `git diff` adds no `# type: ignore`, `# pyright: ignore` or `cast(`.

**Source:** AGENTS.md.

### NFR-2 — No shared mutable state

**Statement:** Guardrails States, backends, assessments, redactions and restores MUST NOT hold
mutable state shared between checks.

**Rationale:** Code rule 5; concurrent checks run on one State.

**Acceptance:**

1. Given one State, when 50 checks with distinct contents run concurrently with `asyncio.gather`,
    then each result's assessment and content belong to its own input.

**Source:** code rule 5; AGENTS.md, Concurrency.

## Security and failure modes

### Trust boundaries

- Checked content is untrusted; it reaches only the backend, the returned result and, except for
    privacy, the kind exception (FR-13). It never reaches telemetry (FR-21) or logs written by the
    guardrails package (FR-22).
- A restore holds personal data in memory for as long as the caller keeps it (FR-54); the caller
    owns it.
- Provider responses are trusted for scores and names only; Bedrock `match` is never read (FR-32,
    FR-64).

### Failure modes

| Failure                          | Behavior                                                                                     | Requirement |
| -------------------------------- | -------------------------------------------------------------------------------------------- | ----------- |
| Provider down, timeout, error    | `GuardrailsFailure`, outcome `failed`, in every mode                                         | FR-6        |
| Backend raises another exception | `GuardrailsFailure` with cause                                                               | FR-6        |
| Evaluator error                  | `GuardrailsFailure`                                                                          | FR-38       |
| Cancellation                     | re-raised, outcome `cancelled`                                                               | FR-14       |
| Unsupported media (Bedrock)      | `GuardrailsFailure`, as today                                                                | FR-6        |
| Non-text part (PII detector)     | `GuardrailsFailure`, outcome `failed`, in every mode                                         | FR-52       |
| No State bound                   | `ContextStateMissing`                                                                        | FR-4        |
| Telemetry backend error          | logged by haiway, not raised (`haiway/context/observability.py:1194-1200`, per CodeExplorer) | haiway      |

## Compatibility and migration

Nothing is stored, so there is no data migration; rollback is a revert of the change (draft,
Life-cycle dimensions).

### Public API changes

| Change                                                                                                                                                               | Requirement         |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- |
| Every Guardrails State requires a mode; moderation one per direction                                                                                                 | FR-1, FR-3          |
| Unbound class calls raise `ContextStateMissing` instead of passing                                                                                                   | FR-4                |
| Backend protocols return an assessment or a redaction; a backend raising to signal a violation now fails the check                                                   | FR-5, FR-6          |
| `check_input`, `check_output`, `verify` return an assessment; `sanitize` returns `GuardrailsProtectedContent`                                                        | FR-11, FR-12        |
| Exceptions carry violations; `reason` and `replacement` removed                                                                                                      | FR-13               |
| `GuardrailsAnonymization`, `GuardrailsAnonymizedContent`, `GuardrailsContentAnonymizing`, `GuardrailsContentDeanonymizing`, `GuardrailsSafetySanitization` replaced  | FR-46, FR-56        |
| `guardrails.verdicts` gains `guardrails.mode` and outcomes `recorded`, `redacted`; four new telemetry names                                                          | FR-15, FR-16        |
| Bedrock word-policy rule identifiers no longer hold the word                                                                                                         | FR-32               |
| Score floor on `OpenAIModerationConfig` and `MistralModerationConfig`, unset by default                                                                              | FR-28               |
| The OpenAI, Mistral and Bedrock clients no longer register `GuardrailsModeration` and their `features` no longer accept it; applications bind the moderation methods | FR-35               |
| The pass-everything defaults of moderation and quality are removed                                                                                                   | FR-36               |
| Bedrock requests send `outputScope="FULL"` in both directions                                                                                                        | FR-62               |
| Quality exceptions keep the evaluator report in `meta`, taken from the assessment                                                                                    | FR-13, FR-61        |
| Regex safety sanitizer no longer raises; the 3 masking rules block in blocking mode and mask only in redacting mode                                                  | FR-40, FR-43, FR-44 |

### Implementation outline

Each step leaves `make lint` and `make test` passing; it migrates a protocol, its backends and its
tests together. Steps 2 to 5 can run one after another in any order once step 1 is done.

1. **Common types and enforcement helper** (SeniorCodeWriter). `guardrails/types.py` (modes, score,
    violation, near miss, assessment with its derived views, redaction, unredactable, protected
    content, restore and redacting protocols), a new private `guardrails/_enforcement.py`; tests
    `tests/test_guardrails_enforcement.py` covering FR-6 to FR-10, FR-12, FR-14 to FR-23 with a
    fake backend and a recorder of `ctx.record_*`. Keep `_translation.py` and `guardrails_verdict`
    until step 6.
1. **Moderation** (SeniorCodeWriter). `guardrails/moderation/{types,state}.py` (required checkers
    and modes), `openai/{moderation,config,client}.py`, `mistral/{moderation,config,client}.py`
    (assessments, score floor, no registration), `bedrock/{guardrails,client}.py`; tests
    `test_guardrails_moderation_state.py`, `test_openai_moderation.py`,
    `test_mistral_moderation.py`, `test_bedrock_guardrails.py`. FR-3, FR-25 to FR-33, FR-35, FR-36,
    FR-64. The Bedrock near misses (FR-34, FR-62) wait on a live `ApplyGuardrail` call confirming
    A-1 and on OQ-15; until then the Bedrock backend reports violations only.
1. **Quality** (CodeWriter). `guardrails/quality/{types,state}.py`; tests
    `test_guardrails_quality.py`, `test_telemetry.py`. FR-36 to FR-39, FR-61.
1. **Safety** (SeniorCodeWriter). `guardrails/safety/{types,state,regex}.py`; tests
    `test_guardrails_safety_default.py`, `test_guardrails_safety_state.py`. FR-40 to FR-45.
1. **Privacy and the regex PII detector** (SeniorCodeWriter, security-sensitive).
    `guardrails/privacy/{types,state}.py`, a new `guardrails/privacy/regex.py`; new
    `tests/test_guardrails_privacy.py`. FR-46 to FR-54, FR-63. The card candidate lengths of FR-50
    wait on OQ-16.
1. **Cleanup** (CodeWriter). Remove `_translation.py` and `metrics.py` (FR-57), final exports in
    `guardrails/__init__.py` and `src/draive/__init__.py` (FR-56). `make format`, `make lint`,
    `make test` through Runner.
1. **Documentation and changelog** (DocsWriter). FR-58, FR-59; `make docs-lint`, `make docs`.
1. **Review** (CodeReviewer, security focus on content in telemetry, exceptions and restores).

## Coverage

Columns: **N** normal path; **In** input classes; **Err** errors; **Conc** concurrency; **Int**
interruption; **St** states and modes; **Lim** limits; **Sec** security; **Cfg** configuration;
**Obs** observability; **Mig** compatibility; **Life** resource lifecycle.

| Row                     | N                | In                                               | Err                        | Conc                            | Int                                    | St                      | Lim                                         | Sec                                   | Cfg                | Obs                               | Mig          | Life                      |
| ----------------------- | ---------------- | ------------------------------------------------ | -------------------------- | ------------------------------- | -------------------------------------- | ----------------------- | ------------------------------------------- | ------------------------------------- | ------------------ | --------------------------------- | ------------ | ------------------------- |
| Enforcement helper      | FR-7, FR-8, FR-9 | FR-10 (near misses only)                         | FR-6                       | NFR-2                           | FR-14                                  | FR-16                   | N/A: one call per check                     | FR-21                                 | FR-1               | FR-15 to FR-23                    | FR-57        | N/A: holds nothing        |
| Moderation State        | FR-3, FR-11      | FR-4 (unbound), FR-36 (missing checker)          | FR-6                       | NFR-2                           | FR-14                                  | FR-3 (two modes)        | N/A: no limit of its own                    | FR-13                                 | FR-3, FR-36        | FR-15                             | FR-35, FR-36 | N/A: immutable State      |
| OpenAI backend          | FR-26, FR-27     | FR-25, FR-26 (flag, threshold), FR-27 (no floor) | FR-6 (provider)            | NFR-2                           | FR-14                                  | N/A: stateless          | FR-28 (floor range)                         | FR-24                                 | FR-28              | FR-17 to FR-20                    | FR-28        | N/A: no resource          |
| Mistral backend         | FR-29, FR-30     | FR-25 (several results), FR-30 (no floor)        | FR-6                       | NFR-2                           | FR-14                                  | N/A: stateless          | FR-28                                       | FR-24                                 | FR-28              | FR-17 to FR-20                    | FR-28        | N/A: no resource          |
| Bedrock backend         | FR-31, FR-34     | FR-31 (no entries), FR-34 (confidence), OQ-15    | FR-6 (media)               | NFR-2                           | FR-14                                  | FR-31, FR-34 (`action`) | N/A: service limits unchanged               | FR-32, FR-64                          | FR-62              | FR-33                             | FR-32, FR-62 | N/A: no resource          |
| Provider clients        | FR-35            | N/A: no inputs; methods take content as before   | N/A: registers nothing     | N/A: built once at client entry | N/A: no I/O                            | N/A: no state           | N/A: one State per client                   | N/A: no content                       | FR-35              | N/A: registration records nothing | FR-35        | N/A: registers nothing    |
| Quality verifier        | FR-37            | FR-37 (empty scenario)                           | FR-38                      | NFR-2                           | FR-14                                  | FR-39                   | N/A: scores bounded to [0, 1]               | FR-13, FR-21                          | FR-36              | FR-17 to FR-20                    | FR-11, FR-61 | N/A: no resource          |
| Safety State            | FR-12, FR-45     | FR-4                                             | FR-6                       | NFR-2                           | FR-14                                  | FR-44, FR-9             | N/A: no limit of its own                    | FR-13                                 | FR-1, FR-45        | FR-15                             | FR-12        | N/A: immutable            |
| Regex safety sanitizer  | FR-40, FR-42     | FR-41 (validator), FR-42 (non-text)              | N/A: pure function         | NFR-2                           | N/A: no await                          | FR-43 (unredactable)    | N/A: text size unbounded today, unchanged   | FR-22                                 | FR-45 (rules)      | FR-22                             | FR-40        | N/A: no resource          |
| Privacy State           | FR-46, FR-12     | FR-4, FR-53                                      | FR-6, FR-46                | NFR-2                           | FR-14                                  | FR-47                   | N/A: no limit of its own                    | FR-13                                 | FR-53              | FR-15                             | FR-46        | FR-54                     |
| Regex PII detector      | FR-48            | FR-48 (none), FR-50, FR-51, FR-63                | FR-52                      | NFR-2                           | N/A: no await                          | N/A: stateless          | FR-50, FR-51, OQ-16                         | FR-21                                 | N/A: no parameters | FR-22                             | N/A: new     | FR-54                     |
| Restore                 | FR-49            | FR-49 (unknown placeholder)                      | N/A: pure text replacement | FR-54                           | N/A: no I/O                            | N/A: stateless          | N/A: one entry per redacted value           | FR-54                                 | N/A: no parameters | FR-54                             | FR-46        | FR-54                     |
| Telemetry               | FR-15 to FR-20   | FR-19 (no score)                                 | FR-16 (`failed`)           | NFR-2                           | FR-14                                  | FR-16                   | N/A: cardinality bounded by rule sets (A-3) | FR-21, FR-24                          | N/A: no settings   | FR-15 to FR-20                    | FR-15        | N/A: records only         |
| Exceptions              | FR-13            | FR-13 (privacy)                                  | FR-6                       | N/A: immutable values           | N/A: raised after the backend returned | N/A: no state           | N/A: hold one assessment                    | FR-13                                 | N/A: no settings   | N/A: not recorded                 | FR-13        | N/A: owned by the catcher |
| Public surface and docs | FR-56, FR-58     | N/A: no inputs                                   | N/A: no run-time errors    | N/A: static                     | N/A: static                            | N/A: no state           | N/A: no limits                              | FR-21 (docs examples hold no secrets) | N/A: no settings   | FR-58                             | FR-57, FR-59 | N/A: no resources         |

"No await" cells: the regex backends run synchronously within one check.

## Open questions

Two questions are open, raised by the answers of round 1; neither blocks a step as a whole. OQ-1 to
OQ-14 are resolved by D-14 to D-27 (2026-12-22) and kept below as asked, as the record of the
decisions; their "Blocks" lines name the requirements and steps as they stood when asked.

### OQ-15 — Bedrock content filters at higher confidence

- **Header:** Bedrock conf
- **Blocking:** no. **Blocks:** the Bedrock near misses of step 2; FR-34.
- **Question:** AWS Bedrock guardrails rate each harmful-content category as none, low, medium or
    high confidence, and block it only at or above the strength the guardrail is configured with.
    You chose to record low-confidence content that was let through as a near miss. Content rated
    medium or high that a lenient guardrail let through is closer to being blocked. Should it count
    as a near miss too?
- **Options:**
    - **Any confidence let through** — every content-filter rating of low, medium or high that the
        guardrail did not act on is a near miss. Records the closest calls; more near misses on
        lenient guardrails.
    - **Low only** — only low ratings count, as answered; medium and high ratings that were let
        through are not recorded. Matches the answer literally; the closest calls stay invisible.
- **Recommendation:** none; AWS documents no numeric meaning of the ratings ([R-3](#references)).

### OQ-16 — Card number lengths

- **Header:** Card length
- **Blocking:** no. **Blocks:** the card part of step 5; FR-50, FR-63.
- **Question:** The built-in personal-data detector confirms card numbers with their check digit,
    which about 1 in 10 random digit runs also passes. Card numbers have 8 to 19 digits by the
    standard as summarized by secondary sources (the standard itself could not be read); common
    cards have 12 to 19. Which digit runs should it treat as card numbers?
- **Options:**
    - **12 to 19 digits** — the lengths cards are issued with today; fewer dates, order numbers and
        IDs mistaken for cards; very short card numbers, if any, are missed.
    - **8 to 19 digits** — the full range of the standard; also catches short numbers, and redacts
        about 1 in 10 of all 8 to 11 digit numbers in text as cards.
- **Recommendation:** none; the shorter lengths could not be confirmed from the standard
    ([R-5](#references), per WebExplorer).

### OQ-9 — Shape of the assessment

**Resolved:** [D-14](#decisions).

- **Header:** Findings
- **Blocking:** yes. **Blocks:** step 1 and every later step; FR-13, FR-25, FR-26, FR-29, FR-33,
    FR-37.
- **Question:** Every guardrail check will return an "assessment": what it found, split into
    violations (enforced) and near misses (only recorded), each named by a rule and, where the
    provider gives one, a score. The drafted data shape allows one rule to appear twice or as both a
    violation and a near miss, and cannot keep the score of an OpenAI category that the provider's
    own yes/no flag decided (no threshold configured, the default). Which shape should the
    assessment have?
- **Options:**
    - **One entry per rule (Recommended)** — the assessment maps each rule to one finding, which is
        either a violation or a near miss, with an optional score whose threshold is optional (no
        threshold: the provider's flag decided). Duplicates and contradictions cannot be built;
        callers read violations and near misses through two derived views.
    - **Two lists, checked** — the drafted two lists of violations and near misses, built through a
        constructor that merges duplicates (highest score) and drops near misses of violated rules;
        the threshold is optional. Closer to the draft; the invariant lives in one constructor instead
        of the type.
    - **Draft as is** — two plain lists, a score only with a threshold; flag-decided OpenAI and
        Mistral violations lose their score and backends avoid duplicates themselves.
- **Recommendation:** One entry per rule, because the repository's code rules require invalid states
    to be unrepresentable (code rule 1) and the draft's shape represents duplicates.

### OQ-5 — Provider clients and moderation modes

**Resolved:** [D-15](#decisions).

- **Header:** Client modes
- **Blocking:** yes. **Blocks:** step 2; FR-35. Ask before OQ-8.
- **Question:** The OpenAI, Mistral and Bedrock clients register a moderation guardrail
    automatically (OpenAI and Mistral for user input only, Bedrock for input and output), because
    moderation is in their default features. Since every guardrail now needs an explicit mode per
    direction and there is no default, they cannot register it as they do today. How should an
    application get provider moderation with its modes?
- **Options:**
    - **Application builds it (Recommended)** — clients stop registering moderation; they keep the
        moderation methods, and the application binds `GuardrailsModeration(...)` with those methods
        and both modes itself. Explicit and one owner of the modes; every application using provider
        moderation adds a few lines.
    - **Modes on the client** — the client constructor takes required input and output modes when
        moderation is among its features; the client builds the State. Convenient, but every client
        construction with default features now passes modes, also when moderation is unused.
    - **Feature with modes** — moderation leaves the default features; to enable it the application
        passes a moderation feature carrying both modes. Opt-in and compact, at the cost of a new
        feature type per client API.
- **Recommendation:** Application builds it, because the clients build the State from checkers only
    (`openai/client.py:88-89`, `mistral/client.py:63-64`, `bedrock/client.py:43-49`) and a required
    mode (D-1) has no value they could choose.

### OQ-8 — Checks without a backend

**Resolved:** [D-16](#decisions).

- **Header:** Unset checks
- **Blocking:** yes. **Blocks:** steps 2 and 3; FR-3, FR-36.
- **Question:** Moderation (per direction) and quality checks default today to a backend that lets
    everything pass, so an application can bind moderation for input only. With a required mode
    these checks would record "passed" for content nothing checked. What should a moderation
    direction or a quality check without a backend do?
- **Options:**
    - **Backend required (Recommended)** — every moderation direction and every quality check is given
        a backend and a mode; an application that moderates input only binds a backend for output too
        or does not call `check_output`. No silent pass; more setup.
    - **Direction optional, call fails** — a direction can be left out; calling it raises
        `GuardrailsFailure` ("not configured") and records `failed`. Clear at the call, but a failure
        type is used for a configuration mistake.
    - **Keep pass-everything defaults** — today's behavior: an unconfigured check passes and records
        `passed`. No setup change, but telemetry reports content as checked when it was not.
- **Recommendation:** Backend required, because a default that silently selects a real behavior is a
    defect under the repository's code rules (code rule 1).

### OQ-3 — Masking safety rules in blocking mode

**Resolved:** [D-17](#decisions).

- **Header:** Safety block
- **Blocking:** yes. **Blocks:** step 4; FR-44.
- **Question:** The built-in prompt-injection check has 12 rules: 3 replace the suspicious phrase
    with a mask and continue, 9 reject the content (the earlier question had these counts reversed).
    You chose to move masking into a new redacting mode. In blocking mode, what should the 3 masking
    rules do?
- **Options:**
    - **Block like the rest (Recommended)** — in blocking mode any triggered rule raises; masking
        happens only in redacting mode. One rule for all modes; blocking becomes stricter for those 3
        rules.
    - **Still mask** — in blocking mode the 3 rules mask and continue, the 9 raise, as today. Keeps
        today's behavior, but blocking mode then also rewrites content and needs a special case.
- **Recommendation:** Block like the rest, because the decision moved masking into redacting (D-3)
    and the shared enforcement blocks on any violation (FR-7).

### OQ-4 — Rejecting safety rules in redacting mode

**Resolved:** [D-18](#decisions).

- **Header:** Safety redact
- **Blocking:** yes. **Blocks:** step 4; FR-9, FR-16, FR-43.
- **Question:** In the new redacting mode the 3 masking prompt-injection rules mask their match. The
    other 9 rules (instruction override, prompt exfiltration, jailbreak activation, encoded payloads
    and others) have no mask today. What should they do in redacting mode? (In recording mode every
    rule only records.)
- **Options:**
    - **Still reject** — in redacting mode a rule without a mask raises the safety error, outcome
        `blocked`; redacting means "mask what can be masked, reject the rest". Keeps protection
        against the 9 attacks; a redacting check can still raise.
    - **Mask everything** — every rule gets a mask (the 9 a new `[REDACTED:<RULE>]` text) and the mask
        becomes required; redacting never raises for safety. Uniform; the model still sees the rest of
        an attack prompt.
    - **Record only** — rules without a mask are recorded and their text passes unchanged. Redacting
        never raises, but the 9 attacks reach the model.
- **Recommendation:** none; it weighs protection against a mode that never interrupts.

### OQ-6 — Replacement format of the PII detector

**Resolved:** [D-19](#decisions).

- **Header:** PII format
- **Blocking:** no. **Blocks:** step 5; FR-48, FR-49, FR-54.
- **Question:** The built-in personal-data detector (emails, phones, card numbers, IBANs) replaces
    what it finds in redacting mode; you decided the detector chooses the format and can offer to
    put the originals back (restore), for example in the model's answer. What format should it use?
- **Options:**
    - **Numbered, restorable (Recommended)** — `[EMAIL_1]`, `[PHONE_1]`, the same value always the
        same placeholder within one content, with a restore that puts the originals back. Lets the
        model refer to values it cannot see; the restore keeps the values in memory while the caller
        holds it.
    - **Typed, no restore** — `[EMAIL]`, `[PHONE]` for every match, no restore. Simplest; originals
        are gone.
    - **Caller-supplied text** — the detector takes a replacement function per category; no restore.
        Any format; every application writes its own format.
- **Recommendation:** Numbered, restorable, because the existing privacy contract already returns a
    restore function (`guardrails/privacy/types.py:23-26`).

### OQ-1 — Default score floor

**Resolved:** [D-20](#decisions).

- **Header:** Floor value
- **Blocking:** no. **Blocks:** step 2; FR-28.
- **Question:** OpenAI and Mistral moderation score each category from 0 to 1 (the model's
    confidence). A category that did not violate but scores at or above a "score floor" is recorded
    as a near miss. 0.5 was proposed and not confirmed. What should the floor default to?
- **Options:**
    - **0.5 by default** — near misses are recorded out of the box for any unflagged category the
        model rates 50% or more. No setup; the value is not calibrated and the providers warn scores
        drift.
    - **Required setting** — every moderation configuration states its floor. Deliberate, one more
        required setting for everyone.
    - **Off unless set** — no near misses until the application sets a floor. No noise; near misses
        are invisible by default.
- **Recommendation:** none; no source calibrates a value.

### OQ-2 — Near misses of quality checks

**Resolved:** [D-21](#decisions).

- **Header:** Quality near
- **Blocking:** no. **Blocks:** step 3; FR-39.
- **Question:** Quality checks run evaluators that score content from 0 to 1 against a threshold.
    Should a passing score just above the threshold be recorded as a near miss?
- **Options:**
    - **No near misses** — quality records only violations. Nothing to configure; borderline quality
        is invisible.
    - **Optional margin** — the quality check takes an optional margin; a passing score below
        threshold plus margin is a near miss; off when not set. Opt-in.
    - **Required margin** — every quality check states its margin. Always visible; one more setting.
- **Recommendation:** none; it depends on how quality is monitored.

### OQ-7 — Bedrock near misses

**Resolved:** [D-22](#decisions).

- **Header:** Bedrock near
- **Blocking:** no. **Blocks:** Bedrock part of step 2; FR-31, FR-34.
- **Question:** AWS Bedrock guardrails return no scores, only what each policy detected and the
    action taken. A policy can be set to "detect" mode, where it reports what it finds without
    blocking; AWS can also return entries that detected nothing ("full" scope) and confidence levels
    (none, low, medium, high) for content filters. What should count as a Bedrock near miss?
- **Options:**
    - **Detect-mode entries (Recommended)** — a near miss is an entry that was detected but not acted
        on (action none), as returned by default; violations are detected entries that were blocked or
        anonymized. No request change; only guardrails with detect-mode policies yield near misses.
    - **Also low confidence** — as above, plus content filters with low confidence. More signal, but
        AWS documents no numeric meaning for confidence and a high-strength filter blocks even low
        confidence.
    - **No near misses** — Bedrock reports violations only, documented as a backend without a weak
        signal.
- **Recommendation:** Detect-mode entries, because AWS documents detect mode as "take no action but
    return what the guardrail detects" ([R-3](#references)).

### OQ-10 — Card and IBAN validation

**Resolved:** [D-23](#decisions).

- **Header:** PII checks
- **Blocking:** no. **Blocks:** step 5; FR-50.
- **Question:** Card numbers and IBANs carry check digits (the Luhn check for cards, the mod-97
    check for IBANs), so a pattern match can be confirmed. Should the personal-data detector confirm
    them?
- **Options:**
    - **Validate, near miss (Recommended)** — only numbers passing their check are redacted; a match
        failing it is a near miss. Fewer false redactions of order numbers and IDs.
    - **Pattern only** — every digit run of card or IBAN shape is redacted. Catches mistyped numbers;
        redacts unrelated numbers.
- **Recommendation:** Validate, because both formats define a check digit ([R-4](#references),
    [R-5](#references)).

### OQ-11 — PII detector and images

**Resolved:** [D-24](#decisions).

- **Header:** PII media
- **Blocking:** no. **Blocks:** step 5; FR-52.
- **Question:** The regex personal-data detector reads text only; content can also hold images,
    audio, files and structured artifacts. What should it do with them?
- **Options:**
    - **Fail the check (Recommended)** — any non-text part raises a guardrails failure in every mode.
        Never reports unread content as clean; content with images cannot pass this detector.
    - **Pass them unchecked** — non-text parts pass unchanged, as the safety regex does. Works with
        mixed content; personal data in images passes unseen.
- **Recommendation:** Fail the check, because the Bedrock backend already refuses unsupported media
    rather than report unverified content as safe (`bedrock/guardrails.py:237-241`).

### OQ-12 — Default privacy detector

**Resolved:** [D-25](#decisions).

- **Header:** PII default
- **Blocking:** no. **Blocks:** step 5; FR-53.
- **Question:** The privacy guardrail requires a detector today. With the built-in regex detector,
    should it become the default, as the regex prompt-injection rules are for safety?
- **Options:**
    - **Detector required** — the application always passes a detector. Explicit.
    - **Regex by default** — the regex detector applies unless another is given. Shorter setup; an
        application can rely on a detector that misses names and addresses without noticing.
- **Recommendation:** none.

### OQ-13 — Evaluator report on quality errors

**Resolved:** [D-26](#decisions).

- **Header:** Quality info
- **Blocking:** no. **Blocks:** step 3; FR-13.
- **Question:** When a quality check blocks today, its error carries the evaluator's detailed report
    and performance. In the new design the error is built from the assessment, which holds rule
    names and scores only. Should the error still carry the report?
- **Options:**
    - **Drop it** — the error carries the failed evaluators with scores and thresholds. Lean; the
        explanation of the evaluator is lost.
    - **Keep it in meta** — the assessment carries metadata the check copies into the error (never
        into telemetry). Keeps the explanation; one more field on the assessment.
- **Recommendation:** none.

### OQ-14 — Phone number formats

**Resolved:** [D-27](#decisions).

- **Header:** Phone format
- **Blocking:** no. **Blocks:** step 5; FR-51.
- **Question:** Phone numbers have no check digit, so the format alone decides what the
    personal-data detector redacts. Which numbers should it match?
- **Options:**
    - **International only** — numbers starting with `+` and a country code, up to 15 digits with
        spaces or dashes. Few false matches; misses national numbers like `600 700 800`.
    - **Also national** — any run of 9 to 15 digits in phone-like groups. Catches more; also redacts
        dates, order and account numbers.
- **Recommendation:** none.

## Unverified

- Bedrock: whether `outputScope="FULL"` returns detect-mode entries and content filter entries with
    their `confidence` when not detected (A-1); `match` holding raw text rests on one user-guide
    sample (A-2); the `CreateGuardrail` detect settings were not opened. Per WebExplorer,
    [R-3](#references). A live call settles A-1 before the Bedrock step (D-22).
- Mistral score range: documented only for thresholds (0 to 1), not for scores ([R-2](#references),
    per WebExplorer).
- IBAN, card and phone rules rest on secondary sources; ISO 13616, ISO/IEC 7812 and ITU-T E.164
    could not be reached ([R-4](#references) to [R-6](#references), per WebExplorer); the card
    length range is OQ-16.
- Default `features` of the OpenAI and Mistral clients (`openai/client.py:68`,
    `mistral/client.py:50`), the absence of framework callers, the documentation hits and haiway's
    handling of recording errors (`haiway/context/observability.py:1194-1200`) are per CodeExplorer,
    not opened by the author.

## Traceability

| Requirement | Source                                                                                    | Acceptance criteria | Depends on                 |
| ----------- | ----------------------------------------------------------------------------------------- | ------------------- | -------------------------- |
| FR-1        | D-1                                                                                       | 3                   |                            |
| FR-2        | D-2                                                                                       | 2                   |                            |
| FR-3        | D-4                                                                                       | 1                   | FR-36                      |
| FR-4        | D-1; `haiway/context/state.py:46-75`                                                      | 1                   |                            |
| FR-5        | D-5                                                                                       | 1                   |                            |
| FR-6        | D-5; D-7; `guardrails/_translation.py:8-32`                                               | 3                   |                            |
| FR-7        | D-2; D-17                                                                                 | 2                   |                            |
| FR-8        | D-2                                                                                       | 1                   |                            |
| FR-9        | D-2; D-8; D-18                                                                            | 2                   | FR-43                      |
| FR-10       | D-11; draft, Telemetry                                                                    | 1                   |                            |
| FR-11       | draft, Return values; D-5                                                                 | 1                   |                            |
| FR-12       | D-2; D-8; draft, Return values                                                            | 2                   |                            |
| FR-13       | draft, Exceptions and Breaking changes; D-11; D-14; D-26                                  | 4                   |                            |
| FR-14       | `guardrails/metrics.py:53-55`                                                             | 1                   |                            |
| FR-15       | D-11; [Telemetry](#telemetry)                                                             | 1                   |                            |
| FR-16       | draft, Telemetry; D-11; D-18                                                              | 1                   |                            |
| FR-17       | D-11; draft, Telemetry                                                                    | 1                   |                            |
| FR-18       | D-11; draft, Telemetry                                                                    | 1                   |                            |
| FR-19       | D-11; draft, Telemetry; `haiway/context/access.py:954-975`                                | 2                   |                            |
| FR-20       | D-11; draft, Telemetry                                                                    | 1                   |                            |
| FR-21       | D-11; D-26                                                                                | 2                   |                            |
| FR-22       | D-5; draft, Architecture                                                                  | 2                   |                            |
| FR-23       | D-11; derived from FR-17 to FR-20                                                         | 1                   |                            |
| FR-24       | D-11; draft, Risks                                                                        | 1                   |                            |
| FR-25       | D-14; `mistral/moderation.py:116-123`                                                     | 1                   |                            |
| FR-26       | `openai/moderation.py:67-82`; `tests/test_openai_moderation.py:57-103`; D-14              | 3                   |                            |
| FR-27       | D-6; D-20                                                                                 | 3                   | FR-28                      |
| FR-28       | D-6; D-20; R-1; R-2                                                                       | 2                   |                            |
| FR-29       | `mistral/moderation.py:78-106`; `tests/test_mistral_moderation.py:15-70`; D-14            | 1                   |                            |
| FR-30       | D-6; D-20                                                                                 | 2                   | FR-28                      |
| FR-31       | D-22; `bedrock/guardrails.py:30-54`, `150-157`; `tests/test_bedrock_guardrails.py:47-101` | 3                   |                            |
| FR-32       | D-11; draft, Plan step 4                                                                  | 1                   |                            |
| FR-33       | R-3; `bedrock/guardrails.py:26`; D-14                                                     | 2                   |                            |
| FR-34       | D-22; R-3                                                                                 | 3                   | FR-62; OQ-15; A-1          |
| FR-35       | D-15; D-1                                                                                 | 3                   |                            |
| FR-36       | D-16                                                                                      | 2                   |                            |
| FR-37       | draft; `evaluation/evaluator.py:95-122`; `evaluation/scenario.py:51-60`; D-14             | 2                   |                            |
| FR-38       | `guardrails/quality/state.py:44-51`; `tests/test_guardrails_quality.py:21-26`; D-7        | 1                   |                            |
| FR-39       | D-21                                                                                      | 1                   |                            |
| FR-40       | D-5; `guardrails/safety/regex.py:357-401`                                                 | 1                   |                            |
| FR-41       | draft; `guardrails/safety/regex.py:357-401`                                               | 1                   |                            |
| FR-42       | D-3; `guardrails/safety/regex.py:272-305`, `380-401`                                      | 1                   |                            |
| FR-43       | D-18; `guardrails/safety/regex.py:228-353`                                                | 2                   |                            |
| FR-44       | D-17                                                                                      | 1                   |                            |
| FR-45       | `guardrails/safety/state.py:88-92`                                                        | 1                   |                            |
| FR-46       | draft; D-5; D-13                                                                          | 2                   |                            |
| FR-47       | D-2; draft, Exceptions                                                                    | 1                   |                            |
| FR-48       | D-9                                                                                       | 2                   | FR-49, FR-50, FR-51, FR-63 |
| FR-49       | D-19; D-8                                                                                 | 3                   |                            |
| FR-50       | D-23; R-4; R-5                                                                            | 2                   | OQ-16                      |
| FR-51       | D-27; R-6                                                                                 | 2                   |                            |
| FR-52       | D-24                                                                                      | 1                   |                            |
| FR-53       | D-25                                                                                      | 1                   |                            |
| FR-54       | D-8; D-11; D-19; code rule 5                                                              | 2                   |                            |
| FR-55       | D-10                                                                                      | 1                   |                            |
| FR-56       | AGENTS.md, Project Layout; D-13                                                           | 2                   |                            |
| FR-57       | D-5; D-13                                                                                 | 1                   |                            |
| FR-58       | AGENTS.md, Documentation; D-15                                                            | 3                   |                            |
| FR-59       | D-12                                                                                      | 1                   |                            |
| FR-60       | AGENTS.md, Testing & CI                                                                   | 1                   |                            |
| FR-61       | D-26; `guardrails/quality/state.py:53-73`                                                 | 1                   |                            |
| FR-62       | D-22; R-3                                                                                 | 1                   | A-1                        |
| FR-63       | D-23; D-27                                                                                | 2                   | OQ-16                      |
| FR-64       | D-11                                                                                      | 1                   |                            |
| NFR-1       | AGENTS.md                                                                                 | 1                   |                            |
| NFR-2       | code rule 5; AGENTS.md, Concurrency                                                       | 1                   |                            |

"draft" is the architect's draft of 2026-12-21 in the brief's source file, section B; "code rule n"
is rule n of the user's code rules (`~/.claude/agent-rules/code-rules.md`). D-1 to D-11 trace to the
user's decisions of 2026-12-21 and the brief, D-12 and D-13 to the brief, D-14 to D-27 to the user's
answers of 2026-12-22 to OQ-1 to OQ-14.

## References

Web sources were read on 2026-12-22, per WebExplorer.

| ID  | Source                                                                                                                                                                                                                                                                    |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R-1 | OpenAI moderation guide and API reference, `https://developers.openai.com/api/docs/guides/moderation.md`, `https://developers.openai.com/api/reference/resources/moderations.md` (undated): `category_scores` "between 0 and 1"; 13 categories.                           |
| R-2 | Mistral guardrailing, `https://docs.mistral.ai/capabilities/guardrailing` (2026); classifiers endpoint, `https://docs.mistral.ai/api/endpoint/classifiers`: thresholds 0 to 1; score range not stated.                                                                    |
| R-3 | AWS Bedrock `ApplyGuardrail` API reference (API version 2023-09-30), `https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ApplyGuardrail.html`; user guides `guardrails-use-independent-api.html` and `guardrails-harmful-content-handling-options.html`. |
| R-4 | International Bank Account Number, `https://en.wikipedia.org/wiki/International_Bank_Account_Number`: up to 34 characters, mod-97 remainder 1 (ISO 13616 not reached).                                                                                                    |
| R-5 | Payment card number and Luhn algorithm, `https://en.wikipedia.org/wiki/Payment_card_number` (edited 2026-11-30), `https://en.wikipedia.org/wiki/Luhn_algorithm` (ISO/IEC 7812-1 not reached).                                                                             |
| R-6 | E.164, `https://en.wikipedia.org/wiki/E.164`: at most 15 digits (ITU-T E.164 text not reached).                                                                                                                                                                           |
