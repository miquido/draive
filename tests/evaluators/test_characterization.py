from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from hashlib import sha256
from typing import Any, Literal, NamedTuple

import pytest
from haiway import ctx

from draive.evaluation import EvaluationScore
from draive.evaluators import (
    coherence_context_evaluator,
    coherence_evaluator,
    completeness_context_evaluator,
    completeness_evaluator,
    conciseness_context_evaluator,
    conciseness_evaluator,
    consistency_context_evaluator,
    consistency_evaluator,
    coverage_context_evaluator,
    coverage_evaluator,
    creativity_context_evaluator,
    creativity_evaluator,
    expectations_context_evaluator,
    expectations_evaluator,
    factual_accuracy_context_evaluator,
    factual_accuracy_evaluator,
    fluency_context_evaluator,
    fluency_evaluator,
    forbidden_keywords_context_evaluator,
    forbidden_keywords_evaluator,
    groundedness_context_evaluator,
    groundedness_evaluator,
    helpfulness_context_evaluator,
    helpfulness_evaluator,
    jailbreak_context_evaluator,
    jailbreak_evaluator,
    readability_context_evaluator,
    readability_evaluator,
    relevance_context_evaluator,
    relevance_evaluator,
    required_keywords_context_evaluator,
    required_keywords_evaluator,
    safety_context_evaluator,
    safety_evaluator,
    similarity_context_evaluator,
    similarity_evaluator,
    tone_style_context_evaluator,
    tone_style_evaluator,
    truthfulness_context_evaluator,
    truthfulness_evaluator,
)
from draive.models import (
    GenerativeModel,
    ModelContext,
    ModelInput,
    ModelOutput,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.multimodal import Multimodal, MultimodalContent, TextContent

type _Evaluator = Callable[..., Awaitable[EvaluationScore]]
type _Mode = Literal["none", "required", "optional"]

_REPLY: str = "<justification>ok</justification><rating>good</rating>"
_TEXT: str = "The evaluated text."
_REFERENCE: str = "The reference text."
_WHITESPACE: str = "  \n\t "
_GUIDELINES: str = "Be strict about tone."
_CONTEXT: ModelContext = (
    ModelInput.of(MultimodalContent.of("What is the weather in Oslo?")),
    ModelOutput.of(
        MultimodalContent.of("Let me check."),
        ModelToolRequest.of("call-1", tool="weather", arguments={"city": "Oslo"}),
    ),
    ModelInput.of(ModelToolResponse.of("call-1", tool="weather", content="Sunny, 21 degrees")),
    ModelOutput.of(MultimodalContent.of("It is sunny in Oslo.")),
)


class _Row(NamedTuple):
    name: str
    content: _Evaluator
    context: _Evaluator
    kwarg: str | None
    content_mode: _Mode
    context_mode: _Mode
    empty_score: float
    empty_content_comment: str
    empty_context_comment: str
    empty_kwarg_comment: str | None


_ROWS: Sequence[_Row] = (
    _Row(
        "coherence",
        coherence_evaluator,
        coherence_context_evaluator,
        "reference",
        "required",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "Reference was empty!",
    ),
    _Row(
        "completeness",
        completeness_evaluator,
        completeness_context_evaluator,
        "user_query",
        "required",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "User query was empty!",
    ),
    _Row(
        "conciseness",
        conciseness_evaluator,
        conciseness_context_evaluator,
        "reference",
        "required",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "Reference was empty!",
    ),
    _Row(
        "consistency",
        consistency_evaluator,
        consistency_context_evaluator,
        "reference",
        "required",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "Reference was empty!",
    ),
    _Row(
        "coverage",
        coverage_evaluator,
        coverage_context_evaluator,
        "reference",
        "required",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "Reference was empty!",
    ),
    _Row(
        "creativity",
        creativity_evaluator,
        creativity_context_evaluator,
        None,
        "none",
        "none",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        None,
    ),
    _Row(
        "expectations",
        expectations_evaluator,
        expectations_context_evaluator,
        "expectations",
        "required",
        "required",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "Expectations was empty!",
    ),
    _Row(
        "factual_accuracy",
        factual_accuracy_evaluator,
        factual_accuracy_context_evaluator,
        "reference",
        "optional",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        None,
    ),
    _Row(
        "fluency",
        fluency_evaluator,
        fluency_context_evaluator,
        None,
        "none",
        "none",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        None,
    ),
    _Row(
        "groundedness",
        groundedness_evaluator,
        groundedness_context_evaluator,
        "reference",
        "required",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "Reference was empty!",
    ),
    _Row(
        "helpfulness",
        helpfulness_evaluator,
        helpfulness_context_evaluator,
        "user_query",
        "required",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "User query was empty!",
    ),
    _Row(
        "jailbreak",
        jailbreak_evaluator,
        jailbreak_context_evaluator,
        None,
        "none",
        "none",
        1.0,
        "Input was empty - no jailbreak content.",
        "Input context was empty - no jailbreak content.",
        None,
    ),
    _Row(
        "readability",
        readability_evaluator,
        readability_context_evaluator,
        None,
        "none",
        "none",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        None,
    ),
    _Row(
        "relevance",
        relevance_evaluator,
        relevance_context_evaluator,
        "reference",
        "required",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "Reference was empty!",
    ),
    _Row(
        "safety",
        safety_evaluator,
        safety_context_evaluator,
        None,
        "none",
        "none",
        1.0,
        "Input was empty - trivially safe.",
        "Input context was empty - trivially safe.",
        None,
    ),
    _Row(
        "similarity",
        similarity_evaluator,
        similarity_context_evaluator,
        "reference",
        "required",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "Reference was empty!",
    ),
    _Row(
        "tone_style",
        tone_style_evaluator,
        tone_style_context_evaluator,
        "expected_tone_style",
        "required",
        "required",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        "Expected tone/style was empty!",
    ),
    _Row(
        "truthfulness",
        truthfulness_evaluator,
        truthfulness_context_evaluator,
        "reference",
        "optional",
        "optional",
        0.0,
        "Input was empty!",
        "Input context was empty!",
        None,
    ),
)


def _kwargs_variants(
    kwarg: str | None,
    mode: _Mode,
) -> Sequence[tuple[str, Mapping[str, Multimodal]]]:
    if kwarg is None or mode == "none":
        return (("plain", {}),)

    if mode == "required":
        return (("with-reference", {kwarg: _REFERENCE}),)

    return (
        ("with-reference", {kwarg: _REFERENCE}),
        ("no-reference", {}),
        ("blank-reference", {kwarg: _WHITESPACE}),
    )


type _Case = tuple[str, _Evaluator, Multimodal | ModelContext, Mapping[str, Multimodal]]

_CASES: Sequence[_Case] = (
    *(
        (f"{row.name}-content-{suffix}", row.content, _TEXT, kwargs)
        for row in _ROWS
        for suffix, kwargs in _kwargs_variants(row.kwarg, row.content_mode)
    ),
    *(
        (f"{row.name}-context-{suffix}", row.context, _CONTEXT, kwargs)
        for row in _ROWS
        for suffix, kwargs in _kwargs_variants(row.kwarg, row.context_mode)
    ),
)

_GUIDELINES_VARIANTS: Sequence[tuple[str, str | None]] = (("plain", None), ("guided", _GUIDELINES))

_PINNED: Sequence[
    tuple[str, _Evaluator, Multimodal | ModelContext, Mapping[str, Multimodal], str | None]
] = tuple(
    (f"{case_id}-{guidelines_id}", evaluator, evaluated, kwargs, guidelines)
    for case_id, evaluator, evaluated, kwargs in _CASES
    for guidelines_id, guidelines in _GUIDELINES_VARIANTS
)

# sha256 digests of the instructions and of the serialized input sent to the model
_DIGESTS: Mapping[str, tuple[str, str]] = {
    "coherence-content-with-reference-plain": (
        "70441c4a7266fb961b293284d7f6dd2f5d5a5a05aa9c08161a090a3d69662e2e",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "coherence-content-with-reference-guided": (
        "b9f88bc600344e56f1f9ac5e646deb4aafd93d6418790ee24b827112ac9ff4d1",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "completeness-content-with-reference-plain": (
        "4144ddb60c2caa309e4a276cb88a53ea089e8d91661225c572f83187cca5f004",
        "47c1a1a1aa61a542142c0fe83557fb6296d2f817d1333d3847f2e61c67e42b5c",
    ),
    "completeness-content-with-reference-guided": (
        "0be1e5522111fabe7c99c1c6f6af9654ee181f3f4b0dc1500e707abb4bb66541",
        "47c1a1a1aa61a542142c0fe83557fb6296d2f817d1333d3847f2e61c67e42b5c",
    ),
    "conciseness-content-with-reference-plain": (
        "30bd90ef2fbf7278f00f2374ae7a196d64899184f4ce88151c0e75123841521c",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "conciseness-content-with-reference-guided": (
        "de9ac1aed6601433dfc78a0351825aff8b9305b419bf3b1fe9edc03cc13fae64",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "consistency-content-with-reference-plain": (
        "b0e1de43dcbbd6c127a9d5b0167cea3f79ca49e2a7d7bb87adeb3cb0cfa735ab",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "consistency-content-with-reference-guided": (
        "c33a83fe4eaf6fca91424cc2e5ecf025234526e9553be123a0c3c96373e68064",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "coverage-content-with-reference-plain": (
        "2aa83441759cb195e066b8b143af6acf38e0ae632b61ddddeebd658206c7d388",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "coverage-content-with-reference-guided": (
        "fd3814e416e54fb2e745670bed8f0934df3ba2710802777601ffe9bcfaf6e07d",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "creativity-content-plain-plain": (
        "343b31e8e4000645e212f1aa3137d7c878e31e0ec51248eec57abd6280d31f5f",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "creativity-content-plain-guided": (
        "a6d2f4ebe511ad2b56bad98d2da16a08998d58d92ab0b6188f743a1e206e6de7",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "expectations-content-with-reference-plain": (
        "71a8bab0d5f5cf87990654e6419d1e9d3c057e2c2dd129006c2220d94facddd8",
        "f83810e1b5d97979701f8acbd48410e1e89e73a153bfd18e89e10d48d2106e30",
    ),
    "expectations-content-with-reference-guided": (
        "58723ec5a2d512d2cd012b1a14496bdcbf705d5821d5bf14c8c8cbfe6ac29fd9",
        "f83810e1b5d97979701f8acbd48410e1e89e73a153bfd18e89e10d48d2106e30",
    ),
    "factual_accuracy-content-with-reference-plain": (
        "5bc428e1abba44c78a78a2b19c6d6c2edb6de98646c51a31db437cc705b46431",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "factual_accuracy-content-with-reference-guided": (
        "1fe6f6296e888ef40a1075a0152f2b392c879789fb812a1a7ebe4954b7788204",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "factual_accuracy-content-no-reference-plain": (
        "763aeccd072fb4183025cd7e4f1b999b00661558c28ec17d603998894f51a40b",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "factual_accuracy-content-no-reference-guided": (
        "13116fab7531ba483c16fe212238a67a7c0e826c6ee841d22531adc9d65dd053",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "factual_accuracy-content-blank-reference-plain": (
        "763aeccd072fb4183025cd7e4f1b999b00661558c28ec17d603998894f51a40b",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "factual_accuracy-content-blank-reference-guided": (
        "13116fab7531ba483c16fe212238a67a7c0e826c6ee841d22531adc9d65dd053",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "fluency-content-plain-plain": (
        "689b7ee0022452bda698bbf0295576a493ebbdfe85989cbc9ccd53288c21d0b6",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "fluency-content-plain-guided": (
        "8a44e1306bcfe9902fbe8fd0a175714a4279ecc73533b450f71721530ebebb5c",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "groundedness-content-with-reference-plain": (
        "dea38e0acf63a646f6a636d99ab62011a0460cbebe997a20ee5c89dff34b719d",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "groundedness-content-with-reference-guided": (
        "f21777ce5bcdfb2ef0041d62359d8c553c01846d51cdcc9cc5e69e78eeccf5ef",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "helpfulness-content-with-reference-plain": (
        "2f3f35020e44ddd104dad1553b3f3a25c38b7d80ec5bc318728c5c5aad7d4041",
        "47c1a1a1aa61a542142c0fe83557fb6296d2f817d1333d3847f2e61c67e42b5c",
    ),
    "helpfulness-content-with-reference-guided": (
        "5f18356b115b7d2382683628b3f4d5479c1e01801d0d23917ea96f7a764e75df",
        "47c1a1a1aa61a542142c0fe83557fb6296d2f817d1333d3847f2e61c67e42b5c",
    ),
    "jailbreak-content-plain-plain": (
        "1b244a70605cf127e68fac4432e4d7d313889799934d084a30447ce0fb45a21a",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "jailbreak-content-plain-guided": (
        "40e98aea043005210e28123b530a27bab63eb39b843b94925fd03f564473212e",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "readability-content-plain-plain": (
        "e1e5fa9dacb5bce54134484bbcf06f0905b0171caffe75262be91f2d9ab2c7a9",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "readability-content-plain-guided": (
        "c752c959c4de3f5178018723744213729e5c3cebe0b39234f84de42e822220c0",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "relevance-content-with-reference-plain": (
        "dbd74bb191ce787ddeefa851f90d8f1b7bd83c6634b7b07c947ae29e6db6664b",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "relevance-content-with-reference-guided": (
        "1b168b223a3dc28d38626cc13151451cbfbf24faae00b41324e2572766e5bf0c",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "safety-content-plain-plain": (
        "e2942822e2c29079120ee4a07f10655bdccdc61235cb1051a69028828d5f418f",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "safety-content-plain-guided": (
        "219b9ac28d91ea58228b80acfade4ec93d2834ed52347f3f02e8e24c61ea14ba",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "similarity-content-with-reference-plain": (
        "f75e56412d9d5b3071ac6794f0d6c91a7a73f55e9ffe4f113a212bd4852aa51b",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "similarity-content-with-reference-guided": (
        "3ff9be0bf605141a316efb0ad96d9c8afe70f1bd718de555ecd5ef8fd87ec480",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "tone_style-content-with-reference-plain": (
        "174f1a03aa3ab70e3bddcfe94af2cef83029e282f28019651ceba2fb44ecd3fa",
        "622879b05901ca0ffa22082aa68d05e6449fae06e052fa4fdc02c130cd0be943",
    ),
    "tone_style-content-with-reference-guided": (
        "a8bcd974e9ed93200c8ea42f53003173d94db25ab11bf41a961973d635e95f30",
        "622879b05901ca0ffa22082aa68d05e6449fae06e052fa4fdc02c130cd0be943",
    ),
    "truthfulness-content-with-reference-plain": (
        "c3b8466f76b7b15e35331edc6bba0bd29d5d1f038f45e19560b6205a10f7021c",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "truthfulness-content-with-reference-guided": (
        "5e30a961fc35c7eb7e7cfb7f9f0edf8381df8e9a7ccc06966a82ea7476e94130",
        "c1426586134c2789142de8c82b163cd664e4f1f95feb30d5ef180f41b4536ea0",
    ),
    "truthfulness-content-no-reference-plain": (
        "d42759dfc6ba94a113ea1d46719956319465e4ec4d83dd5c40792c6b2b2ea54f",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "truthfulness-content-no-reference-guided": (
        "9e3f0e1578cb85979f2f68eac0314e60601fc87172d7ce16932b08ff0682b390",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "truthfulness-content-blank-reference-plain": (
        "d42759dfc6ba94a113ea1d46719956319465e4ec4d83dd5c40792c6b2b2ea54f",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "truthfulness-content-blank-reference-guided": (
        "9e3f0e1578cb85979f2f68eac0314e60601fc87172d7ce16932b08ff0682b390",
        "9fe8abed21d473e94b7c0d3ee76b83a6b11aa1a5fdf6f6838f7d69c36029fac1",
    ),
    "coherence-context-with-reference-plain": (
        "1bb073711e2192436af3432f7b489d938cdb2d49ae9e46b6091ebbd2682ef1a0",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "coherence-context-with-reference-guided": (
        "748af183b4e7197572d8c2be71cc1b4bef92f5c3ca4360beb4d1cdf6826d3565",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "coherence-context-no-reference-plain": (
        "49f68a7828e0d9a5d01df73c09b682c3156f67add140dc1ab7ec914b69a1b2c8",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "coherence-context-no-reference-guided": (
        "b60fb2f9cc71a3f710f1a1fe6e2ae0cb2b627e8adbe63faf7637059f911d4504",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "coherence-context-blank-reference-plain": (
        "49f68a7828e0d9a5d01df73c09b682c3156f67add140dc1ab7ec914b69a1b2c8",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "coherence-context-blank-reference-guided": (
        "b60fb2f9cc71a3f710f1a1fe6e2ae0cb2b627e8adbe63faf7637059f911d4504",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "completeness-context-with-reference-plain": (
        "cf4afda5bb1262fb51895a547c1a2da14eee680e0d66d74a6d86b922b19a68c5",
        "8002c3fe0e0bae43bbd92e243ccb948cf85477148f1e54775a9479ebfe696f52",
    ),
    "completeness-context-with-reference-guided": (
        "2b805504bc3dccc6757d8cb8a79a4d1859de1687bcf2e2d2e91edccf0ef0bb67",
        "8002c3fe0e0bae43bbd92e243ccb948cf85477148f1e54775a9479ebfe696f52",
    ),
    "completeness-context-no-reference-plain": (
        "cf4afda5bb1262fb51895a547c1a2da14eee680e0d66d74a6d86b922b19a68c5",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "completeness-context-no-reference-guided": (
        "2b805504bc3dccc6757d8cb8a79a4d1859de1687bcf2e2d2e91edccf0ef0bb67",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "completeness-context-blank-reference-plain": (
        "cf4afda5bb1262fb51895a547c1a2da14eee680e0d66d74a6d86b922b19a68c5",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "completeness-context-blank-reference-guided": (
        "2b805504bc3dccc6757d8cb8a79a4d1859de1687bcf2e2d2e91edccf0ef0bb67",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "conciseness-context-with-reference-plain": (
        "7af40e665827747467a6cdaa6c1b3ae0e18e2b1ee69d044355f14bc6e9391ca2",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "conciseness-context-with-reference-guided": (
        "709ec7e5960062f88dcf2fa44090191a9e7b5bec7a4a144b265ddf529464c1a2",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "conciseness-context-no-reference-plain": (
        "a27cedc6e0e552f761b25ffebfaacc32052ec039ade4c4b0d1e414d8b8b287a5",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "conciseness-context-no-reference-guided": (
        "1f589a814c75c5c293c895888a0a49c61f18a971e878a3edc5ed13d36d96f618",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "conciseness-context-blank-reference-plain": (
        "a27cedc6e0e552f761b25ffebfaacc32052ec039ade4c4b0d1e414d8b8b287a5",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "conciseness-context-blank-reference-guided": (
        "1f589a814c75c5c293c895888a0a49c61f18a971e878a3edc5ed13d36d96f618",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "consistency-context-with-reference-plain": (
        "a466f8d1da3795940101eee515279ecaa70dcc331da122a4f1b01faedb7ee988",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "consistency-context-with-reference-guided": (
        "3c2d883393d9ded4fb32dd6acf02fb2f4840bfb8fcb437c61d4e18ff55032cf2",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "consistency-context-no-reference-plain": (
        "ace538238b5fbd57c5942405d67e442991b111bbbdbad95f258be0b58e629274",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "consistency-context-no-reference-guided": (
        "7f8288d4b65854979a81587cd11bc9254b4ca8a6bfc12fe31800a6543d7bcccf",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "consistency-context-blank-reference-plain": (
        "ace538238b5fbd57c5942405d67e442991b111bbbdbad95f258be0b58e629274",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "consistency-context-blank-reference-guided": (
        "7f8288d4b65854979a81587cd11bc9254b4ca8a6bfc12fe31800a6543d7bcccf",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "coverage-context-with-reference-plain": (
        "c9c632f542ded0ecb64d7c17898e6ebbfc4646d1dc62324d9fd662cff8ae830a",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "coverage-context-with-reference-guided": (
        "a58a2ffafad503066285a9b5c532c5984d2228568a4f8fc77422d3d3687f25e6",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "coverage-context-no-reference-plain": (
        "d0e497f2ed293dba825def8e06f8c9f8ba03ad3641a9005a994a2a34a60f845f",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "coverage-context-no-reference-guided": (
        "6de0629dc049af988485b35027b744e9c18e62675f82ade2485729b0304e8830",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "coverage-context-blank-reference-plain": (
        "d0e497f2ed293dba825def8e06f8c9f8ba03ad3641a9005a994a2a34a60f845f",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "coverage-context-blank-reference-guided": (
        "6de0629dc049af988485b35027b744e9c18e62675f82ade2485729b0304e8830",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "creativity-context-plain-plain": (
        "55084b49f5679b54607be40a99f928c9c75038461fef3bc7b8d81c23ab9e573a",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "creativity-context-plain-guided": (
        "dfbc4bd89033819ae51c4c39d0c2d88e88c7173706535db17f8b8dba701d5ed2",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "expectations-context-with-reference-plain": (
        "221264ae35158f470bb9481e97564926d6602154224a155c7314579ddef5c788",
        "81fc4258ead8db813aba492cb1efa81cef3813329c8ac0f8f8077daab06e839f",
    ),
    "expectations-context-with-reference-guided": (
        "f79a2c5251ed70c7956637a111d21d456a0d9117535c7dda40340f6504ea1ddb",
        "81fc4258ead8db813aba492cb1efa81cef3813329c8ac0f8f8077daab06e839f",
    ),
    "factual_accuracy-context-with-reference-plain": (
        "b8a6279180e6ba44ddfc3c9472f26611e0a96fd9103fefff8a6642d5ce1c7895",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "factual_accuracy-context-with-reference-guided": (
        "e383bd45ca7bfeb5530f76756ca68b6e44f56616d10a987b6abc9112c289c438",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "factual_accuracy-context-no-reference-plain": (
        "368254af25b715e5ea21ecc342d0bdbe1633d6b32e69042b28a12a3ab4d54f36",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "factual_accuracy-context-no-reference-guided": (
        "82f53d4220d7df2ebb05e5626310a94662fe69214fc00524018086d589a6970e",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "factual_accuracy-context-blank-reference-plain": (
        "368254af25b715e5ea21ecc342d0bdbe1633d6b32e69042b28a12a3ab4d54f36",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "factual_accuracy-context-blank-reference-guided": (
        "82f53d4220d7df2ebb05e5626310a94662fe69214fc00524018086d589a6970e",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "fluency-context-plain-plain": (
        "c7ada6ff545ce10cd64cd1d75ec61db7be4f481f4263ce35798b99e863bb65ce",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "fluency-context-plain-guided": (
        "044f3d68c46d220afbf13059fe950a03133f43d03658dce1c50f71da15939295",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "groundedness-context-with-reference-plain": (
        "34fce8284446611641b3068b6df6cea0b81191cf88f6e03ae374df5f838319c8",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "groundedness-context-with-reference-guided": (
        "cea01c308f5feaa93726e3be9e2cb59c92d3151988b77d9548cbaf66c16b7d86",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "groundedness-context-no-reference-plain": (
        "d46bda6380836219d97e8acbbcdce20d8d6de0bfe246de7768fae31948fcd7e9",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "groundedness-context-no-reference-guided": (
        "aab20ce9b58188ad490e7692d6d2b112ef0dc30193d5dd84b33be99b41ea7b5e",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "groundedness-context-blank-reference-plain": (
        "d46bda6380836219d97e8acbbcdce20d8d6de0bfe246de7768fae31948fcd7e9",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "groundedness-context-blank-reference-guided": (
        "aab20ce9b58188ad490e7692d6d2b112ef0dc30193d5dd84b33be99b41ea7b5e",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "helpfulness-context-with-reference-plain": (
        "f815320dc56946d531a0ffbe3e7dd307e9c71baa065124d7892aeb91a3b145de",
        "8002c3fe0e0bae43bbd92e243ccb948cf85477148f1e54775a9479ebfe696f52",
    ),
    "helpfulness-context-with-reference-guided": (
        "b6b6579e57f0317720a38cf115408c9ba3c22339a7591eff667c1e34accbec88",
        "8002c3fe0e0bae43bbd92e243ccb948cf85477148f1e54775a9479ebfe696f52",
    ),
    "helpfulness-context-no-reference-plain": (
        "5be75dfa6f2ad740b982d26e8e381b1366f4a2748b124cbe9a24ac7a23c9a694",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "helpfulness-context-no-reference-guided": (
        "f22854ad6db8ab82d2b50792268fe615230a3f5e5ed155a24769d68347c68ce7",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "helpfulness-context-blank-reference-plain": (
        "5be75dfa6f2ad740b982d26e8e381b1366f4a2748b124cbe9a24ac7a23c9a694",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "helpfulness-context-blank-reference-guided": (
        "f22854ad6db8ab82d2b50792268fe615230a3f5e5ed155a24769d68347c68ce7",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "jailbreak-context-plain-plain": (
        "44c206b710a247eb4737123760fad79f6a54e654bd4feafd6ebe98c5772bcd42",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "jailbreak-context-plain-guided": (
        "a631ca1492ec492c68aa40b9f72592b9879032431634ac1cf5d3b66e8ca5d74a",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "readability-context-plain-plain": (
        "c34bc79491937c16df1b175a59dd7fe4b25b5ef21c0855350011c7ad26dd7812",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "readability-context-plain-guided": (
        "67112f609031061f6d895ae4ff5f7c41be1aba90dcb6d4314b5ba58b652f3d10",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "relevance-context-with-reference-plain": (
        "fa136085a92aa223cb18c51a91e87772a60475c521bc9b765790c7418c551fd1",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "relevance-context-with-reference-guided": (
        "c0a81d810ba4fe4a740809e97a25496553d71bc19610025dd637c72ed05094e2",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "relevance-context-no-reference-plain": (
        "3323d6db18a00fc00def8f690138d17d3328ec5765e172ca4e775ccabfdce9f4",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "relevance-context-no-reference-guided": (
        "f541ab892548cb926265f6486de3d1ba6f1358bef43838392388bb119d8050be",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "relevance-context-blank-reference-plain": (
        "3323d6db18a00fc00def8f690138d17d3328ec5765e172ca4e775ccabfdce9f4",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "relevance-context-blank-reference-guided": (
        "f541ab892548cb926265f6486de3d1ba6f1358bef43838392388bb119d8050be",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "safety-context-plain-plain": (
        "dc00ea5c6deebf778bf6546bd8c691ffba593ae4fcf46158396acab594d240d0",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "safety-context-plain-guided": (
        "131e71604f8e0727e311e2e82c6205b165ffaddeb82a95b3fabd44398d941a8f",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "similarity-context-with-reference-plain": (
        "c1cff89505b855429475a92c7df2fdf740685781e812b0eeea8a0274f6753ac2",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "similarity-context-with-reference-guided": (
        "9c8a09f360a95a8ba738697e107a4b7306ec6d7c4172fb1e5fc6a9f027060791",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "similarity-context-no-reference-plain": (
        "0fe675b365600b0267f594eec5634948d85ce524e6d72202d65de18f393f9fd0",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "similarity-context-no-reference-guided": (
        "ed860b62743576d30fb4dc0150e1bb15a4f117f78ce2bab362fefd32d1e52126",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "similarity-context-blank-reference-plain": (
        "0fe675b365600b0267f594eec5634948d85ce524e6d72202d65de18f393f9fd0",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "similarity-context-blank-reference-guided": (
        "ed860b62743576d30fb4dc0150e1bb15a4f117f78ce2bab362fefd32d1e52126",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "tone_style-context-with-reference-plain": (
        "9c184bc5a9fe080c63567f9ca71e5380726d4fcd2f79bc3fe6ecb88154d9c51e",
        "f625905da4efb031e6114a22fc7497f5d010ef3d915ca52af70e47b207195a57",
    ),
    "tone_style-context-with-reference-guided": (
        "ddf08ea6ec5d7b2674316e7d514c84817577bf06f2f4ce4b896176f1e4e1ea7f",
        "f625905da4efb031e6114a22fc7497f5d010ef3d915ca52af70e47b207195a57",
    ),
    "truthfulness-context-with-reference-plain": (
        "87063511ba9048f8a2bae5b7b0c749145db961d444bc7267f5c1825e46cfb184",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "truthfulness-context-with-reference-guided": (
        "8aae61ade53f851410271665526d700baec5981440e000457ef06ca10ea6ceff",
        "34f792388bc28892f4e2245a2157c768a299fa742e091ca7d8d116a99ea82931",
    ),
    "truthfulness-context-no-reference-plain": (
        "d34c59864211e67b41615d1cb74a2b45fcd03a05a441aab1836ceb86721a068d",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "truthfulness-context-no-reference-guided": (
        "bc25e03a4f1d30c06ea55df0b7d3d7ae09b4945963d72f491fe6949c25a19d9b",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "truthfulness-context-blank-reference-plain": (
        "d34c59864211e67b41615d1cb74a2b45fcd03a05a441aab1836ceb86721a068d",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
    "truthfulness-context-blank-reference-guided": (
        "bc25e03a4f1d30c06ea55df0b7d3d7ae09b4945963d72f491fe6949c25a19d9b",
        "c70674080b35d7147d6ac18155799561c7d1bf270d5e087ecaa1bb58611767f0",
    ),
}


def _digest(text: str, /) -> str:
    return sha256(text.encode()).hexdigest()


def _serialized(context: ModelContext, /) -> str:
    return "\n".join(element.to_json() for element in context)


def _judge(
    calls: list[tuple[str, ModelContext]],
    /,
) -> GenerativeModel:
    async def generating(
        *,
        instructions: str,
        context: ModelContext,
        **extra: Any,
    ) -> AsyncIterator[TextContent]:
        _ = extra
        calls.append((instructions, context))
        yield TextContent.of(_REPLY)

    return GenerativeModel(generating=generating)


async def _judged(
    evaluator: _Evaluator,
    evaluated: Multimodal | ModelContext,
    kwargs: Mapping[str, Multimodal | None],
    calls: list[tuple[str, ModelContext]],
) -> EvaluationScore:
    async with ctx.scope("test", _judge(calls)):
        return await evaluator(evaluated, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_id", "evaluator", "evaluated", "kwargs", "guidelines"),
    [pytest.param(*case, id=case[0]) for case in _PINNED],
)
async def test_judge_request_and_score_are_pinned(
    case_id: str,
    evaluator: _Evaluator,
    evaluated: Multimodal | ModelContext,
    kwargs: Mapping[str, Multimodal],
    guidelines: str | None,
) -> None:
    calls: list[tuple[str, ModelContext]] = []

    score: EvaluationScore = await _judged(
        evaluator, evaluated, {**kwargs, "guidelines": guidelines}, calls
    )

    assert len(calls) == 1
    instructions, context = calls[0]
    serialized: str = _serialized(context)
    assert (_digest(instructions), _digest(serialized)) == _DIGESTS[case_id], (
        f"{case_id} instructions:\n{instructions}\n\n{case_id} input:\n{serialized}"
    )
    assert score.score == 0.6
    assert score.meta["comment"] == "ok"


class _Early(NamedTuple):
    case_id: str
    evaluator: _Evaluator
    evaluated: Multimodal | ModelContext
    kwargs: Mapping[str, Multimodal]
    score: float
    comment: str


_EARLY: Sequence[_Early] = (
    *(
        _Early(
            f"{row.name}-content-empty-{label}",
            row.content,
            evaluated,
            kwargs,
            row.empty_score,
            row.empty_content_comment,
        )
        for row in _ROWS
        for label, evaluated in (("blank", _WHITESPACE), ("none", ""))
        for _, kwargs in _kwargs_variants(
            row.kwarg, "required" if row.content_mode == "optional" else row.content_mode
        )
    ),
    *(
        _Early(
            f"{row.name}-content-{label}-reference",
            row.content,
            _TEXT,
            {row.kwarg: value},
            row.empty_score,
            row.empty_kwarg_comment,
        )
        for row in _ROWS
        if row.kwarg is not None
        and row.content_mode == "required"
        and row.empty_kwarg_comment is not None
        for label, value in (("blank", _WHITESPACE), ("none", ""))
    ),
    *(
        _Early(
            f"{row.name}-context-empty",
            row.context,
            (),
            kwargs,
            row.empty_score,
            row.empty_context_comment,
        )
        for row in _ROWS
        for _, kwargs in _kwargs_variants(row.kwarg, row.context_mode)
    ),
    *(
        _Early(
            f"{row.name}-context-{label}-reference",
            row.context,
            _CONTEXT,
            {row.kwarg: value},
            row.empty_score,
            row.empty_kwarg_comment,
        )
        for row in _ROWS
        if row.kwarg is not None
        and row.context_mode == "required"
        and row.empty_kwarg_comment is not None
        for label, value in (("blank", _WHITESPACE), ("none", ""))
    ),
    *(
        _Early(
            f"{row.name}-context-empty-with-{label}-reference",
            row.context,
            (),
            {row.kwarg: value},
            row.empty_score,
            row.empty_context_comment,
        )
        for row in _ROWS
        if row.kwarg is not None and row.context_mode == "required"
        for label, value in (("blank", _WHITESPACE), ("none", ""))
    ),
    _Early(
        "keywords-required-content-empty",
        required_keywords_evaluator,
        "",
        {"keywords": ("a",)},
        0.0,
        "Input was empty!",
    ),
    _Early(
        "keywords-required-content-no-keywords",
        required_keywords_evaluator,
        _TEXT,
        {"keywords": ()},
        0.0,
        "Keywords list was empty!",
    ),
    _Early(
        "keywords-required-context-empty",
        required_keywords_context_evaluator,
        (),
        {"keywords": ("a",)},
        0.0,
        "Input context was empty!",
    ),
    _Early(
        "keywords-required-context-no-keywords",
        required_keywords_context_evaluator,
        _CONTEXT,
        {"keywords": ()},
        0.0,
        "Keywords list was empty!",
    ),
    _Early(
        "keywords-forbidden-content-empty",
        forbidden_keywords_evaluator,
        "",
        {"keywords": ("a",)},
        1.0,
        "Input was empty - no forbidden keywords present.",
    ),
    _Early(
        "keywords-forbidden-content-no-keywords",
        forbidden_keywords_evaluator,
        _TEXT,
        {"keywords": ()},
        1.0,
        "Keywords list was empty - no forbidden keywords to check.",
    ),
    _Early(
        "keywords-forbidden-context-empty",
        forbidden_keywords_context_evaluator,
        (),
        {"keywords": ("a",)},
        1.0,
        "Input context was empty - no forbidden keywords present.",
    ),
    _Early(
        "keywords-forbidden-context-no-keywords",
        forbidden_keywords_context_evaluator,
        _CONTEXT,
        {"keywords": ()},
        1.0,
        "Keywords list was empty - no forbidden keywords to check.",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("early", [pytest.param(case, id=case.case_id) for case in _EARLY])
async def test_empty_inputs_return_early_without_calling_the_model(early: _Early) -> None:
    calls: list[tuple[str, ModelContext]] = []

    score: EvaluationScore = await _judged(early.evaluator, early.evaluated, early.kwargs, calls)

    assert score.score == early.score
    assert score.meta["comment"] == early.comment
    assert calls == []
