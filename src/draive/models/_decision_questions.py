from collections.abc import Callable, Iterator, Sequence

from haiway import Meta

from draive.models.types import (
    DecisionOption,
    DecisionQuestion,
    DecisionSelection,
    DecisionSelectionAnswer,
)

__all__ = (
    "level_criterion",
    "question_key",
    "rated_level_index",
    "selection_answer",
    "selection_questions",
    "verify_questions",
)


def verify_questions(
    questions: Sequence[DecisionQuestion],
    /,
) -> None:
    if not questions:
        raise ValueError("Decision requires at least one question")

    if len({question.identifier for question in questions}) != len(questions):
        raise ValueError("Decision question identifiers have to be unique")


# Shared by the decision adapters asking a System One model (ollama, systemone,
# gemini): questions are keyed by their position, selections are resolved as an
# independent noul question for each of their options.


def question_key(
    index: int,
    /,
) -> str:
    return f"q{index}"


def selection_questions(
    question: DecisionSelection,
    /,
    *,
    key: str,
) -> Iterator[tuple[str, str]]:
    for index, option in enumerate(question.options):
        yield (
            _option_key(key, index=index),
            _option_instructions(question.criteria, option=option),
        )


def selection_answer(
    question: DecisionSelection,
    /,
    *,
    key: str,
    probability: Callable[[str], float | None],
) -> DecisionSelectionAnswer:
    probabilities: dict[str, float] = {}
    for index, option in enumerate(question.options):
        option_probability: float | None = probability(_option_key(key, index=index))
        if option_probability is None:
            raise ValueError("Decision completed without a matching noul answer")

        probabilities[option.identifier] = option_probability

    return DecisionSelectionAnswer(
        identifier=question.identifier,
        selected=tuple(
            option
            for option in question.options
            if probabilities[option.identifier] >= 0.5  # noqa: PLR2004
        ),
        meta=Meta.of({"probabilities": probabilities}),
    )


def level_criterion(
    level: DecisionOption,
    /,
) -> str:
    # score criteria are plain descriptions, the level position is its value
    if level.description:
        return f"{level.identifier}: {level.description}"

    return level.identifier


def rated_level_index(
    probabilities: Sequence[float],
    /,
    *,
    score: float,
) -> int:
    # the most probable level, the score rounded to a level position
    # when the server reported no level probabilities
    if any(probabilities):
        return max(range(len(probabilities)), key=probabilities.__getitem__)

    return min(max(round(score), 0), len(probabilities) - 1)


def _option_key(
    key: str,
    /,
    *,
    index: int,
) -> str:
    return f"{key}_{index}"


def _option_instructions(
    criteria: str,
    /,
    *,
    option: DecisionOption,
) -> str:
    if option.description:
        return f"{criteria}\n\nDoes this option apply? {option.identifier}: {option.description}"

    return f"{criteria}\n\nDoes this option apply? {option.identifier}"
