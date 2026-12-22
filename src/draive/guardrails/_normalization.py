import re
import unicodedata
from array import array
from collections.abc import MutableMapping, MutableSequence
from typing import Final, final

__all__ = ("NormalizedText",)

# ASCII is its own NFKC form: runs of ASCII characters other than a space, with single spaces
# between them, are copied as they are, every other character is normalized on its own
_ASCII_RUN: Final[re.Pattern[str]] = re.compile(
    r"[\x00-\x1f\x21-\x7f]++(?: [\x00-\x1f\x21-\x7f]++)*+"
)


@final
class NormalizedText:
    # The copy of a text that guardrails match against, so that other Unicode forms of the
    # same characters cannot hide a match: every character NFKC-normalized on its own, every
    # space separator an ASCII space, and runs of spaces collapsed into one.
    #
    # Characters are normalized one by one and never composed across: every character of the
    # copy comes from exactly one character of the text, or from a run of spaces, so a match
    # maps back to whole characters of the text. Composition only turns ASCII letters followed
    # by combining marks into other letters, which the ASCII patterns would not match anyway.

    __slots__ = ("_ends", "_length", "_starts", "text")

    def __init__(
        self,
        original: str,
        /,
    ) -> None:
        pieces: MutableSequence[str] = []
        # the span of the original text every character of the copy comes from
        starts: array[int] = array("q")
        ends: array[int] = array("q")
        folded: MutableMapping[str, str] = {}
        spaced: bool = False  # the copy ends with a space

        def append_each(start: int, end: int) -> None:
            nonlocal spaced
            for position in range(start, end):
                character: str = original[position]
                normalized: str | None = folded.get(character)
                if normalized is None:
                    normalized = "".join(
                        " " if unicodedata.category(part) == "Zs" else part
                        for part in unicodedata.normalize("NFKC", character)
                    )
                    folded[character] = normalized

                for part in normalized:
                    if part == " " and spaced:
                        ends[-1] = position + 1  # the space takes the whole run
                        continue

                    pieces.append(part)
                    starts.append(position)
                    ends.append(position + 1)
                    spaced = part == " "

        position: int = 0
        for run in _ASCII_RUN.finditer(original):
            append_each(position, run.start())
            pieces.append(run.group())
            starts.extend(range(run.start(), run.end()))
            ends.extend(range(run.start() + 1, run.end() + 1))
            spaced = False
            position = run.end()

        append_each(position, len(original))

        self.text: str = "".join(pieces)
        self._starts: array[int] = starts
        self._ends: array[int] = ends
        self._length: int = len(original)

    def original_span(
        self,
        start: int,
        end: int,
        /,
    ) -> tuple[int, int]:
        # a boundary inside the expansion of one character takes the whole character
        if start == len(self.text):
            return self._length, self._length

        original_start: int = self._starts[start]
        if end == start:
            return original_start, original_start

        return original_start, self._ends[end - 1]
