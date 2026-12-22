import re
import unicodedata
from array import array
from bisect import bisect_right
from collections.abc import Iterable, Iterator, MutableMapping, MutableSequence
from typing import Final, final

__all__ = ("NormalizedText",)

# ASCII other than a space or a tab is its own fold: runs of it, with single spaces between
# them, are copied as they are, every other character is folded on its own
_ASCII_RUN: Final[re.Pattern[str]] = re.compile(
    r"[\x00-\x08\x0a-\x1f\x21-\x7f]++(?: [\x00-\x08\x0a-\x1f\x21-\x7f]++)*+"
)
# Default_Ignorable_Code_Point of the Unicode Character Database 17.0; with every format
# character (Cf) these are invisible and dropped from the copy
_IGNORABLE: Final[frozenset[str]] = frozenset(
    chr(code)
    for first, last in (
        (0x00AD, 0x00AD),
        (0x034F, 0x034F),
        (0x061C, 0x061C),
        (0x115F, 0x1160),
        (0x17B4, 0x17B5),
        (0x180B, 0x180F),
        (0x200B, 0x200F),
        (0x202A, 0x202E),
        (0x2060, 0x206F),
        (0x3164, 0x3164),
        (0xFE00, 0xFE0F),
        (0xFEFF, 0xFEFF),
        (0xFFA0, 0xFFA0),
        (0xFFF0, 0xFFF8),
        (0x1BCA0, 0x1BCA3),
        (0x1D173, 0x1D17A),
        (0xE0000, 0xE0FFF),
    )
    for code in range(first, last + 1)
)


def _folded(character: str) -> str:
    category: str = unicodedata.category(character)
    if category == "Cf" or character in _IGNORABLE:
        return ""

    if category == "Zs" or character == "\t":
        return " "

    if category == "Nd":
        return str(unicodedata.decimal(character))

    if category == "Pd" or character == "\u2212":  # dashes and the minus sign
        return "-"

    return _compatible(character, category)


def _compatible(
    character: str,
    category: str,
) -> str:
    normalized: str = unicodedata.normalize("NFKC", character)
    if (
        normalized == character
        # superscripts and subscripts are other characters than the letters and digits they
        # show, e.g. a footnote mark after a number
        or unicodedata.decomposition(character).startswith(("<super>", "<sub>"))
        # a character that is not a letter never becomes letters or digits: circled and
        # parenthesized numbers, fractions, roman numerals, squared words and the like stay
        or (
            category[0] != "L" and any(unicodedata.category(part)[0] in "LN" for part in normalized)
        )
    ):
        return character

    # every character of an NFKC form is its own NFKC form: this folds only spaces and dashes
    return "".join(_folded(part) for part in normalized)


@final
class _Copying:
    # the copy of a text in the making, see NormalizedText

    __slots__ = (
        "_copied",
        "_covered",
        "_folds",
        "_kept",
        "_original",
        "_pieces",
        "_spaced",
        "segments",
    )

    def __init__(
        self,
        original: str,
        /,
    ) -> None:
        self._original: str = original
        # the copy is joined from slices of the text copied as they are and from folds
        self._pieces: MutableSequence[str] = []
        # the copy as segments of four numbers: from the index of the copy the segment starts
        # at, every `width` characters of the copy come from `span` characters of the text,
        # from the index of the text `origin` on; 32-bit until a number does not fit
        self.segments: array[int] = array("i")
        self._folds: MutableMapping[str, str] = {}  # folds other than the character itself
        self._copied: int = 0  # length of the copy
        self._covered: int = 0  # end of the text the last character of the copy comes from
        self._kept: int = 0  # start of the text copied as it is and not in pieces yet
        self._spaced: bool = False  # the copy ends with a space

    def text(self) -> str:
        self._pieces.append(self._original[self._kept :])
        return "".join(self._pieces)

    def _record(
        self,
        *values: int,
    ) -> None:
        try:
            self.segments.extend(array(self.segments.typecode, values))

        except OverflowError:
            self.segments = array("q", self.segments)
            self.segments.extend(values)

    def keep_run(
        self,
        start: int,
        end: int,
    ) -> None:
        # a run of ASCII copied as it is, ending with other than a space
        self._keep(start, end - start, 1)
        self._spaced = False

    def _keep(
        self,
        position: int,
        count: int,
        width: int,
    ) -> None:
        # each of count characters from position becomes width characters of the copy
        if (
            not self.segments
            or self._covered != position
            or self.segments[-2] != width
            or self.segments[-1] != 1  # a run of spaces
        ):
            self._record(self._copied, position, width, 1)

        self._copied += count * width
        self._covered = position + count

    def _extend_space(
        self,
        position: int,
    ) -> None:
        # the space ending the copy takes the character at position, it is wholly spaces
        copy_start, origin, width, span = self.segments[-4:]
        if width != 1:
            return  # the space is a part of the fold of a character, it stays with it

        space: int = origin + (self._copied - 1 - copy_start) * span
        if copy_start == self._copied - 1:
            del self.segments[-4:]

        self._record(self._copied - 1, space, 1, position + 1 - space)
        self._covered = position + 1

    def fold(
        self,
        start: int,
        end: int,
    ) -> None:
        for position in range(start, end):
            character: str = self._original[position]
            folded: str | None = self._folds.get(character)
            if folded is None:
                folded = _folded(character)
                if folded != character:
                    self._folds[character] = folded

            if self._spaced and folded and not folded.strip(" "):
                self._extend_space(position)
                folded = ""

            elif self._spaced:
                folded = folded.lstrip(" ")

            if folded == character:
                self._keep(position, 1, 1)
                self._spaced = character == " "
                continue

            if self._kept < position:
                self._pieces.append(self._original[self._kept : position])

            self._kept = position + 1
            if folded:
                self._pieces.append(folded)
                self._keep(position, 1, len(folded))
                self._spaced = folded.endswith(" ")


@final
class NormalizedText:
    # The copy of a text that guardrails match against, so that other forms of the same
    # characters cannot hide a match. Every character is folded on its own: format and other
    # default-ignorable characters are dropped, space separators and tabs become an ASCII space,
    # decimal digits ASCII digits, dashes and the minus sign an ASCII hyphen-minus, and other
    # characters their NFKC form, except superscripts, subscripts and characters that are not
    # letters but would become letters or digits. Runs of spaces collapse into one.
    #
    # Characters are folded one by one and never composed across: every character of the copy
    # comes from exactly one character of the text, or from a run of spaces, so a match maps
    # back to whole characters of the text. Composition only turns ASCII letters followed by
    # combining marks into other letters, which the ASCII patterns would not match anyway.

    __slots__ = ("_length", "_segments", "_text")

    def __init__(
        self,
        original: str,
        /,
    ) -> None:
        copying: _Copying = _Copying(original)
        position: int = 0
        for run in _ASCII_RUN.finditer(original):
            copying.fold(position, run.start())
            copying.keep_run(run.start(), run.end())
            position = run.end()

        copying.fold(position, len(original))
        self._text: str = copying.text()
        self._segments: array[int] = copying.segments
        self._length: int = len(original)

    @property
    def text(self) -> str:
        return self._text

    def _unit(
        self,
        index: int,
        /,
    ) -> tuple[int, int]:
        # the span of the text the character of the copy at index comes from
        starts: range = range(0, len(self._segments), 4)
        found: int = starts[bisect_right(starts, index, key=self._segments.__getitem__) - 1]
        copy_start, origin, width, span = self._segments[found : found + 4]
        start: int = origin + (index - copy_start) // width * span
        return start, start + span

    def original_spans[Payload](
        self,
        spans: Iterable[tuple[int, int, Payload]],
        /,
    ) -> Iterator[tuple[int, int, Payload]]:
        # spans of the copy in order of their start and not overlapping become disjoint spans of
        # whole characters of the text: a boundary inside the fold of one character takes the
        # whole character, and spans sharing a character merge, keeping the first payload
        merged: tuple[int, int, Payload] | None = None
        for start, end, payload in spans:
            original_start: int
            original_end: int
            if start == len(self._text):
                original_start = original_end = self._length

            elif start == end:
                original_start = original_end = self._unit(start)[0]

            else:
                original_start = self._unit(start)[0]
                original_end = self._unit(end - 1)[1]

            if merged is None:
                merged = (original_start, original_end, payload)

            elif original_start < merged[1]:
                merged = (merged[0], max(merged[1], original_end), merged[2])

            else:
                yield merged
                merged = (original_start, original_end, payload)

        if merged is not None:
            yield merged
