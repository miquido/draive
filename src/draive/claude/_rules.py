from collections.abc import Mapping, Sequence
from functools import cache
from typing import Final

__all__ = (
    "file_pattern",
    "hidden_patterns",
    "scoped_tools",
)

# tools working with paths, allowed within the directories of the run only - their bare names would
# allow them to work with any path the process can reach, i.e. to read the keys of the user
_READ_TOOLS: Final[Sequence[str]] = ("Read", "Grep", "Glob")
# permission rules of every tool changing files are the ones of `Edit`, `Write(path)` never matches
_EDIT_TOOLS: Final[Sequence[str]] = ("Edit", "Write", "MultiEdit", "NotebookEdit")


def _escaped_pattern(
    path: str,
    /,
) -> str:
    # characters special within glob patterns would match other paths
    return "".join(f"\\{char}" if char in "\\*?[]" else char for char in path)


def hidden_patterns(
    root: str,
    allowed: Sequence[str],
    /,
) -> Sequence[str]:
    # a denied rule wins over an allowed one, so a directory which holds an allowed one can not
    # be denied as a whole: everything within it but the path to the allowed ones is
    if root in allowed:
        return ()

    inside: list[str] = [
        path[len(root) :].lstrip("/") for path in allowed if path.startswith(root.rstrip("/") + "/")
    ]
    if not inside:
        return (_directory_pattern(root), file_pattern(root))

    patterns: list[str] = []
    names: dict[str, list[str]] = {}
    for relative in inside:
        head, _, rest = relative.partition("/")
        names.setdefault(_case_key(head), []).append(rest)

    base: str = _escaped_pattern(root.rstrip("/"))
    for pattern in _siblings_except(tuple(names)):
        patterns.extend(
            (
                file_pattern(f"{base}/{pattern}", True),
                _directory_pattern(f"{base}/{pattern}", True),
            )
        )

    for name, rests in names.items():
        if "" in rests:  # the directory itself is allowed
            continue

        child: str = f"{root.rstrip('/')}/{name}"
        patterns.extend(hidden_patterns(child, [f"{child}/{rest}" for rest in rests]))

    return tuple(patterns)


def _other_characters(
    excluded: Sequence[str],
    /,
) -> str:
    # the matcher of the rules has no negated classes - `[^.]` and `[!.]` both match a dot - and
    # ignores case, so the class lists every other valid filename character in either case
    # throughout the basic plane, all by ranges of what is not hidden
    variants: Mapping[str, Sequence[int]] = _case_variants()
    hidden: frozenset[int] = (
        frozenset(
            ord(variant)
            for char in excluded
            for variant in (char, char.lower(), char.upper())
            if len(variant) == 1
        )
        | {code for char in excluded for code in variants.get(_case_key(char), ())}
        | {ord("/")}
    )
    # the spans are split around the few hidden characters, never walked character by character
    ranges: list[tuple[int, int]] = []
    for first, last in ((0x01, 0xFFFF),):
        start: int = first
        for code in sorted(code for code in hidden if first <= code <= last):
            if start < code:
                ranges.append((start, code - 1))

            start = code + 1

        if start <= last:
            ranges.append((start, last))

    def written(code: int) -> str:
        char: str = chr(code)
        return f"\\{char}" if char in "\\[]^-" else char

    return "".join(
        written(first) if first == last else f"{written(first)}-{written(last)}"
        for first, last in ranges
    )


def _case_key(value: str, /) -> str:
    # Keep one character per filename character; full casefold can expand e.g. ß to ss.
    return "".join(
        folded if len(folded := char.casefold()) == 1 else char.lower() for char in value
    )


@cache
def _case_variants() -> Mapping[str, Sequence[int]]:
    groups: dict[str, list[int]] = {}
    for code in range(1, 0x10000):
        char: str = chr(code)
        if char.lower() != char.upper():
            groups.setdefault(_case_key(char), []).append(code)

    # Regex case-insensitive ranges can also equate dotted/dotless I with ASCII I.
    groups["i"] = [*groups["i"], 0x130, 0x131]  # dotted capital and dotless small I
    return groups


def _siblings_except(
    names: Sequence[str],
    /,
) -> Sequence[str]:
    # patterns matching every name but the given ones, glob patterns can not negate - they differ
    # in a character or in the length
    # Claude Code compares rules without case sensitivity: /usr and /Users must share a trie.
    kept: frozenset[str] = frozenset(_case_key(name) for name in names)
    patterns: list[str] = []

    def walk(prefix: str) -> None:
        followers: list[str] = sorted(
            {
                name[len(prefix)]
                for name in kept
                if name.startswith(prefix) and len(name) > len(prefix)
            }
        )
        literal: str = _escaped_pattern(prefix)
        if prefix not in ("", ".", "..") and prefix not in kept:
            patterns.append(literal)  # a name which is a part of a kept one

        if followers:
            patterns.append(f"{literal}[{_other_characters(followers)}]*")

        elif prefix in kept:
            patterns.append(f"{literal}?*")  # longer names

        for char in followers:
            walk(prefix + char)

    walk("")
    return patterns


def scoped_tools(
    tools: Sequence[str],
    additional_directories: Sequence[str],
    read_directories: Sequence[str] = (),
    /,
) -> Sequence[str]:
    rules: list[str] = []
    for tool in tools:
        if tool in _READ_TOOLS:
            scope: str = tool
            directories: Sequence[str] = (*additional_directories, *read_directories)

        elif tool in _EDIT_TOOLS:
            scope = "Edit"
            directories = additional_directories

        else:
            rules.append(tool)
            continue

        for path in ("./**", *(_directory_pattern(path) for path in directories)):
            if (rule := f"{scope}({path})") not in rules:
                rules.append(rule)

    return tuple(rules)


def _directory_pattern(
    directory: str,
    /,
    escaped: bool = False,
) -> str:
    # rules are gitignore patterns, absolute paths are written with a double slash within them
    return f"{file_pattern(directory, escaped)}/**"


def file_pattern(
    path: str,
    /,
    escaped: bool = False,
) -> str:
    # a path made of patterns already is not escaped again
    return f"//{(path if escaped else _escaped_pattern(path)).lstrip('/')}"
