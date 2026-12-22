import pytest

from draive.utils._redaction import redacted


@pytest.mark.parametrize(
    ("text", "secrets", "expected"),
    [
        # a short secret contained in a longer one does not break the longer match
        (
            "Authorization=Bearer sk-123,x-team=secret",
            ("sk-123", "Authorization=Bearer sk-123,x-team=secret"),
            "***",
        ),
        ("a sk-123-long b", ("sk-123", "sk-123-long"), "a *** b"),
        ("a sk-123-long b", ("sk-123-long", "sk-123"), "a *** b"),
        # overlapping occurrences of different secrets
        ("x abcdef y", ("abcd", "cdef"), "x *** y"),
        # overlapping occurrences of one secret
        ("x aaaa y", ("aaa",), "x *** y"),
        # adjacent occurrences
        ("x abcdef y", ("abc", "def"), "x *** y"),
        # separate occurrences
        ("abc def abc", ("abc",), "*** def ***"),
        # empty secrets are ignored
        ("plain", ("",), "plain"),
        ("a key b", ("", "key"), "a *** b"),
        # no match
        ("plain", ("key",), "plain"),
        ("plain", (), "plain"),
        ("", ("key",), ""),
    ],
)
def test_redacted_text(text: str, secrets: tuple[str, ...], expected: str) -> None:
    assert redacted(text, secrets, mask="***") == expected


@pytest.mark.parametrize(
    ("text", "secrets", "expected"),
    [
        (b"a sk-123-long b", (b"sk-123", b"sk-123-long"), b"a *** b"),
        (b"x abcdef y", (b"abcd", b"cdef"), b"x *** y"),
        (b"x aaaa y", (b"aaa",), b"x *** y"),
        (b"x abcdef y", (b"abc", b"def"), b"x *** y"),
        (b"a \xff\xfe b", (b"\xff\xfe",), b"a *** b"),
        (b"plain", (b"",), b"plain"),
        (b"plain", (b"key",), b"plain"),
    ],
)
def test_redacted_bytes(text: bytes, secrets: tuple[bytes, ...], expected: bytes) -> None:
    assert redacted(text, secrets, mask=b"***") == expected
