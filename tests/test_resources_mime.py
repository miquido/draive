import pytest

from draive.resources._mime import is_text_mime_type


@pytest.mark.parametrize(
    ("mime_type", "expected"),
    (
        ("text/plain", True),
        ("text/markdown", True),
        ("Text/Plain; charset=utf-8", True),
        (" TEXT/CSV ;header=present", True),
        ("textual/plain", False),
        ("text", False),
        ("application/json", False),
        ("application/xhtml+xml; profile=text/html", False),
        ("", False),
    ),
)
def test_text_mime_type_is_decided_by_the_top_level_type(
    mime_type: str,
    expected: bool,
) -> None:
    assert is_text_mime_type(mime_type) is expected
