__all__ = (
    "is_text_mime_type",
    "media_type",
)


def media_type(
    mime_type: str,
    /,
) -> str:
    # MIME types compare without parameters and ignoring case
    return mime_type.partition(";")[0].strip().lower()


def is_text_mime_type(
    mime_type: str,
    /,
) -> bool:
    # the one rule every component uses to treat a resource as text: the `text/` top-level type
    return media_type(mime_type).startswith("text/")
