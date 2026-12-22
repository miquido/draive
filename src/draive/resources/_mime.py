__all__ = ("is_text_mime_type",)


def is_text_mime_type(
    mime_type: str,
    /,
) -> bool:
    # the one rule every component uses to treat a resource as text: the `text/` top-level
    # type, compared without parameters and ignoring case as MIME types are
    return mime_type.partition(";")[0].strip().lower().startswith("text/")
