import pytest

from draive.utils._validation import absolute_path, absolute_paths, object_schema


def test_object_schema_refuses_other_types() -> None:
    assert object_schema({"type": "object"}) == {"type": "object"}
    with pytest.raises(ValueError, match="JSON Schema of an object"):
        object_schema({"type": "string"})


def test_absolute_paths_name_the_relative_one() -> None:
    assert absolute_path("/tmp") == "/tmp"
    assert absolute_paths(("/tmp", "/var")) == ("/tmp", "/var")
    with pytest.raises(ValueError, match="Path 'relative' has to be absolute"):
        absolute_paths(("/tmp", "relative"))
