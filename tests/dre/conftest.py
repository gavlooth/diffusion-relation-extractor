import pytest

from dre.testing.reference import reference_dir


def pytest_collection_modifyitems(items):
    root = reference_dir()
    if root.is_dir():
        return
    missing = pytest.mark.skip(reason=f"Rust reference archive is unavailable at {root}")
    for item in items:
        reference = item.get_closest_marker("reference")
        if reference is not None and reference.kwargs.get("archive"):
            item.add_marker(missing)
