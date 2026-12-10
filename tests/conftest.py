"""Shared test isolation for the single-process simulation engine."""

import pytest


@pytest.fixture(autouse=True)
def reset_active_game():
    """Clear the module-level active game around every test.

    Configuration and model-gateway caches are intentionally left intact:
    they are shared, read-only resources and rebuilding them per test would
    make collection/runtime much slower.
    """
    from backend.main import engine

    engine.state = None
    yield
    engine.state = None
