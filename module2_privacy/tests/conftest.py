"""Shared pytest fixtures for Module 2 tests."""

import os
import sys

import pytest

# Make module2_privacy/*.py importable without turning it into a package.
MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from encryption import create_encryption_context  # noqa: E402


@pytest.fixture(scope="session")
def context():
    """Private CKKS context (key generation is slow, so share it)."""
    return create_encryption_context()


@pytest.fixture(scope="session")
def public_context(context):
    """Public copy of the context: no secret key, as on the server."""
    public = context.copy()
    public.make_context_public()
    return public
