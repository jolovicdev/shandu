from __future__ import annotations

# Importing a module of commands adds them to the group.
from . import research, setup, stored  # noqa: F401
from .app import cli

__all__ = ["cli"]
