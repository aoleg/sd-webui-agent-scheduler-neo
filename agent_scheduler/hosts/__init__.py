"""
Which WebUI fork the extension runs on, and the object that knows its ways.

* Forge / Forge Neo: ``modules_forge.main_entry`` imports.
* reForge: no ``main_entry``, and ``modules_forge.families`` exists (its model
  family table). reForge has no top-level ``backend`` package.
* Anything else is treated as A1111 (also SD.Next).

Detection only looks for modules; it does not read version strings, which other
extensions compare against and which the forks change.
"""

import importlib.util

from .base import Host


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, AttributeError, ValueError):
        # a parent that is not a package, or a stub without a spec
        return False


def detect() -> Host:
    try:
        from modules_forge import main_entry
    except ImportError:
        main_entry = None

    if main_entry is not None:
        try:
            from backend import memory_management
        except ImportError:
            memory_management = None

        from .neo import NeoHost

        return NeoHost(main_entry, memory_management)

    if _has_module("modules_forge.families"):
        from .reforge import ReForgeHost

        return ReForgeHost()

    return Host()


__all__ = ["Host", "detect"]
