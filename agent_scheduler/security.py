"""
Guards for data and requests that come from outside the WebUI process.

Two things, both from issue #1:

- ``load_untrusted_script_args``: the script arguments of a task are stored
  as zlib-compressed pickle. Tasks this server queued itself are trusted, but an
  imported queue file is not, and unpickling it could run any code. Imported
  data goes through a restricted unpickler that builds only plain data
  (containers, numbers, strings, numpy arrays, PIL images, enum members and
  ControlNet units) and refuses everything else.
- ``cross_site_reason``: browsers send a cross-origin POST with a body and no
  Content-Type without a CORS preflight, and FastAPI reads such a body as JSON,
  so any web page could call this extension's routes on a WebUI that listens
  on 127.0.0.1. Requests that a browser marks as coming from another site, or
  whose Origin is not this server or an origin allowed by
  ``--cors-allow-origins``, are refused. Scripts and API clients send no Origin
  and are not affected.
"""

import _compat_pickle
import codecs
import dataclasses
import enum
import io
import pickle
import re
import sys
import zlib
from typing import Iterable, List, Optional
from urllib.parse import urlsplit

# Plenty for a task's script arguments (images are stored inside them), small
# enough that a zlib bomb cannot exhaust memory.
MAX_SCRIPT_ARGS_BYTES = 256 * 1024 * 1024


class UnsafeScriptArgs(Exception):
    pass


_SAFE_GLOBALS = {
    ("builtins", name)
    for name in (
        "list", "dict", "set", "frozenset", "tuple", "str", "bytes", "bytearray",
        "int", "float", "complex", "bool", "slice", "range",
    )
} | {
    ("collections", "OrderedDict"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    # numpy arrays in pickle protocol 5
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
    ("pathlib", "Path"),
    ("pathlib", "PurePath"),
    ("pathlib", "PosixPath"),
    ("pathlib", "WindowsPath"),
    ("pathlib", "PurePosixPath"),
    ("pathlib", "PureWindowsPath"),
}

# Dataclasses whose instances are plain field containers. Forge Neo and reForge
# store their ControlNet units in every task's script arguments.
_SAFE_DATACLASS_MODULES = ("lib_controlnet.",)


def _loaded_global(module: str, name: str):
    """The object `module.name` if that module is already imported, else None.
    Nothing is imported here: naming a module must not run its import code."""

    mod = sys.modules.get(module)
    if mod is None or "." in name:
        return None
    return getattr(mod, name, None)


def _is_safe_class(module: str, name: str, obj) -> bool:
    if not isinstance(obj, type):
        return False
    if issubclass(obj, enum.Enum):
        # EnumClass(value) only looks the member up
        return True
    pil = sys.modules.get("PIL.Image")
    if pil is not None and issubclass(obj, pil.Image):
        return True
    if dataclasses.is_dataclass(obj) and module.startswith(_SAFE_DATACLASS_MODULES):
        return True
    return False


def _latin1_encode(obj, encoding="utf-8", errors="strict"):
    # Pickle protocol 2 stores bytes as _codecs.encode(text, "latin1"); no other codec is needed.
    if encoding.replace("-", "").replace("_", "").lower() not in ("latin1", "iso88591"):
        raise UnsafeScriptArgs(f"_codecs.encode with {encoding!r} is not allowed in imported task data")
    return codecs.encode(obj, encoding, errors)


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Python 2 names, as protocols 0-2 write them (__builtin__.set, ...)
        if (module, name) in _compat_pickle.NAME_MAPPING:
            module, name = _compat_pickle.NAME_MAPPING[(module, name)]
        elif module in _compat_pickle.IMPORT_MAPPING:
            module = _compat_pickle.IMPORT_MAPPING[module]
        if (module, name) == ("_codecs", "encode"):
            return _latin1_encode
        if (module, name) in _SAFE_GLOBALS:
            return super().find_class(module, name)
        obj = _loaded_global(module, name)
        if obj is not None and _is_safe_class(module, name, obj):
            return obj
        raise UnsafeScriptArgs(f"{module}.{name} is not allowed in imported task data")


def _decompress(data: bytes) -> bytes:
    d = zlib.decompressobj()
    try:
        out = d.decompress(data, MAX_SCRIPT_ARGS_BYTES)
    except zlib.error as e:
        raise UnsafeScriptArgs(f"script_params is not zlib data: {e}") from e
    if d.unconsumed_tail:
        raise UnsafeScriptArgs(f"script_params is larger than {MAX_SCRIPT_ARGS_BYTES // (1024 * 1024)} MiB")
    return out


def load_untrusted_script_args(data: bytes) -> List:
    """Script arguments from outside this server: plain data only, or UnsafeScriptArgs."""

    try:
        args = _RestrictedUnpickler(io.BytesIO(_decompress(data))).load()
    except UnsafeScriptArgs:
        raise
    except Exception as e:
        raise UnsafeScriptArgs(f"script_params could not be read: {e}") from e
    if not isinstance(args, list):
        raise UnsafeScriptArgs("script_params is not a list")
    return args


def sanitize_script_params(data: bytes) -> bytes:
    """Load untrusted script arguments safely and store them again, so the task
    keeps only what the restricted loader built."""

    return zlib.compress(pickle.dumps(load_untrusted_script_args(data)))


# ---------------------------------------------------------------------- #
# Cross-site requests
# ---------------------------------------------------------------------- #


def _origin_allowed(origin: str, allowed_origins: Iterable[str], allowed_regex: Optional[str]) -> bool:
    if origin in {o.strip() for o in allowed_origins if o and o.strip()}:
        return True
    if allowed_regex:
        try:
            return re.fullmatch(allowed_regex, origin) is not None
        except re.error:
            return False
    return False


def cross_site_reason(
    headers,
    allowed_origins: Iterable[str] = (),
    allowed_regex: Optional[str] = None,
) -> Optional[str]:
    """Why a request must be refused as cross-site, or None to let it through.

    `headers` is a case-insensitive mapping (Starlette's Headers) or a dict with
    lower-case keys.
    """

    origin = headers.get("origin")
    site = (headers.get("sec-fetch-site") or "").lower()

    if origin and origin != "null" and _origin_allowed(origin, allowed_origins, allowed_regex):
        return None
    if site in ("same-origin", "none"):
        return None
    if site in ("same-site", "cross-site"):
        return f"request from another site ({origin or site})"

    # No Sec-Fetch-Site: an older browser, or not a browser at all.
    if origin is None:
        return None
    if origin == "null":
        return "request from an opaque origin"
    host = (headers.get("host") or "").lower()
    if urlsplit(origin).netloc.lower() == host:
        return None
    return f"request from another origin ({origin})"
