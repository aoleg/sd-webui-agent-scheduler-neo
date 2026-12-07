"""
Unload the models after WebUI has done nothing for a while.

Forge keeps the last checkpoint, text encoders and VAE loaded until the next
generation needs something else. That is what you want between two prompts and
not what you want when the queue finished at 3 a.m. and the machine sits there
with 20 GB of VRAM taken until somebody opens the browser again.

One daemon timer at most. Activity only records a timestamp; the timer, when it
fires, decides whether enough quiet time has passed and re-arms itself for the
remainder otherwise. Off (0 minutes) by default.
"""

import threading
import time

from modules import shared

from . import forge_compat
from .helpers import log

OPTION = "queue_idle_unload_minutes"

# While something is running, look again this often. A job that never reports
# its end (not every code path reaches a script's postprocess) is still seen.
BUSY_POLL_SECONDS = 15.0

_lock = threading.Lock()
_timer = None
_last_activity = time.monotonic()
_unloaded = False


def idle_minutes() -> float:
    try:
        return max(0.0, float(getattr(shared.opts, OPTION, 0) or 0))
    except (TypeError, ValueError):
        return 0.0


def touch() -> None:
    """Something used the models just now (a generation started or ended)."""

    global _last_activity, _unloaded

    _last_activity = time.monotonic()
    _unloaded = False
    _arm()


def reschedule() -> None:
    """The setting changed: start counting from now with the new value."""

    global _last_activity, _timer

    _last_activity = time.monotonic()
    with _lock:
        if _timer is not None:
            _timer.cancel()
            _timer = None
    if not _unloaded:
        _arm()


def _arm(delay: float = None) -> None:
    global _timer

    minutes = idle_minutes()
    if minutes <= 0:
        return

    with _lock:
        if _timer is not None:
            return  # it re-reads the timestamp when it fires

        if delay is None:
            delay = _last_activity + minutes * 60.0 - time.monotonic()

        _timer = threading.Timer(max(1.0, delay), _fire)
        _timer.name = "AgentSchedulerIdleUnload"
        _timer.daemon = True
        _timer.start()


def _fire() -> None:
    global _timer, _last_activity, _unloaded

    with _lock:
        _timer = None

    minutes = idle_minutes()
    if minutes <= 0:
        return

    try:
        if forge_compat.generation_in_progress():
            _last_activity = time.monotonic()
            _arm(BUSY_POLL_SECONDS)
            return

        remaining = _last_activity + minutes * 60.0 - time.monotonic()
        if remaining > 0.5:
            _arm(remaining)
            return

        success, message = forge_compat.unload_models()
        if success:
            _unloaded = True
            log.info(f"[AgentScheduler] Idle for {minutes:g} min: models unloaded")
        else:
            # A generation started in the meantime, or WebUI is busy otherwise.
            log.debug(f"[AgentScheduler] Idle unload postponed: {message}")
            _last_activity = time.monotonic()
            _arm(BUSY_POLL_SECONDS)
    except Exception as e:
        log.error(f"[AgentScheduler] Idle unload failed: {e}")


def mark_unloaded() -> None:
    """The models were unloaded by hand; nothing left for the timer to do."""

    global _unloaded

    _unloaded = True
