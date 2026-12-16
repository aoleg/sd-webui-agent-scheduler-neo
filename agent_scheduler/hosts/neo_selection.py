"""
Keeps the user's model selection apart from the one a queued task runs with.

Forge Neo has a single global selection: the task's checkpoint and modules replace
the ones picked in the UI, and ``process_images_inner`` reads them again before
every image of a batch. So while a task runs, selections made in the UI are held
back (they would switch the model in the middle of a batch), and afterwards the
user's selection is put back and the held ones are applied.

Only the UI handlers call the ``main_entry`` functions with a preset;
``set_config``, Hires. fix and the refiner pass ``preset=None`` and go through.
"""

import threading
from contextlib import contextmanager
from functools import wraps
from typing import Any, List, Optional, Tuple

from modules import processing, shared

_HELD = ("checkpoint_change", "modules_change", "dtype_change")


class UiSelection:
    def __init__(self, main_entry):
        self.main_entry = main_entry
        self._lock = threading.RLock()
        self._base: Optional[Tuple[str, List[str]]] = None
        self._pending: List[Tuple[str, Any, str]] = []
        self._original = {name: self._wrap(name) for name in _HELD}

    def _wrap(self, name: str):
        current = getattr(self.main_entry, name)
        original = getattr(current, "_agent_scheduler_original", current)

        @wraps(original)
        def held(value, preset, save=True, refresh=True):
            with self._lock:
                if preset is None or self._base is None:
                    return original(value, preset, save=save, refresh=refresh)
                self._pending.append((name, value, preset))
                return True

        held._agent_scheduler_original = original
        setattr(self.main_entry, name, held)
        return original

    def _last_pending(self, name: str):
        return next((value for n, value, _ in reversed(self._pending) if n == name), None)

    def checkpoint(self) -> Optional[str]:
        """The checkpoint the UI shows; None when no task is running and the options have it."""
        with self._lock:
            if self._base is None:
                return None
            return self._last_pending("checkpoint_change") or self._base[0]

    def modules(self) -> Optional[List[str]]:
        with self._lock:
            if self._base is None:
                return None
            picked = self._last_pending("modules_change")
            return list(self._base[1] if picked is None else picked)

    @contextmanager
    def task(self):
        """Wrap one task, from before its model is selected; call with ``queue_lock`` held."""
        with self._lock:
            opts = shared.opts
            self._base = (opts.sd_model_checkpoint, list(opts.forge_additional_modules or []))
        try:
            yield
        finally:
            with self._lock:
                self._restore()

    def _restore(self):
        (checkpoint, modules), self._base = self._base, None
        pending, self._pending = self._pending, []

        # The flag unloads a model whose parameters did not change. Putting the old
        # selection back is no such change: a different model is reloaded anyway.
        unload = processing.need_global_unload
        changed = self._original["modules_change"](modules, None, save=False, refresh=False)
        changed |= self._original["checkpoint_change"](checkpoint, None, save=False, refresh=False)
        if changed:
            self.main_entry.refresh_model_loading_parameters()
            processing.need_global_unload = unload

        if pending:
            for name, value, preset in pending:
                self._original[name](value, preset, save=False, refresh=False)
            shared.opts.save(shared.config_filename)
            self.main_entry.refresh_model_loading_parameters()
