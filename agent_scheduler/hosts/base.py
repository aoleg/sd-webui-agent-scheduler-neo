"""
What every host shares, and the A1111 behaviour.

A host class answers the questions on which WebUI forks differ: how a queued
task switches models, where generations run, how models are unloaded, and what
the memory log can report. ``forge_compat`` calls one instance of it and keeps
the public functions the rest of the extension uses.

A1111 and SD.Next have no ``modules_forge``; Forge-derived hosts that do have
one but are not Forge Neo (reForge, until its own module overrides this) reach
the main-thread helpers below through ``main_thread``.
"""

import time
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

from modules import shared

from ..helpers import log


def _import_main_thread():
    try:
        from modules_forge import main_thread
    except ImportError:  # plain A1111 / SD.Next
        return None
    return main_thread


class Host:
    name = "a1111"
    label = "A1111"

    is_forge = False
    """True on Forge / Forge Neo, whose model selection goes through ``main_entry``."""

    unload_note = ""
    """Added to the unload labels where the host's unload does less than "VRAM and RAM"."""

    def __init__(self):
        self.main_thread = _import_main_thread()

    # ------------------------------------------------------------------ #
    # results
    # ------------------------------------------------------------------ #

    def last_exception(self) -> Optional[str]:
        """The cause the host recorded for the last failed generation, if it records one."""

        if self.main_thread is None:
            return None
        return getattr(self.main_thread, "last_exception", None)

    # ------------------------------------------------------------------ #
    # model selection
    # ------------------------------------------------------------------ #

    def current_additional_modules(self) -> List[str]:
        """Forge's VAE / text-encoder selection (empty list on A1111)."""

        return list(getattr(shared.opts, "forge_additional_modules", None) or [])

    def current_checkpoint(self) -> Optional[str]:
        """The checkpoint the UI shows, where a running task can make it differ from the options."""

        return None

    def task_selection(self):
        """Context manager that keeps the user's model selection apart from the running task's."""

        return nullcontext()

    def current_model_options(self) -> Optional[Dict[str, Any]]:
        """The model options a task snapshots besides the checkpoint (None where the host has none)."""

        return None

    def apply_model_selection(
        self,
        checkpoint: Optional[str],
        additional_modules: Optional[List[str]] = None,
        model_options: Optional[Dict[str, Any]] = None,
    ) -> bool:
        # A1111: the plain option assignment is enough, sd_models picks it up.
        if checkpoint and getattr(shared.opts, "sd_model_checkpoint", None) != checkpoint:
            shared.opts.set("sd_model_checkpoint", checkpoint)
            return True
        return False

    def same_family_checkpoints(self, checkpoints: List[str]) -> List[str]:
        """The checkpoints "Queue with all checkpoints" queues (all of them where the host has no families)."""

        return checkpoints

    # ------------------------------------------------------------------ #
    # the main thread
    # ------------------------------------------------------------------ #

    def flush_main_thread(self, timeout: float = 30.0) -> None:
        """
        ``modules_forge.main_thread.loop()`` keeps its ``task`` local bound after the
        work is done, and that ``Task`` holds both the full argument list (init
        images, ControlNet units, ...) and the result (every produced ``PIL.Image``).
        The reference lives until the *next* generation replaces it, which for a
        queue that has just gone idle means "for as long as the process runs".

        Pushing a trivial task through the same loop rebinds that local to something
        empty and lets the previous payload go.  It also resets
        ``main_thread.last_exception``.

        Deliberately not ``run_and_wait_result``: that waits forever, and this runs
        on the queue worker.  Bounded wait, and the bookkeeping entry is always
        reclaimed.
        """

        mt = self.main_thread
        if mt is None:
            return

        try:
            task_id = mt.async_run(lambda: None)
        except Exception as e:
            log.debug(f"[AgentScheduler] main_thread flush skipped: {e}")
            return

        deadline = time.monotonic() + timeout
        try:
            with mt.condition:
                while task_id not in mt.finished_tasks and time.monotonic() < deadline:
                    mt.condition.wait(timeout=0.5)
                if mt.finished_tasks.pop(task_id, None) is None:
                    log.debug("[AgentScheduler] main_thread flush timed out")
        except Exception as e:
            log.debug(f"[AgentScheduler] main_thread flush failed: {e}")

    def run_on_main_thread(self, func, timeout: float) -> Tuple[bool, Optional[BaseException]]:
        """
        Run ``func`` where Forge runs every generation, and wait for it -- but not
        forever.  Returns ``(finished, exception)``.  Off Forge there is no such
        thread and ``func`` runs right here.
        """

        outcome: Dict[str, Any] = {"error": None}

        def guarded():
            try:
                func()
            except BaseException as e:  # reported to the caller, not to main_thread.last_exception
                outcome["error"] = e

        mt = self.main_thread
        if mt is None:
            guarded()
            return True, outcome["error"]

        task_id = mt.async_run(guarded)
        deadline = time.monotonic() + timeout
        with mt.condition:
            while task_id not in mt.finished_tasks and time.monotonic() < deadline:
                mt.condition.wait(timeout=0.5)
            finished = mt.finished_tasks.pop(task_id, None) is not None

        return finished, outcome["error"]

    # ------------------------------------------------------------------ #
    # memory
    # ------------------------------------------------------------------ #

    def unload_all_models(self) -> None:
        """Unload every model from VRAM and RAM, on the thread generations run on."""

        from modules import sd_models

        # The same call as Settings > Actions > "Unload All Models": VRAM and RAM.
        # On reForge the same function frees VRAM only (its "Unload SD checkpoint to RAM").
        sd_models.unload_model_weights()

    def unload_between_tasks(self) -> None:
        """What "Unload all models between queued tasks" does; nothing where the host has no such call."""

    def memory_extras(self) -> Dict[str, float]:
        """Free device memory and loaded-model count in MiB / count, where the host can tell."""

        return {}
