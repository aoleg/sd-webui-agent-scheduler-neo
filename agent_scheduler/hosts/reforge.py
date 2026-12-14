"""
reForge (Panchovix, Gradio 6, native ComfyUI backend).

Model selection and memory keep the A1111 behaviour of ``Host`` for now; the
reForge specifics come phase by phase (see PLAN-reforge.md):

* ``process_images`` reconciles the loaded model with the checkpoint, text
  encoder and VAE options at every generation, so a queued task switches models
  by setting those options without their callbacks (phase 5).
* There is no ``backend`` package; memory management is ComfyUI's
  ``comfy.model_management`` (phase 6).

What is here: ``modules_forge.main_thread`` is the older Forge one. It has
``async_run`` / ``run_detached`` / ``run_and_wait_result`` over ``lock``,
``waiting_list`` and ``finished_list``, and no ``condition``, ``finished_tasks``
or ``last_exception``. Its loop already drops its reference to the last task
(``del task``), so there is nothing to flush between queued tasks.
"""

import time
from typing import Any, Dict, Optional, Set, Tuple

from ..helpers import log
from .base import Host


class ReForgeHost(Host):
    name = "reforge"
    label = "reForge"

    def __init__(self):
        super().__init__()
        self._abandoned: Set[int] = set()
        """Ids of tasks a bounded wait gave up on that may still land in ``finished_list``."""

    def last_exception(self) -> Optional[str]:
        return None

    def _reclaim_abandoned(self) -> None:
        mt = self.main_thread
        if mt is None or not self._abandoned:
            return
        with mt.lock:
            for task in [t for t in mt.finished_list if t.task_id in self._abandoned]:
                mt.finished_list.remove(task)
                self._abandoned.discard(task.task_id)

    def flush_main_thread(self, timeout: float = 30.0) -> None:
        # The loop already does ``del task``; only our own late finishers can linger.
        self._reclaim_abandoned()

    def run_on_main_thread(self, func, timeout: float) -> Tuple[bool, Optional[BaseException]]:
        mt = self.main_thread
        outcome: Dict[str, Any] = {"error": None}

        def guarded():
            try:
                func()
            except BaseException as e:  # reported to the caller
                outcome["error"] = e

        if mt is None:
            guarded()
            return True, outcome["error"]

        self._reclaim_abandoned()
        task_id = mt.async_run(guarded)
        deadline = time.monotonic() + timeout

        while True:
            with mt.lock:
                done = next((t for t in mt.finished_list if t.task_id == task_id), None)
                if done is not None:
                    mt.finished_list.remove(done)
                    return True, outcome["error"]

                if time.monotonic() >= deadline:
                    waiting = next((t for t in mt.waiting_list if t.task_id == task_id), None)
                    if waiting is not None:
                        # still queued: let it run when the thread is free, without a result entry
                        waiting.keep = False
                    else:
                        # running right now: it will append itself, reclaim it next time
                        self._abandoned.add(task_id)
                    log.debug(f"[AgentScheduler] main_thread task {task_id} still pending after {timeout}s")
                    return False, None

            time.sleep(0.05)
