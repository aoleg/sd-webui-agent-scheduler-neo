"""
reForge (Panchovix, Gradio 6, native ComfyUI backend).

Model selection: ``process_images`` reconciles the loaded model with the
checkpoint, text encoder and VAE options at every generation
(``reload_model_weights_if_changed`` -> ``load_model``, which also compares the
loaded model's recorded text encoder and VAE with the options). So a queued task
switches models by setting those options *without their callbacks*: the
callbacks load right away, on the scheduler's thread, while ``process_images``
loads on reForge's main thread under the queue lock, the way reForge applies its
own ``override_settings``. That works the same in both checkpoint load modes
and with ``sd_checkpoints_limit`` above 1.

Memory: there is no ``backend`` package; memory management is ComfyUI's
``comfy.model_management``. Unloading uses reForge's own
``sd_models.unload_model_weights`` (its Settings button "Unload SD checkpoint to
RAM" and its API call it under the queue lock): it unloads every loaded model
from VRAM, drops the stale entries the dynamic-VRAM bookkeeping keeps, and
leaves the models in RAM, so the next generation does not read them from disk
again. Freeing RAM too would mean tearing the checkpoints down
(``complete_model_teardown``), which the extension does not do (D8).

What is here: ``modules_forge.main_thread`` is the older Forge one. It has
``async_run`` / ``run_detached`` / ``run_and_wait_result`` over ``lock``,
``waiting_list`` and ``finished_list``, and no ``condition``, ``finished_tasks``
or ``last_exception``. Its loop already drops its reference to the last task
(``del task``), so there is nothing to flush between queued tasks.
"""

import os
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from modules import shared

from ..helpers import log
from .base import Host


MODEL_OPTIONS = (
    "sd_text_encoder",
    "sd_vae",
    "sd_audio_vae",
    "sd_latent_upscaler",
    "sd_clip_vision",
    "sd_audio_encoder",
)
"""The role files a task snapshots with its checkpoint (reForge's ``processing.role_options``).
Dtypes, devices and kernels are machine settings and stay as they are."""


class ReForgeHost(Host):
    name = "reforge"
    label = "reForge"
    unload_note = " (from VRAM; reForge keeps them in RAM)"

    def __init__(self):
        super().__init__()
        self._abandoned: Set[int] = set()
        """Ids of tasks a bounded wait gave up on that may still land in ``finished_list``."""

    def last_exception(self) -> Optional[str]:
        return None

    # ------------------------------------------------------------------ #
    # model selection
    # ------------------------------------------------------------------ #

    def current_model_options(self) -> Optional[Dict[str, Any]]:
        opts = shared.opts
        return {key: getattr(opts, key) for key in MODEL_OPTIONS if key in opts.data_labels}

    def apply_model_selection(
        self,
        checkpoint: Optional[str],
        additional_modules: Optional[List[str]] = None,
        model_options: Optional[Dict[str, Any]] = None,
    ) -> bool:
        # Forge Neo's ``additional_modules`` (VAE / text-encoder paths) have no
        # reForge counterpart: a task queued there keeps the current role files.
        opts = shared.opts
        values: Dict[str, Any] = {}
        if checkpoint:
            values["sd_model_checkpoint"] = checkpoint
        for key, value in (model_options or {}).items():
            if key in MODEL_OPTIONS and key in opts.data_labels:
                values[key] = value

        changed = []
        for key, value in values.items():
            if getattr(opts, key, None) == value:
                continue
            # No callbacks: they would load the model here, on the scheduler's
            # thread; process_images loads it on the main thread instead.
            try:
                if opts.set(key, value, run_callbacks=False):
                    changed.append(key)
            except Exception as e:
                log.error(f"[AgentScheduler] Could not set {key} to {value!r}: {e}")

        if changed:
            log.debug(f"[AgentScheduler] Model options set for the next generation: {', '.join(changed)}")
        return bool(changed)

    def _family_of(self, info, index: Dict[str, Any]) -> Optional[str]:
        family = getattr(info, "family", None)
        if family is not None:
            return getattr(family, "name", None)
        filename = getattr(info, "filename", None)
        entry = index.get(os.path.realpath(filename)) if filename else None
        return (entry or {}).get("cls")

    def same_family_checkpoints(self, checkpoints: List[str]) -> List[str]:
        # D7: the captured CFG, steps, sampler and Family controls belong to the
        # current family, so other families' checkpoints are left out. The family
        # is the model class reForge's model index records for each file (SDXL,
        # SD15, Flux, ...), read from its cache without loading anything.
        from modules import sd_models

        try:
            from modules_forge import model_index

            index = model_index.index()
        except Exception as e:
            log.warning(f"[AgentScheduler] Could not read the model index, queueing every checkpoint: {e}")
            return checkpoints

        current = sd_models.checkpoint_aliases.get(getattr(shared.opts, "sd_model_checkpoint", None))
        family = self._family_of(current, index) if current is not None else None
        if family is None:
            log.warning("[AgentScheduler] The current checkpoint's family is unknown, queueing every checkpoint")
            return checkpoints

        kept = []
        for title in checkpoints:
            info = sd_models.checkpoint_aliases.get(title)
            if info is not None and self._family_of(info, index) == family:
                kept.append(title)
        if len(kept) != len(checkpoints):
            log.info(
                f"[AgentScheduler] Queue with all checkpoints: {len(kept)} {family} checkpoint(s), "
                f"{len(checkpoints) - len(kept)} of other families left out"
            )
        return kept

    # ------------------------------------------------------------------ #
    # memory
    # ------------------------------------------------------------------ #

    # ``unload_all_models`` is the one of ``Host``: ``sd_models.unload_model_weights()``,
    # which on reForge frees VRAM only and answers a string when nothing is loaded.

    def unload_between_tasks(self) -> None:
        from modules import sd_models
        from modules.call_queue import queue_lock

        # The runner has let go of the queue lock; a Generate click that took it
        # meanwhile is using the models, which then stay.
        if not queue_lock.acquire(blocking=False):
            log.debug("[AgentScheduler] A generation is running, the models stay loaded")
            return
        try:
            sd_models.unload_model_weights()
        except Exception as e:
            log.error(f"[AgentScheduler] unload_model_weights failed: {e}")
        finally:
            queue_lock.release()

    def memory_extras(self) -> Dict[str, float]:
        try:
            from comfy import model_management
        except Exception:
            return {}
        mib = 1024 * 1024
        return {
            "free": model_management.get_free_memory(model_management.get_torch_device()) / mib,
            "models": float(len(model_management.current_loaded_models)),
        }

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
