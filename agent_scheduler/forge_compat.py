"""
Forge Neo (sd-webui-forge-classic) compatibility layer.

Everything in this module exists because Forge Neo differs from A1111 in ways
that silently corrupt the upstream Agent Scheduler behaviour:

* ``txt2img``/``img2img`` return **five** values (a video output was inserted at
  index 1), so the upstream ``result[1]`` / ``result[2]`` indices point at the
  wrong things.
* Checkpoints are no longer switched through ``shared.opts.sd_model_checkpoint``
  alone; Forge keeps its own ``model_data.forge_loading_parameters`` and needs
  ``main_entry.refresh_model_loading_parameters()`` to be called.
* ``create_override_settings_dict`` resolves names through
  ``OptionInfo.infotext``.  On Forge Neo ``sd_model_checkpoint`` is tagged
  ``"Model"`` and there is no ``"Model hash"`` and no ``"VAE"`` entry at all, so
  the upstream ``"Model hash: <title>"`` override string is silently dropped.
* Generation runs on the process main thread via ``modules_forge.main_thread``,
  which keeps a strong reference to the last task's arguments *and* results.

The helpers below degrade gracefully on plain A1111 so the extension keeps
working there.
"""

import gc
import html
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from modules import shared

from .helpers import log

try:
    from modules_forge import main_entry as forge_main_entry
except ImportError:  # plain A1111 / SD.Next
    forge_main_entry = None

try:
    from modules_forge import main_thread as forge_main_thread
except ImportError:
    forge_main_thread = None

try:
    from backend import memory_management as forge_memory
except ImportError:
    forge_memory = None


is_forge = forge_main_entry is not None
"""True when running on Forge / Forge Neo rather than stock A1111."""


# --------------------------------------------------------------------------- #
# Result parsing
# --------------------------------------------------------------------------- #

_OOM_MARKERS = ("CUDA out of memory", "out of memory", "OutOfMemoryError", "HIP out of memory")


def _looks_like_geninfo(value: Any) -> bool:
    if not isinstance(value, str) or not value.startswith("{"):
        return False
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        return False
    return isinstance(parsed, dict) and ("infotexts" in parsed or "all_prompts" in parsed)


def parse_generation_result(result) -> Tuple[Optional[str], str]:
    """
    Pull ``(generation_info_json, log_html)`` out of whatever ``txt2img`` /
    ``img2img`` returned.

    A1111 returns ``(gallery, geninfo, info_html, comments_html)`` while Forge
    Neo returns ``(gallery, video, geninfo, info_html, comments_html)``.  Rather
    than hard-coding either shape we locate the generation-info payload by
    content, which also survives future output changes.  The HTML log is always
    the last element -- ``wrap_gradio_call_no_job`` appends the timing/VRAM
    ``<div>`` to ``res[-1]``.
    """

    if result is None:
        return None, ""

    if not isinstance(result, (list, tuple)):
        return (result if isinstance(result, str) else None), ""

    geninfo = next((x for x in result if _looks_like_geninfo(x)), None)

    if geninfo is None:
        # Fall back to the documented positions so a partially-recognised
        # result still yields something usable. An empty string is *not* a
        # result -- that is what the error path leaves behind.
        idx = 2 if len(result) >= 5 else 1
        candidate = result[idx] if len(result) > idx else None
        if isinstance(candidate, str) and candidate.strip().startswith("{"):
            geninfo = candidate

    log_html = result[-1] if result and isinstance(result[-1], str) else ""

    return geninfo, log_html


def result_is_oom(result, log_html: str) -> bool:
    """True when the generation failed because the device ran out of memory."""

    haystack = log_html or ""

    if forge_main_thread is not None:
        # Forge records the real exception here; ``wrap_gradio_call_no_job``
        # replaces it with a generic message when re-raising.
        last = getattr(forge_main_thread, "last_exception", None)
        if last:
            haystack += " " + str(last)
            if last == "OOM":
                return True

    if getattr(shared.state, "oom", False):
        return True

    return any(marker in haystack for marker in _OOM_MARKERS)


def result_is_empty(result) -> bool:
    """True when nothing at all came back (generation produced no images)."""

    if result is None:
        return True
    if isinstance(result, (list, tuple)) and len(result) == 0:
        return True
    return False


_ERROR_DIV = re.compile(
    r"<div\b[^>]*\bclass\s*=\s*(['\"])[^'\"]*\berror\b[^'\"]*\1[^>]*>(.*?)</div>",
    re.IGNORECASE | re.DOTALL,
)
_PERFORMANCE_DIV = re.compile(
    r"<div\b[^>]*\bclass\s*=\s*(['\"])[^'\"]*\bperformance\b[^'\"]*\1[^>]*>.*?</div>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG = re.compile(r"<[^>]+>")


def error_text_from_log(log_html: str) -> str:
    """
    The human-readable error inside the HTML log of a failed generation.

    ``wrap_gradio_call_no_job`` returns ``<div class='error'>`` holding the
    HTML-escaped message, and the timing/VRAM ``<div class='performance'>`` is
    appended behind it.  Stripping the tags from the whole string stored
    "RuntimeError: ... Time taken: 4.2 sec. A: 1.2 GB ..." as the failure text,
    with ``&#x27;`` and ``&lt;`` left in it.  Take the error block alone and
    undo the escaping; without such a block, at least leave the statistics out.
    """

    text = log_html or ""

    match = _ERROR_DIV.search(text)
    if match is not None:
        text = match.group(2)
    else:
        text = _PERFORMANCE_DIV.sub(" ", text)

    text = html.unescape(_HTML_TAG.sub(" ", text))
    return " ".join(text.split())


# --------------------------------------------------------------------------- #
# Checkpoint / module selection
# --------------------------------------------------------------------------- #


def resolve_checkpoint(name: Optional[str]) -> Optional[str]:
    """Map a user-supplied checkpoint name/alias/title onto a canonical title."""

    if name in (None, "", "System", "Runtime Checkpoint"):
        return None

    from modules import sd_models

    info = sd_models.get_closet_checkpoint_match(name)
    if info is None:
        log.warning(f"[AgentScheduler] Checkpoint {name!r} not found, keeping the loaded one")
        return None

    return info.title


def current_checkpoint_title() -> Optional[str]:
    from modules import sd_models

    info = sd_models.select_checkpoint()
    return info.title if info is not None else None


def current_additional_modules() -> List[str]:
    """Forge's VAE / text-encoder selection (empty list on A1111)."""

    return list(getattr(shared.opts, "forge_additional_modules", None) or [])


def _sanitize_modules(additional_modules: Optional[List[str]]) -> Optional[List[str]]:
    """
    Only hand a module list to Forge when we can actually resolve it.

    ``main_entry.modules_change`` silently drops names it cannot find in
    ``main_entry.module_list`` -- and that dict is only populated when a browser
    loads the UI.  Passing an unresolvable list would therefore *clear* the
    user's VAE / text-encoder selection instead of reproducing it.
    """

    if additional_modules is None:
        return None

    if not additional_modules:
        return []

    known = forge_main_entry.module_list
    if not known:
        try:
            forge_main_entry.refresh_models()
            known = forge_main_entry.module_list
        except Exception as e:
            log.debug(f"[AgentScheduler] Could not refresh module list: {e}")
            return None

    resolved = [m for m in additional_modules if os.path.basename(m) in known]
    if len(resolved) != len(additional_modules):
        missing = [os.path.basename(m) for m in additional_modules if os.path.basename(m) not in known]
        log.warning(f"[AgentScheduler] VAE/TE module(s) not found, keeping current selection: {missing}")
        return None

    return resolved


def apply_model_selection(checkpoint: Optional[str], additional_modules: Optional[List[str]] = None) -> bool:
    """
    Point Forge at ``checkpoint`` (+ optional VAE/TE modules) the same way the
    UI dropdown does, and return whether anything actually changed.

    This deliberately replaces the upstream ``override_settings`` approach.
    ``process_images`` restores overridden settings in a ``finally`` block,
    which on Forge flips ``sd_model_checkpoint`` back after every task, rewrites
    ``config.json`` twice, and leaves ``processing.need_global_unload`` set --
    so the *next* generation always pays for a full unload/reload even when it
    uses the very same checkpoint.  Switching the selection outright is both
    cheaper and what the user actually asked for: a queued checkpoint stays
    selected exactly like a manual switch would.
    """

    changed = False

    if not is_forge:
        # A1111: the plain option assignment is enough, sd_models picks it up.
        if checkpoint and getattr(shared.opts, "sd_model_checkpoint", None) != checkpoint:
            shared.opts.set("sd_model_checkpoint", checkpoint)
            changed = True
        return changed

    try:
        modules = _sanitize_modules(additional_modules)
        if modules is not None:
            changed |= bool(forge_main_entry.modules_change(modules, preset=None, save=False, refresh=False))

        if checkpoint:
            changed |= bool(
                forge_main_entry.checkpoint_change(checkpoint, preset=None, save=False, refresh=False)
            )

        if changed:
            forge_main_entry.refresh_model_loading_parameters()
    except Exception as e:
        log.error(f"[AgentScheduler] Failed to switch model selection: {e}")
        return False

    return changed


def persist_model_selection() -> None:
    """Write the current checkpoint/module selection back to config.json once."""

    try:
        shared.opts.save(shared.config_filename)
    except Exception as e:
        log.debug(f"[AgentScheduler] Could not persist model selection: {e}")


# --------------------------------------------------------------------------- #
# Memory reclamation
# --------------------------------------------------------------------------- #


def _flush_main_thread_reference(timeout: float = 30.0) -> None:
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

    mt = forge_main_thread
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


def _clear_live_preview_state() -> None:
    """
    ``State.begin()`` clears ``current_latent`` / ``current_image``; ``State.end()``
    does not.  Between queued tasks that pins a CUDA tensor (and a decoded PIL
    image) for as long as the runner sits idle.
    """

    state = shared.state
    state.current_latent = None
    state.current_image = None
    state.current_image_sampling_step = 0
    state.id_live_preview = 0
    state.textinfo = None


def _clear_conditioning_cache() -> None:
    """Drop the process-wide prompt/conditioning caches (GPU tensors)."""

    try:
        from modules.processing import (
            StableDiffusionProcessing,
            StableDiffusionProcessingTxt2Img,
        )

        StableDiffusionProcessing.cached_c = [None, None, None]
        StableDiffusionProcessing.cached_uc = [None, None, None]
        StableDiffusionProcessingTxt2Img.cached_hr_c = [None, None]
        StableDiffusionProcessingTxt2Img.cached_hr_uc = [None, None]
    except Exception as e:
        log.debug(f"[AgentScheduler] Could not clear conditioning cache: {e}")


def release_between_tasks(*, model_changed: bool = False, unload_models: bool = False) -> None:
    """
    Give back everything the finished task was still holding.

    Called once per task, after the result has been persisted and before the
    runner picks up the next one.
    """

    _clear_live_preview_state()
    _flush_main_thread_reference()

    if model_changed or unload_models:
        _clear_conditioning_cache()

    if unload_models and forge_memory is not None:
        try:
            forge_memory.unload_all_models()
        except Exception as e:
            log.error(f"[AgentScheduler] unload_all_models failed: {e}")

    gc.collect()

    try:
        from modules import devices

        devices.torch_gc()
    except Exception:
        pass


def generation_in_progress() -> bool:
    """True while anything -- a queued task, the Generate button, the API -- is running a job."""

    try:
        from modules import progress

        if progress.current_task is not None:
            return True
    except Exception:
        pass

    state = shared.state
    return bool(getattr(state, "job", "")) or (getattr(state, "job_count", 0) or 0) != 0


def _run_on_main_thread(func, timeout: float) -> Tuple[bool, Optional[BaseException]]:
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

    mt = forge_main_thread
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


def _unload_all_models_now() -> None:
    from modules import sd_models

    # The same call as Settings > Actions > "Unload All Models": VRAM and RAM.
    sd_models.unload_model_weights()


def unload_models(timeout: float = 120.0) -> Tuple[bool, str]:
    """
    Unload every model from VRAM and RAM, unless a generation is running.

    Holds WebUI's queue lock for the duration, so a generation that starts in
    the meantime waits for the unload instead of racing it.  Returns
    ``(success, message)``; the next generation loads its models again.
    """

    busy = False, "A generation is running, the models stay loaded."

    if generation_in_progress():
        return busy

    from modules.call_queue import queue_lock

    if not queue_lock.acquire(blocking=False):
        return busy

    try:
        if generation_in_progress():
            return busy

        _clear_live_preview_state()
        _clear_conditioning_cache()

        finished, error = _run_on_main_thread(_unload_all_models_now, timeout)
        if error is not None:
            log.error(f"[AgentScheduler] Unloading the models failed: {error}")
            return False, f"Unloading the models failed: {error}"
        if not finished:
            return False, "WebUI is busy, the models will be unloaded as soon as it is free."

        gc.collect()
        try:
            from modules import devices

            devices.torch_gc()
        except Exception:
            pass

        return True, "Models unloaded."
    finally:
        queue_lock.release()


def vram_snapshot() -> Optional[Dict[str, float]]:
    """Current device memory in MiB, or None when there is no CUDA device."""

    try:
        import torch

        if not torch.cuda.is_available():
            return None

        mib = 1024 * 1024
        snapshot = {
            "allocated": torch.cuda.memory_allocated() / mib,
            "reserved": torch.cuda.memory_reserved() / mib,
        }

        if forge_memory is not None:
            snapshot["free"] = forge_memory.get_free_memory(forge_memory.get_torch_device()) / mib
            snapshot["models"] = float(len(forge_memory.current_loaded_models))

        return snapshot
    except Exception:
        return None


def format_vram_delta(before: Optional[Dict[str, float]], after: Optional[Dict[str, float]]) -> str:
    if not before or not after:
        return ""

    parts = [
        f"allocated {after['allocated']:.0f} MiB ({after['allocated'] - before['allocated']:+.0f})",
        f"reserved {after['reserved']:.0f} MiB ({after['reserved'] - before['reserved']:+.0f})",
    ]
    if "free" in after:
        parts.append(f"free {after['free']:.0f} MiB")
    if "models" in after:
        parts.append(f"loaded models {after['models']:.0f}")

    return ", ".join(parts)
