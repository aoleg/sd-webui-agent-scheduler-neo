"""
The host layer: everything that differs between the WebUI forks the extension
runs on, behind the functions the rest of the extension calls.

The host-specific answers live in ``agent_scheduler/hosts`` (Forge Neo, reForge,
A1111); ``host`` is the one detected at import. What stays here is shared:

* ``txt2img``/``img2img`` return four values on A1111 and reForge and **five**
  on Forge Neo (a video output was inserted at index 1), so the result is read
  by content, not by position.
* The upstream ``override_settings`` checkpoint switch is replaced by the host's
  own model selection, and the memory a finished task still holds is given back
  before the next one starts.
"""

import gc
import html
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from modules import shared

from .helpers import log
from .hosts import detect

host = detect()
"""The WebUI fork this process runs on."""

HOST = host.name
"""``"neo"``, ``"reforge"`` or ``"a1111"``."""

is_forge = host.is_forge
"""True when running on Forge / Forge Neo rather than stock A1111 or reForge."""

log.info(f"[AgentScheduler] Host: {host.label}")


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

    # Forge Neo records the real exception here; ``wrap_gradio_call_no_job``
    # replaces it with a generic message when re-raising.
    last = host.last_exception()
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

    shown = host.current_checkpoint()
    info = sd_models.get_closet_checkpoint_match(shown) if shown else None
    if info is not None:
        return info.title

    try:
        info = sd_models.select_checkpoint()
    except FileNotFoundError:
        # A1111 and reForge raise when there is no checkpoint at all; Forge
        # Neo returns None. Either way the task runs on whatever is loaded.
        return None
    return info.title if info is not None else None


def current_additional_modules() -> List[str]:
    """Forge's VAE / text-encoder selection (empty list on A1111)."""

    return host.current_additional_modules()


def current_model_options() -> Optional[Dict[str, Any]]:
    """reForge's role-file options (text encoder, VAE, ...); None on the other hosts."""

    return host.current_model_options()


def same_family_checkpoints(checkpoints: List[str]) -> List[str]:
    """What "Queue with all checkpoints" queues: on reForge, the current family's checkpoints."""

    return host.same_family_checkpoints(checkpoints)


def apply_model_selection(
    checkpoint: Optional[str],
    additional_modules: Optional[List[str]] = None,
    model_options: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Point the host at ``checkpoint`` (+ optional VAE/TE modules on Forge Neo, or
    role-file options on reForge) the same way the UI does, and return whether
    anything actually changed.

    This deliberately replaces the upstream ``override_settings`` approach.
    ``process_images`` restores overridden settings in a ``finally`` block,
    which on Forge flips ``sd_model_checkpoint`` back after every task, rewrites
    ``config.json`` twice, and leaves ``processing.need_global_unload`` set --
    so the *next* generation always pays for a full unload/reload even when it
    uses the very same checkpoint.  Switching the selection outright is both
    cheaper. On Forge Neo ``host.task_selection()`` puts the user's own
    selection back after the task, without that unload.
    """

    return host.apply_model_selection(checkpoint, additional_modules, model_options)


def persist_model_selection() -> None:
    """Write the current checkpoint/module selection back to config.json once."""

    try:
        shared.opts.save(shared.config_filename)
    except Exception as e:
        log.debug(f"[AgentScheduler] Could not persist model selection: {e}")


# --------------------------------------------------------------------------- #
# Memory reclamation
# --------------------------------------------------------------------------- #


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
    host.flush_main_thread()

    if model_changed or unload_models:
        _clear_conditioning_cache()

    if unload_models:
        host.unload_between_tasks()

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


def unload_models(timeout: float = 120.0) -> Tuple[bool, str]:
    """
    Unload every model from VRAM and RAM (VRAM only on reForge, D8), unless a
    generation is running.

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

        finished, error = host.run_on_main_thread(host.unload_all_models, timeout)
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
        snapshot.update(host.memory_extras())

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
