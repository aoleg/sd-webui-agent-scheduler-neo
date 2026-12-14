"""
reForge (Panchovix, Gradio 6, native ComfyUI backend).

Recognised so far, with the A1111 behaviour of ``Host`` unchanged. The reForge
specifics come phase by phase (see PLAN-reforge.md):

* ``modules_forge.main_thread`` is the older Forge one: ``async_run`` and
  ``finished_list``, no ``condition`` / ``finished_tasks`` / ``last_exception``.
* ``process_images`` reconciles the loaded model with the checkpoint, text
  encoder and VAE options at every generation, so a queued task switches models
  by setting those options without their callbacks.
* There is no ``backend`` package; memory management is ComfyUI's
  ``comfy.model_management``.
"""

from .base import Host


class ReForgeHost(Host):
    name = "reforge"
    label = "reForge"
