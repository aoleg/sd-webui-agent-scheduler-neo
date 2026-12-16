"""
Forge / Forge Neo (sd-webui-forge-classic).

* Checkpoints are no longer switched through ``shared.opts.sd_model_checkpoint``
  alone; Forge keeps its own ``model_data.forge_loading_parameters`` and needs
  ``main_entry.refresh_model_loading_parameters()`` to be called.
* ``create_override_settings_dict`` resolves names through
  ``OptionInfo.infotext``.  On Forge Neo ``sd_model_checkpoint`` is tagged
  ``"Model"`` and there is no ``"Model hash"`` and no ``"VAE"`` entry at all, so
  the upstream ``"Model hash: <title>"`` override string is silently dropped.
* Generation runs on the process main thread via ``modules_forge.main_thread``,
  which keeps a strong reference to the last task's arguments *and* results.
  The main-thread helpers of ``Host`` are written for its ``condition`` /
  ``finished_tasks`` API.
"""

import os
from typing import Any, Dict, List, Optional

from modules import processing

from ..helpers import log
from .base import Host
from .neo_selection import UiSelection


class NeoHost(Host):
    name = "neo"
    label = "Forge Neo"
    is_forge = True

    def __init__(self, main_entry, memory_management=None):
        super().__init__()
        self.main_entry = main_entry
        self.memory = memory_management
        self.ui_selection = UiSelection(main_entry)

    # ------------------------------------------------------------------ #
    # model selection
    # ------------------------------------------------------------------ #

    def current_checkpoint(self) -> Optional[str]:
        return self.ui_selection.checkpoint()

    def current_additional_modules(self) -> List[str]:
        modules = self.ui_selection.modules()
        return super().current_additional_modules() if modules is None else modules

    def task_selection(self):
        return self.ui_selection.task()

    def _sanitize_modules(self, additional_modules: Optional[List[str]]) -> Optional[List[str]]:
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

        known = self.main_entry.module_list
        if not known:
            try:
                self.main_entry.refresh_models()
                known = self.main_entry.module_list
            except Exception as e:
                log.debug(f"[AgentScheduler] Could not refresh module list: {e}")
                return None

        resolved = [m for m in additional_modules if os.path.basename(m) in known]
        if len(resolved) != len(additional_modules):
            missing = [os.path.basename(m) for m in additional_modules if os.path.basename(m) not in known]
            log.warning(f"[AgentScheduler] VAE/TE module(s) not found, keeping current selection: {missing}")
            return None

        return resolved

    def apply_model_selection(
        self,
        checkpoint: Optional[str],
        additional_modules: Optional[List[str]] = None,
        model_options: Optional[Dict[str, Any]] = None,
    ) -> bool:
        # ``model_options`` are reForge's; a task queued there replays its checkpoint here.
        changed = False
        main_entry = self.main_entry
        unload = processing.need_global_unload

        try:
            modules = self._sanitize_modules(additional_modules)
            if modules is not None:
                changed |= bool(main_entry.modules_change(modules, preset=None, save=False, refresh=False))

            if checkpoint:
                changed |= bool(main_entry.checkpoint_change(checkpoint, preset=None, save=False, refresh=False))

            if changed:
                main_entry.refresh_model_loading_parameters()
                processing.need_global_unload = unload
        except Exception as e:
            log.error(f"[AgentScheduler] Failed to switch model selection: {e}")
            return False

        return changed

    # ------------------------------------------------------------------ #
    # memory
    # ------------------------------------------------------------------ #

    def unload_between_tasks(self) -> None:
        if self.memory is None:
            return
        try:
            self.memory.unload_all_models()
        except Exception as e:
            log.error(f"[AgentScheduler] unload_all_models failed: {e}")

    def memory_extras(self) -> Dict[str, float]:
        memory = self.memory
        if memory is None:
            return {}
        mib = 1024 * 1024
        return {
            "free": memory.get_free_memory(memory.get_torch_device()) / mib,
            "models": float(len(memory.current_loaded_models)),
        }
