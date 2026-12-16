import ctypes
import json
import os
import subprocess
import threading
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Union

import gradio as gr
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel

from modules import progress, script_callbacks, shared
from modules.api.models import (
    StableDiffusionImg2ImgProcessingAPI,
    StableDiffusionTxt2ImgProcessingAPI,
)
from modules.call_queue import queue_lock, wrap_gradio_call
from modules.img2img import img2img
from modules.txt2img import txt2img

from . import forge_compat, idle_unload
from .db import Task, TaskStatus, task_manager
from .helpers import (
    _exit,
    detect_control_net,
    get_component_by_elem_id,
    get_dict_attribute,
    is_macos,
    is_windows,
    log,
)
from .task_helpers import (
    describe_script_layout_change,
    deserialize_img2img_image_args,
    deserialize_script_args,
    encode_image_to_base64,
    extract_ui_params,
    get_script_layout,
    map_named_args_to_ui_task_args_list,
    map_ui_task_args_list_to_named_args,
    serialize_api_task_args,
    serialize_img2img_image_args,
    serialize_script_args,
)


class OutOfMemoryError(Exception):
    def __init__(self, message="CUDA out of memory") -> None:
        self.message = message
        super().__init__(message)


class FakeRequest:
    def __init__(self, username: str = None):
        self.username = username


class ParsedTaskArgs(BaseModel):
    is_ui: bool
    named_args: Dict[str, Any]
    script_args: List[Any]
    checkpoint: Optional[str] = None
    vae: Optional[str] = None
    additional_modules: Optional[List[str]] = None
    model_options: Optional[Dict[str, Any]] = None
    ui_params: Dict[str, Any] = {}
    script_layout: Dict[str, Any] = {}


def forget_task_progress(task_id: str):
    """
    Remove a task from ``modules.progress.pending_tasks``.

    Entries there are only ever popped by ``progress.start_task``, so anything
    deleted or cleared before it ran used to stay in that module-level dict for
    the lifetime of the process -- and ``/internal/progress`` sorts the whole
    dict on every poll.
    """

    progress.pending_tasks.pop(task_id, None)


class TaskRunner:
    instance: "TaskRunner" = None

    def __init__(self, UiControlNetUnit=None):
        self.UiControlNetUnit = UiControlNetUnit

        self.__total_pending_tasks: int = 0
        self.__api = None

        self.__worker: threading.Thread = None
        self.__wake = threading.Event()
        self.__executing = False
        self.__requeued = False
        self.__lock = threading.Lock()

        self.__saved_images_path: List[str] = []
        script_callbacks.on_image_saved(self.__on_image_saved)

        self.script_callbacks = {
            "task_registered": [],
            "task_started": [],
            "task_finished": [],
            "task_cleared": [],
        }

        # Mark this to True when reload UI
        self.dispose = False
        self.interrupted = None

        if TaskRunner.instance is not None:
            raise Exception("TaskRunner instance already exists")
        TaskRunner.instance = self

    # ------------------------------------------------------------------ #
    # properties
    # ------------------------------------------------------------------ #

    @property
    def current_task_id(self) -> Union[str, None]:
        return progress.current_task

    @property
    def is_executing_task(self) -> bool:
        return self.__executing

    @property
    def paused(self) -> bool:
        return getattr(shared.opts, "queue_paused", False)

    @property
    def api(self):
        """The API bridge is only needed for API-submitted tasks; build it lazily."""

        if self.__api is None:
            from modules.api.api import Api

            self.__api = Api(FastAPI(), queue_lock)
        return self.__api

    @property
    def debug_memory(self) -> bool:
        return bool(getattr(shared.opts, "queue_log_vram_usage", False))

    # ------------------------------------------------------------------ #
    # (de)serialization
    # ------------------------------------------------------------------ #

    def __serialize_ui_task_args(
        self,
        is_img2img: bool,
        *args,
        checkpoint: str = None,
        additional_modules: List[str] = None,
        model_options: Dict[str, Any] = None,
        request: gr.Request = None,
    ):
        named_args, script_args = map_ui_task_args_list_to_named_args(list(args), is_img2img)

        # loop through named_args and serialize images
        if is_img2img:
            serialize_img2img_image_args(named_args)

        if "request" in named_args:
            named_args["request"] = {"username": getattr(request, "username", None)}

        params = json.dumps(
            {
                "args": named_args,
                "checkpoint": checkpoint,
                "additional_modules": additional_modules,
                # reForge's role files (text encoder, VAE, ...), replayed with the checkpoint
                "model_options": model_options,
                # steps / sampler / seed are script arguments on Forge Neo, not
                # named ones; snapshot them so the task list can show them
                # without unpickling every task's script args on each refresh.
                "ui_params": extract_ui_params(script_args, is_img2img),
                # Script arguments are positional, so an extension appearing or
                # disappearing silently reassigns them. Record the layout to
                # catch that instead of generating with scrambled settings.
                "script_layout": get_script_layout(is_img2img),
                "is_ui": True,
                "is_img2img": is_img2img,
            }
        )
        script_params = serialize_script_args(script_args)

        return (params, script_params)

    def __serialize_api_task_args(
        self,
        is_img2img: bool,
        checkpoint: str = None,
        vae: str = None,
        **api_args,
    ):
        named_args = serialize_api_task_args(api_args, is_img2img, checkpoint=checkpoint, vae=vae)
        checkpoint = get_dict_attribute(named_args, "override_settings.sd_model_checkpoint", None)
        script_args = named_args.pop("script_args", [])

        params = json.dumps(
            {
                "args": named_args,
                "checkpoint": checkpoint,
                "is_ui": False,
                "is_img2img": is_img2img,
            }
        )
        script_params = serialize_script_args(script_args)
        return (params, script_params)

    def __deserialize_ui_task_args(self, is_img2img: bool, named_args: Dict, script_args: List):
        """
        Deserialize UI task arguments; updates named_args/script_args in place.

        Unlike upstream, the checkpoint and VAE are *not* pushed into
        ``override_settings_texts`` here.  On Forge Neo those strings are
        resolved through ``OptionInfo.infotext``, where ``sd_model_checkpoint``
        is tagged ``"Model"`` and neither ``"Model hash"`` nor ``"VAE"`` exists
        at all -- so the upstream override was silently discarded and every
        queued task ran on whatever checkpoint happened to be loaded.  Even
        where it does resolve, ``process_images`` restores the setting in a
        ``finally`` block, which leaves Forge's ``need_global_unload`` set and
        forces a full model unload/reload before the next generation.  The
        selection is applied directly instead -- see
        ``forge_compat.apply_model_selection``.
        """

        override: List[str] = named_args.get("override_settings_texts", None) or []
        # Drop stale entries written by older versions / the naive forks so
        # queues carried over from them stop fighting the model loader.
        override = [x for x in override if not x.startswith(("Model hash: ", "Model: ", "VAE: "))]
        named_args["override_settings_texts"] = override

        # A1111 1.5.0-RC has new request field
        if "request" in named_args:
            named_args["request"] = FakeRequest(**(named_args["request"] or {}))

        # loop through image_args and deserialize images
        if is_img2img:
            deserialize_img2img_image_args(named_args)

        # loop through script_args and deserialize images
        script_args = deserialize_script_args(script_args, self.UiControlNetUnit)

        return (named_args, script_args)

    def __deserialize_api_task_args(
        self,
        is_img2img: bool,
        named_args: Dict,
        script_args: List,
        checkpoint: str = None,
        vae: str = None,
    ):
        # Apply checkpoint override
        if checkpoint is not None:
            override: Dict = named_args.get("override_settings", {})
            if checkpoint != "System":
                override["sd_model_checkpoint"] = checkpoint
            else:
                override.pop("sd_model_checkpoint", None)
            named_args["override_settings"] = override

        # Apply VAE override
        if vae is not None:
            override: Dict = named_args.get("override_settings", {})
            override["sd_vae"] = vae
            named_args["override_settings"] = override

        # load images from disk
        if is_img2img:
            init_images = named_args.get("init_images")
            for i, img in enumerate(init_images):
                if isinstance(img, str) and os.path.isfile(img):
                    image = Image.open(img)
                    init_images[i] = encode_image_to_base64(image)

        # force image saving
        named_args.update({"save_images": True, "send_images": False})

        script_args = deserialize_script_args(script_args)
        return (named_args, script_args)

    def parse_task_args(self, task: Task, deserialization: bool = True):
        parsed: Dict[str, Any] = json.loads(task.params)

        is_ui = parsed.get("is_ui", True)
        is_img2img = parsed.get("is_img2img", None)
        checkpoint = parsed.get("checkpoint", None)
        vae = parsed.get("vae", None)
        additional_modules = parsed.get("additional_modules", None)
        model_options = parsed.get("model_options", None)
        ui_params: Dict[str, Any] = parsed.get("ui_params", None) or {}
        script_layout: Dict[str, Any] = parsed.get("script_layout", None) or {}
        named_args: Dict[str, Any] = parsed["args"]
        script_args: List[Any] = parsed.get("script_args", task.script_params)

        if is_ui and deserialization:
            named_args, script_args = self.__deserialize_ui_task_args(is_img2img, named_args, script_args)
        elif deserialization:
            named_args, script_args = self.__deserialize_api_task_args(
                is_img2img, named_args, script_args, checkpoint=checkpoint, vae=vae
            )
        else:
            # ignore script_args if not deserialization
            script_args = []

        return ParsedTaskArgs(
            is_ui=is_ui,
            named_args=named_args,
            script_args=script_args,
            checkpoint=checkpoint,
            vae=vae,
            additional_modules=additional_modules,
            model_options=model_options,
            ui_params=ui_params,
            script_layout=script_layout,
        )

    # ------------------------------------------------------------------ #
    # registration
    # ------------------------------------------------------------------ #

    def register_ui_task(
        self,
        task_id: str,
        is_img2img: bool,
        *args,
        checkpoint: str = None,
        additional_modules: List[str] = None,
        model_options: Dict[str, Any] = None,
        task_name: str = None,
        request: gr.Request = None,
    ):
        (params, script_args) = self.__serialize_ui_task_args(
            is_img2img,
            *args,
            checkpoint=checkpoint,
            additional_modules=additional_modules,
            model_options=model_options,
            request=request,
        )

        task_type = "img2img" if is_img2img else "txt2img"
        task = Task(
            id=task_id,
            name=task_name,
            type=task_type,
            params=params,
            script_params=script_args,
        )
        task_manager.add_task(task)

        self.__run_callbacks("task_registered", task_id, is_img2img=is_img2img, is_ui=True, args=params)
        self.__total_pending_tasks += 1

        return task

    def register_api_task(
        self,
        task_id: str,
        api_task_id: str,
        is_img2img: bool,
        args: Dict,
        checkpoint: str = None,
        vae: str = None,
    ):
        (params, script_params) = self.__serialize_api_task_args(is_img2img, checkpoint=checkpoint, vae=vae, **args)

        task_type = "img2img" if is_img2img else "txt2img"
        task = Task(
            id=task_id,
            api_task_id=api_task_id,
            type=task_type,
            params=params,
            script_params=script_params,
        )
        task_manager.add_task(task)

        self.__run_callbacks("task_registered", task_id, is_img2img=is_img2img, is_ui=False, args=params)
        self.__total_pending_tasks += 1

        return task

    # ------------------------------------------------------------------ #
    # worker
    # ------------------------------------------------------------------ #

    def execute_pending_tasks_threading(self):
        """
        Wake the worker so it drains the queue.

        There is exactly one long-lived worker thread.  Upstream spawned a fresh
        thread for every drain cycle, which means every cycle that touches CUDA
        (API tasks run inline on this thread) allocates a new set of per-thread
        cuBLAS/cuDNN handles and workspaces that are never returned.
        """

        if self.dispose:
            return

        if self.paused:
            log.info("[AgentScheduler] Runner is paused")
            return

        with self.__lock:
            if self.__worker is None or not self.__worker.is_alive():
                self.__worker = threading.Thread(
                    target=self.__worker_loop,
                    name="AgentSchedulerWorker",
                    daemon=True,
                )
                self.__worker.start()

        self.__wake.set()

    def __worker_loop(self):
        log.info("[AgentScheduler] Task runner started")

        while not self.dispose:
            # Short timeout so `dispose` is honoured promptly on UI reload.
            if not self.__wake.wait(timeout=1.0):
                continue
            self.__wake.clear()

            try:
                self.__drain_queue()
            except Exception as e:
                log.error(f"[AgentScheduler] Task runner error: {e}")
                log.debug(traceback.format_exc())

        log.info("[AgentScheduler] Task runner stopped")

    def __drain_queue(self):
        executed_any = False

        while not self.dispose and not self.paused:
            task = self.__get_pending_task()
            if task is None:
                break

            # Never fight the UI over the GPU: wait out anything the user
            # started manually.
            while progress.current_task is not None and not self.dispose:
                time.sleep(1)

            if self.dispose or self.paused:
                break

            self.__execute_and_store(task)
            executed_any = True
            task = None  # drop this iteration's references before looping

            if self.__requeued:
                # A failed task that auto-requeues goes straight back into the
                # queue. With nothing else pending that would spin at full
                # speed, so give it a beat.
                self.__requeued = False
                time.sleep(3)

        if executed_any and not self.dispose and not self.paused:
            self.__run_callbacks("task_cleared")
            self.__on_completed()

    def execute_task(self, task: Task, get_next_task: Callable[[], Task] = None):
        """Kept for back-compat: run one task (plus follow-ups) on the caller's thread."""

        while task is not None and not self.dispose:
            while progress.current_task is not None and not self.dispose:
                time.sleep(1)

            if self.dispose:
                return

            self.__execute_and_store(task)
            task = get_next_task() if get_next_task else None

    def __execute_and_store(self, task: Task):
        task_id = task.id
        is_img2img = task.type == "img2img"
        self.__model_changed = False

        self.__executing = True
        vram_before = forge_compat.vram_snapshot() if self.debug_memory else None

        try:
            log.info(f"[AgentScheduler] Executing task {task_id}")

            task_args = self.parse_task_args(task)
            task_meta = {"is_img2img": is_img2img, "is_ui": task_args.is_ui, "task": task}

            if task_args.is_ui:
                fatal, change = describe_script_layout_change(task_args.script_layout, is_img2img)
                if change:
                    if fatal:
                        raise RuntimeError(
                            f"Extension settings for this task can no longer be applied: {change}. "
                            "Script arguments are positional, so running it now would hand its "
                            "settings to the wrong scripts -- re-queue the task."
                        )
                    log.warning(f"[AgentScheduler] Task {task_id}: {change}")

            self.interrupted = None
            self.__saved_images_path = []
            self.__run_callbacks("task_started", task_id, **task_meta)

            # enable image saving
            samples_save = shared.opts.samples_save
            shared.opts.samples_save = True
            try:
                res = self.__execute_task(task_id, is_img2img, task_args)
            finally:
                shared.opts.samples_save = samples_save

            # `task_args` holds the deserialized init images / ControlNet units;
            # let them go before the result handling.
            task_args = None

            self.__store_result(task, task_id, task_meta, res)
        except Exception as e:
            log.error(f"[AgentScheduler] Task {task_id} raised: {e}")
            log.debug(traceback.format_exc())
            task.status = TaskStatus.FAILED
            task.result = str(e)
            task_manager.update_task(task)
        finally:
            self.__saved_images_path = []
            self.__executing = False
            forget_task_progress(task_id)

            forge_compat.release_between_tasks(
                model_changed=self.__model_changed,
                unload_models=getattr(shared.opts, "queue_free_vram_between_tasks", False),
            )

            # A task that failed before it reached the scripts never reported
            # itself; the idle countdown starts when the task is over, always.
            idle_unload.touch()

            if self.debug_memory:
                delta = forge_compat.format_vram_delta(vram_before, forge_compat.vram_snapshot())
                if delta:
                    log.info(f"[AgentScheduler] VRAM after {task_id}: {delta}")

    def __store_result(self, task: Task, task_id: str, task_meta: dict, res):
        if not res or isinstance(res, Exception):
            if isinstance(res, OutOfMemoryError):
                log.error(f"[AgentScheduler] Task {task_id} failed: out of memory. Queue will be paused.")
                shared.opts.queue_paused = True
            else:
                log.error(f"[AgentScheduler] Task {task_id} failed: {res}")

            if getattr(shared.opts, "queue_automatic_requeue_failed_task", False):
                log.info(f"[AgentScheduler] Requeue task {task_id}")
                task.status = TaskStatus.PENDING
                task.priority = int(datetime.now(timezone.utc).timestamp() * 1000)
                task_manager.update_task(task)
                self.__requeued = True
            else:
                task.status = TaskStatus.FAILED
                task.result = str(res) if res else None
                task_manager.update_task(task)
                self.__run_callbacks("task_finished", task_id, status=TaskStatus.FAILED, **task_meta)
            return

        if self.interrupted == task_id:
            log.info(f"[AgentScheduler] Task {task_id} interrupted")
            task.status = TaskStatus.INTERRUPTED
            task_manager.update_task(task)
            self.__run_callbacks("task_finished", task_id, status=TaskStatus.INTERRUPTED, **task_meta)
            return

        try:
            geninfo = res if isinstance(res, dict) else json.loads(res)
        except (ValueError, TypeError):
            log.warning(f"[AgentScheduler] Task {task_id} returned unparseable generation info")
            geninfo = None

        result = {"images": self.__saved_images_path.copy(), "geninfo": geninfo}

        task.status = TaskStatus.DONE
        task.result = json.dumps(result)
        task_manager.update_task(task)
        self.__run_callbacks("task_finished", task_id, status=TaskStatus.DONE, result=result, **task_meta)

    def __apply_model_selection(self, task_args: ParsedTaskArgs) -> bool:
        """Point the host at the checkpoint and VAE / text-encoder selection this task was queued with."""

        if not task_args.is_ui:
            # API tasks keep using override_settings, handled by the API path.
            return False

        checkpoint = forge_compat.resolve_checkpoint(task_args.checkpoint)
        if checkpoint is None:
            # "Runtime Checkpoint", or a checkpoint that no longer exists: run on
            # whatever is loaded and leave the VAE/TE selection alone too.
            return False

        changed = forge_compat.apply_model_selection(
            checkpoint, task_args.additional_modules, task_args.model_options
        )
        if changed:
            log.info(f"[AgentScheduler] Model selection switched to {checkpoint or '(modules only)'}")
            if getattr(shared.opts, "queue_persist_model_selection", False):
                forge_compat.persist_model_selection()

        return changed

    def __execute_task(self, task_id: str, is_img2img: bool, task_args: ParsedTaskArgs):
        if task_args.is_ui:
            # The task-id placeholder captured at enqueue time is whatever the
            # Generate button last left in that textbox; make it the real id so
            # anything reading `id_task` sees the task actually being run.
            task_args.named_args["id_task"] = task_id
            ui_args = map_named_args_to_ui_task_args_list(task_args.named_args, task_args.script_args, is_img2img)
            return self.__execute_ui_task(task_id, is_img2img, task_args, *ui_args)

        return self.__execute_api_task(
            task_id,
            is_img2img,
            script_args=task_args.script_args,
            **task_args.named_args,
        )

    def __execute_ui_task(self, task_id: str, is_img2img: bool, task_args: ParsedTaskArgs, *args):
        func = wrap_gradio_call(img2img if is_img2img else txt2img, add_stats=True)

        # Under the lock: a generation started from the UI must not see the task's model.
        with queue_lock, forge_compat.host.task_selection():
            self.__model_changed = self.__apply_model_selection(task_args)
            shared.state.begin(job=task_id)
            progress.add_task_to_queue(task_id)
            progress.start_task(task_id)

            res = None
            result = None
            try:
                result = func(*args)

                # Forge Neo returns 5 values -- a video output was inserted at
                # index 1 -- so the upstream result[1]/result[2] indices point
                # at the wrong entries. Locate the payload by content instead.
                geninfo, log_html = forge_compat.parse_generation_result(result)

                if forge_compat.result_is_oom(result, log_html):
                    res = OutOfMemoryError()
                elif geninfo is None:
                    res = Exception(
                        forge_compat.error_text_from_log(log_html) or "Generation produced no output"
                    )
                else:
                    res = geninfo
            except Exception as e:
                res = e
            finally:
                result = None
                progress.finish_task(task_id)
                shared.state.end()

            return res

    def __execute_api_task(self, task_id: str, is_img2img: bool, **kwargs):
        progress.add_task_to_queue(task_id)
        progress.start_task(task_id)

        model = StableDiffusionImg2ImgProcessingAPI if is_img2img else StableDiffusionTxt2ImgProcessingAPI
        # The WebUI API starts its job under its own task id and finishes it only
        # when the generation succeeds (Forge Neo, reForge and A1111 alike), so a
        # failed task left that id in progress.current_task and the runner waited
        # for it forever. Run it under this task's id: the finally below clears it.
        if "force_task_id" in (getattr(model, "model_fields", None) or getattr(model, "__fields__", {})):
            kwargs["force_task_id"] = task_id

        res = None
        try:
            result = self.api.img2imgapi(model(**kwargs)) if is_img2img else self.api.text2imgapi(model(**kwargs))
            res = result.info
        except Exception as e:
            if any(marker in str(e) for marker in ("CUDA out of memory", "out of memory")):
                res = OutOfMemoryError()
            else:
                res = e
        finally:
            progress.finish_task(task_id)

        return res

    def __get_pending_task(self) -> Optional[Task]:
        if self.dispose:
            return None

        if self.paused:
            log.info("[AgentScheduler] Runner is paused")
            return None

        self.__total_pending_tasks = task_manager.count_tasks(status="pending")

        if self.__total_pending_tasks > 0:
            log.info(f"[AgentScheduler] Total pending tasks: {self.__total_pending_tasks}")
            pending_tasks = task_manager.get_tasks(status="pending", limit=1)
            if len(pending_tasks) > 0:
                return pending_tasks[0]

        log.info("[AgentScheduler] Task queue is empty")
        return None

    def __on_image_saved(self, data: script_callbacks.ImageSaveParams):
        if self.current_task_id is None:
            return

        outpath_grids = shared.opts.outdir_grids or shared.opts.outdir_txt2img_grids
        if data.filename.startswith(outpath_grids):
            self.__saved_images_path.insert(0, data.filename)
        else:
            self.__saved_images_path.append(data.filename)

    def __on_completed(self):
        action = getattr(shared.opts, "queue_completion_action", "Do nothing")

        if action == "Do nothing":
            return

        command = None
        if action == "Shut down":
            log.info("[AgentScheduler] Shutting down...")
            if is_windows:
                command = ["shutdown", "/s", "/hybrid", "/t", "0"]
            elif is_macos:
                command = ["osascript", "-e", 'tell application "Finder" to shut down']
            else:
                command = ["systemctl", "poweroff"]
        elif action == "Restart":
            log.info("[AgentScheduler] Restarting...")
            if is_windows:
                command = ["shutdown", "/r", "/t", "0"]
            elif is_macos:
                command = ["osascript", "-e", 'tell application "Finder" to restart']
            else:
                command = ["systemctl", "reboot"]
        elif action == "Sleep":
            log.info("[AgentScheduler] Sleeping...")
            if is_windows:
                if not ctypes.windll.PowrProf.SetSuspendState(False, False, False):
                    print(f"Couldn't sleep: {ctypes.GetLastError()}")
            elif is_macos:
                command = ["osascript", "-e", 'tell application "Finder" to sleep']
            else:
                command = [
                    "sh",
                    "-c",
                    'systemctl hybrid-sleep || (echo "Couldn\'t hybrid sleep, will try to suspend instead: $?"; systemctl suspend)',
                ]
        elif action == "Hibernate":
            log.info("[AgentScheduler] Hibernating...")
            if is_windows:
                command = ["shutdown", "/h"]
            elif is_macos:
                command = ["osascript", "-e", 'tell application "Finder" to sleep']
            else:
                command = ["systemctl", "hibernate"]
        elif action == "Stop webui":
            log.info("[AgentScheduler] Stopping webui...")
            _exit(0)

        if command:
            subprocess.Popen(command)

        if action in {"Shut down", "Restart"}:
            _exit(0)

    # ------------------------------------------------------------------ #
    # callbacks
    # ------------------------------------------------------------------ #

    def on_task_registered(self, callback: Callable):
        """Callback signature: callback(task_id: str, is_img2img: bool, is_ui: bool, args: Dict)"""

        self.script_callbacks["task_registered"].append(callback)

    def on_task_started(self, callback: Callable):
        """Callback signature: callback(task_id: str, is_img2img: bool, is_ui: bool)"""

        self.script_callbacks["task_started"].append(callback)

    def on_task_finished(self, callback: Callable):
        """Callback signature: callback(task_id, is_img2img, is_ui, status, result)"""

        self.script_callbacks["task_finished"].append(callback)

    def on_task_cleared(self, callback: Callable):
        self.script_callbacks["task_cleared"].append(callback)

    def __run_callbacks(self, name: str, *args, **kwargs):
        for callback in self.script_callbacks[name]:
            try:
                callback(*args, **kwargs)
            except Exception as e:
                log.error(f"[AgentScheduler] {name} callback failed: {e}")
                log.debug(traceback.format_exc())


def get_instance(block) -> TaskRunner:
    if TaskRunner.instance is None:
        if block is not None:
            txt2img_submit_button = get_component_by_elem_id(block, "txt2img_generate")
            UiControlNetUnit = detect_control_net(block, txt2img_submit_button)
            TaskRunner(UiControlNetUnit)
        else:
            TaskRunner()

        if not hasattr(script_callbacks, "on_before_reload"):
            log.warning(
                "*****************************************************************************************\n"
                + "[AgentScheduler] YOUR SD WEBUI IS OUTDATED AND AGENT SCHEDULER WILL NOT WORK PROPERLY."
                + "*****************************************************************************************\n",
            )
        else:

            def on_before_reload():
                # Tell old instance to stop
                if TaskRunner.instance is not None:
                    TaskRunner.instance.dispose = True
                # force recreate the instance
                TaskRunner.instance = None

            script_callbacks.on_before_reload(on_before_reload)

    return TaskRunner.instance
