import io
import os
import json
import base64
import requests
from uuid import uuid4
from zipfile import ZipFile
from pathlib import Path
from secrets import compare_digest
from typing import Optional, Dict, List
from datetime import datetime, timezone
from collections import defaultdict
from gradio.routes import App
from PIL import Image
from fastapi import Depends, Request
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.exceptions import HTTPException
from pydantic import BaseModel

def _model_to_dict(model):
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


from modules import shared, progress, sd_models, sd_samplers

from . import forge_compat, idle_unload
from .security import cross_site_reason, sanitize_script_params
from .db import Task, TaskStatus, task_manager
from .models import (
    Txt2ImgApiTaskArgs,
    Img2ImgApiTaskArgs,
    QueueTaskResponse,
    QueueStatusResponse,
    HistoryResponse,
    TaskModel,
    UpdateTaskArgs,
)
from .task_runner import TaskRunner, forget_task_progress
from .helpers import log, request_with_retry
from .task_helpers import (
    UI_PARAM_KEYS,
    apply_ui_param,
    dump_raw_script_args,
    encode_image_to_base64,
    extract_ui_params,
    img2img_image_args_by_mode,
    load_raw_script_args,
)


# reForge's API request fields (FAMILY_FIELDS) that carry base64 files. They stay
# in the task, but the queue and history lists leave them out.
REFORGE_MEDIA_FIELDS = (
    "first_frame",
    "last_frame",
    "reference_images",
    "reference_videos",
    "reference_video_audios",
    "reference_audios",
    "control_video",
    "pose_video",
    "face_video",
    "background_video",
    "character_mask",
)


def api_callback(callback_url: str, task_id: str, status: TaskStatus, images: list):
    files = []
    for img in images:
        img_path = Path(img)
        ext = img_path.suffix.lower()
        content_type = f"image/{ext[1:]}"
        files.append(
            (
                "files",
                (img_path.name, open(os.path.abspath(img), "rb"), content_type),
            )
        )

    return requests.post(
        callback_url,
        timeout=5,
        data={"task_id": task_id, "status": status.value},
        files=files,
    )


def on_task_finished(
    task_id: str,
    task: Task,
    status: TaskStatus = None,
    result: dict = None,
    **_,
):
    # handle api task callback
    if not task.api_task_callback:
        return

    # A failed or interrupted task has no result: report its status with no files
    # (it used to raise here, so the caller never heard of it).
    images = (result or {}).get("images") or []
    upload = lambda: api_callback(
        task.api_task_callback,
        task_id=task_id,
        status=status,
        images=images,
    )

    request_with_retry(upload)


def regsiter_apis(app: App, task_runner: TaskRunner):
    api_credentials = {}
    deps = None

    def auth(credentials: HTTPBasicCredentials = Depends(HTTPBasic())):
        if credentials.username in api_credentials:
            if compare_digest(credentials.password, api_credentials[credentials.username]):
                return True

        raise HTTPException(
            status_code=401, detail="Incorrect username or password", headers={"WWW-Authenticate": "Basic"}
        )

    if shared.cmd_opts.api_auth:
        api_credentials = {}

        for cred in shared.cmd_opts.api_auth.split(","):
            user, password = cred.split(":")
            api_credentials[user] = password

        deps = [Depends(auth)]

    def same_site_only(request: Request):
        # Issue #1: a web page could call these routes on a WebUI that listens
        # on 127.0.0.1 (a POST with a body and no Content-Type needs no CORS
        # preflight). The page's own requests are same-origin; scripts send no
        # Origin; origins allowed by --cors-allow-origins(-regex) pass.
        allowed = (getattr(shared.cmd_opts, "cors_allow_origins", None) or "").split(",")
        reason = cross_site_reason(request.headers, allowed, getattr(shared.cmd_opts, "cors_allow_origins_regex", None))
        if reason is not None:
            log.warning(f"[AgentScheduler] Refused {request.method} {request.url.path}: {reason}")
            raise HTTPException(status_code=403, detail=f"Cross-site request refused: {reason}")

    # Every route: the cross-site check, then --api-auth when it is set.
    guard = [Depends(same_site_only)] + (deps or [])

    log.info("[AgentScheduler] Registering APIs")

    @app.get("/agent-scheduler/v1/samplers", response_model=List[str], dependencies=guard)
    def get_samplers():
        return [sampler[0] for sampler in sd_samplers.all_samplers]

    @app.get("/agent-scheduler/v1/sd-models", response_model=List[str], dependencies=guard)
    def get_sd_models():
        return [x.title for x in sd_models.checkpoints_list.values()]

    @app.post("/agent-scheduler/v1/queue/txt2img", response_model=QueueTaskResponse, dependencies=guard)
    def queue_txt2img(body: Txt2ImgApiTaskArgs):
        task_id = str(uuid4())
        args = _model_to_dict(body)
        checkpoint = args.pop("checkpoint", None)
        vae = args.pop("vae", None)
        callback_url = args.pop("callback_url", None)
        task = task_runner.register_api_task(
            task_id,
            api_task_id=None,
            is_img2img=False,
            args=args,
            checkpoint=checkpoint,
            vae=vae,
        )
        if callback_url:
            task.api_task_callback = callback_url
            task_manager.update_task(task)

        task_runner.execute_pending_tasks_threading()

        return QueueTaskResponse(task_id=task_id)

    @app.post("/agent-scheduler/v1/queue/img2img", response_model=QueueTaskResponse, dependencies=guard)
    def queue_img2img(body: Img2ImgApiTaskArgs):
        task_id = str(uuid4())
        args = _model_to_dict(body)
        checkpoint = args.pop("checkpoint", None)
        vae = args.pop("vae", None)
        callback_url = args.pop("callback_url", None)
        task = task_runner.register_api_task(
            task_id,
            api_task_id=None,
            is_img2img=True,
            args=args,
            checkpoint=checkpoint,
            vae=vae,
        )
        if callback_url:
            task.api_task_callback = callback_url
            task_manager.update_task(task)

        task_runner.execute_pending_tasks_threading()

        return QueueTaskResponse(task_id=task_id)

    def format_task_args(task):
        task_args = TaskRunner.instance.parse_task_args(task, deserialization=False)
        named_args = task_args.named_args
        named_args["checkpoint"] = task_args.checkpoint
        # On Forge Neo steps/sampler/seed are script arguments rather than named
        # ones, so they arrive via the snapshot taken at enqueue time.
        ui_params = task_args.ui_params
        if not ui_params and task_args.is_ui and task.script_params:
            # Task queued before that snapshot existed: derive it once.
            try:
                ui_params = extract_ui_params(load_raw_script_args(task.script_params), task.type == "img2img")
            except Exception:
                ui_params = {}

        for key, value in (ui_params or {}).items():
            named_args.setdefault(key, value)
        # remove unused args to reduce payload size
        named_args.pop("alwayson_scripts", None)
        named_args.pop("script_args", None)
        named_args.pop("init_images", None)
        for key in REFORGE_MEDIA_FIELDS:
            named_args.pop(key, None)
        for image_args in img2img_image_args_by_mode.values():
            for keys in image_args:
                named_args.pop(keys[0], None)
        return named_args

    @app.get("/agent-scheduler/v1/queue", response_model=QueueStatusResponse, dependencies=guard)
    def queue_status_api(limit: int = 20, offset: int = 0):
        current_task_id = progress.current_task
        total_pending_tasks = task_manager.count_tasks(status="pending")
        pending_tasks = task_manager.get_tasks(status=TaskStatus.PENDING, limit=limit, offset=offset)
        position = offset
        parsed_tasks = []
        for task in pending_tasks:
            params = format_task_args(task)
            task_data = _model_to_dict(task)
            task_data["params"] = params
            if task.id == current_task_id:
                task_data["status"] = "running"

            task_data["position"] = position
            parsed_tasks.append(TaskModel(**task_data))
            position += 1

        return QueueStatusResponse(
            current_task_id=current_task_id,
            pending_tasks=parsed_tasks,
            total_pending_tasks=total_pending_tasks,
            paused=TaskRunner.instance.paused,
        )

    @app.get("/agent-scheduler/v1/export", dependencies=guard)
    def export_queue(limit: int = 1000, offset: int = 0):
        pending_tasks = task_manager.get_tasks(status=TaskStatus.PENDING, limit=limit, offset=offset)
        pending_tasks = [Task.from_table(t).to_json() for t in pending_tasks]
        return pending_tasks

    class StringRequestBody(BaseModel):
        content: str

    @app.post("/agent-scheduler/v1/import", dependencies=guard)
    def import_queue(queue: StringRequestBody):
        try:
            objList = json.loads(queue.content)
            if not isinstance(objList, list):
                raise ValueError("the file is not a list of tasks")
        except Exception as e:
            log.error(f"[AgentScheduler] Queue import failed: {e}")
            return {"success": False, "message": "Import failed: the file is not an exported queue"}

        taskList: List[Task] = []
        skipped: List[str] = []
        for i, obj in enumerate(objList):
            label = str(obj.get("name") or obj.get("id") or f"#{i + 1}") if isinstance(obj, dict) else f"#{i + 1}"
            try:
                if not isinstance(obj, dict):
                    raise ValueError("not a task")
                if "id" not in obj or not obj["id"] or obj["id"] == "":
                    obj["id"] = str(uuid4())
                obj["result"] = None
                obj["status"] = TaskStatus.PENDING
                task = Task.from_json(obj)
                # Issue #1: never unpickle foreign data as is. Only plain data
                # survives, re-saved, so the runner reads nothing it did not build.
                task.script_params = sanitize_script_params(task.script_params)
                taskList.append(task)
            except Exception as e:  # UnsafeScriptArgs, or a malformed task
                log.warning(f"[AgentScheduler] Import skipped task {label}: {e}")
                skipped.append(f"{label}: {e}")

        for task in taskList:
            exists = task_manager.get_task(task.id)
            if exists:
                task_manager.update_task(task)
            else:
                task_manager.add_task(task)

        if skipped:
            return {
                "success": False,
                "message": f"Imported {len(taskList)} task(s), skipped {len(skipped)}: " + "; ".join(skipped[:3])
                + (" ..." if len(skipped) > 3 else ""),
            }
        return {"success": True, "message": f"Queue imported ({len(taskList)} task(s))"}

    @app.get("/agent-scheduler/v1/history", response_model=HistoryResponse, dependencies=guard)
    def history_api(status: str = None, limit: int = 20, offset: int = 0):
        bookmarked = True if status == "bookmarked" else None
        if not status or status == "all" or bookmarked:
            status = [
                TaskStatus.DONE,
                TaskStatus.FAILED,
                TaskStatus.INTERRUPTED,
            ]

        total = task_manager.count_tasks(status=status)
        tasks = task_manager.get_tasks(
            status=status,
            bookmarked=bookmarked,
            limit=limit,
            offset=offset,
            order="desc",
        )
        parsed_tasks = []
        for task in tasks:
            params = format_task_args(task)
            task_data = _model_to_dict(task)
            task_data["params"] = params
            parsed_tasks.append(TaskModel(**task_data))

        return HistoryResponse(
            total=total,
            tasks=parsed_tasks,
        )

    @app.get("/agent-scheduler/v1/task/{id}", dependencies=guard)
    def get_task(id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        params = format_task_args(task)
        task_data = _model_to_dict(task)
        task_data["params"] = params
        if task.id == progress.current_task:
            task_data["status"] = "running"
        if task_data["status"] == TaskStatus.PENDING:
            task_data["position"] = task_manager.get_task_position(id)

        return {"success": True, "data": TaskModel(**task_data)}

    @app.get("/agent-scheduler/v1/task/{id}/position", dependencies=guard)
    def get_task_position(id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        position = None if task.status != TaskStatus.PENDING else task_manager.get_task_position(id)
        return {"success": True, "data": {"status": task.status, "position": position}}

    @app.put("/agent-scheduler/v1/task/{id}", dependencies=guard)
    def update_task(id: str, body: UpdateTaskArgs):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        should_save = False
        if body.name is not None:
            task.name = body.name
            should_save = True

        if body.checkpoint is not None or body.params:
            params: Dict = json.loads(task.params)

            if body.checkpoint is not None:
                params["checkpoint"] = body.checkpoint

            edits: Dict = dict(body.params or {})
            is_img2img = params.get("is_img2img", task.type == "img2img")

            # steps / sampler_name and friends are script arguments on Forge Neo,
            # so editing them means rewriting the pickled script-argument blob --
            # the old code wrote them into `args`, where nothing ever read them.
            script_edits = {k: v for k, v in edits.items() if k in UI_PARAM_KEYS and v is not None}
            if script_edits and params.get("is_ui", True):
                try:
                    script_args = load_raw_script_args(task.script_params)
                    changed = False
                    for key, value in script_edits.items():
                        if apply_ui_param(script_args, is_img2img, key, value):
                            params.setdefault("ui_params", {})[key] = value
                            changed = True
                        else:
                            log.warning(f"[AgentScheduler] No script argument named {key!r}; not updated")
                    if changed:
                        task.script_params = dump_raw_script_args(script_args)
                except Exception as e:
                    log.error(f"[AgentScheduler] Failed to update script args: {e}")
                    return {"success": False, "message": f"Failed to update task: {e}"}

            named_edits = {k: v for k, v in edits.items() if k not in UI_PARAM_KEYS}
            if named_edits:
                params["args"].update(named_edits)

            task.params = json.dumps(params)
            should_save = True

        if should_save:
            task_manager.update_task(task)

        return {"success": True, "message": "Task updated."}

    @app.post("/agent-scheduler/v1/run/{id}", dependencies=guard, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/run", dependencies=guard)
    def run_task(id: str):
        if progress.current_task == id:
            return {"success": False, "message": "Task is running"}

        # Always go through the single worker rather than starting a competing
        # generation thread: the old code raced `progress.current_task` and
        # could run the same task twice, or run one alongside a UI generation.
        task_manager.prioritize_task(id, 0)
        task_runner.execute_pending_tasks_threading()

        if task_runner.is_executing_task or progress.current_task is not None:
            return {"success": True, "message": "Task is scheduled to run next"}

        return {"success": True, "message": "Task is executing"}

    @app.post("/agent-scheduler/v1/requeue/{id}", dependencies=guard, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/requeue", dependencies=guard)
    def requeue_task(id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        task.id = str(uuid4())
        task.result = None
        task.status = TaskStatus.PENDING
        task.bookmarked = False
        task.name = f"Copy of {task.name}" if task.name else None
        task_manager.add_task(task)
        task_runner.execute_pending_tasks_threading()

        return {"success": True, "message": "Task requeued"}

    @app.post("/agent-scheduler/v1/task/requeue-failed", dependencies=guard)
    def requeue_failed_tasks():
        failed_tasks = task_manager.get_tasks(status=TaskStatus.FAILED)
        if (len(failed_tasks)) == 0:
            return {"success": False, "message": "No failed tasks"}

        for task in failed_tasks:
            task.status = TaskStatus.PENDING
            task.result = None
            task.priority = int(datetime.now(timezone.utc).timestamp() * 1000)
            task_manager.update_task(task)

        return {"success": True, "message": f"Requeued {len(failed_tasks)} failed tasks"}

    @app.post("/agent-scheduler/v1/delete/{id}", dependencies=guard, deprecated=True)
    @app.delete("/agent-scheduler/v1/task/{id}", dependencies=guard)
    def delete_task(id: str):
        if progress.current_task == id:
            shared.state.interrupt()
            task_runner.interrupted = id
            return {"success": True, "message": "Task interrupted"}

        task_manager.delete_task(id)
        forget_task_progress(id)
        return {"success": True, "message": "Task deleted"}

    @app.post("/agent-scheduler/v1/move/{id}/{over_id}", dependencies=guard, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/move/{over_id}", dependencies=guard)
    def move_task(id: str, over_id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        if over_id == "top":
            task_manager.prioritize_task(id, 0)
            return {"success": True, "message": "Task moved to top"}
        elif over_id == "bottom":
            task_manager.prioritize_task(id, -1)
            return {"success": True, "message": "Task moved to bottom"}
        else:
            over_task = task_manager.get_task(over_id)
            if over_task is None:
                return {"success": False, "message": "Task not found"}

            task_manager.prioritize_task(id, over_task.priority)
            return {"success": True, "message": "Task moved"}

    @app.post("/agent-scheduler/v1/bookmark/{id}", dependencies=guard, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/bookmark", dependencies=guard)
    def pin_task(id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        task.bookmarked = True
        task_manager.update_task(task)
        return {"success": True, "message": "Task bookmarked"}

    @app.post("/agent-scheduler/v1/unbookmark/{id}", dependencies=guard, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/unbookmark", dependencies=guard)
    def unpin_task(id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        task.bookmarked = False
        task_manager.update_task(task)
        return {"success": True, "message": "Task unbookmarked"}

    @app.post("/agent-scheduler/v1/rename/{id}", dependencies=guard, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/rename", dependencies=guard)
    def rename_task(id: str, name: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        task.name = name
        task_manager.update_task(task)
        return {"success": True, "message": "Task renamed."}

    @app.get("/agent-scheduler/v1/results/{id}", dependencies=guard, deprecated=True)
    @app.get("/agent-scheduler/v1/task/{id}/results", dependencies=guard)
    def get_task_results(id: str, zip: Optional[bool] = False):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        if task.status != TaskStatus.DONE:
            return {"success": False, "message": f"Task is {task.status}"}

        if task.result is None:
            return {"success": False, "message": "Task result is not available"}

        result: dict = json.loads(task.result)
        infotexts = result.get("infotexts", None)
        if infotexts is None:
            geninfo = result.get("geninfo", {})
            infotexts = geninfo.get("infotexts", defaultdict(lambda: ""))

        if zip:
            zip_buffer = io.BytesIO()

            # Create a new zip file in the in-memory buffer
            with ZipFile(zip_buffer, "w") as zip_file:
                # Loop through the files in the directory and add them to the zip file
                for image in result["images"]:
                    if Path(image).is_file():
                        zip_file.write(Path(image), Path(image).name)

            # Reset the buffer position to the beginning to avoid truncation issues
            zip_buffer.seek(0)

            # Return the in-memory buffer as a streaming response with the appropriate headers
            return StreamingResponse(
                zip_buffer,
                media_type="application/zip",
                headers={"Content-Disposition": f"attachment; filename=results-{id}.zip"},
            )
        else:
            data = [
                {
                    "image": encode_image_to_base64(Image.open(image)),
                    "infotext": infotexts[i],
                }
                for i, image in enumerate(result["images"])
                if Path(image).is_file()
            ]

            return {"success": True, "data": data}

    @app.post("/agent-scheduler/v1/pause", dependencies=guard, deprecated=True)
    @app.post("/agent-scheduler/v1/queue/pause", dependencies=guard)
    def pause_queue():
        shared.opts.queue_paused = True
        return {"success": True, "message": "Queue paused."}

    @app.post("/agent-scheduler/v1/resume", dependencies=guard, deprecated=True)
    @app.post("/agent-scheduler/v1/queue/resume", dependencies=guard)
    def resume_queue():
        shared.opts.queue_paused = False
        TaskRunner.instance.execute_pending_tasks_threading()
        return {"success": True, "message": "Queue resumed."}

    @app.get("/agent-scheduler/v1/queue/status", dependencies=guard)
    def queue_state():
        """The queue's state without the task list -- cheap enough to poll."""

        return {
            "current_task_id": progress.current_task,
            "total_pending_tasks": task_manager.count_tasks(status="pending"),
            "paused": TaskRunner.instance.paused,
            "running": TaskRunner.instance.is_executing_task,
        }

    @app.post("/agent-scheduler/v1/unload-models", dependencies=guard)
    def unload_models():
        success, message = forge_compat.unload_models(timeout=60.0)
        if success:
            idle_unload.mark_unloaded()
            log.info("[AgentScheduler] Models unloaded on request")
        return {"success": success, "message": message}

    @app.post("/agent-scheduler/v1/queue/clear", dependencies=guard)
    def clear_queue():
        pending = task_manager.get_tasks(status=TaskStatus.PENDING, limit=100000)
        task_manager.delete_tasks(status=TaskStatus.PENDING)
        for task in pending:
            forget_task_progress(task.id)
        return {"success": True, "message": "Queue cleared."}

    @app.post("/agent-scheduler/v1/history/clear", dependencies=guard)
    def clear_history():
        task_manager.delete_tasks(
            status=[
                TaskStatus.DONE,
                TaskStatus.FAILED,
                TaskStatus.INTERRUPTED,
            ]
        )
        return {"success": True, "message": "History cleared."}

    task_runner.on_task_finished(on_task_finished)
