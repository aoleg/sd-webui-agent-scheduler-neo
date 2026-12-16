import json
import os
from collections import defaultdict
from datetime import datetime, timedelta
from typing import List, Optional
from uuid import uuid4

import gradio as gr
from PIL import Image

from modules import call_queue, script_callbacks, scripts, shared, ui_components
from modules.cmd_args import parser
from modules.infotext_utils import (
    ParamBinding,
    connect_paste_params_buttons,
    parse_generation_parameters,
    register_paste_params_button,
    registered_param_bindings,
)
from modules.shared import list_checkpoint_tiles, refresh_checkpoints
from modules.ui import create_refresh_button
from modules.ui_common import save_files

from agent_scheduler import forge_compat, idle_unload
from agent_scheduler.api import regsiter_apis
from agent_scheduler.db import TaskStatus
from agent_scheduler.db import init as init_db
from agent_scheduler.db import task_manager
from agent_scheduler.helpers import (
    find_owner_blocks,
    get_components_by_ids,
    get_default_config_dependencies,
    is_macos,
    log,
)
from agent_scheduler.task_runner import TaskRunner, get_instance

is_sdnext = parser.description == "SD.Next"
ToolButton = gr.Button if is_sdnext else ui_components.ToolButton

task_runner: TaskRunner = None

checkpoint_current = "Current Checkpoint"
checkpoint_runtime = "Runtime Checkpoint"

ui_placement_as_tab = "As a tab"
ui_placement_append_to_main = "Append to main UI"

placement_under_generate = "Under Generate button"
placement_between_prompt_and_generate = "Between Prompt and Generate button"


def append_to_main_ui() -> bool:
    """
    "Append to main UI" is set and the host supports it.

    reForge (D9): the mode builds the queue UI after ``launch()``, and Gradio 6
    serves the config it snapshotted at launch, so the late blocks never reach
    the page. The queue goes into a tab there.
    """

    if getattr(shared.opts, "queue_ui_placement", "") != ui_placement_append_to_main:
        return False
    return forge_compat.host.name != "reforge"


def compact_layout() -> bool:
    """
    The prompts sit in the Generate tab and the generate box at the top of the
    results column, where Interrupt and Skip are laid over it.

    Forge Neo: Settings > UI Alternatives > Prompt Layout = Compact. reForge:
    A1111's "Compact prompt layout", which renders the box the same way, so the
    Enqueue row goes beside it there too (D10). A1111 itself keeps its own path.
    """

    if getattr(shared.opts, "prompt_box_style", None) == "Compact":
        return True
    return forge_compat.host.name == "reforge" and bool(getattr(shared.opts, "compact_prompt_box", False))

completion_action_choices = ["Do nothing", "Shut down", "Restart", "Sleep", "Hibernate", "Stop webui"]

task_filter_choices = ["All", "Bookmarked", "Done", "Failed", "Interrupted"]

enqueue_key_modifiers = [
    "Command" if is_macos else "Ctrl",
    "Control" if is_macos else "Alt",
    "Shift",
]
enqueue_default_hotkey = enqueue_key_modifiers[0] + "+KeyE"
enqueue_key_codes = {}
enqueue_key_codes.update({chr(i): "Key" + chr(i) for i in range(ord("A"), ord("Z") + 1)})
enqueue_key_codes.update({chr(i): "Digit" + chr(i) for i in range(ord("0"), ord("9") + 1)})
enqueue_key_codes.update({"`": "Backquote", "Enter": "Enter"})

task_history_retenion_map = {
    "1 day": 1,
    "3 days": 3,
    "7 days": 7,
    "14 days": 14,
    "30 days": 30,
    "90 days": 90,
    "Keep forever": 0,
}

init_db()

# Script instances register themselves here so the binding pass can find them
# without having to walk the script runners.
script_instances: List["Script"] = []


class Script(scripts.Script):
    # reForge: stay out of the Video and Audio tabs, whose generate functions
    # take a different argument list (ignored by the other hosts)
    media_tabs = ()

    def __init__(self):
        super().__init__()
        self.generate_button = None
        self.enqueue_row = None
        self.checkpoint_dropdown = None
        self.options_box = None
        self.submit_button = None
        self.bound = False
        self.mode_from_page = False
        script_instances.append(self)

    def title(self):
        return "Agent Scheduler"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def after_component(self, component, **_kwargs):
        elem_id = getattr(component, "elem_id", None)
        if not elem_id:
            return

        tab = "txt2img" if self.is_txt2img else "img2img"
        if elem_id == f"{tab}_generate":
            # Created in every layout, rendered or not. The binding pass needs it.
            self.generate_button = component

        if self.enqueue_row is not None:
            return

        under_generate = (
            getattr(shared.opts, "queue_button_placement", placement_under_generate) == placement_under_generate
        )

        if compact_layout():
            # Forge Neo, Settings > UI Alternatives > Prompt Layout = Compact, and
            # reForge's Compact prompt layout. The prompts move
            # into the Generate tab and the generate box is built unrendered,
            # then rendered at the top of the results column. There is no
            # toprow and no actions column to mount into, so the classic paths
            # below never match and the tab ended up without an Enqueue button.
            #
            # The wrapper goes *beside* the generate box, not into it: Forge and
            # reForge lay Interrupt and Skip out as absolute overlays that cover
            # the whole box, Enqueue included.
            if under_generate:
                if elem_id in (f"{tab}_results_panel", f"{tab}_gallery"):
                    self.mount_enqueue_row(component, f"{tab}_results", before=f"{tab}_results_panel")
            elif elem_id == f"{tab}_neg_prompt":
                self.mount_enqueue_row(component, f"{tab}_prompt_container")
        elif getattr(shared.opts, "compact_prompt_box", False):
            # A1111's compact prompt box
            if elem_id == f"{tab}_generate":
                self.mount_enqueue_row(component, f"{tab}_generate_box")
        elif under_generate:
            if elem_id == f"{tab}_generate":
                self.mount_enqueue_row(component, f"{tab}_actions_column")
        elif elem_id == f"{tab}_neg_prompt":
            self.mount_enqueue_row(component, f"{tab}_toprow")

    def mount_enqueue_row(self, component, container_id: str, before: Optional[str] = None) -> bool:
        """
        Build the Enqueue row and put it into the ancestor of ``component``
        whose elem_id is ``container_id`` -- at the end, or in front of the
        child called ``before``. Does nothing when there is no such ancestor.
        """

        container = getattr(component, "parent", None)
        while container is not None and getattr(container, "elem_id", None) != container_id:
            container = getattr(container, "parent", None)
        if container is None:
            return False

        self.add_enqueue_button()
        row = self.enqueue_row

        # The row was appended to whichever block is open right now.
        owner = getattr(row, "parent", None)
        if owner is not None and row in owner.children:
            owner.children.remove(row)

        index = len(container.children)
        if before is not None:
            for i, child in enumerate(container.children):
                if getattr(child, "elem_id", None) == before:
                    index = i
                    break

        container.children.insert(index, row)
        row.parent = container
        return True

    def add_enqueue_button(self):
        id_part = "img2img" if self.is_img2img else "txt2img"

        # Two independent extras: the buttons beside Enqueue cost no height,
        # the status line under it does.
        show_buttons = getattr(shared.opts, "queue_button_show_controls", True)
        show_status = getattr(shared.opts, "queue_button_show_status", True)
        wrapper_classes = []
        if show_buttons or show_status:
            # the bundle keeps the queue state current on wrappers with this class
            wrapper_classes.append("agent-scheduler-has-controls")
            if getattr(shared.opts, "queue_paused", False):
                wrapper_classes.append("queue-paused")

        with gr.Row(elem_id=f"{id_part}_enqueue_wrapper", elem_classes=wrapper_classes) as row:
            self.enqueue_row = row
            hide_checkpoint = getattr(shared.opts, "queue_button_hide_checkpoint", True)

            # The wrapper is laid out as a *column* (style.css) so that Enqueue
            # sits on its own line below. The checkpoint dropdown and its
            # refresh button therefore need their own row, or the button drops
            # onto a line of its own -- the stylesheet has always expected
            # `#..._enqueue_wrapper > div:first-child` to be that row.
            with gr.Row(
                elem_id=f"{id_part}_enqueue_checkpoint_row",
                visible=not hide_checkpoint,
            ):
                self.checkpoint_dropdown = gr.Dropdown(
                    choices=get_checkpoint_choices(),
                    value=checkpoint_current,
                    show_label=False,
                    interactive=True,
                    min_width=0,
                    elem_id=f"{id_part}_enqueue_checkpoint",
                )
                if not hide_checkpoint:
                    create_refresh_button(
                        self.checkpoint_dropdown,
                        refresh_checkpoints,
                        lambda: {"choices": get_checkpoint_choices()},
                        f"refresh_{id_part}_checkpoint",
                    )
            # Per-click options (task name, queue-with-all-checkpoints) get their
            # own slot. Upstream smuggled them through the task-id argument and
            # then guessed, from the *shape* of that string, which of two
            # incompatible argument layouts it had been handed -- so a short task
            # name silently shifted every single argument by one position.
            self.options_box = gr.Textbox(
                value="",
                visible=False,
                show_label=False,
                elem_id=f"{id_part}_enqueue_options",
            )
            if show_buttons:
                self.add_queue_buttons(id_part)
            else:
                self.submit_button = gr.Button("Enqueue", elem_id=f"{id_part}_enqueue", variant="primary")

            if show_status:
                # One line of text ("Queue paused, 3 waiting"), filled in by the bundle.
                gr.HTML(
                    "<span class='agent-scheduler-queue-status'></span>",
                    elem_id=f"{id_part}_enqueue_status",
                    elem_classes=["agent-scheduler-queue-status-block"],
                )

    def add_queue_buttons(self, id_part: str):
        """
        Enqueue with, beside it, the two things one wants without leaving the
        tab: pause or resume the queue, and give the VRAM back.

        Only Enqueue has a Gradio event. The bundle wires the rest to the HTTP
        API, so they need no dependency in the config snapshot and work on a
        page that was served before the queue UI existed.
        """

        with gr.Row(elem_id=f"{id_part}_enqueue_controls", elem_classes=["agent-scheduler-enqueue-controls"]):
            self.submit_button = gr.Button("Enqueue", elem_id=f"{id_part}_enqueue", variant="primary")
            ToolButton(
                "⏸",
                elem_id=f"{id_part}_enqueue_pause",
                elem_classes=["agent-scheduler-pause"],
                tooltip="Pause the task queue. The running task finishes.",
            )
            ToolButton(
                "▶",
                elem_id=f"{id_part}_enqueue_resume",
                elem_classes=["agent-scheduler-resume"],
                tooltip="Resume the task queue.",
            )
            ToolButton(
                "⏏",
                elem_id=f"{id_part}_enqueue_unload",
                elem_classes=["agent-scheduler-unload"],
                tooltip=f"Unload all models{forge_compat.host.unload_note or ' from VRAM and RAM'}.",
            )

    # ------------------------------------------------------------------ #
    # activity, for the idle unload timer
    # ------------------------------------------------------------------ #

    def before_process(self, p, *args):
        idle_unload.touch()

    def postprocess(self, p, processed, *args):
        idle_unload.touch()

    # ------------------------------------------------------------------ #
    # binding
    # ------------------------------------------------------------------ #

    def bind_enqueue_button(self) -> bool:
        """
        Wire the Enqueue button to the very same argument list Generate uses.

        This must run while the Gradio UI is still being built. ``Blocks.launch()``
        snapshots ``blocks.config``, and that snapshot is what every browser
        fetches from ``/config``; a dependency registered afterwards (upstream
        did it from ``on_app_started``) exists server-side but is absent from the
        page the browser wired its handlers from. That is exactly why the button
        did nothing until F5 -- and why it looked random: it works if and only if
        the browser happens to fetch the config after the app_started callbacks
        have finished.
        """

        if self.bound:
            return True

        generate = self.generate_button
        if generate is None or generate._id is None or self.submit_button is None:
            return False

        root = find_owner_blocks(generate)
        if root is None:
            log.error("[AgentScheduler] Could not locate the Blocks owning the Generate button")
            return False

        dependencies: List[dict] = [
            x for x in get_default_config_dependencies(root) if (generate._id, "click") in x["targets"]
        ]
        if not dependencies:
            log.error("[AgentScheduler] Generate button has no click handler yet; cannot bind Enqueue")
            return False

        cnet_dependency = None
        for d in dependencies:
            if len(d["outputs"]) == 1:
                outputs = get_components_by_ids(root, d["outputs"])
                if outputs and isinstance(outputs[0], gr.State):
                    if type(outputs[0].value).__name__ == "UiControlNetUnit":
                        cnet_dependency = d

        candidates = [d for d in dependencies if d is not cnet_dependency and len(d["outputs"]) > 1]
        if not candidates:
            candidates = [d for d in dependencies if d is not cnet_dependency]
        if not candidates:
            log.error("[AgentScheduler] No usable Generate dependency found; cannot bind Enqueue")
            return False

        dependency = max(candidates, key=lambda d: len(d["inputs"]))

        fn_block = dependency.get("_fn")
        if fn_block is None:
            log.error("[AgentScheduler] Generate dependency exposes no function block; cannot bind Enqueue")
            return False

        generate_inputs = list(fn_block.inputs)
        inputs = [self.checkpoint_dropdown, self.options_box] + generate_inputs

        # reForge and A1111 have no component for the img2img mode: the slot is
        # the same placeholder as the task id, and their submit_img2img() writes
        # the active mode tab into it. The page script sends the mode with the
        # options instead. Forge Neo has a real img2img_selected_tab there.
        self.mode_from_page = self.is_img2img and len(generate_inputs) > 1 and generate_inputs[1] is generate_inputs[0]

        js_fn = "submit_enqueue_img2img" if self.is_img2img else "submit_enqueue"
        self.submit_button.click(
            fn=self.make_enqueue_fn(),
            _js=f"(...args) => {js_fn}(...args)",
            inputs=inputs,
            outputs=None,
            show_progress=False,
        )

        self.bound = True
        log.info(
            f"[AgentScheduler] Enqueue button bound for {'img2img' if self.is_img2img else 'txt2img'} "
            f"({len(generate_inputs)} generation inputs"
            f"{', img2img mode from the page' if self.mode_from_page else ''})"
        )
        return True

    # ------------------------------------------------------------------ #
    # enqueue handler
    # ------------------------------------------------------------------ #

    def make_enqueue_fn(self):
        is_img2img = self.is_img2img
        mode_from_page = getattr(self, "mode_from_page", False)

        def f(request: gr.Request, *args):
            """
            args[0]  -- checkpoint chosen in the enqueue dropdown
            args[1]  -- JSON options blob written by the JS handler
            args[2:] -- the Generate button's own inputs, verbatim
                        (args[2] is the task-id placeholder textbox)
            """

            if task_runner is None:
                raise RuntimeError("[AgentScheduler] Task runner is not ready yet, please retry in a moment")

            if len(args) < 3:
                raise ValueError(f"[AgentScheduler] Enqueue got {len(args)} arguments; expected at least 3")

            options = parse_enqueue_options(args[1])
            generate_args = args[2:]
            if mode_from_page:
                generate_args = list(generate_args)
                generate_args[1] = int(options.get("img2imgMode") or 0)

            task_name: Optional[str] = options.get("name") or None

            if options.get("allCheckpoints"):
                checkpoints = forge_compat.same_family_checkpoints(list(list_checkpoint_tiles()))
                if not checkpoints:
                    log.warning("[AgentScheduler] Queue with all checkpoints: no checkpoint to queue")
            else:
                checkpoints = expand_checkpoint_choice(args[0])
                if args[0] == checkpoint_current:
                    checkpoints = [checkpoint_override(generate_args) or checkpoints[0]]

            # The VAE / text-encoder selection is not part of the Generate inputs,
            # so capture it now and replay it when the task runs: Forge Neo's
            # additional modules, reForge's role-file options.
            additional_modules = forge_compat.current_additional_modules() if forge_compat.is_forge else None
            model_options = forge_compat.current_model_options()

            base_id = str(uuid4())
            queued = 0
            for i, ckpt in enumerate(checkpoints):
                task_id = base_id if i == 0 else f"{base_id}.{i}"
                try:
                    task_runner.register_ui_task(
                        task_id,
                        is_img2img,
                        *generate_args,
                        checkpoint=ckpt,
                        additional_modules=additional_modules,
                        model_options=model_options,
                        task_name=task_name,
                        request=request,
                    )
                    queued += 1
                except Exception as e:
                    log.error(f"[AgentScheduler] Failed to enqueue task {task_id}: {e}")

            if queued:
                log.info(f"[AgentScheduler] Queued {queued} task(s)")
                task_runner.execute_pending_tasks_threading()

        return f


def parse_enqueue_options(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def checkpoint_override(generate_args) -> Optional[str]:
    """The ``Model: ...`` entry of Override settings, which Generate prefers to the selected checkpoint."""

    prefix = "Model: "
    for arg in generate_args:
        if isinstance(arg, list):
            for text in arg:
                if isinstance(text, str) and text.startswith(prefix):
                    return forge_compat.resolve_checkpoint(text[len(prefix):])
    return None


def expand_checkpoint_choice(choice: Optional[str]) -> List[Optional[str]]:
    """
    Turn the enqueue dropdown value into the list of checkpoints to queue.

    ``None`` means "whatever is loaded when the task runs".
    """

    if choice in (None, "", checkpoint_runtime):
        return [None]

    if choice == checkpoint_current:
        return [forge_compat.current_checkpoint_title()]

    if choice.endswith(" checkpoints)"):
        checkpoint_dir = " ".join(choice.split(" ")[0:-2])
        matches = [c for c in list_checkpoint_tiles() if c.startswith(checkpoint_dir)]
        return matches or [None]

    return [choice]


def bind_enqueue_buttons() -> None:
    """Bind every Enqueue button created so far (at most one per tab)."""

    done = {s.is_img2img for s in script_instances if s.bound}

    for script in script_instances:
        if script.submit_button is None or script.bound:
            continue
        if script.is_img2img in done:
            continue
        try:
            if script.bind_enqueue_button():
                done.add(script.is_img2img)
        except Exception as e:
            log.error(f"[AgentScheduler] Failed to bind Enqueue button: {e}")


def get_checkpoint_choices():
    checkpoints: List[str] = list(list_checkpoint_tiles())

    checkpoint_dirs = defaultdict(lambda: 0)
    for checkpoint in checkpoints:
        checkpoint_dir = os.path.dirname(checkpoint)
        while checkpoint_dir != "" and checkpoint_dir != "/":
            checkpoint_dirs[checkpoint_dir] += 1
            checkpoint_dir = os.path.dirname(checkpoint_dir)

    choices = checkpoints
    choices.extend([f"{d} ({checkpoint_dirs[d]} checkpoints)" for d in checkpoint_dirs.keys()])
    choices = sorted(choices)

    choices.insert(0, checkpoint_runtime)
    choices.insert(0, checkpoint_current)

    return choices


def create_send_to_buttons():
    return {
        "txt2img": ToolButton(
            "➠ text" if is_sdnext else "📝",
            elem_id="agent_scheduler_send_to_txt2img",
            tooltip="Send generation parameters to txt2img tab.",
        ),
        "img2img": ToolButton(
            "➠ image" if is_sdnext else "🖼️",
            elem_id="agent_scheduler_send_to_img2img",
            tooltip="Send image and generation parameters to img2img tab.",
        ),
        "inpaint": ToolButton(
            "➠ inpaint" if is_sdnext else "🎨️",
            elem_id="agent_scheduler_send_to_inpaint",
            tooltip="Send image and generation parameters to img2img inpaint tab.",
        ),
        "extras": ToolButton(
            "➠ process" if is_sdnext else "📐",
            elem_id="agent_scheduler_send_to_extras",
            tooltip="Send image and generation parameters to extras tab.",
        ),
    }


def infotexts_to_geninfo(infotexts: List[str]):
    all_promts = []
    all_seeds = []

    geninfo = {"infotexts": infotexts, "all_prompts": all_promts, "all_seeds": all_seeds, "index_of_first_image": 0}

    for infotext in infotexts:
        # Dynamic prompt breaks layout of infotext
        if "Template: " in infotext:
            lines = infotext.split("\n")
            lines = [l for l in lines if not (l.startswith("Template: ") or l.startswith("Negative Template: "))]
            infotext = "\n".join(lines)

        params = parse_generation_parameters(infotext)

        if "prompt" not in geninfo:
            geninfo["prompt"] = params.get("Prompt", "")
            geninfo["negative_prompt"] = params.get("Negative prompt", "")
            geninfo["seed"] = params.get("Seed", "-1")
            geninfo["sampler_name"] = params.get("Sampler", "")
            geninfo["cfg_scale"] = params.get("CFG scale", "")
            geninfo["steps"] = params.get("Steps", "0")
            geninfo["width"] = params.get("Size-1", "512")
            geninfo["height"] = params.get("Size-2", "512")

        all_promts.append(params.get("Prompt", ""))
        all_seeds.append(params.get("Seed", "-1"))

    return geninfo


def get_task_results(task_id: str, image_idx: int = None):
    task = task_manager.get_task(task_id)

    galerry = None
    geninfo = None
    infotext = None
    if task is None:
        pass
    elif task.status != TaskStatus.DONE:
        infotext = f"Status: {task.status}"
        if task.status == TaskStatus.FAILED and task.result:
            infotext += f"\nError: {task.result}"
    elif task.status == TaskStatus.DONE:
        try:
            result: dict = json.loads(task.result)
            images = result.get("images", [])
            geninfo = result.get("geninfo", None)
            if isinstance(geninfo, dict):
                infotexts = geninfo.get("infotexts", [])
            else:
                infotexts = result.get("infotexts", [])
                geninfo = infotexts_to_geninfo(infotexts)

            galerry = [Image.open(i) for i in images if os.path.exists(i)] if image_idx is None else gr.update()
            idx = image_idx if image_idx is not None else 0
            if idx < len(infotexts):
                infotext = infotexts[idx]
        except Exception as e:
            log.error("[AgentScheduler] Failed to load task result")
            log.error(e)
            infotext = f"Failed to load task result: {str(e)}"

    res = (
        gr.update(value=infotext, visible=infotext is not None),
        gr.update(visible=galerry is not None),
    )

    if image_idx is None:
        geninfo = json.dumps(geninfo) if geninfo else None
        res += (
            galerry,
            gr.update(value=geninfo),
            gr.update(value=None, visible=False),
            gr.update(value=None),
        )

    return res


def on_history_image_select(task_id: str, evt: gr.SelectData):
    return get_task_results(task_id, image_idx=int(evt.index or 0))


def remove_old_tasks():
    # delete task that are too old

    retention_days = 30
    if (
        getattr(shared.opts, "queue_history_retention_days", None)
        and shared.opts.queue_history_retention_days in task_history_retenion_map
    ):
        retention_days = task_history_retenion_map[shared.opts.queue_history_retention_days]

    if retention_days > 0:
        deleted_rows = task_manager.delete_tasks(before=datetime.now() - timedelta(days=retention_days))
        if deleted_rows > 0:
            log.debug(f"[AgentScheduler] Deleted {deleted_rows} tasks older than {retention_days} days")


def on_ui_tab(**_kwargs):
    grid_page_size = getattr(shared.opts, "queue_grid_page_size", 0)

    with gr.Blocks(analytics_enabled=False) as scheduler_tab:
        # Bind the Enqueue buttons from inside a Blocks that is about to be
        # rendered into the root demo. `on_ui_tabs` runs after both txt2img and
        # img2img have registered their Generate handlers, and before
        # `demo.launch()` snapshots the config -- so the dependency is part of
        # the very first page any browser loads.
        bind_enqueue_buttons()

        with gr.Tabs(elem_id="agent_scheduler_tabs"):
            with gr.Tab("Task Queue", id=0, elem_id="agent_scheduler_pending_tasks_tab"):
                with gr.Row(elem_id="agent_scheduler_pending_tasks_wrapper"):
                    with gr.Column(scale=1):
                        with gr.Row(elem_id="agent_scheduler_pending_tasks_actions", elem_classes="flex-row"):
                            paused = getattr(shared.opts, "queue_paused", False)

                            gr.Button(
                                "Pause",
                                elem_id="agent_scheduler_action_pause",
                                variant="stop",
                                visible=not paused,
                            )
                            gr.Button(
                                "Resume",
                                elem_id="agent_scheduler_action_resume",
                                variant="primary",
                                visible=paused,
                            )
                            gr.Button(
                                "Refresh",
                                elem_id="agent_scheduler_action_reload",
                                variant="secondary",
                            )
                            gr.Button(
                                "Clear",
                                elem_id="agent_scheduler_action_clear_queue",
                                variant="stop",
                            )
                            gr.Button(
                                "Export",
                                elem_id="agent_scheduler_action_export",
                                variant="secondary",
                            )
                            gr.Button(
                                "Import",
                                elem_id="agent_scheduler_action_import",
                                variant="secondary",
                            )
                            gr.HTML(
                                '<input type="file" id="agent_scheduler_import_file" style="display: none" accept="application/json" />'
                            )

                            with gr.Row(elem_classes=["agent_scheduler_filter_container", "flex-row", "ml-auto"]):
                                gr.Textbox(
                                    max_lines=1,
                                    placeholder="Search",
                                    label="Search",
                                    show_label=False,
                                    min_width=0,
                                    elem_id="agent_scheduler_action_search",
                                )
                        gr.HTML(
                            f'<div id="agent_scheduler_pending_tasks_grid" class="ag-theme-gradio" data-page-size="{grid_page_size}"></div>'
                        )
                    with gr.Column(scale=1):
                        # interactive=False: a Gallery defaults to interactive in
                        # Gradio 4, which renders a "Click to Upload" dropzone.
                        # This one only ever displays the running task's preview.
                        gr.Gallery(
                            elem_id="agent_scheduler_current_task_images",
                            label="Output",
                            show_label=False,
                            columns=2,
                            object_fit="contain",
                            interactive=False,
                            type="pil",
                        )
            with gr.Tab("Task History", id=1, elem_id="agent_scheduler_history_tab"):
                with gr.Row(elem_id="agent_scheduler_history_wrapper"):
                    with gr.Column(scale=1):
                        with gr.Row(elem_id="agent_scheduler_history_actions", elem_classes="flex-row"):
                            gr.Button(
                                "Requeue Failed",
                                elem_id="agent_scheduler_action_requeue",
                                variant="primary",
                            )
                            gr.Button(
                                "Refresh",
                                elem_id="agent_scheduler_action_refresh_history",
                                elem_classes="agent_scheduler_action_refresh",
                                variant="secondary",
                            )
                            gr.Button(
                                "Clear",
                                elem_id="agent_scheduler_action_clear_history",
                                variant="stop",
                            )

                            with gr.Row(elem_classes=["agent_scheduler_filter_container", "flex-row", "ml-auto"]):
                                status = gr.Dropdown(
                                    elem_id="agent_scheduler_status_filter",
                                    choices=task_filter_choices,
                                    value="All",
                                    show_label=False,
                                    min_width=0,
                                )
                                gr.Textbox(
                                    max_lines=1,
                                    placeholder="Search",
                                    label="Search",
                                    show_label=False,
                                    min_width=0,
                                    elem_id="agent_scheduler_action_search_history",
                                )
                        gr.HTML(
                            f'<div id="agent_scheduler_history_tasks_grid" class="ag-theme-gradio" data-page-size="{grid_page_size}"></div>'
                        )
                    with gr.Column(scale=1, elem_id="agent_scheduler_history_results"):
                        galerry = gr.Gallery(
                            elem_id="agent_scheduler_history_gallery",
                            label="Output",
                            show_label=False,
                            columns=2,
                            preview=True,
                            object_fit="contain",
                            interactive=False,
                            type="pil",
                        )
                        with gr.Row(
                            elem_id="agent_scheduler_history_result_actions",
                            visible=False,
                        ) as result_actions:
                            if is_sdnext:
                                with gr.Group():
                                    save = ToolButton(
                                        "💾",
                                        elem_id="agent_scheduler_save",
                                        tooltip=f"Save the image to a dedicated directory ({shared.opts.outdir_save}).",
                                    )
                                    save_zip = None
                            else:
                                save = ToolButton(
                                    "💾",
                                    elem_id="agent_scheduler_save",
                                    tooltip=f"Save the image to a dedicated directory ({shared.opts.outdir_save}).",
                                )
                                save_zip = ToolButton(
                                    "🗃️",
                                    elem_id="agent_scheduler_save_zip",
                                    tooltip=f"Save zip archive with images to a dedicated directory ({shared.opts.outdir_save})",
                                )
                            send_to_buttons = create_send_to_buttons()
                        with gr.Group():
                            generation_info = gr.Textbox(visible=False, elem_id="agent_scheduler_generation_info")
                            infotext = gr.TextArea(
                                label="Generation Info",
                                elem_id="agent_scheduler_history_infotext",
                                interactive=False,
                                visible=True,
                                lines=3,
                            )
                            download_files = gr.File(
                                None,
                                file_count="multiple",
                                interactive=False,
                                show_label=False,
                                visible=False,
                                elem_id="agent_scheduler_download_files",
                            )
                            html_log = gr.HTML(elem_id="agent_scheduler_html_log", elem_classes="html-log")
                            selected_task = gr.Textbox(
                                elem_id="agent_scheduler_history_selected_task",
                                visible=False,
                                show_label=False,
                            )

        # register event handlers
        status.change(
            fn=lambda x: None,
            _js="agent_scheduler_status_filter_changed",
            inputs=[status],
        )
        save.click(
            fn=lambda x, y, z: call_queue.wrap_gradio_call(save_files)(x, y, False, int(z)),
            _js="(x, y, z) => [x, y, selected_gallery_index()]",
            inputs=[generation_info, galerry, infotext],
            outputs=[download_files, html_log],
            show_progress=False,
        )
        if save_zip:
            save_zip.click(
                fn=lambda x, y, z: call_queue.wrap_gradio_call(save_files)(x, y, True, int(z)),
                _js="(x, y, z) => [x, y, selected_gallery_index()]",
                inputs=[generation_info, galerry, infotext],
                outputs=[download_files, html_log],
            )
        selected_task.change(
            fn=lambda x: get_task_results(x, None),
            inputs=[selected_task],
            outputs=[infotext, result_actions, galerry, generation_info, download_files, html_log],
        )
        # The gallery's own event, not the clicked element's position: Gradio 6
        # wraps each thumbnail, and arrow keys change the image without a click.
        galerry.select(
            fn=on_history_image_select,
            inputs=[selected_task],
            outputs=[infotext, result_actions],
        )
        try:
            for paste_tabname, paste_button in send_to_buttons.items():
                register_paste_params_button(
                    ParamBinding(
                        paste_button=paste_button,
                        tabname=paste_tabname,
                        source_text_component=infotext,
                        source_image_component=galerry,
                    )
                )
        except Exception:
            pass

    return [(scheduler_tab, "Agent Scheduler", "agent_scheduler")]


def on_ui_settings():
    section = ("agent_scheduler", "Agent Scheduler")
    shared.opts.add_option(
        "queue_paused",
        shared.OptionInfo(
            False,
            "Disable queue auto-processing",
            gr.Checkbox,
            {"interactive": True},
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_button_hide_checkpoint",
        shared.OptionInfo(
            True,
            "Hide the custom checkpoint dropdown",
            gr.Checkbox,
            {},
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_button_placement",
        shared.OptionInfo(
            placement_under_generate,
            "Queue button placement",
            gr.Radio,
            lambda: {
                "choices": [
                    placement_under_generate,
                    placement_between_prompt_and_generate,
                ]
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_button_show_status",
        shared.OptionInfo(
            True,
            "Show the queue status (needs a UI reload)",
            gr.Checkbox,
            {},
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_button_show_controls",
        shared.OptionInfo(
            True,
            "Show Pause / Resume and Unload models at the Enqueue button (needs a UI reload)",
            gr.Checkbox,
            {},
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_ui_placement",
        shared.OptionInfo(
            ui_placement_as_tab,
            "Task queue UI placement",
            gr.Radio,
            lambda: {
                "choices": [
                    ui_placement_as_tab,
                    ui_placement_append_to_main,
                ]
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_history_retention_days",
        shared.OptionInfo(
            "30 days",
            "Auto delete queue history (bookmarked tasks excluded)",
            gr.Radio,
            lambda: {
                "choices": list(task_history_retenion_map.keys()),
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_automatic_requeue_failed_task",
        shared.OptionInfo(
            False,
            "Auto requeue failed tasks",
            gr.Checkbox,
            {},
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_grid_page_size",
        shared.OptionInfo(
            0,
            "Task list page size (0 for auto)",
            gr.Slider,
            {"minimum": 0, "maximum": 200, "step": 1},
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_free_vram_between_tasks",
        shared.OptionInfo(
            False,
            "Unload all models between queued tasks" + forge_compat.host.unload_note,
            gr.Checkbox,
            {},
            section=section,
        ),
    )
    shared.opts.add_option(
        idle_unload.OPTION,
        shared.OptionInfo(
            0,
            "Unload all models after this many idle minutes, queued and manual generations alike (0 = never)"
            + forge_compat.host.unload_note,
            gr.Slider,
            {"minimum": 0, "maximum": 240, "step": 1},
            section=section,
        ),
    )
    if hasattr(shared.opts, "onchange"):
        shared.opts.onchange(idle_unload.OPTION, idle_unload.reschedule, call=False)
    shared.opts.add_option(
        "queue_log_vram_usage",
        shared.OptionInfo(
            False,
            "Log VRAM usage after each queued task",
            gr.Checkbox,
            {},
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_persist_model_selection",
        shared.OptionInfo(
            False,
            "Save the checkpoint chosen by a queued task to config.json",
            gr.Checkbox,
            {},
            section=section,
        ),
    )

    def enqueue_keyboard_shortcut(disabled: bool, modifiers, key_code: str):
        if disabled:
            modifiers.insert(0, "Disabled")

        shortcut = "+".join(sorted(modifiers) + [enqueue_key_codes[key_code]])

        return (
            shortcut,
            gr.update(interactive=not disabled),
            gr.update(interactive=not disabled),
        )

    def enqueue_keyboard_shortcut_ui(**_kwargs):
        value = _kwargs.get("value", enqueue_default_hotkey)
        parts = value.split("+")
        key = parts.pop()
        key_code_value = [k for k, v in enqueue_key_codes.items() if v == key]
        modifiers = [m for m in parts if m in enqueue_key_modifiers]
        disabled = "Disabled" in value

        with gr.Group(elem_id="enqueue_keyboard_shortcut_wrapper"):
            modifiers = gr.CheckboxGroup(
                enqueue_key_modifiers,
                value=modifiers,
                label="Enqueue keyboard shortcut",
                elem_id="enqueue_keyboard_shortcut_modifiers",
                interactive=not disabled,
            )
            key_code = gr.Dropdown(
                choices=list(enqueue_key_codes.keys()),
                value="E" if len(key_code_value) == 0 else key_code_value[0],
                elem_id="enqueue_keyboard_shortcut_key",
                label="Key",
                interactive=not disabled,
            )
            shortcut = gr.Textbox(**_kwargs)
            disable = gr.Checkbox(
                value=disabled,
                elem_id="enqueue_keyboard_shortcut_disable",
                label="Disable keyboard shortcut",
            )

        modifiers.change(
            fn=enqueue_keyboard_shortcut,
            inputs=[disable, modifiers, key_code],
            outputs=[shortcut, modifiers, key_code],
        )
        key_code.change(
            fn=enqueue_keyboard_shortcut,
            inputs=[disable, modifiers, key_code],
            outputs=[shortcut, modifiers, key_code],
        )
        disable.change(
            fn=enqueue_keyboard_shortcut,
            inputs=[disable, modifiers, key_code],
            outputs=[shortcut, modifiers, key_code],
        )

        return shortcut

    shared.opts.add_option(
        "queue_keyboard_shortcut",
        shared.OptionInfo(
            enqueue_default_hotkey,
            "Enqueue keyboard shortcut",
            enqueue_keyboard_shortcut_ui,
            {
                "interactive": False,
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_completion_action",
        shared.OptionInfo(
            "Do nothing",
            "Action after queue completion",
            gr.Radio,
            lambda: {
                "choices": completion_action_choices,
            },
            section=section,
        ),
    )


def on_app_started(block: gr.Blocks, app):
    global task_runner
    task_runner = get_instance(block)
    regsiter_apis(app, task_runner)
    task_runner.on_task_cleared(lambda: remove_old_tasks())

    if append_to_main_ui() and block:
        # In this mode the queue UI -- and with it the binding pass -- can only
        # be built after launch(), which has already snapshotted the config that
        # /config serves. One browser reload is unavoidable here; "As a tab"
        # (the default) binds during create_ui and does not need it.
        with block:
            with block.children[1]:
                bindings = registered_param_bindings.copy()
                registered_param_bindings.clear()
                on_ui_tab()
                connect_paste_params_buttons()
                registered_param_bindings.extend(bindings)

        log.warning(
            '[AgentScheduler] "Append to main UI" placement binds the Enqueue button after the UI '
            "was served -- reload the page once (F5) if the button does not respond"
        )

    unbound = [s for s in script_instances if s.submit_button is not None and not s.bound]
    if unbound:
        log.error(
            f"[AgentScheduler] {len(unbound)} Enqueue button(s) could not be bound; "
            "the queue button will not work"
        )

    task_runner.execute_pending_tasks_threading()


if not append_to_main_ui():
    if getattr(shared.opts, "queue_ui_placement", "") == ui_placement_append_to_main:
        log.info(f'[AgentScheduler] "{ui_placement_append_to_main}" is not supported on reForge, the queue is a tab')
    script_callbacks.on_ui_tabs(on_ui_tab)

script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_app_started(on_app_started)
