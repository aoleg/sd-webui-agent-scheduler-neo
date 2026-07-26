"""Simulate the Forge Neo create_ui() ordering and verify the new binding path."""

import json
import sys

import gradio as gr

sys.path.insert(0, r"t:\claude\github\agent-scheduler\aoleg\sd-webui-agent-scheduler-neo")


# -- copies of the two helpers under test (no webui import needed) ------------
def find_owner_blocks(component):
    node = component
    last_blocks = None
    seen = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        if isinstance(node, gr.Blocks):
            last_blocks = node
        node = getattr(node, "parent", None)
    return last_blocks


def _extract_target_id(t):
    if isinstance(t, tuple) and len(t) == 2 and isinstance(t[0], int):
        return t[0]
    if isinstance(t, tuple) and len(t) == 2 and hasattr(t[0], "_id"):
        return t[0]._id
    if hasattr(t, "_id"):
        return t._id
    if hasattr(t, "__self__") and hasattr(t.__self__, "_id"):
        return t.__self__._id
    return None


def get_default_config_dependencies(root):
    if hasattr(root, "fns") and root.fns:
        result = []
        for fn in root.fns.values():
            inputs = list(fn.inputs) if getattr(fn, "inputs", None) else []
            outputs = list(fn.outputs) if getattr(fn, "outputs", None) else []
            targets = []
            for t in getattr(fn, "targets", None) or []:
                cid = _extract_target_id(t)
                if cid is not None:
                    targets.append((cid, "click"))
            result.append(
                {
                    "targets": targets,
                    "inputs": [c._id for c in inputs if hasattr(c, "_id")],
                    "outputs": [c._id for c in outputs if hasattr(c, "_id")],
                    "_fn": fn,
                }
            )
        return result
    return []


# -- build a txt2img_interface the way Forge Neo does -------------------------
enq_button = {}
with gr.Blocks(analytics_enabled=False) as t2i:
    dummy = gr.Textbox(visible=False)
    with gr.Row(elem_id="txt2img_toprow"):
        prompt = gr.Textbox(elem_id="txt2img_prompt")
        neg = gr.Textbox(elem_id="txt2img_neg_prompt")
        with gr.Column(elem_id="txt2img_actions_column") as actions_col:
            gen = gr.Button("Generate", elem_id="txt2img_generate")
            # what Script.after_component does:
            with gr.Row(elem_id="txt2img_enqueue_wrapper") as enq_row:
                ckpt_dd = gr.Dropdown(choices=["Current Checkpoint"], value="Current Checkpoint", visible=False)
                opts_box = gr.Textbox(value="", visible=False, elem_id="txt2img_enqueue_options")
                enq = gr.Button("Enqueue", elem_id="txt2img_enqueue")

    width = gr.Slider(minimum=64, maximum=2048, value=1024)
    override_settings = gr.Dropdown(choices=[], value=[], multiselect=True)
    # script args, last one list-valued (the create_submit_args trap)
    script_a = gr.Checkbox(False)
    script_b = gr.Dropdown(choices=["x"], value=[], multiselect=True)
    script_c = gr.Slider(0, 1, 0.5)

    gallery = gr.Gallery()
    player = gr.Video()
    geninfo = gr.Textbox()
    infotext = gr.HTML()
    html_log = gr.HTML()

    txt2img_inputs = [dummy, prompt, neg, width, override_settings, script_a, script_b, script_c]
    gen.click(
        fn=lambda *a: (None, None, "", "", ""),
        js="submit",
        inputs=txt2img_inputs,
        outputs=[gallery, player, geninfo, infotext, html_log],
        show_progress=False,
    )

# -- the binding pass, as it now runs from on_ui_tabs -------------------------
root = find_owner_blocks(gen)
print("owner blocks is t2i:", root is t2i)

deps = [d for d in get_default_config_dependencies(root) if (gen._id, "click") in d["targets"]]
print("matching generate dependencies:", len(deps))
dep = max(deps, key=lambda d: len(d["inputs"]))
fn_inputs = list(dep["_fn"].inputs)
print("generate inputs found:", len(fn_inputs), "expected:", len(txt2img_inputs))

with gr.Blocks(analytics_enabled=False) as sched_tab:
    gr.HTML("<div id='agent_scheduler_tabs'></div>")
    enq.click(
        fn=lambda *a: None,
        js="(...args) => submit_enqueue(...args)",
        inputs=[ckpt_dd, opts_box] + fn_inputs,
        outputs=None,
        show_progress=False,
    )

# -- assemble the root demo, then snapshot config as launch() would -----------
with gr.Blocks(analytics_enabled=False, title="SD") as demo:
    with gr.Tabs(elem_id="tabs"):
        for iface, label, ifid in [(t2i, "txt2img", "txt2img"), (sched_tab, "Agent Scheduler", "agent_scheduler")]:
            with gr.Tab(label, id=ifid, elem_id=f"tab_{ifid}"):
                iface.render()

demo.config = demo.get_config_file()
cfg = demo.config

enq_dep = [d for d in cfg["dependencies"] if (enq._id, "click") in [tuple(t) for t in d["targets"]]]
print("enqueue dependency present in served config:", len(enq_dep) == 1)
if enq_dep:
    d = enq_dep[0]
    print("  inputs:", len(d["inputs"]), "outputs:", len(d["outputs"]), "js:", d.get("js"))
    print("  input ids match [ckpt, opts] + generate inputs:",
          d["inputs"] == [ckpt_dd._id, opts_box._id] + [c._id for c in fn_inputs])
print("enqueue button present in components:", any(c["id"] == enq._id for c in cfg["components"]))
print("options box present in components:", any(c["id"] == opts_box._id for c in cfg["components"]))
