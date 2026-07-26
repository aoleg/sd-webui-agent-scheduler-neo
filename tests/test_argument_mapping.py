"""
Round-trip the real Forge Neo argument layout through task_helpers.

Uses the verbatim signatures from modules/txt2img.py and modules/img2img.py so
the mapping is checked against what Forge actually passes, without booting webui.
"""

import sys
import types

sys.path.insert(0, r"t:\claude\github\agent-scheduler\aoleg\sd-webui-agent-scheduler-neo")


def _mod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


# --- verbatim Forge Neo signatures -----------------------------------------
def txt2img_create_processing(id_task: str, request, prompt: str, negative_prompt: str, prompt_styles, n_iter: int, batch_size: int, cfg_scale: float, distilled_cfg_scale: float, height: int, width: int, enable_hr: bool, denoising_strength: float, hr_scale: float, hr_upscaler: str, hr_second_pass_steps: int, hr_resize_x: int, hr_resize_y: int, hr_checkpoint_name: str, hr_additional_modules: list, hr_sampler_name: str, hr_scheduler: str, hr_prompt: str, hr_negative_prompt, hr_cfg: float, hr_distilled_cfg: float, override_settings_texts, *args, force_enable_hr=False):
    ...


def img2img(id_task: str, request, mode: int, prompt: str, negative_prompt: str, prompt_styles, init_img, sketch, sketch_fg, init_img_with_mask, init_img_with_mask_fg, inpaint_color_sketch, inpaint_color_sketch_fg, init_img_inpaint, init_mask_inpaint, mask_blur: int, mask_alpha: float, inpainting_fill: int, n_iter: int, batch_size: int, cfg_scale: float, distilled_cfg_scale: float, image_cfg_scale: float, denoising_strength: float, selected_scale_tab: int, height: int, width: int, scale_by: float, resize_mode: int, inpaint_full_res: bool, inpaint_full_res_padding: int, inpainting_mask_invert: int, img2img_batch_input_dir: str, img2img_batch_output_dir: str, img2img_batch_inpaint_mask_dir: str, override_settings_texts, img2img_batch_use_png_info: bool, img2img_batch_png_info_props: list, img2img_batch_png_info_dir: str, img2img_batch_source_type: str, img2img_batch_upload: list, *args):
    ...


modules = _mod("modules")
_mod("modules.sd_samplers", samplers=[], samplers_for_img2img=[], all_samplers=[])
_mod("modules.scripts", scripts_txt2img=None, scripts_img2img=None, Script=object)
_mod("modules.shared", opts=types.SimpleNamespace(CLIP_stop_at_last_layers=2))
_mod("modules.sd_vae", vae_dict={})
_mod("modules.images", read_info_from_image=lambda img: (None, None))
_mod("modules.txt2img", txt2img_create_processing=txt2img_create_processing, txt2img=None)
_mod("modules.img2img", img2img=img2img)
_mod("modules.infotext_utils", create_override_settings_dict=lambda x: {})
_mod("modules.sd_models", CheckpointInfo=object, get_closet_checkpoint_match=lambda x: None)
_mod("modules.api", )
_mod("modules.api.models", StableDiffusionTxt2ImgProcessingAPI=object, StableDiffusionImg2ImgProcessingAPI=object)
for sub in ("sd_samplers", "scripts", "shared", "sd_vae", "images", "txt2img", "img2img", "infotext_utils", "sd_models", "api"):
    setattr(modules, sub, sys.modules[f"modules.{sub}"])

from agent_scheduler import task_helpers as th  # noqa: E402

failures = 0


def check(label, cond, extra=""):
    global failures
    if not cond:
        failures += 1
    print(f"{'PASS' if cond else 'FAIL'} {label}{(' -- ' + extra) if extra else ''}")


# --- the map derived from the img2img signature -----------------------------
print("derived img2img image args:", th.img2img_image_args_by_mode)
check(
    "forge canvas arg names detected",
    th.img2img_image_args_by_mode[2] == [["init_img_with_mask"], ["init_img_with_mask_fg"]],
)
check(
    "inpaint sketch uses _fg (not A1111's _orig)",
    th.img2img_image_args_by_mode[3] == [["inpaint_color_sketch"], ["inpaint_color_sketch_fg"]],
)

# --- txt2img round trip -----------------------------------------------------
# Exactly what Gradio delivers for txt2img_inputs (26) + 4 script args.
t2i_gradio_args = [
    "task(abc)",           # dummy_component / id_task
    "a cat",               # prompt
    "blurry",              # negative_prompt
    ["style"],             # prompt_styles
    2,                     # n_iter (batch_count)
    1,                     # batch_size
    6.0,                   # cfg_scale
    3.0,                   # distilled_cfg_scale
    1024,                  # height
    896,                   # width
    False,                 # enable_hr
    0.6,                   # denoising_strength
    2.0,                   # hr_scale
    "Latent",              # hr_upscaler
    0,                     # hr_second_pass_steps
    0,                     # hr_resize_x
    0,                     # hr_resize_y
    "Use same checkpoint", # hr_checkpoint_name
    ["Use same choices"],  # hr_additional_modules
    "Use same sampler",    # hr_sampler_name
    "Use same scheduler",  # hr_scheduler
    "",                    # hr_prompt
    "",                    # hr_negative_prompt
    6.0,                   # hr_cfg
    3.0,                   # hr_distilled_cfg
    [],                    # override_settings
    # script args:
    0, True, ["multi", "select"], 20,
]
named, script_args = th.map_ui_task_args_list_to_named_args(list(t2i_gradio_args), False)
check("txt2img prompt", named["prompt"] == "a cat", repr(named["prompt"]))
check("txt2img width/height", (named["width"], named["height"]) == (896, 1024))
check("txt2img n_iter", named["n_iter"] == 2)
check("txt2img request slot is separate", named["request"] is None)
check("txt2img script args preserved", script_args == [0, True, ["multi", "select"], 20], repr(script_args))

rebuilt = th.map_named_args_to_ui_task_args_list(named, script_args, False)
# request is positional #1 for txt2img(); compare everything else
expected = list(t2i_gradio_args)
expected.insert(1, None)
# the extension pins the current Clip skip into override_settings_texts on purpose
expected[26] = ["Clip skip: 2"]
diff = [(i, a, b) for i, (a, b) in enumerate(zip(rebuilt, expected)) if a != b]
check("txt2img round trip is lossless", rebuilt == expected, repr(diff))

# --- what create_submit_args() would have done to this same list ------------
def create_submit_args(args):
    res = list(args)
    for n in (5, 4, 3):
        if isinstance(res[len(res) - n], list):
            return res[: len(res) - n]
    return res


truncated = create_submit_args(t2i_gradio_args)
print(f"\ncreate_submit_args() would drop {len(t2i_gradio_args) - len(truncated)} trailing argument(s)")
try:
    th.map_ui_task_args_list_to_named_args(list(truncated), False)
    check("truncated list is rejected", False, "it was silently accepted")
except ValueError as e:
    check("truncated list is rejected loudly", True, str(e)[:80])

# --- img2img round trip -----------------------------------------------------
i2i_gradio_args = ["task(x)", 2] + [f"v{i}" for i in range(38)] + ["s1", ["s2"]]
i2i_gradio_args[34] = []  # override_settings is a multiselect -> list
named_i, script_i = th.map_ui_task_args_list_to_named_args(list(i2i_gradio_args), True)
check("img2img mode", named_i["mode"] == 2)
check("img2img prompt maps to first value slot", named_i["prompt"] == "v0")
check("img2img batch upload is the last named arg", named_i["img2img_batch_upload"] == "v37")
check("img2img script args preserved", script_i == ["s1", ["s2"]], repr(script_i))

sys.exit(1 if failures else 0)
